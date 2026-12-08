from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config.settings import settings
from src.backtesting.engine import RiskAwareBacktester
from src.data.dataset import FoldScalers, MultimodalTimeSeriesDataset, prepare_arrays
from src.data.features import FEATURE_COLUMNS, classify_current_regime, engineer_features
from src.data.market_data import fetch_multimodal_market_bundle, fetch_recent_news
from src.data.sentiment import SENTIMENT_COLUMNS, build_aligned_sentiment_features
from src.models.baselines import (
    AttentionBiLSTMBaseline,
    GradientBoostingBaseline,
    NaiveRandomWalkBaseline,
    RidgeLinearBaseline,
)
from src.models.losses import ConformalQuantileCalibrator, MultiQuantilePinballLoss
from src.models.multimodal_transformer import MultimodalPatchTFT
from src.training.evaluate import compute_forecast_metrics, diebold_mariano_test
from src.training.walk_forward import PurgedWalkForwardSplitter
from src.utils.explainability import extract_model_explanations

logger = logging.getLogger(__name__)


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_quantiles(model_out) -> torch.Tensor:
    return model_out.quantiles if hasattr(model_out, "quantiles") else model_out


def train_torch_forecaster(
    model: torch.nn.Module,
    train_ds: MultimodalTimeSeriesDataset,
    val_ds: MultimodalTimeSeriesDataset,
    epochs: int = settings.max_epochs,
    batch_size: int = settings.batch_size,
    lr: float = settings.learning_rate,
    weight_decay: float = settings.weight_decay,
    patience: int = settings.early_stopping_patience,
) -> Tuple[torch.nn.Module, Dict[str, List[float]]]:
    """Train a PyTorch quantile forecaster with AdamW, CosineAnnealingLR, gradient clipping & early stopping."""
    device = get_device()
    model = model.to(device)
    criterion = MultiQuantilePinballLoss(quantiles=settings.quantiles).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for _epoch in range(epochs):
        model.train()
        train_losses = []
        for xm, xs, yb in train_loader:
            xm, xs, yb = xm.to(device), xs.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = _extract_quantiles(model(xm, xs))
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xm, xs, yb in val_loader:
                xm, xs, yb = xm.to(device), xs.to(device), yb.to(device)
                preds = _extract_quantiles(model(xm, xs))
                val_losses.append(float(criterion(preds, yb).item()))

        t_loss = float(np.mean(train_losses)) if train_losses else 0.0
        v_loss = float(np.mean(val_losses)) if val_losses else t_loss
        history["train_loss"].append(round(t_loss, 5))
        history["val_loss"].append(round(v_loss, 5))

        if v_loss < best_val_loss - 1e-5:
            best_val_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


def _predict_dataset(
    model: torch.nn.Module,
    dataset: MultimodalTimeSeriesDataset,
    scalers: FoldScalers,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return unscaled (pred_quantiles [N, H, 3], y_true [N, H])."""
    device = get_device()
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    preds_all, y_all = [], []
    with torch.no_grad():
        for xm, xs, yb in loader:
            q = _extract_quantiles(model(xm.to(device), xs.to(device))).cpu().numpy()
            preds_all.append(q)
            y_all.append(yb.numpy())
    pred_scaled = np.concatenate(preds_all, axis=0)
    y_scaled = np.concatenate(y_all, axis=0)
    return scalers.inverse_transform_target(pred_scaled), scalers.inverse_transform_target(y_scaled)


def _generate_future_business_days(last_date: pd.Timestamp, horizon: int) -> List[str]:
    dates = []
    curr = last_date.to_pydatetime()
    while len(dates) < horizon:
        curr += timedelta(days=1)
        if curr.weekday() < 5:
            dates.append(curr.strftime("%Y-%m-%d"))
    return dates


def run_full_forecast_pipeline(
    ticker: str,
    horizon: int = settings.forecast_horizon,
    initial_capital: float = 100_000.0,
    epochs: int = 18,
    use_finbert: bool = True,
    period_years: int = 5,
) -> Dict[str, object]:
    """
    End-to-end M.Tech Multimodal Forecasting, Explainability, and Risk-Aware Backtest Pipeline.
    Uses strict chronological Train / Val / Test splitting with purge gaps and fold-isolated scaling.
    """
    set_global_seed(settings.random_seed)
    raw_df, meta = fetch_multimodal_market_bundle(ticker, period_years=period_years)
    featured_df = engineer_features(raw_df)
    news_items = fetch_recent_news(ticker, max_items=15)
    sentiment_df, scored_headlines = build_aligned_sentiment_features(
        featured_df, news_items, use_finbert=use_finbert
    )

    regime_label, regime_stats = classify_current_regime(featured_df)
    market_arr, sent_arr, closes, dates = prepare_arrays(featured_df, sentiment_df)

    seq_len = settings.seq_len
    n = len(closes)
    if n < seq_len + horizon + 120:
        raise ValueError(f"Insufficient historical trading days ({n}) for {ticker}.")

    # Strict chronological split with purge gaps (zero look-ahead leakage)
    purge = max(horizon, settings.purge_gap_days)
    train_end = int(n * 0.68)
    val_start = train_end + purge
    val_end = int(n * 0.82)
    test_start = val_end + purge

    # Fit scalers strictly on training slice ONLY
    train_log_rets = np.log(closes[1:train_end] / (closes[: train_end - 1] + 1e-8))
    scalers = FoldScalers.fit(
        market_arr[:train_end],
        sent_arr[:train_end],
        train_log_rets,
    )

    m_scaled = scalers.transform_market(market_arr)
    s_scaled = scalers.transform_sentiment(sent_arr)

    train_ds = MultimodalTimeSeriesDataset(
        m_scaled[:train_end], s_scaled[:train_end], closes[:train_end], seq_len, horizon, scalers
    )
    val_ds = MultimodalTimeSeriesDataset(
        m_scaled[val_start - seq_len : val_end],
        s_scaled[val_start - seq_len : val_end],
        closes[val_start - seq_len : val_end],
        seq_len,
        horizon,
        scalers,
    )
    test_ds = MultimodalTimeSeriesDataset(
        m_scaled[test_start - seq_len :],
        s_scaled[test_start - seq_len :],
        closes[test_start - seq_len :],
        seq_len,
        horizon,
        scalers,
    )

    # Build & Train Multimodal Patch-TFT
    model = MultimodalPatchTFT(
        n_market_features=len(FEATURE_COLUMNS),
        n_sentiment_features=len(SENTIMENT_COLUMNS),
        seq_len=seq_len,
        horizon=horizon,
        patch_len=settings.patch_len,
        patch_stride=settings.patch_stride,
        d_model=settings.d_model,
        n_heads=settings.n_heads,
        n_encoder_layers=settings.n_encoder_layers,
        n_quantiles=len(settings.quantiles),
        dropout=settings.dropout,
        use_sentiment=True,
    )
    model, train_history = train_torch_forecaster(model, train_ds, val_ds, epochs=epochs)

    # Split Conformal Quantile Calibration on held-out validation fold
    val_preds, y_val = _predict_dataset(model, val_ds, scalers)
    conformal = ConformalQuantileCalibrator(alpha=0.20).fit(
        y_val, val_preds[:, :, 0], val_preds[:, :, 2]
    )

    # Out-of-sample test evaluation
    test_preds, y_test = _predict_dataset(model, test_ds, scalers)
    test_q10, test_q90 = conformal.calibrate(test_preds[:, :, 0], test_preds[:, :, 2])
    test_q50 = test_preds[:, :, 1]
    oos_metrics = compute_forecast_metrics(y_test, test_q50, test_q10, test_q90)

    # Diebold-Mariano test vs Naive Random Walk (0 return)
    dm_stat, dm_p = diebold_mariano_test(y_test[:, 0] - test_q50[:, 0], y_test[:, 0], h=1)
    oos_metrics["dm_stat_vs_naive"] = dm_stat
    oos_metrics["dm_pvalue_vs_naive"] = dm_p

    # Risk-Aware Out-of-Sample Backtest aligned to test_ds anchor dates
    offset = test_start - seq_len
    anchor_global_idx = offset + test_ds.anchor_indices
    bt_dates = dates[anchor_global_idx]
    bt_closes = closes[anchor_global_idx]
    bt_vol = featured_df["realized_vol_20"].to_numpy()[anchor_global_idx]
    bt_regime = featured_df["vol_regime_flag"].to_numpy()[anchor_global_idx]

    backtester = RiskAwareBacktester(initial_capital=initial_capital)
    # Use 5-day (or final horizon) expected return signal for daily allocation
    sig_h = min(4, horizon - 1)
    bt_result = backtester.run(
        dates=bt_dates,
        actual_closes=bt_closes,
        realized_vol_20d=bt_vol,
        high_vol_regime=bt_regime,
        pred_ret_q10=test_q10[:, sig_h],
        pred_ret_q50=test_q50[:, sig_h],
        pred_ret_q90=test_q90[:, sig_h],
    )

    # Live Future Forecast from latest seq_len window
    device = get_device()
    x_live_m = torch.tensor(m_scaled[-seq_len:], dtype=torch.float32, device=device).unsqueeze(0)
    x_live_s = torch.tensor(s_scaled[-seq_len:], dtype=torch.float32, device=device).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        live_out = model(x_live_m, x_live_s)
    live_q_unscaled = scalers.inverse_transform_target(live_out.quantiles.cpu().numpy())[0]  # (H, 3)
    live_q10, live_q90 = conformal.calibrate(live_q_unscaled[:, 0], live_q_unscaled[:, 2])
    live_q50 = live_q_unscaled[:, 1]

    last_close = float(closes[-1])
    future_dates = _generate_future_business_days(dates[-1], horizon)
    forecast_rows = []
    for h_idx, f_date in enumerate(future_dates):
        p10 = last_close * float(np.exp(live_q10[h_idx]))
        p50 = last_close * float(np.exp(live_q50[h_idx]))
        p90 = last_close * float(np.exp(live_q90[h_idx]))
        forecast_rows.append(
            {
                "date": f_date,
                "horizon_day": h_idx + 1,
                "p10_price": round(p10, 2),
                "p50_price": round(p50, 2),
                "p90_price": round(p90, 2),
                "expected_return_pct": round((np.exp(live_q50[h_idx]) - 1.0) * 100.0, 2),
            }
        )

    # Native DL Explainability on latest window
    explainability = extract_model_explanations(model, x_live_m, x_live_s, top_k=12)

    # Recent historical OHLCV for interactive candlestick chart (last 120 trading days)
    hist_tail = featured_df.iloc[-120:]
    historical_ohlcv = [
        {
            "date": dt.strftime("%Y-%m-%d"),
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
            "sma20": round(float(row["Close"] / (1.0 + row["sma_ratio_20"])), 2),
            "sma50": round(float(row["Close"] / (1.0 + row["sma_ratio_50"])), 2),
        }
        for dt, row in hist_tail.iterrows()
    ]

    # Out-of-sample actual vs predicted next-day prices for diagnostic plot
    oos_plot = []
    step_prices = bt_closes * np.exp(test_q50[:, 0])
    for i in range(min(len(bt_dates) - 1, 120)):
        idx_i = len(bt_dates) - min(len(bt_dates) - 1, 120) - 1 + i
        oos_plot.append(
            {
                "date": bt_dates[idx_i + 1].strftime("%Y-%m-%d"),
                "actual_close": round(float(bt_closes[idx_i + 1]), 2),
                "predicted_close": round(float(step_prices[idx_i]), 2),
            }
        )

    return {
        "meta": meta,
        "architecture": model.get_architecture_summary(),
        "last_close": round(last_close, 2),
        "last_date": dates[-1].strftime("%Y-%m-%d"),
        "regime": regime_stats,
        "sentiment": {
            "latest_polarity": round(float(sentiment_df["sent_polarity"].iloc[-1]), 4),
            "latest_momentum_5d": round(float(sentiment_df["sent_momentum_5d"].iloc[-1]), 4),
            "headlines": scored_headlines[:10],
        },
        "forecast": forecast_rows,
        "oos_metrics": oos_metrics,
        "oos_actual_vs_pred": oos_plot,
        "training_history": train_history,
        "explainability": explainability,
        "backtest": {
            "metrics": bt_result.metrics,
            "equity_curve": bt_result.equity_curve,
            "trades": bt_result.trades,
        },
        "historical_ohlcv": historical_ohlcv,
    }


def run_benchmark_and_ablation(
    ticker: str,
    horizon: int = settings.forecast_horizon,
    n_splits: int = 3,
    epochs: int = 12,
    use_finbert: bool = False,
    log_mlflow: bool = False,
) -> Dict[str, object]:
    """
    Purged Walk-Forward Benchmark & Ablation Study for M.Tech Thesis Evaluation.

    Compares:
      1. Multimodal Patch-TFT (Full: Market + FinBERT Cross-Attention)
      2. Unimodal Patch-TFT (Ablation: No Sentiment)
      3. Attention-BiLSTM (Upgraded Legacy DL)
      4. Gradient Boosting (LightGBM / HistGBM)
      5. Ridge Linear AR
      6. Naive Random Walk
    """
    set_global_seed(settings.random_seed)
    raw_df, meta = fetch_multimodal_market_bundle(ticker, period_years=5)
    featured_df = engineer_features(raw_df)
    news_items = fetch_recent_news(ticker, max_items=15)
    sentiment_df, _ = build_aligned_sentiment_features(featured_df, news_items, use_finbert=use_finbert)
    market_arr, sent_arr, closes, _dates = prepare_arrays(featured_df, sentiment_df)

    seq_len = settings.seq_len
    splitter = PurgedWalkForwardSplitter(
        n_splits=n_splits,
        min_train_ratio=0.50,
        val_ratio=0.12,
        purge_gap=max(horizon, settings.purge_gap_days),
    )
    folds = splitter.split(len(closes))

    model_errors: Dict[str, List[np.ndarray]] = {}
    model_preds_q: Dict[str, Dict[str, List[np.ndarray]]] = {}
    y_true_all: List[np.ndarray] = []

    def _record(name: str, y_t: np.ndarray, q50: np.ndarray, q10=None, q90=None) -> None:
        model_errors.setdefault(name, []).append(y_t - q50)
        bucket = model_preds_q.setdefault(name, {"q50": [], "q10": [], "q90": []})
        bucket["q50"].append(q50)
        if q10 is not None and q90 is not None:
            bucket["q10"].append(q10)
            bucket["q90"].append(q90)

    for fold in folds:
        tr_ret = np.log(closes[1 : fold.train_end] / (closes[: fold.train_end - 1] + 1e-8))
        scalers = FoldScalers.fit(market_arr[: fold.train_end], sent_arr[: fold.train_end], tr_ret)
        m_s = scalers.transform_market(market_arr)
        s_s = scalers.transform_sentiment(sent_arr)

        tr_ds = MultimodalTimeSeriesDataset(
            m_s[: fold.train_end], s_s[: fold.train_end], closes[: fold.train_end], seq_len, horizon, scalers
        )
        va_ds = MultimodalTimeSeriesDataset(
            m_s[fold.val_start - seq_len : fold.val_end],
            s_s[fold.val_start - seq_len : fold.val_end],
            closes[fold.val_start - seq_len : fold.val_end],
            seq_len,
            horizon,
            scalers,
        )
        te_ds = MultimodalTimeSeriesDataset(
            m_s[fold.test_start - seq_len : fold.test_end],
            s_s[fold.test_start - seq_len : fold.test_end],
            closes[fold.test_start - seq_len : fold.test_end],
            seq_len,
            horizon,
            scalers,
        )

        x_tr_np = tr_ds.x_market.numpy()
        y_tr_np = scalers.inverse_transform_target(tr_ds.y.numpy())
        x_te_np = te_ds.x_market.numpy()
        y_te_np = scalers.inverse_transform_target(te_ds.y.numpy())
        y_true_all.append(y_te_np)

        # 1. Multimodal Patch-TFT (Full)
        mm_tft = MultimodalPatchTFT(
            len(FEATURE_COLUMNS), len(SENTIMENT_COLUMNS), seq_len, horizon, use_sentiment=True
        )
        mm_tft, _ = train_torch_forecaster(mm_tft, tr_ds, va_ds, epochs=epochs)
        v_p, y_v = _predict_dataset(mm_tft, va_ds, scalers)
        cqr = ConformalQuantileCalibrator(0.20).fit(y_v, v_p[:, :, 0], v_p[:, :, 2])
        t_p, _ = _predict_dataset(mm_tft, te_ds, scalers)
        q10, q90 = cqr.calibrate(t_p[:, :, 0], t_p[:, :, 2])
        _record("Multimodal Patch-TFT (Full)", y_te_np, t_p[:, :, 1], q10, q90)

        # 2. Unimodal Patch-TFT (Ablation: No Sentiment)
        uni_tft = MultimodalPatchTFT(
            len(FEATURE_COLUMNS), len(SENTIMENT_COLUMNS), seq_len, horizon, use_sentiment=False
        )
        uni_tft, _ = train_torch_forecaster(uni_tft, tr_ds, va_ds, epochs=epochs)
        v_p, y_v = _predict_dataset(uni_tft, va_ds, scalers)
        cqr = ConformalQuantileCalibrator(0.20).fit(y_v, v_p[:, :, 0], v_p[:, :, 2])
        t_p, _ = _predict_dataset(uni_tft, te_ds, scalers)
        q10, q90 = cqr.calibrate(t_p[:, :, 0], t_p[:, :, 2])
        _record("Patch-TFT (No Sentiment Ablation)", y_te_np, t_p[:, :, 1], q10, q90)

        # 3. Attention-BiLSTM Baseline
        bilstm = AttentionBiLSTMBaseline(len(FEATURE_COLUMNS), horizon=horizon)
        bilstm, _ = train_torch_forecaster(bilstm, tr_ds, va_ds, epochs=epochs)
        v_p, y_v = _predict_dataset(bilstm, va_ds, scalers)
        cqr = ConformalQuantileCalibrator(0.20).fit(y_v, v_p[:, :, 0], v_p[:, :, 2])
        t_p, _ = _predict_dataset(bilstm, te_ds, scalers)
        q10, q90 = cqr.calibrate(t_p[:, :, 0], t_p[:, :, 2])
        _record("Attention-BiLSTM (Upgraded Legacy)", y_te_np, t_p[:, :, 1], q10, q90)

        # 4. Gradient Boosting
        gbm = GradientBoostingBaseline().fit(x_tr_np, y_tr_np)
        _record(gbm.name, y_te_np, gbm.predict(x_te_np))

        # 5. Ridge Linear AR
        ridge = RidgeLinearBaseline().fit(x_tr_np, y_tr_np)
        _record("Ridge Linear AR", y_te_np, ridge.predict(x_te_np))

        # 6. Naive Random Walk
        rw = NaiveRandomWalkBaseline().fit(x_tr_np, y_tr_np)
        _record("Naive Random Walk", y_te_np, rw.predict(x_te_np))

    y_concat = np.concatenate(y_true_all, axis=0)
    naive_err = np.concatenate(model_errors["Naive Random Walk"], axis=0)

    results_table: List[Dict[str, object]] = []
    for name, bucket in model_preds_q.items():
        q50_c = np.concatenate(bucket["q50"], axis=0)
        q10_c = np.concatenate(bucket["q10"], axis=0) if bucket["q10"] else None
        q90_c = np.concatenate(bucket["q90"], axis=0) if bucket["q90"] else None
        m = compute_forecast_metrics(y_concat, q50_c, q10_c, q90_c)

        err_c = np.concatenate(model_errors[name], axis=0)
        dm_stat, dm_p = (0.0, 1.0) if name == "Naive Random Walk" else diebold_mariano_test(err_c[:, 0], naive_err[:, 0], h=1)

        row = {"model": name, **m, "dm_stat_vs_naive": dm_stat, "dm_pvalue_vs_naive": dm_p}
        results_table.append(row)

    results_table.sort(key=lambda r: r["rmse"])

    if log_mlflow:
        try:
            import mlflow

            mlflow.set_tracking_uri(settings.mlruns_dir.as_uri())
            mlflow.set_experiment(f"SMP_MTech_Benchmark_{ticker}")
            for row in results_table:
                with mlflow.start_run(run_name=str(row["model"])):
                    mlflow.log_params({"ticker": ticker, "horizon": horizon, "n_splits": len(folds)})
                    for k, v in row.items():
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(k, float(v))
        except Exception as exc:
            logger.warning("MLflow logging skipped: %s", exc)

    return {
        "ticker": ticker,
        "meta": meta,
        "n_folds": len(folds),
        "total_oos_samples": int(y_concat.shape[0]),
        "horizon": horizon,
        "results": results_table,
    }

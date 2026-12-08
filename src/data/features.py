from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    # Stationary price/return features
    "log_return_1d",
    "log_return_5d",
    "log_return_20d",
    "hl_range_pct",
    "oc_return_pct",
    # Trend & Momentum indicators
    "sma_ratio_10",
    "sma_ratio_20",
    "sma_ratio_50",
    "ema_ratio_12_26",
    "macd",
    "macd_signal",
    "macd_hist",
    "rsi_14",
    # Volatility & Mean-reversion
    "bb_position",
    "bb_width",
    "atr_pct_14",
    "realized_vol_10",
    "realized_vol_20",
    "vol_ratio_10_20",
    # Volume & Microstructure
    "volume_zscore_20",
    "obv_pct_change_5",
    # Macro & Market Regime features
    "market_log_return_1d",
    "relative_strength_5d",
    "vix_level_norm",
    "vix_change_5d",
    "vol_regime_flag",
    # Calendar cyclical encodings
    "dow_sin",
    "dow_cos",
]


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    return 100.0 - (100.0 / (1.0 + rs))


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build stationary technical, volatility, microstructure, macro, and calendar features.
    Strictly causal (uses only information available at or before time t).
    """
    df = raw_df.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_ = df["Open"].astype(float)
    volume = df["Volume"].astype(float).replace(0.0, np.nan).ffill().fillna(1.0)
    market_close = df.get("Market_Close", close).astype(float)
    vix_close = df.get("VIX_Close", pd.Series(18.0, index=df.index)).astype(float)

    # 1. Stationary log returns & intraday structure
    df["log_return_1d"] = np.log(close / close.shift(1))
    df["log_return_5d"] = np.log(close / close.shift(5))
    df["log_return_20d"] = np.log(close / close.shift(20))
    df["hl_range_pct"] = (high - low) / (close + 1e-8)
    df["oc_return_pct"] = (close - open_) / (open_ + 1e-8)

    # 2. Moving averages & MACD
    sma_10 = close.rolling(10).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    df["sma_ratio_10"] = (close / (sma_10 + 1e-8)) - 1.0
    df["sma_ratio_20"] = (close / (sma_20 + 1e-8)) - 1.0
    df["sma_ratio_50"] = (close / (sma_50 + 1e-8)) - 1.0

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["ema_ratio_12_26"] = (ema_12 / (ema_26 + 1e-8)) - 1.0
    df["macd"] = (ema_12 - ema_26) / (close + 1e-8)
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # 3. RSI (normalized to [-1, 1] around 50)
    df["rsi_14"] = (_compute_rsi(close, 14) - 50.0) / 50.0

    # 4. Bollinger Bands & ATR
    std_20 = close.rolling(20).std()
    bb_upper = sma_20 + 2.0 * std_20
    bb_lower = sma_20 - 2.0 * std_20
    df["bb_position"] = (close - bb_lower) / ((bb_upper - bb_lower) + 1e-8)
    df["bb_width"] = (bb_upper - bb_lower) / (sma_20 + 1e-8)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_pct_14"] = tr.rolling(14).mean() / (close + 1e-8)

    # 5. Realized Volatility & Regime Detection (Causal rolling quantile regime)
    df["realized_vol_10"] = df["log_return_1d"].rolling(10).std() * np.sqrt(252)
    df["realized_vol_20"] = df["log_return_1d"].rolling(20).std() * np.sqrt(252)
    df["vol_ratio_10_20"] = df["realized_vol_10"] / (df["realized_vol_20"] + 1e-8)

    vol_rolling_med = df["realized_vol_20"].rolling(126, min_periods=30).median()
    df["vol_regime_flag"] = (df["realized_vol_20"] > vol_rolling_med * 1.25).astype(float)

    # 6. Volume z-score & OBV momentum
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    df["volume_zscore_20"] = ((volume - vol_mean) / (vol_std + 1e-8)).clip(-5.0, 5.0)
    obv = (np.sign(close.diff().fillna(0.0)) * volume).cumsum()
    df["obv_pct_change_5"] = (obv - obv.shift(5)) / (obv.abs().rolling(20).mean() + 1e-8)
    df["obv_pct_change_5"] = df["obv_pct_change_5"].clip(-5.0, 5.0)

    # 7. Macro / Benchmark context
    df["market_log_return_1d"] = np.log(market_close / market_close.shift(1))
    market_ret_5d = np.log(market_close / market_close.shift(5))
    df["relative_strength_5d"] = df["log_return_5d"] - market_ret_5d
    df["vix_level_norm"] = (vix_close - 20.0) / 10.0
    df["vix_change_5d"] = (vix_close / (vix_close.shift(5) + 1e-8)) - 1.0

    # 8. Cyclical Day-of-Week encoding
    dow = df.index.dayofweek.astype(float)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    # Clean infs and warm-up NaNs
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS)
    return df


def classify_current_regime(featured_df: pd.DataFrame) -> Tuple[str, dict]:
    """Summarize the latest market regime (Trend + Volatility) for dashboard & risk sizing."""
    latest = featured_df.iloc[-1]
    ann_vol = float(latest["realized_vol_20"])
    high_vol = bool(latest["vol_regime_flag"] > 0.5)
    trend_up = bool(latest["sma_ratio_50"] > 0.0)

    if trend_up and not high_vol:
        regime = "Bullish / Low-Volatility"
    elif trend_up and high_vol:
        regime = "Bullish / High-Volatility"
    elif not trend_up and high_vol:
        regime = "Bearish / High-Volatility (Stress)"
    else:
        regime = "Bearish / Low-Volatility (Drift)"

    return regime, {
        "regime": regime,
        "annualized_vol_20d": round(ann_vol, 4),
        "high_vol_regime": high_vol,
        "trend_above_sma50": trend_up,
        "rsi_14": round(float(latest["rsi_14"] * 50.0 + 50.0), 2),
    }

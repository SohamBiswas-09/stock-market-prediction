from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Multimodal Patch-TFT | M.Tech Financial Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _auth_headers() -> Dict[str, str]:
    token = st.session_state.get("jwt_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


@st.cache_resource(ttl=60)
def _is_api_online() -> bool:
    """Check whether the FastAPI backend is reachable; otherwise use standalone in-process mode."""
    if os.getenv("STANDALONE_MODE", "").lower() in ("1", "true", "yes"):
        return False
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


def _local_post(path: str, payload: dict) -> Optional[dict]:
    """In-process fallback for Streamlit Community Cloud (same bcrypt/JWT/SQLAlchemy/Patch-TFT core)."""
    from backend.auth import create_access_token, hash_password, verify_password
    from backend.database import ForecastHistory, SessionLocal, User, init_db
    from src.training.trainer import run_benchmark_and_ablation, run_full_forecast_pipeline
    from src.utils.ticker_resolver import resolve_company_to_ticker

    init_db()
    db = SessionLocal()
    try:
        if path == "/auth/register":
            uname = str(payload.get("username", "")).strip().lower()
            pwd = str(payload.get("password", ""))
            if len(uname) < 3 or len(pwd) < 6:
                st.error("Username must be at least 3 characters and password at least 6 characters.")
                return None
            if db.query(User).filter(User.username == uname).first():
                st.error("Username already exists.")
                return None
            db.add(User(username=uname, password_hash=hash_password(pwd)))
            db.commit()
            return {"access_token": create_access_token(uname), "token_type": "bearer", "username": uname}

        if path == "/auth/login":
            uname = str(payload.get("username", "")).strip().lower()
            pwd = str(payload.get("password", ""))
            user = db.query(User).filter(User.username == uname).first()
            if not user or not verify_password(pwd, user.password_hash):
                st.error("Invalid username or password.")
                return None
            return {"access_token": create_access_token(uname), "token_type": "bearer", "username": uname}

        if path == "/api/forecast":
            ticker = resolve_company_to_ticker(payload["query"])
            if not ticker:
                st.error(f"Could not resolve ticker for '{payload['query']}'.")
                return None
            result = run_full_forecast_pipeline(
                ticker=ticker,
                horizon=int(payload.get("horizon", 10)),
                initial_capital=float(payload.get("initial_capital", 100_000.0)),
                epochs=int(payload.get("epochs", 15)),
                use_finbert=bool(payload.get("use_finbert", False)),
                period_years=int(payload.get("period_years", 5)),
            )
            final_row = result["forecast"][-1]
            bt_metrics = result["backtest"]["metrics"]
            db.add(
                ForecastHistory(
                    username=st.session_state.get("username", "researcher"),
                    company_name=str(result["meta"]["company_name"]),
                    ticker=ticker,
                    horizon_days=int(payload.get("horizon", 10)),
                    last_close=float(result["last_close"]),
                    predicted_end_p50=float(final_row["p50_price"]),
                    expected_return_pct=float(final_row["expected_return_pct"]),
                    initial_capital=float(payload.get("initial_capital", 100_000.0)),
                    backtest_final_equity=float(bt_metrics["final_equity"]),
                    backtest_sharpe=float(bt_metrics["sharpe_ratio"]),
                    market_regime=str(result["regime"]["regime"]),
                    sentiment_polarity=float(result["sentiment"]["latest_polarity"]),
                )
            )
            db.commit()
            return result

        if path == "/api/benchmark":
            ticker = resolve_company_to_ticker(payload["query"])
            if not ticker:
                st.error(f"Could not resolve ticker for '{payload['query']}'.")
                return None
            return run_benchmark_and_ablation(
                ticker=ticker,
                horizon=int(payload.get("horizon", 10)),
                n_splits=int(payload.get("n_splits", 3)),
                epochs=int(payload.get("epochs", 10)),
                use_finbert=bool(payload.get("use_finbert", False)),
                log_mlflow=bool(payload.get("log_mlflow", False)),
            )

        st.error(f"Unsupported standalone endpoint: {path}")
        return None
    except Exception as exc:
        st.error(f"Execution failed: {exc}")
        return None
    finally:
        db.close()


def _local_get(path: str) -> Optional[dict]:
    if path == "/api/history":
        from backend.database import ForecastHistory, SessionLocal, init_db

        init_db()
        db = SessionLocal()
        try:
            uname = st.session_state.get("username", "")
            rows = (
                db.query(ForecastHistory)
                .filter(ForecastHistory.username == uname)
                .order_by(ForecastHistory.id.desc())
                .limit(50)
                .all()
            )
            return {
                "username": uname,
                "items": [
                    {
                        "id": r.id,
                        "company_name": r.company_name,
                        "ticker": r.ticker,
                        "horizon_days": r.horizon_days,
                        "last_close": r.last_close,
                        "predicted_end_p50": r.predicted_end_p50,
                        "expected_return_pct": r.expected_return_pct,
                        "initial_capital": r.initial_capital,
                        "backtest_final_equity": r.backtest_final_equity,
                        "backtest_sharpe": r.backtest_sharpe,
                        "market_regime": r.market_regime,
                        "sentiment_polarity": r.sentiment_polarity,
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ],
            }
        finally:
            db.close()
    return None


def _api_post(path: str, payload: dict, timeout: int = 300) -> Optional[dict]:
    if not _is_api_online():
        return _local_post(path, payload)
    try:
        resp = requests.post(
            f"{API_BASE_URL}{path}",
            json=payload,
            headers=_auth_headers(),
            timeout=timeout,
        )
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            st.error(f"API Error ({resp.status_code}): {detail}")
            return None
        return resp.json()
    except requests.ConnectionError:
        return _local_post(path, payload)
    except Exception as exc:
        st.error(f"Request failed: {exc}")
        return None


def _api_get(path: str, timeout: int = 30) -> Optional[dict]:
    if not _is_api_online():
        return _local_get(path)
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", headers=_auth_headers(), timeout=timeout)
        if resp.status_code >= 400:
            return None
        return resp.json()
    except Exception:
        return _local_get(path)


def render_auth_screen() -> None:
    st.title("📈 Multimodal Patch-TFT Stock Forecasting Platform")
    st.caption(
        "M.Tech Research System — Patch Temporal Fusion Transformer + FinBERT Cross-Attention "
        "+ Conformal Quantile Uncertainty + Risk-Aware Backtesting"
    )

    col_left, col_mid, col_right = st.columns([1, 1.4, 1])
    with col_mid:
        tab_login, tab_reg = st.tabs(["🔐 Login", "📝 Register"])
        with tab_login:
            u = st.text_input("Username", key="login_user")
            p = st.text_input("Password", type="password", key="login_pass")
            if st.button("Sign In", use_container_width=True, type="primary"):
                data = _api_post("/auth/login", {"username": u, "password": p}, timeout=15)
                if data:
                    st.session_state["jwt_token"] = data["access_token"]
                    st.session_state["username"] = data["username"]
                    st.rerun()

        with tab_reg:
            ru = st.text_input("Choose Username (min 3 chars)", key="reg_user")
            rp = st.text_input("Choose Password (min 6 chars)", type="password", key="reg_pass")
            rp2 = st.text_input("Confirm Password", type="password", key="reg_pass2")
            if st.button("Create Account", use_container_width=True):
                if rp != rp2:
                    st.warning("Passwords do not match.")
                else:
                    data = _api_post("/auth/register", {"username": ru, "password": rp}, timeout=15)
                    if data:
                        st.session_state["jwt_token"] = data["access_token"]
                        st.session_state["username"] = data["username"]
                        st.success("Account created and signed in!")
                        st.rerun()


def render_forecast_tab(result: dict) -> None:
    meta = result["meta"]
    sym = meta["currency_symbol"]
    regime = result["regime"]
    sentiment = result["sentiment"]
    oos = result["oos_metrics"]
    fc_df = pd.DataFrame(result["forecast"])
    hist_df = pd.DataFrame(result["historical_ohlcv"])

    end_p50 = fc_df["p50_price"].iloc[-1]
    end_ret = fc_df["expected_return_pct"].iloc[-1]

    # Top KPI strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Last Close", f"{sym}{result['last_close']:,.2f}", result["last_date"])
    c2.metric(f"Day-{len(fc_df)} Median (P50)", f"{sym}{end_p50:,.2f}", f"{end_ret:+.2f}%")
    c3.metric("Market Regime", regime["regime"].split("/")[0].strip(), f"Vol: {regime['annualized_vol_20d']*100:.1f}%")
    c4.metric("FinBERT Sentiment", f"{sentiment['latest_polarity']:+.3f}", f"5d Mom: {sentiment['latest_momentum_5d']:+.3f}")
    c5.metric("OOS Dir. Accuracy", f"{oos['directional_accuracy_pct']:.1f}%", f"PICP80: {oos.get('picp_80_pct', 0):.1f}%")

    # Interactive Candlestick + Conformal P10/P50/P90 Forecast Cone
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=hist_df["date"],
            open=hist_df["open"],
            high=hist_df["high"],
            low=hist_df["low"],
            close=hist_df["close"],
            name="Historical OHLC",
        )
    )
    fig.add_trace(
        go.Scatter(x=hist_df["date"], y=hist_df["sma20"], name="SMA 20", line=dict(color="#FFA726", width=1.2))
    )
    fig.add_trace(
        go.Scatter(x=hist_df["date"], y=hist_df["sma50"], name="SMA 50", line=dict(color="#42A5F5", width=1.2))
    )

    # Connect last close to forecast cone
    cone_dates = [hist_df["date"].iloc[-1]] + fc_df["date"].tolist()
    cone_p90 = [result["last_close"]] + fc_df["p90_price"].tolist()
    cone_p50 = [result["last_close"]] + fc_df["p50_price"].tolist()
    cone_p10 = [result["last_close"]] + fc_df["p10_price"].tolist()

    fig.add_trace(
        go.Scatter(
            x=cone_dates + cone_dates[::-1],
            y=cone_p90 + cone_p10[::-1],
            fill="toself",
            fillcolor="rgba(0, 200, 83, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Conformal 80% Interval [P10–P90]",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cone_dates,
            y=cone_p50,
            mode="lines+markers",
            name="Patch-TFT Median Forecast (P50)",
            line=dict(color="#00C853", width=2.5),
        )
    )
    fig.update_layout(
        title=f"{meta['company_name']} ({meta['ticker']}) — Probabilistic Forecast Cone",
        xaxis_rangeslider_visible=False,
        height=500,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast Table + OOS Diagnostics
    col_a, col_b = st.columns([1.1, 1.3])
    with col_a:
        st.subheader("Multi-Horizon Quantile Forecast")
        st.dataframe(fc_df, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Out-of-Sample Validation (Zero Leakage)")
        oos_df = pd.DataFrame(result["oos_actual_vs_pred"])
        if not oos_df.empty:
            fig_oos = go.Figure()
            fig_oos.add_trace(go.Scatter(x=oos_df["date"], y=oos_df["actual_close"], name="Actual Close", line=dict(color="#42A5F5")))
            fig_oos.add_trace(go.Scatter(x=oos_df["date"], y=oos_df["predicted_close"], name="OOS 1-Step Pred", line=dict(color="#FF7043", dash="dot")))
            fig_oos.update_layout(height=320, template="plotly_dark", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_oos, use_container_width=True)

    # FinBERT News Sentiment Table
    st.subheader("FinBERT Financial News Sentiment Stream")
    headlines = sentiment.get("headlines", [])
    if headlines:
        st.dataframe(pd.DataFrame(headlines), use_container_width=True, hide_index=True)
    else:
        st.info("No live headlines returned by Yahoo Finance for this ticker; causal volatility-adjusted sentiment proxy used.")


def render_explainability_tab(result: dict) -> None:
    xai = result["explainability"]
    arch = result["architecture"]
    hist = result["training_history"]

    st.subheader("Deep Learning Architecture & Training Convergence")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", arch["name"])
    c2.metric("Trainable Params", f"{arch['trainable_parameters']:,}")
    c3.metric("Input Window", f"{arch['seq_len']} days")
    c4.metric("Final Val Pinball Loss", f"{hist['val_loss'][-1]:.5f}" if hist["val_loss"] else "N/A")

    col_vsn, col_loss = st.columns(2)
    with col_vsn:
        st.markdown("#### Variable Selection Network (VSN) Feature Importance")
        vsn_df = pd.DataFrame(xai["top_features"]).sort_values("importance", ascending=True)
        fig_vsn = px.bar(
            vsn_df,
            x="importance",
            y="feature",
            orientation="h",
            template="plotly_dark",
            color="importance",
            color_continuous_scale="Tealgrn",
        )
        fig_vsn.update_layout(height=380, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_vsn, use_container_width=True)

    with col_loss:
        st.markdown("#### Multi-Quantile Pinball Loss Convergence")
        loss_df = pd.DataFrame(
            {
                "Epoch": list(range(1, len(hist["train_loss"]) + 1)),
                "Train Loss": hist["train_loss"],
                "Validation Loss": hist["val_loss"],
            }
        )
        fig_loss = px.line(loss_df, x="Epoch", y=["Train Loss", "Validation Loss"], template="plotly_dark")
        fig_loss.update_layout(height=380)
        st.plotly_chart(fig_loss, use_container_width=True)

    col_sa, col_ca = st.columns(2)
    with col_sa:
        st.markdown("#### Temporal Multi-Head Self-Attention Map (Patches)")
        fig_sa = px.imshow(
            xai["temporal_attention"],
            x=xai["patch_labels"],
            y=xai["patch_labels"],
            color_continuous_scale="Viridis",
            template="plotly_dark",
            labels=dict(x="Key Patch", y="Query Patch", color="Weight"),
        )
        fig_sa.update_layout(height=380)
        st.plotly_chart(fig_sa, use_container_width=True)

    with col_ca:
        st.markdown("#### Multimodal Cross-Attention (Market → FinBERT Sentiment)")
        if xai.get("sentiment_cross_attention"):
            fig_ca = px.imshow(
                xai["sentiment_cross_attention"],
                x=xai["patch_labels"],
                y=xai["patch_labels"],
                color_continuous_scale="Magma",
                template="plotly_dark",
                labels=dict(x="Sentiment Key Patch", y="Market Query Patch", color="Weight"),
            )
            fig_ca.update_layout(height=380)
            st.plotly_chart(fig_ca, use_container_width=True)
        else:
            st.info("Cross-attention map is only available when sentiment fusion is enabled.")


def render_backtest_tab(result: dict) -> None:
    bt = result["backtest"]
    m = bt["metrics"]
    sym = result["meta"]["currency_symbol"]

    st.subheader("Out-of-Sample Risk-Aware Backtest (Includes Brokerage, STT & Slippage)")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Final Equity", f"{sym}{m['final_equity']:,.0f}", f"{m['total_return_pct']:+.2f}%")
    c2.metric("Buy & Hold", f"{m['buy_hold_return_pct']:+.2f}%", f"Alpha: {m['alpha_vs_buy_hold_pct']:+.2f}%")
    c3.metric("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}", f"B&H: {m['buy_hold_sharpe']:.2f}")
    c4.metric("Sortino Ratio", f"{m['sortino_ratio']:.2f}")
    c5.metric("Max Drawdown", f"{m['max_drawdown_pct']:.2f}%", f"B&H: {m['buy_hold_max_drawdown_pct']:.2f}%")
    c6.metric("Win Rate", f"{m['win_rate_pct']:.1f}%", f"{m['num_trades']} trades")

    eq_df = pd.DataFrame(bt["equity_curve"])
    if not eq_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq_df["date"], y=eq_df["strategy_equity"], name="Patch-TFT Risk-Aware Strategy", line=dict(color="#00C853", width=2.3)))
        fig_eq.add_trace(go.Scatter(x=eq_df["date"], y=eq_df["buy_hold_equity"], name="Buy & Hold Benchmark", line=dict(color="#90A4AE", dash="dash")))
        fig_eq.update_layout(title="Out-of-Sample Equity Curve", height=380, template="plotly_dark")
        st.plotly_chart(fig_eq, use_container_width=True)

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=eq_df["date"], y=eq_df["strategy_drawdown_pct"], fill="tozeroy", name="Strategy Drawdown (%)", line=dict(color="#EF5350")))
        fig_dd.add_trace(go.Scatter(x=eq_df["date"], y=eq_df["buy_hold_drawdown_pct"], name="Buy & Hold Drawdown (%)", line=dict(color="#78909C", dash="dot")))
        fig_dd.update_layout(title="Underwater Drawdown Profile (%)", height=260, template="plotly_dark")
        st.plotly_chart(fig_dd, use_container_width=True)

    st.subheader("Executed Trade Log")
    if bt["trades"]:
        st.dataframe(pd.DataFrame(bt["trades"]), use_container_width=True, hide_index=True)
    else:
        st.info("Strategy stayed in risk-free cash during this out-of-sample window (no high-conviction trades triggered).")


def render_benchmark_tab(ticker_query: str, horizon: int) -> None:
    st.subheader("Purged Walk-Forward Benchmark & Ablation Study")
    st.caption(
        "Evaluates Multimodal Patch-TFT against Unimodal Patch-TFT (ablation), Attention-BiLSTM, "
        "LightGBM, Ridge AR, and Naive Random Walk with Diebold-Mariano statistical significance tests."
    )

    col1, col2, col3 = st.columns(3)
    n_splits = col1.slider("Walk-Forward Folds", 2, 5, 3)
    bench_epochs = col2.slider("Epochs per Fold", 4, 25, 10)
    log_mlflow = col3.checkbox("Log Runs to MLflow", value=True)

    if st.button("🚀 Run Walk-Forward Benchmark & Ablation", type="primary"):
        with st.spinner("Running Purged Walk-Forward Validation across 6 models..."):
            bench = _api_post(
                "/api/benchmark",
                {
                    "query": ticker_query,
                    "horizon": horizon,
                    "n_splits": n_splits,
                    "epochs": bench_epochs,
                    "use_finbert": False,
                    "log_mlflow": log_mlflow,
                },
                timeout=600,
            )
        if bench:
            st.session_state["benchmark_result"] = bench

    bench = st.session_state.get("benchmark_result")
    if bench:
        st.success(
            f"Completed {bench['n_folds']}-fold Purged Walk-Forward Evaluation on "
            f"**{bench['ticker']}** ({bench['total_oos_samples']} total OOS samples)."
        )
        res_df = pd.DataFrame(bench["results"])
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_rmse = px.bar(
                res_df, x="rmse", y="model", orientation="h", title="Out-of-Sample Return RMSE (Lower is Better)",
                template="plotly_dark", color="rmse", color_continuous_scale="RdYlGn_r",
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
        with c2:
            fig_dir = px.bar(
                res_df, x="directional_accuracy_pct", y="model", orientation="h",
                title="Directional Accuracy % (Higher is Better)",
                template="plotly_dark", color="directional_accuracy_pct", color_continuous_scale="Tealgrn",
            )
            st.plotly_chart(fig_dir, use_container_width=True)


def render_history_tab() -> None:
    st.subheader("Your Persisted Forecast & Backtest History")
    data = _api_get("/api/history")
    if data and data.get("items"):
        st.dataframe(pd.DataFrame(data["items"]), use_container_width=True, hide_index=True)
    else:
        st.info("No saved runs yet. Run a forecast from the sidebar to record your experiment.")


def main() -> None:
    if not st.session_state.get("jwt_token"):
        render_auth_screen()
        return

    # Sidebar Controls
    with st.sidebar:
        st.markdown(f"### 👤 {st.session_state.get('username', 'researcher')}")
        if st.button("Logout", use_container_width=True):
            st.session_state.clear()
            st.rerun()

        st.divider()
        st.markdown("### ⚙️ Experiment Controls")
        ticker_query = st.text_input("Company Name or Ticker", value="TCS")
        horizon = st.slider("Forecast Horizon (Trading Days)", min_value=5, max_value=20, value=10)
        capital = st.number_input("Backtest Capital", min_value=10_000, max_value=10_000_000, value=100_000, step=10_000)
        epochs = st.slider("Training Epochs (Patch-TFT)", min_value=5, max_value=40, value=15)
        use_finbert = st.checkbox(
            "Enable ProsusAI/FinBERT NLP",
            value=_is_api_online(),
            help="Uses HuggingFace ProsusAI/finbert when enabled, or fast financial-lexicon scorer when unchecked.",
        )

        run_clicked = st.button("🔮 Run Multimodal Forecast", type="primary", use_container_width=True)

    st.title("📈 Multimodal Patch-TFT Financial Forecasting Suite")
    st.caption(
        "Patch Temporal Fusion Transformer · FinBERT Cross-Attention · Split Conformal Quantiles · "
        "Purged Walk-Forward Validation · Risk-Aware Backtesting"
    )

    if run_clicked:
        with st.spinner(f"Fetching multimodal data & training Patch-TFT for {ticker_query}..."):
            res = _api_post(
                "/api/forecast",
                {
                    "query": ticker_query,
                    "horizon": horizon,
                    "initial_capital": float(capital),
                    "epochs": epochs,
                    "use_finbert": use_finbert,
                },
                timeout=300,
            )
            if res:
                st.session_state["forecast_result"] = res

    tabs = st.tabs(
        [
            "📊 Probabilistic Forecast",
            "🧠 Deep Learning XAI",
            "⚖️ Risk-Aware Backtest",
            "🧪 Benchmark & Ablation",
            "📜 Saved History",
        ]
    )

    result = st.session_state.get("forecast_result")
    with tabs[0]:
        if result:
            render_forecast_tab(result)
        else:
            st.info("Enter a company name or ticker in the sidebar (e.g., `TCS`, `INFOSYS`, `AAPL`, `NVDA`) and click **Run Multimodal Forecast**.")
    with tabs[1]:
        if result:
            render_explainability_tab(result)
        else:
            st.info("Run a forecast first to inspect Variable Selection importances and Attention maps.")
    with tabs[2]:
        if result:
            render_backtest_tab(result)
        else:
            st.info("Run a forecast first to inspect the out-of-sample risk-aware backtest.")
    with tabs[3]:
        render_benchmark_tab(ticker_query, horizon)
    with tabs[4]:
        render_history_tab()


if __name__ == "__main__":
    main()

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
    page_title="PATCH-TFT // Obsidian Quant Terminal",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Obsidian Quant Terminal CSS & Visual Components
# ---------------------------------------------------------------------------
def inject_quant_terminal_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #060911;
            --bg-surface: rgba(13, 19, 32, 0.78);
            --bg-surface-solid: #0D1320;
            --border-subtle: rgba(148, 163, 184, 0.14);
            --border-glow: rgba(16, 185, 129, 0.35);
            --accent-emerald: #10B981;
            --accent-cyan: #06B6D4;
            --accent-rose: #F43F5E;
            --accent-amber: #F59E0B;
            --text-primary: #E6EDF7;
            --text-muted: #8B9BB4;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 12% -6%, rgba(16, 185, 129, 0.10), transparent 60%),
                radial-gradient(760px 380px at 88% -4%, rgba(6, 182, 212, 0.09), transparent 58%),
                #060911;
        }

        /* Clean up default Streamlit chrome while keeping sidebar toggle usable */
        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(6, 9, 17, 0.65);
            backdrop-filter: blur(10px);
        }

        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }

        /* Sidebar glass styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0A0F1C 0%, #070B14 100%);
            border-right: 1px solid var(--border-subtle);
        }

        /* Hero Terminal Banner */
        .terminal-hero {
            background: linear-gradient(135deg, rgba(13, 19, 32, 0.92), rgba(9, 14, 26, 0.85));
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
            position: relative;
            overflow: hidden;
        }
        .terminal-hero::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0; height: 2px;
            background: linear-gradient(90deg, #10B981, #06B6D4, transparent 85%);
        }
        .hero-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #10B981;
            margin-bottom: 4px;
        }
        .hero-title {
            font-size: 24px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .hero-sub {
            font-size: 13px;
            color: var(--text-muted);
            margin-top: 4px;
        }
        .pill-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            align-items: center;
        }
        .status-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            padding: 5px 11px;
            border-radius: 999px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(15, 23, 42, 0.85);
            color: #CBD5E1;
        }
        .pill-emerald {
            border-color: rgba(16, 185, 129, 0.45);
            background: rgba(16, 185, 129, 0.12);
            color: #34D399;
        }
        .pill-cyan {
            border-color: rgba(6, 182, 212, 0.45);
            background: rgba(6, 182, 212, 0.12);
            color: #22D3EE;
        }
        .pill-rose {
            border-color: rgba(244, 63, 94, 0.45);
            background: rgba(244, 63, 94, 0.12);
            color: #FB7185;
        }
        .pill-amber {
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(245, 158, 11, 0.12);
            color: #FBBF24;
        }

        /* Glassmorphic KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 12px;
            margin-bottom: 18px;
        }
        .kpi-card {
            background: linear-gradient(180deg, rgba(16, 24, 40, 0.88), rgba(10, 15, 28, 0.88));
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 15px 16px;
            transition: border-color 0.2s ease, transform 0.15s ease;
        }
        .kpi-card:hover {
            border-color: var(--border-glow);
            transform: translateY(-1px);
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-muted);
            margin-bottom: 8px;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 22px;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .kpi-delta {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11.5px;
            font-weight: 600;
            margin-top: 6px;
            display: inline-block;
            padding: 2px 8px;
            border-radius: 6px;
        }
        .delta-pos { background: rgba(16, 185, 129, 0.14); color: #34D399; }
        .delta-neg { background: rgba(244, 63, 94, 0.14); color: #FB7185; }
        .delta-neu { background: rgba(6, 182, 212, 0.14); color: #22D3EE; }

        /* Feature / Architecture Cards (Landing & Empty State) */
        .arch-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 18px;
            height: 100%;
        }
        .arch-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            color: #06B6D4;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 6px;
        }
        .arch-title {
            font-size: 15px;
            font-weight: 600;
            color: #F8FAFC;
            margin-bottom: 6px;
        }
        .arch-desc {
            font-size: 12.5px;
            color: var(--text-muted);
            line-height: 1.5;
        }

        /* Section Header */
        .section-title {
            font-size: 14px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #CBD5E1;
            margin: 14px 0 10px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .section-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: linear-gradient(135deg, #10B981, #06B6D4);
            display: inline-block;
        }

        /* Pill-style Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: rgba(13, 19, 32, 0.85);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid var(--border-subtle);
            margin-bottom: 16px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 16px;
            font-size: 13px;
            font-weight: 600;
            color: #94A3B8;
            border: none !important;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.22), rgba(6, 182, 212, 0.18)) !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(16, 185, 129, 0.40) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #10B981 0%, #059669 100%);
            border: 1px solid rgba(52, 211, 153, 0.4);
            color: #03150E;
            font-weight: 700;
            border-radius: 10px;
            box-shadow: 0 4px 18px rgba(16, 185, 129, 0.25);
            transition: all 0.2s ease;
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 6px 24px rgba(16, 185, 129, 0.42);
            transform: translateY(-1px);
        }
        .stButton > button[kind="secondary"] {
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid var(--border-subtle);
            color: #CBD5E1;
            border-radius: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: rgba(6, 182, 212, 0.5);
            color: #22D3EE;
        }

        /* Dataframes */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, delta: str = "", tone: str = "neu") -> str:
    delta_html = f'<div class="kpi-delta delta-{tone}">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def _section_header(title: str) -> None:
    st.markdown(
        f'<div class="section-title"><span class="section-dot"></span>{title}</div>',
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, title: str = "", height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Inter", size=15, color="#E6EDF7"), x=0.01) if title else None,
        height=height,
        paper_bgcolor="rgba(13, 19, 32, 0.65)",
        plot_bgcolor="rgba(6, 9, 17, 0.45)",
        font=dict(family="JetBrains Mono, monospace", size=11, color="#94A3B8"),
        hovermode="x unified",
        margin=dict(l=16, r=16, t=44 if title else 24, b=18),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.08)", zerolinecolor="rgba(148, 163, 184, 0.12)"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", size=11.5, color="#CBD5E1"),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Backend API + Standalone In-Process Fallback
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Auth Landing Screen (Split Executive Layout)
# ---------------------------------------------------------------------------
def render_auth_screen() -> None:
    mode_badge = "FASTAPI CONNECTED" if _is_api_online() else "CLOUD STANDALONE"
    st.markdown(
        f"""
        <div class="terminal-hero">
            <div>
                <div class="hero-kicker">◈ M.TECH QUANTITATIVE RESEARCH TERMINAL · v2.0</div>
                <div class="hero-title">Multimodal Patch-TFT Forecasting Platform</div>
                <div class="hero-sub">
                    Patch Temporal Fusion Transformer · FinBERT Cross-Attention · Conformal Quantiles · Risk-Aware Backtesting
                </div>
            </div>
            <div class="pill-row">
                <span class="status-pill pill-emerald">PYTORCH DEEP LEARNING</span>
                <span class="status-pill pill-cyan">{mode_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.35, 1.0], gap="large")
    with col_left:
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.markdown(
                """
                <div class="arch-card">
                    <div class="arch-num">01 / MULTIMODAL TRANSFORMER</div>
                    <div class="arch-title">Patch-TFT + FinBERT Fusion</div>
                    <div class="arch-desc">
                        Combines Variable Selection Networks, PatchTST temporal tokenization, Pre-Norm Self-Attention,
                        and Cross-Attention over financial news sentiment.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r1c2:
            st.markdown(
                """
                <div class="arch-card">
                    <div class="arch-num">02 / CALIBRATED UNCERTAINTY</div>
                    <div class="arch-title">Conformalized Quantile Cones</div>
                    <div class="arch-desc">
                        Trained with Multi-Quantile Pinball Loss and Split Conformal Calibration (CQR) to output
                        non-crossing [P10, P50, P90] return distributions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.markdown(
                """
                <div class="arch-card">
                    <div class="arch-num">03 / ZERO DATA LEAKAGE</div>
                    <div class="arch-title">Purged Walk-Forward & DM Tests</div>
                    <div class="arch-desc">
                        Strict chronological purge gaps, fold-isolated RobustScaler, 6-model ablation benchmarks,
                        and Diebold-Mariano HAC statistical significance testing.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2c2:
            st.markdown(
                """
                <div class="arch-card">
                    <div class="arch-num">04 / INSTITUTIONAL RISK</div>
                    <div class="arch-title">Risk-Aware Backtest Engine</div>
                    <div class="arch-desc">
                        Out-of-sample evaluation on actual returns with brokerage/STT, slippage, volatility-targeted
                        sizing, stop-loss, Sharpe, Sortino, and Max Drawdown.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        st.markdown('<div class="section-title"><span class="section-dot"></span>Researcher Access</div>', unsafe_allow_html=True)
        tab_login, tab_reg = st.tabs(["Sign In", "Create Account"])
        with tab_login:
            u = st.text_input("Username", placeholder="e.g. soham", key="login_user")
            p = st.text_input("Password", type="password", placeholder="••••••••", key="login_pass")
            if st.button("Enter Terminal →", use_container_width=True, type="primary"):
                data = _api_post("/auth/login", {"username": u, "password": p}, timeout=15)
                if data:
                    st.session_state["jwt_token"] = data["access_token"]
                    st.session_state["username"] = data["username"]
                    st.rerun()

        with tab_reg:
            ru = st.text_input("Username (min 3 chars)", placeholder="e.g. soham_mtech", key="reg_user")
            rp = st.text_input("Password (min 6 chars)", type="password", placeholder="••••••••", key="reg_pass")
            rp2 = st.text_input("Confirm Password", type="password", placeholder="••••••••", key="reg_pass2")
            if st.button("Register & Sign In →", use_container_width=True, type="primary"):
                if rp != rp2:
                    st.warning("Passwords do not match.")
                else:
                    data = _api_post("/auth/register", {"username": ru, "password": rp}, timeout=15)
                    if data:
                        st.session_state["jwt_token"] = data["access_token"]
                        st.session_state["username"] = data["username"]
                        st.rerun()


# ---------------------------------------------------------------------------
# Dashboard Tabs
# ---------------------------------------------------------------------------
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
    ret_tone = "pos" if end_ret >= 0 else "neg"
    sent_pol = sentiment["latest_polarity"]
    sent_tone = "pos" if sent_pol > 0.05 else ("neg" if sent_pol < -0.05 else "neu")
    reg_tone = "neg" if regime["high_vol_regime"] else "pos"

    cards_html = "".join(
        [
            _kpi_card("Last Close", f"{sym}{result['last_close']:,.2f}", result["last_date"], "neu"),
            _kpi_card(f"Day-{len(fc_df)} Median (P50)", f"{sym}{end_p50:,.2f}", f"{end_ret:+.2f}%", ret_tone),
            _kpi_card("Market Regime", regime["regime"].split("/")[0].strip(), f"Ann. Vol {regime['annualized_vol_20d']*100:.1f}%", reg_tone),
            _kpi_card("FinBERT Polarity", f"{sent_pol:+.3f}", f"5d Mom {sentiment['latest_momentum_5d']:+.3f}", sent_tone),
            _kpi_card("OOS Dir. Accuracy", f"{oos['directional_accuracy_pct']:.1f}%", f"PICP80 {oos.get('picp_80_pct', 0):.1f}%", "neu"),
        ]
    )
    st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

    # Interactive Candlestick + Conformal P10/P50/P90 Forecast Cone
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=hist_df["date"],
            open=hist_df["open"],
            high=hist_df["high"],
            low=hist_df["low"],
            close=hist_df["close"],
            name="OHLC",
            increasing_line_color="#10B981",
            decreasing_line_color="#F43F5E",
            increasing_fillcolor="rgba(16, 185, 129, 0.75)",
            decreasing_fillcolor="rgba(244, 63, 94, 0.75)",
        )
    )
    fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["sma20"], name="SMA 20", line=dict(color="#F59E0B", width=1.3)))
    fig.add_trace(go.Scatter(x=hist_df["date"], y=hist_df["sma50"], name="SMA 50", line=dict(color="#06B6D4", width=1.3)))

    cone_dates = [hist_df["date"].iloc[-1]] + fc_df["date"].tolist()
    cone_p90 = [result["last_close"]] + fc_df["p90_price"].tolist()
    cone_p50 = [result["last_close"]] + fc_df["p50_price"].tolist()
    cone_p10 = [result["last_close"]] + fc_df["p10_price"].tolist()

    fig.add_trace(
        go.Scatter(
            x=cone_dates + cone_dates[::-1],
            y=cone_p90 + cone_p10[::-1],
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.16)",
            line=dict(color="rgba(16, 185, 129, 0.25)", width=1),
            name="Conformal 80% Cone [P10–P90]",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cone_dates,
            y=cone_p50,
            mode="lines+markers",
            name="Patch-TFT Median (P50)",
            line=dict(color="#34D399", width=2.6),
            marker=dict(size=6, color="#10B981", line=dict(color="#060911", width=1)),
        )
    )
    fig.update_xaxes(rangeslider_visible=False)
    _style_plotly(fig, f"{meta['company_name']} ({meta['ticker']}) — Probabilistic Conformal Forecast Cone", height=500)
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns([1.05, 1.35], gap="medium")
    with col_a:
        _section_header("Multi-Horizon Quantile Forecast")
        st.dataframe(fc_df, use_container_width=True, hide_index=True)

    with col_b:
        _section_header("Out-of-Sample Validation (Zero Leakage)")
        oos_df = pd.DataFrame(result["oos_actual_vs_pred"])
        if not oos_df.empty:
            fig_oos = go.Figure()
            fig_oos.add_trace(go.Scatter(x=oos_df["date"], y=oos_df["actual_close"], name="Actual Close", line=dict(color="#06B6D4", width=2)))
            fig_oos.add_trace(go.Scatter(x=oos_df["date"], y=oos_df["predicted_close"], name="OOS 1-Step Pred", line=dict(color="#F59E0B", width=1.8, dash="dot")))
            _style_plotly(fig_oos, height=340)
            st.plotly_chart(fig_oos, use_container_width=True)

    _section_header("FinBERT Financial News Sentiment Stream")
    headlines = sentiment.get("headlines", [])
    if headlines:
        st.dataframe(pd.DataFrame(headlines), use_container_width=True, hide_index=True)
    else:
        st.info("No live headlines returned by Yahoo Finance for this ticker; causal volatility-adjusted sentiment proxy used.")


def render_explainability_tab(result: dict) -> None:
    xai = result["explainability"]
    arch = result["architecture"]
    hist = result["training_history"]
    final_val = f"{hist['val_loss'][-1]:.5f}" if hist["val_loss"] else "N/A"

    cards_html = "".join(
        [
            _kpi_card("Architecture", arch["name"], "PyTorch Patch-TFT", "pos"),
            _kpi_card("Trainable Params", f"{arch['trainable_parameters']:,}", "VSN + Self/Cross-Attn", "neu"),
            _kpi_card("Lookback Window", f"{arch['seq_len']} Days", "12 Patches (len=5)", "neu"),
            _kpi_card("Final Val Pinball", final_val, f"{len(hist['val_loss'])} epochs", "pos"),
        ]
    )
    st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

    col_vsn, col_loss = st.columns(2, gap="medium")
    with col_vsn:
        _section_header("Variable Selection Network (VSN) Feature Importance")
        vsn_df = pd.DataFrame(xai["top_features"]).sort_values("importance", ascending=True)
        fig_vsn = px.bar(
            vsn_df,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale=[[0, "#0F766E"], [0.5, "#10B981"], [1, "#22D3EE"]],
        )
        fig_vsn.update_layout(coloraxis_showscale=False)
        _style_plotly(fig_vsn, height=390)
        st.plotly_chart(fig_vsn, use_container_width=True)

    with col_loss:
        _section_header("Multi-Quantile Pinball Loss Convergence")
        loss_df = pd.DataFrame(
            {
                "Epoch": list(range(1, len(hist["train_loss"]) + 1)),
                "Train Loss": hist["train_loss"],
                "Validation Loss": hist["val_loss"],
            }
        )
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=loss_df["Epoch"], y=loss_df["Train Loss"], name="Train Pinball", line=dict(color="#06B6D4", width=2.2)))
        fig_loss.add_trace(go.Scatter(x=loss_df["Epoch"], y=loss_df["Validation Loss"], name="Val Pinball", line=dict(color="#10B981", width=2.2)))
        _style_plotly(fig_loss, height=390)
        st.plotly_chart(fig_loss, use_container_width=True)

    col_sa, col_ca = st.columns(2, gap="medium")
    with col_sa:
        _section_header("Temporal Multi-Head Self-Attention (Patches)")
        fig_sa = px.imshow(
            xai["temporal_attention"],
            x=xai["patch_labels"],
            y=xai["patch_labels"],
            color_continuous_scale="Tealgrn",
            labels=dict(x="Key Patch", y="Query Patch", color="Weight"),
        )
        _style_plotly(fig_sa, height=390)
        st.plotly_chart(fig_sa, use_container_width=True)

    with col_ca:
        _section_header("Multimodal Cross-Attention (Market → Sentiment)")
        if xai.get("sentiment_cross_attention"):
            fig_ca = px.imshow(
                xai["sentiment_cross_attention"],
                x=xai["patch_labels"],
                y=xai["patch_labels"],
                color_continuous_scale="Cividis",
                labels=dict(x="Sentiment Key Patch", y="Market Query Patch", color="Weight"),
            )
            _style_plotly(fig_ca, height=390)
            st.plotly_chart(fig_ca, use_container_width=True)
        else:
            st.info("Cross-attention map is only available when sentiment fusion is enabled.")


def render_backtest_tab(result: dict) -> None:
    bt = result["backtest"]
    m = bt["metrics"]
    sym = result["meta"]["currency_symbol"]

    cards_html = "".join(
        [
            _kpi_card("Final Equity", f"{sym}{m['final_equity']:,.0f}", f"{m['total_return_pct']:+.2f}%", "pos" if m["total_return_pct"] >= 0 else "neg"),
            _kpi_card("Buy & Hold", f"{m['buy_hold_return_pct']:+.2f}%", f"Alpha {m['alpha_vs_buy_hold_pct']:+.2f}%", "pos" if m["alpha_vs_buy_hold_pct"] >= 0 else "neg"),
            _kpi_card("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}", f"B&H {m['buy_hold_sharpe']:.2f}", "pos" if m["sharpe_ratio"] >= m["buy_hold_sharpe"] else "neu"),
            _kpi_card("Sortino Ratio", f"{m['sortino_ratio']:.2f}", f"Calmar {m['calmar_ratio']:.2f}", "neu"),
            _kpi_card("Max Drawdown", f"{m['max_drawdown_pct']:.2f}%", f"B&H {m['buy_hold_max_drawdown_pct']:.2f}%", "pos" if m["max_drawdown_pct"] >= m["buy_hold_max_drawdown_pct"] else "neg"),
            _kpi_card("Win Rate", f"{m['win_rate_pct']:.1f}%", f"{m['num_trades']} trades · PF {m['profit_factor']:.2f}", "neu"),
        ]
    )
    st.markdown(f'<div class="kpi-grid">{cards_html}</div>', unsafe_allow_html=True)

    eq_df = pd.DataFrame(bt["equity_curve"])
    if not eq_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["strategy_equity"],
                name="Patch-TFT Risk-Aware Strategy",
                line=dict(color="#10B981", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.08)",
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["buy_hold_equity"],
                name="Buy & Hold Benchmark",
                line=dict(color="#64748B", width=1.8, dash="dash"),
            )
        )
        _style_plotly(fig_eq, "Out-of-Sample Equity Curve (Net of Brokerage, STT & Slippage)", height=390)
        st.plotly_chart(fig_eq, use_container_width=True)

        fig_dd = go.Figure()
        fig_dd.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["strategy_drawdown_pct"],
                fill="tozeroy",
                fillcolor="rgba(244, 63, 94, 0.16)",
                name="Strategy Drawdown (%)",
                line=dict(color="#F43F5E", width=1.8),
            )
        )
        fig_dd.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["buy_hold_drawdown_pct"],
                name="Buy & Hold Drawdown (%)",
                line=dict(color="#64748B", width=1.4, dash="dot"),
            )
        )
        _style_plotly(fig_dd, "Underwater Drawdown Profile (%)", height=260)
        st.plotly_chart(fig_dd, use_container_width=True)

    _section_header("Executed Trade Ledger")
    if bt["trades"]:
        st.dataframe(pd.DataFrame(bt["trades"]), use_container_width=True, hide_index=True)
    else:
        st.info("Strategy stayed in risk-free cash during this out-of-sample window (no high-conviction trades triggered).")


def render_benchmark_tab(ticker_query: str, horizon: int) -> None:
    _section_header("Purged Walk-Forward Benchmark & Ablation Study")
    st.caption(
        "Compares Multimodal Patch-TFT against Unimodal Patch-TFT (no-sentiment ablation), Attention-BiLSTM, "
        "LightGBM, Ridge AR, and Naive Random Walk with Diebold-Mariano HAC statistical significance tests."
    )

    col1, col2, col3 = st.columns(3)
    n_splits = col1.slider("Walk-Forward Folds", 2, 5, 3)
    bench_epochs = col2.slider("Epochs per Fold", 4, 25, 10)
    log_mlflow = col3.checkbox("Log Runs to MLflow", value=_is_api_online())

    if st.button("▶ Run 6-Model Walk-Forward Benchmark", type="primary"):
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

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            fig_rmse = px.bar(
                res_df,
                x="rmse",
                y="model",
                orientation="h",
                color="rmse",
                color_continuous_scale=[[0, "#10B981"], [0.5, "#F59E0B"], [1, "#F43F5E"]],
            )
            fig_rmse.update_layout(coloraxis_showscale=False)
            _style_plotly(fig_rmse, "Out-of-Sample Return RMSE (Lower is Better)", height=360)
            st.plotly_chart(fig_rmse, use_container_width=True)
        with c2:
            fig_dir = px.bar(
                res_df,
                x="directional_accuracy_pct",
                y="model",
                orientation="h",
                color="directional_accuracy_pct",
                color_continuous_scale=[[0, "#334155"], [0.5, "#06B6D4"], [1, "#10B981"]],
            )
            fig_dir.update_layout(coloraxis_showscale=False)
            _style_plotly(fig_dir, "Directional Accuracy % (Higher is Better)", height=360)
            st.plotly_chart(fig_dir, use_container_width=True)


def render_history_tab() -> None:
    _section_header("Persisted Forecast & Backtest Experiment Ledger")
    data = _api_get("/api/history")
    if data and data.get("items"):
        st.dataframe(pd.DataFrame(data["items"]), use_container_width=True, hide_index=True)
    else:
        st.info("No saved runs yet. Execute a forecast from the sidebar to record your experiment.")


def render_empty_workspace_cta() -> bool:
    st.markdown(
        """
        <div class="arch-card" style="padding:26px; margin-bottom:14px;">
            <div class="arch-num">READY FOR INFERENCE</div>
            <div class="arch-title" style="font-size:19px;">Select a Ticker or Launch a Live Demo Run</div>
            <div class="arch-desc" style="font-size:13.5px; max-width:780px;">
                Configure your target equity, forecast horizon, and capital in the left control deck—or click below to immediately
                train and evaluate <b>Multimodal Patch-TFT</b> on <b>TCS.NS</b> with Split Conformal uncertainty cones,
                attention explainability, and risk-aware backtesting.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return st.button("⚡ Launch Quick Demo Forecast (TCS.NS)", type="primary")


# ---------------------------------------------------------------------------
# Main Application Shell
# ---------------------------------------------------------------------------
def main() -> None:
    inject_quant_terminal_css()

    if not st.session_state.get("jwt_token"):
        render_auth_screen()
        return

    if "ticker_input" not in st.session_state:
        st.session_state["ticker_input"] = "TCS"

    # Sidebar Control Deck
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:10px 12px; border:1px solid rgba(148,163,184,0.16); border-radius:12px; background:rgba(13,19,32,0.8); margin-bottom:12px;">
                <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#10B981; letter-spacing:0.1em;">ACTIVE RESEARCHER</div>
                <div style="font-size:15px; font-weight:700; color:#F8FAFC; margin-top:2px;">{st.session_state.get('username', 'researcher')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Quick Tickers")
        q_cols = st.columns(3)
        for idx, sym in enumerate(["TCS", "INFOSYS", "RELIANCE", "AAPL", "NVDA", "MSFT"]):
            if q_cols[idx % 3].button(sym, key=f"qt_{sym}", use_container_width=True):
                st.session_state["ticker_input"] = sym

        st.divider()
        st.markdown("#### Model & Risk Parameters")
        ticker_query = st.text_input("Company Name or Ticker", key="ticker_input")
        horizon = st.slider("Forecast Horizon (Days)", min_value=5, max_value=20, value=10)
        capital = st.number_input("Backtest Capital", min_value=10_000, max_value=10_000_000, value=100_000, step=10_000)
        epochs = st.slider("Training Epochs (Patch-TFT)", min_value=5, max_value=40, value=15)
        use_finbert = st.checkbox(
            "Enable ProsusAI/FinBERT NLP",
            value=_is_api_online(),
            help="Uses HuggingFace ProsusAI/finbert when enabled, or fast financial-lexicon scorer when unchecked.",
        )

        run_clicked = st.button("▶ Run Multimodal Forecast", type="primary", use_container_width=True)
        st.divider()
        if st.button("Sign Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    # Dynamic Top Hero Banner
    result = st.session_state.get("forecast_result")
    mode_badge = "FASTAPI LIVE" if _is_api_online() else "STANDALONE CLOUD"
    if result:
        ticker_badge = f"<span class='status-pill pill-emerald'>{result['meta']['ticker']}</span>"
        reg_text = result["regime"]["regime"]
        reg_cls = "pill-rose" if result["regime"]["high_vol_regime"] else "pill-emerald"
        regime_badge = f"<span class='status-pill {reg_cls}'>{reg_text.upper()}</span>"
    else:
        ticker_badge = f"<span class='status-pill'>{ticker_query.upper()}</span>"
        regime_badge = "<span class='status-pill pill-amber'>AWAITING RUN</span>"

    st.markdown(
        f"""
        <div class="terminal-hero">
            <div>
                <div class="hero-kicker">◈ OBSIDIAN QUANT TERMINAL · MULTIMODAL PATCH-TFT</div>
                <div class="hero-title">Probabilistic Financial Forecasting & Risk Suite</div>
                <div class="hero-sub">
                    Variable Selection · PatchTST Self-Attention · FinBERT Cross-Attention · Split Conformal CQR
                </div>
            </div>
            <div class="pill-row">
                {ticker_badge}
                {regime_badge}
                <span class="status-pill pill-cyan">{mode_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "Probabilistic Forecast",
            "Deep Learning XAI",
            "Risk-Aware Backtest",
            "Benchmark & Ablation",
            "Experiment History",
        ]
    )

    quick_demo = False
    if not result:
        with tabs[0]:
            quick_demo = render_empty_workspace_cta()

    if run_clicked or quick_demo:
        active_query = "TCS" if quick_demo else ticker_query
        with st.spinner(f"Ingesting multimodal streams & training Patch-TFT for {active_query}..."):
            res = _api_post(
                "/api/forecast",
                {
                    "query": active_query,
                    "horizon": horizon,
                    "initial_capital": float(capital),
                    "epochs": epochs,
                    "use_finbert": use_finbert,
                },
                timeout=300,
            )
            if res:
                st.session_state["forecast_result"] = res
                st.rerun()

    if result:
        with tabs[0]:
            render_forecast_tab(result)
    with tabs[1]:
        if result:
            render_explainability_tab(result)
        else:
            st.info("Run a forecast first to inspect Variable Selection importances and Attention heatmaps.")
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

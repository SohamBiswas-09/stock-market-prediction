---
title: Multimodal Patch-TFT Stock Forecasting
emoji: 📈
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: M.Tech Multimodal Patch-TFT + FinBERT + Conformal CQR + Risk-Aware Backtesting
---

# 📈 Multimodal Patch-TFT: Probabilistic Stock Market Forecasting & Risk-Aware Backtesting Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Plotly%20Dashboard-ff4b4b.svg)](https://streamlit.io/)
[![Gravitas](https://img.shields.io/badge/GRAVITAS-Verified-2ea44f.svg)](.gravitas/config.json)

An **M.Tech-level Deep Learning research and engineering framework** for financial time-series forecasting, evolving a univariate Keras LSTM prototype into a **Multimodal, Regime-Aware, Probabilistic Deep Transformer** platform with **ProsusAI/FinBERT** cross-attention fusion, **Split Conformalized Quantile Regression (CQR)**, **Purged Walk-Forward Cross-Validation**, **Diebold-Mariano statistical significance testing**, **native Deep Learning Explainability (XAI)**, and **Risk-Aware Out-of-Sample Backtesting**.

---

## 📑 Table of Contents
1. [Executive Summary & Research Motivation](#1-executive-summary--research-motivation)
2. [B.Tech Baseline vs. M.Tech Research Upgrade](#2-btech-baseline-vs-mtech-research-upgrade)
3. [Deep Learning & System Architecture](#3-deep-learning--system-architecture)
4. [Mathematical Formulation](#4-mathematical-formulation)
5. [Multimodal Feature Engineering Catalog](#5-multimodal-feature-engineering-catalog)
6. [Validation, Ablation & Statistical Significance](#6-validation-ablation--statistical-significance)
7. [Risk-Aware Backtesting Engine](#7-risk-aware-backtesting-engine)
8. [Repository Structure](#8-repository-structure)
9. [FastAPI REST API Reference](#9-fastapi-rest-api-reference)
10. [Setup, Usage & Deployment](#10-setup-usage--deployment)
11. [GRAVITAS Reliability Runtime & Testing](#11-gravitas-reliability-runtime--testing)

---

## 1. Executive Summary & Research Motivation

Conventional student stock-prediction projects train a univariate LSTM on raw closing prices and report low MAPE. In quantitative finance, this suffers from four well-known methodological pitfalls:
1. **Non-Stationarity & Lag-1 Persistence Illusion:** Raw equity prices are non-stationary ($I(1)$); neural networks minimize MSE by echoing $P_{t-1}$, yielding deceptively high $R^2$ with near-50% directional accuracy.
2. **Look-Ahead & Scaling Leakage:** Fitting `MinMaxScaler` across the full or test dataset leaks future price extrema into model inputs.
3. **Unimodal Blindness & Overconfident Point Forecasts:** Price-only models ignore macroeconomic volatility regimes (VIX/NIFTY) and financial news catalysts, and output single point estimates with no uncertainty bounds.
4. **Unrealistic Backtesting:** Computing profit via greedy local min/max on *predicted* prices ignores transaction costs, slippage, position sizing, and drawdown risk.

This repository addresses every one of those gaps with a modular, reproducible, end-to-end **Multimodal Patch-TFT** system designed for both **M.Tech thesis evaluation** and **production-grade demonstration**.

---

## 2. B.Tech Baseline vs. M.Tech Research Upgrade

| Dimension | Legacy Implementation (`main`) | Upgraded M.Tech Platform (`mtech-multimodal-patch-tft`) |
|---|---|---|
| **Prediction Target** | Raw non-stationary `Close` price | Direct multi-horizon **cumulative log-returns** $\log(P_{t+h}/P_t)$ |
| **Deep Learning Model** | Univariate Keras `Sequential` Bi-LSTM trained only on `TCS.NS` | **Multimodal Patch-TFT** (PyTorch): VSN + PatchTST Embedding + Pre-Norm Multi-Head Self-Attention + **FinBERT Cross-Attention** |
| **NLP / Multimodality** | None | **ProsusAI/FinBERT** financial news sentiment stream + macro indices (`^NSEI`/`^GSPC`, `^INDIAVIX`/`^VIX`) |
| **Uncertainty Quantification** | None (point guess + ad-hoc 3-day MA smoother) | **Multi-Quantile Pinball Loss** (`P10/P50/P90`) + **Split Conformalized Quantile Regression (CQR)** |
| **Explainability (XAI)** | Black box | Native **Variable Selection Network (VSN)** feature importances + **Self-Attention** & **Cross-Attention** heatmaps |
| **Validation Rigor** | Single 80/20 split with test-scaler leakage | **Purged Walk-Forward CV** (`purge_gap >= horizon`) + strictly fold-isolated `RobustScaler` |
| **Baselines & Stats** | Single model, MAPE only | 6-model benchmark + ablation suite with **Diebold-Mariano (1995) HAC p-values** & **MLflow** tracking |
| **Trading Evaluation** | Greedy min/max on predicted prices (0% costs) | Out-of-sample **Risk-Aware Backtester** on actual prices (brokerage/STT, slippage, vol-targeting, stop-loss, Sharpe/Sortino/Calmar/MaxDD) |
| **Backend & Security** | Monolithic Streamlit app + plaintext MySQL passwords | Decoupled **FastAPI** + **SQLAlchemy ORM** + **`bcrypt` + JWT** auth + 5-tab **Streamlit + Plotly** dashboard |
| **Engineering Reliability** | No automated tests | **GRAVITAS** runtime (`.gravitas/` contract, validators, evidence ledger) + `pytest` suite |

---

## 3. Deep Learning & System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Multimodal Data & Feature Layer"]
        A["Yahoo Finance OHLCV<br/>+ Benchmark (NIFTY50 / S&P500)<br/>+ Volatility Index (India VIX / VIX)"] --> B["28 Strictly Causal Stationary Features<br/>(Log-Returns, RSI, MACD, BB, ATR, Vol, Regime)"]
        C["Live Financial News Headlines"] --> D["ProsusAI/FinBERT NLP Engine<br/>(Positive, Negative, Neutral, Polarity, 5d Momentum)"]
    end

    subgraph DL ["2. Multimodal Patch-TFT Deep Learning Core (PyTorch)"]
        B --> E["Variable Selection Network (VSN)<br/>[Native Feature Importance XAI]"]
        E --> F["Temporal Patch Embedding (PatchTST)<br/>patch_len=5, stride=5 + Sinusoidal PE"]
        F --> G["Pre-Norm Multi-Head Self-Attention<br/>Encoder Stack (2 Layers, 4 Heads)"]
        D --> H["Gated Residual Network (GRN)<br/>+ Temporal Patch Embedding"]
        G --> I["Multimodal Cross-Attention Fusion<br/>Market Queries -> FinBERT Keys/Values"]
        H --> I
        I --> J["Attention Pooling + Gated Residual Head<br/>Direct Multi-Horizon Quantiles (P10, P50, P90)"]
    end

    subgraph Calibration ["3. Probabilistic Calibration & Risk Engine"]
        J --> K["Split Conformal Quantile Calibrator (CQR)<br/>Calibrated 80% Prediction Cone"]
        K --> L["Risk-Aware Out-of-Sample Backtester<br/>Vol-Targeting + Regime Filter + Costs/Slippage"]
    end

    subgraph Serving ["4. Production Stack"]
        L --> M["FastAPI REST Backend<br/>(bcrypt + JWT + SQLAlchemy)"]
        M --> N["5-Tab Streamlit + Plotly Dashboard<br/>(Forecast, XAI, Backtest, Ablation, History)"]
    end
```

### Key Deep Learning Components (`src/models/`)
- **Gated Residual Network (`GatedResidualNetwork`):** GLU gating + ELU + LayerNorm + residual skip connections (Lim et al., *Temporal Fusion Transformers*, 2021).
- **Variable Selection Network (`VariableSelectionNetwork`):** Dynamically computes softmax feature weights $\alpha_t \in \Delta^{F-1}$ at every timestep to filter noisy technical indicators and provide built-in explainability.
- **Temporal Patch Embedding (`TemporalPatchEmbedding`):** Segments the 60-day lookback window into 12 non-overlapping 5-day patches (Nie et al., *PatchTST*, ICLR 2023), capturing local chart patterns while cutting self-attention complexity.
- **Multimodal Cross-Attention (`CrossAttentionFusion`):** Projects market temporal patches as Queries ($Q$) attending over FinBERT sentiment temporal patches as Keys/Values ($K, V$), toggled via `use_sentiment=False` for clean ablation studies.
- **Non-Crossing Monotonic Quantile Head:** Parameterizes `P10` and `P90` via `softplus` spreads around `P50` so $q_{0.10} \le q_{0.50} \le q_{0.90}$ holds by construction.

---

## 4. Mathematical Formulation

### Stationary Multi-Horizon Target
At anchor trading day $t$, for forecast horizons $h \in \{1, \dots, H\}$:
$$y_{t,h} = \ln\left(\frac{P_{t+h}}{P_t}\right)$$
Price trajectories are reconstructed via $\hat{P}_{t+h}^{(q)} = P_t \cdot \exp(\hat{y}_{t,h}^{(q)})$ for each quantile $q \in \{0.10, 0.50, 0.90\}$.

### Multi-Quantile Pinball Loss with Directional Penalty
$$\mathcal{L}(\hat{y}, y) = \frac{1}{|Q| H} \sum_{q \in Q} \sum_{h=1}^{H} \max\big(q(y_h - \hat{y}_h^{(q)}), (q - 1)(y_h - \hat{y}_h^{(q)})\big) + \lambda_{\text{dir}} \cdot \text{ReLU}\big(-\hat{y}_h^{(0.50)} \cdot y_h\big)$$

### Split Conformalized Quantile Regression (CQR)
Using held-out validation residuals $E_i = \max(\hat{q}_{0.10}(x_i) - y_i,\; y_i - \hat{q}_{0.90}(x_i))$ (Romano et al., NeurIPS 2019), we compute the finite-sample conformal quantile $\hat{Q}_{1-\alpha}$ and calibrate test intervals as $[\hat{q}_{0.10} - \hat{Q}_{1-\alpha},\; \hat{q}_{0.90} + \hat{Q}_{1-\alpha}]$ to guarantee nominal coverage (evaluated via **PICP** and **MPIW**).

### Statistical Significance: Diebold-Mariano Test
To test whether a model's forecast errors $e_1$ significantly beat a benchmark $e_2$ under squared-error loss $d_t = e_{1,t}^2 - e_{2,t}^2$, we compute the Diebold-Mariano statistic with a Bartlett-kernel Newey-West HAC variance estimator (`src/training/evaluate.py`).

---

## 5. Multimodal Feature Engineering Catalog

| Category | Features (`src/data/features.py` & `src/data/sentiment.py`) | Count |
|---|---|---|
| **Stationary Returns & Intraday** | `log_return_1d`, `log_return_5d`, `log_return_20d`, `hl_range_pct`, `oc_return_pct` | 5 |
| **Trend & Momentum** | `sma_ratio_10`, `sma_ratio_20`, `sma_ratio_50`, `ema_ratio_12_26`, `macd`, `macd_signal`, `macd_hist`, `rsi_14` | 8 |
| **Volatility & Mean Reversion** | `bb_position`, `bb_width`, `atr_pct_14`, `realized_vol_10`, `realized_vol_20`, `vol_ratio_10_20` | 6 |
| **Volume & Microstructure** | `volume_zscore_20`, `obv_pct_change_5` | 2 |
| **Macro & Market Regime** | `market_log_return_1d`, `relative_strength_5d`, `vix_level_norm`, `vix_change_5d`, `vol_regime_flag` | 5 |
| **Calendar Cyclical** | `dow_sin`, `dow_cos` | 2 |
| **FinBERT Sentiment Stream** | `sent_positive`, `sent_negative`, `sent_neutral`, `sent_polarity`, `sent_momentum_5d`, `sent_news_intensity` | 6 |
| **Total Multimodal Features** | | **34** |

---

## 6. Validation, Ablation & Statistical Significance

`src/training/walk_forward.py` implements **Purged Walk-Forward Cross-Validation**:
- Expanding training windows with a mandatory `purge_gap >= forecast_horizon` between Train $\to$ Val and Val $\to$ Test.
- `FoldScalers` (`RobustScaler`) are fit **exclusively** on the training slice of each fold (`tests/test_no_leakage.py` enforces this invariant).

`src/training/trainer.py` benchmarks **6 models** side-by-side (logged to **MLflow**):
1. **Multimodal Patch-TFT (Full):** Market + Macro + FinBERT Cross-Attention
2. **Patch-TFT (No Sentiment Ablation):** Unimodal ablation proving the marginal value of FinBERT fusion
3. **Attention-BiLSTM (Upgraded Legacy DL):** Direct deep-learning evolution of the original repo's Bi-LSTM
4. **LightGBM / HistGBM:** Strong gradient-boosted tree baseline
5. **Ridge Linear AR:** Regularized linear baseline
6. **Naive Random Walk:** Zero-return financial benchmark ($E[\Delta \ln P] = 0$)

---

## 7. Risk-Aware Backtesting Engine

`src/backtesting/engine.py` evaluates out-of-sample forecasts strictly on **actual realized market prices**:
- **Uncertainty-Aware Signal:** Requires positive median return (`P50 > threshold`) and favorable signal-to-spread ratio `P50 / (P90 - P10)`.
- **Volatility-Targeted Sizing:** $w_t = \min(w_{\max}, \sigma_{\text{target}} / \hat{\sigma}_{20d})$, scaled down by $0.60\times$ during detected high-volatility stress regimes.
- **Execution Friction & Protection:** Deducts brokerage/STT (`10 bps`) + slippage (`5 bps`) on every weight change, enforces a `5%` per-trade stop-loss, and earns the risk-free rate on uninvested cash.
- **Institutional Metrics:** Total Return, Alpha vs. Buy-and-Hold, CAGR, **Sharpe Ratio**, **Sortino Ratio**, **Calmar Ratio**, **Max Drawdown**, Win Rate, and Profit Factor.

---

## 8. Repository Structure

```text
SMP/
├── config/
│   └── settings.py                 # Centralized Pydantic config (DL hyperparams, DB, JWT, risk)
├── src/
│   ├── data/
│   │   ├── market_data.py          # yfinance OHLCV + NIFTY/S&P500 + VIX + news ingestion & cache
│   │   ├── features.py             # 28 causal stationary indicators + volatility regime classifier
│   │   ├── sentiment.py            # ProsusAI/FinBERT scorer + causal alignment + offline fallback
│   │   └── dataset.py              # Fold-isolated RobustScaler & PyTorch sliding-window Dataset
│   ├── models/
│   │   ├── layers.py               # GRN, VSN, PatchEmbedding, PreNormTransformer, CrossAttention
│   │   ├── multimodal_transformer.py # MultimodalPatchTFT with monotonic multi-quantile head
│   │   ├── losses.py               # MultiQuantilePinballLoss + Split Conformal (CQR) calibrator
│   │   └── baselines.py            # Attention-BiLSTM, LightGBM/HistGBM, Ridge AR, Random Walk
│   ├── training/
│   │   ├── walk_forward.py         # PurgedWalkForwardSplitter (zero look-ahead leakage)
│   │   ├── evaluate.py             # RMSE, MAE, DirAcc, Pinball, PICP, MPIW, Diebold-Mariano HAC
│   │   └── trainer.py              # Training loop (AdamW, CosineAnnealing, EarlyStop) + Ablation
│   ├── backtesting/
│   │   └── engine.py               # RiskAwareBacktester (costs, slippage, vol-targeting, stop-loss)
│   └── utils/
│       ├── ticker_resolver.py      # NSE/BSE/US company-to-ticker resolver + currency symbols
│       └── explainability.py       # VSN feature importance + Self/Cross-Attention heatmap extractor
├── backend/
│   ├── database.py                 # SQLAlchemy ORM (SQLite default; MySQL/Postgres via DATABASE_URL)
│   ├── auth.py                     # bcrypt password hashing + JWT bearer token auth
│   ├── schemas.py                  # Pydantic request/response contracts
│   └── main.py                     # FastAPI REST API server
├── frontend/
│   └── app.py                      # 5-tab interactive Streamlit + Plotly analytics dashboard
├── scripts/
│   ├── train_benchmark.py          # CLI for walk-forward ablation & MLflow experiment logging
│   └── run_all.ps1                 # One-command launcher for FastAPI + Streamlit (Windows)
├── tests/                          # Automated pytest suite (leakage, model, backtester, API)
├── .gravitas/                      # GRAVITAS reliability runtime config, contract & verify runner
├── .agents/rules/gravitas.md       # Workspace rule enforcing GRAVITAS verification invariants
├── pyproject.toml                  # Project & pytest metadata
├── requirements.txt                # Clean pinned/bounded dependencies
├── Dockerfile                      # Production Python 3.11 container image
└── compose.yaml                    # Multi-service Docker Compose (FastAPI + Streamlit)
```

---

## 9. FastAPI REST API Reference

Interactive Swagger docs are available at `http://127.0.0.1:8000/docs` when running the backend.

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | Public | Service health check |
| `POST` | `/auth/register` | Public | Register user (`bcrypt` hashed) & return JWT |
| `POST` | `/auth/login` | Public | Authenticate user & return JWT |
| `POST` | `/api/resolve-ticker` | Public | Resolve company name (e.g., `TCS`, `NVIDIA`) to Yahoo Finance ticker |
| `POST` | `/api/forecast` | Bearer JWT | Run full Multimodal Patch-TFT + FinBERT + CQR + XAI + Risk-Aware Backtest |
| `POST` | `/api/benchmark` | Bearer JWT | Run Purged Walk-Forward 6-model benchmark & ablation study |
| `GET` | `/api/history` | Bearer JWT | Fetch authenticated user's persisted forecast & backtest runs |

---

## 10. Setup, Usage & Deployment

### 1. Environment Setup (Python 3.11 + `uv`)
```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```
*(For local NVIDIA CUDA GPU acceleration, remove `--extra-index-url https://download.pytorch.org/whl/cpu`.)*

### 2. Optional Environment Configuration
Copy `.env.example` to `.env` if you want to customize `DATABASE_URL` (e.g., MySQL/PostgreSQL instead of default SQLite) or `JWT_SECRET_KEY`.

### 3. Launch Full Application (FastAPI + Streamlit)
```powershell
.\scripts\run_all.ps1
```
- **Dashboard:** `http://127.0.0.1:8501`
- **API Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Walk-Forward Benchmark & Ablation CLI (for Thesis Tables)
```powershell
.venv\Scripts\python.exe scripts\train_benchmark.py --ticker TCS.NS --splits 3 --horizon 10 --mlflow
```
To inspect logged MLflow experiments:
```powershell
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri artifacts/mlruns
```

### 5. Docker Compose Deployment
```bash
docker compose up --build
```

---

## 11. GRAVITAS Reliability Runtime & Testing

This repository integrates the **GRAVITAS Engineering Reliability Runtime** (`.gravitas/config.json`, `.gravitas/sessions/mtech-baseline/contract.json`, and `.agents/rules/gravitas.md`) to guarantee that all model, pipeline, and API modifications are verified by executable evidence.

Run the full Gravitas verification suite:
```powershell
.venv\Scripts\python.exe .gravitas\scripts\verify.py
```
This runs:
1. **`pytest-unit-integration`:** Zero-leakage walk-forward & scaler tests, Multimodal Patch-TFT forward/monotonicity/conformal/XAI tests, Risk-Aware Backtester & Diebold-Mariano tests, and FastAPI `bcrypt` + JWT auth tests.
2. **`python-syntax-compile`:** Full bytecode compilation check across `config`, `src`, `backend`, `frontend`, and `scripts`.

---

## ⚠️ Disclaimer
This software is developed strictly for **academic research and educational purposes (M.Tech thesis/project)**. Financial markets are inherently stochastic; model forecasts and backtested results do not constitute financial or investment advice.

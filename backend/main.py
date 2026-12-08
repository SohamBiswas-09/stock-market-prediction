from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from backend.database import ForecastHistory, User, get_db, init_db
from backend.schemas import (
    AuthRequest,
    BenchmarkRequest,
    ForecastRequest,
    ResolveTickerRequest,
    TokenResponse,
)
from src.training.trainer import run_benchmark_and_ablation, run_full_forecast_pipeline
from src.utils.ticker_resolver import resolve_company_to_ticker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="M.Tech Multimodal Patch-TFT Stock Forecasting API",
    description="Probabilistic Multimodal Deep Transformer (Patch-TFT + FinBERT + Conformal CQR) & Risk-Aware Backtesting API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "multimodal-patch-tft-api", "version": "2.0.0"}


@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(req: AuthRequest, db: Session = Depends(get_db)):
    username = req.username.strip().lower()
    existing = db.query(User).filter(User.username == username).first()
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already exists.")

    user = User(username=username, password_hash=hash_password(req.password))
    db.add(user)
    db.commit()
    token = create_access_token(username)
    return TokenResponse(access_token=token, username=username)


@app.post("/auth/login", response_model=TokenResponse)
def login(req: AuthRequest, db: Session = Depends(get_db)):
    username = req.username.strip().lower()
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password.")
    token = create_access_token(username)
    return TokenResponse(access_token=token, username=username)


@app.post("/api/resolve-ticker")
def resolve_ticker(req: ResolveTickerRequest):
    ticker = resolve_company_to_ticker(req.query)
    if not ticker:
        raise HTTPException(status_code=404, detail=f"Could not resolve ticker for '{req.query}'.")
    return {"query": req.query, "ticker": ticker}


@app.post("/api/forecast")
def forecast(
    req: ForecastRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    ticker = resolve_company_to_ticker(req.query)
    if not ticker:
        raise HTTPException(status_code=404, detail=f"Could not resolve ticker for '{req.query}'.")

    try:
        result = run_full_forecast_pipeline(
            ticker=ticker,
            horizon=req.horizon,
            initial_capital=req.initial_capital,
            epochs=req.epochs,
            use_finbert=req.use_finbert,
            period_years=req.period_years,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecasting pipeline failed: {exc}") from exc

    # Persist run summary to user history
    final_row = result["forecast"][-1]
    bt_metrics = result["backtest"]["metrics"]
    record = ForecastHistory(
        username=current_user.username,
        company_name=str(result["meta"]["company_name"]),
        ticker=ticker,
        horizon_days=req.horizon,
        last_close=float(result["last_close"]),
        predicted_end_p50=float(final_row["p50_price"]),
        expected_return_pct=float(final_row["expected_return_pct"]),
        initial_capital=float(req.initial_capital),
        backtest_final_equity=float(bt_metrics["final_equity"]),
        backtest_sharpe=float(bt_metrics["sharpe_ratio"]),
        market_regime=str(result["regime"]["regime"]),
        sentiment_polarity=float(result["sentiment"]["latest_polarity"]),
    )
    db.add(record)
    db.commit()
    return result


@app.post("/api/benchmark")
def benchmark(
    req: BenchmarkRequest,
    _current_user: User = Depends(get_current_user),
):
    ticker = resolve_company_to_ticker(req.query)
    if not ticker:
        raise HTTPException(status_code=404, detail=f"Could not resolve ticker for '{req.query}'.")

    try:
        return run_benchmark_and_ablation(
            ticker=ticker,
            horizon=req.horizon,
            n_splits=req.n_splits,
            epochs=req.epochs,
            use_finbert=req.use_finbert,
            log_mlflow=req.log_mlflow,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc


@app.get("/api/history")
def get_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(ForecastHistory)
        .filter(ForecastHistory.username == current_user.username)
        .order_by(ForecastHistory.id.desc())
        .limit(50)
        .all()
    )
    return {
        "username": current_user.username,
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

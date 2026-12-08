from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import settings
from src.utils.ticker_resolver import get_currency_symbol, get_market_benchmark_tickers


def _normalize_yf_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by newer yfinance versions."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [col[0] for col in out.columns]
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def fetch_ohlcv(
    ticker: str,
    period_years: int = 6,
    use_cache: bool = True,
    cache_ttl_hours: int = 6,
) -> pd.DataFrame:
    """Fetch daily OHLCV data for a ticker with local parquet/csv caching."""
    safe_name = ticker.replace("^", "IDX_").replace(".", "_").replace("/", "_")
    cache_path = settings.cache_dir / f"{safe_name}_{period_years}y.csv"

    if use_cache and cache_path.exists():
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        if datetime.now() - mtime < timedelta(hours=cache_ttl_hours):
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if not cached.empty:
                return cached

    end_dt = datetime.today()
    start_dt = end_dt - timedelta(days=int(period_years * 365.25))
    raw = yf.download(
        ticker,
        start=start_dt.strftime("%Y-%m-%d"),
        end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )
    df = _normalize_yf_dataframe(raw)
    if df.empty:
        raise ValueError(f"No historical OHLCV data returned for ticker '{ticker}'.")

    expected = ["Open", "High", "Low", "Close", "Volume"]
    for col in expected:
        if col not in df.columns:
            df[col] = df["Close"] if col != "Volume" else 0.0
    df = df[expected].ffill().dropna()

    if use_cache:
        df.to_csv(cache_path)
    return df


def fetch_multimodal_market_bundle(
    ticker: str,
    period_years: int = 6,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Fetch target stock OHLCV aligned with regional market index (NIFTY 50 / S&P 500)
    and volatility index (India VIX / CBOE VIX).
    """
    stock_df = fetch_ohlcv(ticker, period_years=period_years, use_cache=use_cache)
    index_ticker, vix_ticker = get_market_benchmark_tickers(ticker)

    # Fetch benchmark index safely
    try:
        idx_df = fetch_ohlcv(index_ticker, period_years=period_years, use_cache=use_cache)
        stock_df["Market_Close"] = idx_df["Close"].reindex(stock_df.index).ffill().bfill()
    except Exception:
        stock_df["Market_Close"] = stock_df["Close"]

    # Fetch volatility index safely
    try:
        vix_df = fetch_ohlcv(vix_ticker, period_years=period_years, use_cache=use_cache)
        stock_df["VIX_Close"] = vix_df["Close"].reindex(stock_df.index).ffill().bfill()
    except Exception:
        # Fallback: realized 20-day annualized volatility scaled to VIX-like percentage
        ret = np.log(stock_df["Close"] / stock_df["Close"].shift(1)).fillna(0.0)
        stock_df["VIX_Close"] = (ret.rolling(20).std().bfill() * np.sqrt(252) * 100.0).clip(8.0, 80.0)

    # Currency & metadata
    currency_code = "INR" if (ticker.upper().endswith(".NS") or ticker.upper().endswith(".BO")) else "USD"
    company_long_name = ticker
    try:
        info = yf.Ticker(ticker).info or {}
        currency_code = info.get("currency", currency_code)
        company_long_name = info.get("shortName") or info.get("longName") or ticker
    except Exception:
        pass

    meta = {
        "ticker": ticker,
        "company_name": company_long_name,
        "currency_code": currency_code,
        "currency_symbol": get_currency_symbol(currency_code),
        "market_index": index_ticker,
        "vix_index": vix_ticker,
    }
    return stock_df, meta


def fetch_recent_news(ticker: str, max_items: int = 20) -> List[Dict[str, str]]:
    """Fetch recent news headlines from Yahoo Finance for FinBERT sentiment analysis."""
    items: List[Dict[str, str]] = []
    try:
        raw_news = yf.Ticker(ticker).news or []
        for entry in raw_news[:max_items]:
            content = entry.get("content", entry)
            title = content.get("title") or entry.get("title") or ""
            summary = content.get("summary") or ""
            pub_date = content.get("pubDate") or entry.get("providerPublishTime")
            if isinstance(pub_date, (int, float)):
                dt_str = datetime.utcfromtimestamp(pub_date).strftime("%Y-%m-%d")
            elif isinstance(pub_date, str) and len(pub_date) >= 10:
                dt_str = pub_date[:10]
            else:
                dt_str = datetime.today().strftime("%Y-%m-%d")
            if title.strip():
                items.append(
                    {
                        "date": dt_str,
                        "title": title.strip(),
                        "summary": summary.strip(),
                        "text": f"{title.strip()}. {summary.strip()}".strip(),
                    }
                )
    except Exception:
        pass
    return items

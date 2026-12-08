from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str


class ResolveTickerRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=128)


class ForecastRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=128, description="Company name or Yahoo Finance ticker")
    horizon: int = Field(default=10, ge=3, le=30)
    initial_capital: float = Field(default=100_000.0, ge=1_000.0, le=100_000_000.0)
    epochs: int = Field(default=15, ge=3, le=60)
    use_finbert: bool = Field(default=True)
    period_years: int = Field(default=5, ge=2, le=10)


class BenchmarkRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=128)
    horizon: int = Field(default=10, ge=3, le=20)
    n_splits: int = Field(default=3, ge=2, le=5)
    epochs: int = Field(default=10, ge=3, le=40)
    use_finbert: bool = Field(default=False)
    log_mlflow: bool = Field(default=True)

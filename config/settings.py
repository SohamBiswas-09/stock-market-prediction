from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Centralized configuration for the Multimodal Patch-TFT Forecasting System."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    models_dir: Path = ROOT_DIR / "artifacts" / "models"
    cache_dir: Path = ROOT_DIR / "artifacts" / "cache"
    mlruns_dir: Path = ROOT_DIR / "artifacts" / "mlruns"

    # Database (SQLite by default for zero-friction local execution; supports MySQL/PostgreSQL via DATABASE_URL)
    database_url: str = f"sqlite:///{(ROOT_DIR / 'artifacts' / 'smp.db').as_posix()}"

    # Security / Auth
    jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "change-me-in-production-mtech-smp-secret-key-2026")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24

    # API
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    # Deep Learning Hyperparameters (CPU-friendly defaults; auto-uses CUDA if available)
    seq_len: int = 60
    forecast_horizon: int = 10
    patch_len: int = 5
    patch_stride: int = 5
    d_model: int = 64
    n_heads: int = 4
    n_encoder_layers: int = 2
    dropout: float = 0.15
    quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90)

    # Training
    batch_size: int = 32
    max_epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    walk_forward_splits: int = 3
    purge_gap_days: int = 5
    random_seed: int = 42

    # Sentiment (FinBERT)
    enable_finbert: bool = True
    finbert_model_name: str = "ProsusAI/finbert"

    # Risk-Aware Backtesting Defaults
    transaction_cost_bps: float = 10.0  # 0.10% brokerage + STT/fees per side
    slippage_bps: float = 5.0           # 0.05% market impact slippage per side
    target_annual_vol: float = 0.18     # 18% volatility targeting
    max_leverage: float = 1.0
    stop_loss_pct: float = 0.05         # 5% per-trade stop-loss
    risk_free_rate: float = 0.06        # 6% annual risk-free rate (India T-bill proxy)

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mlruns_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

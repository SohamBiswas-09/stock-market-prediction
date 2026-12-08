from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor


class AttentionBiLSTMBaseline(nn.Module):
    """
    Upgraded Attention-BiLSTM baseline (direct evolution of the original repo's Bi-LSTM),
    predicting multi-horizon quantiles on stationary returns for fair thesis comparison.
    """

    def __init__(
        self,
        n_features: int,
        horizon: int = 10,
        hidden_dim: int = 64,
        n_quantiles: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.bilstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn_score = nn.Linear(hidden_dim * 2, 1)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * n_quantiles),
        )

    def forward(self, x_market: torch.Tensor, x_sentiment: Optional[torch.Tensor] = None) -> torch.Tensor:
        out, _ = self.bilstm(x_market)  # (B, L, 2H)
        weights = F.softmax(self.attn_score(out), dim=1)
        context = self.norm((out * weights).sum(dim=1))
        raw_q = self.head(context).view(-1, self.horizon, self.n_quantiles)
        if self.n_quantiles == 3:
            q_med = raw_q[:, :, 1:2]
            lo = F.softplus(raw_q[:, :, 0:1]) + 1e-4
            hi = F.softplus(raw_q[:, :, 2:3]) + 1e-4
            return torch.cat([q_med - lo, q_med, q_med + hi], dim=-1)
        return raw_q


def _flatten_last_k(x_market: np.ndarray, k: int = 10) -> np.ndarray:
    """Flatten the most recent k timesteps + summary statistics for tabular baselines."""
    recent = x_market[:, -k:, :].reshape(x_market.shape[0], -1)
    means = x_market.mean(axis=1)
    stds = x_market.std(axis=1)
    return np.concatenate([recent, means, stds], axis=1)


class NaiveRandomWalkBaseline:
    """Strongest classical baseline in finance: E[log(P_{t+h}/P_t)] = 0."""

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "NaiveRandomWalkBaseline":
        self.horizon = y_train.shape[1]
        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return np.zeros((x_test.shape[0], self.horizon), dtype=np.float64)


class RidgeLinearBaseline:
    """Regularized linear autoregressive baseline on engineered features."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.model = Ridge(alpha=alpha)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "RidgeLinearBaseline":
        self.model.fit(_flatten_last_k(x_train), y_train)
        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return self.model.predict(_flatten_last_k(x_test))


class GradientBoostingBaseline:
    """Gradient-Boosted Decision Trees baseline (LightGBM if available, else HistGradientBoosting)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        try:
            from lightgbm import LGBMRegressor

            base = LGBMRegressor(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                subsample_for_bin=2000,
                random_state=random_state,
                verbose=-1,
            )
            self.name = "LightGBM"
        except Exception:
            base = HistGradientBoostingRegressor(
                max_iter=120,
                learning_rate=0.05,
                max_leaf_nodes=15,
                random_state=random_state,
            )
            self.name = "HistGBM"
        self.model = MultiOutputRegressor(base)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "GradientBoostingBaseline":
        self.model.fit(_flatten_last_k(x_train), y_train)
        return self

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return self.model.predict(_flatten_last_k(x_test))

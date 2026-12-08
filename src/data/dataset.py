from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

from src.data.features import FEATURE_COLUMNS
from src.data.sentiment import SENTIMENT_COLUMNS


@dataclass
class FoldScalers:
    """Strictly fold-local scalers to guarantee zero look-ahead / data leakage."""

    market_scaler: RobustScaler
    sentiment_scaler: RobustScaler
    target_mean: float
    target_std: float

    @classmethod
    def fit(
        cls,
        market_train: np.ndarray,
        sent_train: np.ndarray,
        target_train: np.ndarray,
    ) -> "FoldScalers":
        m_scaler = RobustScaler()
        s_scaler = RobustScaler()
        m_scaler.fit(market_train)
        s_scaler.fit(sent_train)
        t_mean = float(np.mean(target_train))
        t_std = float(np.std(target_train) + 1e-6)
        return cls(
            market_scaler=m_scaler,
            sentiment_scaler=s_scaler,
            target_mean=t_mean,
            target_std=t_std,
        )

    def transform_market(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.market_scaler.transform(x), -8.0, 8.0)

    def transform_sentiment(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.sentiment_scaler.transform(x), -8.0, 8.0)

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        return (y - self.target_mean) / self.target_std

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * self.target_std + self.target_mean


class MultimodalTimeSeriesDataset(Dataset):
    """
    Sliding-window PyTorch Dataset for multimodal forecasting.

    Inputs at anchor index t:
      - x_market:    (seq_len, n_market_features) ending at t
      - x_sentiment: (seq_len, n_sentiment_features) ending at t
    Target:
      - y_cum_log_ret: (horizon,) cumulative log-returns log(Close_{t+h} / Close_t) for h=1..H
    """

    def __init__(
        self,
        market_scaled: np.ndarray,
        sent_scaled: np.ndarray,
        close_prices: np.ndarray,
        seq_len: int,
        horizon: int,
        scalers: FoldScalers,
    ) -> None:
        self.seq_len = seq_len
        self.horizon = horizon
        self.scalers = scalers

        n = len(close_prices)
        xs_m, xs_s, ys, anchor_idx = [], [], [], []
        for t in range(seq_len - 1, n - horizon):
            start = t - seq_len + 1
            future_closes = close_prices[t + 1 : t + 1 + horizon]
            cum_log_ret = np.log(future_closes / (close_prices[t] + 1e-8))
            xs_m.append(market_scaled[start : t + 1])
            xs_s.append(sent_scaled[start : t + 1])
            ys.append(scalers.transform_target(cum_log_ret))
            anchor_idx.append(t)

        self.x_market = torch.tensor(np.asarray(xs_m, dtype=np.float32))
        self.x_sentiment = torch.tensor(np.asarray(xs_s, dtype=np.float32))
        self.y = torch.tensor(np.asarray(ys, dtype=np.float32))
        self.anchor_indices = np.asarray(anchor_idx, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x_market[idx], self.x_sentiment[idx], self.y[idx]


def prepare_arrays(
    featured_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Extract aligned numpy arrays (market_features, sentiment_features, close_prices, dates)."""
    common_idx = featured_df.index.intersection(sentiment_df.index)
    f_df = featured_df.loc[common_idx]
    s_df = sentiment_df.loc[common_idx]
    market = f_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    sentiment = s_df[SENTIMENT_COLUMNS].to_numpy(dtype=np.float32)
    closes = f_df["Close"].to_numpy(dtype=np.float64)
    return market, sentiment, closes, common_idx

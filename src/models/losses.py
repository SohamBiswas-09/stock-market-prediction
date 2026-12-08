from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class MultiQuantilePinballLoss(nn.Module):
    """
    Pinball (Quantile) Loss + lightweight directional-sign auxiliary penalty.
    Trains the network to output calibrated conditional distributions (P10, P50, P90).
    """

    def __init__(
        self,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        directional_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.register_buffer("quantiles", torch.tensor(quantiles, dtype=torch.float32).view(1, 1, -1))
        self.directional_weight = directional_weight

    def forward(self, pred_quantiles: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_quantiles: (B, H, Q)
            target:         (B, H)
        """
        target_exp = target.unsqueeze(-1)  # (B, H, 1)
        errors = target_exp - pred_quantiles
        pinball = torch.maximum(self.quantiles * errors, (self.quantiles - 1.0) * errors)
        loss = pinball.mean()

        if self.directional_weight > 0.0 and pred_quantiles.size(-1) >= 2:
            median_pred = pred_quantiles[:, :, pred_quantiles.size(-1) // 2]
            # Smooth directional agreement loss: encourages same sign as true log-return
            dir_penalty = torch.relu(-(median_pred * target)).mean()
            loss = loss + self.directional_weight * dir_penalty

        return loss


class ConformalQuantileCalibrator:
    """
    Split Conformalized Quantile Regression (CQR, Romano et al., NeurIPS 2019).
    Calibrates raw [P10, P90] intervals using out-of-sample validation conformity scores
    to provide distribution-free finite-sample coverage guarantees.
    """

    def __init__(self, alpha: float = 0.20) -> None:
        self.alpha = alpha  # 0.20 -> target 80% coverage for [P10, P90]
        self.q_hat: Optional[np.ndarray] = None  # shape (horizon,)

    def fit(self, y_val: np.ndarray, q_low_val: np.ndarray, q_high_val: np.ndarray) -> "ConformalQuantileCalibrator":
        """
        Args:
            y_val, q_low_val, q_high_val: arrays of shape (N_val, horizon)
        """
        scores = np.maximum(q_low_val - y_val, y_val - q_high_val)  # (N_val, H)
        n = scores.shape[0]
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / max(1, n))
        self.q_hat = np.quantile(scores, level, axis=0)
        return self

    def calibrate(
        self,
        q_low: np.ndarray,
        q_high: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.q_hat is None:
            return q_low, q_high
        return q_low - self.q_hat, q_high + self.q_hat

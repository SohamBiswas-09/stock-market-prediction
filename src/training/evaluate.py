from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred_median: np.ndarray,
    y_pred_low: Optional[np.ndarray] = None,
    y_pred_high: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute M.Tech-grade point, directional, and probabilistic forecasting metrics
    on out-of-sample cumulative log-returns.
    """
    err = y_true - y_pred_median
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    # Directional accuracy (sign agreement on non-zero true returns)
    non_zero = np.abs(y_true) > 1e-8
    if np.any(non_zero):
        dir_acc = float(np.mean(np.sign(y_true[non_zero]) == np.sign(y_pred_median[non_zero])) * 100.0)
    else:
        dir_acc = 50.0

    # Horizon-1 (next-day) and final-horizon directional accuracy
    h1_acc = float(np.mean(np.sign(y_true[:, 0]) == np.sign(y_pred_median[:, 0])) * 100.0)
    h_end_acc = float(np.mean(np.sign(y_true[:, -1]) == np.sign(y_pred_median[:, -1])) * 100.0)

    metrics: Dict[str, float] = {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "directional_accuracy_pct": round(dir_acc, 2),
        "h1_directional_acc_pct": round(h1_acc, 2),
        "h_end_directional_acc_pct": round(h_end_acc, 2),
    }

    if y_pred_low is not None and y_pred_high is not None:
        # Pinball loss averaged across (0.10, 0.50, 0.90)
        def _pinball(y: np.ndarray, q_hat: np.ndarray, q: float) -> float:
            d = y - q_hat
            return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))

        pinball = (
            _pinball(y_true, y_pred_low, 0.10)
            + _pinball(y_true, y_pred_median, 0.50)
            + _pinball(y_true, y_pred_high, 0.90)
        ) / 3.0

        # PICP: Prediction Interval Coverage Probability (target ~80% for [P10, P90])
        covered = (y_true >= y_pred_low) & (y_true <= y_pred_high)
        picp = float(np.mean(covered) * 100.0)
        mpiw = float(np.mean(y_pred_high - y_pred_low))

        metrics["pinball_loss"] = round(pinball, 6)
        metrics["picp_80_pct"] = round(picp, 2)
        metrics["mpiw"] = round(mpiw, 6)

    return metrics


def diebold_mariano_test(
    e_model: np.ndarray,
    e_benchmark: np.ndarray,
    h: int = 1,
) -> Tuple[float, float]:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy under squared-error loss.
    Uses Newey-West HAC variance estimator for multi-step forecast horizons.

    Returns:
        (dm_statistic, two_sided_p_value)
        Negative DM stat means `e_model` has lower squared error than `e_benchmark`.
    """
    d = (e_model.ravel() ** 2) - (e_benchmark.ravel() ** 2)
    n = len(d)
    if n < 5:
        return 0.0, 1.0

    mean_d = float(np.mean(d))
    centered = d - mean_d
    gamma_0 = float(np.dot(centered, centered) / n)

    var_d = gamma_0
    max_lag = min(max(0, h - 1), n - 2)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)  # Bartlett kernel
        gamma_k = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var_d += 2.0 * weight * gamma_k

    if var_d <= 1e-16:
        return 0.0, 1.0

    dm_stat = mean_d / np.sqrt(var_d / n)
    p_value = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
    return round(float(dm_stat), 4), round(p_value, 4)

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.engine import RiskAwareBacktester
from src.training.evaluate import compute_forecast_metrics, diebold_mariano_test


def test_risk_aware_backtester_metrics_and_costs():
    dates = pd.bdate_range("2025-01-01", periods=60)
    closes = 100.0 * np.exp(np.cumsum(np.full(60, 0.002)))
    vol = np.full(60, 0.18)
    regime = np.zeros(60)
    q10 = np.full(60, -0.005)
    q50 = np.full(60, 0.01)
    q90 = np.full(60, 0.025)

    bt = RiskAwareBacktester(initial_capital=100_000.0, transaction_cost_bps=10.0, slippage_bps=5.0)
    res = bt.run(dates, closes, vol, regime, q10, q50, q90)

    assert res.metrics["final_equity"] > 100_000.0
    assert res.metrics["sharpe_ratio"] > 0.0
    assert res.metrics["max_drawdown_pct"] <= 0.0
    assert len(res.equity_curve) == 59


def test_metrics_and_diebold_mariano():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 0.02, size=(80, 5))
    good_pred = y_true * 0.6 + rng.normal(0.0, 0.005, size=(80, 5))
    bad_pred = rng.normal(0.0, 0.04, size=(80, 5))

    m = compute_forecast_metrics(y_true, good_pred, good_pred - 0.02, good_pred + 0.02)
    assert m["directional_accuracy_pct"] > 60.0
    assert "pinball_loss" in m and "picp_80_pct" in m

    dm_stat, p_val = diebold_mariano_test(y_true[:, 0] - good_pred[:, 0], y_true[:, 0] - bad_pred[:, 0], h=1)
    assert dm_stat < 0.0  # good_pred has significantly lower error than bad_pred
    assert p_val < 0.05

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import settings


@dataclass
class BacktestResult:
    metrics: Dict[str, float]
    equity_curve: List[Dict[str, object]]
    trades: List[Dict[str, object]]


class RiskAwareBacktester:
    """
    Out-of-sample risk-aware financial backtester.

    Replaces naive future-price local min/max heuristics with realistic execution:
      - Evaluates signals strictly on ACTUAL realized out-of-sample returns
      - Uncertainty-adjusted signal threshold using P50 median & [P10, P90] spread
      - Volatility-targeted position sizing (reduced in high-vol regimes)
      - Transaction costs (brokerage + STT) and market-impact slippage on turnover
      - Per-position stop-loss protection
      - Institutional metrics: Sharpe, Sortino, Calmar, Max Drawdown, Win Rate, Profit Factor
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        transaction_cost_bps: float = settings.transaction_cost_bps,
        slippage_bps: float = settings.slippage_bps,
        target_annual_vol: float = settings.target_annual_vol,
        max_leverage: float = settings.max_leverage,
        stop_loss_pct: float = settings.stop_loss_pct,
        risk_free_rate: float = settings.risk_free_rate,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cost_rate = (transaction_cost_bps + slippage_bps) / 10_000.0
        self.target_annual_vol = target_annual_vol
        self.max_leverage = max_leverage
        self.stop_loss_pct = stop_loss_pct
        self.risk_free_rate = risk_free_rate

    def run(
        self,
        dates: pd.DatetimeIndex,
        actual_closes: np.ndarray,
        realized_vol_20d: np.ndarray,
        high_vol_regime: np.ndarray,
        pred_ret_q10: np.ndarray,
        pred_ret_q50: np.ndarray,
        pred_ret_q90: np.ndarray,
        entry_threshold: float = 0.002,
    ) -> BacktestResult:
        """
        Simulate daily long/cash portfolio allocation across the out-of-sample test window.
        """
        n = len(actual_closes)
        if n < 5:
            raise ValueError("Need at least 5 out-of-sample days to run backtest.")

        equity = self.initial_capital
        bh_equity = self.initial_capital
        prev_weight = 0.0
        entry_price = 0.0
        entry_date = None

        strat_returns: List[float] = []
        bh_returns: List[float] = []
        equity_curve: List[Dict[str, object]] = []
        trades: List[Dict[str, object]] = []

        peak_equity = equity
        bh_peak = bh_equity

        for i in range(n - 1):
            price_t = float(actual_closes[i])
            price_next = float(actual_closes[i + 1])
            actual_daily_ret = (price_next / (price_t + 1e-8)) - 1.0

            # Compute uncertainty-aware signal from forecast distribution at day i
            med_ret = float(pred_ret_q50[i])
            spread = max(1e-4, float(pred_ret_q90[i] - pred_ret_q10[i]))
            signal_snr = med_ret / spread

            # Volatility-targeted position size
            ann_vol = max(0.08, float(realized_vol_20d[i]))
            raw_size = min(self.max_leverage, self.target_annual_vol / ann_vol)
            if high_vol_regime[i] > 0.5:
                raw_size *= 0.60  # Risk-off de-leveraging during volatility stress regimes

            # Entry / Exit rule
            if med_ret > entry_threshold and signal_snr > 0.05:
                target_weight = round(float(np.clip(raw_size, 0.15, self.max_leverage)), 3)
            else:
                target_weight = 0.0

            # Stop-loss check if currently holding a position
            if prev_weight > 0.0 and entry_price > 0.0:
                drawdown_from_entry = (price_t - entry_price) / entry_price
                if drawdown_from_entry <= -self.stop_loss_pct:
                    target_weight = 0.0

            # Transaction cost + slippage on weight turnover
            turnover = abs(target_weight - prev_weight)
            tc_cost = turnover * self.cost_rate

            # Track trade entry/exit events
            if prev_weight == 0.0 and target_weight > 0.0:
                entry_price = price_t
                entry_date = dates[i]
            elif prev_weight > 0.0 and target_weight == 0.0 and entry_price > 0.0:
                trade_pnl_pct = ((price_t - entry_price) / entry_price) - 2.0 * self.cost_rate
                trades.append(
                    {
                        "entry_date": entry_date.strftime("%Y-%m-%d") if entry_date is not None else "",
                        "exit_date": dates[i].strftime("%Y-%m-%d"),
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(price_t, 2),
                        "return_pct": round(trade_pnl_pct * 100.0, 2),
                        "position_weight": round(prev_weight, 2),
                    }
                )
                entry_price = 0.0
                entry_date = None

            # Realized next-day portfolio return (invested portion + risk-free cash yield on uninvested capital)
            daily_rf = self.risk_free_rate / 252.0
            port_ret = target_weight * actual_daily_ret + (1.0 - target_weight) * daily_rf - tc_cost

            equity *= 1.0 + port_ret
            bh_equity *= 1.0 + actual_daily_ret

            peak_equity = max(peak_equity, equity)
            bh_peak = max(bh_peak, bh_equity)

            strat_returns.append(port_ret)
            bh_returns.append(actual_daily_ret)
            prev_weight = target_weight

            equity_curve.append(
                {
                    "date": dates[i + 1].strftime("%Y-%m-%d"),
                    "strategy_equity": round(equity, 2),
                    "buy_hold_equity": round(bh_equity, 2),
                    "strategy_drawdown_pct": round(((equity / peak_equity) - 1.0) * 100.0, 2),
                    "buy_hold_drawdown_pct": round(((bh_equity / bh_peak) - 1.0) * 100.0, 2),
                    "position_weight": target_weight,
                }
            )

        # Close any open trade at the end of the test period for reporting
        if prev_weight > 0.0 and entry_price > 0.0:
            final_price = float(actual_closes[-1])
            trade_pnl_pct = ((final_price - entry_price) / entry_price) - 2.0 * self.cost_rate
            trades.append(
                {
                    "entry_date": entry_date.strftime("%Y-%m-%d") if entry_date is not None else "",
                    "exit_date": dates[-1].strftime("%Y-%m-%d"),
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(final_price, 2),
                    "return_pct": round(trade_pnl_pct * 100.0, 2),
                    "position_weight": round(prev_weight, 2),
                }
            )

        metrics = self._compute_portfolio_metrics(
            np.asarray(strat_returns, dtype=np.float64),
            np.asarray(bh_returns, dtype=np.float64),
            equity,
            bh_equity,
            trades,
        )
        return BacktestResult(metrics=metrics, equity_curve=equity_curve, trades=trades)

    def _compute_portfolio_metrics(
        self,
        strat_r: np.ndarray,
        bh_r: np.ndarray,
        final_equity: float,
        final_bh_equity: float,
        trades: List[Dict[str, object]],
    ) -> Dict[str, float]:
        n_days = max(1, len(strat_r))
        years = n_days / 252.0
        daily_rf = self.risk_free_rate / 252.0

        total_ret = (final_equity / self.initial_capital) - 1.0
        bh_total_ret = (final_bh_equity / self.initial_capital) - 1.0
        cagr = ((final_equity / self.initial_capital) ** (1.0 / max(years, 1e-3))) - 1.0

        excess = strat_r - daily_rf
        std_r = float(np.std(strat_r))
        sharpe = float((np.mean(excess) / (std_r + 1e-9)) * np.sqrt(252))

        downside = np.minimum(0.0, excess)
        downside_std = float(np.sqrt(np.mean(downside ** 2)))
        sortino = float((np.mean(excess) / (downside_std + 1e-9)) * np.sqrt(252))

        bh_excess = bh_r - daily_rf
        bh_sharpe = float((np.mean(bh_excess) / (np.std(bh_r) + 1e-9)) * np.sqrt(252))

        # Max Drawdown
        cum = np.cumprod(1.0 + strat_r)
        running_max = np.maximum.accumulate(cum)
        max_dd = float(np.min((cum / running_max) - 1.0))

        bh_cum = np.cumprod(1.0 + bh_r)
        bh_max_dd = float(np.min((bh_cum / np.maximum.accumulate(bh_cum)) - 1.0))

        calmar = float(cagr / (abs(max_dd) + 1e-6))

        # Trade statistics
        n_trades = len(trades)
        if n_trades > 0:
            rets = [float(t["return_pct"]) for t in trades]
            wins = [r for r in rets if r > 0]
            losses = [abs(r) for r in rets if r < 0]
            win_rate = (len(wins) / n_trades) * 100.0
            profit_factor = (sum(wins) / (sum(losses) + 1e-6)) if losses else (float(len(wins)) if wins else 0.0)
        else:
            win_rate = 0.0
            profit_factor = 0.0

        return {
            "initial_capital": round(self.initial_capital, 2),
            "final_equity": round(final_equity, 2),
            "total_return_pct": round(total_ret * 100.0, 2),
            "buy_hold_return_pct": round(bh_total_ret * 100.0, 2),
            "alpha_vs_buy_hold_pct": round((total_ret - bh_total_ret) * 100.0, 2),
            "cagr_pct": round(cagr * 100.0, 2),
            "sharpe_ratio": round(sharpe, 3),
            "buy_hold_sharpe": round(bh_sharpe, 3),
            "sortino_ratio": round(sortino, 3),
            "calmar_ratio": round(calmar, 3),
            "max_drawdown_pct": round(max_dd * 100.0, 2),
            "buy_hold_max_drawdown_pct": round(bh_max_dd * 100.0, 2),
            "num_trades": n_trades,
            "win_rate_pct": round(win_rate, 2),
            "profit_factor": round(profit_factor, 3),
        }

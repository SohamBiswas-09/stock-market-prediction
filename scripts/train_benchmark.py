from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import run_benchmark_and_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M.Tech Purged Walk-Forward Benchmark & Ablation Study.")
    parser.add_argument("--ticker", type=str, default="TCS.NS", help="Yahoo Finance ticker (e.g., TCS.NS, AAPL)")
    parser.add_argument("--horizon", type=int, default=10, help="Forecast horizon in trading days")
    parser.add_argument("--splits", type=int, default=3, help="Number of purged walk-forward folds")
    parser.add_argument("--epochs", type=int, default=12, help="Max epochs per PyTorch fold")
    parser.add_argument("--finbert", action="store_true", help="Enable HuggingFace ProsusAI/finbert")
    parser.add_argument("--mlflow", action="store_true", help="Log all ablation runs to MLflow")
    args = parser.parse_args()

    print(f"Running Purged Walk-Forward Benchmark for {args.ticker} ({args.splits} folds, horizon={args.horizon})...")
    report = run_benchmark_and_ablation(
        ticker=args.ticker,
        horizon=args.horizon,
        n_splits=args.splits,
        epochs=args.epochs,
        use_finbert=args.finbert,
        log_mlflow=args.mlflow,
    )

    out_path = ROOT / "artifacts" / f"benchmark_{args.ticker.replace('.', '_')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Purged Walk-Forward Benchmark Results ===")
    for row in report["results"]:
        print(
            f"{row['model']:<36} | RMSE={row['rmse']:.5f} | DirAcc={row['directional_accuracy_pct']:5.2f}% "
            f"| DM={row['dm_stat_vs_naive']:+6.3f} (p={row['dm_pvalue_vs_naive']:.4f})"
        )
    print(f"\nSaved full JSON report to: {out_path}")


if __name__ == "__main__":
    main()

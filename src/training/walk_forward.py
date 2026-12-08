from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: int
    train_end: int   # exclusive
    val_start: int
    val_end: int     # exclusive
    test_start: int
    test_end: int    # exclusive


class PurgedWalkForwardSplitter:
    """
    Expanding-window Purged Walk-Forward Cross-Validation for financial time series.
    Inserts a purge gap >= forecast horizon between train, validation, and test windows
    so that overlapping multi-step targets never leak across fold boundaries.
    """

    def __init__(
        self,
        n_splits: int = 3,
        min_train_ratio: float = 0.50,
        val_ratio: float = 0.12,
        purge_gap: int = 10,
    ) -> None:
        self.n_splits = max(1, n_splits)
        self.min_train_ratio = min_train_ratio
        self.val_ratio = val_ratio
        self.purge_gap = max(1, purge_gap)

    def split(self, n_samples: int) -> List[WalkForwardFold]:
        min_train = int(n_samples * self.min_train_ratio)
        val_size = max(40, int(n_samples * self.val_ratio))
        remaining = n_samples - min_train - val_size - 2 * self.purge_gap
        if remaining < 30:
            raise ValueError(
                f"Insufficient samples ({n_samples}) for purged walk-forward split "
                f"(need at least ~{min_train + val_size + 2 * self.purge_gap + 30})."
            )

        test_step = max(20, remaining // self.n_splits)
        folds: List[WalkForwardFold] = []

        for k in range(self.n_splits):
            train_end = min_train + k * test_step
            val_start = train_end + self.purge_gap
            val_end = val_start + val_size
            test_start = val_end + self.purge_gap
            test_end = n_samples if k == self.n_splits - 1 else min(n_samples, test_start + test_step)

            if test_end - test_start < 15:
                break

            folds.append(
                WalkForwardFold(
                    fold_id=k + 1,
                    train_start=0,
                    train_end=train_end,
                    val_start=val_start,
                    val_end=val_end,
                    test_start=test_start,
                    test_end=test_end,
                )
            )
        return folds

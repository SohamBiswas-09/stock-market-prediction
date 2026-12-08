from __future__ import annotations

import numpy as np

from src.data.dataset import FoldScalers
from src.training.walk_forward import PurgedWalkForwardSplitter


def test_purged_walk_forward_has_strict_gaps():
    splitter = PurgedWalkForwardSplitter(n_splits=3, min_train_ratio=0.5, val_ratio=0.12, purge_gap=10)
    folds = splitter.split(n_samples=600)
    assert len(folds) == 3

    for f in folds:
        assert f.train_start == 0
        assert f.val_start - f.train_end >= 10
        assert f.test_start - f.val_end >= 10
        assert f.test_end > f.test_start


def test_fold_scalers_do_not_leak_test_statistics():
    rng = np.random.default_rng(0)
    train_m = rng.normal(0.0, 1.0, size=(200, 5))
    train_s = rng.normal(0.0, 1.0, size=(200, 3))
    train_y = rng.normal(0.0, 0.01, size=(200,))

    scalers = FoldScalers.fit(train_m, train_s, train_y)
    # Test set contains extreme outlier; scaler parameters must remain strictly from train
    extreme_test_m = np.full((10, 5), 500.0)
    transformed = scalers.transform_market(extreme_test_m)
    assert np.allclose(transformed, 8.0)  # clipped at upper bound, scaler center unaffected
    assert abs(scalers.target_mean) < 0.01

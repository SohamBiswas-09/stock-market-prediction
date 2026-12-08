from __future__ import annotations

import numpy as np
import torch

from src.data.features import FEATURE_COLUMNS
from src.data.sentiment import SENTIMENT_COLUMNS
from src.models.baselines import AttentionBiLSTMBaseline
from src.models.losses import ConformalQuantileCalibrator, MultiQuantilePinballLoss
from src.models.multimodal_transformer import MultimodalPatchTFT
from src.utils.explainability import extract_model_explanations


def test_multimodal_patch_tft_forward_and_monotonic_quantiles():
    model = MultimodalPatchTFT(
        n_market_features=len(FEATURE_COLUMNS),
        n_sentiment_features=len(SENTIMENT_COLUMNS),
        seq_len=60,
        horizon=10,
        patch_len=5,
        patch_stride=5,
        d_model=32,
        n_heads=4,
        n_encoder_layers=2,
        use_sentiment=True,
    )
    xm = torch.randn(4, 60, len(FEATURE_COLUMNS))
    xs = torch.randn(4, 60, len(SENTIMENT_COLUMNS))
    y = torch.randn(4, 10)

    out = model(xm, xs)
    assert out.quantiles.shape == (4, 10, 3)
    assert out.feature_weights.shape == (4, 60, len(FEATURE_COLUMNS))
    assert out.temporal_attn.shape == (4, 12, 12)
    assert out.sentiment_cross_attn is not None
    assert out.sentiment_cross_attn.shape == (4, 12, 12)

    # Non-crossing quantile monotonicity: q10 <= q50 <= q90
    assert torch.all(out.quantiles[:, :, 0] <= out.quantiles[:, :, 1])
    assert torch.all(out.quantiles[:, :, 1] <= out.quantiles[:, :, 2])

    # Backprop check with MultiQuantilePinballLoss
    loss = MultiQuantilePinballLoss()(out.quantiles, y)
    assert torch.isfinite(loss)
    loss.backward()

    # Explainability extraction check
    xai = extract_model_explanations(model, xm[:1], xs[:1], top_k=8)
    assert len(xai["top_features"]) == 8
    assert len(xai["patch_labels"]) == 12


def test_unimodal_ablation_and_bilstm_baseline():
    xm = torch.randn(2, 60, len(FEATURE_COLUMNS))
    uni = MultimodalPatchTFT(
        n_market_features=len(FEATURE_COLUMNS),
        n_sentiment_features=len(SENTIMENT_COLUMNS),
        seq_len=60,
        horizon=10,
        d_model=32,
        use_sentiment=False,
    )
    out = uni(xm, None)
    assert out.quantiles.shape == (2, 10, 3)
    assert out.sentiment_cross_attn is None

    bilstm = AttentionBiLSTMBaseline(n_features=len(FEATURE_COLUMNS), horizon=10, hidden_dim=32)
    q = bilstm(xm)
    assert q.shape == (2, 10, 3)
    assert torch.all(q[:, :, 0] <= q[:, :, 1])


def test_conformal_calibrator_improves_coverage():
    rng = np.random.default_rng(42)
    y_val = rng.normal(0.0, 0.02, size=(100, 5))
    # Deliberately narrow raw intervals
    q_lo = np.full_like(y_val, -0.005)
    q_hi = np.full_like(y_val, 0.005)

    cal = ConformalQuantileCalibrator(alpha=0.20).fit(y_val, q_lo, q_hi)
    cal_lo, cal_hi = cal.calibrate(q_lo, q_hi)
    raw_cov = np.mean((y_val >= q_lo) & (y_val <= q_hi))
    cal_cov = np.mean((y_val >= cal_lo) & (y_val <= cal_hi))
    assert cal_cov >= 0.80
    assert cal_cov > raw_cov

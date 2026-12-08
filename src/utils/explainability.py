from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from src.data.features import FEATURE_COLUMNS
from src.models.multimodal_transformer import MultimodalPatchTFT


def extract_model_explanations(
    model: MultimodalPatchTFT,
    x_market: torch.Tensor,
    x_sentiment: torch.Tensor,
    top_k: int = 12,
) -> Dict[str, object]:
    """
    Extract native Deep Learning explainability artifacts from MultimodalPatchTFT:
      1. Variable Selection Network (VSN) feature importance scores
      2. Temporal Self-Attention matrix across input time patches
      3. Multimodal Sentiment Cross-Attention matrix (market queries -> FinBERT sentiment keys)
    """
    model.eval()
    with torch.no_grad():
        out = model(x_market, x_sentiment)

    # 1. VSN Feature Importance averaged over batch & time
    feat_weights = out.feature_weights.detach().cpu().numpy().mean(axis=(0, 1))
    ranked = sorted(
        zip(FEATURE_COLUMNS, feat_weights.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    top_features: List[Dict[str, object]] = [
        {"feature": name, "importance": round(float(score), 5)}
        for name, score in ranked[:top_k]
    ]

    # 2. Temporal Self-Attention heatmap (averaged over batch)
    temporal_attn = out.temporal_attn.detach().cpu().numpy().mean(axis=0)
    n_patches = temporal_attn.shape[0]
    patch_labels = [f"P-{n_patches - i}" for i in range(n_patches)]

    # 3. Sentiment Cross-Attention heatmap
    sent_cross = None
    if out.sentiment_cross_attn is not None:
        sent_cross = out.sentiment_cross_attn.detach().cpu().numpy().mean(axis=0).round(4).tolist()

    return {
        "top_features": top_features,
        "patch_labels": patch_labels,
        "temporal_attention": np.round(temporal_attn, 4).tolist(),
        "sentiment_cross_attention": sent_cross,
    }

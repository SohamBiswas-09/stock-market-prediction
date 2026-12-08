from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import (
    CrossAttentionFusion,
    GatedResidualNetwork,
    PreNormTransformerEncoderLayer,
    TemporalPatchEmbedding,
    VariableSelectionNetwork,
)


@dataclass
class PatchTFTOutput:
    """Structured output carrying multi-quantile predictions and explainability tensors."""

    quantiles: torch.Tensor                          # (B, horizon, n_quantiles)
    feature_weights: torch.Tensor                    # (B, seq_len, n_market_features)
    temporal_attn: torch.Tensor                      # (B, n_patches, n_patches)
    sentiment_cross_attn: Optional[torch.Tensor]     # (B, n_patches, n_patches) or None


class MultimodalPatchTFT(nn.Module):
    """
    Multimodal Patch Temporal Fusion Transformer (Patch-TFT):

    Combines:
      1. Variable Selection Network (VSN) over stationary technical/macro features
      2. PatchTST-style temporal patching + Pre-Norm Multi-Head Self-Attention
      3. Multimodal Cross-Attention Fusion with FinBERT financial sentiment streams
      4. Direct Multi-Horizon Multi-Quantile Probabilistic Head (P10 / P50 / P90)
         with guaranteed monotonic quantile ordering (q10 <= q50 <= q90).
    """

    def __init__(
        self,
        n_market_features: int,
        n_sentiment_features: int,
        seq_len: int = 60,
        horizon: int = 10,
        patch_len: int = 5,
        patch_stride: int = 5,
        d_model: int = 64,
        n_heads: int = 4,
        n_encoder_layers: int = 2,
        n_quantiles: int = 3,
        dropout: float = 0.15,
        use_sentiment: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.use_sentiment = use_sentiment

        # 1. Market Variable Selection + Patch Tokenization
        self.vsn = VariableSelectionNetwork(n_market_features, d_model, dropout=dropout)
        self.market_patch = TemporalPatchEmbedding(
            d_in=d_model,
            d_model=d_model,
            patch_len=patch_len,
            stride=patch_stride,
            dropout=dropout,
        )

        # 2. Temporal Self-Attention Encoder Stack
        self.encoder_layers = nn.ModuleList(
            [PreNormTransformerEncoderLayer(d_model, n_heads, dropout=dropout) for _ in range(n_encoder_layers)]
        )

        # 3. Sentiment Stream + Cross-Attention Multimodal Fusion
        if self.use_sentiment:
            self.sent_grn = GatedResidualNetwork(n_sentiment_features, d_model, d_model, dropout=dropout)
            self.sent_patch = TemporalPatchEmbedding(
                d_in=d_model,
                d_model=d_model,
                patch_len=patch_len,
                stride=patch_stride,
                dropout=dropout,
            )
            self.cross_fusion = CrossAttentionFusion(d_model, n_heads, dropout=dropout)

        # 4. Attention-Weighted Temporal Pooling + Multi-Quantile Direct Horizon Head
        self.pool_query = nn.Linear(d_model, 1)
        self.head_grn = GatedResidualNetwork(d_model * 2, d_model, d_model, dropout=dropout)
        self.quantile_head = nn.Linear(d_model, horizon * n_quantiles)

    def forward(
        self,
        x_market: torch.Tensor,
        x_sentiment: Optional[torch.Tensor] = None,
    ) -> PatchTFTOutput:
        # Step 1: Feature selection on market/macro indicators
        selected_market, feature_weights = self.vsn(x_market)  # (B, L, D), (B, L, F)

        # Step 2: Patch tokenization + Multi-Head Self-Attention
        tokens = self.market_patch(selected_market)  # (B, P, D)
        last_attn = None
        for layer in self.encoder_layers:
            tokens, last_attn = layer(tokens)

        # Step 3: Cross-Attention fusion with FinBERT sentiment stream
        cross_attn = None
        if self.use_sentiment and x_sentiment is not None:
            sent_emb = self.sent_grn(x_sentiment)
            sent_tokens = self.sent_patch(sent_emb)
            tokens, cross_attn = self.cross_fusion(tokens, sent_tokens)

        # Step 4: Combine attention-pooled summary with most recent patch representation
        pool_weights = F.softmax(self.pool_query(tokens), dim=1)  # (B, P, 1)
        pooled = (tokens * pool_weights).sum(dim=1)               # (B, D)
        latest_patch = tokens[:, -1, :]                           # (B, D)
        context = self.head_grn(torch.cat([pooled, latest_patch], dim=-1))

        raw_q = self.quantile_head(context).view(-1, self.horizon, self.n_quantiles)

        # Enforce non-crossing monotonic quantiles: q_low <= q_med <= q_high
        if self.n_quantiles == 3:
            q_med = raw_q[:, :, 1:2]
            lower_spread = F.softplus(raw_q[:, :, 0:1]) + 1e-4
            upper_spread = F.softplus(raw_q[:, :, 2:3]) + 1e-4
            quantiles = torch.cat([q_med - lower_spread, q_med, q_med + upper_spread], dim=-1)
        else:
            quantiles = raw_q

        return PatchTFTOutput(
            quantiles=quantiles,
            feature_weights=feature_weights,
            temporal_attn=last_attn,
            sentiment_cross_attn=cross_attn,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_architecture_summary(self) -> Dict[str, object]:
        return {
            "name": "MultimodalPatchTFT" if self.use_sentiment else "UnimodalPatchTFT (No Sentiment)",
            "trainable_parameters": self.count_parameters(),
            "seq_len": self.seq_len,
            "horizon": self.horizon,
            "use_sentiment": self.use_sentiment,
            "n_quantiles": self.n_quantiles,
        }

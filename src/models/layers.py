from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedLinearUnit(nn.Module):
    """Gated Linear Unit (GLU) for controlling information flow in residual blocks."""

    def __init__(self, d_in: int, d_out: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, d_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network (GRN) from Temporal Fusion Transformer (Lim et al., 2021).
    Provides adaptive non-linear processing with skip connections and LayerNorm.
    """

    def __init__(
        self,
        d_in: int,
        d_hidden: int,
        d_out: Optional[int] = None,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        d_out = d_out or d_in
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.glu = GatedLinearUnit(d_hidden, d_out, dropout=dropout)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = F.elu(self.fc1(x))
        h = self.fc2(h)
        h = self.glu(h)
        return self.norm(residual + h)


class VariableSelectionNetwork(nn.Module):
    """
    Variable Selection Network (VSN): learns dynamic per-timestep importance weights
    over all input market/technical/macro features for both accuracy and native XAI.
    """

    def __init__(self, n_features: int, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # Feature-wise projection into shared embedding space
        self.feature_proj = nn.Linear(n_features, n_features * d_model)
        # Softmax gating network producing sparse-like feature weights
        self.weight_grn = GatedResidualNetwork(n_features, d_model, n_features, dropout=dropout)
        self.output_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            selected: (batch, seq_len, d_model)
            weights:  (batch, seq_len, n_features) softmax importance weights
        """
        bsz, seq_len, n_feat = x.shape
        weights = F.softmax(self.weight_grn(x), dim=-1)  # (B, L, F)
        embedded = self.feature_proj(x).view(bsz, seq_len, n_feat, self.d_model)  # (B, L, F, D)
        weighted = (embedded * weights.unsqueeze(-1)).sum(dim=2)  # (B, L, D)
        return self.output_grn(weighted), weights


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for temporal patches."""

    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TemporalPatchEmbedding(nn.Module):
    """
    PatchTST-inspired temporal patching layer: segments a (B, L, D_in) sequence into
    local temporal patches of length `patch_len` and projects them to `d_model`.
    """

    def __init__(
        self,
        d_in: int,
        d_model: int,
        patch_len: int = 5,
        stride: int = 5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(patch_len * d_in, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D_in)
        bsz, seq_len, d_in = x.shape
        if seq_len < self.patch_len:
            pad_len = self.patch_len - seq_len
            x = F.pad(x, (0, 0, pad_len, 0))
        # Unfold along time dimension -> (B, num_patches, D_in, patch_len)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patches = patches.contiguous().view(bsz, patches.size(1), self.patch_len * d_in)
        tokens = self.proj(patches)
        tokens = self.pos_enc(tokens)
        return self.dropout(self.norm(tokens))


class PreNormTransformerEncoderLayer(nn.Module):
    """Pre-LayerNorm Multi-Head Self-Attention block that returns attention weights."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
        x = x + self.dropout(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


class CrossAttentionFusion(nn.Module):
    """
    Multimodal Cross-Attention Fusion: Market temporal patches (Queries) attend
    to FinBERT sentiment temporal patches (Keys & Values) with gated residual fusion.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion_grn = GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        market_tokens: torch.Tensor,
        sentiment_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.q_norm(market_tokens)
        kv = self.kv_norm(sentiment_tokens)
        fused, cross_weights = self.cross_attn(q, kv, kv, need_weights=True, average_attn_weights=True)
        out = market_tokens + self.dropout(fused)
        return self.fusion_grn(out), cross_weights

"""Temporal student core: frame projections, RoPE transformer, and output heads."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

FEATURE_DIM = 8075
PERSON_DIM = 6528
GEOMETRY_DIM = 11
SCENE_DIM = 1536
HEADING_BINS = 12
KEYPOINT_COUNT = 17

# Order matters for the residual sum of the four linear projections.
PROJECTION_LAYOUT = (
    ("cls", 384),
    ("grid", 6144),
    ("geometry", GEOMETRY_DIM),
    ("scene", SCENE_DIM),
)
PROJECTION_ORDER = tuple(name for name, _ in PROJECTION_LAYOUT)
RAW_OUTPUT_BIAS = (
    1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    0.0, -1.0, 0.0,
    0.0, 0.0, 0.0,
)


def rotary(value: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to the last two axes (time, head_dim)."""
    length, dim = value.shape[-2:]
    inverse = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=value.device, dtype=value.dtype) / dim))
    phase = torch.arange(length, device=value.device, dtype=value.dtype)[:, None] * inverse
    even, odd = value[..., 0::2], value[..., 1::2]
    return torch.stack(
        (even * phase.cos() - odd * phase.sin(), even * phase.sin() + odd * phase.cos()),
        dim=-1,
    ).flatten(-2)


def rotation_6d(value: torch.Tensor) -> torch.Tensor:
    """Decode a 6-d vector to SO(3) by Gram-Schmidt orthonormalisation."""
    first, second = value[..., :3], value[..., 3:]
    first = F.normalize(first, dim=-1)
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1)


def decode_raw(raw: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode the 18 raw channels into rotations, gravity, velocity, and Q."""
    pelvis = rotation_6d(raw[..., :6])
    q = rotation_6d(raw[..., 6:12])
    return {
        "R_pelvis_c": pelvis,
        "Q": q,
        "R_chest_c": pelvis @ q.transpose(-1, -2),
        "g_c": F.normalize(raw[..., 12:15], dim=-1),
        "v_gv": raw[..., 15:18],
    }


def geodesic(predicted: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation angle between two batches of rotation matrices."""
    relative = predicted.transpose(-1, -2) @ reference
    sine = 0.5 * torch.linalg.vector_norm(
        torch.stack(
            (
                relative[..., 2, 1] - relative[..., 1, 2],
                relative[..., 0, 2] - relative[..., 2, 0],
                relative[..., 1, 0] - relative[..., 0, 1],
            ),
            dim=-1,
        ),
        dim=-1,
    )
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5
    return torch.atan2(sine, cosine)


def facing_soft_target(radians: torch.Tensor, bins: int = HEADING_BINS) -> torch.Tensor:
    """Linear soft targets over circular heading bins."""
    coordinate = torch.remainder(radians / (2.0 * math.pi) * bins, bins)
    floor = coordinate.floor()
    fraction = coordinate - floor
    # Float32 remainder can round a tiny negative angle to exactly `bins`.
    lower = floor.long().remainder(bins)
    labels = torch.zeros((*radians.shape, bins), device=radians.device, dtype=radians.dtype)
    labels.scatter_add_(-1, lower[..., None], (1.0 - fraction)[..., None])
    labels.scatter_add_(-1, ((lower + 1) % bins)[..., None], fraction[..., None])
    return labels


class RoPETemporalEncoder(nn.Module):
    """Pre-LN transformer encoder with rotary queries/keys and padding mask on keys."""

    def __init__(
        self,
        width: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # The encoder shares one initial layer definition across depths.
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if valid is None:
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        valid = valid.bool()
        # A fully padded sequence needs one participating key to avoid a NaN softmax.
        safe = valid.clone()
        safe[:, 0] |= ~safe.any(-1)
        for layer in self.layers:
            y = layer.norm1(x)
            attention = layer.self_attn
            q, k, v = F.linear(y, attention.in_proj_weight, attention.in_proj_bias).chunk(3, -1)
            shape = (*y.shape[:2], attention.num_heads, y.shape[-1] // attention.num_heads)
            q, k, v = [z.reshape(shape).transpose(1, 2) for z in (q, k, v)]
            z = F.scaled_dot_product_attention(
                rotary(q),
                rotary(k),
                v,
                attn_mask=safe[:, None, None, :],
                dropout_p=attention.dropout if layer.training else 0.0,
            )
            z = z.transpose(1, 2).reshape_as(y)
            x = x + layer.dropout1(attention.out_proj(z))
            y = layer.norm2(x)
            x = x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(y)))))
        return self.norm(x)


class TemporalHead(nn.Module):
    """Frame-token projections, temporal transformer, and prediction heads."""

    def __init__(
        self,
        width: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        heading_bins: int = HEADING_BINS,
    ) -> None:
        super().__init__()
        self.projections = nn.ModuleDict(
            {name: nn.Linear(dim, width) for name, dim in PROJECTION_LAYOUT}
        )
        self.temporal = RoPETemporalEncoder(
            width=width,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )
        self.output = nn.Linear(width, 18)
        nn.init.normal_(self.output.weight, std=0.001)
        with torch.no_grad():
            self.output.bias.copy_(torch.tensor(RAW_OUTPUT_BIAS, dtype=torch.float32))
        self.l0_head = nn.Linear(width, 1)
        nn.init.normal_(self.l0_head.weight, std=0.001)
        nn.init.zeros_(self.l0_head.bias)
        self.facing_head = nn.Linear(width, heading_bins)
        self.heading_bins = heading_bins

    def project(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != FEATURE_DIM:
            raise ValueError(f"expected {FEATURE_DIM} input features, got {features.shape[-1]}")
        token = None
        offset = 0
        for name, dim in PROJECTION_LAYOUT:
            value = self.projections[name](features[..., offset:offset + dim])
            token = value if token is None else token + value
            offset += dim
        return token

    def decode_output(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        return decode_raw(raw)

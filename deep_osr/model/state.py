"""Persistent state student with a learned initial state and fixed-h0 inference."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .student import HEADING_BINS, PERSON_DIM, TemporalHead, decode_raw, rotary


class StreamingStudent(nn.Module):
    """Frame encoder plus persistent summary state and all release heads.

    State dict names intentionally mirror the released checkpoint:
    ``head.*`` (projections, temporal transformer, output heads), ``h0``,
    ``state_projection``, ``read_gate``, ``pool_score``, ``summary``,
    ``update``, ``state_norm``, ``state_facing``, ``visibility_head``,
    ``uncertainty_head``, and ``keypoint_head``.
    """

    def __init__(
        self,
        width: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        heading_bins: int = HEADING_BINS,
        keypoint_input_dim: int = PERSON_DIM,
        keypoint_count: int = 17,
    ) -> None:
        super().__init__()
        self.width = width
        self.heading_bins = heading_bins
        self.keypoint_count = keypoint_count
        self.head = TemporalHead(
            width=width,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            heading_bins=heading_bins,
        )

        self.h0 = nn.Parameter(torch.zeros(width))
        self.state_projection = nn.Linear(width, width)
        nn.init.zeros_(self.state_projection.weight)
        nn.init.zeros_(self.state_projection.bias)
        self.read_gate = nn.Linear(width, 1)
        self.pool_score = nn.Linear(width, 1)
        self.summary = nn.Linear(2 * width + 2, width)
        self.update = nn.GRUCell(width, width)
        self.state_norm = nn.LayerNorm(width)
        self.state_facing = nn.Linear(width, heading_bins)
        self.visibility_head = nn.Linear(width, 1)
        self.uncertainty_head = nn.Linear(width, 4)
        self.keypoint_head = nn.Linear(keypoint_input_dim, keypoint_count * 2)
        nn.init.normal_(self.keypoint_head.weight, std=0.001)
        nn.init.constant_(self.keypoint_head.bias, 0.5)

    def initial_state(self, batch_size: int, reference: torch.Tensor) -> torch.Tensor:
        return self.h0[None].expand(batch_size, -1).to(reference.dtype)

    def forward(
        self,
        features: torch.Tensor,
        valid: torch.Tensor,
        commit: torch.Tensor,
        visible: torch.Tensor,
        state: torch.Tensor,
        reset: torch.Tensor,
        gap_frames: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run one window with an incoming persistent state."""
        valid = valid.bool()
        visible = visible.bool() & valid
        commit = commit.bool() & valid

        x = self.head.project(features)
        state = torch.where(
            (reset.bool() | (gap_frames > 15))[:, None],
            self.initial_state(x.shape[0], x),
            state,
        )
        # A gated residual read keeps the temporal attention shape unchanged.
        context = self.state_projection(state)
        x = x + torch.sigmoid(self.read_gate(x)) * context[:, None]

        hidden = self.head.temporal(x, valid)
        raw = self.head.output(hidden)
        result: dict[str, torch.Tensor] = {"raw": raw}
        result.update(self.head.decode_output(raw))
        result["l0"] = self.head.l0_head(hidden).squeeze(-1)
        result["visibility_logit"] = self.visibility_head(hidden).squeeze(-1)
        # Uncertainty calibrates errors without feeding gradients to the trunk.
        result["log_sigma"] = self.uncertainty_head(hidden.detach())
        result["facing_logits"] = self.head.facing_head(hidden)

        mask = commit & visible
        has = mask.any(-1)
        score = self.pool_score(hidden).squeeze(-1).masked_fill(~mask, -1e4)
        weight = torch.softmax(score, -1) * mask
        pooled = (hidden * weight[..., None]).sum(1) / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
        last = torch.where(mask, positions, torch.zeros_like(positions)).max(-1).values
        batch_index = torch.arange(hidden.shape[0], device=hidden.device)
        endpoint = hidden[batch_index, last]
        aux = torch.stack(
            (
                gap_frames.to(hidden.dtype).clamp(0, 64) / 64,
                mask.sum(-1) / commit.sum(-1).clamp_min(1),
            ),
            1,
        )
        summary = F.gelu(self.summary(torch.cat((pooled, endpoint, aux), 1)))
        updated = self.state_norm(self.update(summary, state))
        state = torch.where(has[:, None], updated, state)
        result["state_facing_logits"] = self.state_facing(state)
        result["state_out"] = state
        return result

    def infer_window(self, features: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fixed-h0 prediction branch used for release inference and validation."""
        valid = valid.bool()
        value = self.head.project(features)
        context = self.state_projection(self.h0)[None, None]
        value = value + torch.sigmoid(self.read_gate(value)) * context
        safe = torch.logical_or(
            valid,
            torch.logical_and(
                torch.logical_not(valid.any(-1, keepdim=True)),
                torch.arange(features.shape[1], device=features.device)[None] == 0,
            ),
        )
        for layer in self.head.temporal.layers:
            y = layer.norm1(value)
            attention = layer.self_attn
            shape = (
                y.shape[0],
                y.shape[1],
                attention.num_heads,
                y.shape[-1] // attention.num_heads,
            )
            q, k, v = [
                z.reshape(shape).transpose(1, 2)
                for z in F.linear(y, attention.in_proj_weight, attention.in_proj_bias).chunk(3, -1)
            ]
            q, k = rotary(q), rotary(k)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=safe[:, None, None], dropout_p=0.0)
            value = value + attention.out_proj(y.transpose(1, 2).reshape_as(value))
            y = layer.norm2(value)
            value = value + layer.linear2(layer.activation(layer.linear1(y)))
        hidden = self.head.temporal.norm(value)
        raw = self.head.output(hidden)
        result: dict[str, torch.Tensor] = {"raw": raw}
        result.update(self.head.decode_output(raw))
        result["l0"] = self.head.l0_head(hidden).squeeze(-1)
        result["visibility_logit"] = self.visibility_head(hidden).squeeze(-1)
        result["log_sigma"] = self.uncertainty_head(hidden.detach())
        result["facing_logits"] = self.head.facing_head(hidden)
        return result

    def predict_fixed_h0_raw(self, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return the release temporal output [B, T, 19] (18 raw + L0)."""
        result = self.infer_window(features, valid)
        return torch.cat((result["raw"], result["l0"][..., None]), dim=-1)

    def predict_keypoints(self, person_tokens: torch.Tensor) -> torch.Tensor:
        return self.keypoint_head(person_tokens).reshape(
            *person_tokens.shape[:-1], self.keypoint_count, 2
        )

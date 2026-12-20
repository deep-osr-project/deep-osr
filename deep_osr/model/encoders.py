"""DINOv2 ViT-S/14 person and scene encoders (224 input, fixed preprocessing)."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DINOV2_REPOSITORY = "facebookresearch/dinov2"
DINOV2_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224


def build_dinov2_vits14(
    *,
    local_repo: str | Path | None = None,
    local_weights: str | Path | None = None,
    pretrained: bool = True,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Load the pinned official DINOv2 ViT-S/14 architecture and weights.

    By default the code is loaded through ``torch.hub`` from
    ``facebookresearch/dinov2`` pinned to the release commit. Pass
    ``local_repo`` to use a local checkout and ``local_weights`` to load a
    compatible state dict (for example the official pretrained file) instead
    of downloading it.
    """
    if local_repo is not None:
        repo_path = str(Path(local_repo).expanduser().resolve())
        model = torch.hub.load(repo_path, "dinov2_vits14", source="local", pretrained=False)
    else:
        model = torch.hub.load(
            f"{DINOV2_REPOSITORY}:{DINOV2_COMMIT}",
            "dinov2_vits14",
            pretrained=bool(pretrained and local_weights is None),
            trust_repo=True,
        )
    if local_weights is not None:
        state = torch.load(str(Path(local_weights).expanduser()), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    elif local_repo is not None and pretrained:
        state = torch.hub.load_state_dict_from_url(DINOV2_WEIGHTS_URL, map_location="cpu")
        model.load_state_dict(state, strict=True)
    model.eval()
    return model.to(device)


@contextmanager
def _tf32_mode(enabled: bool):
    """Toggle CUDA TF32 matmul and cuDNN kernels; no-op on CPU."""
    if not torch.cuda.is_available():
        yield
        return
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def _interpolated_position_224(encoder: nn.Module, device, dtype) -> torch.Tensor:
    """Interpolate the positional embedding from the current encoder weights."""
    with torch.no_grad():
        zeros = torch.zeros(1, 257, 384, device=device, dtype=dtype)
        return encoder.interpolate_pos_encoding(zeros, 224, 224)


def _input_tokens(encoder: nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    if rgb.ndim != 4 or tuple(rgb.shape[-3:]) != (224, 224, 3):
        raise ValueError(f"expected rgb [B, 224, 224, 3], got {tuple(rgb.shape)}")
    mean = torch.tensor(PIXEL_MEAN, device=rgb.device, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(PIXEL_STD, device=rgb.device, dtype=torch.float32)[None, :, None, None]
    normalized = (rgb.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    tokens = encoder.patch_embed(normalized.to(encoder.cls_token.dtype))
    tokens = torch.cat((encoder.cls_token.expand(rgb.shape[0], -1, -1), tokens), dim=1)
    position = _interpolated_position_224(encoder, tokens.device, tokens.dtype)
    return tokens + position


def _encode_tokens(encoder: nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    tokens = _input_tokens(encoder, rgb)
    for block in encoder.blocks:
        tokens = block(tokens)
    return encoder.norm(tokens)


def pooled_grid(patches: torch.Tensor) -> torch.Tensor:
    """Average-pool a 16x16 patch grid with a 4x4 kernel to 16 tokens (6,144-d)."""
    grid = patches.reshape(-1, 16, 16, 384).permute(0, 3, 1, 2)
    return F.avg_pool2d(grid.contiguous(), 4).permute(0, 2, 3, 1).reshape(-1, 6144)


def person_features(
    encoder: nn.Module,
    rgb: torch.Tensor,
    *,
    frozen_prefix_blocks: int | None = None,
    tf32_trainable: bool = False,
) -> torch.Tensor:
    """Return CLS plus 4x4 pooled grid features, [B, 6528].

    Training may pass ``frozen_prefix_blocks`` to run the frozen prefix in FP32
    with TF32 disabled and the trainable suffix under the requested TF32 mode.
    """
    if frozen_prefix_blocks is None:
        tokens = _encode_tokens(encoder, rgb)
    else:
        if not 0 <= frozen_prefix_blocks <= len(encoder.blocks):
            raise ValueError("invalid frozen prefix block count")
        with _tf32_mode(False):
            tokens = _input_tokens(encoder, rgb)
            for block in encoder.blocks[:frozen_prefix_blocks]:
                tokens = block(tokens)
        with _tf32_mode(bool(tf32_trainable) and torch.is_grad_enabled()):
            for block in encoder.blocks[frozen_prefix_blocks:]:
                tokens = block(tokens)
            tokens = encoder.norm(tokens)
    return torch.cat((tokens[:, 0], pooled_grid(tokens[:, 1:])), dim=1)


def scene_features(encoder: nn.Module, rgb: torch.Tensor) -> torch.Tensor:
    """Return CLS plus mean patch features, [B, 768]."""
    with _tf32_mode(False):
        tokens = _encode_tokens(encoder, rgb)
    return torch.cat((tokens[:, 0], tokens[:, 1:].mean(dim=1)), dim=1)


def configure_person_encoder(
    encoder: nn.Module, frozen_blocks: int = 4, trainable: bool = True
) -> nn.Module:
    """Freeze embedding and the first ``frozen_blocks`` blocks; keep norm frozen too."""
    encoder.requires_grad_(False)
    if trainable:
        for block in encoder.blocks[frozen_blocks:]:
            block.requires_grad_(True)
    return encoder


class SceneEncoder(nn.Module):
    """Frozen full-frame encoder returning 768-d CLS+mean features."""

    def __init__(
        self,
        *,
        local_repo: str | Path | None = None,
        local_weights: str | Path | None = None,
        pretrained: bool = True,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        backbone = build_dinov2_vits14(
            local_repo=local_repo,
            local_weights=local_weights,
            pretrained=pretrained,
            device=device,
        )
        self.backbone = backbone.eval().requires_grad_(False)

    def train(self, mode: bool = True) -> "SceneEncoder":
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return scene_features(self.backbone, rgb)

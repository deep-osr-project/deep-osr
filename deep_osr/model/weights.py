"""Model assembly, strict released-weight loading, and input normalisation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .encoders import build_dinov2_vits14, person_features
from .state import StreamingStudent

FEATURE_DIM = 8075

DEFAULT_STUDENT_KWARGS = dict(
    width=256,
    num_layers=4,
    num_heads=8,
    ffn_dim=1024,
    dropout=0.1,
    heading_bins=12,
    keypoint_input_dim=6528,
    keypoint_count=17,
)


class DeepOSRModel(nn.Module):
    """Released model container: ``person_encoder`` (DINOv2-S) and ``student``.

    State-dict keys are ``person_encoder.*`` and ``student.*`` so the released
    safetensors file loads with ``strict=True``. The frozen scene encoder is
    an independent component and is not part of this module's state dict.
    """

    def __init__(
        self,
        student: StreamingStudent | None = None,
        person_encoder: nn.Module | None = None,
        student_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        kwargs = dict(DEFAULT_STUDENT_KWARGS)
        if student_kwargs:
            kwargs.update(student_kwargs)
        self.person_encoder = person_encoder
        self.student = student if student is not None else StreamingStudent(**kwargs)

    def train(self, mode: bool = True) -> "DeepOSRModel":
        super().train(mode)
        if self.person_encoder is not None:
            # The image backbone keeps deterministic block behaviour in training.
            self.person_encoder.eval()
        return self

    def encode_person(self, rgb: torch.Tensor) -> torch.Tensor:
        if self.person_encoder is None:
            raise ValueError("this model instance has no person encoder")
        return person_features(self.person_encoder, rgb)

    def infer_window(self, features: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.student.infer_window(features, valid)


def student_kwargs_from_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "token_dim": "width",
        "temporal_layers": "num_layers",
        "attention_heads": "num_heads",
        "ffn_dim": "ffn_dim",
        "dropout": "dropout",
        "heading_bins": "heading_bins",
        "keypoint_input_dim": "keypoint_input_dim",
        "keypoint_count": "keypoint_count",
    }
    result = dict(DEFAULT_STUDENT_KWARGS)
    for source, target in mapping.items():
        if source in model_config:
            result[target] = model_config[source]
    return result


def load_input_normalization(path: str | Path) -> dict[str, np.ndarray]:
    """Load the 8,075-d per-channel mean/scale file."""
    data = json.loads(Path(path).read_text())
    mean = np.asarray(data["mean"], dtype=np.float32)
    scale = np.asarray(data["scale"], dtype=np.float32)
    if mean.shape != (FEATURE_DIM,) or scale.shape != (FEATURE_DIM,):
        raise ValueError("input normalisation must contain 8,075 mean and scale values")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("invalid input normalisation statistics")
    return {"mean": mean, "scale": scale}


def normalize_features(features, normalization: dict[str, Any]):
    """Apply x = (features - mean) / scale to NumPy arrays or torch tensors."""
    mean = normalization["mean"]
    scale = normalization["scale"]
    if torch.is_tensor(features):
        mean_t = torch.as_tensor(mean, dtype=features.dtype, device=features.device)
        scale_t = torch.as_tensor(scale, dtype=features.dtype, device=features.device)
        return (features - mean_t) / scale_t
    return (features - mean) / scale


def load_released_weights(model: nn.Module, weights_path: str | Path) -> nn.Module:
    """Load a safetensors checkpoint strictly into ``model``."""
    from safetensors.torch import load_file

    state = load_file(str(Path(weights_path)), device="cpu")
    model.load_state_dict(state, strict=True)
    return model


def build_person_encoder_for_release(
    *,
    local_repo: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    return build_dinov2_vits14(
        local_repo=local_repo,
        local_weights=None,
        pretrained=False,
        device=device,
    )


def load_released_model(
    weights_path: str | Path,
    normalization_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    *,
    local_repo: str | Path | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> DeepOSRModel:
    """Build the release architecture, load safetensors strictly, and return it in eval mode."""
    student_kwargs = None
    if config is not None and "model" in config:
        student_kwargs = student_kwargs_from_model_config(config["model"])
    person_encoder = build_person_encoder_for_release(local_repo=local_repo, device=device)
    model = DeepOSRModel(person_encoder=person_encoder, student_kwargs=student_kwargs)
    load_released_weights(model, weights_path)
    if normalization_path is not None:
        # Validate the normalisation file alongside the weights when requested.
        load_input_normalization(normalization_path)
    model.to(device=device, dtype=dtype)
    return model.eval().requires_grad_(False)

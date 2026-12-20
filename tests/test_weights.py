import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from deep_osr.model import (
    DeepOSRModel,
    StreamingStudent,
    load_input_normalization,
    load_released_model,
    load_released_weights,
    normalize_features,
    student_kwargs_from_model_config,
)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, 4))
        self.blocks = nn.ModuleList([nn.Linear(4, 4)])

    def forward(self, x):
        return x


def test_strict_load_prefix_names_with_fake_encoder(tmp_path):
    torch.manual_seed(0)
    source = DeepOSRModel(
        student=StreamingStudent(width=16, num_layers=1, num_heads=2, ffn_dim=32),
        person_encoder=TinyEncoder(),
    )
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    target = DeepOSRModel(
        student=StreamingStudent(width=16, num_layers=1, num_heads=2, ffn_dim=32),
        person_encoder=TinyEncoder(),
    )
    load_released_weights(target, path)
    keys = set(target.state_dict())
    assert "person_encoder.cls_token" in keys
    assert "person_encoder.blocks.0.weight" in keys
    assert "student.head.projections.cls.weight" in keys
    assert "student.head.projections.grid.weight" in keys
    assert "student.head.projections.geometry.weight" in keys
    assert "student.head.projections.scene.weight" in keys
    assert "student.head.temporal.layers.0.self_attn.in_proj_weight" in keys
    assert "student.head.temporal.norm.weight" in keys
    assert "student.head.output.weight" in keys
    assert "student.head.l0_head.weight" in keys
    assert "student.head.facing_head.weight" in keys
    assert "student.keypoint_head.weight" in keys
    assert "student.visibility_head.weight" in keys
    assert "student.uncertainty_head.weight" in keys
    assert "student.update.weight_ih" in keys
    for key in source.state_dict():
        torch.testing.assert_close(target.state_dict()[key], source.state_dict()[key], atol=0, rtol=0)


def test_default_student_shapes_match_release_contract():
    torch.manual_seed(1)
    student = StreamingStudent()
    state = student.state_dict()
    assert state["head.projections.cls.weight"].shape == (256, 384)
    assert state["head.projections.grid.weight"].shape == (256, 6144)
    assert state["head.projections.geometry.weight"].shape == (256, 11)
    assert state["head.projections.scene.weight"].shape == (256, 1536)
    assert state["head.output.weight"].shape == (18, 256)
    assert state["head.l0_head.weight"].shape == (1, 256)
    assert state["head.facing_head.weight"].shape == (12, 256)
    assert len(student.head.temporal.layers) == 4
    assert state["head.temporal.layers.3.linear1.weight"].shape == (1024, 256)
    assert state["summary.weight"].shape == (256, 514)
    assert state["update.weight_ih"].shape == (768, 256)
    assert state["keypoint_head.weight"].shape == (34, 6528)
    assert state["uncertainty_head.weight"].shape == (4, 256)
    params = sum(p.numel() for p in student.parameters())
    assert params == 6_055_764


def test_normalization_loading_and_application(tmp_path):
    mean = np.arange(8075, dtype=np.float32) * 0.01
    scale = np.ones(8075, dtype=np.float32) * 2.0
    path = tmp_path / "norm.json"
    path.write_text(json.dumps({"mean": mean.tolist(), "scale": scale.tolist()}))
    loaded = load_input_normalization(path)
    np.testing.assert_array_equal(loaded["mean"], mean)
    np.testing.assert_array_equal(loaded["scale"], scale)
    values = np.arange(8075, dtype=np.float32).reshape(1, 8075)
    expected = (values - mean) / scale
    np.testing.assert_allclose(normalize_features(values, loaded), expected, atol=0)
    tensor = torch.from_numpy(values)
    torch.testing.assert_close(
        normalize_features(tensor, loaded), torch.from_numpy(expected), atol=0, rtol=0
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"mean": [0.0], "scale": [1.0]}))
    with pytest.raises(ValueError):
        load_input_normalization(bad)


def test_student_kwargs_mapping():
    kwargs = student_kwargs_from_model_config(
        {
            "token_dim": 64,
            "temporal_layers": 2,
            "attention_heads": 4,
            "ffn_dim": 128,
            "dropout": 0.0,
            "heading_bins": 12,
            "keypoint_input_dim": 6528,
            "keypoint_count": 17,
        }
    )
    assert kwargs["width"] == 64
    assert kwargs["num_layers"] == 2
    assert kwargs["num_heads"] == 4
    assert kwargs["ffn_dim"] == 128
    assert kwargs["dropout"] == 0.0

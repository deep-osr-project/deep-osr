from pathlib import Path

import numpy as np
import torch
import yaml

from deep_osr.data import TrackDataset, generate_synthetic_dataset, load_normalization
from deep_osr.data.sampling import sample_mixed_choices, select_sources
from deep_osr.model import DeepOSRModel, StreamingStudent, student_kwargs_from_model_config
from deep_osr.train.loop import build_sequence_batch, train_model
from deep_osr.train.optim import apply_learning_rates, build_optimizer, learning_rate_factor

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    return yaml.safe_load((ROOT / "configs" / "deep_osr_v1.yaml").read_text())


def test_learning_rate_schedule_matches_formula():
    assert abs(learning_rate_factor(1, 47238) - 1.0 / 500.0) < 1e-15
    assert abs(learning_rate_factor(500, 47238) - 1.0) < 1e-15
    assert abs(learning_rate_factor(47238, 47238) - 0.01) < 1e-15
    config = load_config()
    student = StreamingStudent(width=16, num_layers=1, num_heads=2, ffn_dim=32)
    model = DeepOSRModel(student=student, person_encoder=None)
    optimizer = build_optimizer(model, config)
    rates = apply_learning_rates(optimizer, 500, 47238, config)
    assert abs(rates["head"] - 3e-4) < 1e-12
    assert abs(optimizer.param_groups[0]["lr"] - 3e-4) < 1e-12
    assert [group["name"] for group in optimizer.param_groups] == ["head", "keypoints"]


def test_synthetic_dataset_batch_and_validation(tmp_path):
    root = generate_synthetic_dataset(tmp_path / "data", seed=5, train_lengths=(72, 72), val_lengths=(72, 72))
    normalization = load_normalization(root / "normalization.json")
    train_ds = TrackDataset(root, "train", normalization)
    val_ds = TrackDataset(root, "val", normalization)
    assert len(train_ds) == 2 and len(val_ds) == 2
    sources = {train_ds.meta(i)["source"] for i in range(len(train_ds))}
    assert sources == {"web", "bedlam2"}

    rng = np.random.default_rng(1)
    aug = np.random.default_rng(2)
    choices = sample_mixed_choices(
        train_ds,
        rng,
        aug,
        batch=2,
        fraction=0.15,
        expected_windows=(1, 2),
        mirror_probability=0.5,
        reset_probability=0.1,
        random_lengths=(8, 64),
    )
    assert len(choices) == 2
    assert all(choice["lo"] <= choice["centers"][0] < choice["hi"] for choice in choices)
    assert all(8 <= length <= 64 for choice in choices for length in choice["lengths"])

    config = load_config()
    sequence = build_sequence_batch(
        train_ds,
        choices,
        normalization,
        config,
        training=True,
        person_encoder=None,
        device="cpu",
        online_person=False,
    )
    assert sequence
    total_weights = torch.zeros(len(choices))
    for step in sequence:
        count = step["features"].shape[0]
        assert step["features"].shape == (count, 64, 8075)
        assert step["keypoint_input"].shape == (count, 64, 6528)
        assert step["target"]["R_pelvis_c"].shape == (count, 64, 3, 3)
        assert step["target"]["padding_valid"].shape == (count, 64)
        total_weights[step["indices"]] += step["weights"].detach()
        assert torch.all(step["commit"] <= step["valid"])
    torch.testing.assert_close(
        total_weights,
        torch.full((len(choices),), 1.0 / len(choices)),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(total_weights.sum(), torch.tensor(1.0), atol=1e-6, rtol=1e-6)

    # Occlusion never removes supervision and only touches person tokens.
    heavy_config = load_config()
    heavy_config["training"]["occlusion"]["heavy_probability"] = 1.0
    heavy = build_sequence_batch(
        train_ds,
        [dict(choices[0])],
        normalization,
        heavy_config,
        training=True,
        person_encoder=None,
        device="cpu",
        online_person=False,
    )
    base = build_sequence_batch(
        train_ds,
        [dict(choices[0])],
        normalization,
        config,
        training=True,
        person_encoder=None,
        device="cpu",
        online_person=False,
    )
    changed = False
    for h_step, b_step in zip(heavy, base):
        if h_step["features"].shape[0] == 0:
            continue
        torch.testing.assert_close(
            h_step["features"][..., 6528:], b_step["features"][..., 6528:], atol=0, rtol=0
        )
        changed |= bool((h_step["features"] != b_step["features"]).any())
    assert changed


def test_train_model_synthetic_one_step(tmp_path):
    config = load_config()
    root = generate_synthetic_dataset(tmp_path / "data", seed=7, train_lengths=(72, 72), val_lengths=(72, 72))
    normalization = load_normalization(root / "normalization.json")
    train_ds = TrackDataset(root, "train", normalization)
    val_ds = TrackDataset(root, "val", normalization)
    student = StreamingStudent(
        **student_kwargs_from_model_config(
            {
                "token_dim": 32,
                "temporal_layers": 1,
                "attention_heads": 2,
                "ffn_dim": 64,
                "dropout": 0.1,
            }
        )
    )
    model = DeepOSRModel(student=student, person_encoder=None)
    out = tmp_path / "run"
    result = train_model(
        config,
        model,
        train_ds,
        normalization=normalization,
        val_dataset=val_ds,
        output_dir=out,
        steps=1,
        batch_sequences=2,
        device="cpu",
        online_person=False,
        seed=3,
        validate=True,
        verbose=False,
    )
    assert result["steps"] == 1
    assert np.isfinite(result["loss"]["total"])
    assert result["validation"] is not None
    assert (out / "checkpoint.pt").is_file()
    assert (out / "metrics.json").is_file()

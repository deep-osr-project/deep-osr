"""Validation runner: fixed-h0 64/32 window inference and hierarchical scoring."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import TrackDataset
from ..data.features import track_visible
from ..metrics import aggregate_tracks, measure_track, selection_score
from .windows import predict_track


@contextmanager
def _validation_precision():
    """Keep validation in FP32 with TF32 disabled on CUDA."""
    if not torch.cuda.is_available():
        yield
        return
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


def evaluate_dataset(
    model,
    dataset: TrackDataset,
    config: dict,
    *,
    step: int | None = None,
    device=None,
    scene_encoder=None,
    normalization: dict | None = None,
) -> dict:
    """Evaluate ``model`` on every validation track and aggregate the selection score."""
    student = model.student if hasattr(model, "student") else model
    person_encoder = getattr(model, "person_encoder", None)
    if device is None:
        try:
            device = next(student.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    student.eval()
    validation_cfg = config.get("validation", {})
    center_l0 = bool(validation_cfg.get("per_window_l0_centering", True))
    batch_size = int(validation_cfg.get("window_batch_size", 1))

    grouped_rows: dict[str, list[dict]] = {}
    with _validation_precision():
        for index in range(len(dataset)):
            meta = dataset.meta(index)
            track = dataset.track(index)
            features = dataset.track_features(
                index,
                person_encoder=person_encoder,
                scene_encoder=scene_encoder,
                device=device,
                normalization=normalization or dataset.normalization,
            )
            visible = track_visible(track)
            prediction = predict_track(
                student,
                features,
                visible,
                batch_size=batch_size,
                center_l0=center_l0,
                fade=True,
                device=device,
            )
            group_names = list(meta.get("eval_groups") or [])
            if not group_names:
                group_names = [meta.get("collection") or "all"]
            track_meta = {
                "id": meta["id"],
                "video": meta["id"],
                "fps": meta["fps"],
                "source": meta.get("source"),
            }
            row = measure_track(track_meta, track, prediction)
            for name in group_names:
                grouped_rows.setdefault(name, []).append(row)

    groups = {}
    for name in sorted(grouped_rows):
        rows = grouped_rows[name]
        groups[name] = {
            "videos": len({row["video"] for row in rows}),
            "tracks": len(rows),
            "metrics": aggregate_tracks(rows),
        }
    group_scores = {
        name: summary["metrics"]["groups"]["all"]["four_axis_mean"]
        for name, summary in groups.items()
    }
    primary_groups = config.get("evaluation", {}).get("selection_groups") or config.get(
        "data", {}
    ).get("validation_groups", {}).get("selection", ["webdance_68", "webcosplay"])
    report = {
        "step": step,
        "inference_state_mode": validation_cfg.get("inference_state_mode", "fixed_h0"),
        "test_used": False,
        "bedlam_validation": False,
        "groups": groups,
        "selection": {
            "primary_groups": list(primary_groups),
            "score": selection_score(group_scores, primary_groups),
        },
    }
    return report

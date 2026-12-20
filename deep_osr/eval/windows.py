"""Validation windowing: 64-frame windows, stride 32, centre-32 commit, seam fade."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..data.sampling import Window, windows

WINDOW_KEYS = ("R_pelvis_c", "R_chest_c", "g_c", "v_gv", "l0")


def reset_required(reason: str, gap_frames: int) -> bool:
    if gap_frames < 0:
        raise ValueError("negative gap")
    if reason not in ("none", "first", "cut", "identity_change", "identity_uncertain", "seek", "gap_long"):
        raise ValueError("unknown reset reason")
    return reason != "none" or gap_frames > 15


def blend_rotation(a, b, weight):
    left = Rotation.from_matrix(a)
    relative = left.inv() * Rotation.from_matrix(b)
    return (
        left * Rotation.from_rotvec(relative.as_rotvec() * np.asarray(weight)[..., None])
    ).as_matrix().astype(np.float32)


def assemble(predictions, size: int, fade: bool = False) -> dict[str, np.ndarray]:
    """Assemble committed centre-32 blocks; optionally blend seams over +/-4 frames."""
    keys = WINDOW_KEYS
    output = {
        key: np.empty((size, *predictions[0][1][key].shape[1:]), np.float32) for key in keys
    }
    covered = np.zeros(size, int)
    for window, pred in predictions:
        mask = window.commit()
        rows = window.indices()[mask]
        for key in keys:
            output[key][rows] = pred[key][mask]
        covered[rows] += 1
    if not np.all(covered == 1):
        raise ValueError("center outputs do not cover the track exactly once")
    if fade:
        for (left, a), (right, b) in zip(predictions, predictions[1:]):
            seam = right.center
            rows = np.arange(max(0, seam - 4), min(size, seam + 4))
            weight = ((rows - (seam - 4)) + 0.5) / 8.0
            ia = rows - left.start
            ib = rows - right.start
            for key in keys:
                va, vb = a[key][ia], b[key][ib]
                if key.startswith("R_"):
                    value = blend_rotation(va, vb, weight)
                else:
                    w = weight.reshape((-1,) + (1,) * (va.ndim - 1))
                    value = (1 - w) * va + w * vb
                    if key == "g_c":
                        value = value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-8)
                output[key][rows] = value
    return output


def stream_fixed_h0(
    student,
    features: np.ndarray,
    visible: np.ndarray,
    *,
    batch_size: int = 8,
    center_l0: bool = True,
    device=None,
):
    """Run overlapping stride-32 windows with fixed h0 and committed-centre outputs."""
    size = len(features)
    all_windows = windows(size)
    if device is None:
        device = next(student.parameters()).device
    result = []
    for first in range(0, len(all_windows), batch_size):
        chunk = all_windows[first:first + batch_size]
        values = np.zeros((len(chunk), 64, features.shape[1]), np.float32)
        valid = np.zeros((len(chunk), 64), bool)
        for row, window in enumerate(chunk):
            keep = window.valid()
            rows = window.indices()[keep]
            values[row, keep] = features[rows]
            valid[row] = keep
        tensor = torch.from_numpy(values).to(device)
        valid_tensor = torch.from_numpy(valid).to(device)
        with torch.inference_mode():
            output = student.infer_window(tensor, valid_tensor)
        host = {key: value.float().cpu().numpy() for key, value in output.items()}
        for row, window in enumerate(chunk):
            keep = window.valid()
            pred = {key: host[key][row] for key in host}
            if center_l0:
                pred["l0"] = pred["l0"] - pred["l0"][keep].mean()
            result.append((window, pred))
    return result


def predict_track(
    student,
    features: np.ndarray,
    visible: np.ndarray,
    *,
    batch_size: int = 8,
    center_l0: bool = True,
    fade: bool = True,
    device=None,
) -> dict[str, np.ndarray]:
    """Return assembled track predictions using 64/32 centre output and seam fade."""
    raw = stream_fixed_h0(
        student,
        features,
        visible,
        batch_size=batch_size,
        center_l0=center_l0,
        device=device,
    )
    return assemble(raw, len(features), fade)

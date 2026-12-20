"""Training augmentations: consistent mirroring, person-token occlusion, keypoint targets."""
from __future__ import annotations

import numpy as np

PERSON_DIM = 6528
LEFT_RIGHT = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
MIRROR_X = np.diag([-1.0, 1.0, 1.0]).astype(np.float32)


def crop_keypoints(points: np.ndarray, boxes: np.ndarray, mirror: bool = False):
    """Map image-space keypoints [N, 17, 3] into 10%-margin crop coordinates."""
    points = np.asarray(points, np.float32)
    boxes = np.asarray(boxes, np.float32)
    span = boxes[:, 2:] - boxes[:, :2]
    origin = np.floor(boxes[:, :2] - 0.1 * span)
    end = np.ceil(boxes[:, 2:] + 0.1 * span)
    xy = (points[..., :2] - origin[:, None, :]) / (end - origin)[:, None, :]
    confidence = np.nan_to_num(points[..., 2], nan=0.0, posinf=0.0, neginf=0.0)
    outside = (xy < 0).any(-1) | (xy > 1).any(-1) | ~np.isfinite(xy).all(-1)
    confidence[outside] = 0
    xy = np.nan_to_num(xy)
    if mirror:
        xy = xy[:, LEFT_RIGHT].copy()
        xy[..., 0] = 1.0 - xy[..., 0]
        confidence = confidence[:, LEFT_RIGHT]
    return xy.astype(np.float32), confidence.astype(np.float32)


def mirror_rotations(rotations: np.ndarray) -> np.ndarray:
    return MIRROR_X @ np.asarray(rotations) @ MIRROR_X


def mirror_vectors(vectors: np.ndarray) -> np.ndarray:
    value = np.array(vectors, copy=True)
    value[..., 0] *= -1
    return value


def occlude(
    features: np.ndarray,
    visible: np.ndarray,
    commit: np.ndarray,
    seed: int,
    enabled: bool = True,
    *,
    inplace: bool = False,
    heavy_probability: float = 0.0,
):
    """Occlude person tokens (CLS + grid) and mark occluded frames invisible.

    Heavy occlusion (probability ``heavy_probability``) zeros a contiguous run
    of ``round(u * 32)`` frames with ``u in [0.7, 1.0]`` inside the committed
    region. Otherwise light occlusion occurs with probability 0.3: 4--16
    random committed frames are either zeroed or receive Gaussian noise
    (sigma 0.1), each with probability 0.5. Geometry and scene tokens are never
    modified; pose supervision remains active for occluded frames.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(features) if inplace else np.array(features, copy=True)
    seen = np.asarray(visible) if inplace else np.array(visible, copy=True)
    if x.ndim != 2:
        raise ValueError("occlude expects [T, D] features")
    person_dim = min(PERSON_DIM, x.shape[1])
    commit = np.asarray(commit, bool)
    if heavy_probability and rng.random() < heavy_probability:
        length = int(round(float(rng.uniform(0.7, 1.0)) * 32))
        if len(commit) == 64:
            first = int(rng.integers(16, 49 - length))
            chosen = np.arange(first, first + length)
            chosen = chosen[commit[chosen]]
        else:
            available = np.flatnonzero(commit)
            chosen = available[:0]
        if enabled:
            x[chosen, :person_dim] = 0
            seen[chosen] = False
        return x, seen, {
            "applied": bool(enabled),
            "mode": "zero",
            "kind": "heavy",
            "rows": chosen.tolist(),
            "requested_length": length,
        }
    indices = np.flatnonzero(commit)
    apply = rng.random() < 0.3
    length = min(len(indices), int(rng.integers(4, 17)))
    if not length:
        return x, seen, {"applied": False}
    start = int(rng.integers(len(indices) - length + 1))
    mode = "zero" if rng.random() < 0.5 else "noise"
    chosen = indices[start:start + length]
    if enabled and apply:
        if mode == "zero":
            x[chosen, :person_dim] = 0
        else:
            noise = rng.normal(0.0, 0.1, size=(len(chosen), person_dim)).astype(np.float32)
            x[chosen, :person_dim] += noise
        seen[chosen] = False
    return x, seen, {"applied": bool(enabled and apply), "mode": mode, "rows": chosen.tolist()}

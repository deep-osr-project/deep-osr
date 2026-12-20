"""Feature construction from person crops, scene frames, and box geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

FEATURE_DIM = 8075
PERSON_DIM = 6528
GEOMETRY_DIM = 11
SCENE_DIM = 1536
FEATURE_MEAN_PATH = "input_normalization.json"


def load_normalization(source: str | Path | dict) -> dict[str, np.ndarray]:
    """Load flat 8,075-d ``mean``/``scale`` statistics."""
    if isinstance(source, dict):
        data = source
    else:
        data = json.loads(Path(source).read_text())
    mean = np.asarray(data["mean"], dtype=np.float32)
    scale = np.asarray(data["scale"], dtype=np.float32)
    if mean.shape != (FEATURE_DIM,) or scale.shape != (FEATURE_DIM,):
        raise ValueError("normalization must contain 8,075 mean and scale entries")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("invalid normalization statistics")
    return {"mean": mean, "scale": scale}


def normalize_raw_features(raw: np.ndarray, normalization: dict) -> np.ndarray:
    """Apply x = (features - mean) / scale in float32."""
    raw = np.asarray(raw, dtype=np.float32)
    mean = np.asarray(normalization["mean"], dtype=np.float32)
    scale = np.asarray(normalization["scale"], dtype=np.float32)
    if raw.shape[-1] != FEATURE_DIM:
        raise ValueError(f"expected {FEATURE_DIM} raw features, got {raw.shape[-1]}")
    return ((raw - mean) / scale).astype(np.float32, copy=False)


def crop_valid(boxes, image_size) -> np.ndarray:
    """Check boxes produce safe expanded crops for an image size (W, H)."""
    width, height = map(float, image_size)
    if min(width, height) <= 0:
        raise ValueError("invalid image dimensions")
    boxes = np.asarray(boxes, np.float64)
    span = boxes[..., 2:] - boxes[..., :2]
    bounds = np.concatenate(
        (np.floor(boxes[..., :2] - 0.1 * span), np.ceil(boxes[..., 2:] + 0.1 * span)),
        axis=-1,
    )
    crop_span = bounds[..., 2:] - bounds[..., :2]
    return (
        np.isfinite(boxes).all(-1)
        & (boxes[..., 2:] > boxes[..., :2]).all(-1)
        & (bounds >= [-2 * width, -2 * height, -2 * width, -2 * height]).all(-1)
        & (bounds <= [3 * width, 3 * height, 3 * width, 3 * height]).all(-1)
        & (crop_span.prod(-1) <= 4 * width * height)
    )


def crop_person(frame: np.ndarray, box) -> np.ndarray:
    """Expand a person box by 10%, crop with black padding, and resize bicubically to 224."""
    frame = np.asarray(frame)
    box = np.asarray(box, float)
    if not np.isfinite(box).all() or not (box[2] > box[0] and box[3] > box[1]):
        raise ValueError("invalid person box")
    x1, y1, x2, y2 = map(float, box)
    margin_x, margin_y = (x2 - x1) * 0.1, (y2 - y1) * 0.1
    left, top = int(np.floor(x1 - margin_x)), int(np.floor(y1 - margin_y))
    right, bottom = int(np.ceil(x2 + margin_x)), int(np.ceil(y2 + margin_y))
    height, width = frame.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x3, y3 = min(width, right), min(height, bottom)
    if x3 <= x0 or y3 <= y0:
        cropped = Image.new("RGB", (right - left, bottom - top))
    else:
        cropped = Image.fromarray(np.ascontiguousarray(frame[y0:y3, x0:x3])).crop(
            (left - x0, top - y0, right - x0, bottom - y0)
        )
    return np.asarray(cropped.resize((224, 224), Image.Resampling.BICUBIC))


def resize_scene_frame(frame: np.ndarray) -> np.ndarray:
    """Resize a full frame bicubically to 224x224 RGB."""
    return np.asarray(Image.fromarray(np.asarray(frame)).resize((224, 224), Image.Resampling.BICUBIC))


def jpeg_roundtrip(image: np.ndarray, quality: int = 95, subsampling: int = 2) -> np.ndarray:
    """Encode and decode a crop as JPEG (default quality 95, 4:2:0)."""
    import io

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image)).save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.asarray(decoded).copy()


def difference(values, reset) -> np.ndarray:
    values = np.asarray(values, np.float32)
    result = np.zeros_like(values)
    if len(values) > 1:
        result[1:] = values[1:] - values[:-1]
    result[np.asarray(reset, bool)] = 0
    return result


def geometry(boxes, size, K, reset) -> np.ndarray:
    """Raw 11-d box geometry: centre/width/height/log-height, differences, focal/height."""
    boxes = np.asarray(boxes, np.float64)
    width, height = map(float, size)
    wh = boxes[:, 2:] - boxes[:, :2]
    if min(width, height) <= 0 or np.any(wh <= 0) or not np.isfinite(boxes).all():
        raise ValueError("invalid original-image geometry")
    center = (boxes[:, :2] + boxes[:, 2:]) / 2 / [width, height]
    normalized_wh = wh / [width, height]
    absolute = np.column_stack((center, normalized_wh, np.log(normalized_wh[:, 1])))
    focal = np.asarray(K)[..., 0, 0] / height
    focal = np.broadcast_to(focal, (len(boxes),))
    return np.column_stack((absolute, difference(absolute, reset), focal)).astype(np.float32)


def missing_geometry(boxes, size, K, reset, valid) -> np.ndarray:
    """Geometry with invalid rows replaced safely, discontinuities at gaps, and zeros restored."""
    boxes = np.asarray(boxes, float)
    valid = np.asarray(valid, bool)
    safe = np.array(boxes, copy=True)
    safe[~valid] = [0, 0, 1, 1]
    discontinuity = np.array(reset, bool, copy=True) | ~valid
    if len(discontinuity) > 1:
        discontinuity[1:] |= ~valid[:-1]
    result = geometry(safe, size, K, discontinuity)
    result[~valid] = 0
    return result


def mirror_geometry(value: np.ndarray) -> np.ndarray:
    """Reflect box geometry x and its temporal difference across image centre."""
    value = np.array(value, copy=True)
    value[:, 0] = 1 - value[:, 0]
    value[:, 5] *= -1
    return value


def scene_with_difference(scene_features, reset) -> tuple[np.ndarray, np.ndarray]:
    """Round scene features through float16, then build and append frame differences."""
    scene = np.asarray(scene_features, np.float16).astype(np.float32)
    delta = np.zeros_like(scene)
    if len(scene) > 1:
        delta[1:] = scene[1:] - scene[:-1]
    delta[np.asarray(reset, bool)] = 0
    return scene, delta


def track_reset(track: dict, fps: float | None = None) -> np.ndarray:
    """Return the stored reset mask, or derive it from continuity and input gaps."""
    from ..metrics import continuity, reset_after_gaps

    if "reset" in track:
        reset = np.asarray(track["reset"], bool)
        return reset
    fps = float(fps if fps is not None else track["meta"]["fps"])
    base = continuity(track, fps)
    return reset_after_gaps(np.asarray(track["valid"], bool), base)


def track_visible(track: dict) -> np.ndarray:
    return np.asarray(track["visible"], bool) & np.asarray(track["valid"], bool)


def track_segment_ids(track: dict) -> np.ndarray:
    from ..metrics import reset_after_gaps

    valid = np.asarray(track["valid"], bool)
    reset = track_reset(track, track["meta"]["fps"])
    return np.cumsum(reset_after_gaps(valid, reset)).astype(np.int64)


def geometry_normalized(track: dict, normalization: dict, mirror: bool = False) -> np.ndarray:
    """Return per-frame normalized geometry [T, 11] with invalid rows zeroed."""
    meta = track["meta"]
    valid = np.asarray(track["valid"], bool)
    reset = track_reset(track, meta["fps"])
    raw = missing_geometry(track["boxes"], meta["source_size"], track["K"], reset, valid)
    if mirror:
        raw = mirror_geometry(raw)
    mean = normalization["mean"][PERSON_DIM:PERSON_DIM + GEOMETRY_DIM]
    scale = normalization["scale"][PERSON_DIM:PERSON_DIM + GEOMETRY_DIM]
    result = ((raw - mean) / scale).astype(np.float32)
    result[~valid] = 0
    return result


def scene_normalized(
    track: dict,
    normalization: dict,
    mirror: bool = False,
    scene_encoder=None,
    device: str | None = None,
) -> np.ndarray:
    """Return per-frame normalized 1,536-d scene tokens (frame + frame difference)."""
    meta = track["meta"]
    reset = track_reset(track, meta["fps"])
    if "scene_features" in track and (not mirror or "scene_features_mirror" in track):
        raw = track["scene_features_mirror" if mirror else "scene_features"]
    elif "scene_frames" in track:
        if scene_encoder is None:
            raise ValueError("scene_frames require a frozen scene encoder")
        raw = encode_scene_frames(scene_encoder, track["scene_frames"], mirror=mirror, device=device)
    elif mirror:
        raise ValueError(
            f"track {meta['id']}: mirror scene features unavailable; provide "
            "scene_features_mirror, raw scene_frames, or disable mirroring"
        )
    else:
        raise ValueError(f"track {meta['id']}: missing scene_features")
    scene, delta = scene_with_difference(raw, reset)
    combined = np.concatenate((scene, delta), axis=1)
    start = PERSON_DIM + GEOMETRY_DIM
    mean = normalization["mean"][start:]
    scale = normalization["scale"][start:]
    return ((combined - mean) / scale).astype(np.float32)


def person_cached_normalized(
    track: dict, rows, mirror: bool, normalization: dict
) -> np.ndarray:
    """Return cached normalized person tokens for selected rows."""
    meta = track["meta"]
    if mirror:
        source = track.get("crop_features_mirror")
        if source is None:
            raise ValueError(
                f"track {meta['id']}: mirror person features unavailable; provide "
                "crop_features_mirror or raw crops with an encoder"
            )
    else:
        source = track.get("crop_features")
        if source is None:
            raise ValueError(f"track {meta['id']}: missing crop_features")
    raw = np.asarray(source)[rows].astype(np.float32)
    mean = normalization["mean"][:PERSON_DIM]
    scale = normalization["scale"][:PERSON_DIM]
    return ((raw - mean) / scale).astype(np.float32)


def assemble_normalized_features(
    person_normalized: np.ndarray,
    geometry_normalized_rows: np.ndarray,
    scene_normalized_rows: np.ndarray,
    valid_rows: np.ndarray,
) -> np.ndarray:
    """Concatenate normalized branches and zero missing person/geometry inputs."""
    features = np.concatenate(
        (person_normalized, geometry_normalized_rows, scene_normalized_rows), axis=-1
    ).astype(np.float32)
    missing = ~np.asarray(valid_rows, bool)
    features[missing, : PERSON_DIM + GEOMETRY_DIM] = 0
    return features


def encode_person_array(
    person_encoder, crops: np.ndarray, *, batch_size: int = 16, device=None
) -> np.ndarray:
    """Encode uint8/float RGB crops [N, 224, 224, 3] to raw [N, 6528] features."""
    import torch

    from ..model.encoders import _tf32_mode, person_features

    if person_encoder is None:
        raise ValueError("a person encoder is required for raw crops")
    if device is None:
        device = next(person_encoder.parameters()).device
    output = np.empty((len(crops), PERSON_DIM), np.float32)
    with torch.no_grad(), _tf32_mode(False):
        for first in range(0, len(crops), batch_size):
            chunk = np.asarray(crops[first:first + batch_size])
            tensor = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
            output[first:first + len(chunk)] = person_features(person_encoder, tensor).float().cpu().numpy()
    return output


def encode_scene_frames(
    scene_encoder, frames: np.ndarray, *, mirror: bool = False, batch_size: int = 16, device=None
) -> np.ndarray:
    """Encode full frames [N, 224, 224, 3] with a frozen scene encoder to [N, 768]."""
    import torch

    from ..model.encoders import _tf32_mode

    if scene_encoder is None:
        raise ValueError("a frozen scene encoder is required")
    if device is None:
        device = next(scene_encoder.parameters()).device
    output = np.empty((len(frames), 768), np.float32)
    with torch.no_grad(), _tf32_mode(False):
        for first in range(0, len(frames), batch_size):
            chunk = np.asarray(frames[first:first + batch_size])
            if mirror:
                chunk = chunk[:, :, ::-1, :].copy()
            tensor = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
            output[first:first + len(chunk)] = scene_encoder(tensor).float().cpu().numpy()
    return output


def heading_target(points: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute heading from pelvis forward, gravity, and hip-midpoint ray through K."""
    from ..metrics import unit

    up = unit(points["g_c"])
    forward = np.asarray(points["R_pelvis_c"])[:, :, 2]
    forward = forward - (forward * up).sum(-1, keepdims=True) * up
    xy = np.asarray(points["kp2d"])[:, [11, 12], :2].mean(1)
    K = np.asarray(points.get("K_per_frame", points["K"]))
    homogeneous = np.column_stack((xy, np.ones(len(xy))))
    inverse = np.linalg.inv(K)
    toward = -(homogeneous @ inverse.T if K.ndim == 2 else np.einsum("nij,nj->ni", inverse, homogeneous))
    toward = toward - (toward * up).sum(-1, keepdims=True) * up
    valid = (np.linalg.norm(forward, axis=-1) > 1e-3) & (np.linalg.norm(toward, axis=-1) > 1e-3)
    toward = unit(toward)
    right = np.cross(up, toward)
    angle = np.arctan2((forward * right).sum(-1), (forward * toward).sum(-1))
    valid &= np.isfinite(angle)
    return np.where(valid, angle, 0).astype(np.float32), valid

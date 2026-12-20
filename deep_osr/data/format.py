"""On-disk track format helpers for training and evaluation data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
REQUIRED_META_KEYS = ("id", "split", "source", "fps", "source_size")
REQUIRED_ARRAYS = (
    "boxes",
    "K",
    "valid",
    "visible",
    "trusted",
    "t_src",
    "shot_id",
    "track_id",
    "R_pelvis_c",
    "R_chest_c",
    "g_c",
    "l0_target",
    "heading",
    "heading_valid",
    "kp2d",
    "height",
    "pelvis_world",
)
OPTIONAL_BOOL_ARRAYS = ("l0_valid", "single_frame", "reset")
# ``reset`` is strongly recommended and expected by the documented format; if
# omitted it is derived from timestamps, shot/track changes, and input gaps.


def load_track(path: str | Path) -> dict:
    """Load one track ``.npz`` file into ``{"meta": dict, ...arrays}``."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if "meta" not in archive.files:
            raise ValueError(f"{path}: missing meta field")
        meta = json.loads(archive["meta"].item())
        result = {"meta": meta}
        for name in archive.files:
            if name != "meta":
                result[name] = archive[name]
    return result


def save_track(path: str | Path, meta: dict, arrays: dict[str, np.ndarray]) -> None:
    """Save one track in the documented ``.npz`` layout."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": np.array(json.dumps(meta, sort_keys=True))}
    for name, value in arrays.items():
        payload[name] = np.asarray(value)
    np.savez(path, **payload)


def validate_track(track: dict, *, require_person: bool = True, require_scene: bool = True) -> None:
    """Basic schema and shape checks for a loaded track."""
    meta = track["meta"]
    for key in REQUIRED_META_KEYS:
        if key not in meta:
            raise ValueError(f"track meta missing {key!r}")
    if meta["source"] not in ("web", "bedlam2"):
        raise ValueError(f"track source must be 'web' or 'bedlam2', got {meta['source']!r}")
    if meta["split"] not in ("train", "val"):
        raise ValueError(f"track split must be 'train' or 'val', got {meta['split']!r}")
    for key in REQUIRED_ARRAYS:
        if key not in track:
            raise ValueError(f"track {meta['id']}: missing array {key!r}")
    length = len(np.asarray(track["trusted"]))
    if length < 1:
        raise ValueError(f"track {meta['id']}: empty track")
    shapes = {
        "boxes": (length, 4),
        "valid": (length,),
        "visible": (length,),
        "trusted": (length,),
        "t_src": (length,),
        "shot_id": (length,),
        "track_id": (length,),
        "R_pelvis_c": (length, 3, 3),
        "R_chest_c": (length, 3, 3),
        "g_c": (length, 3),
        "l0_target": (length,),
        "heading": (length,),
        "heading_valid": (length,),
        "kp2d": (length, 17, 3),
        "height": (length,),
        "pelvis_world": (length, 3),
    }
    for key, expected in shapes.items():
        actual = tuple(np.asarray(track[key]).shape)
        if actual != expected:
            raise ValueError(f"track {meta['id']}: {key} shape {actual}, expected {expected}")
    K = np.asarray(track["K"])
    if K.shape not in ((3, 3), (length, 3, 3)):
        raise ValueError(f"track {meta['id']}: K must be [3,3] or [T,3,3]")
    for key in OPTIONAL_BOOL_ARRAYS:
        if key in track and tuple(np.asarray(track[key]).shape) != (length,):
            raise ValueError(f"track {meta['id']}: {key} must have length T")
    if require_person:
        has_crops = "crops" in track and tuple(np.asarray(track["crops"]).shape) == (length, 224, 224, 3)
        has_features = "crop_features" in track and tuple(np.asarray(track["crop_features"]).shape) == (length, 6528)
        if not (has_crops or has_features):
            raise ValueError(f"track {meta['id']}: need crops or crop_features")
    if require_scene:
        has_frames = "scene_frames" in track and tuple(np.asarray(track["scene_frames"]).shape) == (length, 224, 224, 3)
        has_features = "scene_features" in track and tuple(np.asarray(track["scene_features"]).shape) == (length, 768)
        if not (has_frames or has_features):
            raise ValueError(f"track {meta['id']}: need scene_frames or scene_features")
    if meta["source"] == "bedlam2" and meta["split"] != "train":
        raise ValueError("BEDLAM2 tracks are training-only")


def list_track_files(root: str | Path) -> list[Path]:
    return sorted((Path(root) / "tracks").glob("*.npz"))


def write_normalization(path: str | Path, mean, scale) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    if mean.shape != (8075,) or scale.shape != (8075,):
        raise ValueError("normalization must have 8075 entries")
    path.write_text(json.dumps({"mean": mean.tolist(), "scale": scale.tolist()}))

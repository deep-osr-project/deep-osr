"""Small synthetic dataset generator for CPU end-to-end checks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..metrics import unit
from .features import heading_target
from .format import save_track, write_normalization

DEFAULT_TRAIN_LENGTHS = (256, 128, 160, 128, 128, 96)
DEFAULT_VAL_LENGTHS = (96, 96, 96, 96)


def _smooth_rotations(times: np.ndarray, phase: float) -> tuple[np.ndarray, np.ndarray]:
    yaw = 0.28 * np.sin(2.1 * times + phase) + 0.10 * np.sin(4.3 * times + 0.4 * phase)
    pitch = 0.16 * np.sin(2.6 * times + 0.7 * phase) + 0.06 * np.cos(4.9 * times)
    roll = 0.14 * np.sin(2.9 * times + 1.3 * phase) + 0.05 * np.cos(5.3 * times)
    delta = Rotation.from_euler("yxz", np.column_stack((yaw, pitch, roll))).as_matrix()
    front = np.diag([1.0, -1.0, -1.0])
    pelvis = delta @ front[None]
    twist = 0.24 * np.sin(2.4 * times + 0.4 * phase) + 0.08 * np.sin(5.1 * times)
    q = Rotation.from_euler("y", twist[:, None]).as_matrix()
    chest = pelvis @ q.transpose(0, 2, 1)
    return pelvis.astype(np.float32), chest.astype(np.float32)


def _keypoints(length: int, width: int, height: int, times: np.ndarray) -> np.ndarray:
    base = np.array(
        [
            [0.50, 0.12], [0.48, 0.10], [0.52, 0.10], [0.46, 0.14], [0.54, 0.14],
            [0.42, 0.28], [0.58, 0.28], [0.40, 0.42], [0.60, 0.42], [0.38, 0.55],
            [0.62, 0.55], [0.45, 0.52], [0.55, 0.52], [0.44, 0.74], [0.56, 0.74],
            [0.43, 0.93], [0.57, 0.93],
        ],
        dtype=np.float32,
    )
    sway = 0.01 * np.sin(0.3 * times)[:, None, None]
    xy = (base[None, :, :] + sway) * np.array([width, height], dtype=np.float32)[None, None, :]
    confidence = np.full((length, 17, 1), 0.9, dtype=np.float32)
    return np.concatenate((xy, confidence), axis=-1).astype(np.float32)


def _synthetic_track(
    *,
    length: int,
    fps: float,
    seed: int,
    source: str,
    collection: str | None,
    eval_groups: list[str] | None,
    shot_boundary: int | None = None,
    gap: tuple[int, int] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    width, height = 640, 480
    times = np.arange(length, dtype=np.float64) / fps
    phase = float(rng.uniform(0, 2 * np.pi))
    R_pelvis, R_chest = _smooth_rotations(times, phase)

    gravity = np.stack(
        (
            0.10 * np.sin(2.2 * times + phase),
            -np.ones(length),
            0.08 * np.cos(2.7 * times + phase),
        ),
        axis=1,
    )
    gravity = unit(gravity).astype(np.float32)

    boxes = np.empty((length, 4), np.float32)
    center_x = width * (0.5 + 0.08 * np.sin(0.2 * times + phase))
    center_y = height * (0.55 + 0.04 * np.cos(0.24 * times + phase))
    box_w = width * (0.30 + 0.02 * np.sin(0.17 * times))
    box_h = height * (0.50 + 0.03 * np.cos(0.19 * times))
    boxes[:, 0] = center_x - box_w / 2
    boxes[:, 2] = center_x + box_w / 2
    boxes[:, 1] = center_y - box_h / 2
    boxes[:, 3] = center_y + box_h / 2
    K = np.array([[500.0, 0.0, width / 2], [0.0, 500.0, height / 2], [0.0, 0.0, 1.0]], np.float32)

    valid = np.ones(length, bool)
    visible = np.ones(length, bool)
    trusted = np.ones(length, bool)
    l0_valid = np.ones(length, bool)
    single_frame = np.zeros(length, bool)
    if gap is not None:
        start, end = gap
        valid[start:end] = False
        visible[start:end] = False
        trusted[start:end] = False
        l0_valid[start:end] = False
    shot_id = np.zeros(length, np.int32)
    if shot_boundary is not None:
        shot_id[shot_boundary:] = 1
    track_id = np.zeros(length, np.int32)
    reset = np.zeros(length, bool)
    reset[0] = True
    if len(times) > 1:
        reset[1:] = ~np.isclose(np.diff(times), 1.0 / fps, atol=1e-6, rtol=0)
    reset[1:] |= shot_id[1:] != shot_id[:-1]
    # First valid frame after a gap > 15 frames starts a new segment.
    gap_count = 0
    for i in range(length):
        if reset[i]:
            gap_count = 0
        if valid[i]:
            if gap_count > 15:
                reset[i] = True
            gap_count = 0
        else:
            gap_count += 1

    kp2d = _keypoints(length, width, height, times)
    height_m = np.full(length, 1.65, np.float32)
    pelvis_world = np.stack(
        (
            0.03 * np.sin(2.0 * times + phase),
            0.96 + 0.11 * np.sin(2.5 * times + phase) + 0.04 * np.sin(4.6 * times),
            0.02 * np.cos(2.3 * times),
        ),
        axis=1,
    ).astype(np.float32)
    l0_target = (
        0.05 * np.sin(2.4 * times + phase) + 0.02 * np.sin(4.7 * times)
    ).astype(np.float32)
    heading_angle, heading_valid = heading_target(
        {"R_pelvis_c": R_pelvis, "g_c": gravity, "kp2d": kp2d, "K": K}
    )
    heading_angle = np.where(heading_valid, heading_angle, 0).astype(np.float32)

    crop_features = rng.standard_normal((length, 6528)).astype(np.float32)
    crop_features_mirror = rng.standard_normal((length, 6528)).astype(np.float32)
    scene_features = rng.standard_normal((length, 768)).astype(np.float16)
    scene_features_mirror = rng.standard_normal((length, 768)).astype(np.float16)

    meta = {
        "id": f"{collection or source}_{seed}",
        "split": None,  # filled by caller
        "source": source,
        "collection": collection,
        "fps": float(fps),
        "source_size": [width, height],
        "eval_groups": list(eval_groups or []),
        "generator": "deep_osr.data.synthetic",
    }
    arrays = {
        "boxes": boxes,
        "K": K,
        "valid": valid,
        "visible": visible,
        "trusted": trusted,
        "l0_valid": l0_valid,
        "single_frame": single_frame,
        "t_src": times.astype(np.float64),
        "shot_id": shot_id,
        "track_id": track_id,
        "reset": reset,
        "R_pelvis_c": R_pelvis,
        "R_chest_c": R_chest,
        "g_c": gravity,
        "l0_target": l0_target,
        "heading": heading_angle,
        "heading_valid": heading_valid.astype(bool),
        "kp2d": kp2d,
        "height": height_m,
        "pelvis_world": pelvis_world,
        "crop_features": crop_features,
        "crop_features_mirror": crop_features_mirror,
        "scene_features": scene_features,
        "scene_features_mirror": scene_features_mirror,
    }
    return meta, arrays


def generate_synthetic_dataset(
    root: str | Path,
    *,
    seed: int = 17,
    train_lengths=DEFAULT_TRAIN_LENGTHS,
    val_lengths=DEFAULT_VAL_LENGTHS,
    fps: float = 30.0,
) -> Path:
    """Write a small valid dataset (web and BEDLAM2 training tracks, labelled val tracks)."""
    root = Path(root)
    tracks = root / "tracks"
    tracks.mkdir(parents=True, exist_ok=True)
    write_normalization(root / "normalization.json", np.zeros(8075), np.ones(8075))

    train_specs = []
    for i, length in enumerate(train_lengths):
        is_bedlam = i >= max(1, len(train_lengths) - 2)
        if is_bedlam:
            spec = dict(source="bedlam2", collection=None, eval_groups=None)
        else:
            collection = "web_dance" if i % 2 == 0 else "web_cosplay"
            spec = dict(source="web", collection=collection, eval_groups=None)
        spec.update(length=int(length))
        if i == 2 and length >= 96:
            spec["shot_boundary"] = int(length // 2)
        if i == 3 and length >= 96:
            spec["gap"] = (40, 60)
        train_specs.append(spec)

    val_specs = []
    for i, length in enumerate(val_lengths):
        collection = "web_dance" if i < len(val_lengths) // 2 else "web_cosplay"
        groups = ["webdance_68", "webdance"] if collection == "web_dance" else ["webcosplay"]
        val_specs.append(
            dict(length=int(length), source="web", collection=collection, eval_groups=groups)
        )

    counter = seed
    for split, specs in (("train", train_specs), ("val", val_specs)):
        for i, spec in enumerate(specs):
            length = spec.pop("length")
            meta, arrays = _synthetic_track(
                length=length,
                fps=fps,
                seed=counter,
                source=spec["source"],
                collection=spec["collection"],
                eval_groups=spec["eval_groups"],
                shot_boundary=spec.get("shot_boundary"),
                gap=spec.get("gap"),
            )
            meta["split"] = split
            meta["id"] = f"{meta['id']}_{split}_{i}"
            track_path = tracks / (meta["id"].replace("/", "_") + ".npz")
            save_track(track_path, meta, arrays)
            if split == "train":
                counter += 1
            else:
                counter += 1000 + i
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    path = generate_synthetic_dataset(args.out, seed=args.seed)
    print(path)


if __name__ == "__main__":
    main()

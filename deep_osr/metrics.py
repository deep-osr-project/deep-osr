"""Detrended correlation metric, hierarchical aggregation, and selection score."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .axes import AXES, angles

SPIKE_THRESHOLDS = {"L0": 15.0, "pitch": 30.0, "roll": 30.0, "twist": 30.0}
FACING_NAMES = ("front", "side", "back")
POSITION_NAMES = ("frames_0_15", "frames_16_63", "frames_64_plus")


def unit(value):
    value = np.asarray(value, np.float64)
    return value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)


def rotation_error_degrees(predicted, reference):
    relative = np.asarray(predicted).swapaxes(-1, -2) @ np.asarray(reference)
    return np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def gravity_error_degrees(predicted, reference):
    p = np.asarray(predicted, float)
    r = np.asarray(reference, float)
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    r = r / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip((p * r).sum(-1), -1, 1)))


def continuity(target, fps):
    """Reset markers from timestamp gaps, shot changes, and track changes."""
    times = np.asarray(target["t_src"])
    reset = np.zeros(len(times), bool)
    if len(reset):
        reset[0] = True
        reset[1:] = ~np.isclose(np.diff(times), 1.0 / fps, atol=1e-6, rtol=0)
    for name in ("shot_id", "track_id"):
        if name in target and np.ndim(target[name]) == 1 and len(target[name]) == len(times):
            reset[1:] |= target[name][1:] != target[name][:-1]
    return reset


def reset_after_gaps(valid, reset):
    """Mark the first valid frame after a gap longer than 15 frames as a reset."""
    result = np.array(reset, bool, copy=True)
    gap = 0
    for i, present in enumerate(valid):
        if result[i]:
            gap = 0
        if present:
            if gap > 15:
                result[i] = True
            gap = 0
        else:
            gap += 1
    return result


def gaps_before(visible):
    result = np.zeros(len(visible), np.int64)
    gap = 0
    for i, yes in enumerate(visible):
        result[i] = gap
        gap = 0 if yes else gap + 1
    return result


def shots(segments):
    return list(zip(segments[:-1], segments[1:]))


def rolling_median(x, win):
    win = max(1, int(win) | 1)
    half = win // 2
    pad = np.pad(x, half, mode="edge")
    return np.median(sliding_window_view(pad, 2 * half + 1), axis=-1)[: len(x)]


def one_euro(x, fps, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
    """One Euro filter: smooths jitter while preserving fast movement."""

    def alpha(cut):
        tau = 1.0 / (2 * math.pi * cut)
        return 1.0 / (1.0 + tau * fps)

    x = np.asarray(x, float)
    y = np.empty_like(x, dtype=float)
    if not len(x):
        return y
    y[0] = x[0]
    dx_prev = 0.0
    for i in range(1, len(x)):
        dx = (x[i] - y[i - 1]) * fps
        dx_hat = dx_prev + alpha(d_cutoff) * (dx - dx_prev)
        y[i] = y[i - 1] + alpha(min_cutoff + beta * abs(dx_hat)) * (x[i] - y[i - 1])
        dx_prev = dx_hat
    return y


def bridge_in_shots(x, segments, valid):
    """Linearly interpolate invisible frames inside each shot."""
    y = np.array(x, copy=True)
    for a, b in shots(segments):
        v = valid[a:b]
        if v.all() or not v.any():
            continue
        idx = np.arange(a, b)
        y[a:b] = np.interp(idx, idx[v], x[a:b][v])
    return y


def reject_spikes(x, segments, fps, threshold):
    y = np.array(x, copy=True)
    for a, b in shots(segments):
        if b - a < 5:
            continue
        med = rolling_median(x[a:b], min(int(0.5 * fps) | 1, (b - a) | 1))
        bad = np.abs(x[a:b] - med) > threshold
        y[a:b][bad] = med[bad]
    return y


def detrend(values, segments, fps, valid, axis):
    """Bridge, reject spikes, One Euro filter, then subtract a 2 s rolling median."""
    values = bridge_in_shots(np.asarray(values, float), segments, valid)
    values = one_euro(reject_spikes(values, segments, fps, SPIKE_THRESHOLDS[axis]), fps)
    output = np.zeros_like(values)
    for first, end in shots(segments):
        if end - first >= 5:
            output[first:end] = values[first:end] - rolling_median(
                values[first:end], min(int(2.0 * fps) | 1, (end - first) | 1)
            )
    return output


def correlation(first, second):
    first = np.asarray(first)
    second = np.asarray(second)
    if len(first) < 10 or np.std(first) < 1e-9 or np.std(second) < 1e-9:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def score_axis(predicted, reference, segments, valid, min_frames=30):
    weighted = weight = 0.0
    for first, end in shots(segments):
        mask = valid[first:end]
        if mask.sum() < min_frames:
            continue
        value = correlation(predicted[first:end][mask], reference[first:end][mask])
        if value is not None and np.isfinite(value):
            weighted += value * int(mask.sum())
            weight += int(mask.sum())
    return {"r": weighted / weight if weight else None, "valid_frames": int(weight)}


def facing(target):
    """Pelvis front direction against the person-to-camera ray through the hip midpoint."""
    forward = unit(np.asarray(target["R_pelvis_c"])[:, :, 2])
    centers = np.asarray(target["kp2d"])[:, [11, 12], :2].mean(1)
    homogeneous = np.column_stack((centers, np.ones(len(centers))))
    K = np.asarray(target["K"])
    inverse = np.linalg.inv(K)
    ray = homogeneous @ inverse.T if K.ndim == 2 else np.einsum("nij,nj->ni", inverse, homogeneous)
    toward_camera = -unit(ray)
    angle = np.degrees(np.arccos(np.clip((forward * toward_camera).sum(-1), -1.0, 1.0)))
    bins = np.where(angle < 60.0, 0, np.where(angle <= 120.0, 1, 2))
    return angle, bins


def position_bins(reset):
    last = np.maximum.accumulate(np.where(reset, np.arange(len(reset)), 0))
    position = np.arange(len(reset)) - last
    return position, np.where(position < 16, 0, np.where(position < 64, 1, 2))


def measure_track(track_meta, target, prediction, *, student_twist_threshold=0.0):
    """Compute per-group detrended axis correlations for one track.

    Args:
        track_meta: mapping with ``id`` (video identifier), ``fps``, and optional
            ``source``.
        target: mapping with teacher arrays ``t_src``, ``shot_id``, ``track_id``,
            ``trusted``, ``kp2d``, ``K``, ``R_pelvis_c``, ``R_chest_c``, ``g_c``,
            ``height`` (metres), and ``pelvis_world`` (metres).
        prediction: mapping with ``R_pelvis_c``, ``R_chest_c``, ``g_c``, ``l0``,
            and optional ``v_gv``.
    """
    fps = float(track_meta["fps"])
    n = len(target["t_src"])
    valid = np.asarray(target["trusted"], bool)
    reset = continuity(target, fps)
    position, position_class = position_bins(reset)
    _, direction = facing(target)
    height = float(np.median(target["height"]))

    prediction = dict(prediction)
    if "v_gv" not in prediction:
        prediction["v_gv"] = np.zeros((n, 3), float)
    target = dict(target)
    if "v_gv" not in target:
        target["v_gv"] = np.zeros((n, 3), float)

    pred_axes = angles(prediction, height, fps)
    target_axes = angles(target, height, fps)
    pred_axes["L0"] = np.asarray(prediction["l0"]) * height * 100.0
    target_axes["L0"] = np.asarray(target["pelvis_world"])[:, 1] * 100.0

    boundaries = [*np.flatnonzero(reset), n]
    transformed = {
        axis: (
            detrend(pred_axes[axis], boundaries, fps, valid, axis),
            detrend(target_axes[axis], boundaries, fps, valid, axis),
        )
        for axis in AXES
    }
    masks = {"all": np.ones(n, bool), "long_track": np.zeros(n, bool)}
    for first, end in zip(boundaries[:-1], boundaries[1:]):
        if (end - first) / fps >= 30.0:
            masks["long_track"][first:end] = True
    masks.update({name: direction == i for i, name in enumerate(FACING_NAMES)})
    masks.update({name: position_class == i for i, name in enumerate(POSITION_NAMES)})

    def group_score(p, t, mask, name):
        if name != "frames_0_15":
            return score_axis(p, t, boundaries, mask & valid)
        values = []
        for first, end in zip(boundaries[:-1], boundaries[1:]):
            keep = (mask & valid)[first:end]
            r = correlation(p[first:end][keep], t[first:end][keep])
            if r is not None and np.isfinite(r):
                values.append((r, int(keep.sum())))
        weight = sum(count for _, count in values)
        return {
            "r": sum(r * count for r, count in values) / weight if weight else None,
            "valid_frames": weight,
        }

    groups = {
        name: {
            "frames": int(mask.sum()),
            "axes": {
                axis: group_score(p, t, mask, name) for axis, (p, t) in transformed.items()
            },
        }
        for name, mask in masks.items()
    }
    return {
        "video": track_meta.get("video", track_meta.get("id")),
        "source": track_meta.get("source"),
        "fps": fps,
        "groups": groups,
    }


def aggregate_tracks(rows):
    """Aggregate per-track scores: tracks within video by valid frames, then by video."""
    if not rows:
        return {"videos": 0, "tracks": 0, "groups": {}}
    videos = defaultdict(list)
    for row in rows:
        videos[row["video"]].append(row)
    result = {
        "videos": len({row["video"] for row in rows}),
        "tracks": len(rows),
        "groups": {},
    }
    for name in rows[0]["groups"]:
        means = {}
        for axis in AXES:
            weighted = []
            for group in videos.values():
                selected = [row["groups"][name] for row in group]
                scores = [
                    (group_metrics["axes"][axis]["r"], group_metrics["axes"][axis]["valid_frames"])
                    for group_metrics in selected
                    if group_metrics["axes"][axis]["r"] is not None
                ]
                weight = sum(w for _, w in scores)
                if weight:
                    weighted.append(
                        (
                            sum(v * w for v, w in scores) / weight,
                            sum(row["frames"] for row in selected),
                        )
                    )
            denominator = sum(w for _, w in weighted)
            means[axis] = sum(v * w for v, w in weighted) / denominator if denominator else None
        result["groups"][name] = {
            "axes": means,
            "four_axis_mean": float(np.mean(list(means.values())))
            if all(v is not None for v in means.values())
            else None,
        }
    return result


def selection_score(group_scores, primary_groups=("webdance_68", "webcosplay")):
    """Average four-axis means over the two primary validation groups."""
    values = []
    for name in primary_groups:
        if name not in group_scores:
            return None
        value = group_scores[name]
        if value is None or not np.isfinite(value):
            return None
        values.append(float(value))
    if not values:
        return None
    return sum(values) / len(values)

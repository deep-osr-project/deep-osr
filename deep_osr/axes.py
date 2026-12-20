"""Four-axis OSR2 projection: L0 stroke, pitch, roll, and twist.

Definitions follow the technical report section 3.1. Rotations are camera-frame
body-to-camera matrices; gravity ``g_c`` is the unit vertical direction in the
camera frame (pointing opposite to gravity).
"""
from __future__ import annotations

import numpy as np

AXES = ("L0", "pitch", "roll", "twist")


def angles(prediction: dict[str, np.ndarray], height_m: float, fps: float = 30.0) -> dict[str, np.ndarray]:
    """Compute yaw-invariant physical axes.

    ``prediction`` must contain camera-frame ``R_pelvis_c``, ``R_chest_c``,
    camera-frame up direction ``g_c``, and the legacy vertical velocity ``v_gv``.
    The L0 curve here integrates ``v_gv`` (legacy definition); direct L0
    prediction should be converted with :func:`project_axes`.
    """
    pelvis = np.asarray(prediction["R_pelvis_c"], float)
    chest = np.asarray(prediction["R_chest_c"], float)
    gravity = np.asarray(prediction["g_c"], float)
    gravity = gravity / np.maximum(np.linalg.norm(gravity, axis=-1, keepdims=True), 1e-12)
    forward = pelvis[:, :, 2]
    horizontal = forward - (forward * gravity).sum(-1, keepdims=True) * gravity
    norm = np.linalg.norm(horizontal, axis=-1, keepdims=True)
    forward = horizontal / np.maximum(norm, 1e-12)
    right = np.cross(gravity, forward)
    up = pelvis[:, :, 1]
    vertical = (up * gravity).sum(-1)
    relative = chest.transpose(0, 2, 1) @ pelvis
    velocity = np.asarray(prediction["v_gv"], float)[:, 1]
    height = np.zeros(len(velocity))
    if len(height) > 1:
        height[1:] = np.cumsum((velocity[:-1] + velocity[1:]) * 0.5 / fps)
    return {
        "L0": height * float(height_m) * 100.0,
        "pitch": np.degrees(np.arctan2((up * forward).sum(-1), vertical)),
        "roll": np.degrees(np.arctan2((up * right).sum(-1), vertical)),
        "twist": np.degrees(np.arctan2(relative[:, 0, 2], relative[:, 2, 2])),
        "heading_defined": norm[:, 0] > 1e-6,
    }


def project_axes(
    R_pelvis_c: np.ndarray,
    R_chest_c: np.ndarray,
    g_c: np.ndarray,
    l0: np.ndarray | None = None,
    height_m: float = 1.0,
    v_gv: np.ndarray | None = None,
    fps: float = 30.0,
) -> dict[str, np.ndarray]:
    """Project rotations, gravity, and normalised L0 to the four OSR2 axes.

    Args:
        R_pelvis_c: ``[T, 3, 3]`` camera-frame pelvis rotations.
        R_chest_c: ``[T, 3, 3]`` camera-frame chest rotations.
        g_c: ``[T, 3]`` gravity direction.
        l0: optional ``[T]`` normalised pelvis height. When supplied, the L0
            axis in centimetres is ``l0 * height_m * 100``.
        height_m: subject median T-pose height in metres.
        v_gv: optional ``[T, 3]`` legacy vertical velocity used only if ``l0``
            is omitted.
        fps: frame rate for legacy velocity integration.
    """
    R_pelvis_c = np.asarray(R_pelvis_c, float)
    R_chest_c = np.asarray(R_chest_c, float)
    g_c = np.asarray(g_c, float)
    if R_pelvis_c.ndim != 3 or R_pelvis_c.shape[-2:] != (3, 3):
        raise ValueError("R_pelvis_c must have shape [T, 3, 3]")
    if R_chest_c.shape != R_pelvis_c.shape:
        raise ValueError("R_chest_c must match R_pelvis_c shape")
    if g_c.shape != (len(R_pelvis_c), 3):
        raise ValueError("g_c must have shape [T, 3]")
    count = len(R_pelvis_c)
    if l0 is not None and np.asarray(l0).shape != (count,):
        raise ValueError("l0 must have shape [T]")
    prediction = {
        "R_pelvis_c": R_pelvis_c,
        "R_chest_c": R_chest_c,
        "g_c": g_c,
        "v_gv": np.zeros((count, 3), float) if v_gv is None else v_gv,
    }
    result = angles(prediction, height_m, fps)
    if l0 is not None:
        result["L0"] = np.asarray(l0, float) * float(height_m) * 100.0
    return result

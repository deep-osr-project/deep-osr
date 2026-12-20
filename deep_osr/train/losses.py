"""Training objective for the streaming student."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from ..model.student import facing_soft_target, geodesic

DEFAULT_LOSS_WEIGHTS = {
    "pelvis": 1.0,
    "chest": 1.0,
    "gravity": 1.0,
    "l0": 10.0,
    "relative": 1.0,
    "facing": 0.1,
    "state_facing": 0.1,
    "twist": 2.126673947540311,
    "twist_beta_degrees": 2.0,
    "twist_sign_threshold_degrees": 10.0,
    "twist_sign_multiplier": 3.0,
    "visibility": 0.2,
    "uncertainty": 0.1,
    "keypoints": 0.1,
    "keypoint_beta": 0.05,
    "keypoint_min_confidence": 0.5,
}


def masked_window_mean(value: torch.Tensor, keep: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per-window frame mean multiplied by sequence/window weights, summed over the batch."""
    count = keep.sum(-1)
    per = (value * keep).sum(-1) / count.clamp_min(1)
    return (per * weights * (count > 0)).sum()


def twist_error(
    student_q: torch.Tensor,
    teacher_q: torch.Tensor,
    *,
    sign_threshold_degrees: float = 10.0,
    sign_multiplier: float = 3.0,
):
    """Circular twist error and sign-opposition frame weight."""
    student = torch.atan2(student_q[..., 0, 2], student_q[..., 2, 2])
    teacher = torch.atan2(teacher_q[..., 0, 2], teacher_q[..., 2, 2])
    error = torch.remainder(student - teacher + math.pi, 2.0 * math.pi) - math.pi
    error = torch.where(error <= -math.pi, error + 2.0 * math.pi, error)
    opposite = (teacher.abs() > math.radians(sign_threshold_degrees)) & (student.sign() != teacher.sign())
    weight = torch.where(opposite, float(sign_multiplier), 1.0)
    return error, weight


def training_loss(
    prediction: dict[str, torch.Tensor],
    target: dict[str, torch.Tensor],
    commit: torch.Tensor,
    weights: torch.Tensor,
    *,
    twist_weight: float | None = None,
    loss_weights: dict[str, float] | None = None,
    keypoint_prediction: torch.Tensor | None = None,
    keypoint_target: torch.Tensor | None = None,
    keypoint_confidence: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    valid_frames: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the full multi-task training loss and every component.

    ``keypoint_confidence`` must already be zeroed outside trusted frames (the
    batch builder multiplies the raw keypoint confidence by the trusted mask).
    ``valid`` is the padding-valid frame mask used by the keypoint auxiliary.
    If ``valid_frames`` is omitted, ``target["padding_valid"]`` is used.
    """
    params = dict(DEFAULT_LOSS_WEIGHTS)
    if loss_weights:
        params.update(loss_weights)
    if twist_weight is None:
        twist_weight = float(params["twist"])
    if valid_frames is None:
        valid_frames = target["padding_valid"]
    mask = target["trusted"].bool() & target["padding_valid"].bool() & commit.bool()
    temporal = mask & ~target["single_frame"].bool()

    def mean(value, keep):
        return masked_window_mean(value, keep, weights)

    values: dict[str, torch.Tensor] = {}
    values["pelvis"] = mean(geodesic(prediction["R_pelvis_c"], target["R_pelvis_c"]), mask)
    values["chest"] = mean(geodesic(prediction["R_chest_c"], target["R_chest_c"]), mask)
    values["gravity"] = mean(1.0 - (prediction["g_c"] * target["g_c"]).sum(-1), temporal)
    l0_mask = temporal & target.get("l0_valid", torch.ones_like(temporal)).bool()

    def centered(value):
        return value - (value * l0_mask).sum(-1, keepdim=True) / l0_mask.sum(-1, keepdim=True).clamp_min(1)

    values["l0"] = mean(
        (centered(prediction["l0"]) - centered(target["l0_target"])).abs(), l0_mask
    )
    total = (
        params["pelvis"] * values["pelvis"]
        + params["chest"] * values["chest"]
        + params["gravity"] * values["gravity"]
        + params["l0"] * values["l0"]
    )
    if "Q" in prediction:
        teacher_q = target["R_chest_c"].transpose(-1, -2) @ target["R_pelvis_c"]
        values["relative"] = mean(geodesic(prediction["Q"], teacher_q), mask)
        total = total + params["relative"] * values["relative"]
    if "facing_logits" in prediction:
        soft = facing_soft_target(target["heading"])
        ce = -(soft * F.log_softmax(prediction["facing_logits"], -1)).sum(-1)
        values["facing"] = mean(ce, temporal & target["heading_valid"].bool())
        total = total + params["facing"] * values["facing"]
    if "state_facing_logits" in prediction:
        keep = temporal & target["heading_valid"].bool()
        has = keep.any(-1)
        positions = torch.arange(keep.shape[1], device=keep.device)[None]
        index = torch.where(keep, positions, torch.zeros_like(positions)).max(-1).values
        endpoint = target["heading"][torch.arange(len(keep), device=keep.device), index]
        soft = facing_soft_target(endpoint)
        ce = -(soft * F.log_softmax(prediction["state_facing_logits"], -1)).sum(-1)
        values["state_facing"] = (ce * weights * has).sum()
        total = total + params["state_facing"] * values["state_facing"]
    if twist_weight is not None:
        teacher_q = target["R_chest_c"].transpose(-1, -2) @ target["R_pelvis_c"]
        error, sign_weight = twist_error(
            prediction["Q"],
            teacher_q,
            sign_threshold_degrees=params["twist_sign_threshold_degrees"],
            sign_multiplier=params["twist_sign_multiplier"],
        )
        loss = F.smooth_l1_loss(
            error,
            torch.zeros_like(error),
            beta=math.radians(params["twist_beta_degrees"]),
            reduction="none",
        )
        values["twist"] = mean(loss * sign_weight, mask)
        values["twist_unweighted"] = mean(loss, mask)
        total = total + float(twist_weight) * values["twist"]
    if "visibility_logit" in prediction:
        visibility = F.binary_cross_entropy_with_logits(
            prediction["visibility_logit"],
            target["trusted"].to(prediction["l0"].dtype),
            reduction="none",
        )
        all_frames = target["padding_valid"].bool() & commit.bool()
        values["visibility"] = mean(visibility, all_frames)
        teacher_q = target["R_chest_c"].transpose(-1, -2) @ target["R_pelvis_c"]
        angle, _ = twist_error(
            prediction["Q"],
            teacher_q,
            sign_threshold_degrees=params["twist_sign_threshold_degrees"],
            sign_multiplier=params["twist_sign_multiplier"],
        )
        residual = torch.stack(
            (
                geodesic(prediction["R_pelvis_c"], target["R_pelvis_c"]),
                geodesic(prediction["Q"], teacher_q),
                angle.abs(),
                (centered(prediction["l0"]) - centered(target["l0_target"])).abs(),
            ),
            dim=-1,
        ).detach()
        log_sigma = prediction["log_sigma"]
        nll = residual * torch.exp(-log_sigma) + log_sigma
        if "l0_valid" in target:
            valid_l0 = target["l0_valid"].bool() & mask
            uncertainty = sum(
                mean(nll[..., i], mask if i < 3 else valid_l0) for i in range(4)
            ) / 4.0
        else:
            uncertainty = mean(nll.mean(-1), mask)
        values["uncertainty"] = uncertainty
        total = total + params["visibility"] * values["visibility"] + params["uncertainty"] * values["uncertainty"]

    if keypoint_prediction is not None:
        if keypoint_target is None or keypoint_confidence is None or valid is None:
            raise ValueError("keypoint prediction requires target, confidence, and valid masks")
        confidence = (
            keypoint_confidence
            * (keypoint_confidence >= params["keypoint_min_confidence"])
            * valid[..., None]
        )
        error = F.smooth_l1_loss(
            keypoint_prediction,
            keypoint_target,
            beta=params["keypoint_beta"],
            reduction="none",
        ).mean(-1)
        per = (error * confidence).sum((-1, -2)) / confidence.sum((-1, -2)).clamp_min(1)
        auxiliary = (per * weights).sum()
        values["keypoint"] = auxiliary
        total = total + params["keypoints"] * auxiliary

    values["total"] = total
    return values

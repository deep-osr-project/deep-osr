"""AdamW parameter groups and linear-warmup cosine learning-rate schedule."""
from __future__ import annotations

import math

import torch

OPTIMIZER_GROUP_ORDER = ("head", "blocks_5_8", "blocks_9_12", "keypoints")


def learning_rate_factor(step: int, total_steps: int, warmup: int = 500, floor: float = 0.01) -> float:
    """Scalar schedule factor at 1-based optimizer step ``step``."""
    if not 1 <= step <= total_steps or total_steps <= warmup:
        raise ValueError("invalid schedule step or total")
    if step <= warmup:
        return step / warmup
    return floor + (1.0 - floor) * (
        0.5 + 0.5 * math.cos(math.pi * (step - warmup) / (total_steps - warmup))
    )


def learning_rates(step: int, total_steps: int, config: dict) -> dict[str, float]:
    """Peak-rate scaled learning rates keyed by parameter-group name."""
    opt = config["training"]["optimizer"]
    factor = learning_rate_factor(
        step, total_steps, int(opt["warmup_steps"]), float(opt["cosine_floor"])
    )
    return {
        name: float(opt["learning_rates"][name]) * factor
        for name in OPTIMIZER_GROUP_ORDER
    }


def build_param_groups(model, config: dict) -> list[dict]:
    """Partition trainable parameters into the four recipe learning-rate groups."""
    optimizer_cfg = config["training"]["optimizer"]
    peaks = optimizer_cfg["learning_rates"]
    student = model.student
    head_params = [p for name, p in student.named_parameters() if not name.startswith("keypoint_head.")]
    keypoint_params = [p for name, p in student.named_parameters() if name.startswith("keypoint_head.")]
    groups = [{"name": "head", "params": head_params, "lr": float(peaks["head"])}]
    if model.person_encoder is not None:
        blocks = model.person_encoder.blocks
        if len(blocks) != 12:
            raise ValueError("person encoder must have 12 transformer blocks")
        groups.append(
            {
                "name": "blocks_5_8",
                "params": [p for block in blocks[4:8] for p in block.parameters()],
                "lr": float(peaks["blocks_5_8"]),
            }
        )
        groups.append(
            {
                "name": "blocks_9_12",
                "params": [p for block in blocks[8:12] for p in block.parameters()],
                "lr": float(peaks["blocks_9_12"]),
            }
        )
    groups.append({"name": "keypoints", "params": keypoint_params, "lr": float(peaks["keypoints"])})
    for group in groups:
        if not group["params"]:
            raise ValueError(f"empty parameter group {group['name']}")
        for param in group["params"]:
            if not param.requires_grad:
                raise ValueError(f"group {group['name']} contains a frozen parameter")
    return groups


def build_optimizer(model, config: dict) -> torch.optim.AdamW:
    opt_cfg = config["training"]["optimizer"]
    if str(opt_cfg.get("name", "adamw")).lower() != "adamw":
        raise ValueError("the recipe uses AdamW")
    groups = build_param_groups(model, config)
    return torch.optim.AdamW(
        groups,
        weight_decay=float(opt_cfg["weight_decay"]),
    )


def apply_learning_rates(
    optimizer: torch.optim.Optimizer, step: int, total_steps: int, config: dict
) -> dict[str, float]:
    rates = learning_rates(step, total_steps, config)
    for group in optimizer.param_groups:
        name = group.get("name")
        if name not in rates:
            raise ValueError(f"unknown optimizer parameter group {name!r}")
        group["lr"] = rates[name]
    return rates

#!/usr/bin/env python3
"""Evaluate a released model or training checkpoint on a validation split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_osr.data import TrackDataset, load_normalization
from deep_osr.eval import evaluate_dataset
from deep_osr.model import (
    DeepOSRModel,
    SceneEncoder,
    StreamingStudent,
    build_dinov2_vits14,
    build_person_encoder_for_release,
    load_released_weights,
    student_kwargs_from_model_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "deep_osr_v1.yaml")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="released .safetensors or training checkpoint .pt")
    parser.add_argument("--split", default="val")
    parser.add_argument("--normalization", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-dino-repo", type=Path, default=None)
    parser.add_argument("--local-dino-weights", type=Path, default=None)
    return parser.parse_args()


def build_inference_model(config: dict, weights: Path, args, device) -> DeepOSRModel:
    student_kwargs = student_kwargs_from_model_config(config["model"])
    if weights.suffix == ".safetensors":
        encoder = build_person_encoder_for_release(local_repo=args.local_dino_repo, device=device)
        model = DeepOSRModel(person_encoder=encoder, student_kwargs=student_kwargs)
        load_released_weights(model, weights)
        return model.to(device).eval().requires_grad_(False)
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    state = payload.get("model", payload.get("state_dict", payload))
    has_person = any(key.startswith("person_encoder.") for key in state)
    encoder = None
    if has_person:
        encoder = build_dinov2_vits14(
            local_repo=args.local_dino_repo,
            local_weights=args.local_dino_weights,
            pretrained=False,
            device=device,
        )
    model = DeepOSRModel(person_encoder=encoder, student_kwargs=student_kwargs)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    normalization_path = args.normalization or args.data / "normalization.json"
    normalization = load_normalization(normalization_path)
    dataset = TrackDataset(args.data, args.split, normalization)
    model = build_inference_model(config, args.weights, args, device)
    need_scene_encoder = any(
        "scene_frames" in record["files"] and "scene_features" not in record["files"]
        for record in dataset.records
    )
    scene_encoder = None
    if need_scene_encoder:
        scene_encoder = (
            SceneEncoder(
                local_repo=args.local_dino_repo,
                local_weights=args.local_dino_weights,
                pretrained=True,
                device=device,
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
    report = evaluate_dataset(
        model,
        dataset,
        config,
        step=0,
        device=device,
        scene_encoder=scene_encoder,
        normalization=normalization,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
    summary = {
        "groups": {
            name: {
                "videos": summary["videos"],
                "tracks": summary["tracks"],
                "four_axis_mean": summary["metrics"]["groups"]["all"]["four_axis_mean"],
                "axes": summary["metrics"]["groups"]["all"]["axes"],
            }
            for name, summary in report["groups"].items()
        },
        "selection": report["selection"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

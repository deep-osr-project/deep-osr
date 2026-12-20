#!/usr/bin/env python3
"""Train deep-osr-v1 with the frozen recipe or run the CPU synthetic check."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_osr.data import TrackDataset, generate_synthetic_dataset, load_normalization
from deep_osr.model import (
    DeepOSRModel,
    SceneEncoder,
    StreamingStudent,
    build_dinov2_vits14,
    configure_person_encoder,
    student_kwargs_from_model_config,
)
from deep_osr.train.loop import DistributedSync, load_model_state, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "deep_osr_v1.yaml")
    parser.add_argument("--data", type=Path, help="dataset root containing tracks/ and normalization.json")
    parser.add_argument("--val-data", type=Path, help="optional separate validation dataset root")
    parser.add_argument("--normalization", type=Path, help="optional input_normalization.json")
    parser.add_argument("--out", type=Path, help="output directory")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-dino-repo", type=Path, default=None)
    parser.add_argument("--local-dino-weights", type=Path, default=None)
    parser.add_argument("--init-weights", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def default_device() -> str:
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return f"cuda:{local_rank}"
    return "cpu"


def run_synthetic(config: dict, args: argparse.Namespace) -> None:
    data_root = generate_synthetic_dataset(Path(tempfile.mkdtemp(prefix="deep_osr_synthetic_")) / "data")
    normalization = load_normalization(data_root / "normalization.json")
    train_dataset = TrackDataset(data_root, "train", normalization)
    val_dataset = TrackDataset(data_root, "val", normalization)
    student = StreamingStudent(**student_kwargs_from_model_config(config["model"]))
    model = DeepOSRModel(student=student, person_encoder=None)
    out = args.out or Path(tempfile.mkdtemp(prefix="deep_osr_run_"))
    steps = args.steps if args.steps is not None else 3
    batch_sequences = (
        args.batch_size
        if args.batch_size is not None
        else min(4, int(config["training"]["global_batch_sequences"]))
    )
    device = args.device or default_device()
    print(f"synthetic data: {data_root}")
    print(f"output directory: {out}")
    result = train_model(
        config,
        model,
        train_dataset,
        normalization=normalization,
        val_dataset=val_dataset,
        output_dir=out,
        steps=steps,
        batch_sequences=batch_sequences,
        device=device,
        online_person=False,
        seed=args.seed,
        validate=not args.no_validate,
    )
    print(
        json.dumps(
            {
                "steps": result["steps"],
                "output_dir": str(out),
                "loss": result["loss"],
                "selection": result["validation"]["selection"] if result["validation"] else None,
            },
            indent=2,
        )
    )


def run_training(config: dict, args: argparse.Namespace) -> None:
    if args.data is None:
        raise SystemExit("--data is required unless --synthetic is used")
    data_root = args.data
    val_root = args.val_data or data_root
    normalization_path = args.normalization or data_root / "normalization.json"
    normalization = load_normalization(normalization_path)
    train_dataset = TrackDataset(data_root, "train", normalization)
    val_dataset = TrackDataset(val_root, "val", normalization)
    if train_dataset.any_have("crops"):
        if not train_dataset.all_have("crops"):
            raise ValueError("either all training tracks have raw crops or none do")
        online_person = True
    else:
        online_person = False
    device = args.device or default_device()
    sync = DistributedSync()
    if sync.distributed and torch.cuda.is_available():
        device = f"cuda:{sync.local_rank}"
    student_kwargs = student_kwargs_from_model_config(config["model"])
    person_encoder = None
    if online_person:
        person_encoder = build_dinov2_vits14(
            local_repo=args.local_dino_repo,
            local_weights=args.local_dino_weights,
            pretrained=True,
            device=device,
        )
        configure_person_encoder(
            person_encoder,
            frozen_blocks=int(config["model"]["person_encoder"]["frozen_blocks"]),
            trainable=True,
        )
    model = DeepOSRModel(person_encoder=person_encoder, student_kwargs=student_kwargs)
    if args.init_weights is not None:
        payload = load_model_state(model, args.init_weights, device=device)
        print(f"initial weights loaded from {args.init_weights} (step {payload.get('step', 0)})")
    need_scene_encoder = False
    for record in train_dataset.records:
        files = record["files"]
        if "scene_frames" in files and not {"scene_features", "scene_features_mirror"} <= files:
            need_scene_encoder = True
    for record in val_dataset.records:
        files = record["files"]
        if "scene_frames" in files and "scene_features" not in files:
            need_scene_encoder = True
    scene_encoder = None
    if need_scene_encoder:
        scene_encoder = SceneEncoder(
            local_repo=args.local_dino_repo,
            local_weights=args.local_dino_weights,
            pretrained=True,
            device=device,
        ).to(device).eval().requires_grad_(False)
    out = args.out or Path("runs") / "deep_osr_v1"
    result = train_model(
        config,
        model,
        train_dataset,
        normalization=normalization,
        val_dataset=val_dataset,
        output_dir=out,
        steps=args.steps,
        batch_sequences=args.batch_size,
        device=device,
        online_person=online_person,
        scene_encoder=scene_encoder,
        sync=sync,
        seed=args.seed,
        validate=not args.no_validate,
    )
    print(
        json.dumps(
            {
                "steps": result["steps"],
                "output_dir": str(out),
                "loss": result["loss"],
                "selection": result["validation"]["selection"] if result["validation"] else None,
            },
            indent=2,
        )
    )
    sync.cleanup()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.synthetic:
        run_synthetic(config, args)
    else:
        run_training(config, args)


if __name__ == "__main__":
    main()

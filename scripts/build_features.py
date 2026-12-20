#!/usr/bin/env python3
"""Precompute person and scene encoder features for tracks that store raw images."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deep_osr.data.features import encode_person_array, encode_scene_frames
from deep_osr.data.format import list_track_files, load_track, save_track
from deep_osr.model.encoders import SceneEncoder, build_dinov2_vits14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="output root (default: in-place)")
    parser.add_argument("--split", choices=["train", "val"], default=None)
    parser.add_argument("--mirror", action="store_true", help="also cache horizontally mirrored features")
    parser.add_argument("--person-safetensors", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-dino-repo", type=Path, default=None)
    parser.add_argument("--local-dino-weights", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = args.out or args.data_root
    device = torch.device(args.device)
    paths = list_track_files(args.data_root)
    tracks = []
    for path in paths:
        track = load_track(path)
        if args.split is not None and track["meta"].get("split") != args.split:
            continue
        tracks.append((path, track))
    need_person = any("crops" in track for _, track in tracks)
    need_scene = any("scene_frames" in track for _, track in tracks)

    person_encoder = None
    if need_person:
        if args.person_safetensors is not None:
            from safetensors.torch import load_file

            person_encoder = build_dinov2_vits14(
                local_repo=args.local_dino_repo, local_weights=None, pretrained=False, device=device
            )
            state = load_file(str(args.person_safetensors), device="cpu")
            sub = {
                key[len("person_encoder."):]: value
                for key, value in state.items()
                if key.startswith("person_encoder.")
            }
            person_encoder.load_state_dict(sub, strict=True)
        else:
            person_encoder = build_dinov2_vits14(
                local_repo=args.local_dino_repo,
                local_weights=args.local_dino_weights,
                pretrained=True,
                device=device,
            )
        person_encoder.eval().requires_grad_(False)

    scene_encoder = None
    if need_scene:
        scene_encoder = SceneEncoder(
            local_repo=args.local_dino_repo,
            local_weights=args.local_dino_weights,
            pretrained=True,
            device=device,
        ).to(device).eval().requires_grad_(False)

    for path, track in tracks:
        meta = track["meta"]
        arrays = {key: value for key, value in track.items() if key != "meta"}
        if person_encoder is not None and "crops" in arrays:
            crops = np.asarray(arrays["crops"])
            arrays["crop_features"] = encode_person_array(
                person_encoder, crops, batch_size=args.batch_size, device=device
            )
            if args.mirror:
                mirrored = crops[:, :, ::-1, :].copy()
                arrays["crop_features_mirror"] = encode_person_array(
                    person_encoder, mirrored, batch_size=args.batch_size, device=device
                )
        if scene_encoder is not None and "scene_frames" in arrays:
            frames = np.asarray(arrays["scene_frames"])
            arrays["scene_features"] = encode_scene_frames(
                scene_encoder, frames, mirror=False, batch_size=args.batch_size, device=device
            ).astype(np.float16)
            if args.mirror:
                arrays["scene_features_mirror"] = encode_scene_frames(
                    scene_encoder, frames, mirror=True, batch_size=args.batch_size, device=device
                ).astype(np.float16)
        relative = path.relative_to(args.data_root / "tracks")
        save_track(out_root / "tracks" / relative, meta, arrays)

    normalization = args.data_root / "normalization.json"
    if args.out is not None and normalization.is_file():
        (out_root / "normalization.json").write_text(normalization.read_text())
    print(f"processed {len(tracks)} tracks into {out_root}")


if __name__ == "__main__":
    main()

# deep-osr-v1

Training and evaluation code for **deep-osr-v1**, a real-time streaming student
network that maps monocular video to four OSR2 motion axes: vertical stroke
(`L0`), pitch, roll, and twist. The model combines a DINOv2 ViT-S/14 person
encoder and a frozen full-frame scene encoder with a 4-layer RoPE transformer
and a 256-d persistent state, predicting physical quantities that project
analytically to the four axes.

This repository contains clean training, data, evaluation, and release-weight
loading code. It does not include datasets, teacher labels, videos, or exported
deployment formats.

## Contents

- `deep_osr/model/`: person/scene encoders, frame projections, RoPE temporal
  transformer, persistent state student, fixed-`h0` inference, strict
  safetensors loading, and input normalisation.
- `deep_osr/data/`: track format, dataset loader, feature construction, window
  sampling, BEDLAM2 mixing, mirror/occlusion augmentations, and a synthetic data
  generator for CPU checks.
- `deep_osr/train/`: full multi-task loss, AdamW parameter groups and LR
  schedule, TBPTT training loop with multi-GPU distributed sync.
- `deep_osr/eval/`: 64/32 centre-commit validation windows with +/-4-frame seam
  blending, metric aggregation, and validation runner.
- `deep_osr/axes.py`, `deep_osr/metrics.py`: four-axis projection and detrended
  correlation / hierarchical aggregation / selection score.
- `configs/deep_osr_v1.yaml`: final training recipe.
- `docs/data_format.md`, `docs/reproducing.md`: data interface and reproduction
  instructions.

## Installation

```bash
python -m pip install -e .
python -m pip install -e ".[dev]"   # optional tests
```

Dependencies: `torch>=2.3`, `numpy`, `scipy`, `pyyaml`, `safetensors`, `pillow`.
The official DINOv2 ViT-S/14 code is loaded through `torch.hub` from
`facebookresearch/dinov2` pinned to commit
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`, with options to point at a local
checkout and weights file for offline use.

## Data format

Training reads per-track `.npz` files containing boxes, intrinsics, camera-frame
pelvis and chest rotations, gravity, normalised L0 targets, heading, 2D
keypoints, masks, reset boundaries, source labels, and either raw person
crops / scene frames or cached encoder features. See
[docs/data_format.md](docs/data_format.md) for the full schema.

Quick CPU end-to-end check with generated synthetic data:

```bash
python scripts/train.py --config configs/deep_osr_v1.yaml --synthetic --steps 3
```

This exercises the training loop, TBPTT, optimizer schedule, validation windows,
metric aggregation, and checkpoint writing without downloading DINOv2.

## Training

```bash
python scripts/train.py --config configs/deep_osr_v1.yaml \
  --data path/to/data_root \
  --normalization path/to/input_normalization.json \
  --out runs/deep_osr_v1 \
  --local-dino-repo path/to/dinov2 \
  --local-dino-weights path/to/dinov2_vits14_pretrain.pth
```

For four-GPU synchronous data parallel training use `torchrun
--nproc_per_node=4 scripts/train.py ...`. The recipe trains from a
DINOv2-pretrained person encoder (or optionally `--init-weights`), with blocks
1-4 frozen and blocks 5-12 fine-tuned, using AdamW, 500-step warmup, cosine
decay to 1%, 47,238 steps, global batch 64 sequences, four-window TBPTT,
random window lengths 8-64, mirroring, occlusion, and 15% BEDLAM2 windows.
See [docs/reproducing.md](docs/reproducing.md) for details and preprocessing
helpers (`scripts/build_features.py`).

The released checkpoint was trained in stages: its final stage, which this
recipe describes, started from all weights of an earlier-stage checkpoint
that is not released. Running the recipe from the DINOv2 initialisation
therefore follows the same procedure but will not reproduce the released
weights exactly. To fine-tune from the released model, pass
`--init-weights path/to/model.safetensors`.

## Evaluation

```bash
python scripts/evaluate.py --config configs/deep_osr_v1.yaml \
  --data path/to/data_root --split val \
  --weights path/to/model.safetensors \
  --normalization path/to/input_normalization.json \
  --local-dino-repo path/to/dinov2 \
  --local-dino-weights path/to/dinov2_vits14_pretrain.pth
```

Validation uses 64-frame windows with stride 32, centre-32 commitment, fixed
`h0` state initialisation, and +/-4-frame seam blending. Scores are detrended
Pearson correlations over trusted frames, aggregated hierarchically across
tracks, videos, and validation groups; the selection score is the mean of the
two primary groups in the config. Scores measure agreement with teacher
pseudo-labels, not physical ground truth.

## Loading released weights

```python
from deep_osr.model import load_released_model, load_input_normalization
from deep_osr.model import person_features, normalize_features

model = load_released_model("path/to/pytorch/model.safetensors",
                            normalization_path="path/to/pytorch/input_normalization.json",
                            local_repo="path/to/dinov2")
normalization = load_input_normalization("path/to/pytorch/input_normalization.json")
person = person_features(model.person_encoder, rgb_224)  # [B, 6528]
```

The released file loads strictly into `DeepOSRModel`: `person_encoder.*` holds
the fine-tuned DINOv2 ViT-S/14 person encoder and `student.*` holds the
streaming temporal student (including the training-only keypoint head). The
frozen scene encoder is the unmodified official DINOv2 ViT-S/14 and is loaded
separately via `SceneEncoder` / `build_dinov2_vits14`.

## Licence and citation

Code in this repository is licensed under the Apache License, Version 2.0.
Released model weights are licensed under CC BY-NC-SA 4.0 and are **not**
covered by the code licence; they inherit non-commercial terms from BEDLAM2 and
SMPL-X used during training. DINOv2 is Apache-2.0. See `LICENSE` and `NOTICE`.

```bibtex
@techreport{deeposr2026v1,
  title  = {deep-osr-v1: A Real-Time Distilled Student for Monocular Four-Axis OSR2 Motion},
  author = {{The deep-osr project}},
  year   = {2026},
  month  = {dec},
  type   = {Technical Report}
}
```

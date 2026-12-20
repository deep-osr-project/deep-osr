# Reproducing the deep-osr-v1 recipe

## Environment

- Python 3.10 or newer.
- PyTorch 2.3 or newer (CPU is sufficient for the synthetic check; multi-GPU
  training uses `torchrun` and CUDA).
- `numpy`, `scipy`, `pyyaml`, `safetensors`, `pillow`; optional `pytest`.

Install in editable mode or run scripts from the repository root:

```bash
python -m pip install -e .
python -m pip install -e ".[dev]"
```

DINOv2 ViT-S/14 code is loaded with `torch.hub` from
`facebookresearch/dinov2` pinned to commit
`7764ea0f912e53c92e82eb78a2a1631e92725fc8`. To work offline, pass
`--local-dino-repo path/to/dinov2` (a checkout at that commit) and, when
official pretrained weights are needed, `--local-dino-weights
path/to/dinov2_vits14_pretrain.pth`. The released `model.safetensors` already
contains both the fine-tuned person encoder and student weights.

## Configuration

`configs/deep_osr_v1.yaml` is the final recipe. The values mirror the technical
report and frozen run configuration:

- 8,075-d frame features, 256-d tokens, 4 pre-LN transformer layers, 8 heads,
  1,024-d FFN, dropout 0.1, RoPE, 64-frame windows.
- DINOv2-S/14 person encoder with blocks 1-4 frozen and blocks 5-12 trainable;
  frozen scene encoder (CLS + mean patch features plus frame difference); 4x4
  pooled person grid; 11-d box geometry.
- Persistent 256-d state with learned `h0`, gated residual read, summary
  pooling, GRU update, LayerNorm, state-facing head; fixed-`h0` inference.
- Batch 64 sequences (16 per rank on four GPUs), TBPTT over 4 windows, expected
  windows per sequence {1, 2, 4, 8}, stride 32, centre-32 commit, random window
  length 8-64, intermediate reset probability 0.1, reset gap >15 frames.
- 15% BEDLAM2 committed windows selected by whole-sequence dynamic programming;
  mirror p=0.5; heavy occlusion p=0.15 (zeroing a contiguous 70-100% of the
  committed centre run), light occlusion p=0.3 (4-16 frames, zero/noise half
  each, sigma 0.1); occlusion only touches person tokens and the visibility
  mask.
- AdamW with weight decay 0.01, gradient clipping 1.0, four parameter groups:
  head 3e-4, keypoint head 3e-4, person blocks 5-8 5e-6, blocks 9-12 1e-5;
  500-step linear warmup followed by cosine decay to 1% over 47,238 steps.
- Loss weights: pelvis 1, chest 1, gravity 1, L0 10 (centred L1), relative Q 1,
  facing 0.1, state-facing 0.1, circular twist 2.126673947540311 (SmoothL1 at
  2 degrees, frame weight 3 for sign-opposed teacher twist >10 degrees),
  visibility 0.2, uncertainty 0.1, keypoints 0.1 (SmoothL1 beta 0.05,
  confidence >=0.5).
- Precision: TF32 tensor cores for trainable forward/backward with autocast
  off; parameters, optimiser state, and validation remain FP32 with TF32 off.
- Validation every 2,000 steps, checkpoints every 500 steps; fixed-`h0`
  inference with 64/32 centre output and +/-4-frame seam blending; detrended
  Pearson correlation over trusted frames (2 s rolling median, One Euro filter,
  spike rejection), hierarchical track/video/group aggregation, and selection
  score mean of the two primary validation groups.

## Training data

See [data_format.md](data_format.md). A track archive stores targets, masks,
boxes, intrinsics, and either raw crops/frames or cached encoder features per
frame. For real training, raw `crops` are required for the trainable person
encoder; scene features (and mirrored scene features if using mirror
augmentation) can be precomputed once with `scripts/build_features.py`.

```bash
python scripts/build_features.py \
  --data-root data/my_tracks \
  --out data/my_tracks_with_features \
  --split train --mirror \
  --local-dino-repo path/to/dinov2 \
  --local-dino-weights path/to/dinov2_vits14_pretrain.pth
```

## End-to-end CPU check

```bash
python scripts/train.py --config configs/deep_osr_v1.yaml --synthetic --steps 3
```

This is the small synthetic data path: it writes temporary tracks with cached
features (so it does not download DINOv2), trains the streaming student,
state, and keypoint head for three steps with TBPTT and the optimizer schedule,
runs validation windowing plus metric aggregation, and saves a checkpoint.

## Full training

```bash
python scripts/train.py --config configs/deep_osr_v1.yaml \
  --data data/my_tracks \
  --normalization data/my_tracks/normalization.json \
  --out runs/deep_osr_v1 \
  --local-dino-repo path/to/dinov2 \
  --local-dino-weights path/to/dinov2_vits14_pretrain.pth
```

For four-way data-parallel training launch with `torchrun`:

```bash
torchrun --nproc_per_node=4 scripts/train.py --config configs/deep_osr_v1.yaml \
  --data data/my_tracks --out runs/deep_osr_v1
```

The launcher reads standard `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` variables,
broadcasts parameters from rank 0, and averages gradients once per optimizer
step after local TBPTT accumulation. To start from released weights or a saved
checkpoint pass `--init-weights`.

## Validation and evaluation

```bash
python scripts/evaluate.py --config configs/deep_osr_v1.yaml \
  --data data/my_tracks --split val \
  --weights path/to/model.safetensors \
  --normalization path/to/input_normalization.json \
  --local-dino-repo path/to/dinov2 \
  --local-dino-weights path/to/dinov2_vits14_pretrain.pth
```

The script prints each validation group's four-axis mean and per-axis
correlations and the selection score. Validation groups come from each track's
`eval_groups` metadata. Primary groups default to `webdance_68` and `webcosplay`
from `configs/deep_osr_v1.yaml`.

## Loading released weights directly

```python
from deep_osr.model import load_released_model, load_input_normalization
from deep_osr.model import person_features, normalize_features

model = load_released_model(
    "path/to/pytorch/model.safetensors",
    normalization_path="path/to/pytorch/input_normalization.json",
    local_repo="path/to/dinov2",
)
normalization = load_input_normalization("path/to/pytorch/input_normalization.json")

# rgb_224: float tensor [B, 224, 224, 3], RGB values 0-255
person = person_features(model.person_encoder, rgb_224)          # [B, 6528]
# Assemble the raw 8,075-d feature vector per frame (person 6528 + geometry 11 + scene 1536)
# and normalize with normalize_features(raw_features, normalization), then:
# output = model.student.predict_fixed_h0_raw(features, valid)     # [B, T, 19]
```

`load_released_model` loads `person_encoder.*` and `student.*` with
`strict=True` and puts the model in eval mode. The frozen scene encoder is a
separate `SceneEncoder` / `scene_features` helper built from the official
DINOv2 weights.

## Licence

Code is Apache-2.0. Released model weights are CC BY-NC-SA 4.0 and are not
covered by the code licence; see `NOTICE`.

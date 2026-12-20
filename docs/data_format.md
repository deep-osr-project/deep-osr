# Training data format

The training and evaluation code reads self-contained per-track NumPy archives.
No videos, labels, manifests or teacher outputs are distributed with this
repository. This document specifies the on-disk interface so that users can
bring their own data.

## Directory layout

```
data_root/
  normalization.json          # 8,075-d {"mean": [...], "scale": [...]} in float32
  tracks/
    <track_id>.npz
    ...
```

`tracks/*.npz` is the only required directory. `normalization.json` uses the
same flat schema as the released model's `input_normalization.json`; for a
training run fit the mean and scale on training rows only and keep the file
alongside the tracks (or pass it with `--normalization`).

Each `.npz` contains a `meta` field holding a JSON string and one array per
frame axis `T` (use `np.savez(..., meta=np.array(json.dumps(meta)), **arrays)`).
All arrays are read with `allow_pickle=False`.

## Metadata (`meta`)

| Key | Type | Meaning |
|---|---|---|
| `id` | str | unique track identifier; also used as the video id for hierarchical aggregation |
| `split` | `"train"` or `"val"` | split membership |
| `source` | `"web"` or `"bedlam2"` | supervision source; BEDLAM2 is train-only |
| `collection` | str or null | optional collection label (`web_dance`, `web_cosplay`) |
| `fps` | float | frame rate of the timestamp grid |
| `source_size` | `[width, height]` | original image size in pixels |
| `eval_groups` | list[str] | optional validation groups this track belongs to (for example `webdance_68`, `webcosplay`) |

## Required arrays

| Array | Shape | Dtype | Meaning |
|---|---|---|---|
| `boxes` | `[T, 4]` | float32 | person box `x1, y1, x2, y2` in original image pixels |
| `K` | `[3, 3]` or `[T, 3, 3]` | float32 | camera intrinsics (fixed or per-frame) |
| `valid` | `[T]` | bool | input observation is valid/present; invalid rows zero person and geometry branches and disable targets that require valid input |
| `visible` | `[T]` | bool | detector/input visibility used for persistent-state pooling (effective visibility is `visible & valid`) |
| `trusted` | `[T]` | bool | trusted frame mask for supervised losses and visibility targets |
| `t_src` | `[T]` | float | source timestamps in seconds |
| `shot_id` | `[T]` | int | shot identifier; changes force a reset |
| `track_id` | `[T]` | int | track/identity identifier; changes force a reset |
| `reset` | `[T]` | bool | reset mask at track starts, shot/identity changes, timestamp discontinuities, and after gaps longer than 15 frames |
| `R_pelvis_c` | `[T, 3, 3]` | float32 | camera-frame pelvis rotation (body-to-camera) |
| `R_chest_c` | `[T, 3, 3]` | float32 | camera-frame chest rotation |
| `g_c` | `[T, 3]` | float32 | unit vertical direction in the camera frame (opposite gravity) |
| `l0_target` | `[T]` | float32 | normalised height supervision target |
| `heading` | `[T]` | float32 | heading angle in radians (see `heading_target` in `deep_osr/data/features.py`) |
| `heading_valid` | `[T]` | bool | heading is defined for this frame |
| `kp2d` | `[T, 17, 3]` | float32 | 17 image-space 2D keypoints `(x, y, confidence)` in original pixels |
| `height` | `[T]` | float32 | teacher T-pose height in metres; validation uses its median |
| `pelvis_world` | `[T, 3]` | float32 | teacher world pelvis position in metres; validation L0 in cm is `pelvis_world[:, 1] * 100` |

Optional boolean arrays:

- `l0_valid` (default all `True`): per-frame L0 supervision mask.
- `single_frame` (default all `False`): masks single-frame observations out of temporal losses.
- `reset` (fallback derived from timestamps, shot/track changes, and gaps >15):
  reset mask used for feature differences, sampling segments, and state resets.
  Providing it explicitly is recommended and matches the described contract.

## Image inputs: raw pixels or cached features

Every track must provide one person source and one scene source, in either raw
image or precomputed-feature form.

### Person source

- `crops` `[T, 224, 224, 3]` uint8: 10%-margin person crops resized bicubically
  to 224x224. For the release recipe crops are JPEG-encoded at quality 95 with
  4:2:0 chroma subsampling and decoded before encoding; `deep_osr.data.features`
  contains `crop_person` and `jpeg_roundtrip` helpers matching that preprocessing.
- `crop_features` `[T, 6528]` float32: unnormalised person-encoder output (CLS
  384-d followed by the row-major 4x4 average-pooled patch grid, 6,144-d).
- `crop_features_mirror` `[T, 6528]` float32: optional precomputed horizontally
  mirrored features. Required for mirror augmentation when training from cached
  features; raw `crops` are mirrored by flipping pixels before the encoder.

### Scene source

- `scene_frames` `[T, 224, 224, 3]` uint8: full frame resized bicubically to
  224x224.
- `scene_features` `[T, 768]` float16: raw frozen scene-encoder output (CLS
  token concatenated with the mean patch token). Stored in float16; the frame
  difference is computed in float32 after rounding the cache through float16, so
  both cached and online paths match.
- `scene_features_mirror` `[T, 768]` float16: optional horizontally mirrored
  scene features.

For each frame the 1,536-d scene branch is `[scene_features, scene[t] -
scene[t-1]]`, with the difference set to zero on `reset` frames (and at the
track start). The person branch is CLS (384-d) plus the 4x4 pooled grid
(6,144-d). Geometry supplies 11 values: normalised box centre x/y, width,
height, log height, their backward first differences (zero on reset frames and
invalid observations), and `fx / image_height`. The raw 8,075-d concatenation
order is `[person_cls 384, person_grid 6144, geometry 11, scene 1536]`; the
model input is `x = (raw - mean) / scale` using `normalization.json`.

Missing observations (`valid == False`) have person tokens and geometry zeroed
and are marked invisible; scene tokens stay active. During training, missing
rows also fail input validity and their target masks are disabled.

## Persistence and caching

- `crop_features` and `scene_features` are raw encoder outputs; normalization is
  always applied by the data pipeline with the flat 8,075-d file.
- `scripts/build_features.py` can populate cached features from `crops` /
  `scene_frames`; use `--mirror` to also write the `_mirror` variants. For
  released-model evaluation pass `--person-safetensors` so the fine-tuned person
  encoder matches the model. The scene encoder is the unmodified official
  DINOv2 ViT-S/14 checkpoint.
- Tracks are loaded on demand; the reference loader validates required fields
  and basic shapes when a track is first used.

## Synthetic example

`deep_osr.data.synthetic.generate_synthetic_dataset` writes a small valid
dataset with cached features, web and BEDLAM2 training tracks, validation
groups, a shot boundary, and a long observation gap. `scripts/train.py
--config configs/deep_osr_v1.yaml --synthetic --steps 3` generates it in a
temporary directory and runs the complete training loop, validation windows,
metric aggregation, and checkpoint saving on CPU.

"""Training loop with TBPTT, variable windows, occlusion/mirror, and distributed sync."""
from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from ..data.augment import crop_keypoints, mirror_rotations, mirror_vectors, occlude
from ..data.features import geometry_normalized, scene_normalized
from ..data.sampling import sample_mixed_choices, sequence_window, shard_choices
from ..eval.validate import evaluate_dataset
from ..model.encoders import person_features
from .losses import training_loss
from .optim import apply_learning_rates, build_optimizer

FEATURE_DIM = 8075
PERSON_DIM = 6528


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def tf32_mode(enabled: bool):
    """Enable/disable CUDA TF32 matmul and cuDNN kernels without autocast."""
    if not torch.cuda.is_available():
        yield
        return
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous


class DistributedSync:
    """Synchronous multi-GPU data parallel via torch.distributed.

    Gradients are accumulated locally over a whole TBPTT sequence and averaged
    once per optimizer step, matching the four-window gradient truncation.
    """

    def __init__(self) -> None:
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.distributed = self.world_size > 1
        self.backend = None
        self.comm_device = torch.device("cpu")
        if self.distributed:
            if not dist.is_initialized():
                use_cuda = torch.cuda.is_available()
                self.backend = "nccl" if use_cuda else "gloo"
                dist.init_process_group(backend=self.backend)
            else:
                self.backend = dist.get_backend()
            if self.backend == "nccl":
                torch.cuda.set_device(self.local_rank)
                self.comm_device = torch.device("cuda", self.local_rank)

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    def broadcast_model(self, model: torch.nn.Module) -> None:
        if not self.distributed:
            return
        with torch.no_grad():
            for tensor in list(model.parameters()) + list(model.buffers()):
                dist.broadcast(tensor.data, src=0)

    def average_gradients(self, parameters: list[torch.nn.Parameter]) -> None:
        if not self.distributed:
            return
        used = torch.tensor(
            [parameter.grad is not None for parameter in parameters],
            dtype=torch.int32,
            device=self.comm_device,
        )
        dist.all_reduce(used)
        active = [parameter for parameter, count in zip(parameters, used.tolist()) if count]
        for parameter in active:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
        if not active:
            return
        grads = [parameter.grad for parameter in active]
        flat = torch.cat([grad.reshape(-1) for grad in grads])
        dist.all_reduce(flat)
        flat.div_(self.world_size)
        for grad, part in zip(grads, flat.split([g.numel() for g in grads])):
            grad.copy_(part.view_as(grad))

    def reduce_losses(self, values: dict) -> None:
        if not self.distributed or not values:
            return
        keys = sorted(values)
        stacked = torch.stack(
            [
                values[key].detach().float().to(self.comm_device)
                if torch.is_tensor(values[key])
                else torch.tensor(float(values[key]), device=self.comm_device)
                for key in keys
            ]
        )
        dist.all_reduce(stacked)
        stacked.div_(self.world_size)
        for key, value in zip(keys, stacked.unbind()):
            values[key] = value.cpu()

    def barrier(self) -> None:
        if self.distributed:
            dist.barrier()

    def cleanup(self) -> None:
        if self.distributed and dist.is_initialized():
            dist.destroy_process_group()


def _encode_crops_torch(
    person_encoder,
    crops: np.ndarray,
    normalization: dict,
    device,
    *,
    frozen_prefix_blocks: int = 4,
    tf32_trainable: bool = False,
    batch_size: int = 64,
):
    mean = torch.as_tensor(normalization["mean"][:PERSON_DIM], dtype=torch.float32, device=device)
    scale = torch.as_tensor(normalization["scale"][:PERSON_DIM], dtype=torch.float32, device=device)
    chunks = []
    for first in range(0, len(crops), batch_size):
        batch = np.ascontiguousarray(crops[first:first + batch_size])
        tensor = torch.from_numpy(batch).to(device)
        raw = person_features(
            person_encoder,
            tensor,
            frozen_prefix_blocks=frozen_prefix_blocks,
            tf32_trainable=tf32_trainable,
        )
        chunks.append((raw - mean) / scale)
    return torch.cat(chunks, dim=0)


def _pad_rows_to_window(rows_tensor: torch.Tensor, slots: np.ndarray) -> torch.Tensor:
    """Place contiguous window rows at their 64-slot positions with zero padding."""
    prefix = int(slots[0])
    suffix = 64 - int(slots[-1]) - 1
    dim = rows_tensor.shape[-1]
    parts = []
    if prefix:
        parts.append(torch.zeros((prefix, dim), dtype=rows_tensor.dtype, device=rows_tensor.device))
    parts.append(rows_tensor)
    if suffix:
        parts.append(torch.zeros((suffix, dim), dtype=rows_tensor.dtype, device=rows_tensor.device))
    return torch.cat(parts, dim=0)


def _occlusion_plan(commit: np.ndarray, seed: int, enabled: bool, heavy_probability: float):
    delta, _, audit = occlude(
        np.zeros((64, FEATURE_DIM), np.float32),
        np.ones(64, bool),
        commit,
        seed,
        enabled,
        heavy_probability=heavy_probability,
    )
    applied = bool(audit.get("applied", False)) and enabled
    rows = audit.get("rows", []) if applied else []
    zero_mask = np.zeros(64, bool)
    noise = None
    mode = audit.get("mode")
    if applied and mode == "zero":
        zero_mask[rows] = True
    elif applied and mode == "noise":
        noise = delta[:, :PERSON_DIM].copy()
    return zero_mask, noise, rows


def build_sequence_batch(
    dataset,
    choices: list[dict],
    normalization: dict,
    config: dict,
    *,
    training: bool = True,
    person_encoder=None,
    scene_encoder=None,
    device="cpu",
    online_person: bool = False,
) -> list[dict]:
    """Build the list of per-window-step batches for a local sequence batch."""
    if not choices:
        raise ValueError("empty sequence batch")
    device = torch.device(device)
    training_cfg = config["training"]
    occlusion_cfg = training_cfg["occlusion"]
    loss_cfg = training_cfg["loss"]
    heavy_probability = float(occlusion_cfg["heavy_probability"])
    frozen_prefix_blocks = int(
        config.get("model", {}).get("person_encoder", {}).get("frozen_blocks", 4)
    )
    tf32_trainable = bool(
        training and str(training_cfg.get("precision", "tf32")).lower() == "tf32"
    )
    local_batch = len(choices)
    steps = max(len(choice["centers"]) for choice in choices)

    cache = {}
    for i, choice in enumerate(choices):
        track = dataset.track(choice["index"])
        if not online_person:
            full = dataset.track_features(
                choice["index"],
                mirror=choice["mirror"],
                person_encoder=None,
                scene_encoder=scene_encoder,
                device=device,
                normalization=normalization,
            )
            cache[i] = {"track": track, "full": full}
        else:
            if "crops" not in track:
                raise ValueError("online person encoding requires raw crops in every track")
            if person_encoder is None:
                raise ValueError("online person encoding requires a person encoder")
            cache[i] = {
                "track": track,
                "geom": geometry_normalized(track, normalization, mirror=choice["mirror"]),
                "scene": scene_normalized(
                    track, normalization, mirror=choice["mirror"], scene_encoder=scene_encoder, device=device
                ),
            }

    sequence = []
    for step in range(steps):
        active = [i for i, choice in enumerate(choices) if step < len(choice["centers"])]
        count = len(active)
        features_list = []
        keypoint_input_list = []
        valid_np = np.zeros((count, 64), bool)
        commit_np = np.zeros((count, 64), bool)
        visible_np = np.zeros((count, 64), bool)
        reset_list = []
        gap_list = []
        weight_list = []
        target_lists = {
            "R_pelvis_c": [],
            "R_chest_c": [],
            "g_c": [],
            "l0_target": [],
            "heading": [],
            "trusted": [],
            "heading_valid": [],
            "l0_valid": [],
            "single_frame": [],
            "padding_valid": [],
        }
        keypoint_xy_list = []
        keypoint_confidence_list = []

        for j, choice_index in enumerate(active):
            choice = choices[choice_index]
            cached = cache[choice_index]
            track = cached["track"]
            meta = track["meta"]
            window, keep = sequence_window(choice, step)
            slots = np.flatnonzero(keep)
            rows = window.indices()[keep] + choice["lo"]
            present = np.asarray(track["valid"], bool)[rows]
            mirror = bool(choice["mirror"])
            valid_np[j] = keep
            commit_window = window.commit() & keep
            commit_np[j] = commit_window

            # Targets for the visible slots; masks also require input validity.
            window_target = {}
            for name, dtype, shape in (
                ("R_pelvis_c", np.float32, (64, 3, 3)),
                ("R_chest_c", np.float32, (64, 3, 3)),
                ("g_c", np.float32, (64, 3)),
                ("l0_target", np.float32, (64,)),
                ("heading", np.float32, (64,)),
                ("trusted", bool, (64,)),
                ("heading_valid", bool, (64,)),
                ("l0_valid", bool, (64,)),
                ("single_frame", bool, (64,)),
                ("padding_valid", bool, (64,)),
            ):
                window_target[name] = np.zeros(shape, dtype=dtype)
            r_pelvis = np.asarray(track["R_pelvis_c"])[rows].astype(np.float32)
            r_chest = np.asarray(track["R_chest_c"])[rows].astype(np.float32)
            g_vec = np.asarray(track["g_c"])[rows].astype(np.float32)
            if mirror:
                r_pelvis = mirror_rotations(r_pelvis).astype(np.float32)
                r_chest = mirror_rotations(r_chest).astype(np.float32)
                g_vec = mirror_vectors(g_vec).astype(np.float32)
            window_target["R_pelvis_c"][slots] = r_pelvis
            window_target["R_chest_c"][slots] = r_chest
            window_target["g_c"][slots] = g_vec
            window_target["l0_target"][slots] = np.asarray(track["l0_target"], np.float32)[rows]
            heading_rows = np.asarray(track["heading"], np.float32)[rows].copy()
            if mirror:
                heading_rows *= -1.0
            window_target["heading"][slots] = heading_rows
            window_target["trusted"][slots] = np.asarray(track["trusted"], bool)[rows] & present
            window_target["heading_valid"][slots] = (
                np.asarray(track["heading_valid"], bool)[rows] & present
            )
            window_target["l0_valid"][slots] = np.asarray(track["l0_valid"], bool)[rows] & present
            window_target["single_frame"][slots] = np.asarray(track["single_frame"], bool)[rows]
            window_target["padding_valid"][slots] = True
            for name, value in window_target.items():
                target_lists[name].append(value)

            # Keypoint auxiliary targets in crop coordinates.
            xy = np.zeros((64, 17, 2), np.float32)
            confidence = np.zeros((64, 17), np.float32)
            if present.any():
                points = np.asarray(track["kp2d"], np.float32)[rows[present]]
                boxes = np.asarray(track["boxes"], np.float32)[rows[present]]
                kp_xy, kp_conf = crop_keypoints(points, boxes, mirror=mirror)
                xy[slots[present]] = kp_xy
                confidence[slots[present]] = kp_conf
            confidence = confidence * window_target["trusted"][:, None].astype(np.float32)
            keypoint_xy_list.append(xy)
            keypoint_confidence_list.append(confidence)

            # Visible mask and state control inputs.
            visible_window = np.zeros(64, bool)
            visible_window[slots] = np.asarray(track["visible_effective"], bool)[rows]
            committed_rows = window.indices()[window.commit()] + choice["lo"]
            long_gap = bool((np.asarray(track["gaps"])[committed_rows] > 15).any())
            reset_list.append(bool(choice["resets"][step] or long_gap))
            gap_list.append(int(np.asarray(track["gaps"])[choice["centers"][step]]))
            weight_list.append(1.0 / (local_batch * len(choice["centers"])))

            zero_mask, noise, occluded_rows = _occlusion_plan(
                commit_window,
                int(choice["occlusion_seeds"][step]),
                bool(training),
                heavy_probability,
            )
            if occluded_rows:
                visible_window[occluded_rows] = False
            visible_np[j] = visible_window

            if not online_person:
                full = cached["full"]
                rows_feat = full[rows].copy()
                person_part = rows_feat[:, :PERSON_DIM]
                zero_rows = zero_mask[slots]
                if zero_rows.any():
                    person_part[zero_rows] = 0
                if noise is not None:
                    person_part += noise[slots]
                rows_feat[:, :PERSON_DIM] = person_part
                rows_feat[~present, : PERSON_DIM + 11] = 0
                window_features = np.zeros((64, FEATURE_DIM), np.float32)
                window_features[slots] = rows_feat
                keypoint_window = np.zeros((64, PERSON_DIM), np.float32)
                keypoint_window[slots] = full[rows, :PERSON_DIM]
                features_list.append(torch.from_numpy(window_features))
                keypoint_input_list.append(torch.from_numpy(keypoint_window))
            else:
                geom_rows = cached["geom"][rows]
                scene_rows = cached["scene"][rows]
                rest = np.zeros((64, FEATURE_DIM - PERSON_DIM), np.float32)
                rest[slots, :11] = geom_rows
                rest[slots, 11:] = scene_rows
                person_rows = torch.zeros((len(rows), PERSON_DIM), dtype=torch.float32, device=device)
                if present.any():
                    crops = np.asarray(track["crops"])[rows[present]]
                    if mirror:
                        crops = crops[:, :, ::-1, :].copy()
                    encoded = _encode_crops_torch(
                        person_encoder,
                        crops,
                        normalization,
                        device,
                        frozen_prefix_blocks=frozen_prefix_blocks,
                        tf32_trainable=tf32_trainable,
                    )
                    person_rows = person_rows.index_copy(
                        0,
                        torch.as_tensor(np.flatnonzero(present), dtype=torch.long, device=device),
                        encoded,
                    )
                keypoint_window = _pad_rows_to_window(person_rows, slots)
                missing_slots = slots[~present]
                zero_eff = zero_mask.copy()
                zero_eff[missing_slots] = True
                noise_eff = np.zeros((64, PERSON_DIM), np.float32)
                if noise is not None:
                    noise_eff = noise
                    noise_eff[missing_slots] = 0
                keep_scale = torch.as_tensor((~zero_eff).astype(np.float32), device=device)[:, None]
                noise_tensor = torch.from_numpy(noise_eff).to(device)
                person_occluded = keypoint_window * keep_scale + noise_tensor
                rest_tensor = torch.from_numpy(rest).to(device)
                features_list.append(torch.cat((person_occluded, rest_tensor), dim=-1))
                keypoint_input_list.append(keypoint_window)

        if online_person:
            features_tensor = torch.stack(features_list, dim=0)
            keypoint_tensor = torch.stack(keypoint_input_list, dim=0)
        else:
            features_tensor = torch.stack(features_list, dim=0).to(device)
            keypoint_tensor = torch.stack(keypoint_input_list, dim=0).to(device)
        target = {}
        for name, values in target_lists.items():
            tensor = torch.from_numpy(np.stack(values, axis=0)).to(device)
            if name == "padding_valid":
                tensor = tensor.bool()
            target[name] = tensor
        step_batch = {
            "indices": torch.tensor(active, dtype=torch.long, device=device),
            "features": features_tensor,
            "keypoint_input": keypoint_tensor,
            "valid": torch.from_numpy(valid_np).to(device),
            "commit": torch.from_numpy(commit_np).to(device),
            "visible": torch.from_numpy(visible_np).to(device),
            "reset": torch.tensor(reset_list, dtype=torch.bool, device=device),
            "gap_frames": torch.tensor(gap_list, dtype=torch.long, device=device),
            "weights": torch.tensor(weight_list, dtype=torch.float32, device=device),
            "target": target,
            "keypoint_target": torch.from_numpy(np.stack(keypoint_xy_list, axis=0)).to(device),
            "keypoint_confidence": torch.from_numpy(
                np.stack(keypoint_confidence_list, axis=0)
            ).to(device),
        }
        sequence.append(step_batch)
    return sequence


def backward_sequence(
    student,
    sequence: list[dict],
    num_sequences: int,
    config: dict,
    *,
    device=None,
    loss_weights: dict | None = None,
) -> dict:
    """Run TBPTT-over-windows forward/backward and return accumulated detached loss terms."""
    if device is None:
        device = next(student.parameters()).device
    training_cfg = config["training"]
    tbptt = int(training_cfg["tbptt_windows"])
    loss_cfg = training_cfg["loss"]
    merged_weights = dict(loss_cfg)
    if loss_weights:
        merged_weights.update(loss_weights)
    twist_weight = float(loss_cfg["twist"])
    state = student.initial_state(num_sequences, sequence[0]["features"])
    chunk = None
    values: dict = {}
    for step, data in enumerate(sequence):
        prediction = student(
            data["features"],
            data["valid"],
            data["commit"],
            data["visible"],
            state[data["indices"]],
            data["reset"],
            data["gap_frames"],
        )
        keypoint_prediction = student.predict_keypoints(data["keypoint_input"])
        loss = training_loss(
            prediction,
            data["target"],
            data["commit"],
            data["weights"],
            twist_weight=twist_weight,
            loss_weights=merged_weights,
            keypoint_prediction=keypoint_prediction,
            keypoint_target=data["keypoint_target"],
            keypoint_confidence=data["keypoint_confidence"],
            valid=data["valid"],
        )
        chunk = loss["total"] if chunk is None else chunk + loss["total"]
        for name, value in loss.items():
            values[name] = values.get(name, 0) + value.detach()
        state = state.index_copy(0, data["indices"], prediction["state_out"])
        if (step + 1) % tbptt == 0 or step == len(sequence) - 1:
            chunk.backward()
            chunk = None
            state = state.detach()
    return values


def _json_dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def save_checkpoint(path: Path, model, optimizer, step: int, config: dict, online_person: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": int(step),
            "config": config,
            "online_person": bool(online_person),
        },
        temporary,
    )
    temporary.replace(path)


def load_model_state(model, checkpoint_path: str | Path, *, device=None) -> dict:
    """Load a released safetensors file or a training checkpoint state into ``model`` strictly."""
    path = Path(checkpoint_path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
        model.load_state_dict(state, strict=True)
        return {"step": 0}
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model", payload.get("state_dict", payload))
    model.load_state_dict(state, strict=True)
    return payload


def train_model(
    config: dict,
    model,
    train_dataset,
    *,
    normalization: dict,
    val_dataset=None,
    output_dir: str | Path | None = None,
    steps: int | None = None,
    batch_sequences: int | None = None,
    val_batch_sequences: int | None = None,
    device="cpu",
    online_person: bool = False,
    scene_encoder=None,
    sync: DistributedSync | None = None,
    seed: int | None = None,
    validate: bool = True,
    verbose: bool = True,
) -> dict:
    """Train ``model`` with the frozen recipe and optionally validate on a schedule."""
    device = torch.device(device)
    output_dir = Path(output_dir) if output_dir is not None else None
    sync = sync or DistributedSync()
    seed = int(config["training"]["seed"] if seed is None else seed)
    set_seed(seed)
    model.to(device)
    model.train()
    if online_person:
        if model.person_encoder is None:
            raise ValueError("online person training requires a person encoder")
    sync.broadcast_model(model)
    optimizer = build_optimizer(model, config)
    trainable_params = [p for group in optimizer.param_groups for p in group["params"]]
    schedule_total_steps = int(config["training"]["steps"])
    total_steps = int(steps if steps is not None else schedule_total_steps)
    if total_steps > schedule_total_steps:
        raise ValueError("requested steps exceed the configured schedule length")
    global_batch = int(
        batch_sequences
        if batch_sequences is not None
        else config["training"]["global_batch_sequences"]
    )
    if global_batch % sync.world_size:
        raise ValueError("global batch must divide evenly across data-parallel ranks")
    local_batch = global_batch // sync.world_size
    training_cfg = config["training"]
    data_cfg = config["data"]
    rng = np.random.default_rng(seed)
    aug_rng = np.random.default_rng(seed + 1_000_003)
    checkpoint_every = int(training_cfg.get("checkpoint_every_steps", 500))
    validate_every = int(training_cfg.get("validate_every_steps", 2000))
    precision_tf32 = str(training_cfg.get("precision", "tf32")).lower() == "tf32"
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_stream = (output_dir / "training.jsonl").open("a", buffering=1)
    else:
        log_stream = None
    last_report = None
    last_values = {}
    last_rates = {}
    try:
        for step in range(1, total_steps + 1):
            started = time.monotonic()
            last_rates = apply_learning_rates(optimizer, step, schedule_total_steps, config)
            optimizer.zero_grad(set_to_none=True)
            choices_global = sample_mixed_choices(
                train_dataset,
                rng,
                aug_rng,
                global_batch,
                float(data_cfg.get("bedlam2_window_fraction", 0.15)),
                expected_windows=training_cfg.get("expected_sequence_windows", [1, 2, 4, 8]),
                mirror_probability=float(training_cfg.get("mirror_probability", 0.5)),
                reset_probability=float(training_cfg.get("intermediate_reset_probability", 0.1)),
                random_lengths=training_cfg.get("random_window_lengths", [8, 64]),
            )
            choices_local = shard_choices(choices_global, sync.rank, sync.world_size)
            sequence = build_sequence_batch(
                train_dataset,
                choices_local,
                normalization,
                config,
                training=True,
                person_encoder=getattr(model, "person_encoder", None),
                scene_encoder=scene_encoder,
                device=device,
                online_person=online_person,
            )
            with tf32_mode(precision_tf32):
                values = backward_sequence(
                    model.student, sequence, len(choices_local), config, device=device
                )
            sync.average_gradients(trainable_params)
            sync.reduce_losses(values)
            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                float(training_cfg["optimizer"]["grad_clip_norm"]),
                error_if_nonfinite=True,
            )
            optimizer.step()
            last_values = {
                name: float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
                for name, value in values.items()
            }
            if not all(np.isfinite(list(last_values.values()))):
                raise ValueError("non-finite training loss")
            elapsed = time.monotonic() - started
            if verbose and sync.is_primary and (step == 1 or step % 50 == 0 or step == total_steps):
                print(
                    f"step {step}/{total_steps} loss={last_values['total']:.6f} "
                    f"seconds={elapsed:.3f}",
                    flush=True,
                )
            if log_stream is not None and sync.is_primary and (
                step == 1 or step % 50 == 0 or step == total_steps
            ):
                log_stream.write(
                    json.dumps(
                        {
                            "step": step,
                            "loss": last_values,
                            "learning_rates": last_rates,
                            "seconds": elapsed,
                        }
                    )
                    + "\n"
                )
            if sync.is_primary and output_dir is not None and (
                step % checkpoint_every == 0 or step == total_steps
            ):
                save_checkpoint(
                    output_dir / "checkpoint.pt", model, optimizer, step, config, online_person
                )
            if (
                validate
                and val_dataset is not None
                and (step % validate_every == 0 or step == total_steps)
            ):
                if sync.is_primary:
                    model.eval()
                    with tf32_mode(False):
                        last_report = evaluate_dataset(
                            model,
                            val_dataset,
                            config,
                            step=step,
                            device=device,
                            scene_encoder=scene_encoder,
                            normalization=normalization,
                        )
                    model.train()
                    if output_dir is not None:
                        _json_dump(output_dir / "evaluations" / f"{step:06d}.json", last_report)
                        _json_dump(output_dir / "metrics.json", last_report)
                    if verbose:
                        score = last_report["selection"]["score"]
                        print(f"validation step {step}: selection={score}", flush=True)
                    if log_stream is not None:
                        log_stream.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "event": "validation",
                                    "selection": last_report["selection"],
                                    "four_axis": {
                                        name: summary["metrics"]["groups"]["all"][
                                            "four_axis_mean"
                                        ]
                                        for name, summary in last_report["groups"].items()
                                    },
                                }
                            )
                            + "\n"
                        )
                sync.barrier()
        sync.barrier()
    finally:
        if log_stream is not None:
            log_stream.close()
    return {
        "steps": total_steps,
        "loss": last_values,
        "validation": last_report,
        "optimizer": optimizer,
    }

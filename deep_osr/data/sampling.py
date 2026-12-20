"""Window geometry, continuous-segment sampling, and BEDLAM2 window-ratio selection."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class Window:
    """64-frame window around a committed center within a segment of ``size`` frames."""

    center: int
    size: int

    @property
    def start(self) -> int:
        return self.center - 16

    @property
    def end(self) -> int:
        return min(self.size, self.center + 32)

    def indices(self) -> np.ndarray:
        return np.arange(self.start, self.start + 64)

    def valid(self) -> np.ndarray:
        indices = self.indices()
        return (indices >= 0) & (indices < self.size)

    def commit(self) -> np.ndarray:
        indices = self.indices()
        return self.valid() & (indices >= self.center) & (indices < self.end)


def windows(size: int, start: int = 0, count: int | None = None) -> list[Window]:
    if size <= 0 or not 0 <= start < size:
        raise ValueError("invalid center submission range")
    centers = list(range(start, size, 32))
    if count is not None:
        centers = centers[:count]
    return [Window(center, size) for center in centers]


def sequence_window(choice: dict, step: int):
    """Return the relative window and visible-slot mask for one training step."""
    window = Window(choice["centers"][step] - choice["lo"], choice["hi"] - choice["lo"])
    length = choice.get("lengths", [64] * len(choice["centers"]))[step]
    positions = np.arange(64)
    first = 32 - length // 2
    commit = window.commit()
    valid = window.valid()
    keep = valid & (positions >= first) & (positions < first + length)
    if not (keep & commit).any():
        available = np.flatnonzero(commit)
        anchor = int(available[len(available) // 2])
        first = max(0, min(64 - length, anchor - length // 2))
        keep = valid & (positions >= first) & (positions < first + length)
    return window, keep


def frame_window_starts(frames: int, window: int = 64, stride: int = 32) -> list[int]:
    """Stride-32 window start grid used to weight tracks in the sampling population."""
    if frames <= 0:
        return []
    if frames <= window:
        return [0]
    starts = list(range(0, frames - window + 1, stride))
    if starts[-1] != frames - window:
        starts.append(frames - window)
    return starts


def population_slots(dataset, population):
    """Expand track indices by their number of stride-32 window starts."""
    slots = []
    for index in population:
        slots.extend([int(index)] * len(frame_window_starts(dataset.length(index))))
    return slots


def sample_sequence_choices(
    dataset,
    rng: np.random.Generator,
    augmentation: np.random.Generator,
    batch: int,
    *,
    population=None,
    expected_windows=(1, 2, 4, 8),
    mirror_probability: float = 0.5,
    reset_probability: float = 0.1,
    random_lengths=(8, 64),
) -> list[dict]:
    """Sample continuous multi-window sequences with mirroring and reset controls."""
    indices = list(range(len(dataset))) if population is None else list(population)
    if not indices:
        raise ValueError("sampling population is empty")
    slots = population_slots(dataset, indices)
    choices = []
    for _ in range(batch):
        index = int(slots[int(rng.integers(len(slots)))])
        length = dataset.length(index)
        center = int(rng.integers(length))
        segment = dataset.segment_ids(index)
        segment_id = segment[center]
        lo = int(np.searchsorted(segment, segment_id, side="left"))
        hi = int(np.searchsorted(segment, segment_id, side="right"))
        wanted = int(expected_windows[int(rng.integers(len(expected_windows)))])
        centers = list(range(center, hi, 32))[:wanted]
        mirror = bool(augmentation.random() < mirror_probability)
        low, high = map(int, random_lengths)
        lengths = rng.integers(low, high + 1, size=len(centers)).tolist()
        occlusion_seeds = augmentation.integers(0, 2**63 - 1, size=len(centers)).tolist()
        resets = [True, *[bool(augmentation.random() < reset_probability) for _ in centers[1:]]]
        choices.append(
            {
                "index": index,
                "lo": lo,
                "hi": hi,
                "centers": centers,
                "mirror": mirror,
                "lengths": lengths,
                "occlusion_seeds": occlusion_seeds,
                "resets": resets,
            }
        )
    return choices


def select_sources(real: list[dict], synthetic: list[dict], fraction: float) -> list[dict]:
    """Choose whole synthetic sequences to match a target committed-window fraction."""
    if len(real) != len(synthetic) or not real:
        raise ValueError("paired, nonempty sequence candidates required")
    if not 0 < fraction < 1:
        raise ValueError("BEDLAM2 fraction must be between zero and one")
    ratio = Fraction(str(fraction)).limit_denominator(1000)
    a, b = ratio.numerator, ratio.denominator
    total = sum(len(choice["centers"]) for choice in real)
    # Swapping a real sequence for a synthetic one changes the numerator by
    # (b - a) * synthetic_windows + a * real_windows.
    paths = {0: ()}
    for i, (r, s) in enumerate(zip(real, synthetic)):
        delta = (b - a) * len(s["centers"]) + a * len(r["centers"])
        for score, selected in list(paths.items()):
            paths.setdefault(score + delta, selected + (i,))

    def error(item):
        score, indices = item
        syn = sum(len(synthetic[i]["centers"]) for i in indices)
        denominator = total + sum(
            len(synthetic[i]["centers"]) - len(real[i]["centers"]) for i in indices
        )
        return abs(syn / denominator - fraction), len(indices), score

    _, indices = min(paths.items(), key=error)
    chosen = set(indices)
    return [synthetic[i] if i in chosen else real[i] for i in range(len(real))]


def sample_mixed_choices(
    dataset,
    rng: np.random.Generator,
    augmentation: np.random.Generator,
    batch: int,
    fraction: float | None,
    **kwargs,
) -> list[dict]:
    """Sample real web sequences and mix BEDLAM2 sequences at the configured ratio."""
    if fraction and fraction > 0:
        real_population = [i for i in range(len(dataset)) if dataset.meta(i)["source"] == "web"]
        synthetic_population = [i for i in range(len(dataset)) if dataset.meta(i)["source"] == "bedlam2"]
        if not real_population or not synthetic_population:
            raise ValueError("mixed training needs both web and BEDLAM2 training tracks")
        real = sample_sequence_choices(
            dataset, rng, augmentation, batch, population=real_population, **kwargs
        )
        synthetic = sample_sequence_choices(
            dataset, rng, augmentation, batch, population=synthetic_population, **kwargs
        )
        return select_sources(real, synthetic, float(fraction))
    return sample_sequence_choices(dataset, rng, augmentation, batch, **kwargs)


def shard_choices(choices: list[dict], rank: int, world_size: int) -> list[dict]:
    """Balance variable-length sequences across data-parallel ranks."""
    if world_size == 1:
        return list(choices)
    if len(choices) % world_size or not 0 <= rank < world_size:
        raise ValueError("choices must divide evenly across valid ranks")
    order = sorted(range(len(choices)), key=lambda i: -len(choices[i]["centers"]))
    return [choices[i] for i in sorted(order[rank::world_size])]

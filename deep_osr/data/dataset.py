"""Per-track dataset loader and full-track feature assembly."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..metrics import gaps_before, reset_after_gaps
from .features import (
    PERSON_DIM,
    assemble_normalized_features,
    encode_person_array,
    geometry_normalized,
    load_normalization,
    person_cached_normalized,
    scene_normalized,
    track_reset,
)
from .format import list_track_files, load_track, validate_track


class TrackDataset:
    """Training/validation tracks stored as ``tracks/*.npz`` with metadata in ``meta``."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        normalization: dict | str | Path | None = None,
        *,
        cache_size: int = 8,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.cache_size = cache_size
        self._cache: OrderedDict[int, dict] = OrderedDict()
        if normalization is None:
            normalization_path = self.root / "normalization.json"
            if not normalization_path.is_file():
                raise ValueError(
                    f"missing normalization file {normalization_path}; pass normalization explicitly"
                )
            normalization = load_normalization(normalization_path)
        elif not isinstance(normalization, dict):
            normalization = load_normalization(normalization)
        else:
            normalization = load_normalization(normalization)
        self.normalization = normalization
        self.records: list[dict] = []
        for path in list_track_files(self.root):
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive["meta"].item())
                files = set(archive.files)
            if meta.get("split") == split:
                self.records.append({"path": path, "meta": meta, "files": files})
        if not self.records:
            raise ValueError(f"no tracks found for split {split!r} under {self.root}")

    def all_have(self, array_name: str) -> bool:
        return all(array_name in record["files"] for record in self.records)

    def any_have(self, array_name: str) -> bool:
        return any(array_name in record["files"] for record in self.records)

    def __len__(self) -> int:
        return len(self.records)

    def meta(self, index: int) -> dict:
        return self.records[index]["meta"]

    def path(self, index: int) -> Path:
        return self.records[index]["path"]

    def track(self, index: int) -> dict:
        if index in self._cache:
            track = self._cache.pop(index)
            self._cache[index] = track
            return track
        track = load_track(self.records[index]["path"])
        validate_track(track, require_person=True, require_scene=True)
        track["reset"] = track_reset(track, track["meta"]["fps"])
        track["visible_effective"] = np.asarray(track["visible"], bool) & np.asarray(track["valid"], bool)
        track["segment_ids"] = np.cumsum(
            reset_after_gaps(np.asarray(track["valid"], bool), track["reset"])
        ).astype(np.int64)
        track["gaps"] = gaps_before(track["visible_effective"])
        if "l0_valid" not in track:
            track["l0_valid"] = np.ones(len(track["trusted"]), bool)
        if "single_frame" not in track:
            track["single_frame"] = np.zeros(len(track["trusted"]), bool)
        self._cache[index] = track
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return track

    def length(self, index: int) -> int:
        return len(np.asarray(self.track(index)["trusted"]))

    def segment_ids(self, index: int) -> np.ndarray:
        return self.track(index)["segment_ids"]

    def track_features(
        self,
        index: int,
        *,
        mirror: bool = False,
        person_encoder=None,
        scene_encoder=None,
        device=None,
        normalization: dict | None = None,
    ) -> np.ndarray:
        """Assemble full-track normalized features [T, 8075] for evaluation."""
        track = self.track(index)
        norm = normalization or self.normalization
        valid = np.asarray(track["valid"], bool)
        geometry = geometry_normalized(track, norm, mirror=mirror)
        scene = scene_normalized(track, norm, mirror=mirror, scene_encoder=scene_encoder, device=device)
        rows = np.arange(len(valid))
        if "crops" in track and person_encoder is not None:
            crops = np.asarray(track["crops"])
            if mirror:
                crops = crops[:, :, ::-1, :].copy()
            raw = encode_person_array(person_encoder, crops, device=device)
            mean = norm["mean"][:PERSON_DIM]
            scale = norm["scale"][:PERSON_DIM]
            person = ((raw - mean) / scale).astype(np.float32)
            person[~valid] = 0
        elif (mirror and "crop_features_mirror" in track) or (
            not mirror and "crop_features" in track
        ):
            person = person_cached_normalized(track, rows, mirror, norm)
        elif "crops" in track:
            raise ValueError(
                f"track {track['meta']['id']}: raw crops require a person encoder"
            )
        else:
            raise ValueError(f"track {track['meta']['id']}: missing person features")
        return assemble_normalized_features(person, geometry, scene, valid)

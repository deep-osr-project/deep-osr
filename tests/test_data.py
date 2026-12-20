import numpy as np
import pytest

from deep_osr.data.augment import crop_keypoints, mirror_rotations
from deep_osr.data.features import (
    assemble_normalized_features,
    crop_person,
    crop_valid,
    geometry,
    jpeg_roundtrip,
    mirror_geometry,
    missing_geometry,
    scene_with_difference,
)
from deep_osr.data.sampling import Window, select_sources, sequence_window, shard_choices


def test_geometry_mirror_matches_reflected_boxes_and_zeroes_missing_rows():
    boxes = np.array([[20.0, 10.0, 60.0, 90.0], [25.0, 12.0, 68.0, 95.0], [30.0, 15.0, 70.0, 99.0]])
    reset = np.array([True, False, False])
    K = np.array([[150.0, 0.0, 70.0], [0.0, 150.0, 50.0], [0.0, 0.0, 1.0]])
    original = geometry(boxes, (140, 100), K, reset)
    flipped = boxes.copy()
    flipped[:, [0, 2]] = 140 - boxes[:, [2, 0]]
    np.testing.assert_allclose(mirror_geometry(original), geometry(flipped, (140, 100), K, reset), atol=1e-7)

    bad_boxes = boxes.copy()
    bad_boxes[1] = np.nan
    valid = np.array([True, False, True])
    masked = missing_geometry(bad_boxes, (140, 100), K, reset, valid)
    assert np.all(masked[1] == 0)
    assert np.all(np.isfinite(masked))
    # Temporal differences restart after an invalid observation.
    safe = bad_boxes.copy()
    safe[1] = [0.0, 0.0, 1.0, 1.0]
    recovered = geometry(safe, (140, 100), K, np.array([True, True, True]))
    np.testing.assert_allclose(masked[2], recovered[2], atol=1e-6)


def test_crop_valid_and_crop_person_produce_224_rgb():
    frame = np.zeros((120, 160, 3), np.uint8)
    frame[20:100, 40:120] = 127
    box = np.array([40.0, 20.0, 120.0, 100.0])
    assert crop_valid(box, (160, 120))
    assert not crop_valid(np.array([40.0, 20.0, 40.0, 100.0]), (160, 120))
    crop = crop_person(frame, box)
    assert crop.shape == (224, 224, 3)
    jpeg = jpeg_roundtrip(crop)
    assert jpeg.shape == (224, 224, 3) and jpeg.dtype == np.uint8


def test_scene_difference_zeroes_reset_and_rounds_through_float16():
    raw = np.random.default_rng(1).standard_normal((3, 768)).astype(np.float32)
    reset = np.array([True, False, True])
    scene, delta = scene_with_difference(raw, reset)
    assert delta[0].sum() == 0 and delta[2].sum() == 0
    np.testing.assert_array_equal(scene, raw.astype(np.float16).astype(np.float32))
    np.testing.assert_allclose(delta[1], scene[1] - scene[0], atol=0)


def test_assemble_features_zeroes_missing_person_and_geometry_only():
    person = np.ones((3, 6528), np.float32)
    geom = np.ones((3, 11), np.float32)
    scene = np.ones((3, 1536), np.float32)
    valid = np.array([True, False, True])
    features = assemble_normalized_features(person, geom, scene, valid)
    assert features.shape == (3, 8075)
    assert features[1, :6539].sum() == 0
    assert features[1, 6539:].sum() == 1536


def test_window_geometry_and_sequence_window_lengths():
    windows = [Window(center, 100) for center in (0, 32, 64, 96)]
    covered = np.zeros(100, int)
    for w in windows:
        assert w.start == w.center - 16
        commit = w.commit()
        rows = w.indices()[commit]
        assert len(rows) > 0
        covered[rows] += 1
        np.testing.assert_array_equal(commit, commit & w.valid())
    assert np.all(covered == 1)
    choice = {"lo": 0, "hi": 200, "centers": [64, 96], "lengths": [8, 64]}
    window, keep = sequence_window(choice, 0)
    assert keep.sum() == 8
    assert (keep & window.commit()).any()
    window, keep = sequence_window(choice, 1)
    assert keep.sum() == 64
    short = {"lo": 0, "hi": 40, "centers": [39], "lengths": [8]}
    _, keep = sequence_window(short, 0)
    assert keep.sum() > 0 and keep.sum() <= 8


def test_select_sources_matches_window_fraction_and_shard_balances():
    real = [{"centers": [0] * n} for n in (1, 2, 4, 8, 1, 2, 4, 8)]
    synthetic = [{"centers": ["s"] * n, "tag": i} for i, n in enumerate((1, 2, 4, 8, 1, 2, 4, 8))]
    chosen = select_sources(real, synthetic, 0.15)
    total = sum(len(c["centers"]) for c in chosen)
    synthetic_windows = sum(len(c["centers"]) for c in chosen if "tag" in c)
    assert abs(synthetic_windows / total - 0.15) < 0.1
    with pytest.raises(ValueError):
        select_sources([], [], 0.15)
    choices = [{"centers": [0] * n} for n in (8, 1, 4, 2)]
    sharded = shard_choices(choices, 0, 2)
    assert len(sharded) == 2
    assert [len(c["centers"]) for c in sharded] == [8, 2]


def test_mirror_rotations_are_conjugation():
    from scipy.spatial.transform import Rotation

    matrix = Rotation.from_euler("xyz", [0.2, -0.3, 0.4]).as_matrix()
    mirrored = mirror_rotations(matrix[None])[0]
    assert np.allclose(mirrored @ mirrored.T, np.eye(3), atol=1e-6)
    assert np.allclose(np.linalg.det(mirrored), 1.0, atol=1e-6)

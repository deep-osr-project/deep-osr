import numpy as np
from scipy.spatial.transform import Rotation

from deep_osr.axes import AXES
from deep_osr.metrics import (
    aggregate_tracks,
    correlation,
    detrend,
    measure_track,
    score_axis,
    selection_score,
)


def smooth_track(length=120, fps=30.0):
    times = np.arange(length, dtype=np.float64) / fps
    front = np.diag([1.0, -1.0, -1.0])
    yaw = 0.2 * np.sin(2.4 * times)
    pitch = 0.15 * np.sin(3.0 * times)
    roll = 0.1 * np.sin(2.1 * times + 0.4)
    pelvis = Rotation.from_euler("yxz", np.column_stack((yaw, pitch, roll))).as_matrix() @ front
    twist = 0.2 * np.sin(2.8 * times + 0.2)
    relative = Rotation.from_euler("y", twist[:, None]).as_matrix()
    chest = pelvis @ relative.transpose(0, 2, 1)
    gravity = np.stack(
        (0.05 * np.sin(2.0 * times), -np.ones(length), 0.04 * np.cos(2.2 * times)), axis=1
    )
    gravity = gravity / np.linalg.norm(gravity, axis=-1, keepdims=True)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    kp2d = np.zeros((length, 17, 3), np.float32)
    kp2d[:, :, 0] = 320.0
    kp2d[:, :, 1] = 240.0
    kp2d[:, :, 2] = 0.9
    height = np.full(length, 1.65, np.float32)
    pelvis_world = np.zeros((length, 3), np.float64)
    pelvis_world[:, 1] = 0.95 + 0.12 * np.sin(2.3 * times) + 0.03 * np.sin(4.4 * times)
    l0 = (pelvis_world[:, 1] / 1.65).astype(np.float32)
    return {
        "t_src": times,
        "shot_id": np.zeros(length, np.int32),
        "track_id": np.zeros(length, np.int32),
        "trusted": np.ones(length, bool),
        "kp2d": kp2d,
        "K": K,
        "R_pelvis_c": pelvis.astype(np.float32),
        "R_chest_c": chest.astype(np.float32),
        "g_c": gravity.astype(np.float32),
        "height": height,
        "pelvis_world": pelvis_world.astype(np.float32),
        "v_gv": np.zeros((length, 3), np.float32),
        "l0_target": l0,
        "heading": yaw.astype(np.float32),
        "heading_valid": np.ones(length, bool),
    }, l0


def test_correlation_edge_cases():
    assert correlation([1, 2, 3], [1, 2, 3]) is None
    constant = np.ones(20)
    assert correlation(constant, np.arange(20)) is None
    assert abs(correlation(np.arange(20), np.arange(20)) - 1.0) < 1e-12


def test_detrend_removes_spike_and_keeps_variation():
    from deep_osr.metrics import reject_spikes

    times = np.arange(180) / 30.0
    curve = np.sin(2 * np.pi * 1.2 * times)
    curve[50] += 100.0
    boundaries = [0, 90, 180]
    valid = np.ones(len(curve), bool)
    rejected = reject_spikes(curve, boundaries, 30.0, 30.0)
    assert abs(rejected[50]) < 1.0
    constant = np.ones(30)
    constant[10] = 100.0
    np.testing.assert_allclose(reject_spikes(constant, [0, 30], 30.0, 30.0), 1.0)
    out = detrend(curve, boundaries, 30.0, valid, "pitch")
    assert np.std(out) > 0.05
    assert np.max(np.abs(out)) < 10.0


def test_score_axis_requires_minimum_trusted_frames():
    pred = np.sin(np.linspace(0, 8, 100))
    ref = pred.copy()
    segments = [0, 100]
    full = score_axis(pred, ref, segments, np.ones(100, bool))
    assert abs(full["r"] - 1.0) < 1e-12
    sparse = score_axis(pred, ref, segments, np.r_[np.ones(20, bool), np.zeros(80, bool)])
    assert sparse["r"] is None and sparse["valid_frames"] == 0


def test_measure_track_identical_prediction_is_one():
    target, l0 = smooth_track()
    prediction = {
        "R_pelvis_c": target["R_pelvis_c"],
        "R_chest_c": target["R_chest_c"],
        "g_c": target["g_c"],
        "l0": l0,
        "v_gv": target["v_gv"],
    }
    meta = {"id": "v0", "video": "v0", "fps": 30.0, "source": "web"}
    row = measure_track(meta, target, prediction)
    for axis in AXES:
        entry = row["groups"]["all"]["axes"][axis]
        assert entry["r"] is not None
        assert abs(entry["r"] - 1.0) < 1e-8
    aggregated = aggregate_tracks([row])
    assert abs(aggregated["groups"]["all"]["four_axis_mean"] - 1.0) < 1e-8


def test_hierarchical_aggregation_weights_tracks_then_videos():
    def make_row(video, video_frames, scores):
        axes = {}
        for axis, (r, valid_frames, frames) in scores.items():
            axes[axis] = {"r": r, "valid_frames": valid_frames}
        # Embed per-track frame counts in the group dictionary.
        return {
            "video": video,
            "groups": {"all": {"frames": video_frames, "axes": axes}},
        }

    # Video A has two tracks with scores 1.0 (100 valid frames) and 0.0 (300 valid frames).
    # Video B has one track score 0.5 (200 valid frames).
    # Track-weighted video A score = (1*100 + 0*300)/400 = 0.25.
    # Video weighting uses group frame counts: A has frames 10+30=40, B has 20.
    row_a1 = {
        "video": "A",
        "groups": {"all": {"frames": 10, "axes": {axis: {"r": 1.0, "valid_frames": 100} for axis in AXES}}},
    }
    row_a2 = {
        "video": "A",
        "groups": {"all": {"frames": 30, "axes": {axis: {"r": 0.0, "valid_frames": 300} for axis in AXES}}},
    }
    row_b = {
        "video": "B",
        "groups": {"all": {"frames": 20, "axes": {axis: {"r": 0.5, "valid_frames": 200} for axis in AXES}}},
    }
    aggregated = aggregate_tracks([row_a1, row_a2, row_b])
    expected = (0.25 * 40 + 0.5 * 20) / 60.0
    for axis in AXES:
        assert abs(aggregated["groups"]["all"]["axes"][axis] - expected) < 1e-12
    assert abs(aggregated["groups"]["all"]["four_axis_mean"] - expected) < 1e-12
    assert selection_score({"a": expected, "b": 0.5}, ("a", "b")) == (expected + 0.5) / 2.0
    assert selection_score({"a": expected}, ("a", "b")) is None


def test_selection_score_averages_two_primary_groups():
    assert abs(selection_score({"webdance_68": 0.2, "webcosplay": 0.4}) - 0.3) < 1e-15

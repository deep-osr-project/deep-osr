import numpy as np
import torch
from scipy.spatial.transform import Rotation

from deep_osr.data.augment import crop_keypoints, occlude
from deep_osr.model import StreamingStudent
from deep_osr.train.losses import DEFAULT_LOSS_WEIGHTS, training_loss, twist_error


def make_loss_inputs(batch=2, frames=16):
    torch.manual_seed(11)
    student = StreamingStudent(width=32, num_layers=1, num_heads=2, ffn_dim=64, dropout=0.0).eval()
    features = torch.randn(batch, frames, 8075)
    valid = torch.ones(batch, frames, dtype=torch.bool)
    valid[1, 12:] = False
    commit = torch.zeros_like(valid)
    commit[:, 4:12] = True
    visible = valid.clone()
    state = torch.zeros(batch, 32)
    reset = torch.ones(batch, dtype=torch.bool)
    gap = torch.zeros(batch, dtype=torch.long)
    with torch.inference_mode():
        prediction = student(features, valid, commit, visible, state, reset, gap)
    heading = torch.randn(batch, frames) * 0.7
    heading_valid = torch.ones(batch, frames, dtype=torch.bool)
    trusted = torch.ones(batch, frames, dtype=torch.bool)
    trusted[0, :2] = False
    single = torch.zeros(batch, frames, dtype=torch.bool)
    l0_valid = torch.ones(batch, frames, dtype=torch.bool)
    l0_valid[1, 10:] = False
    target = {
        "R_pelvis_c": torch.from_numpy(
            Rotation.from_rotvec(np.random.default_rng(4).normal(0, 0.2, (batch, frames, 3))).as_matrix()
        ).float(),
        "R_chest_c": torch.from_numpy(
            Rotation.from_rotvec(np.random.default_rng(5).normal(0, 0.2, (batch, frames, 3))).as_matrix()
        ).float(),
        "g_c": torch.nn.functional.normalize(torch.randn(batch, frames, 3), dim=-1),
        "l0_target": torch.randn(batch, frames),
        "heading": heading,
        "heading_valid": heading_valid,
        "trusted": trusted,
        "l0_valid": l0_valid,
        "single_frame": single,
        "padding_valid": valid.clone(),
    }
    weights = torch.tensor([1.0 / (2 * 2)] * batch, dtype=torch.float32)
    keypoint_prediction = student.predict_keypoints(features[..., :6528])
    keypoint_target = torch.rand(batch, frames, 17, 2)
    keypoint_confidence = torch.rand(batch, frames, 17) * trusted[..., None].float()
    return student, prediction, target, commit, weights, valid, {
        "keypoint_prediction": keypoint_prediction,
        "keypoint_target": keypoint_target,
        "keypoint_confidence": keypoint_confidence,
    }


def test_training_loss_components_match_weighted_total():
    _, prediction, target, commit, weights, valid, keypoint = make_loss_inputs()
    values = training_loss(
        prediction,
        target,
        commit,
        weights,
        twist_weight=DEFAULT_LOSS_WEIGHTS["twist"],
        keypoint_prediction=keypoint["keypoint_prediction"],
        keypoint_target=keypoint["keypoint_target"],
        keypoint_confidence=keypoint["keypoint_confidence"],
        valid=valid,
    )
    for name in (
        "pelvis", "chest", "gravity", "l0", "relative", "facing", "state_facing",
        "twist", "twist_unweighted", "visibility", "uncertainty", "keypoint", "total",
    ):
        assert name in values
        assert torch.isfinite(values[name])
    expected = (
        values["pelvis"]
        + values["chest"]
        + values["gravity"]
        + 10.0 * values["l0"]
        + values["relative"]
        + 0.1 * values["facing"]
        + 0.1 * values["state_facing"]
        + DEFAULT_LOSS_WEIGHTS["twist"] * values["twist"]
        + 0.2 * values["visibility"]
        + 0.1 * values["uncertainty"]
        + 0.1 * values["keypoint"]
    )
    torch.testing.assert_close(values["total"], expected, atol=1e-5, rtol=1e-6)


def test_l0_centered_loss_is_offset_invariant():
    _, prediction, target, commit, weights, valid, keypoint = make_loss_inputs()
    kwargs = dict(
        twist_weight=DEFAULT_LOSS_WEIGHTS["twist"],
        keypoint_prediction=keypoint["keypoint_prediction"],
        keypoint_target=keypoint["keypoint_target"],
        keypoint_confidence=keypoint["keypoint_confidence"],
        valid=valid,
    )
    base = training_loss(prediction, target, commit, weights, **kwargs)
    shifted_pred = dict(prediction, l0=prediction["l0"] + 2.5)
    shifted_target = dict(target, l0_target=target["l0_target"] - 0.75)
    moved = training_loss(shifted_pred, shifted_target, commit, weights, **kwargs)
    torch.testing.assert_close(moved["l0"], base["l0"], atol=1e-5, rtol=1e-6)
    torch.testing.assert_close(moved["total"], base["total"], atol=1e-5, rtol=1e-6)


def test_loss_backward_populates_trainable_gradients():
    torch.manual_seed(12)
    student = StreamingStudent(width=32, num_layers=1, num_heads=2, ffn_dim=64, dropout=0.0)
    features = torch.randn(2, 16, 8075)
    valid = torch.ones(2, 16, dtype=torch.bool)
    commit = torch.zeros_like(valid)
    commit[:, 4:12] = True
    state = student.initial_state(2, features)
    prediction = student(
        features,
        valid,
        commit,
        valid,
        state,
        torch.ones(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.long),
    )
    target = {
        "R_pelvis_c": prediction["R_pelvis_c"].detach().clone(),
        "R_chest_c": prediction["R_chest_c"].detach().clone(),
        "g_c": prediction["g_c"].detach().clone(),
        "l0_target": prediction["l0"].detach().clone(),
        "heading": torch.zeros(2, 16),
        "heading_valid": torch.ones(2, 16, dtype=torch.bool),
        "trusted": torch.ones(2, 16, dtype=torch.bool),
        "l0_valid": torch.ones(2, 16, dtype=torch.bool),
        "single_frame": torch.zeros(2, 16, dtype=torch.bool),
        "padding_valid": valid.clone(),
    }
    weights = torch.full((2,), 0.25)
    keypoint_prediction = student.predict_keypoints(features[..., :6528])
    values = training_loss(
        prediction,
        target,
        commit,
        weights,
        keypoint_prediction=keypoint_prediction,
        keypoint_target=torch.rand(2, 16, 17, 2),
        keypoint_confidence=torch.ones(2, 16, 17),
        valid=valid,
    )
    values["total"].backward()
    assert student.head.projections["cls"].weight.grad is not None
    assert student.keypoint_head.weight.grad is not None
    assert float(student.head.projections["cls"].weight.grad.abs().sum()) > 0


def test_twist_error_wraps_and_weights_sign_opposition():
    angle = torch.tensor([0.05, 0.04])
    q_student = torch.zeros(2, 3, 3)
    q_teacher = torch.zeros(2, 3, 3)
    q_student[0, 0, 2], q_student[0, 2, 2] = torch.sin(torch.tensor(0.05)), torch.cos(torch.tensor(0.05))
    q_teacher[0, 0, 2], q_teacher[0, 2, 2] = 0.0, 0.0
    q_student[1, 0, 2], q_student[1, 2, 2] = torch.sin(torch.tensor(-0.4)), torch.cos(torch.tensor(-0.4))
    q_teacher[1, 0, 2], q_teacher[1, 2, 2] = torch.sin(torch.tensor(0.35)), torch.cos(torch.tensor(0.35))
    error, weight = twist_error(q_student, q_teacher)
    assert abs(float(error[1])) <= np.pi + 1e-6
    torch.testing.assert_close(weight, torch.tensor([1.0, 3.0]))


def test_occlusion_only_touches_person_tokens_and_visibility():
    features = np.arange(64 * 8075, dtype=np.float32).reshape(64, 8075)
    visible = np.ones(64, bool)
    commit = np.zeros(64, bool)
    commit[16:48] = True
    for seed in range(30):
        changed, seen, audit = occlude(features, visible, commit, seed, heavy_probability=1.0)
        assert audit["applied"] and audit["mode"] == "zero"
        rows = audit["rows"]
        if rows:
            np.testing.assert_array_equal(changed[rows, :6528], 0)
            np.testing.assert_array_equal(changed[rows, 6528:], features[rows, 6528:])
            assert not seen[rows].any()
        np.testing.assert_array_equal(commit, np.r_[np.zeros(16, bool), np.ones(32, bool), np.zeros(16, bool)])
        np.testing.assert_array_equal(seen[np.setdiff1d(np.arange(64), rows)], True)
        break
    changed, seen, audit = occlude(features, visible, commit, 0, enabled=False, heavy_probability=0.0)
    np.testing.assert_array_equal(changed, features)


def test_crop_keypoints_mirror_flips_x_and_swaps_pairs():
    points = np.array([[[100.0, 80.0, 0.9]] * 17], np.float32)
    boxes = np.array([[40.0, 20.0, 160.0, 200.0]], np.float32)
    xy, conf = crop_keypoints(points, boxes, mirror=False)
    mirrored, mconf = crop_keypoints(points, boxes, mirror=True)
    np.testing.assert_allclose(mirrored[..., 0], 1.0 - xy[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], 0], atol=1e-6)
    np.testing.assert_array_equal(mconf, conf[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]])

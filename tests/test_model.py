import numpy as np
import torch

from deep_osr.model import DeepOSRModel, StreamingStudent


def tiny_student(**kwargs):
    defaults = dict(width=32, num_layers=1, num_heads=2, ffn_dim=64, dropout=0.0)
    defaults.update(kwargs)
    return StreamingStudent(**defaults)


def make_batch():
    torch.manual_seed(3)
    features = torch.randn(2, 16, 8075)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 12:] = False
    commit = torch.zeros_like(valid)
    commit[:, 4:12] = True
    visible = torch.ones_like(valid)
    state = torch.randn(2, 32)
    reset = torch.tensor([False, True])
    gap = torch.tensor([3, 0])
    return features, valid, commit, visible, state, reset, gap


def test_forward_shapes_and_rotation_consistency():
    student = tiny_student().eval()
    features, valid, commit, visible, state, reset, gap = make_batch()
    with torch.inference_mode():
        out = student(features, valid, commit, visible, state, reset, gap)
    assert out["raw"].shape == (2, 16, 18)
    assert out["l0"].shape == (2, 16)
    assert out["R_pelvis_c"].shape == (2, 16, 3, 3)
    assert out["R_chest_c"].shape == (2, 16, 3, 3)
    assert out["Q"].shape == (2, 16, 3, 3)
    assert out["g_c"].shape == (2, 16, 3)
    assert out["v_gv"].shape == (2, 16, 3)
    assert out["visibility_logit"].shape == (2, 16)
    assert out["log_sigma"].shape == (2, 16, 4)
    assert out["facing_logits"].shape == (2, 16, 12)
    assert out["state_facing_logits"].shape == (2, 12)
    assert out["state_out"].shape == (2, 32)
    torch.testing.assert_close(
        torch.det(out["R_pelvis_c"]), torch.ones(2, 16), atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        out["R_chest_c"] @ out["Q"], out["R_pelvis_c"], atol=1e-5, rtol=1e-4
    )
    torch.testing.assert_close(
        out["g_c"].norm(dim=-1), torch.ones(2, 16), atol=1e-5, rtol=1e-4
    )


def test_fixed_h0_inference_matches_reset_forward():
    student = tiny_student().eval()
    with torch.no_grad():
        student.state_projection.weight.copy_(torch.randn_like(student.state_projection.weight) * 0.05)
        student.state_projection.bias.copy_(torch.randn_like(student.state_projection.bias) * 0.05)
    features = torch.randn(2, 16, 8075)
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[1, 12:] = False
    with torch.inference_mode():
        infer = student.infer_window(features, valid)
        full = student(
            features,
            valid,
            valid,
            valid,
            student.initial_state(2, features),
            torch.ones(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.long),
        )
    torch.testing.assert_close(infer["raw"], full["raw"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(infer["l0"], full["l0"], atol=1e-6, rtol=1e-6)
    raw_l0 = student.predict_fixed_h0_raw(features, valid)
    assert raw_l0.shape == (2, 16, 19)
    torch.testing.assert_close(raw_l0[..., :18], infer["raw"], atol=0, rtol=0)
    torch.testing.assert_close(raw_l0[..., 18], infer["l0"], atol=0, rtol=0)


def test_zero_state_projection_makes_outputs_independent_of_state():
    student = tiny_student().eval()
    with torch.no_grad():
        student.state_projection.weight.zero_()
        student.state_projection.bias.zero_()
    features, valid, commit, visible, _, _, _ = make_batch()
    with torch.inference_mode():
        a = student(features, valid, commit, visible, torch.zeros(2, 32), torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
        b = student(features, valid, commit, visible, torch.randn(2, 32) * 5, torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(a["raw"], b["raw"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a["l0"], b["l0"], atol=1e-6, rtol=1e-6)


def test_state_carries_evidence_and_retains_on_no_visible_commit():
    student = tiny_student().eval()
    features, valid, commit, visible, state, _, _ = make_batch()
    with torch.inference_mode():
        out = student(features, valid, commit, visible, state, torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
        assert not torch.allclose(out["state_out"][0], state[0])
        retained = student(
            features,
            valid,
            commit,
            torch.zeros_like(visible),
            state,
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2, dtype=torch.long),
        )
        torch.testing.assert_close(retained["state_out"], state, atol=0, rtol=0)
        gap_reset = student(
            features,
            valid,
            commit,
            torch.zeros_like(visible),
            state,
            torch.tensor([False, False]),
            torch.tensor([15, 16]),
        )
    torch.testing.assert_close(gap_reset["state_out"][0], state[0], atol=0, rtol=0)
    torch.testing.assert_close(gap_reset["state_out"][1], student.h0, atol=0, rtol=0)


def test_keypoint_head_shape_and_model_container():
    student = tiny_student()
    tokens = torch.randn(2, 16, 6528)
    assert student.predict_keypoints(tokens).shape == (2, 16, 17, 2)
    model = DeepOSRModel(student=student, person_encoder=None)
    assert set(model.state_dict().keys()) == {f"student.{key}" for key in student.state_dict()}
    assert model.person_encoder is None

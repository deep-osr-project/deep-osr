import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from deep_osr.axes import angles, project_axes
from deep_osr.data.augment import mirror_rotations, mirror_vectors


def front_pose(n):
    front = np.diag([1.0, -1.0, -1.0])
    return np.repeat(front[None], n, axis=0)


def test_front_pose_projects_to_zero_angles_and_scales_l0():
    n = 4
    rotation = front_pose(n)
    gravity = np.tile([0.0, -1.0, 0.0], (n, 1))
    l0 = np.array([0.0, 0.25, 0.5, -0.1], np.float32)
    result = project_axes(rotation, rotation, gravity, l0=l0, height_m=1.65)
    np.testing.assert_allclose(result["pitch"], 0.0, atol=1e-8)
    np.testing.assert_allclose(result["roll"], 0.0, atol=1e-8)
    np.testing.assert_allclose(result["twist"], 0.0, atol=1e-8)
    np.testing.assert_allclose(result["L0"], l0 * 1.65 * 100.0, atol=1e-6)
    assert result["heading_defined"].all()


def test_twist_sign_follows_relative_rotation():
    theta = np.radians(30.0)
    q = Rotation.from_euler("y", theta).as_matrix()
    pelvis = front_pose(1)
    chest = pelvis @ q.T
    result = project_axes(pelvis, chest, np.array([[0.0, -1.0, 0.0]]), l0=np.zeros(1))
    np.testing.assert_allclose(result["twist"], [30.0], atol=1e-6)


def test_mirror_preserves_pitch_and_flips_roll_twist():
    rng = np.random.default_rng(7)
    n = 40
    front = np.diag([1.0, -1.0, -1.0])
    pelvis = Rotation.from_rotvec(rng.normal(0, 0.25, (n, 3))).as_matrix() @ front
    relative = Rotation.from_rotvec(rng.normal(0, 0.2, (n, 3))).as_matrix()
    chest = pelvis @ relative.transpose(0, 2, 1)
    gravity = rng.normal(size=(n, 3))
    v = rng.normal(size=(n, 3))
    original = angles(
        {"R_pelvis_c": pelvis, "R_chest_c": chest, "g_c": gravity, "v_gv": v}, 1.65
    )
    mirrored = angles(
        {
            "R_pelvis_c": mirror_rotations(pelvis),
            "R_chest_c": mirror_rotations(chest),
            "g_c": mirror_vectors(gravity),
            "v_gv": mirror_vectors(v),
        },
        1.65,
    )
    np.testing.assert_allclose(mirrored["pitch"], original["pitch"], atol=1e-8)
    np.testing.assert_allclose(mirrored["roll"], -original["roll"], atol=1e-8)
    np.testing.assert_allclose(mirrored["twist"], -original["twist"], atol=1e-8)
    np.testing.assert_allclose(mirrored["L0"], original["L0"], atol=1e-8)


def test_projection_validates_shapes():
    with pytest.raises(ValueError):
        project_axes(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        project_axes(np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), np.zeros((2, 2)))

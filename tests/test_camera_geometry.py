"""Unit tests for all 11 COLMAP camera models and SO(3)/SE(3)/epipolar geometry on JAX CUDA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.geometry.camera import (
    CAMERA_MODEL_IDS,
    Camera,
    project_cam_points,
    unproject_pixels,
)
from pallax.geometry import (
    camera_center,
    essential_from_pose,
    fundamental_from_essential,
    normalize_points_2d,
    qvec_to_rotmat,
    qvec_to_rotmat_np,
    rodrigues_to_rotmat,
    rotation_angle_rad,
    rotmat_to_qvec,
    rotmat_to_qvec_np,
    rotmat_to_rodrigues,
    sampson_error_sq,
    se3_compose,
    se3_invert,
    se3_transform,
    symmetric_transfer_error_sq,
    triangulation_angle_rad,
)

jax.config.update("jax_enable_x64", True)

MODEL_TEST_PARAMS = {
    "SIMPLE_PINHOLE": [800.0, 320.0, 240.0],
    "PINHOLE": [810.0, 795.0, 322.0, 238.0],
    "SIMPLE_RADIAL": [800.0, 320.0, 240.0, -0.15],
    "RADIAL": [800.0, 320.0, 240.0, -0.18, 0.05],
    "OPENCV": [815.0, 805.0, 325.0, 242.0, -0.18, 0.06, 0.002, -0.0015],
    "OPENCV_FISHEYE": [420.0, 418.0, 320.0, 240.0, -0.04, 0.015, -0.004, 0.001],
    "FULL_OPENCV": [800.0, 795.0, 320.0, 240.0, -0.15, 0.04, 0.001, -0.001, -0.008, 0.02, -0.01, 0.003],
    "FOV": [600.0, 595.0, 320.0, 240.0, 0.85],
    "SIMPLE_RADIAL_FISHEYE": [420.0, 320.0, 240.0, -0.05],
    "RADIAL_FISHEYE": [420.0, 320.0, 240.0, -0.05, 0.012],
    "THIN_PRISM_FISHEYE": [420.0, 418.0, 320.0, 240.0, -0.04, 0.01, 0.001, -0.001, -0.003, 0.001, 0.0008, -0.0005],
    "RAD_TAN_THIN_PRISM_FISHEYE": [
        420.0, 418.0, 320.0, 240.0,
        -0.04, 0.012, -0.003, 0.001, -0.0003, 0.0001,
        0.001, -0.0008,
        0.0007, -0.0002, -0.0005, 0.0001,
    ],
}


@pytest.mark.parametrize("model", list(CAMERA_MODEL_IDS.keys()))
def test_camera_project_unproject_roundtrip_all_11_models(model: str):
    params = np.array(MODEL_TEST_PARAMS[model], dtype=np.float64)
    cam = Camera(camera_id=1, model=model, width=640, height=480, params=params)
    u = jnp.array(cam.to_unified())

    # Round-trip canonical params through unified representation
    cam_copy = Camera.from_default(1, 640, 480, model=model)
    cam_copy.update_from_unified(cam.to_unified())
    np.testing.assert_allclose(cam_copy.params, cam.params, atol=1e-14)

    rng = np.random.default_rng(0)
    # Include exact optical axis point (0, 0, z) to test r=0 stability & autodiff!
    pts_np = np.column_stack(
        [
            rng.uniform(-1.5, 1.5, size=150),
            rng.uniform(-1.1, 1.1, size=150),
            rng.uniform(2.5, 8.0, size=150),
        ]
    )
    pts_np[0] = np.array([0.0, 0.0, 4.0])
    pts_cam = jnp.array(pts_np)
    uv_gt = pts_cam[:, :2] / pts_cam[:, 2:3]
    px = project_cam_points(pts_cam, u)
    uv_rec = unproject_pixels(px, u)

    max_err = float(jnp.max(jnp.abs(uv_rec - uv_gt)))
    assert max_err < 1e-10, f"Model {model} undistortion error too high: {max_err}"

    # Verify jacfwd through project_cam_points wrt both 3D point and camera params is finite (including r=0)
    J_pt = jax.jacfwd(lambda x: project_cam_points(x, u))(pts_cam[0])
    J_cam = jax.jacfwd(lambda c: project_cam_points(pts_cam[1], c))(u)
    assert jnp.all(jnp.isfinite(J_pt)), f"Non-finite point Jacobian at r=0 for {model}"
    assert jnp.all(jnp.isfinite(J_cam)), f"Non-finite camera Jacobian for {model}"


def test_so3_conversions_and_zero_grad():
    rng = np.random.default_rng(1)
    rvecs = rng.normal(size=(20, 3))
    rvecs[0] = 0.0
    rvecs[1] = np.array([1e-9, -1e-9, 5e-10])
    rvecs[2] = np.array([np.pi - 1e-4, 0.0, 0.0])

    for rv in rvecs:
        rv_j = jnp.array(rv)
        R = rodrigues_to_rotmat(rv_j)
        np.testing.assert_allclose(np.asarray(R @ R.T), np.eye(3), atol=1e-12)
        assert abs(float(jnp.linalg.det(R)) - 1.0) < 1e-12

        q = rotmat_to_qvec(R)
        np.testing.assert_allclose(rotmat_to_qvec_np(np.asarray(R)), q, atol=1e-12)
        np.testing.assert_allclose(qvec_to_rotmat_np(np.asarray(q)), R, atol=1e-11)
        R_q = qvec_to_rotmat(q)
        np.testing.assert_allclose(np.asarray(R_q), np.asarray(R), atol=1e-11)

        rv_back = rotmat_to_rodrigues(R)
        R_back = rodrigues_to_rotmat(rv_back)
        np.testing.assert_allclose(np.asarray(R_back), np.asarray(R), atol=1e-11)

    x = jnp.array([1.2, -0.7, 2.3])
    J = jax.jacfwd(lambda w: rodrigues_to_rotmat(w) @ x)(jnp.zeros(3))
    assert jnp.all(jnp.isfinite(J))
    expected_J = jnp.array([[0.0, x[2], -x[1]], [-x[2], 0.0, x[0]], [x[1], -x[0], 0.0]])
    np.testing.assert_allclose(np.asarray(J), np.asarray(expected_J), atol=1e-12)


def test_epipolar_sampson_and_homography():
    rng = np.random.default_rng(2)
    K1 = jnp.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    K2 = jnp.array([[820.0, 0.0, 315.0], [0.0, 820.0, 245.0], [0.0, 0.0, 1.0]])
    R = rodrigues_to_rotmat(jnp.array([0.1, -0.25, 0.05]))
    t = jnp.array([0.8, -0.1, 0.2])

    X = jnp.array(
        np.column_stack(
            [
                rng.uniform(-2.0, 2.0, 100),
                rng.uniform(-1.5, 1.5, 100),
                rng.uniform(4.0, 10.0, 100),
            ]
        )
    )
    X2 = se3_transform(R, t, X)
    x1 = (X @ K1.T)[:, :2] / (X @ K1.T)[:, 2:3]
    x2 = (X2 @ K2.T)[:, :2] / (X2 @ K2.T)[:, 2:3]

    E = essential_from_pose(R, t)
    F = fundamental_from_essential(E, K1, K2)
    err = sampson_error_sq(F, x1, x2)
    assert float(jnp.max(err)) < 1e-18

    pts_norm, _T = normalize_points_2d(x1)
    assert float(jnp.linalg.norm(jnp.mean(pts_norm, axis=0))) < 1e-12
    mean_d = float(jnp.mean(jnp.linalg.norm(pts_norm, axis=-1)))
    assert abs(mean_d - np.sqrt(2.0)) < 1e-12

    n = jnp.array([0.0, 0.0, 1.0])
    d = 5.0
    X_plane = jnp.column_stack([X[:, :2], jnp.full((100,), d)])
    X_plane2 = se3_transform(R, t, X_plane)
    p1 = (X_plane @ K1.T)[:, :2] / (X_plane @ K1.T)[:, 2:3]
    p2 = (X_plane2 @ K2.T)[:, :2] / (X_plane2 @ K2.T)[:, 2:3]
    H = K2 @ (R + jnp.outer(t, n) / d) @ jnp.linalg.inv(K1)
    h_err = symmetric_transfer_error_sq(H, p1, p2)
    assert float(jnp.max(h_err)) < 1e-18


def test_se3_and_triangulation_angle():
    R1 = rodrigues_to_rotmat(jnp.array([0.2, -0.3, 0.1]))
    t1 = jnp.array([1.0, -0.5, 0.3])
    R1_inv, t1_inv = se3_invert(R1, t1)
    R_id, t_id = se3_compose(R1, t1, R1_inv, t1_inv)
    np.testing.assert_allclose(np.asarray(R_id), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.asarray(t_id), np.zeros(3), atol=1e-12)
    assert float(rotation_angle_rad(R1, R1)) < 1e-12

    C1 = jnp.array([0.0, 0.0, 0.0])
    C2 = jnp.array([1.0, 0.0, 0.0])
    pt = jnp.array([[0.5, 0.0, 0.5]])
    ang_deg = float(jnp.degrees(triangulation_angle_rad(pt, C1, C2))[0])
    assert abs(ang_deg - 90.0) < 1e-10
    C_check = camera_center(R1, t1)
    np.testing.assert_allclose(np.asarray(se3_transform(R1, t1, C_check)), np.zeros(3), atol=1e-12)


def test_triangulate_multi_pair_matches_two_view_all_families():
    from pallax.geometry.triangulation import (
        triangulate_and_filter_multi_pair_bucketed,
        triangulate_and_filter_two_view_bucketed,
    )

    rng = np.random.default_rng(42)
    pts_w = np.column_stack(
        [rng.uniform(-1.2, 1.2, 40), rng.uniform(-0.8, 0.8, 40), rng.uniform(3.5, 7.5, 40)]
    )

    for family_name, models in [
        ("brown_conrady", ["SIMPLE_RADIAL", "OPENCV", "PINHOLE"]),
        ("fisheye", ["OPENCV_FISHEYE", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"]),
    ]:
        cams = [
            Camera(i + 1, m, 640, 480, np.array(MODEL_TEST_PARAMS[m], dtype=np.float64)).to_unified()
            for i, m in enumerate(models)
        ]
        Rs = np.stack(
            [
                np.asarray(rodrigues_to_rotmat(jnp.array([0.0, 0.0, 0.0])), dtype=np.float64),
                np.asarray(rodrigues_to_rotmat(jnp.array([0.05, -0.18, 0.03])), dtype=np.float64),
                np.asarray(rodrigues_to_rotmat(jnp.array([-0.04, 0.14, -0.02])), dtype=np.float64),
            ],
            axis=0,
        )
        ts = np.array([[0.0, 0.0, 0.0], [-0.9, 0.1, 0.05], [0.85, -0.08, -0.04]], dtype=np.float64)
        cam_u = np.stack(cams, axis=0)

        pairs = [(0, 1), (1, 2), (0, 2)]
        i1_list, i2_list, p1_list, p2_list = [], [], [], []
        ref_pts, ref_val, ref_err, ref_ang = [], [], [], []
        for a, b in pairs:
            c1 = pts_w @ Rs[a].T + ts[a]
            c2 = pts_w @ Rs[b].T + ts[b]
            px1 = np.array(project_cam_points(jnp.asarray(c1), jnp.asarray(cam_u[a])), dtype=np.float64, copy=True)
            px2 = np.array(project_cam_points(jnp.asarray(c2), jnp.asarray(cam_u[b])), dtype=np.float64, copy=True)
            # Inject 1 outlier correspondence per pair
            px2[0] += np.array([25.0, -18.0])
            rp, rv, re, ra = triangulate_and_filter_two_view_bucketed(
                Rs[a], ts[a], cam_u[a], Rs[b], ts[b], cam_u[b], px1, px2,
                max_reproj_error=4.0, min_tri_angle_deg=1.5,
            )
            ref_pts.append(rp)
            ref_val.append(rv)
            ref_err.append(re)
            ref_ang.append(ra)
            i1_list.append(np.full(pts_w.shape[0], a, dtype=np.int32))
            i2_list.append(np.full(pts_w.shape[0], b, dtype=np.int32))
            p1_list.append(px1)
            p2_list.append(px2)

        mp_pts, mp_val, mp_err, mp_ang = triangulate_and_filter_multi_pair_bucketed(
            Rs, ts, cam_u,
            np.concatenate(i1_list), np.concatenate(i2_list),
            np.concatenate(p1_list), np.concatenate(p2_list),
            max_reproj_error=4.0, min_tri_angle_deg=1.5,
        )
        cat_val = np.concatenate(ref_val)
        np.testing.assert_array_equal(mp_val, cat_val)
        np.testing.assert_allclose(mp_pts[mp_val], np.concatenate(ref_pts)[cat_val], atol=1e-10)
        np.testing.assert_allclose(mp_err[mp_val], np.concatenate(ref_err)[cat_val], atol=1e-10)
        np.testing.assert_allclose(mp_ang[mp_val], np.concatenate(ref_ang)[cat_val], atol=1e-10)
        assert int(np.sum(mp_val)) >= 100, f"Too few valid points for {family_name}"

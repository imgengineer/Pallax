"""Tests for GPU two-view RANSAC, triangulation, and Lambda-Twist P3P on T4."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera, project_cam_points, unproject_pixels
from pallax.config import PnPConfig, TwoViewConfig
from pallax.geometry import rodrigues_to_rotmat, rotation_angle_rad, se3_transform
from pallax.geometry.pnp import estimate_absolute_pose, p3p_lambda_twist
from pallax.geometry.triangulation import triangulate_and_filter_two_view, triangulate_multiview_dlt
from pallax.geometry.two_view import estimate_two_view_geometry

jax.config.update("jax_enable_x64", True)


def test_two_view_essential_ransac_with_outliers():
    rng = np.random.default_rng(7)
    cam1 = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([720.0, 400.0, 300.0, -0.12]))
    cam2 = Camera(2, "SIMPLE_RADIAL", 800, 600, np.array([750.0, 405.0, 295.0, -0.08]))

    R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.08, -0.22, 0.05])))
    t_gt = np.array([1.0, -0.15, 0.25])
    t_gt_unit = t_gt / np.linalg.norm(t_gt)

    N_in = 220
    N_out = 100
    pts3d = np.column_stack(
        [
            rng.uniform(-2.5, 2.5, N_in),
            rng.uniform(-1.8, 1.8, N_in),
            rng.uniform(4.0, 9.0, N_in),
        ]
    )
    pts1 = np.array(project_cam_points(jnp.array(pts3d), jnp.array(cam1.to_unified())), copy=True)
    pts2_cam = np.array(se3_transform(jnp.array(R_gt), jnp.array(t_gt), jnp.array(pts3d)), copy=True)
    pts2 = np.array(project_cam_points(jnp.array(pts2_cam), jnp.array(cam2.to_unified())), copy=True)

    # Add 0.4 px Gaussian noise to inliers
    pts1 += rng.normal(0.0, 0.4, size=pts1.shape)
    pts2 += rng.normal(0.0, 0.4, size=pts2.shape)

    # Append 31% gross outliers
    out1 = np.column_stack([rng.uniform(0, 800, N_out), rng.uniform(0, 600, N_out)])
    out2 = np.column_stack([rng.uniform(0, 800, N_out), rng.uniform(0, 600, N_out)])
    all_p1 = np.vstack([pts1, out1])
    all_p2 = np.vstack([pts2, out2])
    matches = np.column_stack([np.arange(N_in + N_out), np.arange(N_in + N_out)]).astype(np.int32)

    tvg = estimate_two_view_geometry(
        all_p1,
        all_p2,
        matches,
        cam1,
        cam2,
        TwoViewConfig(num_ransac_iters=2048, max_epipolar_error=3.0),
    )
    assert tvg is not None
    assert tvg.config_type == "CALIBRATED"
    rot_err_deg = float(jnp.degrees(rotation_angle_rad(jnp.array(tvg.R), jnp.array(R_gt))))
    t_cos = np.clip(float(np.dot(tvg.t, t_gt_unit)), -1.0, 1.0)
    t_err_deg = float(np.degrees(np.arccos(t_cos)))
    print(f"\nTwo-view RANSAC: inliers={tvg.num_inliers}/{N_in}, R_err={rot_err_deg:.3f} deg, t_err={t_err_deg:.3f} deg, tri_ang={tvg.median_tri_angle_deg:.2f} deg")
    assert tvg.num_inliers >= int(0.9 * N_in)
    assert rot_err_deg < 0.5
    assert t_err_deg < 1.0


def test_p3p_lambda_twist_exact_and_ransac():
    rng = np.random.default_rng(11)
    cam = Camera(1, "OPENCV", 800, 600, np.array([760.0, 755.0, 402.0, 298.0, -0.15, 0.04, 0.001, -0.001]))
    R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([-0.18, 0.35, -0.12])))
    t_gt = np.array([-0.7, 0.4, 2.5])

    # 1. Exact 3-point minimal solver check
    X3 = np.array([[-1.2, 0.6, 3.0], [1.4, -0.8, 4.2], [0.2, 1.3, 5.1]], dtype=np.float64)
    P3 = (R_gt @ X3.T).T + t_gt
    B3 = P3 / np.linalg.norm(P3, axis=-1, keepdims=True)
    Rs, ts, valids = p3p_lambda_twist(jnp.array(B3), jnp.array(X3))
    assert bool(jnp.any(valids))
    min_r_err = min(
        float(jnp.degrees(rotation_angle_rad(Rs[k], jnp.array(R_gt))))
        for k in range(4)
        if bool(valids[k])
    )
    min_t_err = min(
        float(jnp.linalg.norm(ts[k] - jnp.array(t_gt)))
        for k in range(4)
        if bool(valids[k])
    )
    print(f"\nLambda-Twist exact 3pt: min_R_err={min_r_err:.2e} deg, min_t_err={min_t_err:.2e}")
    assert min_r_err < 1e-8
    assert min_t_err < 1e-8

    # 2. Full GPU P3P RANSAC + LM refinement with 40% outliers and pixel noise
    N_in = 150
    N_out = 100
    pts3d = np.column_stack(
        [
            rng.uniform(-2.5, 2.5, N_in),
            rng.uniform(-1.8, 1.8, N_in),
            rng.uniform(2.5, 7.5, N_in),
        ]
    )
    pts_cam = np.array(se3_transform(jnp.array(R_gt), jnp.array(t_gt), jnp.array(pts3d)), copy=True)
    pts2d = np.array(project_cam_points(jnp.array(pts_cam), jnp.array(cam.to_unified())), copy=True)
    pts2d += rng.normal(0.0, 0.5, size=pts2d.shape)

    out3d = rng.uniform(-5.0, 5.0, size=(N_out, 3))
    out2d = np.column_stack([rng.uniform(0, 800, N_out), rng.uniform(0, 600, N_out)])
    all_3d = np.vstack([pts3d, out3d])
    all_2d = np.vstack([pts2d, out2d])

    res = estimate_absolute_pose(
        all_2d,
        all_3d,
        cam,
        PnPConfig(num_ransac_iters=1024, max_reproj_error=4.0),
    )
    assert res is not None
    r_err = float(jnp.degrees(rotation_angle_rad(jnp.array(res.R), jnp.array(R_gt))))
    t_err = float(np.linalg.norm(res.t - t_gt))
    print(f"P3P-RANSAC+LM: inliers={res.num_inliers}/{N_in}, R_err={r_err:.4f} deg, t_err={t_err:.5f}, reproj={res.mean_reproj_error:.3f}px")
    assert res.num_inliers >= int(0.95 * N_in)
    assert r_err < 0.2
    assert t_err < 0.02


def test_triangulation_two_view_and_multiview():
    rng = np.random.default_rng(19)
    cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([750.0, 400.0, 300.0]))
    u_cam = jnp.array(cam.to_unified())

    Rs = [
        jnp.eye(3),
        rodrigues_to_rotmat(jnp.array([0.05, -0.25, 0.02])),
        rodrigues_to_rotmat(jnp.array([-0.04, 0.22, -0.03])),
    ]
    ts = [
        jnp.array([0.0, 0.0, 0.0]),
        jnp.array([1.2, 0.1, 0.2]),
        jnp.array([-1.1, -0.15, 0.15]),
    ]

    X_gt = jnp.array(
        np.column_stack(
            [
                rng.uniform(-1.5, 1.5, 50),
                rng.uniform(-1.0, 1.0, 50),
                rng.uniform(4.0, 8.0, 50),
            ]
        )
    )
    pxs = [project_cam_points(se3_transform(R, t, X_gt), u_cam) for R, t in zip(Rs, ts)]
    uvs = [unproject_pixels(px, u_cam) for px in pxs]

    X_rec, valid, mean_err, tri_deg = triangulate_and_filter_two_view(
        Rs[0], ts[0], u_cam, Rs[1], ts[1], u_cam, pxs[0], pxs[1], uvs[0], uvs[1]
    )
    assert int(jnp.sum(valid)) == 50
    assert float(jnp.max(jnp.linalg.norm(X_rec - X_gt, axis=-1))) < 1e-10
    assert float(jnp.max(mean_err)) < 1e-10
    assert float(jnp.min(tri_deg)) > 5.0

    # Multi-view DLT check on point 0 across 3 views
    Rs_stack = jnp.stack(Rs, axis=0)
    ts_stack = jnp.stack(ts, axis=0)
    uv_pt0 = jnp.stack([uvs[0][0], uvs[1][0], uvs[2][0]], axis=0)
    X0_mv = triangulate_multiview_dlt(Rs_stack, ts_stack, uv_pt0, jnp.ones(3))
    assert float(jnp.linalg.norm(X0_mv - X_gt[0])) < 1e-10


def test_pnp_and_sampson_lm_survive_near_singular_outliers():
    """FP32 normal equations in refine_pnp_lm & refine_relative_pose_sampson must not overflow on near-singular points."""
    from pallax.geometry.camera import intrinsics_matrix
    from pallax.geometry.pnp import refine_pnp_lm
    from pallax.geometry.two_view.solvers import refine_relative_pose_sampson

    rng = np.random.default_rng(123)
    cam = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([720.0, 400.0, 300.0, -0.08]))
    u_cam = jnp.asarray(cam.to_unified(), dtype=jnp.float64)
    K = intrinsics_matrix(u_cam)

    R_gt = rodrigues_to_rotmat(jnp.array([0.07, -0.18, 0.04], dtype=jnp.float64))
    t_gt = jnp.array([0.8, -0.12, 0.2], dtype=jnp.float64)
    t_gt_unit = t_gt / jnp.linalg.norm(t_gt)

    N = 64
    pts3d = np.column_stack(
        [rng.uniform(-2.0, 2.0, N), rng.uniform(-1.5, 1.5, N), rng.uniform(4.0, 8.0, N)]
    )
    # Corrupt first two observations to sit right on the camera center (z ~ 1e-9 -> huge FP32 Jacobian)
    C_gt = np.asarray(-R_gt.T @ t_gt)
    pts3d_bad = pts3d.copy()
    pts3d_bad[0] = C_gt + np.asarray(R_gt[2]) * 1e-9
    pts3d_bad[1] = C_gt - np.asarray(R_gt[2]) * 0.5

    pts2d = np.asarray(project_cam_points(se3_transform(R_gt, t_gt, jnp.asarray(pts3d)), u_cam))
    R_init = rodrigues_to_rotmat(jnp.array([0.04, -0.05, 0.03], dtype=jnp.float64)) @ R_gt
    t_init = t_gt + jnp.array([0.05, -0.04, 0.03], dtype=jnp.float64)
    inliers = jnp.ones((N,), dtype=bool)

    R_ref, t_ref = refine_pnp_lm(
        R_init,
        t_init,
        jnp.asarray(pts2d),
        jnp.asarray(pts3d_bad),
        u_cam,
        inliers,
        jnp.float64(2.0),
        is_brown_conrady=True,
    )
    assert bool(jnp.all(jnp.isfinite(R_ref)) and jnp.all(jnp.isfinite(t_ref)))
    assert float(jnp.degrees(rotation_angle_rad(R_ref, R_gt))) < 0.05
    assert float(jnp.linalg.norm(t_ref - t_gt)) < 1e-3

    # Sampson LM: inject near-epipole correspondences (denom_sq ~ 0) inside the inlier mask
    uv1 = pts3d[:, :2] / pts3d[:, 2:3]
    xc2 = np.asarray(se3_transform(R_gt, t_gt_unit, jnp.asarray(pts3d)))
    uv2 = xc2[:, :2] / xc2[:, 2:3]
    K_np = np.asarray(K)
    px1 = np.column_stack([uv1[:, 0] * K_np[0, 0] + K_np[0, 2], uv1[:, 1] * K_np[1, 1] + K_np[1, 2]])
    px2 = np.column_stack([uv2[:, 0] * K_np[0, 0] + K_np[0, 2], uv2[:, 1] * K_np[1, 1] + K_np[1, 2]])
    # Place index 0 right on the epipole (Fx1 = 0, F^T x2 = 0 => denom_sq = 0)
    e1_h = K_np @ np.asarray(-R_gt.T @ t_gt_unit)
    e2_h = K_np @ np.asarray(t_gt_unit)
    px1[0] = e1_h[:2] / e1_h[2]
    px2[0] = e2_h[:2] / e2_h[2]

    R_s, t_s, E_s = refine_relative_pose_sampson(
        R_init,
        t_gt_unit + jnp.array([0.04, -0.03, 0.02], dtype=jnp.float64),
        jnp.asarray(px1),
        jnp.asarray(px2),
        K,
        K,
        inliers,
        jnp.float64(2.0),
    )
    assert bool(jnp.all(jnp.isfinite(R_s)) and jnp.all(jnp.isfinite(t_s)) and jnp.all(jnp.isfinite(E_s)))
    assert float(jnp.degrees(rotation_angle_rad(R_s, R_gt))) < 0.1
    assert float(abs(jnp.dot(t_s, t_gt_unit))) > 0.999


def test_inv_sym_3x3_fp32_extreme_scales_and_singular():
    """Scale-normalized _inv_sym_3x3 must not overflow/underflow FP32 or emit NaN on singular/NaN inputs."""
    from pallax.geometry.triangulation import _inv_sym_3x3

    base = np.array([[4.0, 1.2, -0.5], [1.2, 3.5, 0.8], [-0.5, 0.8, 2.8]], dtype=np.float32)
    h_huge = base * np.float32(1e15)   # det ~ 3e46 > float32 max (3.4e38) without normalization
    h_tiny = base * np.float32(1e-12)  # det ~ 3e-35 < 1e-18 without normalization
    h_sing = np.ones((3, 3), dtype=np.float32)
    h_zero = np.zeros((3, 3), dtype=np.float32)
    h_nan = np.full((3, 3), np.nan, dtype=np.float32)

    H_batch = jnp.asarray(np.stack([h_huge, h_tiny, h_sing, h_zero, h_nan], axis=0), dtype=jnp.float32)
    H_inv = np.asarray(_inv_sym_3x3(H_batch))

    assert np.all(np.isfinite(H_inv)), "Found NaN/Inf in _inv_sym_3x3 output"
    np.testing.assert_allclose(H_inv[0] @ h_huge, np.eye(3, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(H_inv[1] @ h_tiny, np.eye(3, dtype=np.float32), atol=1e-5)
    np.testing.assert_array_equal(H_inv[2], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(H_inv[3], np.zeros((3, 3), dtype=np.float32))
    np.testing.assert_array_equal(H_inv[4], np.zeros((3, 3), dtype=np.float32))


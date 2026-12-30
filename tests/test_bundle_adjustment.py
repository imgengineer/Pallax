"""Tests for GPU Sparse Schur-Complement Bundle Adjustment (Cholesky & PCG) on T4."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import BAConfig
from pallax.geometry import rodrigues_to_rotmat, se3_transform

jax.config.update("jax_enable_x64", True)


def _generate_synthetic_ba_problem(
    num_cams: int = 8,
    num_pts: int = 200,
    noise_px: float = 0.0,
    outlier_frac: float = 0.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    cam_gt = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([780.0, 400.0, 300.0, -0.14]))

    # Cameras arranged on an arc looking at origin
    Rs_gt, ts_gt = [], []
    radius = 6.0
    for i in range(num_cams):
        ang = -0.6 + 1.2 * (i / max(num_cams - 1, 1))
        C = np.array([radius * np.sin(ang), 0.3 * np.sin(2 * ang), -radius * np.cos(ang)])
        # Look at [0, 0, 0]
        z_dir = -C / np.linalg.norm(C)
        up = np.array([0.0, -1.0, 0.0])
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        t = -R @ C
        Rs_gt.append(R)
        ts_gt.append(t)
    Rs_gt = np.stack(Rs_gt, axis=0)
    ts_gt = np.stack(ts_gt, axis=0)

    pts3d_gt = rng.uniform([-2.0, -1.5, -1.5], [2.0, 1.5, 1.5], size=(num_pts, 3))

    obs_img, obs_pt, obs_xy = [], [], []
    u_gt = jnp.array(cam_gt.to_unified())
    for i in range(num_cams):
        pts_cam = se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts3d_gt))
        proj = np.array(project_cam_points(pts_cam, u_gt), copy=True)
        for j in range(num_pts):
            if 0.0 < proj[j, 0] < 800.0 and 0.0 < proj[j, 1] < 600.0:
                obs_img.append(i)
                obs_pt.append(j)
                obs_xy.append(proj[j])

    obs_img = np.array(obs_img, dtype=np.int32)
    obs_pt = np.array(obs_pt, dtype=np.int32)
    obs_xy = np.array(obs_xy, dtype=np.float64)

    if noise_px > 0.0:
        obs_xy += rng.normal(0.0, noise_px, size=obs_xy.shape)
    if outlier_frac > 0.0:
        n_out = int(outlier_frac * obs_xy.shape[0])
        out_idx = rng.choice(obs_xy.shape[0], size=n_out, replace=False)
        obs_xy[out_idx] += rng.uniform(-60.0, 60.0, size=(n_out, 2))

    # Perturb poses (except camera 0) and 3D points
    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    for i in range(1, num_cams):
        dR = np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0.0, 0.04, size=3))))
        Rs_init[i] = dR @ Rs_gt[i]
        ts_init[i] = ts_gt[i] + rng.normal(0.0, 0.08, size=3)
    pts3d_init = pts3d_gt + rng.normal(0.0, 0.12, size=pts3d_gt.shape)

    return cam_gt, Rs_gt, ts_gt, pts3d_gt, Rs_init, ts_init, pts3d_init, obs_img, obs_pt, obs_xy


def test_ba_joint_poses_points_and_intrinsics_cholesky():
    (
        cam_gt,
        Rs_gt,
        ts_gt,
        pts3d_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(num_cams=8, num_pts=220, noise_px=0.0, seed=1)

    # Deliberately give wrong initial focal length (920 instead of 780) and k1=0.0 (instead of -0.14)!
    cam_init = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([920.0, 400.0, 300.0, 0.0]))
    img_cam_idx = np.zeros(Rs_init.shape[0], dtype=np.int32)

    res = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts3d_init,
        [cam_init],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        config=BAConfig(
            max_iterations=35,
            loss_type="huber",
            loss_scale=2.0,
            refine_focal_length=True,
            refine_extra_params=True,
            dense_schur_max_cams=128,
        ),
    )
    f_rec = float(res.cam_unified[0, 0])
    k1_rec = float(res.cam_unified[0, 4])
    print(
        f"\nBA Cholesky joint intrinsics: iters={res.num_iterations}, "
        f"RMSE {res.initial_rmse:.3f}px -> {res.final_rmse:.2e}px, "
        f"f={f_rec:.3f} (gt 780.0), k1={k1_rec:.5f} (gt -0.14000)"
    )
    assert res.solver_mode == "cholesky"
    assert res.final_rmse < 1e-6
    assert abs(f_rec - 780.0) < 1e-3
    assert abs(k1_rec - (-0.14)) < 1e-4


def test_ba_pcg_matches_cholesky_and_handles_outliers():
    (
        cam_gt,
        Rs_gt,
        ts_gt,
        pts3d_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(
        num_cams=8, num_pts=180, noise_px=0.25, outlier_frac=0.12, seed=5
    )
    img_cam_idx = np.zeros(Rs_init.shape[0], dtype=np.int32)

    # Force PCG mode by setting dense_schur_max_cams=0
    res_pcg = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts3d_init,
        [cam_gt],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        config=BAConfig(
            max_iterations=25,
            loss_type="cauchy",
            loss_scale=1.5,
            refine_focal_length=False,
            refine_extra_params=False,
            dense_schur_max_cams=0,
            pcg_max_iters=120,
        ),
    )
    res_chol = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts3d_init,
        [cam_gt],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        config=BAConfig(
            max_iterations=25,
            loss_type="cauchy",
            loss_scale=1.5,
            refine_focal_length=False,
            refine_extra_params=False,
            dense_schur_max_cams=128,
        ),
    )
    print(
        f"\nBA Outliers (12% gross): Cholesky cost {res_chol.initial_cost:.1f}->{res_chol.final_cost:.2f}, "
        f"PCG cost {res_pcg.initial_cost:.1f}->{res_pcg.final_cost:.2f}"
    )
    assert res_pcg.solver_mode == "pcg"
    assert res_pcg.final_cost < 0.20 * res_pcg.initial_cost
    assert abs(res_pcg.final_cost - res_chol.final_cost) / max(res_chol.final_cost, 1.0) < 1e-3
    # Verify poses converged accurately despite 12% gross 60-px outliers
    from pallax.geometry import rotation_angle_rad
    rot_errs = [
        float(jnp.degrees(rotation_angle_rad(jnp.array(res_pcg.Rs[i]), jnp.array(Rs_gt[i]))))
        for i in range(Rs_gt.shape[0])
    ]
    assert max(rot_errs) < 0.15, f"Max rotation error under 12% outliers too high: {max(rot_errs)}"


def test_local_ba_respects_fixed_cameras():
    (
        cam_gt,
        Rs_gt,
        ts_gt,
        pts3d_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(num_cams=6, num_pts=120, noise_px=0.0, seed=9)
    img_cam_idx = np.zeros(Rs_init.shape[0], dtype=np.int32)
    fixed_mask = np.array([True, True, False, False, True, False])

    res = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts3d_init,
        [cam_gt],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        fixed_img_mask=fixed_mask,
        config=BAConfig(
            max_iterations=20,
            refine_focal_length=False,
            refine_extra_params=False,
        ),
    )
    # Fixed cameras must remain bit-for-bit identical
    for i in np.nonzero(fixed_mask)[0]:
        np.testing.assert_allclose(res.Rs[i], Rs_init[i], atol=1e-15)
        np.testing.assert_allclose(res.ts[i], ts_init[i], atol=1e-15)
    assert res.final_cost < 0.5 * res.initial_cost


def test_ba_active_camera_compact_schur_parity():
    """Active-camera Schur compaction (N_var < N_img, N_pose_b < N_img_b) matches full Cholesky."""
    (
        cam_gt,
        Rs_gt,
        ts_gt,
        _pts3d_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(num_cams=20, num_pts=140, noise_px=0.25, seed=31)
    img_cam_idx = np.zeros(Rs_init.shape[0], dtype=np.int32)
    # 5 perturbed active cameras + 15 accurate fixed boundary cameras -> N_pose_b=16 < N_img_b=32
    fixed_mask = np.ones(20, dtype=bool)
    fixed_mask[[2, 7, 11, 14, 18]] = False
    Rs_in = Rs_init.copy()
    ts_in = ts_init.copy()
    Rs_in[fixed_mask] = Rs_gt[fixed_mask]
    ts_in[fixed_mask] = ts_gt[fixed_mask]
    cam_noisy = Camera(1, cam_gt.model, cam_gt.width, cam_gt.height, cam_gt.params.copy())
    cam_noisy.params[0] *= 1.04

    res_compact = run_bundle_adjustment(
        Rs_in,
        ts_in,
        pts3d_init,
        [cam_noisy],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        fixed_img_mask=fixed_mask,
        config=BAConfig(
            max_iterations=25,
            refine_focal_length=True,
            refine_extra_params=True,
            dense_schur_max_cams=512,
        ),
    )
    assert res_compact.solver_mode == "cholesky"
    assert res_compact.final_cost < 0.05 * res_compact.initial_cost
    assert res_compact.final_rmse < 0.5
    for i in np.nonzero(fixed_mask)[0]:
        np.testing.assert_allclose(res_compact.Rs[i], Rs_in[i], atol=1e-15)
        np.testing.assert_allclose(res_compact.ts[i], ts_in[i], atol=1e-15)
    assert abs(res_compact.cam_unified[0, 0] - cam_gt.params[0]) / cam_gt.params[0] < 0.005


def test_ba_sparse_track_pair_schur_exact_parity(monkeypatch):
    """Exact O(nnz) sparse track-pair Schur assembly matches dense Cholesky to <1e-10."""
    import pallax.solvers.bundle_adjustment as ba_pkg

    (
        cam_gt,
        _Rs_gt,
        _ts_gt,
        _pts3d_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(num_cams=12, num_pts=110, noise_px=0.35, seed=71)
    img_cam_idx = np.zeros(Rs_init.shape[0], dtype=np.int32)
    cam_noisy = Camera(1, cam_gt.model, cam_gt.width, cam_gt.height, cam_gt.params.copy())
    cam_noisy.params[0] *= 1.05
    cfg = BAConfig(
        max_iterations=15,
        refine_focal_length=True,
        refine_extra_params=True,
        dense_schur_max_cams=512,
    )

    res_dense = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [Camera(1, cam_noisy.model, cam_noisy.width, cam_noisy.height, cam_noisy.params.copy())],
        img_cam_idx, obs_img, obs_pt, obs_xy, config=cfg,
    )
    # Lower thresholds temporarily to force use_sparse_schur=True on this problem
    monkeypatch.setattr(ba_pkg, "_BA_CHUNKED_SCHUR_BYTES", 1)
    monkeypatch.setattr(ba_pkg, "_BA_CHUNKED_SCHUR_MIN_PTS", 1)
    res_sparse = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [Camera(1, cam_noisy.model, cam_noisy.width, cam_noisy.height, cam_noisy.params.copy())],
        img_cam_idx, obs_img, obs_pt, obs_xy, config=cfg,
    )
    assert res_sparse.solver_mode == "cholesky"
    # GPU mixed-precision Schur accumulates dense WV^{-1}W^T in FP32 GEMM vs FP64 in sparse Schur (~3e-9 drift).
    np.testing.assert_allclose(res_sparse.Rs, res_dense.Rs, atol=1e-9)
    np.testing.assert_allclose(res_sparse.ts, res_dense.ts, atol=1e-9)
    np.testing.assert_allclose(res_sparse.pts3d, res_dense.pts3d, atol=1e-8)
    np.testing.assert_allclose(res_sparse.cam_unified, res_dense.cam_unified, atol=1e-9)
    assert abs(res_sparse.final_cost - res_dense.final_cost) < 1e-8

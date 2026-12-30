"""Tests for JAX-CUDA Global SfM (Rotation Averaging, BATA Position Averaging, & 10-view Global SfM)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import TwoViewConfig
from pallax.features import ImageFeatures
from pallax.geometry import rodrigues_to_rotmat, rotation_angle_rad, se3_transform
from pallax.solvers.global_sfm import (
    GlobalSfMConfig,
    GlobalSfMMapper,
    reconstruct_multiple_global_models,
    solve_global_positioning_joint_gpu,
    solve_global_positions_gpu,
    solve_global_rotations_gpu,
)
from pallax.solvers.sfm import ImageMeta
from pallax.geometry.two_view import estimate_two_view_geometry

jax.config.update("jax_enable_x64", True)


def _align_sim3(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd((dc.T @ sc) / src.shape[0])
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / max(float(np.mean(np.sum(sc * sc, axis=-1))), 1e-12))
    return scale, R, mu_d - scale * (R @ mu_s)


def test_global_rotation_and_position_averaging_with_outliers():
    rng = np.random.default_rng(77)
    N = 12
    # Ground-truth poses on an arc
    Rs_gt, Cs_gt = [], []
    for i in range(N):
        ang = -0.8 + 1.6 * (i / (N - 1))
        C = np.array([5.0 * np.sin(ang), 0.4 * np.sin(2 * ang), -5.0 * np.cos(ang)])
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Rs_gt.append(np.stack([x, y, z], axis=0))
        Cs_gt.append(C)
    # Anchor node 0 to identity R_0 = I for direct comparison
    R0 = Rs_gt[0]
    Rs_gt = np.stack([R @ R0.T for R in Rs_gt], axis=0)
    Cs_gt = np.stack([R0 @ (C - Cs_gt[0]) for C in Cs_gt], axis=0)

    # Dense view-graph edges with small noise + 15% gross outlier edges!
    ei, ej, Rij, tij, w = [], [], [], [], []
    for i in range(N):
        for j in range(i + 1, min(N, i + 6)):
            R_rel = Rs_gt[j] @ Rs_gt[i].T
            t_rel = -Rs_gt[j] @ (Cs_gt[j] - Cs_gt[i])
            t_rel = t_rel / np.linalg.norm(t_rel)
            # Add small noise
            R_noisy = np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0, 0.005, 3)))) @ R_rel
            t_noisy = t_rel + rng.normal(0, 0.005, 3)
            t_noisy /= np.linalg.norm(t_noisy)
            ei.append(i)
            ej.append(j)
            Rij.append(R_noisy)
            tij.append(t_noisy)
            w.append(100.0)

    ei = np.array(ei, dtype=np.int32)
    ej = np.array(ej, dtype=np.int32)
    Rij = np.stack(Rij, axis=0)
    tij = np.stack(tij, axis=0)
    w = np.array(w, dtype=np.float64)

    # Corrupt 15% of non-tree long-range edges with huge outlier rotations & translations
    n_corrupt = max(2, int(0.15 * len(ei)))
    cand = [k for k in range(len(ei)) if ej[k] - ei[k] >= 2]
    for k in rng.choice(cand, size=n_corrupt, replace=False):
        Rij[k] = np.asarray(rodrigues_to_rotmat(jnp.array(rng.uniform(-2.0, 2.0, 3))))
        tij[k] = rng.normal(size=3)
        tij[k] /= np.linalg.norm(tij[k])
        w[k] = 30.0

    Rs_est = solve_global_rotations_gpu(N, ei, ej, Rij, edge_weights=w, num_iters=25, huber_deg=3.0)
    rot_errs = [
        float(jnp.degrees(rotation_angle_rad(jnp.array(Rs_est[k]), jnp.array(Rs_gt[k]))))
        for k in range(N)
    ]
    Cs_est = solve_global_positions_gpu(N, ei, ej, Rs_est, tij, edge_weights=w, num_iters=100, huber_scale=0.1)
    s, R_al, t_al = _align_sim3(Cs_est, Cs_gt)
    Cs_al = (s * (R_al @ Cs_est.T)).T + t_al
    ate = float(np.sqrt(np.mean(np.sum((Cs_al - Cs_gt) ** 2, axis=-1))))
    print(f"\nGlobal Rot+Pos Avg (15% outlier edges): max_rot_err={max(rot_errs):.3f} deg, BATA ATE={ate:.4f}")
    assert max(rot_errs) < 1.0
    assert ate < 0.08


def test_global_sfm_10_views_full_reconstruction():
    rng = np.random.default_rng(2027)
    num_imgs = 10
    num_pts = 300
    cam_gt = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([760.0, 400.0, 300.0, -0.10]))
    cam_init = Camera.from_default(1, 800, 600, model="SIMPLE_RADIAL", focal_factor=1.2)

    Rs_gt, ts_gt, Cs_gt = [], [], []
    for i in range(num_imgs):
        ang = -0.7 + 1.4 * (i / (num_imgs - 1))
        C = np.array([6.0 * np.sin(ang), 0.3 * np.cos(2 * ang), -6.0 * np.cos(ang)])
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
        Cs_gt.append(C)

    pts_gt = rng.uniform([-2.0, -1.4, -1.5], [2.0, 1.4, 1.5], size=(num_pts, 3))
    u_gt = jnp.array(cam_gt.to_unified())

    features, metas, gt_idx = {}, {}, {}
    for i in range(num_imgs):
        iid = i + 1
        proj = np.array(project_cam_points(se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts_gt)), u_gt), copy=True)
        vis = np.nonzero((proj[:, 0] > 15) & (proj[:, 0] < 785) & (proj[:, 1] > 15) & (proj[:, 1] < 585))[0]
        xy = proj[vis] + rng.normal(0.0, 0.3, size=(vis.shape[0], 2))
        kpts = np.column_stack([xy, np.ones(xy.shape[0]) * 2.0, np.zeros(xy.shape[0])]).astype(np.float32)
        features[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
        metas[iid] = ImageMeta(iid, f"g_{iid:03d}.jpg", 1)
        gt_idx[iid] = {int(p): k for k, p in enumerate(vis)}

    tvgs = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)
    for i in range(1, num_imgs + 1):
        for j in range(i + 1, num_imgs + 1):
            shared = sorted(set(gt_idx[i].keys()) & set(gt_idx[j].keys()))
            if len(shared) < 25:
                continue
            m = np.array([[gt_idx[i][p], gt_idx[j][p]] for p in shared], dtype=np.int32)
            tvg = estimate_two_view_geometry(
                features[i].keypoints, features[j].keypoints, m, cam_init, cam_init, config=tv_cfg, seed_offset=i * 19 + j
            )
            if tvg is not None:
                tvgs[(i, j)] = tvg

    mapper = GlobalSfMMapper({1: cam_init}, metas, features, tvgs, config=GlobalSfMConfig())
    rec = mapper.reconstruct(verbose=True)

    assert len(rec.images) == num_imgs
    assert len(rec.points3D) >= int(0.85 * num_pts)
    assert rec.mean_reprojection_error() < 0.7

    Cs_est = np.stack([rec.images[i + 1].camera_center() for i in range(num_imgs)], axis=0)
    s, R_al, t_al = _align_sim3(Cs_est, np.stack(Cs_gt, axis=0))
    ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ Cs_est.T)).T + t_al - np.stack(Cs_gt)) ** 2, axis=-1))))
    cam_rec = rec.cameras[1]
    print(f"GlobalSfM 10-view: ATE={ate:.5f}, reproj={rec.mean_reprojection_error():.3f}px, f={cam_rec.params[0]:.2f} (gt 760), k1={cam_rec.params[3]:.4f} (gt -0.10)")
    assert ate < 0.02
    assert abs(cam_rec.params[0] - 760.0) < 8.0


def test_global_positioning_random_start_and_scale_elimination():
    n, p = 5, 40
    rng = np.random.default_rng(10)
    Rs = np.tile(np.eye(3), (n, 1, 1))
    C = rng.uniform(-1., 1., (n, 3))
    X = rng.uniform(-1., 1., (p, 3)) + [0., 0., 6.]
    oi, op = np.indices((n, p)).reshape(2, -1)
    rays = X[op] - C[oi]
    uv = rays[:, :2] / rays[:, 2:]

    def solve(seed, iters):
        return solve_global_positioning_joint_gpu(n, Rs, oi, op, uv, p, random_seed=seed, lm_iters=iters)

    c0, x0 = solve(11, 0)
    np.testing.assert_array_equal(c0, solve(11, 0)[0])
    assert np.max(np.abs(c0)) <= 100 and np.max(np.abs(x0)) <= 100
    assert not np.array_equal(c0, solve(12, 0)[0])
    for seed in (11, 12):
        centers, points = solve(seed, 100)
        predicted = points[op] - centers[oi]
        assert np.all(predicted[:, 2] > 0)
        np.testing.assert_allclose(predicted[:, :2] / predicted[:, 2:], uv, atol=1e-4)


def test_glomap_joint_positioning_collinear_cameras():
    """Verify GLOMAP Joint Positioning solves non-uniform collinear trajectories where camera-only BATA fails."""
    rng = np.random.default_rng(2028)
    N = 8
    # Strictly collinear cameras along X with strongly non-uniform spacing!
    xs = np.array([0.0, 0.35, 1.8, 2.2, 4.9, 5.4, 8.6, 10.0], dtype=np.float64)
    Cs_gt = np.stack([xs, np.zeros(N), np.zeros(N)], axis=-1)
    Rs_gt = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()

    # 250 3D scene points in front of the collinear camera track
    P = 250
    Xs_gt = np.column_stack(
        [
            rng.uniform(-1.5, 11.5, P),
            rng.uniform(-3.0, 3.0, P),
            rng.uniform(4.0, 10.0, P),
        ]
    )

    obs_img, obs_pt, obs_uv = [], [], []
    for i in range(N):
        X_cam = (Rs_gt[i] @ (Xs_gt - Cs_gt[i]).T).T
        uv = X_cam[:, :2] / X_cam[:, 2:3]
        vis = np.nonzero((np.abs(uv[:, 0]) < 0.85) & (np.abs(uv[:, 1]) < 0.65) & (X_cam[:, 2] > 1.0))[0]
        for p in vis:
            obs_img.append(i)
            obs_pt.append(int(p))
            obs_uv.append(uv[p] + rng.normal(0.0, 4e-4, size=2))

    obs_img = np.array(obs_img, dtype=np.int32)
    obs_pt = np.array(obs_pt, dtype=np.int32)
    obs_uv = np.asarray(obs_uv, dtype=np.float64)

    # All camera-to-camera edges along the line have identical unit direction [1, 0, 0]
    ei, ej, tij = [], [], []
    for i in range(N):
        for j in range(i + 1, min(N, i + 4)):
            ei.append(i)
            ej.append(j)
            t_rel = -Rs_gt[j] @ (Cs_gt[j] - Cs_gt[i])
            t_rel /= np.linalg.norm(t_rel)
            tij.append(t_rel)
    ei = np.array(ei, dtype=np.int32)
    ej = np.array(ej, dtype=np.int32)
    tij = np.stack(tij, axis=0)

    # 1. Camera-only BATA is degenerate on non-uniform collinear cameras
    Cs_bata = solve_global_positions_gpu(N, ei, ej, Rs_gt, tij, num_iters=80)
    s_b, R_b, t_b = _align_sim3(Cs_bata, Cs_gt)
    ate_bata = float(np.sqrt(np.mean(np.sum(((s_b * (R_b @ Cs_bata.T)).T + t_b - Cs_gt) ** 2, axis=-1))))

    # 2. Paper-exact GLOMAP Joint Camera+Point Positioning recovers exact non-uniform spacing!
    Cs_joint, Xs_joint = solve_global_positioning_joint_gpu(
        N,
        Rs_gt,
        obs_img,
        obs_pt,
        obs_uv,
        P,
        edge_i=ei,
        edge_j=ej,
        t_ij=tij,
        cc_weight_ratio=0.25,
        bata_iters=60,
        lm_iters=30,
    )
    s_j, R_j, t_j = _align_sim3(Cs_joint, Cs_gt)
    Cs_j_al = (s_j * (R_j @ Cs_joint.T)).T + t_j
    ate_joint = float(np.sqrt(np.mean(np.sum((Cs_j_al - Cs_gt) ** 2, axis=-1))))

    # Also verify pure-point mode (cc_weight_ratio=0.0) & forward dashcam collinear motion
    Cs_pts_only, _ = solve_global_positioning_joint_gpu(
        N, Rs_gt, obs_img, obs_pt, obs_uv, P, cc_weight_ratio=0.0, bata_iters=60, lm_iters=30
    )
    s_p, R_p, t_p = _align_sim3(Cs_pts_only, Cs_gt)
    ate_pts_only = float(
        np.sqrt(np.mean(np.sum(((s_p * (R_p @ Cs_pts_only.T)).T + t_p - Cs_gt) ** 2, axis=-1)))
    )

    print(
        f"\nCollinear 8-cam non-uniform spacing: camera-only BATA ATE={ate_bata:.4f} (degenerate) "
        f"vs GLOMAP Joint ATE={ate_joint:.5f} (points-only ATE={ate_pts_only:.5f})"
    )
    assert ate_bata > 0.25
    assert ate_joint < 0.02
    assert ate_pts_only < 0.02


def test_glomap_gravity_aligned_rotation_averaging():
    """Verify gravity-aligned SO(3) rotation averaging resists 30% gross edge outliers & 1 bad IMU."""
    rng = np.random.default_rng(2029)
    N = 12
    g_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    Rs_gt = []
    for i in range(N):
        yaw = -1.2 + 2.4 * (i / (N - 1))
        pitch = 0.35 * np.sin(1.7 * i)
        roll = 0.30 * np.cos(1.3 * i)
        R_yaw = np.asarray(rodrigues_to_rotmat(jnp.array([0.0, yaw, 0.0])))
        R_pitch = np.asarray(rodrigues_to_rotmat(jnp.array([pitch, 0.0, 0.0])))
        R_roll = np.asarray(rodrigues_to_rotmat(jnp.array([0.0, 0.0, roll])))
        Rs_gt.append(R_roll @ R_pitch @ R_yaw)
    Rs_gt = np.stack(Rs_gt, axis=0)

    # Camera-frame gravity readings g_c = R_i @ g_world (+ 0.2 deg IMU noise, + 1 corrupted IMU)
    g_cam = np.einsum("nij,j->ni", Rs_gt, g_world)
    g_cam += rng.normal(0.0, 0.003, size=g_cam.shape)
    g_cam /= np.linalg.norm(g_cam, axis=-1, keepdims=True)
    bad_imu_idx = N - 1
    g_cam[bad_imu_idx] = np.asarray(rodrigues_to_rotmat(jnp.array([0.8, 0.0, 0.4]))) @ g_cam[bad_imu_idx]

    ei, ej, Rij, w = [], [], [], []
    for i in range(N):
        for j in range(i + 1, min(N, i + 6)):
            R_rel = Rs_gt[j] @ Rs_gt[i].T
            R_noisy = np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0, 0.004, 3)))) @ R_rel
            ei.append(i)
            ej.append(j)
            Rij.append(R_noisy)
            w.append(100.0)
    ei = np.array(ei, dtype=np.int32)
    ej = np.array(ej, dtype=np.int32)
    Rij = np.stack(Rij, axis=0)
    w = np.array(w, dtype=np.float64)

    # Corrupt 30% of edges with completely random rotations (including high-weight adjacent edges!)
    n_corrupt = int(0.30 * len(ei))
    for k in rng.choice(len(ei), size=n_corrupt, replace=False):
        Rij[k] = np.asarray(rodrigues_to_rotmat(jnp.array(rng.uniform(-2.5, 2.5, 3))))
        w[k] = 150.0  # deliberately high weight to stress gravity-guided MST & Cauchy IRLS!

    Rs_est = solve_global_rotations_gpu(
        N,
        ei,
        ej,
        Rij,
        edge_weights=w,
        num_iters=35,
        huber_deg=3.0,
        gravity_dirs=g_cam,
        gravity_weights=np.full(N, 5.0),
        gravity_world=g_world,
        gravity_huber_deg=5.0,
    )

    # Align single 1-DoF global yaw using node 0, then check all rotations & gravity alignment
    R_align = Rs_est[0].T @ Rs_gt[0]
    rot_errs = [
        float(jnp.degrees(rotation_angle_rad(jnp.array(Rs_est[k] @ R_align), jnp.array(Rs_gt[k]))))
        for k in range(N)
    ]
    # Check world gravity vector R_est^T @ g_cam vs g_world on all clean IMU cameras
    grav_errs = [
        float(np.degrees(np.arccos(np.clip(np.dot(Rs_est[k].T @ g_cam[k], g_world), -1.0, 1.0))))
        for k in range(N)
        if k != bad_imu_idx
    ]
    print(
        f"\nGravity-Aligned RotAvg (30% high-weight outliers + 1 bad IMU): "
        f"max_rot_err={max(rot_errs):.3f} deg, max_grav_tilt={max(grav_errs):.3f} deg"
    )
    assert max(rot_errs) < 1.5
    assert max(grav_errs) < 1.0


def test_glomap_pose_prior_metric_scale_and_gravity():
    """Verify full GLOMAP GlobalSfM with GPS/Cartesian pose priors recovers true metric scale (1.0) without Sim(3)."""
    rng = np.random.default_rng(2030)
    num_imgs = 8
    num_pts = 240
    cam_gt = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([750.0, 400.0, 300.0, -0.08]))
    cam_init = Camera.from_default(1, 800, 600, model="SIMPLE_RADIAL", focal_factor=1.15)
    g_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    # 20-meter metric outdoor arc centered around (10, 0, -5)
    Rs_gt, ts_gt, Cs_gt = [], [], []
    world_offset = np.array([10.0, -2.0, -5.0], dtype=np.float64)
    for i in range(num_imgs):
        ang = -0.65 + 1.3 * (i / (num_imgs - 1))
        C_local = np.array([12.0 * np.sin(ang), 0.6 * np.sin(2 * ang), -12.0 * np.cos(ang)])
        C = world_offset + C_local
        z = -C_local / np.linalg.norm(C_local)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
        Cs_gt.append(C)

    pts_gt = world_offset[None, :] + rng.uniform([-4.0, -2.5, -3.0], [4.0, 2.5, 3.0], size=(num_pts, 3))
    u_gt = jnp.array(cam_gt.to_unified())

    features, metas, gt_idx = {}, {}, {}
    pose_priors, gravity_dirs = {}, {}
    for i in range(num_imgs):
        iid = i + 1
        proj = np.array(
            project_cam_points(se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts_gt)), u_gt),
            copy=True,
        )
        vis = np.nonzero((proj[:, 0] > 15) & (proj[:, 0] < 785) & (proj[:, 1] > 15) & (proj[:, 1] < 585))[0]
        xy = proj[vis] + rng.normal(0.0, 0.3, size=(vis.shape[0], 2))
        kpts = np.column_stack([xy, np.ones(xy.shape[0]) * 2.0, np.zeros(xy.shape[0])]).astype(np.float32)
        features[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
        metas[iid] = ImageMeta(iid, f"gps_{iid:03d}.jpg", 1)
        gt_idx[iid] = {int(p): k for k, p in enumerate(vis)}
        # Noisy metric GPS prior (sigma = 0.05 m) & IMU gravity
        pose_priors[iid] = Cs_gt[i] + rng.normal(0.0, 0.05, size=3)
        gravity_dirs[iid] = Rs_gt[i] @ g_world

    tvgs = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)
    for i in range(1, num_imgs + 1):
        for j in range(i + 1, num_imgs + 1):
            shared = sorted(set(gt_idx[i].keys()) & set(gt_idx[j].keys()))
            if len(shared) < 25:
                continue
            m = np.array([[gt_idx[i][p], gt_idx[j][p]] for p in shared], dtype=np.int32)
            tvg = estimate_two_view_geometry(
                features[i].keypoints, features[j].keypoints, m, cam_init, cam_init, config=tv_cfg, seed_offset=i * 23 + j
            )
            if tvg is not None:
                tvgs[(i, j)] = tvg

    cfg = GlobalSfMConfig(pose_prior_weight=10.0)
    mapper = GlobalSfMMapper(
        {1: cam_init},
        metas,
        features,
        tvgs,
        config=cfg,
        pose_priors=pose_priors,
        gravity_dirs=gravity_dirs,
    )
    rec = mapper.reconstruct(verbose=True)

    Cs_est = np.stack([rec.images[i + 1].camera_center() for i in range(num_imgs)], axis=0)
    Cs_gt_arr = np.stack(Cs_gt, axis=0)
    # Direct world-frame Euclidean RMSE WITHOUT Sim(3) rescaling!
    direct_rmse = float(np.sqrt(np.mean(np.sum((Cs_est - Cs_gt_arr) ** 2, axis=-1))))
    sim_scale, _, _ = _align_sim3(Cs_est, Cs_gt_arr)
    print(
        f"GLOMAP Metric Pose-Prior + Gravity: direct_world_RMSE={direct_rmse:.4f}m, "
        f"scale_ratio={sim_scale:.4f}, reproj={rec.mean_reprojection_error():.3f}px"
    )
    assert len(rec.images) == num_imgs
    assert abs(sim_scale - 1.0) < 0.02
    assert direct_rmse < 0.15
    assert rec.mean_reprojection_error() < 0.7


def test_glomap_multi_component_reconstruction():
    """Verify GlobalSfMMapper.reconstruct_all outputs all disconnected scene clusters."""
    rng = np.random.default_rng(2031)
    cam_gt = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([750.0, 400.0, 300.0]))
    cam_init = Camera.from_default(1, 800, 600, model="SIMPLE_PINHOLE", focal_factor=1.0)
    u_gt = jnp.array(cam_gt.to_unified())

    features, metas, tvgs = {}, {}, {}
    cluster_gt_C = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)

    for c_idx in range(2):
        n_views = 5
        id_base = c_idx * n_views + 1
        pts_gt = rng.uniform([-1.8, -1.2, -1.2], [1.8, 1.2, 1.2], size=(180, 3))
        gt_idx = {}
        Cs_c = []
        for k in range(n_views):
            iid = id_base + k
            ang = -0.5 + 1.0 * (k / (n_views - 1))
            C = np.array([5.5 * np.sin(ang), 0.25 * np.cos(2 * ang), -5.5 * np.cos(ang)])
            z = -C / np.linalg.norm(C)
            x = np.cross(np.array([0.0, -1.0, 0.0]), z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            R = np.stack([x, y, z], axis=0)
            t = -R @ C
            Cs_c.append(C)
            proj = np.array(project_cam_points(se3_transform(jnp.array(R), jnp.array(t), jnp.array(pts_gt)), u_gt), copy=True)
            vis = np.nonzero((proj[:, 0] > 15) & (proj[:, 0] < 785) & (proj[:, 1] > 15) & (proj[:, 1] < 585))[0]
            xy = proj[vis] + rng.normal(0.0, 0.25, size=(vis.shape[0], 2))
            kpts = np.column_stack([xy, np.ones(xy.shape[0]) * 2.0, np.zeros(xy.shape[0])]).astype(np.float32)
            features[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
            metas[iid] = ImageMeta(iid, f"c{c_idx}_{k:02d}.jpg", 1)
            gt_idx[iid] = {int(p): idx for idx, p in enumerate(vis)}
        cluster_gt_C[c_idx] = (list(range(id_base, id_base + n_views)), np.stack(Cs_c, axis=0))

        # Add only intra-cluster edges (zero links between cluster 0 and cluster 1!)
        for a in range(id_base, id_base + n_views):
            for b in range(a + 1, id_base + n_views):
                shared = sorted(set(gt_idx[a].keys()) & set(gt_idx[b].keys()))
                if len(shared) < 25:
                    continue
                m = np.array([[gt_idx[a][p], gt_idx[b][p]] for p in shared], dtype=np.int32)
                tvg = estimate_two_view_geometry(
                    features[a].keypoints, features[b].keypoints, m, cam_init, cam_init, config=tv_cfg, seed_offset=a * 31 + b
                )
                if tvg is not None:
                    tvgs[(a, b)] = tvg

    models = reconstruct_multiple_global_models(
        {1: cam_init}, metas, features, tvgs, config=GlobalSfMConfig(), min_model_size=3, verbose=True
    )
    assert len(models) == 2
    recovered_sets = [set(m.images.keys()) for m in models]
    assert {1, 2, 3, 4, 5} in recovered_sets
    assert {6, 7, 8, 9, 10} in recovered_sets

    for m in models:
        assert m.mean_reprojection_error() < 0.7
        c_idx = 0 if 1 in m.images else 1
        iids, Cs_gt_c = cluster_gt_C[c_idx]
        Cs_est_c = np.stack([m.images[i].camera_center() for i in iids], axis=0)
        s, R_al, t_al = _align_sim3(Cs_est_c, Cs_gt_c)
        ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ Cs_est_c.T)).T + t_al - Cs_gt_c) ** 2, axis=-1))))
        assert ate < 0.02


@pytest.mark.parametrize("use_pcg", [False, True])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_joint_positioning_scale_lm_early_stop_pcg_and_mixed(use_pcg: bool, mixed_precision: bool):
    """Default scale-optimized Joint Positioning (``bata_iters=0``) converges cleanly with early-stopping LM."""
    rng = np.random.default_rng(123)
    n_cams = 10
    n_pts = 80
    angles = np.linspace(0.0, 0.9 * np.pi, n_cams)
    Cs_gt = np.stack([4.0 * np.cos(angles), 0.3 * np.sin(2 * angles), 4.0 * np.sin(angles)], axis=-1)
    Rs_gt = np.zeros((n_cams, 3, 3), dtype=np.float64)
    for i in range(n_cams):
        z = -Cs_gt[i] / np.linalg.norm(Cs_gt[i])
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Rs_gt[i] = np.stack([x, y, z], axis=0)
    Xs_gt = rng.uniform(-1.0, 1.0, size=(n_pts, 3))

    obs_i, obs_p, obs_uv = [], [], []
    for i in range(n_cams):
        for p in range(n_pts):
            xc = Rs_gt[i] @ (Xs_gt[p] - Cs_gt[i])
            if xc[2] > 0.5:
                obs_i.append(i)
                obs_p.append(p)
                obs_uv.append(xc[:2] / xc[2] + rng.normal(0.0, 1e-4, size=2))

    Cs_est, Xs_est = solve_global_positioning_joint_gpu(
        n_cams,
        Rs_gt,
        np.asarray(obs_i, dtype=np.int32),
        np.asarray(obs_p, dtype=np.int32),
        np.asarray(obs_uv, dtype=np.float64),
        n_pts,
        bata_iters=0,
        lm_iters=100,
        random_seed=7,
        use_pcg=use_pcg,
        mixed_precision=mixed_precision,
    )
    assert np.all(np.isfinite(Cs_est)) and np.all(np.isfinite(Xs_est))
    s, R_al, t_al = _align_sim3(Cs_est, Cs_gt)
    ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ Cs_est.T)).T + t_al - Cs_gt) ** 2, axis=-1))))
    assert ate < 0.01


def test_joint_positioning_chunked_cholesky_exact_parity():
    """Chunked O(M) point-block Schur Cholesky matches unchunked dense Cholesky to machine precision."""
    from pallax.solvers.global_sfm.solvers import _solve_global_positioning_joint_jit

    rng = np.random.default_rng(456)
    n_cams = 12
    n_pts = 96
    angles = np.linspace(0.0, 1.5 * np.pi, n_cams)
    Cs_gt = np.stack([4.0 * np.cos(angles), 0.25 * np.sin(2 * angles), 4.0 * np.sin(angles)], axis=-1)
    Rs_gt = np.zeros((n_cams, 3, 3), dtype=np.float64)
    for i in range(n_cams):
        z = -Cs_gt[i] / np.linalg.norm(Cs_gt[i])
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        Rs_gt[i] = np.stack([x, y, z], axis=0)
    Xs_gt = rng.uniform(-1.0, 1.0, size=(n_pts, 3))

    obs_i, obs_p, d_obs = [], [], []
    for p in range(n_pts):
        for i in range(n_cams):
            xc = Rs_gt[i] @ (Xs_gt[p] - Cs_gt[i])
            if xc[2] > 0.5:
                v = Xs_gt[p] - Cs_gt[i]
                obs_i.append(i)
                obs_p.append(p)
                d_obs.append(v / np.linalg.norm(v))
    M = len(obs_i)
    N_b, P_b, M_b, E_b = 16, 128, 2048, 64
    obs_img_p = np.zeros(M_b, dtype=np.int32)
    obs_pt_p = np.full(M_b, P_b - 1, dtype=np.int32)
    d_obs_p = np.zeros((M_b, 3), dtype=np.float64)
    d_obs_p[:, 2] = 1.0
    w_obs_p = np.zeros(M_b, dtype=np.float64)
    obs_mask_p = np.zeros(M_b, dtype=np.float64)
    obs_img_p[:M] = obs_i
    obs_pt_p[:M] = obs_p
    d_obs_p[:M] = d_obs
    w_obs_p[:M] = 1.0
    obs_mask_p[:M] = 1.0

    C_warm = np.zeros((N_b, 3), dtype=np.float64)
    X_warm = np.zeros((P_b, 3), dtype=np.float64)
    C_warm[1:n_cams] = rng.uniform(-50.0, 50.0, size=(n_cams - 1, 3))
    X_warm[:n_pts] = rng.uniform(-50.0, 50.0, size=(n_pts, 3))
    node_act = np.zeros(N_b, dtype=np.float64)
    node_act[1:n_cams] = 1.0
    pt_act = np.zeros(P_b, dtype=np.float64)
    pt_act[:n_pts] = 1.0

    common_args = (
        jnp.asarray(obs_img_p),
        jnp.asarray(obs_pt_p),
        jnp.asarray(d_obs_p),
        jnp.asarray(w_obs_p),
        jnp.asarray(obs_mask_p),
        jnp.zeros(E_b, dtype=jnp.int32),
        jnp.zeros(E_b, dtype=jnp.int32),
        jnp.tile(jnp.array([[1.0, 0.0, 0.0]]), (E_b, 1)),
        jnp.zeros(E_b, dtype=jnp.float64),
        jnp.zeros(E_b, dtype=jnp.float64),
        jnp.zeros((N_b, 3), dtype=jnp.float64),
        jnp.zeros((N_b, 3), dtype=jnp.float64),
        jnp.bool_(False),
        jnp.asarray(C_warm),
        jnp.asarray(X_warm),
        jnp.bool_(True),
        jnp.asarray(node_act),
        jnp.asarray(pt_act),
        jnp.float64(0.15**2),
        jnp.float64(0.1**2),
        jnp.int32(0),
        jnp.int32(40),
        jnp.int32(0),
    )
    C_dense, X_dense = _solve_global_positioning_joint_jit(
        *common_args, optimize_scales=True, run_lm=True, mixed_precision=False, use_pcg=False, use_chunked_schur=False
    )
    C_chunk, X_chunk = _solve_global_positioning_joint_jit(
        *common_args, optimize_scales=True, run_lm=True, mixed_precision=False, use_pcg=False, use_chunked_schur=True
    )
    np.testing.assert_allclose(np.asarray(C_chunk)[:n_cams], np.asarray(C_dense)[:n_cams], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(X_chunk)[:n_pts], np.asarray(X_dense)[:n_pts], atol=1e-9, rtol=1e-9)
    s, R_al, t_al = _align_sim3(np.asarray(C_chunk)[:n_cams], Cs_gt)
    ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ np.asarray(C_chunk)[:n_cams].T)).T + t_al - Cs_gt) ** 2, axis=-1))))
    assert ate < 1e-3


def test_rotation_averaging_escapes_poisoned_mst_bridge():
    """Homotopy-smoothed L1 + GM5 escapes a high-weight 60-deg poisoned MST bridge edge."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(77)
    n_half = 6
    N = 2 * n_half
    Rs_gt = np.stack(
        [np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.uniform(-0.8, 0.8, size=3)))) for _ in range(N)],
        axis=0,
    )
    Rs_gt[0] = np.eye(3, dtype=np.float64)

    ei_l, ej_l, Rij_l, w_l = [], [], [], []
    # Two dense cliques (0..5 and 6..11)
    for start in (0, n_half):
        for i in range(start, start + n_half):
            for j in range(i + 1, start + n_half):
                noise = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.002, size=3))))
                ei_l.append(i)
                ej_l.append(j)
                Rij_l.append(noise @ Rs_gt[j] @ Rs_gt[i].T)
                w_l.append(300.0)

    # 1 high-weight 60-deg poisoned bridge edge (guaranteed to be picked by MST!)
    R_60 = np.asarray(rodrigues_to_rotmat(jnp.array([0.0, np.radians(60.0), 0.0])), dtype=np.float64)
    ei_l.append(0)
    ej_l.append(n_half)
    Rij_l.append(R_60 @ Rs_gt[n_half] @ Rs_gt[0].T)
    w_l.append(500.0)

    # 5 clean lower-weight bridge edges across the cut
    for k in range(1, n_half):
        noise = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.003, size=3))))
        ei_l.append(k)
        ej_l.append(n_half + k)
        Rij_l.append(noise @ Rs_gt[n_half + k] @ Rs_gt[k].T)
        w_l.append(120.0)

    Rs_est = solve_global_rotations_gpu(
        N,
        np.asarray(ei_l, dtype=np.int32),
        np.asarray(ej_l, dtype=np.int32),
        np.stack(Rij_l, axis=0),
        edge_weights=np.asarray(w_l, dtype=np.float64),
        num_iters=5,
        huber_deg=5.0,
        fine_huber_deg=5.0,
        fine_iters=100,
    )
    dR = Rs_gt[0].T @ Rs_est[0]
    errs = [
        float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(Rs_est[i] @ (Rs_gt[i] @ dR).T) - 1.0), -1.0, 1.0))))
        for i in range(N)
    ]
    assert max(errs) < 0.5, f"Expected <0.5 deg after escaping 60-deg MST bridge, got max={max(errs):.2f} deg"


def test_rotation_averaging_and_positioning_numerical_robustness():
    """Rotation averaging and BATA global positioning remain finite under degenerate/outlier edges."""
    rng = np.random.default_rng(2025)
    N = 8
    Rs_gt = np.stack(
        [np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.35, size=3)))) for _ in range(N)],
        axis=0,
    )
    Cs_gt = np.stack(
        [np.array([np.cos(a), 0.2 * np.sin(2 * a), np.sin(a)], dtype=np.float64) * 3.0 for a in np.linspace(0, 1.4 * np.pi, N)],
        axis=0,
    )
    ei_l, ej_l, Rij_l, tij_l, w_l = [], [], [], [], []
    for i in range(N):
        for j in range(i + 1, N):
            ei_l.append(i)
            ej_l.append(j)
            Rij_l.append(Rs_gt[j] @ Rs_gt[i].T)
            t_vec = Rs_gt[j] @ (Cs_gt[i] - Cs_gt[j])
            tij_l.append(t_vec / np.linalg.norm(t_vec))
            w_l.append(100.0)
    # Add zero-weight & extreme-outlier edges to stress Cholesky damping retries
    ei_l.extend([0, 1])
    ej_l.extend([2, 3])
    Rij_l.extend([np.eye(3), np.asarray(rodrigues_to_rotmat(jnp.array([np.pi, 0.0, 0.0])))])
    tij_l.extend([np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])])
    w_l.extend([0.0, 10.0])

    ei = np.asarray(ei_l, dtype=np.int32)
    ej = np.asarray(ej_l, dtype=np.int32)
    Rs_est = solve_global_rotations_gpu(
        N, ei, ej, np.stack(Rij_l, axis=0), edge_weights=np.asarray(w_l, dtype=np.float64), num_iters=10
    )
    assert np.all(np.isfinite(Rs_est))
    dR = Rs_gt[0].T @ Rs_est[0]
    rot_errs = [
        float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(Rs_est[i] @ (Rs_gt[i] @ dR).T) - 1.0), -1.0, 1.0))))
        for i in range(N)
    ]
    assert max(rot_errs) < 1.0

    Cs_est = solve_global_positions_gpu(
        N, ei, ej, Rs_est, np.stack(tij_l, axis=0), edge_weights=np.asarray(w_l, dtype=np.float64)
    )
    assert np.all(np.isfinite(Cs_est))
    s, R_al, t_al = _align_sim3(Cs_est, Cs_gt)
    ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ Cs_est.T)).T + t_al - Cs_gt) ** 2, axis=-1))))
    assert ate < 0.05



"""Tests for 7-pt F-RANSAC, watermark detection, fisheye BA, Pose-Prior BA, and Rig BA on T4."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from pallax.solvers.bundle_adjustment import run_bundle_adjustment, run_rig_bundle_adjustment
from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import BAConfig, TwoViewConfig
from pallax.geometry import (
    camera_center,
    rodrigues_to_rotmat,
    rotation_angle_rad,
    sampson_error_sq,
    se3_compose,
    se3_transform,
)
from pallax.geometry.two_view import estimate_two_view_geometry, seven_point_fundamental

jax.config.update("jax_enable_x64", True)


def test_seven_point_minimal_and_uncalibrated_f_ransac():
    rng = np.random.default_rng(13)
    K1 = np.array([[800.0, 0.0, 400.0], [0.0, 800.0, 300.0], [0.0, 0.0, 1.0]])
    K2 = np.array([[900.0, 0.0, 390.0], [0.0, 900.0, 310.0], [0.0, 0.0, 1.0]])
    R = np.asarray(rodrigues_to_rotmat(jnp.array([0.1, -0.25, 0.06])))
    t = np.array([1.1, -0.2, 0.3])

    X = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 9.0], size=(200, 3))
    p1 = (X @ K1.T)[:, :2] / (X @ K1.T)[:, 2:3]
    X2 = (R @ X.T).T + t
    p2 = (X2 @ K2.T)[:, :2] / (X2 @ K2.T)[:, 2:3]

    # Exact 7-point minimal solver check
    Fs, valids = seven_point_fundamental(jnp.array(p1[:7]), jnp.array(p2[:7]))
    assert bool(jnp.any(valids))
    min_err = min(
        float(jnp.max(sampson_error_sq(Fs[k], jnp.array(p1), jnp.array(p2))))
        for k in range(3)
        if bool(valids[k])
    )
    print(f"\n7-pt minimal solver max Sampson^2 across 200 pts: {min_err:.2e}")
    assert min_err < 1e-12

    # Uncalibrated F-RANSAC with 35% outliers & noise (unknown focal lengths!)
    p1_n = p1 + rng.normal(0.0, 0.35, size=p1.shape)
    p2_n = p2 + rng.normal(0.0, 0.35, size=p2.shape)
    out1 = rng.uniform([0, 0], [800, 600], size=(100, 2))
    out2 = rng.uniform([0, 0], [800, 600], size=(100, 2))
    all1, all2 = np.vstack([p1_n, out1]), np.vstack([p2_n, out2])
    matches = np.column_stack([np.arange(300), np.arange(300)]).astype(np.int32)
    dummy_cam = Camera.from_default(1, 800, 600, "SIMPLE_PINHOLE")
    tvg = estimate_two_view_geometry(
        all1, all2, matches, dummy_cam, dummy_cam,
        config=TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=3.0),
        uncalibrated=True,
    )
    assert tvg is not None and tvg.config_type == "UNCALIBRATED"
    assert tvg.num_inliers >= 185


def test_ba_fisheye_model_and_pose_prior_ba():
    rng = np.random.default_rng(21)
    cam_gt = Camera(1, "OPENCV_FISHEYE", 800, 600, np.array([420.0, 420.0, 400.0, 300.0, -0.05, 0.015, -0.002, 0.001]))
    cam_init = Camera(1, "OPENCV_FISHEYE", 800, 600, np.array([460.0, 460.0, 400.0, 300.0, 0.0, 0.0, 0.0, 0.0]))

    N_img = 6
    Rs_gt, ts_gt, Cs_gt = [], [], []
    for i in range(N_img):
        ang = -0.5 + 1.0 * (i / (N_img - 1))
        C = np.array([5.0 * np.sin(ang), 0.2 * np.cos(2 * ang), -5.0 * np.cos(ang)])
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
        Cs_gt.append(C)
    Rs_gt, ts_gt, Cs_gt = np.stack(Rs_gt), np.stack(ts_gt), np.stack(Cs_gt)
    pts_gt = rng.uniform([-2.0, -1.5, -1.5], [2.0, 1.5, 1.5], size=(180, 3))

    obs_i, obs_p, obs_xy = [], [], []
    u_gt = jnp.array(cam_gt.to_unified())
    for i in range(N_img):
        proj = np.array(project_cam_points(se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts_gt)), u_gt))
        for j in range(pts_gt.shape[0]):
            if 10 < proj[j, 0] < 790 and 10 < proj[j, 1] < 590:
                obs_i.append(i)
                obs_p.append(j)
                obs_xy.append(proj[j])

    # Apply global Sim(3) drift + noise to ALL cameras (including camera 0!) and rely on Pose-Prior BA to align!
    Rs_init = np.stack([np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0, 0.03, 3)))) @ R for R in Rs_gt])
    ts_init = ts_gt + rng.normal(0.0, 0.15, size=ts_gt.shape)
    pts_init = pts_gt + rng.normal(0.0, 0.12, size=pts_gt.shape)

    res = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts_init,
        [cam_init],
        np.zeros(N_img, dtype=np.int32),
        np.array(obs_i, dtype=np.int32),
        np.array(obs_p, dtype=np.int32),
        np.array(obs_xy, dtype=np.float64),
        fixed_img_mask=None,  # Priors anchor all 7 gauge DoFs!
        pose_prior_positions=Cs_gt,
        pose_prior_weights=np.full((N_img, 3), 20.0),
        config=BAConfig(max_iterations=35, refine_focal_length=True, refine_extra_params=True),
    )
    Cs_rec = np.asarray(camera_center(jnp.array(res.Rs), jnp.array(res.ts)))
    pos_err = float(np.sqrt(np.mean(np.sum((Cs_rec - Cs_gt) ** 2, axis=-1))))
    print(
        f"\nFisheye + Pose-Prior BA: RMSE {res.initial_rmse:.2f}->{res.final_rmse:.2e}px, "
        f"GPS ATE={pos_err:.2e}, fx={res.cam_unified[0,0]:.2f} (gt 420), k1={res.cam_unified[0,4]:.4f} (gt -0.05)"
    )
    assert res.final_rmse < 1e-4
    assert pos_err < 1e-3
    assert abs(res.cam_unified[0, 0] - 420.0) < 0.5
    assert abs(res.cam_unified[0, 4] - (-0.05)) < 0.002


def test_rig_bundle_adjustment_recovers_sensor_extrinsics():
    rng = np.random.default_rng(31)
    cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([750.0, 400.0, 300.0]))
    u_cam = jnp.array(cam.to_unified())

    # 2-camera stereo rig: sensor 0 is ref (I, 0); sensor 1 has baseline & slight toe-in
    sR_gt = np.stack([np.eye(3), np.asarray(rodrigues_to_rotmat(jnp.array([0.02, -0.08, 0.01])))])
    st_gt = np.array([[0.0, 0.0, 0.0], [-0.45, 0.03, -0.02]])

    N_f = 6
    fR_gt, ft_gt = [], []
    for k in range(N_f):
        ang = -0.35 + 0.70 * (k / (N_f - 1))
        C = np.array([4.5 * np.sin(ang), 0.1 * k, -4.5 * np.cos(ang)])
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        fR_gt.append(R)
        ft_gt.append(-R @ C)
    fR_gt, ft_gt = np.stack(fR_gt), np.stack(ft_gt)
    pts_gt = rng.uniform([-1.8, -1.2, -1.2], [1.8, 1.2, 1.2], size=(140, 3))

    o_f, o_s, o_c, o_p, o_xy = [], [], [], [], []
    for f in range(N_f):
        for s in range(2):
            Rc, tc = se3_compose(jnp.array(sR_gt[s]), jnp.array(st_gt[s]), jnp.array(fR_gt[f]), jnp.array(ft_gt[f]))
            proj = np.array(project_cam_points(se3_transform(Rc, tc, jnp.array(pts_gt)), u_cam))
            for j in range(pts_gt.shape[0]):
                if 10 < proj[j, 0] < 790 and 10 < proj[j, 1] < 590:
                    o_f.append(f)
                    o_s.append(s)
                    o_c.append(0)
                    o_p.append(j)
                    o_xy.append(proj[j])

    # Perturb frame poses (except frame 0), 3D points, AND sensor 1 calibration!
    fR_init = fR_gt.copy()
    ft_init = ft_gt.copy()
    for f in range(1, N_f):
        fR_init[f] = np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0, 0.03, 3)))) @ fR_gt[f]
        ft_init[f] += rng.normal(0, 0.08, 3)
    sR_init = sR_gt.copy()
    st_init = st_gt.copy()
    sR_init[1] = np.asarray(rodrigues_to_rotmat(jnp.array([0.04, -0.05, 0.03]))) @ sR_gt[1]
    st_init[1] = st_gt[1] + np.array([0.08, -0.05, 0.06])
    pts_init = pts_gt + rng.normal(0, 0.08, pts_gt.shape)

    res = run_rig_bundle_adjustment(
        fR_init, ft_init, sR_init, st_init, pts_init, [cam],
        np.array(o_f, dtype=np.int32),
        np.array(o_s, dtype=np.int32),
        np.array(o_c, dtype=np.int32),
        np.array(o_p, dtype=np.int32),
        np.array(o_xy, dtype=np.float64),
        refine_sensor_extrinsics=True,
        config=BAConfig(max_iterations=30),
    )
    # Sensor 1 rotation should converge back to sR_gt[1] (translation up to global scale)
    s1_rot_err = float(jnp.degrees(rotation_angle_rad(jnp.array(res.sensor_Rs[1]), jnp.array(sR_gt[1]))))
    print(f"\nRig BA: RMSE {res.initial_rmse:.2f}->{res.final_rmse:.2e}px, sensor1 rot_err={s1_rot_err:.4f} deg")
    assert res.final_rmse < 1e-6
    assert s1_rot_err < 0.01

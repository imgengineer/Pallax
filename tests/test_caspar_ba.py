"""Tests for CASPAR GPU Bundle Adjustment backend, Mosaic kernels, and CLI parity."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.solvers.bundle_adjustment import (
    _analytical_brown_conrady_jac,
    _compute_obs_jacobians_batch,
    _unpack_sym_3x3,
    _unpack_sym_6x6,
    run_bundle_adjustment,
)
from pallax.geometry.camera import Camera, project_cam_points
from pallax.cli import load_config
from pallax.config import BAConfig, GlobalSfMConfig, PipelineConfig, SfMConfig
from pallax.geometry import rodrigues_to_rotmat, rotation_angle_rad, se3_transform
from pallax.kernels.mosaic import (
    mosaic_caspar_tiled_bc_linearize,
    mosaic_caspar_tiled_schur_bwd,
    mosaic_caspar_tiled_schur_fwd,
    mosaic_caspar_tiled_schur_precond,
)

jax.config.update("jax_enable_x64", True)


def _generate_synthetic_ba_problem(
    num_cams: int = 8,
    num_pts: int = 200,
    noise_px: float = 0.0,
    outlier_frac: float = 0.0,
    model: str = "SIMPLE_RADIAL",
    params: np.ndarray | None = None,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    if params is None:
        if model == "PINHOLE":
            params = np.array([780.0, 775.0, 400.0, 300.0])
        elif model == "SIMPLE_RADIAL":
            params = np.array([780.0, 400.0, 300.0, -0.14])
        elif model == "OPENCV":
            params = np.array([780.0, 775.0, 400.0, 300.0, -0.12, 0.04, 0.002, -0.001])
        elif model == "OPENCV_FISHEYE":
            params = np.array([620.0, 615.0, 400.0, 300.0, -0.04, 0.01, -0.002, 0.0005])
        else:
            raise ValueError(f"Unsupported test model: {model}")
    cam_gt = Camera(1, model, 800, 600, params.astype(np.float64))

    Rs_gt, ts_gt = [], []
    radius = 6.0
    for i in range(num_cams):
        ang = -0.6 + 1.2 * (i / max(num_cams - 1, 1))
        C = np.array([radius * np.sin(ang), 0.3 * np.sin(2 * ang), -radius * np.cos(ang)])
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

    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    for i in range(1, num_cams):
        dR = np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0.0, 0.04, size=3))))
        Rs_init[i] = dR @ Rs_gt[i]
        ts_init[i] = ts_gt[i] + rng.normal(0.0, 0.08, size=3)
    pts3d_init = pts3d_gt + rng.normal(0.0, 0.12, size=pts3d_gt.shape)
    return cam_gt, Rs_gt, ts_gt, pts3d_gt, Rs_init, ts_init, pts3d_init, obs_img, obs_pt, obs_xy


@pytest.mark.parametrize(
    "model,params",
    [
        ("SIMPLE_RADIAL", np.array([780.0, 400.0, 300.0, -0.14])),
        ("OPENCV", np.array([780.0, 775.0, 400.0, 300.0, -0.12, 0.04, 0.002, -0.001])),
        (
            "FULL_OPENCV",
            np.array([780.0, 775.0, 400.0, 300.0, -0.1, 0.03, 0.002, -0.001, 0.005, 0.01, -0.004, 0.002]),
        ),
    ],
)
def test_caspar_linearize_and_hv_kernels_exact(model: str, params: np.ndarray):
    rng = np.random.default_rng(7)
    T = 4
    N_img, N_cam = 2, 2
    M = T * 128
    cam0 = Camera(1, model, 800, 600, params.astype(np.float64))
    cam1 = Camera(2, model, 800, 600, (params * np.array([1.02] + [1.0] * (len(params) - 1))).astype(np.float64))
    cam_bc = jnp.asarray(
        np.stack([cam0.to_unified()[:12], cam1.to_unified()[:12]], axis=0), dtype=jnp.float32
    )
    cam_u_full = jnp.asarray(
        np.stack([cam0.to_unified(), cam1.to_unified()], axis=0), dtype=jnp.float32
    )
    Rs = jnp.asarray(
        np.stack(
            [
                np.asarray(rodrigues_to_rotmat(jnp.array(rng.normal(0.0, 0.25, size=3))), dtype=np.float32)
                for _ in range(N_img)
            ],
            axis=0,
        ),
        dtype=jnp.float32,
    )
    ts = jnp.asarray(np.array([[0.1, -0.2, 4.0], [-0.3, 0.1, 4.5]], dtype=np.float32))
    tile_img = jnp.asarray(np.array([0, 0, 1, 1], dtype=np.int32))
    tile_cam = jnp.asarray(np.array([0, 1, 0, 1], dtype=np.int32))
    obs_img = jnp.repeat(tile_img, 128)
    obs_cam = jnp.repeat(tile_cam, 128)

    X_m = jnp.asarray(rng.normal(0.0, 0.9, size=(M, 3)), dtype=jnp.float32)
    r_m = jnp.asarray(rng.normal(0.0, 1.5, size=(M, 2)), dtype=jnp.float32)
    w_m = jnp.asarray(rng.uniform(0.1, 1.0, size=(M,)), dtype=jnp.float32)

    R_m = Rs[obs_img]
    t_m = ts[obs_img]
    u_m = cam_u_full[obs_cam]
    J_pose_ref, J_u_ref, J_pt_ref = _compute_obs_jacobians_batch(
        R_m, t_m, u_m, X_m, has_intr=True, is_brown_conrady=True
    )
    p_rot_ref = jnp.einsum("mij,mj->mi", R_m, X_m)
    J_xc_ref, _ = _analytical_brown_conrady_jac(p_rot_ref + t_m, u_m, False)
    V_ref = jnp.einsum("m,mri,mrj->mij", w_m, J_pt_ref, J_pt_ref)
    g_pt_ref = jnp.einsum("m,mri,mr->mi", w_m, J_pt_ref, r_m)

    # 1) mosaic_caspar_tiled_bc_linearize (both with and without intrinsics cache)
    (
        jxc_prot, V_sym_m, g_pt_m, tile_U_diag, tile_g_pose, bc_ic, tile_U_id, tile_g_i
    ) = mosaic_caspar_tiled_bc_linearize(
        Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam, compute_intr_cache=True
    )
    assert bc_ic is not None and tile_U_id is not None and tile_g_i is not None
    jxc_no_ic, _, _, _, _, ic_none, _, _ = mosaic_caspar_tiled_bc_linearize(
        Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam, compute_intr_cache=False
    )
    assert ic_none is None
    np.testing.assert_allclose(np.asarray(jxc_no_ic), np.asarray(jxc_prot), rtol=1e-6, atol=1e-6)

    J_xc_got = jnp.stack([jxc_prot[:3].T, jxc_prot[3:6].T], axis=1)
    p_rot_got = jxc_prot[6:9].T
    np.testing.assert_allclose(np.asarray(J_xc_got), np.asarray(J_xc_ref), rtol=5e-5, atol=5e-4)
    np.testing.assert_allclose(np.asarray(p_rot_got), np.asarray(p_rot_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(_unpack_sym_3x3(V_sym_m)), np.asarray(V_ref), rtol=3e-4, atol=5e-2)
    np.testing.assert_allclose(np.asarray(g_pt_m), np.asarray(g_pt_ref), rtol=2e-4, atol=5e-3)

    t_U_ref = jnp.sum(
        (J_pose_ref.reshape(T, 128, 2, 6) ** 2) * w_m.reshape(T, 128, 1, 1), axis=(1, 2)
    )
    t_gp_ref = jnp.einsum(
        "tkri,tkr,tk->ti",
        J_pose_ref.reshape(T, 128, 2, 6),
        r_m.reshape(T, 128, 2),
        w_m.reshape(T, 128),
    )
    np.testing.assert_allclose(np.asarray(tile_U_diag), np.asarray(t_U_ref), rtol=3e-4, atol=5e-1)
    np.testing.assert_allclose(np.asarray(tile_g_pose), np.asarray(t_gp_ref), rtol=3e-4, atol=5e-2)

    Ju12 = J_u_ref[:, :, :12].reshape(T, 128, 2, 12)
    t_Ui_ref = jnp.sum((Ju12 ** 2) * w_m.reshape(T, 128, 1, 1), axis=(1, 2))
    t_gi_ref = jnp.einsum("tkri,tkr,tk->ti", Ju12, r_m.reshape(T, 128, 2), w_m.reshape(T, 128))
    np.testing.assert_allclose(np.asarray(tile_U_id), np.asarray(t_Ui_ref), rtol=5e-4, atol=5.0)
    np.testing.assert_allclose(np.asarray(tile_g_i), np.asarray(t_gi_ref), rtol=5e-4, atol=5e-1)

    # 2) mosaic_caspar_tiled_schur_precond
    V_inv_ref = jnp.broadcast_to(
        jnp.array([[1.2, 0.1, -0.05], [0.1, 0.9, 0.03], [-0.05, 0.03, 1.5]], dtype=jnp.float32),
        (M, 3, 3),
    )
    V_inv_m = jnp.stack(
        [
            V_inv_ref[:, 0, 0], V_inv_ref[:, 0, 1], V_inv_ref[:, 0, 2],
            V_inv_ref[:, 1, 1], V_inv_ref[:, 1, 2], V_inv_ref[:, 2, 2],
        ],
        axis=-1,
    )
    tile_S_sym = mosaic_caspar_tiled_schur_precond(Rs, jxc_prot, w_m, V_inv_m, tile_img)
    S_got = _unpack_sym_6x6(tile_S_sym)
    C_m = w_m[:, None, None] * jnp.eye(2, dtype=jnp.float32)[None, :, :] - (w_m * w_m)[:, None, None] * jnp.einsum(
        "mri,mij,msj->mrs", J_pt_ref, V_inv_ref, J_pt_ref, precision=jax.lax.Precision.HIGHEST
    )
    S_ref = jnp.einsum(
        "tkri,tkrs,tksj->tij",
        J_pose_ref.reshape(T, 128, 2, 6),
        C_m.reshape(T, 128, 2, 2),
        J_pose_ref.reshape(T, 128, 2, 6),
        precision=jax.lax.Precision.HIGHEST,
    )
    s_scale = jnp.maximum(jnp.max(jnp.abs(S_ref), axis=(-1, -2), keepdims=True), 1.0)
    assert float(jnp.max(jnp.abs(S_got - S_ref) / s_scale)) < 1e-4

    # 3) mosaic_caspar_tiled_schur_fwd & bwd (plain + inline BC intrinsics)
    x_pose = jnp.asarray(rng.normal(0.0, 0.2, size=(N_img, 6)), dtype=jnp.float32)
    du_cam_12 = jnp.asarray(rng.normal(0.0, 0.02, size=(N_cam, 12)), dtype=jnp.float32)
    q_pt_m = jnp.asarray(rng.normal(0.0, 0.3, size=(M, 3)), dtype=jnp.float32)

    wu_p, vp_p = mosaic_caspar_tiled_schur_fwd(Rs, x_pose, jxc_prot, w_m, tile_img)
    u_pose_ref = jnp.einsum("mrk,mk->mr", J_pose_ref, x_pose[obs_img])
    wu_p_ref = u_pose_ref * w_m[:, None]
    vp_p_ref = jnp.einsum("mrk,mr->mk", J_pt_ref, wu_p_ref)
    np.testing.assert_allclose(np.asarray(wu_p.T), np.asarray(wu_p_ref), rtol=2e-4, atol=1e-2)
    np.testing.assert_allclose(np.asarray(vp_p), np.asarray(vp_p_ref), rtol=2e-4, atol=5e-2)

    wu_bc, vp_bc = mosaic_caspar_tiled_schur_fwd(
        Rs, x_pose, jxc_prot, w_m, tile_img,
        cam_bc=cam_bc, du_cam_12=du_cam_12, bc_ic=bc_ic, tile_cam=tile_cam,
    )
    u_bc_ref = u_pose_ref + jnp.einsum("mrk,mk->mr", J_u_ref[:, :, :12], du_cam_12[obs_cam])
    wu_bc_ref = u_bc_ref * w_m[:, None]
    vp_bc_ref = jnp.einsum("mrk,mr->mk", J_pt_ref, wu_bc_ref)
    wu_scale = jnp.maximum(jnp.abs(u_pose_ref) + jnp.abs(u_bc_ref - u_pose_ref), 1.0) * w_m[:, None]
    assert float(jnp.max(jnp.abs(wu_bc.T - wu_bc_ref) / wu_scale)) < 5e-4
    vp_scale = jnp.maximum(jnp.sum(jnp.abs(J_pt_ref) * jnp.abs(wu_bc_ref)[:, :, None], axis=1), 1.0)
    assert float(jnp.max(jnp.abs(vp_bc - vp_bc_ref) / vp_scale)) < 5e-4

    t_yp_bc, t_yi_bc = mosaic_caspar_tiled_schur_bwd(
        Rs, jxc_prot, w_m, wu_bc, q_pt_m, tile_img,
        cam_bc=cam_bc, bc_ic=bc_ic, tile_cam=tile_cam,
    )
    diff_ref = wu_bc_ref - w_m[:, None] * jnp.einsum("mrk,mk->mr", J_pt_ref, q_pt_m)
    t_yp_ref = jnp.einsum("tkri,tkr->ti", J_pose_ref.reshape(T, 128, 2, 6), diff_ref.reshape(T, 128, 2))
    t_yi_ref = jnp.einsum("tkri,tkr->ti", Ju12, diff_ref.reshape(T, 128, 2))
    d_scale_p = jnp.maximum(jnp.sum(jnp.abs(J_pose_ref.reshape(T, 128, 2, 6)) * jnp.abs(diff_ref.reshape(T, 128, 2, 1)), axis=(1, 2)), 1.0)
    d_scale_i = jnp.maximum(jnp.sum(jnp.abs(Ju12) * jnp.abs(diff_ref.reshape(T, 128, 2, 1)), axis=(1, 2)), 1.0)
    assert float(jnp.max(jnp.abs(t_yp_bc - t_yp_ref) / d_scale_p)) < 5e-4
    assert float(jnp.max(jnp.abs(t_yi_bc - t_yi_ref) / d_scale_i)) < 5e-4

    t_yp_plain, diff_got = mosaic_caspar_tiled_schur_bwd(
        Rs, jxc_prot, w_m, wu_bc, q_pt_m, tile_img, return_diff=True
    )
    assert float(jnp.max(jnp.abs(t_yp_plain - t_yp_bc) / d_scale_p)) < 1e-5
    d_abs_scale = jnp.maximum(jnp.abs(wu_bc_ref) + jnp.abs(diff_ref - wu_bc_ref), 1.0)
    assert float(jnp.max(jnp.abs(diff_got.T - diff_ref) / d_abs_scale)) < 5e-4


def test_caspar_ba_pinhole_and_simple_radial_joint_intrinsics():
    for model, init_params, gt_f, gt_k1 in [
        ("PINHOLE", np.array([900.0, 895.0, 400.0, 300.0]), 780.0, None),
        ("SIMPLE_RADIAL", np.array([920.0, 400.0, 300.0, 0.0]), 780.0, -0.14),
    ]:
        (
            _cam_gt,
            _Rs_gt,
            _ts_gt,
            _pts_gt,
            Rs_init,
            ts_init,
            pts3d_init,
            obs_img,
            obs_pt,
            obs_xy,
        ) = _generate_synthetic_ba_problem(num_cams=8, num_pts=220, noise_px=0.0, model=model, seed=1)

        cam_init = Camera(1, model, 800, 600, init_params)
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
                backend="caspar",
                max_iterations=200,
                loss_type="huber",
                loss_scale=2.0,
                refine_focal_length=True,
                refine_extra_params=(gt_k1 is not None),
            ),
        )
        assert res.solver_mode == "caspar"
        assert res.final_rmse < 1e-4, f"{model} RMSE={res.final_rmse}"
        assert abs(float(res.cam_unified[0, 0]) - gt_f) < 1e-2
        if gt_k1 is not None:
            assert abs(float(res.cam_unified[0, 4]) - gt_k1) < 1e-3


def test_caspar_ba_opencv_multicam_diag_intr_precond():
    # 6 distinct OPENCV cameras * 6 refined params = 36 > 16 -> exercises diagonal intrinsics precond!
    (
        cam_gt,
        _Rs_gt,
        _ts_gt,
        _pts_gt,
        Rs_init,
        ts_init,
        pts3d_init,
        obs_img,
        obs_pt,
        obs_xy,
    ) = _generate_synthetic_ba_problem(num_cams=6, num_pts=200, noise_px=0.0, model="OPENCV", seed=3)

    cams_init = [
        Camera(i + 1, "OPENCV", 800, 600, cam_gt.params.copy() + np.array([30.0, 25.0, 0.0, 0.0, 0.03, -0.01, 0.0, 0.0]))
        for i in range(6)
    ]
    img_cam_idx = np.arange(6, dtype=np.int32)
    res = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts3d_init,
        cams_init,
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        config=BAConfig(
            backend="caspar",
            max_iterations=200,
            loss_type="huber",
            loss_scale=2.0,
            refine_focal_length=True,
            refine_extra_params=True,
        ),
    )
    assert res.solver_mode == "caspar"
    assert res.final_rmse < 0.05 * res.initial_rmse
    assert res.final_rmse < 0.1


def test_caspar_ba_fisheye_fallback_and_outliers_and_fixed_and_priors():
    # 1) Non-Brown-Conrady OPENCV_FISHEYE fallback
    (
        cam_fe,
        _Rs_gt,
        _ts_gt,
        _pts_gt,
        Rs_i,
        ts_i,
        pts_i,
        oi,
        op,
        oxy,
    ) = _generate_synthetic_ba_problem(num_cams=6, num_pts=160, noise_px=0.0, model="OPENCV_FISHEYE", seed=4)
    res_fe = run_bundle_adjustment(
        Rs_i, ts_i, pts_i, [cam_fe], np.zeros(6, dtype=np.int32), oi, op, oxy,
        config=BAConfig(backend="caspar", max_iterations=35, refine_focal_length=False, refine_extra_params=False),
    )
    assert res_fe.solver_mode == "caspar"
    assert res_fe.final_rmse < 1e-2

    # 2) 12% gross outliers with Cauchy robust loss matching CERES Cholesky
    (
        cam_gt,
        Rs_gt,
        ts_gt,
        _pts_gt,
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
    res_ceres = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
        config=BAConfig(backend="ceres", max_iterations=25, loss_type="cauchy", loss_scale=1.5, refine_focal_length=False, refine_extra_params=False),
    )
    res_caspar = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
        config=BAConfig(backend="caspar", max_iterations=35, loss_type="cauchy", loss_scale=1.5, refine_focal_length=False, refine_extra_params=False, caspar_pcg_max_iters=200),
    )
    assert res_caspar.solver_mode == "caspar"
    assert abs(res_caspar.final_cost - res_ceres.final_cost) / max(res_ceres.final_cost, 1.0) < 1e-2
    rot_errs = [
        float(jnp.degrees(rotation_angle_rad(jnp.array(res_caspar.Rs[i]), jnp.array(Rs_gt[i]))))
        for i in range(Rs_gt.shape[0])
    ]
    assert max(rot_errs) < 0.15

    # 3) Fixed cameras bit-exact invariance
    fixed_mask = np.array([True, True, False, False, True, False, False, False])
    res_fix = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
        fixed_img_mask=fixed_mask,
        config=BAConfig(backend="caspar", max_iterations=20, refine_focal_length=False, refine_extra_params=False),
    )
    for i in np.nonzero(fixed_mask)[0]:
        np.testing.assert_allclose(res_fix.Rs[i], Rs_init[i], atol=1e-15)
        np.testing.assert_allclose(res_fix.ts[i], ts_init[i], atol=1e-15)

    # 4) 3D Pose-Prior BA matching CERES
    Cs_gt = np.stack([-Rs_gt[i].T @ ts_gt[i] for i in range(Rs_gt.shape[0])], axis=0)
    prior_w = np.full((Rs_gt.shape[0], 3), 2.0, dtype=np.float64)
    res_p_ceres = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
        pose_prior_positions=Cs_gt, pose_prior_weights=prior_w,
        config=BAConfig(backend="ceres", max_iterations=30, loss_type="cauchy", loss_scale=1.5, refine_focal_length=False, refine_extra_params=False),
    )
    res_p_caspar = run_bundle_adjustment(
        Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
        pose_prior_positions=Cs_gt, pose_prior_weights=prior_w,
        config=BAConfig(backend="caspar", max_iterations=35, loss_type="cauchy", loss_scale=1.5, refine_focal_length=False, refine_extra_params=False, caspar_pcg_max_iters=200),
    )
    assert abs(res_p_caspar.final_cost - res_p_ceres.final_cost) / max(res_p_ceres.final_cost, 1.0) < 1e-2

    # 5) Invalid backend rejected
    with pytest.raises(ValueError, match="Unsupported BA backend"):
        run_bundle_adjustment(
            Rs_init, ts_init, pts3d_init, [cam_gt], img_cam_idx, obs_img, obs_pt, obs_xy,
            config=BAConfig(backend="unknown_solver"),
        )


def test_caspar_cli_and_schema_config_parity():
    # Frozen dataclass defaults
    ba_def = load_config(BAConfig)
    assert ba_def.backend == "ceres"
    assert ba_def.max_iterations == 30
    assert ba_def.caspar_pcg_max_iters == 20
    assert ba_def.caspar_diag_init == pytest.approx(1.0)
    assert ba_def.caspar_diag_min == pytest.approx(1e-6)
    assert ba_def.caspar_diag_scaling_up == pytest.approx(2.0)
    assert ba_def.caspar_diag_scaling_down == pytest.approx(1.0 / 3.0)
    assert ba_def.caspar_diag_exit_value == pytest.approx(1000.0)
    assert ba_def.caspar_pcg_rel_error_exit == pytest.approx(1e-4)
    assert ba_def.gpu_index == "-1"

    # Explicit CASPAR overrides via schema CLI flags
    ba_cfg = load_config(
        BAConfig,
        extra_tokens=[
            "--backend", "caspar",
            "--max_iterations", "80",
            "--caspar_pcg_max_iters", "30",
            "--caspar_diag_init", "0.5",
            "--gpu_index", "0",
        ],
    )
    assert ba_cfg.backend == "caspar"
    assert ba_cfg.max_iterations == 80
    assert ba_cfg.caspar_pcg_max_iters == 30
    assert ba_cfg.caspar_diag_init == pytest.approx(0.5)
    assert ba_cfg.gpu_index == "0"

    # Nested SfM local/global BA overrides on PipelineConfig
    pcfg_both = load_config(
        PipelineConfig,
        extra_tokens=[
            "--sfm.local_ba.backend", "caspar",
            "--sfm.global_ba.backend", "caspar",
        ],
    )
    assert pcfg_both.sfm.local_ba.backend == "caspar"
    assert pcfg_both.sfm.global_ba.backend == "caspar"

    pcfg_split = load_config(
        PipelineConfig,
        extra_tokens=[
            "--sfm.local_ba.backend", "ceres",
            "--sfm.global_ba.backend", "caspar",
        ],
    )
    assert pcfg_split.sfm.local_ba.backend == "ceres"
    assert pcfg_split.sfm.global_ba.backend == "caspar"

    # GlobalSfMConfig nested BA overrides
    gcfg = load_config(
        GlobalSfMConfig,
        extra_tokens=[
            "--ba_round1.backend", "caspar",
            "--ba_round2.backend", "caspar",
            "--ba_round1.refine_principal_point", "true",
            "--ba_round2.refine_principal_point", "true",
            "--retriangulate_after_ba", "false",
            "--max_num_models", "1",
        ],
    )
    assert gcfg.ba_round1.backend == "caspar"
    assert gcfg.ba_round2.backend == "caspar"
    assert gcfg.ba_round1.refine_principal_point and gcfg.ba_round2.refine_principal_point
    assert not gcfg.retriangulate_after_ba and gcfg.max_num_models == 1
    assert isinstance(SfMConfig(), SfMConfig)

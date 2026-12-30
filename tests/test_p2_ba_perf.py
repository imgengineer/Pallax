"""Tests for P2 BA backend optimizations (analytical BC SoA, Mosaic SoA, per-cam block-Cholesky, pre-inverted PCG)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pallax.solvers.bundle_adjustment as ba_mod
from pallax.solvers.bundle_adjustment import (
    _bc_intr_cache_from_xcam,
    _bc_intr_diag_soa,
    _bc_intr_jvp_soa,
    _bc_intr_vjp_soa,
    _project_brown_conrady_fast,
    run_bundle_adjustment,
    run_rig_bundle_adjustment,
)
from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import BAConfig
from pallax.geometry import rodrigues_to_rotmat, se3_compose, se3_transform
from pallax.kernels.mosaic import (
    mosaic_caspar_tiled_schur_bwd,
    mosaic_caspar_tiled_schur_fwd,
)


def _make_multicam_ba_scene(
    model: str,
    base_params: np.ndarray,
    num_cams: int,
    imgs_per_cam: int = 3,
    num_pts: int = 160,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    cameras_gt = []
    cameras_init = []
    for ci in range(num_cams):
        scale = 1.0 + 0.03 * (ci - 0.5 * (num_cams - 1))
        p_gt = base_params.copy().astype(np.float64)
        p_gt[0] *= scale
        if model in ("OPENCV", "FULL_OPENCV"):
            p_gt[1] *= scale * 0.995
            p_gt[4] += 0.01 * ci
        elif model == "SIMPLE_RADIAL":
            p_gt[3] += 0.01 * ci
        cameras_gt.append(Camera(ci + 1, model, 800, 600, p_gt))
        p_init = p_gt.copy()
        if ci > 0:
            p_init[0] *= 1.04
            if model in ("OPENCV", "FULL_OPENCV"):
                p_init[1] *= 0.97
                p_init[4] *= 0.5
            elif model == "SIMPLE_RADIAL":
                p_init[3] *= 0.5
        cameras_init.append(Camera(ci + 1, model, 800, 600, p_init))

    n_img = num_cams * imgs_per_cam
    img_cam_idx = np.repeat(np.arange(num_cams, dtype=np.int32), imgs_per_cam)
    Rs_gt, ts_gt = [], []
    for i in range(n_img):
        ang = -0.55 + 1.1 * (i / max(n_img - 1, 1))
        C = np.array([6.0 * np.sin(ang), 0.25 * np.sin(2.0 * ang), -6.0 * np.cos(ang)])
        z_dir = -C / np.linalg.norm(C)
        x_dir = np.cross(np.array([0.0, -1.0, 0.0]), z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
    Rs_gt = np.stack(Rs_gt, axis=0)
    ts_gt = np.stack(ts_gt, axis=0)
    pts_gt = rng.uniform([-2.0, -1.4, -1.4], [2.0, 1.4, 1.4], size=(num_pts, 3))

    obs_img, obs_pt, obs_xy = [], [], []
    for i in range(n_img):
        u_gt = jnp.asarray(cameras_gt[int(img_cam_idx[i])].to_unified())
        pts_cam = se3_transform(jnp.asarray(Rs_gt[i]), jnp.asarray(ts_gt[i]), jnp.asarray(pts_gt))
        proj = np.asarray(project_cam_points(pts_cam, u_gt), dtype=np.float64)
        for j in range(num_pts):
            if 5.0 < proj[j, 0] < 795.0 and 5.0 < proj[j, 1] < 595.0:
                obs_img.append(i)
                obs_pt.append(j)
                obs_xy.append(proj[j])

    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    for i in range(1, n_img):
        dR = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.025, size=3))))
        Rs_init[i] = dR @ Rs_gt[i]
        ts_init[i] = ts_gt[i] + rng.normal(0.0, 0.05, size=3)
    pts_init = pts_gt + rng.normal(0.0, 0.08, size=pts_gt.shape)
    return (
        cameras_gt,
        cameras_init,
        img_cam_idx,
        Rs_init,
        ts_init,
        pts_init,
        np.asarray(obs_img, dtype=np.int32),
        np.asarray(obs_pt, dtype=np.int32),
        np.asarray(obs_xy, dtype=np.float64),
    )


@pytest.mark.parametrize(
    "model,params",
    [
        ("OPENCV", np.array([780.0, 770.0, 400.0, 300.0, -0.12, 0.04, 0.002, -0.001])),
        (
            "FULL_OPENCV",
            np.array([780.0, 770.0, 400.0, 300.0, -0.10, 0.03, 0.002, -0.001, 0.005, 0.01, -0.004, 0.002]),
        ),
    ],
)
@pytest.mark.parametrize("use_x64,atol", [(False, 1e-4), (True, 1e-10)])
def test_bc_intr_soa_helpers_match_autodiff(model: str, params: np.ndarray, use_x64: bool, atol: float):
    with jax.enable_x64(use_x64):
        dtype = jnp.float64 if use_x64 else jnp.float32
        rng = np.random.default_rng(11)
        n_cam = 3
        M = 64
        u_cams = []
        for c in range(n_cam):
            p = params.copy()
            p[0] *= 1.0 + 0.05 * c
            u_cams.append(Camera(c + 1, model, 800, 600, p).to_unified()[:12])
        cam_bc = jnp.asarray(np.stack(u_cams, axis=0), dtype=dtype)
        obs_cam = jnp.asarray(rng.integers(0, n_cam, size=M), dtype=jnp.int32)
        X_cam = rng.normal(0.0, 0.8, size=(M, 3))
        X_cam[:, 2] = rng.uniform(1.5, 6.0, size=M)
        obs_mask = np.ones(M, dtype=np.float64)
        obs_mask[5::11] = 0.0
        X_cam_j = jnp.asarray(X_cam, dtype=dtype)
        obs_mask_j = jnp.asarray(obs_mask, dtype=dtype)
        u_m_bc = cam_bc[obs_cam]
        fx_m, fy_m = u_m_bc[:, 0], u_m_bc[:, 1]

        ic = _bc_intr_cache_from_xcam(X_cam_j, u_m_bc, obs_mask_j)
        assert bool(jnp.all(jnp.isfinite(ic)))
        assert float(jnp.max(jnp.abs(ic[:, 5::11]))) == 0.0

        du_cam_12 = jnp.asarray(rng.normal(0.0, 0.5, size=(n_cam, 12)), dtype=dtype)
        cot = jnp.asarray(rng.normal(0.0, 1.0, size=(M, 2)), dtype=dtype)
        w = jnp.asarray(rng.uniform(0.1, 2.0, size=M), dtype=dtype)

        def proj_fn(c_bc):
            return _project_brown_conrady_fast(X_cam_j, c_bc[obs_cam]) * obs_mask_j[:, None]

        _, jvp_ref = jax.jvp(proj_fn, (cam_bc,), (du_cam_12,))
        u0, u1 = _bc_intr_jvp_soa(du_cam_12, obs_cam, fx_m, fy_m, ic, obs_mask_j)
        jvp_got = jnp.stack([u0, u1], axis=-1)
        np.testing.assert_allclose(np.asarray(jvp_got), np.asarray(jvp_ref), atol=atol, rtol=atol)

        _, vjp_fn = jax.vjp(proj_fn, cam_bc)
        (vjp_ref,) = vjp_fn(cot)
        vjp_got = _bc_intr_vjp_soa(cot[:, 0], cot[:, 1], obs_cam, n_cam, fx_m, fy_m, ic, obs_mask_j)
        np.testing.assert_allclose(np.asarray(vjp_got), np.asarray(vjp_ref), atol=atol, rtol=atol)

        diag_ref = np.zeros((n_cam, 12), dtype=np.float64)
        for s in range(12):
            e_s = jnp.zeros((n_cam, 12), dtype=dtype).at[:, s].set(jnp.asarray(1.0, dtype=dtype))
            _, col_s = jax.jvp(proj_fn, (cam_bc,), (e_s,))
            sq_s = jnp.sum(col_s * col_s, axis=-1) * w
            diag_ref[:, s] = np.asarray(
                jnp.zeros((n_cam,), dtype=dtype).at[obs_cam].add(sq_s), dtype=np.float64
            )
        diag_got = _bc_intr_diag_soa(obs_cam, n_cam, fx_m, fy_m, ic, w, obs_mask_j)
        np.testing.assert_allclose(np.asarray(diag_got), diag_ref, atol=atol, rtol=atol)

        # Degenerate masked-out slots (Z=0) must remain strictly finite and zero (no 0.0 * Inf = NaN).
        X_deg = X_cam.copy()
        X_deg[5::11, 2] = 0.0
        ic_deg = _bc_intr_cache_from_xcam(jnp.asarray(X_deg, dtype=dtype), u_m_bc, obs_mask_j)
        assert bool(jnp.all(jnp.isfinite(ic_deg)))
        assert float(jnp.max(jnp.abs(ic_deg[:, 5::11]))) == 0.0
        u0_d, u1_d = _bc_intr_jvp_soa(du_cam_12, obs_cam, fx_m, fy_m, ic_deg, obs_mask_j)
        assert bool(jnp.all(jnp.isfinite(u0_d)) and jnp.all(jnp.isfinite(u1_d)))
        assert bool(jnp.all(jnp.isfinite(_bc_intr_vjp_soa(cot[:, 0], cot[:, 1], obs_cam, n_cam, fx_m, fy_m, ic_deg, obs_mask_j))))
        assert bool(jnp.all(jnp.isfinite(_bc_intr_diag_soa(obs_cam, n_cam, fx_m, fy_m, ic_deg, w, obs_mask_j))))


def test_mosaic_caspar_soa_matches_aos():
    with jax.enable_x64(False):
        rng = np.random.default_rng(17)
        T = 4
        M = T * 128
        n_img, n_cam = 2, 2
        Rs = jnp.asarray(
            np.stack(
                [np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.2, 3)))) for _ in range(n_img)]
            ),
            dtype=jnp.float32,
        )
        x_pose = jnp.asarray(rng.normal(0.0, 0.3, size=(n_img, 6)), dtype=jnp.float32)
        jxc_prot = jnp.asarray(rng.normal(0.0, 1.0, size=(9, M)), dtype=jnp.float32)
        w_m = jnp.asarray(rng.uniform(0.1, 1.5, size=(M,)), dtype=jnp.float32)
        tile_img = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
        tile_cam = jnp.asarray([0, 1, 0, 1], dtype=jnp.int32)
        cam_bc = jnp.asarray(
            np.tile(
                np.array([780.0, 770.0, 400.0, 300.0, -0.1, 0.03, 0.001, -0.001, 0.004, 0.01, -0.003, 0.002]),
                (n_cam, 1),
            ),
            dtype=jnp.float32,
        )
        du_cam_12 = jnp.asarray(rng.normal(0.0, 0.05, size=(n_cam, 12)), dtype=jnp.float32)
        bc_ic = jnp.asarray(rng.normal(0.0, 0.5, size=(8, M)), dtype=jnp.float32)
        u_intr_ext = jnp.asarray(rng.normal(0.0, 0.4, size=(2, M)), dtype=jnp.float32)
        q_aos = jnp.asarray(rng.normal(0.0, 0.6, size=(M, 3)), dtype=jnp.float32)
        q_soa = q_aos.T

        # Plain fwd + bwd
        wu_a, vp_a = mosaic_caspar_tiled_schur_fwd(Rs, x_pose, jxc_prot, w_m, tile_img)
        wu_s, vp_s = mosaic_caspar_tiled_schur_fwd(Rs, x_pose, jxc_prot, w_m, tile_img, soa_vp=True)
        assert vp_s.shape == (3, M)
        np.testing.assert_allclose(np.asarray(wu_s), np.asarray(wu_a), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(vp_s), np.asarray(vp_a.T), rtol=1e-6, atol=1e-5)

        yp_a = mosaic_caspar_tiled_schur_bwd(Rs, jxc_prot, w_m, wu_a, q_aos, tile_img)
        yp_s = mosaic_caspar_tiled_schur_bwd(Rs, jxc_prot, w_m, wu_s, q_soa, tile_img, soa_q=True)
        np.testing.assert_allclose(np.asarray(yp_s), np.asarray(yp_a), rtol=1e-6, atol=1e-5)

        # Inline Brown-Conrady fwd + bwd
        wu_ba, vp_ba = mosaic_caspar_tiled_schur_fwd(
            Rs, x_pose, jxc_prot, w_m, tile_img,
            cam_bc=cam_bc, du_cam_12=du_cam_12, bc_ic=bc_ic, tile_cam=tile_cam,
        )
        wu_bs, vp_bs = mosaic_caspar_tiled_schur_fwd(
            Rs, x_pose, jxc_prot, w_m, tile_img,
            cam_bc=cam_bc, du_cam_12=du_cam_12, bc_ic=bc_ic, tile_cam=tile_cam, soa_vp=True,
        )
        np.testing.assert_allclose(np.asarray(wu_bs), np.asarray(wu_ba), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(vp_bs), np.asarray(vp_ba.T), rtol=1e-6, atol=1e-5)

        yp_ba, yi_ba = mosaic_caspar_tiled_schur_bwd(
            Rs, jxc_prot, w_m, wu_ba, q_aos, tile_img,
            cam_bc=cam_bc, bc_ic=bc_ic, tile_cam=tile_cam,
        )
        yp_bs, yi_bs = mosaic_caspar_tiled_schur_bwd(
            Rs, jxc_prot, w_m, wu_bs, q_soa, tile_img,
            cam_bc=cam_bc, bc_ic=bc_ic, tile_cam=tile_cam, soa_q=True,
        )
        np.testing.assert_allclose(np.asarray(yp_bs), np.asarray(yp_ba), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(yi_bs), np.asarray(yi_ba), rtol=1e-6, atol=1e-5)

        # External intrinsics fwd + return_diff bwd
        wu_ea, vp_ea = mosaic_caspar_tiled_schur_fwd(
            Rs, x_pose, jxc_prot, w_m, tile_img, u_intr_ext=u_intr_ext
        )
        wu_es, vp_es = mosaic_caspar_tiled_schur_fwd(
            Rs, x_pose, jxc_prot, w_m, tile_img, u_intr_ext=u_intr_ext, soa_vp=True
        )
        np.testing.assert_allclose(np.asarray(wu_es), np.asarray(wu_ea), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(vp_es), np.asarray(vp_ea.T), rtol=1e-6, atol=1e-5)

        yp_da, diff_a = mosaic_caspar_tiled_schur_bwd(
            Rs, jxc_prot, w_m, wu_ea, q_aos, tile_img, return_diff=True
        )
        yp_ds, diff_s = mosaic_caspar_tiled_schur_bwd(
            Rs, jxc_prot, w_m, wu_es, q_soa, tile_img, return_diff=True, soa_q=True
        )
        np.testing.assert_allclose(np.asarray(yp_ds), np.asarray(yp_da), rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.asarray(diff_s), np.asarray(diff_a), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "model,params,num_cams",
    [
        ("SIMPLE_RADIAL", np.array([780.0, 400.0, 300.0, -0.10]), 3),
        ("OPENCV", np.array([780.0, 775.0, 400.0, 300.0, -0.10, 0.03, 0.001, -0.001]), 4),
        (
            "FULL_OPENCV",
            np.array([780.0, 775.0, 400.0, 300.0, -0.08, 0.02, 0.001, -0.001, 0.003, 0.005, -0.002, 0.001]),
            2,
        ),
    ],
)
def test_caspar_multicam_block_cholesky_convergence(model: str, params: np.ndarray, num_cams: int):
    with jax.enable_x64(True):
        (
            _cams_gt,
            cams_init,
            img_cam_idx,
            Rs_init,
            ts_init,
            pts_init,
            obs_img,
            obs_pt,
            obs_xy,
        ) = _make_multicam_ba_scene(model, params, num_cams=num_cams, imgs_per_cam=3, num_pts=140, seed=5)
        n_img = Rs_init.shape[0]
        fixed_img = np.zeros(n_img, dtype=bool)
        fixed_img[0] = True
        # For OPENCV (num_cams=4): 4 active cameras * 8 params = D_intr = 32 > 16.
        res = run_bundle_adjustment(
            Rs_init,
            ts_init,
            pts_init,
            cams_init,
            img_cam_idx,
            obs_img,
            obs_pt,
            obs_xy,
            fixed_img_mask=fixed_img,
            config=BAConfig(
                backend="caspar",
                max_iterations=60,
                loss_type="linear",
                refine_focal_length=True,
                refine_principal_point=True,
                refine_extra_params=True,
            ),
        )
        assert res.solver_mode == "caspar"
        assert res.final_rmse < 0.15, f"{model} (num_cams={num_cams}): {res.initial_rmse:.3f} -> {res.final_rmse:.3f}"


def test_caspar_heterogeneous_pinhole_opencv_block_cholesky():
    """Verify cam_intr_mask padding works when camera 0 is PINHOLE (4) and cameras 1..4 are OPENCV (8)."""
    with jax.enable_x64(True):
        (
            _cams_gt,
            cams_init,
            img_cam_idx,
            Rs_init,
            ts_init,
            pts_init,
            obs_img,
            obs_pt,
            obs_xy,
        ) = _make_multicam_ba_scene(
            "OPENCV",
            np.array([780.0, 775.0, 400.0, 300.0, -0.10, 0.03, 0.001, -0.001]),
            num_cams=5,
            imgs_per_cam=3,
            num_pts=140,
            seed=13,
        )
        # Replace camera 0 with PINHOLE (4 params vs 8 params on cameras 1..4; D_intr = 36 > 16).
        cams_init[0] = Camera(1, "PINHOLE", 800, 600, cams_init[0].params[:4].copy())
        fixed_img = np.zeros(Rs_init.shape[0], dtype=bool)
        fixed_img[0] = True
        res = run_bundle_adjustment(
            Rs_init,
            ts_init,
            pts_init,
            cams_init,
            img_cam_idx,
            obs_img,
            obs_pt,
            obs_xy,
            fixed_img_mask=fixed_img,
            config=BAConfig(
                backend="caspar",
                max_iterations=60,
                loss_type="linear",
                refine_focal_length=True,
                refine_principal_point=True,
                refine_extra_params=True,
            ),
        )
        assert res.solver_mode == "caspar"
        assert res.final_rmse < 0.25, f"Heterogeneous PINHOLE+4xOPENCV: {res.initial_rmse:.3f} -> {res.final_rmse:.3f}"


def test_ceres_pcg_mf_and_rig_pcg_convergence(monkeypatch):
    with jax.enable_x64(True):
        (
            _cams_gt,
            cams_init,
            img_cam_idx,
            Rs_init,
            ts_init,
            pts_init,
            obs_img,
            obs_pt,
            obs_xy,
        ) = _make_multicam_ba_scene(
            "OPENCV",
            np.array([780.0, 775.0, 400.0, 300.0, -0.10, 0.03, 0.001, -0.001]),
            num_cams=3,
            imgs_per_cam=3,
            num_pts=140,
            seed=9,
        )
        fixed_img = np.zeros(Rs_init.shape[0], dtype=bool)
        fixed_img[0] = True

        # CERES PCG (force dense_schur_max_cams=1)
        res_pcg = run_bundle_adjustment(
            Rs_init,
            ts_init,
            pts_init,
            cams_init,
            img_cam_idx,
            obs_img,
            obs_pt,
            obs_xy,
            fixed_img_mask=fixed_img,
            config=BAConfig(
                backend="ceres",
                dense_schur_max_cams=1,
                matrix_free_jvp=False,
                matrix_free_min_obs=10**9,
                max_iterations=35,
                loss_type="linear",
                refine_focal_length=True,
                refine_principal_point=True,
                refine_extra_params=True,
            ),
        )
        assert res_pcg.solver_mode == "pcg"
        assert res_pcg.final_rmse < 0.1

        # CERES matrix-free (analytical BC SoA JVP/VJP/diag + pre-inverted S_pose_inv_s)
        res_mf = run_bundle_adjustment(
            Rs_init,
            ts_init,
            pts_init,
            cams_init,
            img_cam_idx,
            obs_img,
            obs_pt,
            obs_xy,
            fixed_img_mask=fixed_img,
            config=BAConfig(
                backend="ceres",
                matrix_free_jvp=True,
                max_iterations=35,
                loss_type="linear",
                refine_focal_length=True,
                refine_principal_point=True,
                refine_extra_params=True,
            ),
        )
        assert res_mf.solver_mode == "pcg_matrix_free"
        assert res_mf.final_rmse < 0.1

        # Rig BA PCG (force PCG path with pre-inverted Sf_inv / Ss_inv)
        monkeypatch.setattr(ba_mod, "_RIG_CHOLESKY_MAX_FRAMES", 2)
        rng = np.random.default_rng(31)
        cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([750.0, 400.0, 300.0]))
        u_cam = jnp.asarray(cam.to_unified())
        sR_gt = np.stack([np.eye(3), np.asarray(rodrigues_to_rotmat(jnp.asarray([0.02, -0.08, 0.01])))])
        st_gt = np.array([[0.0, 0.0, 0.0], [-0.45, 0.03, -0.02]])
        n_f = 6
        fR_gt, ft_gt = [], []
        for k in range(n_f):
            ang = -0.35 + 0.70 * (k / (n_f - 1))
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
        for f in range(n_f):
            for s in range(2):
                Rc, tc = se3_compose(
                    jnp.asarray(sR_gt[s]), jnp.asarray(st_gt[s]), jnp.asarray(fR_gt[f]), jnp.asarray(ft_gt[f])
                )
                proj = np.asarray(project_cam_points(se3_transform(Rc, tc, jnp.asarray(pts_gt)), u_cam))
                for j in range(pts_gt.shape[0]):
                    if 10 < proj[j, 0] < 790 and 10 < proj[j, 1] < 590:
                        o_f.append(f)
                        o_s.append(s)
                        o_c.append(0)
                        o_p.append(j)
                        o_xy.append(proj[j])

        fR_init = fR_gt.copy()
        ft_init = ft_gt.copy()
        for f in range(1, n_f):
            fR_init[f] = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0, 0.03, 3)))) @ fR_gt[f]
            ft_init[f] += rng.normal(0, 0.08, 3)
        sR_init = sR_gt.copy()
        st_init = st_gt.copy()
        sR_init[1] = np.asarray(rodrigues_to_rotmat(jnp.asarray([0.04, -0.05, 0.03]))) @ sR_gt[1]
        st_init[1] = st_gt[1] + np.array([0.08, -0.05, 0.06])
        pts_rig_init = pts_gt + rng.normal(0, 0.08, pts_gt.shape)

        res_rig = run_rig_bundle_adjustment(
            fR_init,
            ft_init,
            sR_init,
            st_init,
            pts_rig_init,
            [cam],
            np.asarray(o_f, dtype=np.int32),
            np.asarray(o_s, dtype=np.int32),
            np.asarray(o_c, dtype=np.int32),
            np.asarray(o_p, dtype=np.int32),
            np.asarray(o_xy, dtype=np.float64),
            config=BAConfig(max_iterations=40, loss_type="linear", pcg_max_iters=100),
        )
        assert res_rig.num_iterations >= 1
        assert res_rig.final_rmse < 0.1

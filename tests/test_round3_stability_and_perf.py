"""Round 3 P0 numerical stability, bugfix, and P1 optimization parity tests."""

from __future__ import annotations

import struct
import zlib

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

jax.config.update("jax_enable_x64", True)

from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.solvers.bundle_adjustment.common import (
    _analytical_brown_conrady_jac,
    _bc_intr_cache_from_xcam,
    _bc_intr_diag_soa,
    _eval_residuals_and_cost,
    _project_brown_conrady_fast,
)
from pallax.geometry.camera import (
    Camera,
    distort_normalized_unified,
    undistort_normalized_unified,
    unproject_pixels,
    unproject_pixels_brown_conrady,
)
from pallax.config import BAConfig, FusionConfig, PnPConfig
from pallax.data.exif import parse_exif_metadata
from pallax.features import ImageMeta
from pallax.dense.fusion import fuse_dense_views
from pallax.geometry import symmetric_transfer_error_sq
from pallax.solvers.global_sfm.positioning import solve_global_positioning_joint_gpu
from pallax.dense.meshing import (
    _extract_isosurface_marching_tets,
    _solve_screened_poisson_3d_gpu,
    delaunay_surface_reconstruction,
    poisson_surface_reconstruction,
)
from pallax.kernels.mosaic.caspar import mosaic_caspar_tiled_bc_linearize
from pallax.dense.mvs import DenseViewEstimate
from pallax.geometry.pnp import estimate_absolute_pose, p3p_lambda_twist
from pallax.kernels.runtime import batch_project_observations
from pallax.geometry.two_view.calibration import calibrate_focal_lengths_from_fundamental
from pallax.geometry.two_view.solvers import _solve_cubic_all_real_roots
from pallax.geometry.undistort import UndistortedView


def test_brown_conrady_fp32_near_zero_depth_no_nan():
    """Near-z=0 points in FP32 must never produce NaN/Inf for PINHOLE or OPENCV Brown-Conrady."""
    cam_pinhole = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    cam_opencv = Camera(
        2,
        "FULL_OPENCV",
        640,
        480,
        np.array([500.0, 500.0, 320.0, 240.0, -0.15, 0.08, 0.001, -0.002, 0.02, 0.01, -0.01, 0.005]),
    )
    xc_np = np.array(
        [
            [100.0, -100.0, 1e-6],
            [1.0, 1.0, 1e-9],
            [0.0, 0.0, 0.0],
            [0.2, -0.3, 2.0],
        ],
        dtype=np.float32,
    )
    for cam in (cam_pinhole, cam_opencv):
        u_np = cam.to_unified().astype(np.float32)
        u_b = jnp.broadcast_to(jnp.asarray(u_np)[None, :], (xc_np.shape[0], u_np.shape[0]))
        xc_j = jnp.asarray(xc_np, dtype=jnp.float32)

        proj = _project_brown_conrady_fast(xc_j, u_b)
        assert bool(jnp.all(jnp.isfinite(proj)))

        J_xc, J_intr = _analytical_brown_conrady_jac(xc_j, u_b, True)
        assert bool(jnp.all(jnp.isfinite(J_xc)))
        assert bool(jnp.all(jnp.isfinite(J_intr)))

        w_m = jnp.ones((xc_np.shape[0],), dtype=jnp.float32)
        obs_cam_0 = jnp.zeros((xc_np.shape[0],), dtype=jnp.int32)
        ic = _bc_intr_cache_from_xcam(xc_j, u_b, w_m)
        diag_intr = _bc_intr_diag_soa(obs_cam_0, 1, u_b[:, 0], u_b[:, 1], ic, w_m, w_m)
        assert bool(jnp.all(jnp.isfinite(diag_intr)))

        # Distort normalized extreme coords directly
        uv_ext = jnp.array([[1e6, -1e6], [1e4, 1e4], [0.1, -0.2]], dtype=jnp.float32)
        uv_d = distort_normalized_unified(uv_ext, jnp.asarray(u_np))
        assert bool(jnp.all(jnp.isfinite(uv_d)))

        # Masked NaN observation in _eval_residuals_and_cost must stay finite (no 0 * NaN)
        Rs = jnp.eye(3, dtype=jnp.float32)[None, ...]
        ts = jnp.zeros((1, 3), dtype=jnp.float32)
        xy_obs = jnp.array([[320.0, 240.0], [np.nan, np.nan], [320.0, 240.0], [370.0, 165.0]], dtype=jnp.float32)
        obs_mask = jnp.array([1.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
        obs_img = jnp.zeros((4,), dtype=jnp.int32)
        obs_cam = jnp.zeros((4,), dtype=jnp.int32)
        obs_pt = jnp.arange(4, dtype=jnp.int32)
        z_prior = jnp.zeros((1, 3), dtype=jnp.float32)
        r, w_out, cost, rmse = _eval_residuals_and_cost(
            Rs, ts, xc_j, jnp.asarray(u_np)[None, :], obs_img, obs_cam, obs_pt,
            xy_obs, obs_mask, z_prior, z_prior, "huber", jnp.float32(1.0), is_brown_conrady=True,
        )
        assert bool(jnp.all(jnp.isfinite(r))) and bool(jnp.all(jnp.isfinite(w_out)))
        assert bool(jnp.isfinite(cost)) and bool(jnp.isfinite(rmse))

        # CASPAR FP32 tiled linearize kernel (128-wide tile) with near-z=0 points
        X_tile = jnp.repeat(xc_j, 32, axis=0)
        r_tile = jnp.ones((128, 2), dtype=jnp.float32)
        w_tile = jnp.ones((128,), dtype=jnp.float32)
        outs = mosaic_caspar_tiled_bc_linearize(
            Rs,
            ts,
            jnp.asarray(u_np[:12])[None, :],
            X_tile,
            r_tile,
            w_tile,
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            compute_intr_cache=True,
        )
        for arr in outs:
            assert arr is not None and bool(jnp.all(jnp.isfinite(arr)))

        # Runtime CPU/GPU observation projection guard
        proj_rt, z_rt = batch_project_observations(
            np.eye(3, dtype=np.float64)[None, ...],
            np.zeros((1, 3), dtype=np.float64),
            cam.to_unified()[None, :],
            xc_np.astype(np.float64),
            np.zeros((4,), dtype=np.int32),
            np.arange(4, dtype=np.int32),
        )
        assert np.all(np.isfinite(proj_rt)) and np.all(np.isfinite(z_rt))


def test_camera_newton_undistort_fold_and_zero_focal_guard():
    """Newton undistortion near distortion fold and degenerate zero-focal cameras must stay finite."""
    cam_fold = Camera(1, "OPENCV", 640, 480, np.array([500.0, 500.0, 320.0, 240.0, -0.8, 0.5, 0.05, -0.05]))
    u_fold = jnp.asarray(cam_fold.to_unified(), dtype=jnp.float32)
    uv_extreme = jnp.array([[5.0, -5.0], [10.0, 10.0], [0.1, -0.2]], dtype=jnp.float32)
    uv_out = undistort_normalized_unified(uv_extreme, u_fold)
    assert bool(jnp.all(jnp.isfinite(uv_out)))

    px_extreme = jnp.array([[3000.0, -2500.0], [320.0, 240.0]], dtype=jnp.float32)
    uv_bc = unproject_pixels_brown_conrady(px_extreme, u_fold)
    assert bool(jnp.all(jnp.isfinite(uv_bc)))

    cam_zero_f = Camera(2, "PINHOLE", 640, 480, np.array([0.0, 0.0, 320.0, 240.0]))
    u_zf = jnp.asarray(cam_zero_f.to_unified(), dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(unproject_pixels_brown_conrady(px_extreme, u_zf))))
    assert bool(jnp.all(jnp.isfinite(unproject_pixels(px_extreme, u_zf))))


def test_p3p_extreme_scale_invariance_and_fused_pnp():
    """P3P Lambda-Twist and fused estimate_absolute_pose must be accurate at mm and UTM scales."""
    rng = np.random.default_rng(303)
    cam = Camera(1, "PINHOLE", 640, 480, np.array([550.0, 550.0, 320.0, 240.0]))
    ang = np.deg2rad(12.0)
    R_gt = np.array(
        [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]],
        dtype=np.float64,
    )

    for scale, offset in ((1e-3, np.zeros(3)), (1e4, np.array([5e5, 4e6, 1e2]))):
        pts_cam = np.column_stack([
            rng.uniform(-1.5, 1.5, size=80),
            rng.uniform(-1.2, 1.2, size=80),
            rng.uniform(3.0, 7.0, size=80),
        ]) * scale
        C_gt = offset + np.array([0.5, -0.2, -1.0]) * scale
        t_gt = -R_gt @ C_gt
        pts3d = (pts_cam - t_gt[None, :]) @ R_gt  # X_w = R^T (X_c - t)
        uv = pts_cam[:, :2] / pts_cam[:, 2:3]
        pts2d = np.column_stack([uv[:, 0] * 550.0 + 320.0, uv[:, 1] * 550.0 + 240.0])

        # Direct FP32 p3p_lambda_twist on 3 points
        b3 = np.column_stack([uv[:3], np.ones((3, 1))])
        b3 = b3 / np.linalg.norm(b3, axis=-1, keepdims=True)
        Rs_sol, ts_sol, valids = p3p_lambda_twist(
            jnp.asarray(b3, dtype=jnp.float32),
            jnp.asarray(pts3d[:3] - offset[None, :], dtype=jnp.float32),
        )
        Rs_np = np.asarray(Rs_sol)
        val_np = np.asarray(valids)
        assert np.any(val_np)
        min_rot_err = min(
            np.degrees(np.arccos(np.clip(0.5 * (np.trace(Rs_np[k] @ R_gt.T) - 1.0), -1.0, 1.0)))
            for k in range(4)
            if val_np[k]
        )
        assert min_rot_err < 0.5, f"P3P rot err too large at scale={scale}: {min_rot_err}"

        # Fused estimate_absolute_pose (Stage-1 fast path)
        res = estimate_absolute_pose(
            pts2d,
            pts3d - offset[None, :],
            cam,
            config=PnPConfig(num_ransac_iters=512, max_reproj_error=4.0, min_num_inliers=20),
        )
        assert res is not None
        rot_err = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(res.R @ R_gt.T) - 1.0), -1.0, 1.0))))
        assert rot_err < 0.05
        assert res.num_inliers >= 75

    # Also exercise fused Stage-2 fallback (high outlier ratio ~75% -> w=0.25 triggers Stage 2)
    pts_cam = np.column_stack([
        rng.uniform(-1.5, 1.5, size=40),
        rng.uniform(-1.2, 1.2, size=40),
        rng.uniform(3.0, 7.0, size=40),
    ])
    t_gt = np.array([0.4, -0.1, 0.2], dtype=np.float64)
    pts3d_in = (pts_cam - t_gt[None, :]) @ R_gt
    uv_in = pts_cam[:, :2] / pts_cam[:, 2:3]
    pts2d_in = np.column_stack([uv_in[:, 0] * 550.0 + 320.0, uv_in[:, 1] * 550.0 + 240.0])
    pts3d_out = rng.uniform(-5.0, 5.0, size=(120, 3))
    pts2d_out = rng.uniform([20.0, 20.0], [620.0, 460.0], size=(120, 2))
    res_s2 = estimate_absolute_pose(
        np.vstack([pts2d_in, pts2d_out]),
        np.vstack([pts3d_in, pts3d_out]),
        cam,
        config=PnPConfig(num_ransac_iters=1024, max_reproj_error=4.0, min_num_inliers=15, seed=7),
    )
    assert res_s2 is not None
    rot_err_s2 = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(res_s2.R @ R_gt.T) - 1.0), -1.0, 1.0))))
    assert rot_err_s2 < 0.2


def test_seven_point_small_c3_and_homography_degenerate_guard():
    """Cubic solver with tiny leading c3 and homography with Hp1.z==0 must remain finite and accurate."""
    # (1e-10 x^3) + (x - 1)(x + 2) = 1e-10 x^3 + x^2 + x - 2 -> real roots near 1.0 and -2.0
    roots, valid = _solve_cubic_all_real_roots(
        jnp.float64(1e-10), jnp.float64(1.0), jnp.float64(1.0), jnp.float64(-2.0)
    )
    roots_np = np.asarray(roots)[np.asarray(valid)]
    assert np.all(np.isfinite(roots_np))
    assert np.any(np.isclose(roots_np, 1.0, atol=1e-5))
    assert np.any(np.isclose(roots_np, -2.0, atol=1e-5))

    # Homography mapping point to infinity (Hp1[:, 2] == 0)
    H = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -1.0]], dtype=jnp.float32)
    p1 = jnp.array([[1.0, 0.0], [0.5, 0.2]], dtype=jnp.float32)
    p2 = jnp.array([[0.0, 0.0], [-1.0, -0.4]], dtype=jnp.float32)
    err_sq = symmetric_transfer_error_sq(H, p1, p2)
    assert bool(jnp.all(jnp.isfinite(err_sq)))
    assert float(err_sq[0]) > 1e10
    assert float(err_sq[1]) < 1e-4


def test_caspar_ba_respects_caspar_solver_iter_max():
    """CASPAR BA backend must honor cfg.caspar_solver_iter_max instead of cfg.max_iterations."""
    rng = np.random.default_rng(42)
    cam = Camera(1, "SIMPLE_RADIAL", 640, 480, np.array([500.0, 320.0, 240.0, -0.02]))
    N_img, N_pt = 6, 80
    Rs_gt = np.repeat(np.eye(3, dtype=np.float64)[None, ...], N_img, axis=0)
    ts_gt = np.array([[-0.3 * i, 0.05 * (i % 2), 0.0] for i in range(N_img)], dtype=np.float64)
    pts_gt = np.column_stack([
        rng.uniform(-1.5, 1.5, size=N_pt),
        rng.uniform(-1.0, 1.0, size=N_pt),
        rng.uniform(4.0, 7.0, size=N_pt),
    ])
    oi = np.repeat(np.arange(N_img, dtype=np.int32), N_pt)
    op = np.tile(np.arange(N_pt, dtype=np.int32), N_img)
    obs_xy, _ = batch_project_observations(
        Rs_gt, ts_gt, np.repeat(cam.to_unified()[None, :], N_img, axis=0), pts_gt, oi, op
    )
    ts_init = ts_gt + rng.normal(0.0, 0.05, size=ts_gt.shape)
    ts_init[0] = ts_gt[0]
    pts_init = pts_gt + rng.normal(0.0, 0.05, size=pts_gt.shape)

    res = run_bundle_adjustment(
        Rs_init=Rs_gt.copy(),
        ts_init=ts_init,
        pts3d_init=pts_init,
        cameras=[cam],
        img_cam_indices=np.zeros((N_img,), dtype=np.int32),
        obs_img_idx=oi,
        obs_pt_idx=op,
        obs_xy=obs_xy,
        fixed_img_mask=np.array([True] + [False] * (N_img - 1)),
        config=BAConfig(
            backend="caspar",
            max_iterations=50,
            caspar_solver_iter_max=4,
            refine_focal_length=False,
            refine_extra_params=False,
            use_float64=False,
        ),
    )
    assert res.num_iterations <= 4
    assert np.all(np.isfinite(res.Rs)) and np.all(np.isfinite(res.ts)) and np.all(np.isfinite(res.pts3d))


def test_global_positioning_bata_cholesky_recovery():
    """Stage-A BATA + Stage-B Joint LM must stay finite even with poorly conditioned edge weights."""
    rng = np.random.default_rng(77)
    N, P = 5, 40
    Rs = np.repeat(np.eye(3, dtype=np.float64)[None, ...], N, axis=0)
    C_gt = np.array([[i * 0.8, 0.1 * (i % 2), 0.0] for i in range(N)], dtype=np.float64)
    X_gt = np.column_stack([
        rng.uniform(-1.0, 4.0, size=P),
        rng.uniform(-1.0, 1.0, size=P),
        rng.uniform(4.0, 7.0, size=P),
    ])
    oi = np.repeat(np.arange(N, dtype=np.int32), P)
    op = np.tile(np.arange(P, dtype=np.int32), N)
    rel = X_gt[op] - C_gt[oi]
    obs_uv = rel[:, :2] / rel[:, 2:3]

    # Include an extreme-weight edge alongside normal edges to stress Stage-A Cholesky conditioning
    edge_i = np.array([0, 1, 2, 3, 0], dtype=np.int32)
    edge_j = np.array([1, 2, 3, 4, 2], dtype=np.int32)
    t_ij = C_gt[edge_j] - C_gt[edge_i]
    t_ij /= np.maximum(np.linalg.norm(t_ij, axis=-1, keepdims=True), 1e-12)
    edge_w = np.array([1e6, 1.0, 1.0, 1e-6, 1.0], dtype=np.float64)

    C_est, X_est = solve_global_positioning_joint_gpu(
        num_nodes=N,
        Rs_global=Rs,
        obs_img=oi,
        obs_pt=op,
        obs_uv=obs_uv,
        num_points=P,
        edge_i=edge_i,
        edge_j=edge_j,
        t_ij=t_ij,
        edge_weights=edge_w,
        cc_weight_ratio=1.0,
        bata_iters=15,
        lm_iters=25,
        random_seed=7,
    )
    assert np.all(np.isfinite(C_est)) and np.all(np.isfinite(X_est))


def test_delaunay_mesher_filters_non_finite_inputs():
    """delaunay_surface_reconstruction must cleanly drop NaN/Inf points and camera centers."""
    rng = np.random.default_rng(11)
    pts = rng.normal(0.0, 1.0, size=(60, 3)).astype(np.float32)
    pts = pts / np.maximum(np.linalg.norm(pts, axis=-1, keepdims=True), 1e-6)
    pts[0] = [np.nan, 0.0, 1.0]
    pts[5] = [np.inf, -np.inf, 0.0]
    rgb = rng.integers(0, 256, size=(60, 3), dtype=np.uint8)
    cams = np.array([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float32)
    obs_cam = np.zeros((60,), dtype=np.int32)
    obs_cam[2] = 3  # references the non-finite camera center
    mesh = delaunay_surface_reconstruction(pts, cams, obs_cam, rgb=rgb)
    assert mesh.vertices.shape[0] > 0 and mesh.faces.shape[0] > 0
    assert np.all(np.isfinite(mesh.vertices))


def test_png_exif_fast_parser_plain_and_exif_chunk(tmp_path):
    """Fast PNG chunk scanner must match Pillow for plain PNGs and PNGs with eXIf chunks."""
    plain_path = tmp_path / "plain.png"
    img = Image.fromarray(np.zeros((16, 24, 3), dtype=np.uint8))
    img.save(plain_path)
    meta_plain = parse_exif_metadata(str(plain_path), 24, 16)
    assert meta_plain.focal_length_mm is None and meta_plain.make == ""

    # Build a valid PNG containing an eXIf chunk with TIFF FocalLength=35mm and Make="TestCam"
    exif_obj = Image.Exif()
    exif_obj[0x010F] = "TestCam"       # Make
    exif_obj[0x0110] = "ModelX"        # Model
    exif_obj[0x920A] = 35.0            # FocalLength
    exif_bytes = exif_obj.tobytes()
    # Strip "Exif\x00\x00" header if Pillow added it (PNG eXIf chunk stores raw TIFF header)
    tiff_payload = exif_bytes[6:] if exif_bytes.startswith(b"Exif\x00\x00") else exif_bytes

    raw_png = plain_path.read_bytes()
    # Insert eXIf chunk right before IEND (last 12 bytes)
    chunk = (
        struct.pack(">I", len(tiff_payload))
        + b"eXIf"
        + tiff_payload
        + struct.pack(">I", zlib.crc32(b"eXIf" + tiff_payload) & 0xFFFFFFFF)
    )
    exif_png_path = tmp_path / "with_exif.png"
    exif_png_path.write_bytes(raw_png[:-12] + chunk + raw_png[-12:])

    meta_exif = parse_exif_metadata(str(exif_png_path), 24, 16)
    assert meta_exif.make == "TestCam"
    assert meta_exif.model == "ModelX"
    assert meta_exif.focal_length_mm is not None and abs(meta_exif.focal_length_mm - 35.0) < 1e-3


def test_focal_calibration_closed_form_matches_direct_svd():
    """Closed-form 2x2 Gram focal calibration must match direct SVD and recover ground-truth focal."""
    rng = np.random.default_rng(123)
    f_gt = 620.0
    W, H = 640, 480
    K_gt = np.array([[f_gt, 0.0, W * 0.5], [0.0, f_gt, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K_gt)

    cameras = {1: Camera(1, "SIMPLE_RADIAL", W, H, np.array([768.0, W * 0.5, H * 0.5, 0.0]), prior_focal_length=False)}
    image_metas = {i: ImageMeta(i, f"img_{i}.png", 1) for i in range(1, 7)}

    pair_geoms = {}
    for i in range(1, 7):
        for j in range(i + 1, 7):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            theta = rng.uniform(0.15, 0.45)
            K_skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(3) + np.sin(theta) * K_skew + (1 - np.cos(theta)) * (K_skew @ K_skew)
            t = rng.normal(size=3)
            t /= np.linalg.norm(t)
            tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
            E = tx @ R
            F = K_inv.T @ E @ K_inv
            pair_geoms[(i, j)] = {"F": F, "num_inliers": 200, "h_ratio": 0.2}

    updated = calibrate_focal_lengths_from_fundamental(cameras, image_metas, pair_geoms)
    assert 1 in updated
    assert abs(updated[1] - f_gt) / f_gt < 0.02
    assert abs(cameras[1].params[0] - f_gt) / f_gt < 0.02


def test_fusion_shared_bank_strided_and_poisson_gpu_active_cells_parity():
    """Shared-bank strided fusion and GPU active-cell Poisson must match CPU reference identically."""
    rng = np.random.default_rng(909)
    H, W = 24, 32
    K = np.array([[42.0, 0.0, W * 0.5], [0.0, 42.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    views = {}
    ests = {}
    for idx in range(3):
        iid = idx + 1
        t = np.array([-0.25 * idx, 0.0, 0.0], dtype=np.float32)
        rgb = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        gray = rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32)
        views[iid] = UndistortedView(iid, f"v{iid}.png", rgb, gray, K, np.eye(3, dtype=np.float32), t, W, H)
        depth = np.full((H, W), 3.0, dtype=np.float32)
        normal = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H, W, 3)).copy()
        cost = np.full((H, W), 0.1, dtype=np.float32)
        ests[iid] = DenseViewEstimate(iid, depth, normal, cost, 1.0, 5.0, [j + 1 for j in range(3) if j != idx])

    for stride in (1, 2):
        for dedup in (True, False):
            fcfg_gpu = FusionConfig(
                min_num_consistent=2, max_reproj_error=2.0, max_depth_error=0.05,
                max_normal_error_deg=20.0, max_ncc_cost=0.5, deduplicate=dedup,
                voxel_gsd_factor=0.0, stride=stride,
            )
            fcfg_ref = FusionConfig(
                min_num_consistent=2, max_reproj_error=2.0, max_depth_error=0.05,
                max_normal_error_deg=20.0, max_ncc_cost=0.5, deduplicate=dedup,
                voxel_gsd_factor=0.0, stride=stride, cache_size_gb=0.5,
            )
            c_gpu = fuse_dense_views(views, ests, config=fcfg_gpu, verbose=False)
            c_ref = fuse_dense_views(views, ests, config=fcfg_ref, verbose=False)
            assert c_gpu.xyz.shape == c_ref.xyz.shape and c_gpu.xyz.shape[0] > 0
            assert np.allclose(c_gpu.xyz, c_ref.xyz, atol=1e-5)
            assert np.allclose(c_gpu.normals, c_ref.normals, atol=1e-5)
            assert np.array_equal(c_gpu.rgb, c_ref.rgb)
            assert np.array_equal(c_gpu.support_views, c_ref.support_views)

    # Poisson GPU active-cell bitmask + GPU CUB dedup + GPU RGB sampling parity vs CPU Marching Tets
    phi = rng.uniform(0.0, 2.0 * np.pi, size=4000)
    costh = rng.uniform(-1.0, 1.0, size=4000)
    sinth = np.sqrt(1.0 - costh * costh)
    nrms = np.column_stack([sinth * np.cos(phi), sinth * np.sin(phi), costh]).astype(np.float32)
    nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-8)
    pts = nrms * 1.0
    rgb_pts = np.clip((nrms * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    mesh_trim = poisson_surface_reconstruction(
        pts, nrms, rgb=rgb_pts, grid_resolution=64, trim_density_percentile=10.0, pcg_iters=15
    )
    assert mesh_trim.vertices.shape[0] > 500 and mesh_trim.faces.shape[0] > 500
    assert mesh_trim.vertex_colors is not None and mesh_trim.vertex_colors.shape == mesh_trim.vertices.shape
    radii = np.linalg.norm(mesh_trim.vertices, axis=-1)
    assert abs(float(np.median(radii)) - 1.0) < 0.05

    # Bit-exact parity of GPU active-cell bitmask + gather + GPU CUB dedup + GPU RGB vs CPU reference
    G = 64
    bmin, bmax = pts.min(axis=0), pts.max(axis=0)
    pad_ext = max(float(np.max(bmax - bmin)) * 1.25, 1e-4)
    origin = 0.5 * (bmin + bmax) - 0.5 * pad_ext
    scale = (G - 1.0) / pad_ext
    pts_g = (pts - origin[None, :]) * scale
    from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array, pad_with_mask
    from pallax.dense.meshing import (
        _gather_cell_vals_gpu,
        _marching_tets_from_cells,
        _poisson_active_cells_gpu,
        _splat_rgb_grid_gpu,
        _unpack_active_bitmask,
    )

    B = bucket_size(pts_g.shape[0], min_bucket=65536)
    p_pad, v_pad = pad_with_mask(pts_g.astype(np.float32), B, fill_value=1.0)
    n_pad = pad_array(nrms, B, fill_value=0.0)
    rgb_pad = pad_array(rgb_pts, B, fill_value=0)
    p_j, n_j, v_j, rgb_j = jax.device_put((p_pad, n_pad, v_pad, rgb_pad))
    chi_j, dens_j, iso_j = _solve_screened_poisson_3d_gpu(p_j, n_j, v_j, 2.0, np.int32(15), G)
    rgb_g_j, cov_g_j = _splat_rgb_grid_gpu(p_j, rgb_j, v_j, G)

    for trim_p in (0.0, 10.0):
        val_j, packed_j = _poisson_active_cells_gpu(
            chi_j, dens_j, iso_j, p_j, v_j, float(trim_p), G, trim_p > 0.0
        )
        cx, cy, cz = _unpack_active_bitmask(np.asarray(jax.device_get(packed_j), dtype=np.uint32))
        B_a = coarse_bucket_size(cx.shape[0], min_bucket=16384, factor=2)
        cvals = np.asarray(
            jax.device_get(
                _gather_cell_vals_gpu(
                    val_j,
                    pad_array(cx, B_a, fill_value=0),
                    pad_array(cy, B_a, fill_value=0),
                    pad_array(cz, B_a, fill_value=0),
                )
            ),
            dtype=np.float32,
        )[: cx.shape[0]]
        verts_gpu, faces_gpu, vc_gpu, vcov_gpu = _marching_tets_from_cells(
            cx, cy, cz, cvals, G, rgb_grid_j=rgb_g_j, cov_grid_j=cov_g_j
        )

        chi_np, dens_np, iso_np, rgb_g_np, cov_g_np = jax.device_get((chi_j, dens_j, iso_j, rgb_g_j, cov_g_j))
        dens_th = 0.0
        if trim_p > 0.0:
            idx_i = np.clip(np.round(pts_g).astype(np.int32), 0, G - 1)
            dens_th = float(np.percentile(np.asarray(dens_np)[idx_i[:, 0], idx_i[:, 1], idx_i[:, 2]], trim_p)) * 0.35
        verts_ref, faces_ref = _extract_isosurface_marching_tets(
            np.asarray(chi_np), np.asarray(dens_np), float(iso_np), density_thresh=dens_th
        )
        assert verts_gpu.shape == verts_ref.shape and verts_gpu.shape[0] > 500
        assert faces_gpu.shape == faces_ref.shape
        vi_g = np.clip(np.rint(verts_gpu).astype(np.int32), 0, G - 1)
        assert np.array_equal(vc_gpu, np.asarray(rgb_g_np)[vi_g[:, 0], vi_g[:, 1], vi_g[:, 2]])
        assert np.array_equal(vcov_gpu, np.asarray(cov_g_np)[vi_g[:, 0], vi_g[:, 1], vi_g[:, 2]])

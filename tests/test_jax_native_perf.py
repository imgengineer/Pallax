"""Tests for JAX-native performance optimizations (JAX 0.12+, Mosaic GPU, AOT, Matrix-Free BA, SPMD)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.aot_cache import (
    export_pallax_aot_bundle,
    export_function_aot,
    load_pallax_aot_bundle,
    load_function_aot,
)
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import BAConfig, MatchConfig, MVSConfig, SiftConfig
from pallax.kernels.distributed import (
    sharded_extract_sift_batch,
    sharded_match_pairs_batch,
    sharded_patchmatch_mvs,
)
from pallax.features import extract_sift_batch_gpu, extract_sift_from_gray
from pallax.geometry import (
    rodrigues_to_rotmat,
    sampson_error_sq,
    se3_transform,
    symmetric_transfer_error_sq,
)
from pallax.kernels.mosaic import (
    has_mosaic_gpu,
    mosaic_dog_extrema_3d,
    mosaic_homography_msac_scores,
    mosaic_match_descriptors_top2,
    mosaic_pnp_msac_scores,
    mosaic_sampson_msac_scores,
    mosaic_separable_blur_2d,
)
from pallax.dense.mvs import run_patchmatch_mvs
from pallax.geometry.undistort import UndistortedView, undistort_view, undistort_views_batch


def _xla_ref_blur_2d(img: jnp.ndarray, sigma: float, truncate: float = 3.0) -> jnp.ndarray:
    radius = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k = k / np.sum(k)
    k1d = jnp.asarray(k, dtype=jnp.float32)
    r = k1d.shape[0] // 2
    x_p = jnp.pad(img, ((0, 0), (r, r)), mode="edge")[None, :, :, None]
    x_p = jax.lax.conv_general_dilated(
        x_p, k1d[None, :, None, None], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    x_p = jnp.pad(x_p[0, :, :, 0], ((r, r), (0, 0)), mode="edge")[None, :, :, None]
    x_p = jax.lax.conv_general_dilated(
        x_p, k1d[:, None, None, None], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return x_p[0, :, :, 0]


def _xla_ref_extrema_3d(dog: jnp.ndarray, peak_thresh_pre: float) -> jnp.ndarray:
    L, H, W = dog.shape
    S = L - 2
    center = dog[1 : S + 1, 1:-1, 1:-1]
    max_2d = jax.lax.reduce_window(
        dog, -jnp.inf, jax.lax.max, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    min_2d = jax.lax.reduce_window(
        dog, jnp.inf, jax.lax.min, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    is_max = (center > peak_thresh_pre) & (center > max_2d[0:S]) & (center > max_2d[2 : S + 2])
    is_min = (center < -peak_thresh_pre) & (center < min_2d[0:S]) & (center < min_2d[2 : S + 2])
    for dy in (-1, 0, 1):
        y_slice = slice(1 + dy, H - 1 + dy)
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = dog[1 : S + 1, y_slice, slice(1 + dx, W - 1 + dx)]
            is_max = is_max & (center > nb)
            is_min = is_min & (center < nb)
    return is_max | is_min


def _make_textured_gray(h: int, w: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (
        0.35
        + 0.25 * np.sin(xx / 9.0 + seed) * np.cos(yy / 11.0 - seed)
        + 0.20 * np.sin((xx + yy) / 5.0)
        + 0.12 * rng.standard_normal((h, w)).astype(np.float32)
    )
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_mosaic_gpu_kernels_exact_and_vmap():
    """Verify Mosaic GPU blur & 3D DoG extrema match XLA reference and stay exact under jax.vmap."""
    if jax.devices()[0].platform == "gpu":
        assert has_mosaic_gpu(), "Expected Pallas Mosaic GPU to be active on CUDA GPU"

    rng = np.random.default_rng(123)
    imgs = jnp.asarray(rng.random((3, 137, 261), dtype=np.float32))
    sigma = 1.6

    # 1. Separable 2D blur: exact vs XLA and vmap-invariant
    blur_single = jax.jit(lambda x: mosaic_separable_blur_2d(x, sigma))
    blur_vmap = jax.jit(jax.vmap(lambda x: mosaic_separable_blur_2d(x, sigma)))
    ref_0 = np.asarray(jax.jit(lambda x: _xla_ref_blur_2d(x, sigma))(imgs[0]))
    got_0 = np.asarray(blur_single(imgs[0]))
    got_b = np.asarray(blur_vmap(imgs))

    assert float(np.max(np.abs(got_0 - ref_0))) < 2e-5
    assert float(np.max(np.abs(got_b[0] - got_0))) < 1e-6
    for i in range(3):
        ref_i = np.asarray(jax.jit(lambda x: _xla_ref_blur_2d(x, sigma))(imgs[i]))
        assert float(np.max(np.abs(got_b[i] - ref_i))) < 2e-5

    # 2. 3D DoG extrema: exact bool parity vs XLA and vmap-invariant
    dogs = jnp.asarray(rng.standard_normal((3, 5, 137, 261)).astype(np.float32))
    thresh = 0.015
    ext_single = jax.jit(lambda d: mosaic_dog_extrema_3d(d, thresh))
    ext_vmap = jax.jit(jax.vmap(lambda d: mosaic_dog_extrema_3d(d, thresh)))
    ref_e0 = np.asarray(jax.jit(lambda d: _xla_ref_extrema_3d(d, thresh))(dogs[0]))
    got_e0 = np.asarray(ext_single(dogs[0]))
    got_eb = np.asarray(ext_vmap(dogs))

    assert np.array_equal(got_e0, ref_e0)
    assert np.array_equal(got_eb[0], got_e0)
    for i in range(3):
        ref_ei = np.asarray(jax.jit(lambda d: _xla_ref_extrema_3d(d, thresh))(dogs[i]))
        assert np.array_equal(got_eb[i], ref_ei)

    # 3. Batched SIFT matches single-image SIFT
    grays = [_make_textured_gray(160, 200, seed=10 + i) for i in range(3)]
    cfg = SiftConfig(num_octaves=3, max_num_features=256)
    f_single = [extract_sift_from_gray(g, config=cfg) for g in grays]
    f_batch = extract_sift_batch_gpu(grays, config=cfg)
    assert len(f_batch) == 3
    for a, b in zip(f_single, f_batch):
        assert a.keypoints.shape == b.keypoints.shape
        assert a.keypoints.shape[0] > 20
        assert float(np.max(np.abs(a.keypoints - b.keypoints))) < 5e-4
        assert float(np.max(np.abs(a.descriptors - b.descriptors))) < 5e-4


def test_mosaic_gpu_ransac_matching_pnp_exact_and_vmap():
    """Verify Mosaic GPU Sampson, Homography, Split-Row Matching, and PnP MSAC vs XLA + jax.vmap."""
    if jax.devices()[0].platform == "gpu":
        assert has_mosaic_gpu(), "Expected Pallas Mosaic GPU to be active on CUDA GPU"

    rng = np.random.default_rng(777)

    # 1. Sampson MSAC: non-multiple-of-4 H=37, non-multiple-of-128 N=317 + vmap over P=6 pairs
    P, H, N = 6, 37, 317
    Fs = jnp.asarray(rng.standard_normal((P, H, 3, 3)) * 1e-3, dtype=jnp.float32)
    x1 = jnp.asarray(rng.uniform(0.0, 1000.0, (P, N, 2)), dtype=jnp.float32)
    x2 = jnp.asarray(rng.uniform(0.0, 1000.0, (P, N, 2)), dtype=jnp.float32)
    vm = jnp.asarray(rng.uniform(0.0, 1.0, (P, N)) > 0.15)
    tsq = jnp.float32(16.0)

    def _xla_sampson_one(F_b, p1, p2, m, t):
        mf = m.astype(jnp.float32)
        return jax.vmap(lambda F: jnp.sum(jnp.minimum(sampson_error_sq(F, p1, p2), t) * mf))(F_b)

    ref_s = np.asarray(jax.jit(jax.vmap(_xla_sampson_one, in_axes=(0, 0, 0, 0, None)))(Fs, x1, x2, vm, tsq))
    got_s0 = np.asarray(jax.jit(mosaic_sampson_msac_scores)(Fs[0], x1[0], x2[0], vm[0], tsq))
    got_sb = np.asarray(
        jax.jit(jax.vmap(mosaic_sampson_msac_scores, in_axes=(0, 0, 0, 0, None)))(Fs, x1, x2, vm, tsq)
    )
    assert float(np.max(np.abs(got_s0 - ref_s[0])) / max(float(np.max(np.abs(ref_s[0]))), 1.0)) < 1e-5
    assert float(np.max(np.abs(got_sb - ref_s)) / max(float(np.max(np.abs(ref_s))), 1.0)) < 1e-5
    assert float(np.max(np.abs(got_sb[0] - got_s0))) < 1e-5

    # 2. Homography MSAC: includes singular matrices (det=0) + non-multiple N=291 + vmap
    P_h, H_h, N_h = 5, 29, 291
    Hs_np = (np.eye(3)[None, None] + rng.standard_normal((P_h, H_h, 3, 3)) * 0.05).astype(np.float32)
    Hs_np[:, 0] = 0.0  # singular zero matrix
    Hs_np[:, 3, 2, :] = Hs_np[:, 3, 1, :]  # singular rank-2 matrix
    Hs = jnp.asarray(Hs_np, dtype=jnp.float32)
    hx1 = jnp.asarray(rng.uniform(0.0, 1000.0, (P_h, N_h, 2)), dtype=jnp.float32)
    hx2 = jnp.asarray(rng.uniform(0.0, 1000.0, (P_h, N_h, 2)), dtype=jnp.float32)
    hvm = jnp.asarray(rng.uniform(0.0, 1.0, (P_h, N_h)) > 0.15)

    def _xla_homog_one(H_b, p1, p2, m, t):
        mf = m.astype(jnp.float32)
        return jax.vmap(lambda Hm: jnp.sum(jnp.minimum(symmetric_transfer_error_sq(Hm, p1, p2), t) * mf))(H_b)

    ref_h = np.asarray(jax.jit(jax.vmap(_xla_homog_one, in_axes=(0, 0, 0, 0, None)))(Hs, hx1, hx2, hvm, tsq))
    got_h0 = np.asarray(jax.jit(mosaic_homography_msac_scores)(Hs[0], hx1[0], hx2[0], hvm[0], tsq))
    got_hb = np.asarray(
        jax.jit(jax.vmap(mosaic_homography_msac_scores, in_axes=(0, 0, 0, 0, None)))(Hs, hx1, hx2, hvm, tsq)
    )
    assert float(np.max(np.abs(got_h0 - ref_h[0])) / max(float(np.max(np.abs(ref_h[0]))), 1.0)) < 1e-5
    assert float(np.max(np.abs(got_hb - ref_h)) / max(float(np.max(np.abs(ref_h))), 1.0)) < 1e-5

    # 3. Split-Row Descriptor Matching Top-2 + Cross-Check (1G+T @ 512, 2G @ 4096, duplicates, vmap)
    for B_m, do_vmap in ((512, True), (4096, False)):
        d1_np = rng.standard_normal((B_m, 128)).astype(np.float32)
        d1_np /= np.linalg.norm(d1_np, axis=-1, keepdims=True)
        d2_np = rng.standard_normal((B_m, 128)).astype(np.float32)
        d2_np /= np.linalg.norm(d2_np, axis=-1, keepdims=True)
        # Inject exact matches and an intentional duplicate descriptor
        d2_np[:120] = d1_np[:120]
        d2_np[120] = d1_np[0]
        v1_j = jnp.asarray(np.arange(B_m) < int(B_m * 0.85))
        v2_j = jnp.asarray(np.arange(B_m) < int(B_m * 0.82))
        d1_j, d2_j = jnp.asarray(d1_np), jnp.asarray(d2_np)

        def _xla_match_ref(a, b, va, vb, cc):
            sim = jnp.matmul(a, b.T, precision=jax.lax.Precision.HIGHEST)
            sim_m = jnp.where(va[:, None] & vb[None, :], sim, -2.0)
            t2v, t2i = jax.lax.top_k(sim_m, k=2)
            nn21 = jnp.argmax(sim_m, axis=0) if cc else None
            return t2i[:, 0], t2v[:, 0], t2v[:, 1], nn21

        for cc in (True, False):
            r_nn12, r_t1, r_t2, r_nn21 = jax.jit(
                lambda a, b, va, vb, _cc=cc: _xla_match_ref(a, b, va, vb, _cc)
            )(d1_j, d2_j, v1_j, v2_j)
            m_nn12, m_t1, m_t2, m_nn21 = jax.jit(
                lambda a, b, va, vb, _cc=cc: mosaic_match_descriptors_top2(
                    a, b, va, vb, cross_check=_cc, use_fp16_tc=False
                )
            )(d1_j, d2_j, v1_j, v2_j)
            v1_np = np.asarray(v1_j)
            v2_np = np.asarray(v2_j)
            assert np.allclose(np.asarray(m_t1)[v1_np], np.asarray(r_t1)[v1_np], atol=1e-5)
            assert np.allclose(np.asarray(m_t2)[v1_np], np.asarray(r_t2)[v1_np], atol=1e-5)
            # Duplicate index 0 has tie between 0 and 120; check all non-tied valid rows exactly
            non_tie = v1_np.copy()
            non_tie[0] = False
            assert np.array_equal(np.asarray(m_nn12)[non_tie], np.asarray(r_nn12)[non_tie])
            if cc:
                assert np.array_equal(np.asarray(m_nn21)[v2_np], np.asarray(r_nn21)[v2_np])

        if do_vmap:
            d1_b = jnp.stack([d1_j, d2_j], axis=0)
            d2_b = jnp.stack([d2_j, d1_j], axis=0)
            v1_b = jnp.stack([v1_j, v2_j], axis=0)
            v2_b = jnp.stack([v2_j, v1_j], axis=0)
            vb_nn12, vb_t1, vb_t2, vb_nn21 = jax.jit(
                jax.vmap(
                    lambda a, b, va, vb: mosaic_match_descriptors_top2(
                        a, b, va, vb, cross_check=True, use_fp16_tc=False
                    )
                )
            )(d1_b, d2_b, v1_b, v2_b)
            s_nn12, s_t1, s_t2, s_nn21 = jax.jit(
                lambda a, b, va, vb: mosaic_match_descriptors_top2(
                    a, b, va, vb, cross_check=True, use_fp16_tc=False
                )
            )(d1_j, d2_j, v1_j, v2_j)
            assert np.array_equal(np.asarray(vb_nn12[0]), np.asarray(s_nn12))
            assert np.allclose(np.asarray(vb_t1[0]), np.asarray(s_t1), atol=1e-6)
            assert np.array_equal(np.asarray(vb_nn21[0]), np.asarray(s_nn21))

    # 4. P3P PnP MSAC: OPENCV distortion + behind-camera points + invalid poses + non-mult N=300 + vmap
    P_p, H_p, N_p = 3, 65, 300
    Rs_p = jnp.asarray(np.eye(3)[None, None] + rng.standard_normal((P_p, H_p, 3, 3)) * 0.08, dtype=jnp.float32)
    ts_p = jnp.asarray(rng.standard_normal((P_p, H_p, 3)), dtype=jnp.float32)
    vals_p = jnp.asarray(rng.uniform(0.0, 1.0, (P_p, H_p)) > 0.25)
    p3_np = rng.uniform(-4.0, 4.0, (P_p, N_p, 3)).astype(np.float32) + np.array([0.0, 0.0, 8.0], dtype=np.float32)
    p3_np[:, :20, 2] = -2.0  # behind camera -> must get penalized to 1e12 -> tsq
    p3_p = jnp.asarray(p3_np, dtype=jnp.float32)
    p2_p = jnp.asarray(rng.uniform(0.0, 1000.0, (P_p, N_p, 2)), dtype=jnp.float32)
    pm_p = jnp.asarray(rng.uniform(0.0, 1.0, (P_p, N_p)) > 0.1)
    cam_ocv = Camera(
        1, "OPENCV", 1000, 800, np.array([950.0, 940.0, 500.0, 400.0, -0.12, 0.03, 0.002, -0.001])
    )
    cam_u = jnp.asarray(cam_ocv.to_unified(), dtype=jnp.float32)

    ref_p = np.asarray(
        jax.jit(
            jax.vmap(
                lambda R, t, ok, x3, x2, m: mosaic_pnp_msac_scores(
                    R, t, ok, x3, x2, m, cam_u, tsq, is_brown_conrady=False
                )
            )
        )(Rs_p, ts_p, vals_p, p3_p, p2_p, pm_p)
    )
    got_p = np.asarray(
        jax.jit(
            jax.vmap(
                lambda R, t, ok, x3, x2, m: mosaic_pnp_msac_scores(
                    R, t, ok, x3, x2, m, cam_u, tsq, is_brown_conrady=True
                )
            )
        )(Rs_p, ts_p, vals_p, p3_p, p2_p, pm_p)
    )
    assert float(np.max(np.abs(got_p - ref_p)) / max(float(np.max(np.abs(ref_p))), 1.0)) < 1e-5


def test_analytical_ba_jacobians_and_gpu_distinct_sampler():
    """Verify exactness of analytical Brown-Conrady/prior Jacobians and GPU distinct sampler."""
    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    from pallax.kernels.buckets import sample_distinct_indices_batch_gpu
    from pallax.solvers.bundle_adjustment import (
        _PROJ_JAC_XC_U,
        _analytical_brown_conrady_jac,
        _analytical_prior_residual_and_jac,
        _project_brown_conrady_fast,
    )

    rng = np.random.default_rng(2026)
    M = 32
    X_cam = jnp.asarray(
        np.column_stack([rng.uniform(-2.0, 2.0, (M, 2)), rng.uniform(1.5, 8.0, (M, 1))]),
        dtype=jnp.float64,
    )
    cam_full = Camera(
        1,
        "FULL_OPENCV",
        1200,
        900,
        np.array([1050.0, 1040.0, 600.0, 450.0, -0.15, 0.04, 0.002, -0.001, -0.01, 0.05, -0.02, 0.008]),
    )
    u_m = jnp.broadcast_to(jnp.asarray(cam_full.to_unified(), dtype=jnp.float64)[None, :], (M, 17))

    # 1. Analytical Brown-Conrady projection & Jacobian vs jacrev
    p_fast = np.asarray(_project_brown_conrady_fast(X_cam, u_m))
    p_ref = np.asarray(project_cam_points(X_cam, u_m))
    assert float(np.max(np.abs(p_fast - p_ref))) < 1e-11

    J_xc_a, J_u_a = _analytical_brown_conrady_jac(X_cam, u_m, has_intr=True)
    J_xc_r, J_u_r = jax.vmap(_PROJ_JAC_XC_U)(X_cam, u_m)
    assert float(np.max(np.abs(np.asarray(J_xc_a - J_xc_r)))) < 1e-10
    assert float(np.max(np.abs(np.asarray(J_u_a - J_u_r)))) < 1e-10

    # 2. Analytical pose-prior Jacobian vs jacfwd
    N_c = 5
    rvecs = jnp.asarray(rng.normal(0.0, 0.3, (N_c, 3)), dtype=jnp.float64)
    Rs = jax.vmap(rodrigues_to_rotmat)(rvecs)
    ts = jnp.asarray(rng.normal(0.0, 2.0, (N_c, 3)), dtype=jnp.float64)
    ppos = jnp.asarray(rng.normal(0.0, 2.0, (N_c, 3)), dtype=jnp.float64)
    pw = jnp.asarray(rng.uniform(0.5, 3.0, (N_c, 3)), dtype=jnp.float64)

    def _prior_res(R_i, t_i, cp, wp, dp):
        R_n = rodrigues_to_rotmat(dp[:3]) @ R_i
        t_n = t_i + dp[3:]
        return wp * (-R_n.T @ t_n - cp)

    r_a, J_a = _analytical_prior_residual_and_jac(Rs, ts, ppos, pw)
    z6 = jnp.zeros((N_c, 6), dtype=jnp.float64)
    r_r = jax.vmap(_prior_res)(Rs, ts, ppos, pw, z6)
    J_r = jax.vmap(jax.jacfwd(_prior_res, argnums=4))(Rs, ts, ppos, pw, z6)
    assert float(np.max(np.abs(np.asarray(r_a - r_r)))) < 1e-12
    assert float(np.max(np.abs(np.asarray(J_a - J_r)))) < 1e-12

    # 3. GPU exact distinct index sampler (including tight edge case M == k == 8)
    for k in (4, 5, 8):
        ms = jnp.array([k, k + 1, 20, 500], dtype=jnp.int32)
        seeds = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
        idx = np.asarray(sample_distinct_indices_batch_gpu(ms, k, 256, seeds))
        assert idx.shape == (4, 256, k)
        for b_i, m_val in enumerate([k, k + 1, 20, 500]):
            assert int(np.min(idx[b_i])) >= 0 and int(np.max(idx[b_i])) < m_val
            s = np.sort(idx[b_i], axis=-1)
            assert np.all(s[:, 1:] > s[:, :-1]), f"Duplicate found for k={k}, M={m_val}"


def test_phase3_pnp_analytical_ba_dynamic_loss_jpeg_and_batched_fusion(tmp_path: Path):
    """Verify Phase 3 analytical PnP LM, dynamic-loss unified BA, DCT-reduced JPEG decode, & batched fusion."""
    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    from PIL import Image
    from pallax.data.dataloader import _read_jpeg_dimensions, decode_image_opencv
    from pallax.dense.fusion import _fuse_single_view_gpu, _fuse_views_batch_gpu
    from pallax.geometry.pnp import refine_pnp_lm

    rng = np.random.default_rng(2027)

    # 1. Analytical Brown-Conrady PnP LM vs jacfwd PnP LM
    cam_ocv = Camera(
        1, "OPENCV", 1000, 800, np.array([920.0, 910.0, 500.0, 400.0, -0.11, 0.03, 0.002, -0.001])
    )
    u_j = jnp.asarray(cam_ocv.to_unified(), dtype=jnp.float64)
    R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.12, -0.18, 0.07], dtype=jnp.float64)))
    t_gt = np.array([0.35, -0.25, 0.4], dtype=np.float64)
    pts3_np = np.column_stack([rng.uniform(-2.0, 2.0, (80, 2)), rng.uniform(3.0, 8.0, (80, 1))])
    pts2_np = np.asarray(
        project_cam_points(
            se3_transform(jnp.asarray(R_gt), jnp.asarray(t_gt), jnp.asarray(pts3_np)), u_j
        ),
        dtype=np.float64,
    ) + rng.normal(0.0, 0.25, size=(80, 2))
    R_init = np.asarray(rodrigues_to_rotmat(jnp.array([0.04, 0.03, -0.03], dtype=jnp.float64))) @ R_gt
    t_init = t_gt + np.array([0.08, -0.06, 0.09])
    in_m = jnp.ones((80,), dtype=bool)
    hd = jnp.asarray(2.0, dtype=jnp.float64)

    R_an, t_an = refine_pnp_lm(
        jnp.asarray(R_init), jnp.asarray(t_init), jnp.asarray(pts2_np), jnp.asarray(pts3_np),
        u_j, in_m, hd, is_brown_conrady=True,
    )
    R_ad, t_ad = refine_pnp_lm(
        jnp.asarray(R_init), jnp.asarray(t_init), jnp.asarray(pts2_np), jnp.asarray(pts3_np),
        u_j, in_m, hd, is_brown_conrady=False,
    )
    assert float(np.max(np.abs(np.asarray(R_an - R_ad)))) < 1e-6
    assert float(np.max(np.abs(np.asarray(t_an - t_ad)))) < 1e-6

    # 2. Unified BA with dynamic loss_type ("linear", "huber", "cauchy") & fixed intrinsics
    N_img, N_pts = 4, 40
    pts_ba = rng.uniform([-1.2, -0.8, 3.5], [1.2, 0.8, 6.0], size=(N_pts, 3))
    Rs_ba, ts_ba = [], []
    for i in range(N_img):
        ang = -0.25 + 0.16 * i
        C = np.array([1.8 * np.sin(ang), 0.1 * i, 0.0])
        z_d = np.array([0.0, 0.0, 5.0]) - C
        z_d /= np.linalg.norm(z_d)
        x_d = np.cross(np.array([0.0, 1.0, 0.0]), z_d)
        x_d /= np.linalg.norm(x_d)
        R_i = np.stack([x_d, np.cross(z_d, x_d), z_d], axis=0)
        Rs_ba.append(R_i)
        ts_ba.append(-R_i @ C)
    Rs_ba, ts_ba = np.stack(Rs_ba, axis=0), np.stack(ts_ba, axis=0)
    cam_ba = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([820.0, 400.0, 300.0, -0.06]))
    u_ba = jnp.asarray(cam_ba.to_unified(), dtype=jnp.float64)
    oi, op, oxy = [], [], []
    for i in range(N_img):
        xy = np.asarray(project_cam_points(se3_transform(jnp.asarray(Rs_ba[i]), jnp.asarray(ts_ba[i]), jnp.asarray(pts_ba)), u_ba))
        for j in range(N_pts):
            oi.append(i)
            op.append(j)
            oxy.append(xy[j])
    Rs_p = Rs_ba.copy()
    ts_p = ts_ba.copy()
    Rs_p[1:] = np.einsum("nij,njk->nik", np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0, 0.01, (N_img - 1, 3))))), Rs_p[1:])
    ts_p[1:] += rng.normal(0, 0.02, (N_img - 1, 3))
    pts_p = pts_ba + rng.normal(0, 0.03, pts_ba.shape)
    u_orig = cam_ba.to_unified().copy()
    for ltype in ("linear", "huber", "cauchy"):
        res_ba = run_bundle_adjustment(
            Rs_p, ts_p, pts_p, [cam_ba], np.zeros(N_img, dtype=np.int32),
            np.array(oi, dtype=np.int32), np.array(op, dtype=np.int32), np.asarray(oxy, dtype=np.float64),
            config=BAConfig(
                max_iterations=25, loss_type=ltype,
                refine_focal_length=False, refine_extra_params=False, use_float64=True,
            ),
        )
        assert res_ba.final_rmse < 1e-4, f"BA failed to converge for loss_type={ltype}: {res_ba.final_rmse}"
        assert np.array_equal(res_ba.cam_unified[0], u_orig), "Fixed-intrinsics BA mutated cam_unified!"

    # 3. JPEG SOF dimension parser & DCT-reduced decode preserves exact original dimensions
    jpg_path = tmp_path / "test_1024x768.jpg"
    arr_rgb = rng.integers(0, 255, size=(768, 1024, 3), dtype=np.uint8)
    Image.fromarray(arr_rgb).save(jpg_path, format="JPEG", quality=92)
    assert _read_jpeg_dimensions(jpg_path.read_bytes()) == (1024, 768)
    for max_sz, exp_wh in ((400, (400, 300)), (200, (200, 150))):
        gray_d, rgb_d, ow, oh, sx, sy = decode_image_opencv(jpg_path, max_image_size=max_sz)
        assert (ow, oh) == (1024, 768)
        assert (rgb_d.shape[1], rgb_d.shape[0]) == exp_wh
        assert gray_d is not None and gray_d.shape == (exp_wh[1], exp_wh[0])
        assert abs(sx - 1024.0 / exp_wh[0]) < 1e-6 and abs(sy - 768.0 / exp_wh[1]) < 1e-6

    # 4. Batched GPU fusion matches single-view GPU fusion exactly
    V, _, H_f, W_f = 3, 2, 24, 32
    depths = jnp.asarray(rng.uniform(2.0, 4.0, (V, H_f, W_f)), dtype=jnp.float32)
    nrms = jnp.zeros((V, H_f, W_f, 3), dtype=jnp.float32).at[..., 2].set(-1.0)
    costs = jnp.full((V, H_f, W_f), 0.1, dtype=jnp.float32)
    Ks = jnp.broadcast_to(jnp.array([[40.0, 0.0, 16.0], [0.0, 40.0, 12.0], [0.0, 0.0, 1.0]], dtype=jnp.float32), (V, 3, 3))
    Rs_f = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (V, 3, 3))
    ts_f = jnp.array([[0.0, 0.0, 0.0], [-0.3, 0.0, 0.0], [-0.6, 0.0, 0.0]], dtype=jnp.float32)
    src_idx = jnp.array([[1, 2], [0, 2], [0, 1]], dtype=jnp.int32)
    xb, nb, cb, sb = _fuse_views_batch_gpu(
        depths, nrms, costs, Ks, Rs_f, ts_f,
        depths[src_idx], nrms[src_idx], costs[src_idx], Ks[src_idx], Rs_f[src_idx], ts_f[src_idx],
        2.0, 0.025, 0.9, 0.55, 0.55, 0.998,
    )
    for vi in range(V):
        xs, ns, cs, ss = _fuse_single_view_gpu(
            depths[vi], nrms[vi], costs[vi], Ks[vi], Rs_f[vi], ts_f[vi],
            depths[src_idx[vi]], nrms[src_idx[vi]], costs[src_idx[vi]],
            Ks[src_idx[vi]], Rs_f[src_idx[vi]], ts_f[src_idx[vi]],
            2.0, 0.025, 0.9, 0.55, 0.55, 0.998,
        )
        assert np.allclose(np.asarray(xb[vi]), np.asarray(xs), atol=1e-6)
        assert np.allclose(np.asarray(nb[vi]), np.asarray(ns), atol=1e-6)
        assert np.array_equal(np.asarray(cb[vi]), np.asarray(cs))
        assert np.array_equal(np.asarray(sb[vi]), np.asarray(ss))


def test_phase4_unproject_bc_dynamic_mosaic_blur_and_tensorized_5pt():
    """Verify Phase 4 analytical Brown-Conrady unproject, dynamic Mosaic blur (single+vmap), & tensorized 5-pt."""
    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    from pallax.geometry.camera import unproject_pixels, unproject_pixels_brown_conrady
    from pallax.geometry import essential_from_pose
    from pallax.kernels.mosaic import mosaic_separable_blur_2d, mosaic_separable_blur_2d_dynamic
    from pallax.geometry.two_view import five_point_essential

    rng = np.random.default_rng(2028)

    # 1. Analytical Brown-Conrady unproject vs general jacfwd unproject on FULL_OPENCV
    cam_full = Camera(
        1,
        "FULL_OPENCV",
        1200,
        900,
        np.array([1050.0, 1040.0, 600.0, 450.0, -0.14, 0.04, 0.002, -0.001, -0.008, 0.05, -0.02, 0.006]),
    )
    u_j = jnp.asarray(cam_full.to_unified(), dtype=jnp.float64)
    px = jnp.asarray(
        np.column_stack([rng.uniform(120.0, 1080.0, (128,)), rng.uniform(90.0, 810.0, (128,))]),
        dtype=jnp.float64,
    )
    uv_fast = np.asarray(unproject_pixels_brown_conrady(px, u_j), dtype=np.float64)
    uv_ref = np.asarray(unproject_pixels(px, u_j), dtype=np.float64)
    assert float(np.max(np.abs(uv_fast - uv_ref))) < 1e-11

    # 2. Dynamic-weight Mosaic GPU separable blur (single + vmap) vs static Mosaic blur
    imgs = jnp.asarray(rng.uniform(0.0, 1.0, (3, 73, 197)), dtype=jnp.float32)
    sigma = 2.15
    r_max = 9
    r_i = int(np.ceil(3.0 * sigma))
    xs = np.arange(-r_i, r_i + 1, dtype=np.float64)
    kw = np.exp(-0.5 * (xs / sigma) ** 2)
    kw = (kw / np.sum(kw)).astype(np.float32)
    w_pad = np.zeros((2 * r_max + 1,), dtype=np.float32)
    w_pad[r_max - r_i : r_max + r_i + 1] = kw
    w_j = jnp.asarray(w_pad, dtype=jnp.float32)

    out_dyn_0 = np.asarray(jax.jit(mosaic_separable_blur_2d_dynamic)(imgs[0], w_j))
    out_ref_0 = np.asarray(jax.jit(lambda x: mosaic_separable_blur_2d(x, sigma))(imgs[0]))
    assert float(np.max(np.abs(out_dyn_0 - out_ref_0))) < 1e-5

    out_dyn_b = np.asarray(jax.jit(jax.vmap(lambda im: mosaic_separable_blur_2d_dynamic(im, w_j)))(imgs))
    assert float(np.max(np.abs(out_dyn_b[0] - out_ref_0))) < 1e-5

    # 3. Tensorized 5-point Nister Essential solver recovers exact GT relative pose
    R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.14, -0.22, 0.08], dtype=jnp.float64)))
    t_gt = np.array([0.55, -0.25, 0.30], dtype=jnp.float64)
    t_gt /= np.linalg.norm(t_gt)
    E_gt = np.array(essential_from_pose(jnp.asarray(R_gt), jnp.asarray(t_gt)), dtype=np.float64, copy=True)
    E_gt = E_gt / np.linalg.norm(E_gt)

    pts3 = np.column_stack([rng.uniform(-1.5, 1.5, (5, 2)), rng.uniform(3.0, 7.0, (5, 1))])
    uv1 = pts3[:, :2] / pts3[:, 2:3]
    p2 = (R_gt @ pts3.T).T + t_gt[None, :]
    uv2 = p2[:, :2] / p2[:, 2:3]
    Es_cand, valids = five_point_essential(jnp.asarray(uv1), jnp.asarray(uv2))
    Es_np = np.asarray(Es_cand, dtype=np.float64)
    val_np = np.asarray(valids, dtype=bool)
    assert np.any(val_np)
    best_dist = min(
        min(np.linalg.norm(Es_np[i] - E_gt), np.linalg.norm(Es_np[i] + E_gt))
        for i in np.nonzero(val_np)[0]
    )
    assert best_dist < 1e-6, f"Tensorized 5-pt Essential deviated from GT: {best_dist}"


def test_jax_export_aot_serialize_and_reload(tmp_path: Path):
    """Verify official jax.export AOT serialization & reload for Pallax GPU kernels."""
    # Single function roundtrip
    fn = jax.jit(lambda x, y: jnp.matmul(x, y.T) + 1.0)
    a = jnp.ones((16, 32), dtype=jnp.float32) * 0.5
    b = jnp.ones((8, 32), dtype=jnp.float32) * 0.25
    aot_file = export_function_aot(fn, (a, b), tmp_path / "dot.jaxaot")
    assert aot_file.exists() and aot_file.stat().st_size > 100
    reloaded = load_function_aot(aot_file)
    assert np.allclose(np.asarray(reloaded(a, b)), np.asarray(fn(a, b)), atol=1e-6)

    # Full Pallax AOT bundle roundtrip
    bundle_dir = tmp_path / "aot_bundle"
    exported = export_pallax_aot_bundle(
        bundle_dir,
        image_shape=(64, 96),
        desc_bucket=128,
        pair_bucket=4,
        pts_bucket=64,
    )
    assert {"sift_blur", "match_descriptors", "two_view_prep", "undistort_rgb"} <= set(exported.keys())
    assert (bundle_dir / "manifest.json").exists()

    loaded = load_pallax_aot_bundle(bundle_dir)
    img = jnp.asarray(_make_textured_gray(64, 96, seed=7))
    blur_out = np.asarray(loaded["sift_blur"](img))
    assert blur_out.shape == (64, 96) and np.all(np.isfinite(blur_out))

    rng = np.random.default_rng(7)
    d1 = rng.standard_normal((128, 128)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 = d1.copy()
    v = jnp.ones((128,), dtype=bool)
    nn12, valid, _ = loaded["match_descriptors"](
        jnp.asarray(d1), jnp.asarray(d2), v, v, jnp.float32(0.8), jnp.float32(0.85)
    )
    assert int(np.sum(np.asarray(valid))) == 128
    assert np.array_equal(np.asarray(nn12), np.arange(128, dtype=np.int32))

    # Runtime AOT activation & end-to-end dispatch through match_descriptors and undistort_view
    from pallax.kernels.aot_cache import activate_aot_bundle, clear_active_aot_bundle, get_active_aot_kernel
    from pallax.features.matching import match_descriptors
    from pallax.kernels.runtime import configure_jax_runtime
    from pallax.geometry.undistort import undistort_view

    rt_bundle = tmp_path / "aot_runtime_bundle"
    export_pallax_aot_bundle(
        rt_bundle,
        image_shape=(64, 96),
        desc_bucket=512,
        pair_bucket=4,
        pts_bucket=64,
    )
    try:
        configure_jax_runtime(aot_cache_dir=rt_bundle)
        assert get_active_aot_kernel("match_descriptors", (512, 512, True)) is not None
        assert get_active_aot_kernel("undistort_rgb", (64, 96)) is not None

        d_sub = rng.standard_normal((200, 128)).astype(np.float32)
        d_sub /= np.linalg.norm(d_sub, axis=-1, keepdims=True)
        m_aot = match_descriptors(d_sub, d_sub, config=MatchConfig(max_ratio=0.8, max_distance=0.85, cross_check=True))
        assert m_aot.shape[0] == 200
        assert np.array_equal(m_aot[:, 0], m_aot[:, 1])

        cam_u = Camera(1, "PINHOLE", 96, 64, np.array([80.0, 80.0, 48.0, 32.0], dtype=np.float64))
        rgb_u = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
        uv_aot = undistort_view(1, "img.png", rgb_u, cam_u, np.eye(3), np.zeros(3), max_image_size=96)
        clear_active_aot_bundle()
        assert get_active_aot_kernel("match_descriptors", (512, 512, True)) is None
        uv_jit = undistort_view(1, "img.png", rgb_u, cam_u, np.eye(3), np.zeros(3), max_image_size=96)
        np.testing.assert_array_equal(uv_aot.rgb, uv_jit.rgb)
        assert activate_aot_bundle(tmp_path / "missing_dir") == {}
    finally:
        clear_active_aot_bundle()


def test_matrix_free_jvp_vjp_ba_matches_cholesky():
    """Verify Matrix-Free jax.jvp/jax.vjp Schur-PCG BA matches exact Cholesky BA (<1e-4 px)."""
    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(2025)
    N_img = 6
    N_pts = 90
    cam_gt = Camera(
        camera_id=1,
        model="SIMPLE_RADIAL",
        width=800,
        height=600,
        params=np.array([850.0, 400.0, 300.0, -0.08], dtype=np.float64),
    )

    # Generate circular camera rig looking at a 3D point cloud centered at [0, 0, 5]
    pts_gt = rng.uniform([-1.5, -1.0, 3.8], [1.5, 1.0, 6.2], size=(N_pts, 3))
    Rs_gt, ts_gt = [], []
    for i in range(N_img):
        ang = -0.35 + 0.14 * i
        C = np.array([2.2 * np.sin(ang), 0.15 * np.cos(2 * ang), 0.2 * (1.0 - np.cos(ang))])
        z_dir = np.array([0.0, 0.0, 5.0]) - C
        z_dir /= np.linalg.norm(z_dir)
        x_dir = np.cross(np.array([0.0, 1.0, 0.0]), z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
    Rs_gt = np.stack(Rs_gt, axis=0)
    ts_gt = np.stack(ts_gt, axis=0)

    # Project exact noise-free observations
    obs_img_list, obs_pt_list, obs_xy_list = [], [], []
    u_gt = jnp.asarray(cam_gt.to_unified(), dtype=jnp.float64)
    for i in range(N_img):
        X_cam = se3_transform(
            jnp.asarray(Rs_gt[i], dtype=jnp.float64),
            jnp.asarray(ts_gt[i], dtype=jnp.float64),
            jnp.asarray(pts_gt, dtype=jnp.float64),
        )
        xy = np.asarray(project_cam_points(X_cam, u_gt), dtype=np.float64)
        for j in range(N_pts):
            obs_img_list.append(i)
            obs_pt_list.append(j)
            obs_xy_list.append(xy[j])

    obs_img = np.array(obs_img_list, dtype=np.int32)
    obs_pt = np.array(obs_pt_list, dtype=np.int32)
    obs_xy = np.stack(obs_xy_list, axis=0)
    img_cam_idx = np.zeros(N_img, dtype=np.int32)

    # Perturb poses (except camera 0), 3D points, AND camera intrinsics (f & k1)
    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    for i in range(1, N_img):
        dR = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.015, size=3), dtype=jnp.float64)))
        Rs_init[i] = dR @ Rs_gt[i]
        ts_init[i] = ts_gt[i] + rng.normal(0.0, 0.03, size=3)
    pts_init = pts_gt + rng.normal(0.0, 0.04, size=pts_gt.shape)
    cam_init = Camera(
        camera_id=1,
        model="SIMPLE_RADIAL",
        width=800,
        height=600,
        params=np.array([825.0, 400.0, 300.0, -0.05], dtype=np.float64),
    )

    # 1. With intrinsics refinement (has_intr=True)
    cfg_chol = BAConfig(
        max_iterations=35,
        loss_type="huber",
        refine_focal_length=True,
        refine_extra_params=True,
        use_float64=True,
    )
    cfg_mf = BAConfig(
        max_iterations=35,
        loss_type="huber",
        refine_focal_length=True,
        refine_extra_params=True,
        use_float64=True,
        matrix_free_jvp=True,
        pcg_max_iters=200,
        pcg_tol=1e-7,
    )
    res_chol = run_bundle_adjustment(
        Rs_init, ts_init, pts_init, [cam_init], img_cam_idx, obs_img, obs_pt, obs_xy, config=cfg_chol
    )
    res_mf = run_bundle_adjustment(
        Rs_init, ts_init, pts_init, [cam_init], img_cam_idx, obs_img, obs_pt, obs_xy, config=cfg_mf
    )

    assert res_chol.solver_mode == "cholesky"
    assert res_mf.solver_mode == "pcg_matrix_free"
    assert res_chol.final_rmse < 1e-4
    assert res_mf.final_rmse < 1e-4
    assert abs(res_mf.cam_unified[0, 0] - res_chol.cam_unified[0, 0]) < 1e-2
    assert abs(res_mf.cam_unified[0, 4] - res_chol.cam_unified[0, 4]) < 1e-4

    # 2. Fixed intrinsics (has_intr=False) + pose priors
    prior_pos = np.stack([-Rs_gt[i].T @ ts_gt[i] for i in range(N_img)], axis=0)
    prior_w = np.ones((N_img, 3), dtype=np.float64) * 2.0
    cfg_mf_fixed = BAConfig(
        max_iterations=30,
        refine_focal_length=False,
        refine_extra_params=False,
        use_float64=True,
        matrix_free_jvp=True,
        pcg_max_iters=150,
        pcg_tol=1e-7,
    )
    res_mf_p = run_bundle_adjustment(
        Rs_init,
        ts_init,
        pts_init,
        [cam_gt],
        img_cam_idx,
        obs_img,
        obs_pt,
        obs_xy,
        pose_prior_positions=prior_pos,
        pose_prior_weights=prior_w,
        config=cfg_mf_fixed,
    )
    assert res_mf_p.solver_mode == "pcg_matrix_free"
    assert res_mf_p.final_rmse < 1e-4


def test_spmd_sharding_multi_device_parity():
    """Verify jax.sharding SPMD on current device AND 4-device simulated multi-GPU Mesh('data': 4)."""
    # 1. Verify batched undistortion + sharded SIFT/Match/MVS on active backend (GPU on Colab T4!)
    grays = [_make_textured_gray(96, 128, seed=30 + i) for i in range(4)]
    sift_cfg = SiftConfig(num_octaves=2, max_num_features=128)
    feats_sh = sharded_extract_sift_batch(grays, config=sift_cfg)
    assert len(feats_sh) == 4
    _ = {i + 1: feats_sh[i] for i in range(4)}

    # Identical image pair must match cleanly via sharded matcher
    feats_dup = {1: feats_sh[0], 2: feats_sh[0], 3: feats_sh[1], 4: feats_sh[1]}
    m_sh = sharded_match_pairs_batch(
        feats_dup, [(1, 2), (3, 4)], config=MatchConfig(min_num_matches=5)
    )
    assert (1, 2) in m_sh and m_sh[(1, 2)].shape[0] >= 10
    assert (3, 4) in m_sh and m_sh[(3, 4)].shape[0] >= 10

    # Batched undistort parity vs single-view undistort
    cam = Camera(1, "SIMPLE_RADIAL", 128, 96, np.array([110.0, 64.0, 48.0, -0.05]))
    rgbs = [np.stack([(g * 255).astype(np.uint8)] * 3, axis=-1) for g in grays]
    Rs = [np.eye(3, dtype=np.float32) for _ in range(4)]
    ts = [np.array([0.1 * i, 0.0, 0.0], dtype=np.float32) for i in range(4)]
    v_batch = undistort_views_batch(
        rgbs, [cam] * 4, Rs, ts, [1, 2, 3, 4], [f"im{i}.png" for i in range(4)], max_image_size=96
    )
    v_single_0 = undistort_view(1, "im0.png", rgbs[0], cam, Rs[0], ts[0], max_image_size=96)
    assert np.array_equal(v_batch[1].rgb, v_single_0.rgb)

    # Sharded PatchMatch MVS matches single-view run_patchmatch_mvs!
    mvs_cfg = MVSConfig(
        max_image_size=64,
        num_src_images=2,
        window_radius=1,
        num_iterations=2,
        multiscale=False,
        geom_consistency=True,
        geom_consistency_iters=1,
        top_k_views=2,
    )
    views_small: dict[int, UndistortedView] = {}
    K_s = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for idx in range(3):
        g = _make_textured_gray(48, 64, seed=99)
        views_small[idx + 1] = UndistortedView(
            image_id=idx + 1,
            name=f"v{idx}.png",
            rgb=np.stack([(g * 255).astype(np.uint8)] * 3, axis=-1),
            gray=g,
            K=K_s,
            R=np.eye(3, dtype=np.float32),
            t=np.array([-0.15 * idx, 0.0, 0.0], dtype=np.float32),
            width=64,
            height=48,
        )
    src_map = {1: [2, 3], 2: [1, 3], 3: [1, 2]}
    dranges = {1: (1.0, 5.0), 2: (1.0, 5.0), 3: (1.0, 5.0)}
    est_ref = run_patchmatch_mvs(views_small, src_map, dranges, config=mvs_cfg, verbose=False)
    est_spmd = sharded_patchmatch_mvs(views_small, src_map, dranges, config=mvs_cfg, verbose=False)
    for iid in (1, 2, 3):
        assert np.allclose(est_spmd[iid].depth, est_ref[iid].depth, atol=1e-4)

    # 2. Subprocess 4-device Mesh('data': 4) SPMD end-to-end verification!
    script = """
import jax, numpy as np
from pallax.geometry.camera import Camera
from pallax.config import MatchConfig, MVSConfig, SiftConfig, TwoViewConfig
from pallax.kernels.distributed import (
    num_devices,
    sharded_extract_sift_batch,
    sharded_match_pairs_batch,
    sharded_patchmatch_mvs,
    sharded_verify_two_view_batch,
)
from pallax.features import extract_sift_from_gray
from pallax.dense.mvs import run_patchmatch_mvs
from pallax.solvers.sfm import ImageMeta
from pallax.geometry.undistort import UndistortedView

assert num_devices() == 4, f"Expected 4 devices, got {num_devices()}"

def mk(h, w, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(0.4 + 0.25*np.sin(xx/7.0+seed)*np.cos(yy/9.0) + 0.1*rng.standard_normal((h,w)), 0, 1).astype(np.float32)

grays = [mk(80, 96, s) for s in range(5)]  # non-multiple of 4 tests auto-padding!
scfg = SiftConfig(num_octaves=2, max_num_features=96)
f_spmd = sharded_extract_sift_batch(grays, config=scfg)
f_ref = extract_sift_from_gray(grays[0], config=scfg)
assert np.allclose(f_spmd[0].keypoints, f_ref.keypoints, atol=1e-4)

fmap = {1: f_spmd[0], 2: f_spmd[0], 3: f_spmd[1], 4: f_spmd[1], 5: f_spmd[2], 6: f_spmd[2]}
m_spmd = sharded_match_pairs_batch(fmap, [(1,2),(3,4),(5,6)], config=MatchConfig(min_num_matches=5))
assert len(m_spmd) == 3

# 4-device sharded two-view verification on synthetic calibrated pair
rng = np.random.default_rng(42)
cam = Camera(1, "PINHOLE", 400, 300, np.array([350.0, 350.0, 200.0, 150.0]))
pts3 = rng.uniform([-1.0, -0.8, 3.0], [1.0, 0.8, 5.5], size=(60, 3))
R2 = np.eye(3)
t2 = np.array([-0.5, 0.0, 0.0])
def proj(R, t, P):
    Xc = (R @ P.T).T + t
    return np.stack([350.0*Xc[:,0]/Xc[:,2]+200.0, 350.0*Xc[:,1]/Xc[:,2]+150.0], axis=-1)
kp1 = np.column_stack([proj(np.eye(3), np.zeros(3), pts3), np.ones(60), np.zeros(60)]).astype(np.float32)
kp2 = np.column_stack([proj(R2, t2, pts3), np.ones(60), np.zeros(60)]).astype(np.float32)
from pallax.features import ImageFeatures
tv_feats = {
    1: ImageFeatures(kp1, np.zeros((60, 128), np.float32), np.ones(60, np.float32), 400, 300),
    2: ImageFeatures(kp2, np.zeros((60, 128), np.float32), np.ones(60, np.float32), 400, 300),
}
tv_metas = {
    1: ImageMeta(1, "a.png", 1, np.zeros((4, 4, 3), np.uint8)),
    2: ImageMeta(2, "b.png", 1, np.zeros((4, 4, 3), np.uint8)),
}
raw_m = {(1, 2): np.stack([np.arange(60, dtype=np.int32), np.arange(60, dtype=np.int32)], axis=-1)}
tv_res = sharded_verify_two_view_batch(
    tv_feats, raw_m, {1: cam}, tv_metas, config=TwoViewConfig(num_ransac_iters=128, min_num_inliers=15)
)
assert (1, 2) in tv_res and tv_res[(1, 2)].num_inliers >= 50

# 4-device sharded MVS matches single-view MVS
mcfg = MVSConfig(max_image_size=48, num_src_images=2, window_radius=1, num_iterations=2, multiscale=False, geom_consistency=True, geom_consistency_iters=1, top_k_views=2)
K = np.array([[45.0, 0.0, 24.0], [0.0, 45.0, 18.0], [0.0, 0.0, 1.0]], dtype=np.float32)
vs = {
    i + 1: UndistortedView(i + 1, f"v{i}.png", np.zeros((36, 48, 3), np.uint8), mk(36, 48, 7), K, np.eye(3, dtype=np.float32), np.array([-0.1*i, 0.0, 0.0], dtype=np.float32), 48, 36)
    for i in range(5)
}
sm = {i: [j for j in range(1, 6) if j != i][:2] for i in range(1, 6)}
dr = {i: (1.0, 5.0) for i in range(1, 6)}
e_ref = run_patchmatch_mvs(vs, sm, dr, config=mcfg, verbose=False)
e_spmd = sharded_patchmatch_mvs(vs, sm, dr, config=mcfg, verbose=False)
for i in range(1, 6):
    # Continuous cost matches across all pixels; discontinuous argmin depth allows rare 1e-7 FP32 cost ties
    # when XLA vectorizes B_v=5 (1 dev) vs B_v=8 (4 devs) differently.
    assert np.allclose(e_spmd[i].cost, e_ref[i].cost, atol=1e-4)
    depth_diff = np.abs(e_spmd[i].depth - e_ref[i].depth)
    assert float(np.mean(depth_diff <= 1e-4)) >= 0.995
    assert float(np.mean(depth_diff)) < 1e-4
print("SPMD_4DEV_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"4-device SPMD subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SPMD_4DEV_OK" in proc.stdout


def test_phase5_p1_analytical_rot_jac_mixed_pos_and_fused_pcg():
    """Verify Priority 1 analytical SO(3) Jacobians, FP32-Schur Joint Positioning & fused PCG BA."""
    if not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    from pallax.solvers.bundle_adjustment import _run_ba_lm_gpu
    from pallax.solvers.global_sfm import (
        _analytical_so3_grav_jac,
        _analytical_so3_rot_edge_jacs,
        solve_global_positioning_joint_gpu,
    )
    from pallax.geometry import rotmat_to_rodrigues

    rng = np.random.default_rng(501)

    # 1. Analytical SO(3) edge & gravity Jacobians vs jax.jacfwd (including near-zero angles!)
    E = 10
    w_i = jnp.asarray(rng.normal(0.0, 0.35, (E, 3)), dtype=jnp.float64)
    w_j = jnp.asarray(rng.normal(0.0, 0.35, (E, 3)), dtype=jnp.float64)
    w_ij = jnp.asarray(rng.normal(0.0, 0.35, (E, 3)), dtype=jnp.float64)
    # Include an exact tiny-angle edge to exercise Taylor branch (< 1e-3)
    w_j = w_j.at[0].set(w_i[0] + jnp.array([1e-5, -2e-5, 1.5e-5], dtype=jnp.float64))
    w_ij = w_ij.at[0].set(jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64))
    Ri = jax.vmap(rodrigues_to_rotmat)(w_i)
    Rj = jax.vmap(rodrigues_to_rotmat)(w_j)
    Rij = jax.vmap(rodrigues_to_rotmat)(w_ij)
    R_err = jnp.matmul(jnp.matmul(jnp.swapaxes(Rij, -1, -2), Rj), jnp.swapaxes(Ri, -1, -2))
    r_vec = jax.vmap(rotmat_to_rodrigues)(R_err)
    Ji_a, Jj_a = _analytical_so3_rot_edge_jacs(r_vec, Rij)

    def _edge_res(R1, R2, R12, di, dj):
        R1n = rodrigues_to_rotmat(di) @ R1
        R2n = rodrigues_to_rotmat(dj) @ R2
        return rotmat_to_rodrigues(R12.T @ R2n @ R1n.T)

    z3 = jnp.zeros((E, 3), dtype=jnp.float64)
    Ji_r, Jj_r = jax.vmap(jax.jacfwd(_edge_res, argnums=(3, 4)))(Ri, Rj, Rij, z3, z3)
    assert float(np.max(np.abs(np.asarray(Ji_a - Ji_r)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(Jj_a - Jj_r)))) < 1e-9

    g_cam = jnp.asarray(rng.normal(0.0, 1.0, (E, 3)), dtype=jnp.float64)
    g_cam = g_cam / jnp.linalg.norm(g_cam, axis=-1, keepdims=True)
    Jg_a = _analytical_so3_grav_jac(Ri, g_cam)

    def _grav_res(R1, gc, d):
        return (rodrigues_to_rotmat(d) @ R1).T @ gc - jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)

    Jg_r = jax.vmap(jax.jacfwd(_grav_res, argnums=2))(Ri, g_cam, z3)
    assert float(np.max(np.abs(np.asarray(Jg_a - Jg_r)))) < 1e-11

    # 2. Mixed-precision FP32 Joint Positioning vs FP64 reference
    N_cam = 6
    Cs_gt = np.array(
        [[np.cos(a) * 2.0, 0.15 * np.sin(2 * a), np.sin(a) * 2.0] for a in np.linspace(0, 1.2, N_cam)],
        dtype=np.float64,
    )
    Rs_gt = np.stack([np.eye(3, dtype=np.float64) for _ in range(N_cam)], axis=0)
    pts_gt = np.column_stack(
        [rng.uniform(-1.5, 1.5, (40, 2)), rng.uniform(4.0, 8.0, (40, 1))]
    )
    oi_l, op_l, uv_l = [], [], []
    for p_idx in range(40):
        for c_idx in range(N_cam):
            Xc = Rs_gt[c_idx] @ (pts_gt[p_idx] - Cs_gt[c_idx])
            oi_l.append(c_idx)
            op_l.append(p_idx)
            uv_l.append(Xc[:2] / Xc[2])
    oi_a = np.array(oi_l, dtype=np.int32)
    op_a = np.array(op_l, dtype=np.int32)
    uv_a = np.asarray(uv_l, dtype=np.float64)
    ei = np.arange(N_cam - 1, dtype=np.int32)
    ej = np.arange(1, N_cam, dtype=np.int32)
    t_ij = np.array([-(Cs_gt[j] - Cs_gt[i]) for i, j in zip(ei, ej)], dtype=np.float64)

    C_64, _ = solve_global_positioning_joint_gpu(
        N_cam, Rs_gt, oi_a, op_a, uv_a, 40, edge_i=ei, edge_j=ej, t_ij=t_ij,
        bata_iters=25, lm_iters=15, mixed_precision=False,
    )
    C_mp, _ = solve_global_positioning_joint_gpu(
        N_cam, Rs_gt, oi_a, op_a, uv_a, 40, edge_i=ei, edge_j=ej, t_ij=t_ij,
        bata_iters=25, lm_iters=15, mixed_precision=True,
    )
    assert float(np.max(np.abs(C_mp - C_64))) < 1e-4

    # 3. Fused PCG BA with mixed_precision_schur=True vs exact FP64 Cholesky BA
    N_img_b, N_pts_b, M_b = 6, 40, 240
    cam = Camera(1, "SIMPLE_RADIAL", 1000, 800, np.array([900.0, 500.0, 400.0, -0.05]))
    cam_u = jnp.asarray(cam.to_unified()[None, :], dtype=jnp.float64)
    Rs_j = jnp.asarray(Rs_gt, dtype=jnp.float64)
    ts_j = jnp.asarray(np.stack([-Cs_gt[i] for i in range(N_cam)], axis=0), dtype=jnp.float64)
    pts_j = jnp.asarray(pts_gt, dtype=jnp.float64)
    img_cam_j = jnp.zeros((N_img_b,), dtype=jnp.int32)
    oi_j = jnp.asarray(oi_a, dtype=jnp.int32)
    oc_j = jnp.zeros((M_b,), dtype=jnp.int32)
    op_j = jnp.asarray(op_a, dtype=jnp.int32)
    xy_clean = project_cam_points(
        se3_transform(Rs_j[oi_j], ts_j[oi_j], pts_j[op_j]), cam_u[oc_j]
    )
    xy_obs = xy_clean + jnp.asarray(rng.normal(0.0, 0.4, (M_b, 2)), dtype=jnp.float64)
    obs_mask = jnp.ones((M_b,), dtype=jnp.float64)
    prior_pos = jnp.zeros((N_img_b, 3), dtype=jnp.float64)
    prior_w = jnp.zeros((N_img_b, 3), dtype=jnp.float64)
    act_pose = np.ones(6 * N_img_b, dtype=bool)
    act_pose[:6] = False
    act_pose[6 + 3] = False  # fix x-scale gauge on cam 1
    act_c = jnp.asarray(np.concatenate([act_pose, np.ones(1, dtype=bool)]), dtype=jnp.float64)
    intr_ci = jnp.zeros((1,), dtype=jnp.int32)
    intr_b = jnp.zeros((1, 17), dtype=jnp.float64).at[0, 0].set(1.0).at[0, 1].set(1.0)
    intr_sc = jnp.array([900.0], dtype=jnp.float64)
    ts_pert = ts_j + jnp.asarray(rng.normal(0.0, 0.08, (N_img_b, 3)), dtype=jnp.float64)
    pts_pert = pts_j + jnp.asarray(rng.normal(0.0, 0.12, (N_pts_b, 3)), dtype=jnp.float64)

    res_64 = _run_ba_lm_gpu(
        jnp.array(Rs_j), jnp.array(ts_pert), jnp.array(pts_pert), jnp.array(cam_u),
        img_cam_j, oi_j, oc_j, op_j, xy_obs, obs_mask,
        prior_pos, prior_w, act_c, intr_ci, intr_b, intr_sc,
        jnp.float64(2.0), jnp.float64(1e-3), jnp.float64(1e-7), jnp.float64(1e7),
        jnp.float64(1e-6), jnp.float64(1e-6), jnp.float64(1e-5), jnp.int32(20), jnp.int32(1),
        True, True, 1, 80, True, False,
    )
    res_pcg_mp = _run_ba_lm_gpu(
        jnp.array(Rs_j), jnp.array(ts_pert), jnp.array(pts_pert), jnp.array(cam_u),
        img_cam_j, oi_j, oc_j, op_j, xy_obs, obs_mask,
        prior_pos, prior_w, act_c, intr_ci, intr_b, intr_sc,
        jnp.float64(2.0), jnp.float64(1e-3), jnp.float64(1e-7), jnp.float64(1e7),
        jnp.float64(1e-6), jnp.float64(1e-6), jnp.float64(1e-5), jnp.int32(20), jnp.int32(1),
        False, True, 1, 80, True, True,
    )
    assert float(res_pcg_mp[7]) < 0.7 and abs(float(res_pcg_mp[7]) - float(res_64[7])) < 2e-2


def test_phase5_p2_prewhitened_ncc_and_1d_bilinear():
    """Verify 1D flattened bilinear gather and pre-whitened 4-accum bilateral NCC parity."""
    from pallax.dense.mvs import _bilinear_sample_2d, _bilinear_sample_flat, _evaluate_hypothesis_cost_half

    rng = np.random.default_rng(502)
    H, W = 32, 48
    img = jnp.asarray(rng.uniform(0.0, 1.0, (H, W)), dtype=jnp.float32)
    xs = jnp.asarray(rng.uniform(-2.0, W + 1.0, (12, 16)), dtype=jnp.float32)
    ys = jnp.asarray(rng.uniform(-2.0, H + 1.0, (12, 16)), dtype=jnp.float32)

    v_ref, m_ref = _bilinear_sample_2d(img, xs, ys)
    v_got, m_got = _bilinear_sample_flat(img.reshape(H * W), H, W, xs, ys)
    assert np.array_equal(np.asarray(m_got), np.asarray(m_ref))
    assert float(np.max(np.abs(np.asarray(v_got - v_ref)))) < 1e-6

    # Check pre-whitened 4-accum cost matches 0.0 (NCC=1.0) on exact self-view identity warp!
    img_c = img - 0.5
    side = 3
    W_half = W // 2
    ys_i = jnp.arange(H, dtype=jnp.int32)[:, None]
    xs_i = (2 * jnp.arange(W_half, dtype=jnp.int32))[None, :]
    K = jnp.array([[40.0, 0.0, W * 0.5], [0.0, 40.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    rx = jnp.broadcast_to(((xs_i.astype(jnp.float32) + 0.5) - K[0, 2]) / K[0, 0], (H, W_half))
    ry = jnp.broadcast_to(((ys_i.astype(jnp.float32) + 0.5) - K[1, 2]) / K[1, 1], (H, W_half))
    rays = jnp.stack([rx, ry, jnp.ones((H, W_half), dtype=jnp.float32)], axis=-1)
    dx_off = jnp.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=jnp.int32)
    dy_off = jnp.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    ref_c = img_c[ys_i, xs_i]
    rx_all = jnp.clip(xs_i[None, :, :] + dx_off[:, None, None], 0, W - 1)
    ry_all = jnp.clip(ys_i[None, :, :] + dy_off[:, None, None], 0, H - 1)
    rp = img_c[ry_all, rx_all]
    wb = jnp.exp(-((rp - ref_c[None, :, :]) ** 2) / (2.0 * 0.2 * 0.2))
    w_norm = wb / jnp.maximum(jnp.sum(wb, axis=0, keepdims=True), 1e-8)
    mu_r = jnp.sum(w_norm * rp, axis=0, keepdims=True)
    r_c = rp - mu_r
    var_r = jnp.sum(w_norm * r_c * r_c, axis=0)
    ref_ok = var_r >= 1e-6
    inv_std_r = jnp.where(ref_ok, 1.0 / jnp.sqrt(jnp.maximum(var_r, 1e-10)), 0.0)
    w_rhat = w_norm * r_c * inv_std_r[None, :, :]

    depth = jnp.full((H, W_half), 3.0, dtype=jnp.float32)
    normal = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), (H, W_half, 3))
    cost = _evaluate_hypothesis_cost_half(
        depth, normal, rays, xs_i, ys_i,
        w_norm.reshape(side, side, H, W_half).astype(jnp.float16),
        w_rhat.reshape(side, side, H, W_half).astype(jnp.float16),
        ref_ok, K, jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32), (-1.0, 0.0, 1.0),
        img_c[None, :, :].astype(jnp.float16), K[None, :, :],
        jnp.eye(3, dtype=jnp.float32)[None, :, :], jnp.zeros((1, 3), dtype=jnp.float32),
        None, 1, 0.0, 3.0,
    )
    interior = np.asarray(cost[2:-2, 2:-2])
    assert float(np.median(interior)) < 1e-2


def test_phase5_p3_gpu_visited_fusion_and_1d_vertex_welding():
    """Verify GPU-resident visited_u8 fusion parity vs CPU visited and 1D 60-bit vertex welding."""
    from pallax.config import FusionConfig
    from pallax.dense.fusion import fuse_dense_views
    from pallax.dense.meshing import _extract_isosurface_marching_tets
    from pallax.dense.mvs import DenseViewEstimate
    from pallax.geometry.undistort import UndistortedView

    rng = np.random.default_rng(503)
    H, W = 24, 32
    K = np.array([[40.0, 0.0, W * 0.5], [0.0, 40.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    views = {}
    ests = {}
    for idx in range(3):
        iid = idx + 1
        t = np.array([-0.3 * idx, 0.0, 0.0], dtype=np.float32)
        rgb = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        gray = rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32)
        views[iid] = UndistortedView(iid, f"v{iid}.png", rgb, gray, K, np.eye(3, dtype=np.float32), t, W, H)
        depth = np.full((H, W), 3.0, dtype=np.float32)
        normal = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H, W, 3)).copy()
        cost = np.full((H, W), 0.1, dtype=np.float32)
        src_ids = [j + 1 for j in range(3) if j != idx]
        ests[iid] = DenseViewEstimate(iid, depth, normal, cost, 1.0, 5.0, src_ids)

    fcfg = FusionConfig(
        min_num_consistent=2, max_reproj_error=2.0, max_depth_error=0.05,
        max_normal_error_deg=20.0, max_ncc_cost=0.5, deduplicate=True, voxel_gsd_factor=0.0,
    )
    # uniform_fusion=True exercises GPU-resident _apply_chunk_visited_gpu
    cloud_gpu = fuse_dense_views(views, ests, config=fcfg, verbose=False)
    # cache_size_gb > 0 routes through CPU visited reference branch
    fcfg_cpu = FusionConfig(
        min_num_consistent=2, max_reproj_error=2.0, max_depth_error=0.05,
        max_normal_error_deg=20.0, max_ncc_cost=0.5, deduplicate=True, voxel_gsd_factor=0.0,
        cache_size_gb=0.5,
    )
    cloud_cpu = fuse_dense_views(views, ests, config=fcfg_cpu, verbose=False)
    assert cloud_gpu.xyz.shape == cloud_cpu.xyz.shape
    assert np.allclose(cloud_gpu.xyz, cloud_cpu.xyz, atol=1e-5)
    assert np.array_equal(cloud_gpu.support_views, cloud_cpu.support_views)

    # Verify 1D 60-bit vertex welding vs exact axis=0 unique on a sphere isosurface
    G = 24
    ax = np.linspace(-1.2, 1.2, G, dtype=np.float32)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    field = 0.7 - np.sqrt(xx * xx + yy * yy + zz * zz)
    dens = np.ones_like(field)
    verts, faces = _extract_isosurface_marching_tets(field, dens, 0.0, density_thresh=0.0)
    assert verts.shape[0] > 100 and faces.shape[0] > 100
    q_chk = np.round(verts * 1024.0).astype(np.int64)
    assert np.unique(q_chk, axis=0).shape[0] == verts.shape[0]

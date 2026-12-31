"""Comprehensive unit and integration tests for P0-P3 optimization milestones."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

try:
    from jax.experimental.pallas import mosaic_gpu as plgpu

    _HAS_INTERPRET = hasattr(plgpu, "InterpretGPUParams")
except Exception:  # pragma: no cover
    plgpu = None
    _HAS_INTERPRET = False


def _strict_interpret():
    return plgpu.InterpretGPUParams(
        detect_races=True,
        out_of_bounds_reads="raise",
        uninitialized_memory="nan",
    )


# ---------------------------------------------------------------------------
# P0-1: Warm-Disk CLI Startup, PLXEXEC2 Blake2b Cache & Manifest Prefetch
# ---------------------------------------------------------------------------


def test_p0_1_exec_cache_v2_blake2b_corruption_and_manifest_prefetch(tmp_path: Path, monkeypatch):
    """Verify PLXEXEC2 blake2b checksum validation and parallel manifest prefetch."""
    from pallax.kernels import exec_cache as ec

    cache_dir = tmp_path / "exec_cache"
    monkeypatch.setenv("PALLAX_XLA_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("PALLAX_EXEC_CACHE", "1")
    monkeypatch.setenv("PALLAX_EXEC_PREFETCH", "1")

    def _fn(x):
        return jnp.sin(x) + jnp.cos(x)

    x_sample = jnp.ones((16,), dtype=jnp.float32)
    compiled = jax.jit(_fn).lower(x_sample).compile()
    rt_sig = ec.get_runtime_env_signature()
    key = ec.build_exec_cache_key(
        fn_id="test_p0_1_fn",
        compiler_options_repr="",
        donate_repr="",
        runtime_sig=rt_sig,
        static_key=(),
        dyn_treedef_repr="1",
        dyn_avals=(((16,), "float32", False),),
    )

    ec.reset_exec_cache_stats()
    sess = ec.begin_exec_cache_session("test_profile")
    assert ec.save_cached_executable(key, compiled, backend="mosaic") is True
    p = ec._cache_path(key)
    raw = p.read_bytes()
    assert raw[:8] == b"PLXEXEC2"
    ec.end_exec_cache_session(sess)

    # Fresh process simulation: reset process state -> manifest triggers background prefetch hit
    ec.reset_exec_cache_stats()
    sess2 = ec.begin_exec_cache_session("test_profile")
    assert sess2 is not None and not sess2.get("already_prefetched")
    loaded = ec.load_cached_executable(key, backend="mosaic")
    assert loaded is not None
    assert ec.get_exec_cache_stats()["prefetch_hits"] == 1
    np.testing.assert_allclose(np.asarray(loaded(x_sample)), np.asarray(_fn(x_sample)), atol=1e-6)
    ec.end_exec_cache_session(sess2)

    # Steady-state same-process session must skip redundant re-prefetching
    sess3 = ec.begin_exec_cache_session("test_profile")
    assert sess3 is not None and sess3.get("already_prefetched") is True
    ec.end_exec_cache_session(sess3)

    # Different profile in same process preserves keys touched via mem_hit
    sess_other = ec.begin_exec_cache_session("other_profile")
    ec.record_mem_hit(key)
    ec.end_exec_cache_session(sess_other)
    assert sess_other is not None and sess_other["manifest_path"].is_file()

    # Flip a byte in payload -> checksum verification must reject corrupted file cleanly
    bad = bytearray(raw)
    bad[-1] ^= 0xFF
    p.write_bytes(bytes(bad))
    assert ec.load_cached_executable(key, backend="mosaic") is None


def test_p0_1_cli_oneshot_commands_and_preallocate_constants():
    """Verify one-shot CLI commands are distinguished from resident serve/batch modes."""
    from pallax.cli import _ONE_SHOT_CLI_COMMANDS, build_parser

    assert "reconstruct" in _ONE_SHOT_CLI_COMMANDS
    assert "serve" not in _ONE_SHOT_CLI_COMMANDS
    assert "batch" not in _ONE_SHOT_CLI_COMMANDS

    parser = build_parser()
    ns_tsdf = parser.parse_args(["reconstruct", "--images", "/a", "--workspace", "/b", "--mesher", "tsdf"])
    assert ns_tsdf.mesher == "tsdf"
    ns_gpus = parser.parse_args(["serve", "--socket", "/tmp/s.sock", "--gpus", "0,1"])
    assert ns_gpus.gpus == "0,1"


# ---------------------------------------------------------------------------
# P0-2: FP64 Single-CTA LDL^T SPD Solvers & Adaptive Batch Registration Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [6, 24, 60])
def test_p0_2_fp64_ldlt_single_and_batched_parity(dim: int):
    """Verify FP64 LDL^T SPD solvers match exact numpy.linalg.solve and handle singular matrices."""
    from pallax.kernels.mosaic.linalg import solve_spd_dense_batched_gpu, solve_spd_dense_gpu

    rng = np.random.default_rng(1000 + dim)
    M = rng.standard_normal((dim, dim))
    A = M.T @ M + np.eye(dim) * 0.5
    b = rng.standard_normal((dim,))
    x_ref = np.linalg.solve(A, b)

    B = 5
    Mb = rng.standard_normal((B, dim, dim))
    Ab = np.einsum("bik,bjk->bij", Mb, Mb) + np.eye(dim)[None, :, :] * 0.5
    bb = rng.standard_normal((B, dim))
    xb_ref = np.linalg.solve(Ab, bb[..., None])[..., 0]
    A_bad = -np.eye(dim, dtype=np.float64)

    with jax.enable_x64():
        x_got, ok = solve_spd_dense_gpu(jnp.asarray(A, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64))
        assert bool(ok)
        np.testing.assert_allclose(np.asarray(x_got), x_ref, rtol=1e-10, atol=1e-10)

        xb_got, ok_b = solve_spd_dense_batched_gpu(
            jnp.asarray(Ab, dtype=jnp.float64), jnp.asarray(bb, dtype=jnp.float64)
        )
        assert bool(np.all(np.asarray(ok_b)))
        np.testing.assert_allclose(np.asarray(xb_got), xb_ref, rtol=1e-10, atol=1e-10)

        # Negative-definite / singular input must report ok=False safely without NaN
        x_bad, ok_bad = solve_spd_dense_gpu(
            jnp.asarray(A_bad, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)
        )
        assert not bool(ok_bad)
        assert np.all(np.isfinite(np.asarray(x_bad)))


def test_p0_2_sfm_batch_registration_config():
    """Verify SfMConfig exposes and validates batch_reg_max_images."""
    from pallax.config import SfMConfig

    cfg = SfMConfig()
    assert cfg.batch_reg_max_images >= 1
    cfg2 = SfMConfig(batch_reg_max_images=4)
    assert cfg2.batch_reg_max_images == 4
    with pytest.raises(ValueError):
        SfMConfig(batch_reg_max_images=0)


# ---------------------------------------------------------------------------
# P1-3: Joint Bilateral Edge-Aware Upsampling & 3-Level Multi-Scale MVS
# ---------------------------------------------------------------------------


def test_p1_3_joint_bilateral_upsample_preserves_depth_edges():
    """Verify guided 2x2 joint bilateral upsampling sharpens depth discontinuities vs bilinear."""
    from pallax.dense.mvs.kernels import _joint_bilateral_upsample_dn

    Hc, Wc = 16, 16
    H, W = 32, 32
    dc = np.full((Hc, Wc), 2.0, dtype=np.float32)
    dc[:, Wc // 2 :] = 10.0
    gc = np.full((Hc, Wc), 0.1, dtype=np.float32)
    gc[:, Wc // 2 :] = 0.9
    gf = np.full((H, W), 0.1, dtype=np.float32)
    gf[:, W // 2 :] = 0.9

    nc = np.zeros((Hc, Wc, 3), dtype=np.float32)
    nc[:, : Wc // 2, 2] = -1.0
    nc[:, Wc // 2 :, 0] = 0.6
    nc[:, Wc // 2 :, 2] = -0.8

    d_up, n_up = _joint_bilateral_upsample_dn(
        jnp.asarray(dc),
        jnp.asarray(nc),
        jnp.asarray(gc),
        jnp.asarray(gf),
        jnp.float32(0.5),
        jnp.float32(20.0),
        sigma_guide=0.08,
    )
    d_np = np.asarray(d_up)
    n_np = np.asarray(n_up)
    assert d_np.shape == (H, W) and n_np.shape == (H, W, 3)

    # Edge pixels immediately adjacent to boundary (col 15 and col 16) must stay crisp!
    assert float(np.max(np.abs(d_np[:, 15] - 2.0))) < 0.05
    assert float(np.max(np.abs(d_np[:, 16] - 10.0))) < 0.05
    norms = np.linalg.norm(n_np, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# P1-4: Large-Scale Sparse Schur BA (Two-Level SE(3) PCG + Sparse Direct CSR)
# ---------------------------------------------------------------------------


def test_p1_4_two_level_se3_and_sparse_direct_ba():
    """Verify Two-Level SE(3) prolongation, sparse Schur CSR solve parity, and LM convergence."""
    from pallax.config import BAConfig
    from pallax.geometry.camera import Camera
    from pallax.geometry.se3 import rodrigues_to_rotmat
    from pallax.solvers.bundle_adjustment.sparse_schur import (
        assemble_sparse_schur_csr,
        build_se3_cluster_prolongation,
        compute_camera_clusters,
        has_cudss,
        run_sparse_direct_ba_lm,
        solve_sparse_schur_direct,
    )

    assert isinstance(has_cudss(), bool)
    assert BAConfig(pcg_preconditioner="two_level", linear_solver="sparse_direct").linear_solver == "sparse_direct"
    with pytest.raises(ValueError):
        BAConfig(pcg_preconditioner="invalid_pc")
    with pytest.raises(ValueError):
        BAConfig(linear_solver="invalid_solver")

    # Build a clean 12-camera corridor scene with 90 3D points
    rng = np.random.default_rng(42)
    N_cam = 12
    N_pts = 90
    Rs_gt = np.broadcast_to(np.eye(3, dtype=np.float64), (N_cam, 3, 3)).copy()
    Cs_gt = np.stack([np.linspace(0.0, 11.0, N_cam), np.zeros(N_cam), np.zeros(N_cam)], axis=-1)
    ts_gt = -np.einsum("nij,nj->ni", Rs_gt, Cs_gt)
    pts_gt = np.stack(
        [
            rng.uniform(-0.5, 11.5, size=N_pts),
            rng.uniform(-2.0, 2.0, size=N_pts),
            rng.uniform(4.5, 8.5, size=N_pts),
        ],
        axis=-1,
    )
    fx = fy = 800.0
    cx, cy = 400.0, 300.0
    cam_u = Camera(1, "PINHOLE", 800, 600, np.array([fx, fy, cx, cy], dtype=np.float64)).to_unified()[None, :]
    img_cam = np.zeros((N_cam,), dtype=np.int32)

    obs_img_l, obs_pt_l, obs_xy_l = [], [], []
    for c in range(N_cam):
        for p in range(N_pts):
            if abs(pts_gt[p, 0] - Cs_gt[c, 0]) <= 3.0:
                Xc = Rs_gt[c] @ pts_gt[p] + ts_gt[c]
                if Xc[2] > 0.5:
                    u = fx * (Xc[0] / Xc[2]) + cx
                    v = fy * (Xc[1] / Xc[2]) + cy
                    obs_img_l.append(c)
                    obs_pt_l.append(p)
                    obs_xy_l.append([u, v])
    obs_img = np.asarray(obs_img_l, dtype=np.int32)
    obs_pt = np.asarray(obs_pt_l, dtype=np.int32)
    obs_xy = np.asarray(obs_xy_l, dtype=np.float64)

    # 1. Verify spatial clustering + SE(3) cluster prolongation dimensions & gauge masking
    img_cl, cl_cent, n_cl = compute_camera_clusters(Rs_gt, ts_gt, N_cam, N_cam, num_clusters=3)
    assert n_cl == 3 and img_cl.shape == (N_cam,) and cl_cent.shape == (3, 3)
    act_mask = np.ones((N_cam * 6,), dtype=np.float64)
    act_mask[:6] = 0.0
    with jax.enable_x64():
        P_blk = np.asarray(
            build_se3_cluster_prolongation(
                jnp.asarray(Rs_gt, dtype=jnp.float64),
                jnp.asarray(act_mask, dtype=jnp.float64),
                jnp.asarray(img_cl, dtype=jnp.int32),
                jnp.asarray(cl_cent, dtype=jnp.float64),
            )
        )
    assert P_blk.shape == (N_cam, 6, 6)
    assert float(np.max(np.abs(P_blk[0]))) == 0.0  # fixed gauge camera strictly masked to zero
    assert float(np.min(np.linalg.svd(P_blk[1], compute_uv=False))) > 0.1

    # 2. Verify CSR Schur assembly + sparse direct solve matches dense numpy.linalg.solve
    U_blk = np.broadcast_to(np.eye(6, dtype=np.float64) * 5.0, (N_cam, 6, 6)).copy()
    U_damp = np.ones((6 * N_cam,), dtype=np.float64) * 0.25
    J_pose = rng.standard_normal((len(obs_img), 2, 6)) * 0.1
    J_pt = rng.standard_normal((len(obs_img), 2, 3)) * 0.1
    V_inv = np.broadcast_to(np.eye(3, dtype=np.float64) * 0.5, (N_pts, 3, 3)).copy()
    w = np.ones((len(obs_img),), dtype=np.float64)
    active_c = np.ones((6 * N_cam,), dtype=np.float64)
    active_c[:6] = 0.0
    indptr, indices, data, dim = assemble_sparse_schur_csr(
        U_blk, U_damp, J_pose, J_pt, V_inv, w, obs_img, obs_pt, active_c
    )
    assert dim == 6 * N_cam
    rhs = rng.standard_normal((dim,))
    rhs[:6] = 0.0
    x_sp, ok_sp, solver_name = solve_sparse_schur_direct(indptr, indices, data, rhs, backend="auto")
    assert ok_sp and solver_name in ("cudss", "scipy_splu")
    from scipy import sparse

    S_dense = sparse.csr_matrix((data, indices, indptr), shape=(dim, dim)).toarray()
    x_ref = np.linalg.solve(S_dense, rhs)
    np.testing.assert_allclose(x_sp, x_ref, rtol=1e-10, atol=1e-10)

    # 3. Verify sparse-direct LM BA converges perturbed corridor poses to sub-0.05 px
    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    with jax.enable_x64():
        for c in range(2, N_cam):
            dR = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.015, size=3), dtype=jnp.float64)))
            Rs_init[c] = dR @ Rs_gt[c]
            ts_init[c] = ts_gt[c] + rng.normal(0.0, 0.05, size=3)
        pts_init = pts_gt + rng.normal(0.0, 0.04, size=pts_gt.shape)
        active_pose = np.ones((N_cam,), dtype=bool)
        active_pose[:2] = False

        _R, _t, _P, _c0, _c1, err0, err1, _nit, used = run_sparse_direct_ba_lm(
            Rs_init,
            ts_init,
            pts_init,
            cam_u,
            img_cam,
            obs_img,
            obs_pt,
            obs_xy,
            active_pose,
            max_iterations=25,
        )
    assert used in ("cudss", "scipy_splu")
    assert err0 > 5.0 and err1 < 0.05


# ---------------------------------------------------------------------------
# P1-5: CuTe DSL Zero-HBM Tensor Core Matcher & GPU-Resident Two-View Verify
# ---------------------------------------------------------------------------


def test_p1_5_cute_tensorcore_matcher_parity():
    """Verify CuTe DSL zero-HBM m16n8k16 FP32-accum matcher parity on unaligned & aligned shapes."""
    from pallax.kernels.cute.runtime import has_cute_dsl

    if not has_cute_dsl():
        pytest.skip("CuTe DSL GPU backend unavailable")
    from pallax.kernels.cute.geometry import cute_match_descriptors_top2_tensorcore

    rng = np.random.default_rng(777)
    for (n1, n2) in ((313, 527), (512, 512)):
        d1 = rng.standard_normal((n1, 128)).astype(np.float32)
        d2 = rng.standard_normal((n2, 128)).astype(np.float32)
        d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
        d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
        d1[:64] = d2[:64] * 0.98 + rng.standard_normal((64, 128)).astype(np.float32) * 0.02
        d1[:64] /= np.linalg.norm(d1[:64], axis=-1, keepdims=True)
        d1_16 = d1.astype(np.float16)
        d2_16 = d2.astype(np.float16)
        v1 = np.ones((n1,), dtype=bool)
        v1[-11:] = False
        v2 = np.ones((n2,), dtype=bool)
        v2[-17:] = False

        sim = d1_16.astype(np.float32) @ d2_16.astype(np.float32).T
        sim_m = np.where(v1[:, None] & v2[None, :], sim, -2.0)
        part = np.argpartition(-sim_m, kth=1, axis=1)[:, :2]
        rows = np.arange(n1)[:, None]
        vals = sim_m[rows, part]
        swap = (vals[:, 1] > vals[:, 0]) | ((vals[:, 1] == vals[:, 0]) & (part[:, 1] < part[:, 0]))
        ref_nn12 = np.where(v1, np.where(swap, part[:, 1], part[:, 0]), 0).astype(np.int32)
        ref_top1 = np.where(v1, np.where(swap, vals[:, 1], vals[:, 0]), -2.0).astype(np.float32)
        ref_top2 = np.where(v1, np.where(swap, vals[:, 0], vals[:, 1]), -2.0).astype(np.float32)
        ref_nn21 = np.where(v2, np.argmax(sim_m, axis=0), 0).astype(np.int32)

        for cc in (False, True):
            nn12, top1, top2, nn21 = jax.jit(
                lambda a, b, m1, m2, c=cc: cute_match_descriptors_top2_tensorcore(
                    a, b, m1, m2, cross_check=c
                )
            )(jnp.asarray(d1_16), jnp.asarray(d2_16), jnp.asarray(v1), jnp.asarray(v2))
            np.testing.assert_array_equal(np.asarray(nn12), ref_nn12)
            np.testing.assert_allclose(np.asarray(top1), ref_top1, atol=2e-5)
            np.testing.assert_allclose(np.asarray(top2), ref_top2, atol=2e-5)
            if cc:
                assert nn21 is not None
                np.testing.assert_array_equal(np.asarray(nn21), ref_nn21)
            else:
                assert nn21 is None


# ---------------------------------------------------------------------------
# P2-6: Pure-GPU IMLS/TSDF Mesher & Accelerated Delaunay Prep
# ---------------------------------------------------------------------------


def test_p2_6_tsdf_gpu_mesher_and_delaunay_prep(tmp_path: Path):
    """Verify pure-GPU TSDF surface reconstruction and fast Gram/BLAS Delaunay prep."""
    from pallax.dense import tsdf_surface_reconstruction
    from pallax.dense.meshing import _prepare_delaunay_triangulation

    rng = np.random.default_rng(2026)
    pts = rng.standard_normal((1500, 3)).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    nrms = pts.copy()
    rgb = np.clip((pts * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    out_ply = tmp_path / "sphere_tsdf.ply"
    mesh = tsdf_surface_reconstruction(
        pts, nrms, rgb=rgb, grid_resolution=32, trunc_voxels=3.0, out_ply=out_ply
    )
    assert out_ply.is_file() and out_ply.stat().st_size > 100
    assert mesh.vertices.shape[0] > 100 and mesh.faces.shape[0] > 100
    assert mesh.vertex_colors is not None and mesh.vertex_colors.shape == (mesh.vertices.shape[0], 3)
    radii = np.linalg.norm(mesh.vertices, axis=-1)
    assert abs(float(np.median(radii)) - 1.0) < 0.12

    # Accelerated Delaunay prep on healthy 3D cloud & collinear degenerate cloud
    cams = np.array([[0.0, 0.0, -3.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=np.float32)
    prep = _prepare_delaunay_triangulation(pts[:300], cams, max_input_points=300)
    assert not prep.is_empty and prep.pts.shape[1] == 3 and prep.simplices.shape[1] == 4

    collinear = np.stack([np.linspace(0, 1, 50), np.zeros(50), np.zeros(50)], axis=-1).astype(np.float32)
    prep_deg = _prepare_delaunay_triangulation(collinear, cams, max_input_points=50)
    assert prep_deg.is_empty


# ---------------------------------------------------------------------------
# P2-7: Neural Frontends Native BF16 Tensor Core & RoMa v2 Device Cache
# ---------------------------------------------------------------------------


def test_p2_7_bf16_tc_dtype_resolution_and_romav2_cache_field(monkeypatch):
    """Verify resolve_tc_dtype / gpu_bf16_tc_available and RoMaV2CachedImage.dev_entry."""
    from pallax.nn import ops as nn_ops
    from pallax.nn.romav2.runner import RoMaV2CachedImage

    # 1. Explicit env overrides with Ampere+ BF16 support
    monkeypatch.setattr(nn_ops, "gpu_bf16_tc_available", lambda: True)
    monkeypatch.setenv("PALLAX_NN_DTYPE", "fp32")
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.float32
    monkeypatch.setenv("PALLAX_NN_DTYPE", "fp16")
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.float16
    monkeypatch.setenv("PALLAX_NN_DTYPE", "bf16")
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.bfloat16

    # 2. Auto selection by mocked SM tier (Ampere+ -> BF16, Turing/no-BF16 -> FP16)
    monkeypatch.setenv("PALLAX_NN_DTYPE", "auto")
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.bfloat16
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=False) == jnp.float32

    monkeypatch.setattr(nn_ops, "gpu_bf16_tc_available", lambda: False)
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.float16
    monkeypatch.setenv("PALLAX_NN_DTYPE", "bf16")
    assert nn_ops.resolve_tc_dtype(use_fp16_tc=True) == jnp.float16

    # 3. BF16 tc_matmul accuracy check
    monkeypatch.setattr(nn_ops, "gpu_bf16_tc_available", lambda: True)
    monkeypatch.setenv("PALLAX_NN_DTYPE", "bf16")
    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.standard_normal((8, 64)), dtype=jnp.float32)
    w = jnp.asarray(rng.standard_normal((64, 32)), dtype=jnp.float32)
    y_ref = np.asarray(x @ w)
    y_bf16 = np.asarray(nn_ops.tc_matmul(x, w.astype(jnp.bfloat16), use_fp16_tc=True))
    assert float(np.max(np.abs(y_bf16 - y_ref))) < 0.15

    # 4. RoMaV2CachedImage supports optional GPU-resident dev_entry
    ci = RoMaV2CachedImage(
        f0=np.zeros((8, 8, 4), dtype=np.float16),
        f1=np.zeros((8, 8, 4), dtype=np.float16),
        global_desc=np.zeros((8,), dtype=np.float32),
        v1_lr=np.zeros((32, 32, 4), dtype=np.float16),
        v2_lr=np.zeros((16, 16, 4), dtype=np.float16),
        v4_lr=np.zeros((8, 8, 4), dtype=np.float16),
        orig_w=120,
        orig_h=100,
        dev_entry=(jnp.zeros((1,)),),
    )
    assert ci.dev_entry is not None


# ---------------------------------------------------------------------------
# P2-8: GPU Hardware JPEG Decode Path (nvImageCodec + DLPack + Fallback)
# ---------------------------------------------------------------------------


def test_p2_8_gpu_decode_dlpack_and_dataloader_fallback(tmp_path: Path):
    """Verify decode_images_gpu_batch DLPack path, per-image fallback, and DataLoaderConfig modes."""
    from PIL import Image

    from pallax.config import DataLoaderConfig
    from pallax.data import (
        decode_image_opencv,
        decode_images_gpu_batch,
        gpu_hardware_decode_available,
        has_nvimgcodec,
        iter_feature_images,
        iter_undistort_images,
    )

    assert isinstance(has_nvimgcodec(), bool)
    assert isinstance(gpu_hardware_decode_available(), bool)

    # Smooth natural-frequency test images (matches real photographic content vs white noise)
    yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
    paths = []
    raw_rgbs = []
    for idx in range(3):
        r = 127.5 + 100.0 * np.sin((xx + 13.0 * idx) * 0.08) * np.cos(yy * 0.06)
        g = 127.5 + 90.0 * np.cos((yy + 19.0 * idx) * 0.09)
        b = 127.5 + 80.0 * np.sin((xx + yy + 7.0 * idx) * 0.05)
        arr = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
        p = tmp_path / f"img_{idx}.jpg"
        Image.fromarray(arr).save(p, quality=95)
        paths.append(p)
        raw_rgbs.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))

    # 1. Config modes ("auto", "nvimgcodec", "gpu") work cleanly via OpenCV fallback
    for dec in ("auto", "nvimgcodec", "gpu"):
        cfg = DataLoaderConfig(image_decoder=dec)
        feats = list(iter_feature_images(paths, max_image_size=64, config=cfg))
        undists = list(
            iter_undistort_images([(i + 1, p.name, p) for i, p in enumerate(paths)], decode_max_size=64, config=cfg)
        )
        assert len(feats) == 3 and len(undists) == 3
        assert max(feats[0].rgb.shape[:2]) == 64 and max(undists[0].rgb.shape[:2]) == 64

    # 2. DLPack decoder_override path (including per-image None fallback on slot 1)
    class _MockDLPackDecoder:
        def decode(self, payloads):
            out = []
            for i, _b in enumerate(payloads):
                if i == 1:
                    out.append(None)
                else:
                    out.append(jax.device_put(raw_rgbs[i]))
            return out

    res_dev = decode_images_gpu_batch(
        paths, max_image_size=64, return_gray=True, to_host_numpy=False, decoder_override=_MockDLPackDecoder()
    )
    assert len(res_dev) == 3
    for i, (g_d, rgb_d, ow, oh, sx, sy) in enumerate(res_dev):
        g_ref, rgb_ref, ow_r, oh_r, sx_r, sy_r = decode_image_opencv(paths[i], max_image_size=64, return_gray=True)
        assert isinstance(rgb_d, jax.Array) and isinstance(g_d, jax.Array)
        assert (ow, oh) == (ow_r, oh_r)
        assert abs(sx - sx_r) < 1e-6 and abs(sy - sy_r) < 1e-6
        assert rgb_d.shape == rgb_ref.shape and g_d.shape == g_ref.shape
        assert float(np.mean(np.abs(np.asarray(rgb_d, dtype=np.float32) - rgb_ref.astype(np.float32)))) < 3.0

    res_host = decode_images_gpu_batch(
        paths[:1], max_image_size=64, return_gray=False, to_host_numpy=True, decoder_override=_MockDLPackDecoder()
    )
    assert res_host[0][0] is None and isinstance(res_host[0][1], np.ndarray)


# ---------------------------------------------------------------------------
# P3-9: Hopper (sm_90a) & Blackwell (sm_100a / sm_120) TMA + Cluster Kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch_tuple", [(9, 0), (10, 0), (12, 0)])
def test_p3_9_tma_extended_kernels_mlir_lowering(arch_tuple: tuple[int, int]):
    """Verify new TMA blur, local_corr, MVS bilateral, and 2-CTA cluster Sampson lower cleanly."""
    if plgpu is None:
        pytest.skip("Mosaic GPU unavailable")
    from pallax.kernels.mosaic import (
        mosaic_sampson_msac_scores_tma,
        mosaic_tma_local_correlation_nhwc,
        mosaic_tma_mvs_bilateral_precompute,
        mosaic_tma_separable_blur_2d,
    )
    from tests.test_blackwell_mosaic_gpu import _lower_mosaic_gpu_modules

    img = jnp.zeros((37, 151), dtype=jnp.float32)
    w1d = jnp.asarray([0.1, 0.2, 0.4, 0.2, 0.1], dtype=jnp.float32)
    m_blur = _lower_mosaic_gpu_modules(mosaic_tma_separable_blur_2d, (img, w1d), arch_tuple)
    assert len(m_blur) == 1 and "cp.async.bulk.tensor" in m_blur[0]

    f0 = jnp.zeros((1, 4, 4, 128), dtype=jnp.float32)
    f1 = jnp.zeros((1, 4, 4, 128), dtype=jnp.float32)
    wp = jnp.zeros((1, 4, 4, 2), dtype=jnp.float32)
    m_corr = _lower_mosaic_gpu_modules(
        lambda a, b, w: mosaic_tma_local_correlation_nhwc(a, b, w, 2, nhwc=True),
        (f0, f1, wp),
        arch_tuple,
    )
    assert len(m_corr) == 1 and "cp.async.bulk.tensor" in m_corr[0]

    ref = jnp.zeros((17, 133), dtype=jnp.float32)
    m_mvs = _lower_mosaic_gpu_modules(
        lambda r: mosaic_tma_mvs_bilateral_precompute(r, 2, 2, 4.0, 0.15),
        (ref,),
        arch_tuple,
    )
    assert len(m_mvs) == 1 and "cp.async.bulk.tensor" in m_mvs[0]

    Fs = jnp.ones((32, 3, 3), dtype=jnp.float32)
    x1 = jnp.ones((256, 2), dtype=jnp.float32)
    x2 = jnp.ones((256, 2), dtype=jnp.float32)
    vm = jnp.ones((256,), dtype=jnp.bool_)
    m_cl = _lower_mosaic_gpu_modules(
        lambda F, p1, p2, m: mosaic_sampson_msac_scores_tma(F, p1, p2, m, 16.0, cluster_multicast=True),
        (Fs, x1, x2, vm),
        arch_tuple,
    )
    assert len(m_cl) == 1 and "cp.async.bulk.tensor" in m_cl[0] and "multicast" in m_cl[0]


@pytest.mark.skipif(not _HAS_INTERPRET, reason="JAX Mosaic GPU interpreter unavailable")
def test_p3_9_tma_extended_kernels_race_free_parity():
    """Verify race-free bit-exact parity of P3-9 TMA kernels under InterpretGPUParams(detect_races=True)."""
    from pallax.kernels.mosaic import (
        mosaic_local_correlation_nhwc,
        mosaic_mvs_precompute_ref_bilateral,
        mosaic_sampson_msac_scores_tma,
        mosaic_separable_blur_2d_dynamic,
        mosaic_tma_local_correlation_nhwc,
        mosaic_tma_mvs_bilateral_precompute,
        mosaic_tma_separable_blur_2d,
    )

    interp = _strict_interpret()
    rng = np.random.default_rng(9001)

    # 1. Separable 2D TMA blur (odd unaligned 25x139)
    img = rng.uniform(0.0, 1.0, size=(25, 139)).astype(np.float32)
    xk = np.arange(-3, 4, dtype=np.float64)
    k = np.exp(-0.5 * (xk / 1.4) ** 2)
    k = (k / k.sum()).astype(np.float32)
    got_b = np.asarray(mosaic_tma_separable_blur_2d(jnp.asarray(img), jnp.asarray(k), interpret=interp))
    ref_b = np.asarray(mosaic_separable_blur_2d_dynamic(jnp.asarray(img), jnp.asarray(k)))
    np.testing.assert_allclose(got_b, ref_b, atol=1e-5)

    # 2. Local correlation TMA (C=96 unaligned + out-of-bounds warps)
    f0 = rng.standard_normal((1, 4, 5, 96)).astype(np.float32)
    f1 = rng.standard_normal((1, 4, 5, 96)).astype(np.float32)
    wp = rng.uniform(-1.3, 1.3, size=(1, 4, 5, 2)).astype(np.float32)
    got_c = np.asarray(
        mosaic_tma_local_correlation_nhwc(jnp.asarray(f0), jnp.asarray(f1), jnp.asarray(wp), 1, nhwc=True, interpret=interp)
    )
    ref_c = np.asarray(
        mosaic_local_correlation_nhwc(
            jnp.asarray(f0), jnp.asarray(f1), jnp.asarray(wp), 1, nhwc=True, use_mosaic_kernel=False
        )
    )
    np.testing.assert_allclose(got_c, ref_c, atol=1e-4)

    # 3. MVS bilateral precompute TMA (odd width 67, step=2)
    ref_img = (rng.uniform(0.0, 1.0, size=(7, 67)) - 0.5).astype(np.float32)
    wn_t, wrh_t, ok_t = mosaic_tma_mvs_bilateral_precompute(jnp.asarray(ref_img), 1, 2, 4.0, 0.15, interpret=interp)
    wn_r, wrh_r, ok_r = mosaic_mvs_precompute_ref_bilateral(jnp.asarray(ref_img), 1, 2, 4.0, 0.15)
    np.testing.assert_allclose(np.asarray(wn_t, dtype=np.float32), np.asarray(wn_r, dtype=np.float32), atol=2e-3)
    np.testing.assert_allclose(np.asarray(wrh_t, dtype=np.float32), np.asarray(wrh_r, dtype=np.float32), atol=2e-3)
    np.testing.assert_array_equal(np.asarray(ok_t), np.asarray(ok_r))

    # 4. 2-CTA cluster multicast Sampson MSAC interpreter race check (CPU backend avoids CUDA io_callback serialization)
    if jax.devices()[0].platform == "cpu":
        Fs = rng.standard_normal((19, 3, 3)).astype(np.float32) * 0.01
        x1 = rng.uniform(0.0, 800.0, size=(270, 2)).astype(np.float32)
        x2 = rng.uniform(0.0, 800.0, size=(270, 2)).astype(np.float32)
        vm = np.ones((270,), dtype=bool)
        vm[245:] = False
        got_cl = np.asarray(
            mosaic_sampson_msac_scores_tma(
                jnp.asarray(Fs), jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(vm), 16.0,
                cluster_multicast=True, interpret=interp,
            )
        )
        got_no = np.asarray(
            mosaic_sampson_msac_scores_tma(
                jnp.asarray(Fs), jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(vm), 16.0,
                cluster_multicast=False, interpret=interp,
            )
        )
        np.testing.assert_array_equal(got_cl, got_no)


# ---------------------------------------------------------------------------
# P3-10: Multi-GPU PallaxServerPool Concurrent Coordinator & Batch Sharding
# ---------------------------------------------------------------------------


def test_p3_10_pallax_server_pool_concurrent_dispatch_and_batch(tmp_path: Path):
    """Verify PallaxServerPool spawns isolated per-GPU workers, overlaps jobs, shards batches, and shuts down cleanly."""
    from pallax.worker import PallaxServerPool, send_worker_request

    mock_worker_py = tmp_path / "mock_worker.py"
    mock_worker_py.write_text(
        """
import json, os, socket, sys, time
from pathlib import Path

sock_path = Path(sys.argv[1])
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(str(sock_path))
srv.listen(8)
while True:
    conn, _ = srv.accept()
    with conn:
        raw = b""
        while b"\\n" not in raw:
            chunk = conn.recv(65536)
            if not chunk:
                break
            raw += chunk
        req = json.loads(raw.decode("utf-8").strip())
        op = req.get("op")
        if op == "ping":
            resp = {"ok": True, "op": "ping", "pid": os.getpid(), "stats": {"cuda_env": os.environ.get("CUDA_VISIBLE_DEVICES", "")}}
            conn.sendall((json.dumps(resp) + "\\n").encode("utf-8"))
        elif op == "shutdown":
            conn.sendall((json.dumps({"ok": True, "op": "shutdown"}) + "\\n").encode("utf-8"))
            break
        else:
            time.sleep(0.18)
            resp = {
                "ok": True,
                "op": op,
                "workspace": req.get("workspace", ""),
                "num_images": 5,
                "num_points3d": 120,
                "elapsed_sec": 0.18,
            }
            conn.sendall((json.dumps(resp) + "\\n").encode("utf-8"))
srv.close()
sock_path.unlink(missing_ok=True)
""",
        encoding="utf-8",
    )

    front_sock = tmp_path / "pool.sock"
    pool = PallaxServerPool(
        ["0", "1"],
        socket_path=front_sock,
        quiet=True,
        worker_cmd_override=lambda _gpu, wsock: [sys.executable, str(mock_worker_py), str(wsock)],
    )
    srv_thread = threading.Thread(target=pool.serve_forever, daemon=True)
    srv_thread.start()
    try:
        assert pool.ready_event.wait(timeout=15.0)

        pong = send_worker_request(front_sock, {"op": "ping"}, timeout=5.0)
        assert pong["ok"] and pong["pool"] and pong["num_workers"] == 2
        assert [w["stats"]["cuda_env"] for w in pong["workers"]] == ["0", "1"]

        # 2 concurrent requests must execute in parallel across both slots
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(send_worker_request, front_sock, {"op": "reconstruct", "images": "/a", "workspace": "/w1"})
            f2 = ex.submit(send_worker_request, front_sock, {"op": "reconstruct", "images": "/b", "workspace": "/w2"})
            r1, r2 = f1.result(), f2.result()
        dt_par = time.perf_counter() - t0
        assert r1["ok"] and r2["ok"]
        assert {r1["worker_gpu"], r2["worker_gpu"]} == {"0", "1"}
        assert dt_par < 0.34, f"Expected parallel overlap across 2 workers, took {dt_par:.3f}s"

        # 4-job batch must shard in parallel and preserve exact order
        bresp = send_worker_request(
            front_sock,
            {
                "op": "batch",
                "jobs": [{"name": f"scene_{i}", "images": f"/i{i}", "workspace": f"/w{i}"} for i in range(4)],
            },
            timeout=10.0,
        )
        assert bresp["ok"] and bresp["pool"]
        assert [r["name"] for r in bresp["results"]] == ["scene_0", "scene_1", "scene_2", "scene_3"]
        assert {r["worker_gpu"] for r in bresp["results"]} == {"0", "1"}

        sresp = send_worker_request(front_sock, {"op": "shutdown"}, timeout=5.0)
        assert sresp["ok"] and sresp["op"] == "shutdown" and sresp["jobs_completed"] == 6
    finally:
        pool.stop()
        srv_thread.join(timeout=10.0)
    assert not srv_thread.is_alive()
    assert not front_sock.exists()

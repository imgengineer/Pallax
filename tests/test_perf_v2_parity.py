"""Exact mathematical parity tests for P0-P4 end-to-end performance optimizations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.geometry.camera import Camera
from pallax.config import SiftConfig
from pallax.features.sift import (
    ImageFeatures,
    ImageMeta,
    _enqueue_sift_octaves,
    extract_sift_batch_gpu,
    extract_sift_from_gray,
    finalize_sift_from_pending,
)
from pallax.solvers.global_sfm.solvers import solve_global_positioning_joint_gpu
from pallax.solvers.global_sfm.tracks import _extend_tracks_conflict_free
from pallax.features.matching import VocabTreeGPU, _match_bucket_dim
from pallax.kernels.mosaic import mosaic_match_descriptors_top2
from pallax.kernels.runtime import _batch_project_obs_bc_gpu, _batch_project_obs_gpu
from pallax.solvers.sfm import IncrementalSfMMapper, _ContiguousPointDict
from pallax.geometry.two_view import TwoViewGeometry, refine_homography_fp64
from pallax.geometry.two_view.homography import batch_refine_homography_gpu
from pallax.geometry.two_view.verify import _select_better_essential_batch_gpu


def test_p0_match_bucket_dim_and_single_gemm_strip_parity():
    """Verify compact descriptor buckets and single-GEMM Mosaic top-2 parity (FP32 + FP16)."""
    assert _match_bucket_dim(1700) == 2048
    assert _match_bucket_dim(3500) == 4096
    assert _match_bucket_dim(4563) == 6144
    assert _match_bucket_dim(6144) == 6144
    assert _match_bucket_dim(8192) == 8192

    rng = np.random.default_rng(42)
    # B1 = 2048 triggers the 1024-row strip-tiled single-GEMM path
    n1, n2, dim = 2048, 1024, 128
    d1 = rng.standard_normal((n1, dim)).astype(np.float32)
    d2 = rng.standard_normal((n2, dim)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)

    # Plant strong unique matches so argmax/top2 are strictly separated (no tie ambiguity)
    perm = rng.permutation(n2)[:300]
    d1[:300] = d2[perm] * 0.99 + rng.standard_normal((300, dim)).astype(np.float32) * 0.01
    d1[:300] /= np.linalg.norm(d1[:300], axis=-1, keepdims=True)

    ref_sim = d1 @ d2.T
    ref_part = np.argpartition(-ref_sim, kth=1, axis=1)[:, :2]
    row_idx = np.arange(n1)[:, None]
    ref_vals = ref_sim[row_idx, ref_part]
    swap = ref_vals[:, 1] > ref_vals[:, 0]
    ref_top1_idx = np.where(swap, ref_part[:, 1], ref_part[:, 0])
    ref_top1_val = np.where(swap, ref_vals[:, 1], ref_vals[:, 0])
    ref_top2_val = np.where(swap, ref_vals[:, 0], ref_vals[:, 1])
    ref_col_best = np.argmax(ref_sim, axis=0)

    # FP32 strip-tiled single-GEMM path (with valid masks exercising padding handling too)
    valid1 = jnp.ones((n1,), dtype=jnp.bool_)
    valid2 = jnp.ones((n2,), dtype=jnp.bool_)
    t1i, t1v, t2v, cbi = mosaic_match_descriptors_top2(
        jnp.asarray(d1), jnp.asarray(d2), valid1, valid2
    )
    np.testing.assert_array_equal(np.asarray(t1i), ref_top1_idx)
    np.testing.assert_allclose(np.asarray(t1v), ref_top1_val, atol=1e-5)
    np.testing.assert_allclose(np.asarray(t2v), ref_top2_val, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(cbi), ref_col_best)

    # FP16 descriptor input path (promoted cleanly for exact accumulation)
    t1i_16, t1v_16, t2v_16, cbi_16 = mosaic_match_descriptors_top2(
        jnp.asarray(d1.astype(np.float16)),
        jnp.asarray(d2.astype(np.float16)),
        valid1,
        valid2,
    )
    np.testing.assert_array_equal(np.asarray(t1i_16)[:300], perm)
    np.testing.assert_allclose(np.asarray(t1v_16), ref_top1_val, atol=3e-3)
    np.testing.assert_allclose(np.asarray(t2v_16), ref_top2_val, atol=3e-3)
    assert int(np.sum(np.asarray(cbi_16)[perm] == np.arange(300))) == 300


def test_p1_refine_homography_fp64_analytical_lm_exact_and_robust():
    """Verify analytical-Jacobian 8-DoF Soft-L1 Homography LM recovers exact H with outliers."""
    rng = np.random.default_rng(123)
    H_gt = np.array(
        [[1.08, -0.09, 34.5], [0.06, 0.96, -21.2], [1.8e-4, -1.2e-4, 1.0]],
        dtype=np.float64,
    )
    n_in = 120
    n_out = 20
    p1 = np.column_stack([rng.uniform(50, 750, n_in + n_out), rng.uniform(50, 550, n_in + n_out)])
    p1_h = np.concatenate([p1, np.ones((n_in + n_out, 1))], axis=-1)
    p2_h = (H_gt @ p1_h.T).T
    p2 = p2_h[:, :2] / p2_h[:, 2:3]

    # 1. Noiseless recovery from perturbed initial H (within max_err_px inlier gate)
    H_pert = H_gt + np.array([[0.002, -0.001, 0.8], [0.001, -0.002, -0.7], [2e-6, -2e-6, 0.0]])
    H_rec = refine_homography_fp64(H_pert, p1[:n_in], p2[:n_in], max_err_px=4.0)
    H_rec_n = H_rec / H_rec[2, 2]
    np.testing.assert_allclose(H_rec_n, H_gt, atol=1e-9, rtol=1e-9)

    # 2. Robust Soft-L1 recovery under Gaussian noise + 14% gross outliers
    p2_noisy = p2.copy()
    p2_noisy[:n_in] += rng.normal(0.0, 0.3, size=(n_in, 2))
    p2_noisy[n_in:] += rng.uniform(40.0, 120.0, size=(n_out, 2))
    H_rob = refine_homography_fp64(H_pert, p1, p2_noisy, max_err_px=4.0)
    pred_h = (H_rob @ p1_h[:n_in].T).T
    pred = pred_h[:, :2] / pred_h[:, 2:3]
    med_err = float(np.median(np.linalg.norm(pred - p2[:n_in], axis=-1)))
    assert med_err < 0.25

    # 3. Batched GPU/JIT homography refinement matches CPU refine_homography_fp64
    jax.config.update("jax_enable_x64", True)
    batch_H = batch_refine_homography_gpu(
        [H_pert] * 8, [p1[:n_in]] * 8, [p2[:n_in]] * 8, max_err_px=4.0
    )
    assert len(batch_H) == 8
    for Hb in batch_H:
        np.testing.assert_allclose(Hb / Hb[2, 2], H_gt, atol=1e-8, rtol=1e-8)


def test_p2_contiguous_point_dict_fast_pack_and_bc_proj_parity():
    """Verify _ContiguousPointDict, _pack_track_observations_fast, and Brown-Conrady GPU proj."""
    # 1. _ContiguousPointDict growth, direct mutation, update, and batch_update
    d = _ContiguousPointDict(initial_cap=64)
    d[1] = np.array([1.0, 2.0, 3.0])
    d[150] = np.array([4.0, 5.0, 6.0])
    d.update({300: np.array([7.0, 8.0, 9.0])})
    np.testing.assert_allclose(d.gather(np.array([1, 150, 300])), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    d.batch_update(np.array([1, 300]), np.array([[10.0, 20.0, 30.0], [70.0, 80.0, 90.0]]))
    np.testing.assert_allclose(d[1], [10.0, 20.0, 30.0])
    np.testing.assert_allclose(d.gather(np.array([1, 300])), [[10, 20, 30], [70, 80, 90]])

    # 2. _pack_track_observations_fast matches _pack_track_observations for n_pts >= 300
    rng = np.random.default_rng(7)
    n_imgs = 5
    n_kps = 400
    cams = {1: Camera.from_default(1, 640, 480)}
    metas = {i + 1: ImageMeta(i + 1, f"im_{i}.jpg", 1) for i in range(n_imgs)}
    feats = {
        i + 1: ImageFeatures(
            rng.uniform(0, 640, (n_kps, 4)).astype(np.float32),
            np.zeros((n_kps, 128), dtype=np.float32),
            np.ones(n_kps, dtype=np.float32),
            640,
            480,
        )
        for i in range(n_imgs)
    }
    mapper = IncrementalSfMMapper(cams, metas, feats, {})
    for iid in metas:
        mapper.poses[iid] = (np.eye(3), np.zeros(3))
    pids = []
    for p in range(320):
        obs = [(1, p), (2, p), (3 + (p % 3), p)]
        pids.append(mapper._add_point3d(np.array([float(p), 1.0, 5.0]), obs))

    img_to_idx = {1: 0, 2: 1, 4: 2}
    oi_ref, op_ref, ok_ref = mapper._pack_track_observations(img_to_idx, pids)
    oi_fast, op_fast, ok_fast = mapper._pack_track_observations_fast(
        img_to_idx, np.asarray(pids, dtype=np.int64)
    )
    set_ref = sorted(zip(oi_ref.tolist(), op_ref.tolist(), ok_ref.tolist()))
    set_fast = sorted(zip(oi_fast.tolist(), op_fast.tolist(), ok_fast.tolist()))
    assert set_fast == set_ref

    # 3. _batch_project_obs_bc_gpu matches generic _batch_project_obs_gpu across Family-0 models
    jax.config.update("jax_enable_x64", True)
    models = ["SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"]
    cam_u = []
    for idx, m in enumerate(models):
        c = Camera.from_default(idx + 1, 800, 600, model=m)
        if len(c.params) > 4:
            c.params[4:] = rng.uniform(-0.05, 0.05, size=len(c.params) - 4)
        elif m == "SIMPLE_RADIAL":
            c.params[3] = -0.04
        cam_u.append(c.to_unified())
    cam_u_j = jnp.asarray(np.stack(cam_u, axis=0), dtype=jnp.float64)
    Rs_j = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (len(models), 3, 3))
    ts_j = jnp.asarray(rng.uniform(-0.2, 0.2, (len(models), 3)), dtype=jnp.float64)
    pts_j = jnp.asarray(
        np.column_stack([rng.uniform(-1, 1, 60), rng.uniform(-1, 1, 60), rng.uniform(2, 6, 60)]),
        dtype=jnp.float64,
    )
    oi_j = jnp.asarray(rng.integers(0, len(models), 120), dtype=jnp.int32)
    op_j = jnp.asarray(rng.integers(0, 60, 120), dtype=jnp.int32)
    p_ref, z_ref = _batch_project_obs_gpu(Rs_j, ts_j, cam_u_j, pts_j, oi_j, op_j)
    p_bc, z_bc = _batch_project_obs_bc_gpu(Rs_j, ts_j, cam_u_j, pts_j, oi_j, op_j)
    np.testing.assert_allclose(np.asarray(p_bc), np.asarray(p_ref), atol=1e-11)
    np.testing.assert_allclose(np.asarray(z_bc), np.asarray(z_ref), atol=1e-12)


@pytest.mark.parametrize("bata_iters", [0, 8])
def test_p3_global_positioning_sparse_schur_parity(bata_iters: int):
    """Verify O(nnz) sparse track-pair Schur Global Positioning matches dense Cholesky."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(101 + bata_iters)
    N, P = 10, 60
    angles = np.linspace(0.0, 1.5, N)
    Cs_gt = np.stack([3.0 * np.cos(angles), 0.3 * np.sin(2 * angles), 3.0 * np.sin(angles)], axis=-1)
    Cs_gt -= Cs_gt[0:1]
    Rs = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()
    Xs_gt = rng.uniform(-1.5, 1.5, size=(P, 3))
    Xs_gt[:, 2] += 6.0

    obs_img_l, obs_pt_l, obs_uv_l = [], [], []
    for p in range(P):
        views = rng.choice(N, size=4, replace=False)
        for v in views:
            ray = Rs[v] @ (Xs_gt[p] - Cs_gt[v])
            if ray[2] > 0.2:
                obs_img_l.append(int(v))
                obs_pt_l.append(int(p))
                obs_uv_l.append(ray[:2] / ray[2])

    obs_img = np.asarray(obs_img_l, dtype=np.int32)
    obs_pt = np.asarray(obs_pt_l, dtype=np.int32)
    obs_uv = np.asarray(obs_uv_l, dtype=np.float64)

    C_init = Cs_gt + rng.normal(0.0, 0.15, size=Cs_gt.shape)
    C_init[0] = 0.0
    X_init = Xs_gt + rng.normal(0.0, 0.15, size=Xs_gt.shape)

    C_dense, X_dense = solve_global_positioning_joint_gpu(
        N,
        Rs,
        obs_img,
        obs_pt,
        obs_uv,
        P,
        C_init=C_init,
        X_init=X_init,
        bata_iters=bata_iters,
        lm_iters=25,
        mixed_precision=False,
        use_pcg=False,
        use_sparse_schur=False,
    )
    C_sparse, X_sparse = solve_global_positioning_joint_gpu(
        N,
        Rs,
        obs_img,
        obs_pt,
        obs_uv,
        P,
        C_init=C_init,
        X_init=X_init,
        bata_iters=bata_iters,
        lm_iters=25,
        mixed_precision=False,
        use_pcg=False,
        use_sparse_schur=True,
    )
    np.testing.assert_allclose(C_sparse, C_dense, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose(X_sparse, X_dense, atol=1e-9, rtol=1e-8)


def test_p3_flat_union_find_conflict_free_tracks():
    """Verify flat int32 Union-Find track builder matches conflict-free semantics exactly."""
    base = [{10: 2, 20: 5}, {10: 7, 30: 1}]

    def _tvg(pairs):
        arr = np.asarray(pairs, dtype=np.int32)
        return TwoViewGeometry(
            config_type="CALIBRATED",
            E=np.eye(3),
            F=np.eye(3),
            H=np.eye(3),
            R=np.eye(3),
            t=np.array([1.0, 0.0, 0.0]),
            inlier_matches=arr,
            inlier_mask=np.ones(len(arr), dtype=bool),
            num_inliers=len(arr),
            homography_inliers=0,
            median_tri_angle_deg=10.0,
        )

    extra = {
        # Merge base[0] with img 40 kp 3, and try conflicting merge of base[0] with base[1] (both have img 10!)
        (20, 40): _tvg([[5, 3], [9, 8]]),
        (20, 30): _tvg([[5, 1]]),  # must be skipped because base[0] & base[1] share img 10
        (30, 40): _tvg([[4, 8]]),  # extends new 2-view track {20:9, 40:8} -> {20:9, 30:4, 40:8}
    }
    tracks = _extend_tracks_conflict_free(base, {10, 20, 30, 40}, extra)
    frozen = {frozenset(tr.items()) for tr in tracks}
    expected = {
        frozenset({(10, 2), (20, 5), (40, 3)}),
        frozenset({(10, 7), (30, 1)}),
        frozenset({(20, 9), (30, 4), (40, 8)}),
    }
    assert frozen == expected


@pytest.mark.parametrize("keep_mode", ["contrast", "scale"])
def test_p4_sift_gpu_compaction_matches_cpu_finalize(keep_mode: str):
    """Verify fused GPU SIFT octave compaction matches fallback CPU finalization."""
    rng = np.random.default_rng(77)
    # Use 64-px-aligned dimensions so GPU bucket padding is a no-op and inputs are bit-identical
    gray = rng.random((128, 192), dtype=np.float32)
    cfg = SiftConfig(num_octaves=3, max_num_features=128, first_octave=0, keep_mode=keep_mode)

    # GPU compacted path (default when mask is None)
    f_gpu = extract_sift_from_gray(gray, config=cfg, orig_size=(384, 256))

    # Fallback CPU path on identical octave outputs
    octaves = _enqueue_sift_octaves(jnp.asarray(gray, dtype=jnp.float32), cfg)
    f_cpu = finalize_sift_from_pending((octaves, cfg, 384, 256, 2.0, 2.0, None))

    assert f_gpu.keypoints.shape == f_cpu.keypoints.shape
    assert f_gpu.keypoints.shape[0] > 10
    ord_g = np.lexsort((f_gpu.keypoints[:, 3], f_gpu.keypoints[:, 1], f_gpu.keypoints[:, 0]))
    ord_c = np.lexsort((f_cpu.keypoints[:, 3], f_cpu.keypoints[:, 1], f_cpu.keypoints[:, 0]))
    np.testing.assert_allclose(f_gpu.keypoints[ord_g], f_cpu.keypoints[ord_c], atol=1e-5)
    np.testing.assert_allclose(f_gpu.descriptors[ord_g], f_cpu.descriptors[ord_c], atol=1e-5)
    np.testing.assert_allclose(f_gpu.responses[ord_g], f_cpu.responses[ord_c], atol=1e-5)

    # Batched GPU compaction matches single-image GPU compaction identically
    f_batch = extract_sift_batch_gpu([gray, gray], config=cfg, orig_sizes=[(384, 256), (384, 256)])
    np.testing.assert_allclose(f_batch[0].keypoints, f_gpu.keypoints, atol=1e-5)
    np.testing.assert_allclose(f_batch[0].descriptors, f_gpu.descriptors, atol=1e-5)


def test_p0_vocab_tree_deterministic_and_order_invariant():
    """Verify GEMM VocabTreeGPU is bit-reproducible across runs and feature dict insertion orders."""
    rng = np.random.default_rng(99)
    feats_asc = {}
    for iid in range(1, 13):
        descs = rng.standard_normal((120, 128)).astype(np.float32)
        descs /= np.linalg.norm(descs, axis=-1, keepdims=True)
        feats_asc[iid] = ImageFeatures(
            rng.uniform(0, 640, (120, 4)).astype(np.float32), descs, np.ones(120, dtype=np.float32), 640, 480
        )
    feats_rev = {iid: feats_asc[iid] for iid in reversed(list(feats_asc))}

    vt1 = VocabTreeGPU(num_words=64, branching_factor=8, num_levels=2, seed=0)
    vt1.fit_and_index(feats_asc)
    p1 = vt1.retrieve_pairs(num_neighbors=4)

    vt2 = VocabTreeGPU(num_words=64, branching_factor=8, num_levels=2, seed=0)
    vt2.fit_and_index(feats_rev)
    p2 = vt2.retrieve_pairs(num_neighbors=4)

    assert p1 == p2
    np.testing.assert_allclose(np.asarray(vt1.centroids), np.asarray(vt2.centroids), atol=1e-6)
    np.testing.assert_allclose(np.asarray(vt1.level1_centroids), np.asarray(vt2.level1_centroids), atol=1e-6)


def test_p1_select_better_essential_msac_prefers_exact_over_perturbed():
    """Verify _select_better_essential_batch_gpu picks lower-MSAC-Sampson E cleanly."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(321)
    K = np.array([[800.0, 0.0, 400.0], [0.0, 800.0, 300.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    theta = 0.25
    R_gt = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float64,
    )
    t_gt = np.array([1.0, 0.05, -0.1], dtype=np.float64)
    t_gt /= np.linalg.norm(t_gt)
    tx = np.array([[0, -t_gt[2], t_gt[1]], [t_gt[2], 0, -t_gt[0]], [-t_gt[1], t_gt[0], 0]], dtype=np.float64)
    E_gt = tx @ R_gt
    E_bad = E_gt + rng.normal(0.0, 0.05, size=(3, 3))

    pts3d = np.column_stack([rng.uniform(-1.5, 1.5, 64), rng.uniform(-1.0, 1.0, 64), rng.uniform(3.0, 7.0, 64)])
    p1_h = (K @ pts3d.T).T
    p2_h = (K @ (R_gt @ pts3d.T + t_gt[:, None])).T
    px1 = p1_h[:, :2] / p1_h[:, 2:3]
    px2 = p2_h[:, :2] / p2_h[:, 2:3]

    vm = jnp.ones((2, 64), dtype=jnp.bool_)
    in_a = jnp.ones((2, 64), dtype=jnp.bool_)
    in_b = jnp.ones((2, 64), dtype=jnp.bool_)
    E_a = jnp.stack([jnp.asarray(E_bad), jnp.asarray(E_gt)], axis=0)
    E_b = jnp.stack([jnp.asarray(E_gt), jnp.asarray(E_bad)], axis=0)
    px1_b = jnp.broadcast_to(jnp.asarray(px1)[None], (2, 64, 2))
    px2_b = jnp.broadcast_to(jnp.asarray(px2)[None], (2, 64, 2))
    K_b = jnp.broadcast_to(jnp.asarray(K)[None], (2, 3, 3))

    E_sel, _ = _select_better_essential_batch_gpu(
        E_a, in_a, E_b, in_b, px1_b, px2_b, vm, K_b, K_b, jnp.float64(16.0)
    )
    np.testing.assert_allclose(np.asarray(E_sel[0]), E_gt, atol=1e-12)
    np.testing.assert_allclose(np.asarray(E_sel[1]), E_gt, atol=1e-12)

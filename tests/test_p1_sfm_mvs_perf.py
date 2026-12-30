"""Regression and parity tests for P1 Global SfM CSR and MVS NCC optimizations."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.geometry.camera import Camera
from pallax.features import ImageFeatures
from pallax.solvers.global_sfm import (
    GlobalSfMConfig,
    GlobalSfMMapper,
    _build_consistent_tracks,
    _csr_to_tracks,
    _extend_tracks_conflict_free,
    _tracks_to_csr,
)
from pallax.kernels.mosaic import mosaic_mvs_precompute_ref_bilateral
from pallax.dense.mvs import (
    _bilinear_sample_flat,
    _compute_ray_grid,
    _evaluate_hypothesis_cost_half,
    _evaluate_hypothesis_cost_pair_half,
    _patchmatch_solve_view_gpu,
)
from pallax.solvers.sfm import ImageMeta
from pallax.geometry.two_view import TwoViewGeometry


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rotvec))
    if ang < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def _dummy_tvg(matches: np.ndarray) -> TwoViewGeometry:
    m = np.asarray(matches, dtype=np.int32)
    return TwoViewGeometry(
        config_type="CALIBRATED",
        E=np.eye(3, dtype=np.float64),
        F=np.eye(3, dtype=np.float64),
        H=np.eye(3, dtype=np.float64),
        R=np.eye(3, dtype=np.float64),
        t=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        inlier_matches=m,
        inlier_mask=np.ones((m.shape[0],), dtype=bool),
        num_inliers=int(m.shape[0]),
        homography_inliers=0,
        median_tri_angle_deg=10.0,
    )


def test_global_sfm_int_packed_union_find_and_csr_roundtrip() -> None:
    """Integer-packed Union-Find handles conflicts cleanly and CSR roundtrips sorted by image_id."""
    edges = {
        (1, 2): _dummy_tvg([[10, 20], [11, 21]]),
        (2, 3): _dummy_tvg([[20, 30], [21, 31]]),
        # Conflicting duplicate keypoint in image 1 for track 10-20-30
        (1, 3): _dummy_tvg([[99, 30]]),
    }
    tracks = _build_consistent_tracks({1, 2, 3}, edges)
    # Conflict-free strength-ordered Union-Find rejects the weak conflicting match (1,99)-(3,30)
    # while keeping the strong 3-view track {1: 10, 2: 20, 3: 30} intact.
    sets = [frozenset(tr.items()) for tr in tracks]
    assert frozenset({(1, 10), (2, 20), (3, 30)}) in sets
    assert frozenset({(1, 11), (2, 21), (3, 31)}) in sets
    assert all((1, 99) not in s for s in sets)

    # Conflict-free extension adds image 4 cleanly while rejecting conflicting link to track 1
    extra = {
        (3, 4): _dummy_tvg([[31, 41], [30, 40]]),
        (1, 4): _dummy_tvg([[10, 41]]),
    }
    ext = _extend_tracks_conflict_free(tracks, {1, 2, 3, 4}, extra)
    ext_sets = [frozenset(tr.items()) for tr in ext]
    assert frozenset({(1, 11), (2, 21), (3, 31), (4, 41)}) in ext_sets
    assert frozenset({(1, 10), (2, 20), (3, 30), (4, 40)}) in ext_sets

    comp_ids = [1, 2, 3, 4]
    id_to_idx = {iid: idx for idx, iid in enumerate(comp_ids)}
    csr = _tracks_to_csr(ext, id_to_idx)
    assert csr.num_tracks == len(ext)
    for ti in range(csr.num_tracks):
        s0, s1 = int(csr.starts[ti]), int(csr.starts[ti + 1])
        assert np.all(np.diff(csr.obs_img[s0:s1]) > 0)
    rebuilt = _csr_to_tracks(csr, comp_ids)
    assert [frozenset(t.items()) for t in rebuilt] == ext_sets


def test_global_sfm_csr_end_to_end_accuracy_and_consistency() -> None:
    """CSR GlobalSfMMapper reconstructs an 8-camera scene accurately with consistent indices."""
    with jax.enable_x64(True):
        rng = np.random.default_rng(2026)
        W, H, f = 800, 600, 650.0
        cam = Camera(1, "SIMPLE_PINHOLE", W, H, np.array([f, W * 0.5, H * 0.5]), prior_focal_length=True)
        K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        n_pts = 180
        pts3d = np.column_stack(
            [rng.uniform(-2.2, 2.2, n_pts), rng.uniform(-1.6, 1.6, n_pts), rng.uniform(5.0, 9.5, n_pts)]
        )
        n_cams = 8
        Rs_gt: dict[int, np.ndarray] = {}
        ts_gt: dict[int, np.ndarray] = {}
        feats: dict[int, ImageFeatures] = {}
        metas: dict[int, ImageMeta] = {}
        pt_to_kp: dict[tuple[int, int], int] = {}

        for ci in range(n_cams):
            iid = ci + 1
            ang = (ci - 3.5) * 0.14
            C = np.array([2.2 * np.sin(ang), 0.15 * np.cos(ci), 0.0], dtype=np.float64)
            R = _rodrigues(np.array([0.02 * (ci % 3 - 1), -ang * 0.55, 0.01 * (ci % 2)], dtype=np.float64))
            t = -R @ C
            Rs_gt[iid] = R
            ts_gt[iid] = t

            p_cam = (R @ pts3d.T).T + t[None, :]
            proj = (K @ p_cam.T).T
            uv = proj[:, :2] / proj[:, 2:3] + rng.normal(scale=0.15, size=(n_pts, 2))
            vis = np.nonzero((p_cam[:, 2] > 1.0) & (uv[:, 0] >= 5) & (uv[:, 0] < W - 5) & (uv[:, 1] >= 5) & (uv[:, 1] < H - 5))[0]
            kpts = np.zeros((len(vis), 4), dtype=np.float32)
            kpts[:, :2] = uv[vis].astype(np.float32)
            for kidx, pidx in enumerate(vis):
                pt_to_kp[(iid, int(pidx))] = kidx
            rgb = rng.integers(30, 220, size=(H // 4, W // 4, 3), dtype=np.uint8)
            feats[iid] = ImageFeatures(kpts, np.zeros((len(vis), 128), dtype=np.float32), np.ones(len(vis), dtype=np.float32), W, H)
            metas[iid] = ImageMeta(image_id=iid, name=f"cam_{iid}.png", camera_id=1, rgb=rgb)

        tvgs: dict[tuple[int, int], TwoViewGeometry] = {}
        for i in range(1, n_cams + 1):
            for j in range(i + 1, n_cams + 1):
                if j - i > 3:
                    continue
                ms = [[pt_to_kp[(i, p)], pt_to_kp[(j, p)]] for p in range(n_pts) if (i, p) in pt_to_kp and (j, p) in pt_to_kp]
                if len(ms) < 20:
                    continue
                R_rel = Rs_gt[j] @ Rs_gt[i].T
                t_rel = ts_gt[j] - R_rel @ ts_gt[i]
                t_dir = t_rel / max(float(np.linalg.norm(t_rel)), 1e-12)
                m_arr = np.asarray(ms, dtype=np.int32)
                tvgs[(i, j)] = TwoViewGeometry(
                    config_type="CALIBRATED",
                    E=np.eye(3, dtype=np.float64),
                    F=np.eye(3, dtype=np.float64),
                    H=np.eye(3, dtype=np.float64),
                    R=R_rel,
                    t=t_dir,
                    inlier_matches=m_arr,
                    inlier_mask=np.ones((m_arr.shape[0],), dtype=bool),
                    num_inliers=int(m_arr.shape[0]),
                    homography_inliers=0,
                    median_tri_angle_deg=12.0,
                )

        gcfg = GlobalSfMConfig(min_model_size=4)
        mapper = GlobalSfMMapper({1: cam}, metas, feats, tvgs, config=gcfg)
        rec = mapper.reconstruct(verbose=False)

        assert len(rec.images) == n_cams
        assert len(rec.points3D) >= 120
        assert rec.mean_reprojection_error() < 0.6

        # Verify sorted Point3D.image_ids and bidirectional image<->point3D index consistency
        for pid, pt in rec.points3D.items():
            assert np.all(np.diff(pt.image_ids) > 0)
            for iid, kidx in zip(pt.image_ids.tolist(), pt.point2D_idxs.tolist()):
                assert rec.images[iid].point3D_ids[kidx] == pid

        # Verify relative rotation accuracy against ground truth (< 0.5 deg)
        R_ref_est = rec.images[1].R()
        R_ref_gt = Rs_gt[1]
        for iid in range(2, n_cams + 1):
            R_rel_est = rec.images[iid].R() @ R_ref_est.T
            R_rel_gt = Rs_gt[iid] @ R_ref_gt.T
            ang = np.degrees(np.arccos(np.clip((np.trace(R_rel_est.T @ R_rel_gt) - 1.0) * 0.5, -1.0, 1.0)))
            assert ang < 0.5


def test_mvs_bilinear_sample_flat_standard_and_degenerate() -> None:
    """Branchless bilinear sample matches exact coordinates on standard and 1x1 images."""
    img = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    xs = jnp.array([-0.5, 0.0, 1.5, 3.0, 3.5], dtype=jnp.float32)
    ys = jnp.array([0.0, 0.5, 1.25, 2.0, 2.5], dtype=jnp.float32)
    vals, ok = _bilinear_sample_flat(img.reshape(-1), 3, 4, xs, ys)
    np.testing.assert_array_equal(np.asarray(ok), np.array([False, True, True, True, False]))
    np.testing.assert_allclose(np.asarray(vals[1]), 2.0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(vals[2]), 6.5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(vals[3]), 11.0, atol=1e-3)

    img1 = jnp.array([7.5], dtype=jnp.float32)
    v1, ok1 = _bilinear_sample_flat(img1, 1, 1, jnp.array([0.0, 1.0]), jnp.array([0.0, 0.0]))
    np.testing.assert_array_equal(np.asarray(ok1), np.array([True, False]))
    np.testing.assert_allclose(np.asarray(v1), np.array([7.5, 7.5]), atol=1e-5)


@pytest.mark.parametrize("radius", [2, 3, 5])
@pytest.mark.parametrize("use_geom", [False, True])
def test_mvs_unrolled_and_loop_ncc_pair_parity(radius: int, use_geom: bool) -> None:
    """Single and paired pre-whitened NCC evaluators agree across unrolled (r=2,3) and loop (r=5)."""
    rng = np.random.default_rng(11 + radius)
    H, W, S = 24, 32, 3
    W_half = W // 2
    ref_gray = jnp.asarray(rng.uniform(0.0, 1.0, (H, W)).astype(np.float32))
    src_grays = jnp.asarray((rng.uniform(0.0, 1.0, (S, H, W)) - 0.5).astype(np.float16))
    ref_K = jnp.array([[36.0, 0.0, 16.0], [0.0, 36.0, 12.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    src_Ks = jnp.broadcast_to(ref_K, (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (S, 3, 3))
    t_rels = jnp.asarray([[0.15, 0.0, 0.0], [-0.12, 0.02, 0.0], [0.0, 0.14, 0.0]], dtype=jnp.float32)
    src_depths = jnp.full((S, H, W), 4.0, dtype=jnp.float32) if use_geom else None

    wn_rb, wrh_rb, ok_rb = mosaic_mvs_precompute_ref_bilateral(ref_gray - 0.5, radius, 1, 2.0, 0.2)
    rays_full = _compute_ray_grid(H, W, ref_K)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs = 2 * cols + (ys % 2)
    rays = rays_full[ys, xs]

    coords_1d = np.arange(-radius, radius + 1, dtype=np.int32)
    col_dxs = tuple(float(v) for v in coords_1d)
    row_dys = jnp.asarray(coords_1d, dtype=jnp.float32)

    d0 = jnp.asarray(rng.uniform(2.5, 6.0, (H, W_half)).astype(np.float32))
    d1 = jnp.asarray(rng.uniform(2.5, 6.0, (H, W_half)).astype(np.float32))
    n0 = -rays / jnp.maximum(jnp.linalg.norm(rays, axis=-1, keepdims=True), 1e-8)
    n1 = n0

    c0_ref = _evaluate_hypothesis_cost_half(
        d0, n0, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], ref_K, row_dys, col_dxs,
        src_grays, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    c1_ref = _evaluate_hypothesis_cost_half(
        d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], ref_K, row_dys, col_dxs,
        src_grays, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    c0_pair, c1_pair = _evaluate_hypothesis_cost_pair_half(
        d0, n0, d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], ref_K, row_dys, col_dxs,
        src_grays, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    np.testing.assert_allclose(np.asarray(c0_pair), np.asarray(c0_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(c1_pair), np.asarray(c1_ref), atol=1e-5)


def test_mvs_paired_refinement_converges_photo_and_geom() -> None:
    """Paired refinement inside _patchmatch_solve_view_gpu recovers a textured fronto-parallel plane."""
    H, W = 32, 48
    f = 48.0
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    z_true = 4.0

    # Analytic continuous multi-frequency texture on world plane z = z_true
    def _tex(xw: np.ndarray, yw: np.ndarray) -> np.ndarray:
        v = (
            0.5
            + 0.22 * np.sin(2.9 * xw + 0.7 * yw)
            + 0.18 * np.cos(3.7 * yw - 1.1 * xw)
            + 0.10 * np.sin(6.1 * (xw - yw))
        )
        return np.clip(v, 0.0, 1.0).astype(np.float32)

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5, np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
    xw_ref = (xx - K[0, 2]) / K[0, 0] * z_true
    yw_ref = (yy - K[1, 2]) / K[1, 1] * z_true
    ref_gray = _tex(xw_ref, yw_ref)

    t_list = [
        np.array([0.35, 0.0, 0.0], dtype=np.float32),
        np.array([-0.35, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.25, 0.0], dtype=np.float32),
    ]
    src_grays = []
    for t in t_list:
        xw_s = (xx - K[0, 2]) / K[0, 0] * z_true - t[0]
        yw_s = (yy - K[1, 2]) / K[1, 1] * z_true - t[1]
        src_grays.append(_tex(xw_s, yw_s))

    src_grays_j = jnp.asarray(np.stack(src_grays, axis=0))
    K_j = jnp.asarray(K)
    src_Ks_j = jnp.broadcast_to(K_j, (3, 3, 3))
    R_rels_j = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (3, 3, 3))
    t_rels_j = jnp.asarray(np.stack(t_list, axis=0))
    init_d = jnp.full((H, W), 3.3, dtype=jnp.float32)
    init_n = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), (H, W, 3))

    d_p, n_p, _c_p = _patchmatch_solve_view_gpu(
        jnp.asarray(ref_gray), K_j, src_grays_j, src_Ks_j, R_rels_j, t_rels_j, None,
        init_d, init_n, 2.5, 6.0, 2.0, 0.25, 0.3, 3.0, jax.random.PRNGKey(0), 5, 2, 1, 2, False,
    )
    med_err_p = float(np.median(np.abs(np.asarray(d_p[5:-5, 6:-6]) - z_true)) / z_true)
    assert med_err_p < 0.03

    src_depths = jnp.full((3, H, W), z_true, dtype=jnp.float32)
    d_g, _n_g, _c_g = _patchmatch_solve_view_gpu(
        jnp.asarray(ref_gray), K_j, src_grays_j, src_Ks_j, R_rels_j, t_rels_j, src_depths,
        d_p, n_p, 2.5, 6.0, 2.0, 0.25, 0.3, 3.0, jax.random.PRNGKey(1), 2, 2, 1, 2, True,
    )
    med_err_g = float(np.median(np.abs(np.asarray(d_g[5:-5, 6:-6]) - z_true)) / z_true)
    assert med_err_g < 0.03

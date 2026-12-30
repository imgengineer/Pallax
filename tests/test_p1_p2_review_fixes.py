"""Regression tests for P1/P2 audit fixes across checkpoints, ops, NNX models, geometry, solvers, dense, CLI, API, IO & data."""

from __future__ import annotations

import json
import sqlite3
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from pallax import api
from pallax.cli.config_cli import apply_overrides, load_config
from pallax.config import (
    BAConfig,
    DataLoaderConfig,
    DINOConfig,
    FusionConfig,
    GlobalSfMConfig,
    HierarchicalSfMConfig,
    MatchConfig,
    PipelineConfig,
    SiftConfig,
)
from pallax.data.dataloader import decode_image_opencv, decode_mask_opencv, iter_feature_images
from pallax.data.exif import ExifMetadata, _dms_to_deg, _populate_exif_metadata, lookup_sensor_width_mm
from pallax.dense.fusion import _bilinear_sample_multi_2d
from pallax.dense.mvs.kernels import _bilinear_sample_flat
from pallax.features.matching import transitive_match_pairs
from pallax.features.sift import ImageFeatures, ImageMeta
from pallax.geometry.camera import Camera
from pallax.geometry.pnp import p3p_lambda_twist
from pallax.geometry.two_view import TwoViewGeometry, decompose_homography_matrix
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, read_images_binary, read_ply, rotmat_to_qvec_np
from pallax.io.database import ColmapDatabase, PosePrior, rebuild_database
from pallax.io.model_tools import (
    export_cam_files,
    filter_reconstruction_images,
    generate_synthetic_dataset,
    split_reconstruction,
)
from pallax.kernels.buckets import pad_with_mask
from pallax.kernels.mosaic.sift import mosaic_separable_blur_2d
from pallax.nn.aliked import _select_spatial_grid_indices
from pallax.nn.checkpoints import (
    _StripAuthCrossHostRedirectHandler,
    download_hf_safetensors_model,
    load_safetensors_numpy,
)
from pallax.nn.dino import _fuse_or_replace_features, project_descriptors_pca
from pallax.nn.ops import (
    bilinear_resize_nhwc,
    bilinear_zero_indices_and_weights,
    build_axial_rope_2d,
    l2_normalize,
)
from pallax.nn.romav2 import merge_dense_matches_to_sfm_tracks, sample_stratified_correspondences
from pallax.nn.superpoint import _subpixel_refine_parabolic, sample_superpoint_descriptors
from pallax.pipeline import run_colmap_pipeline
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.solvers.global_sfm.rotation_averaging import _compute_triplet_stats


# ---------------------------------------------------------------------------
# Step 1: Checkpoints & Ops
# ---------------------------------------------------------------------------


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


def test_redirect_strips_authorization_cross_host():
    handler = _StripAuthCrossHostRedirectHandler()
    req = urllib.request.Request(
        "https://huggingface.co/repo/resolve/main/model.safetensors",
        headers={"Authorization": "Bearer secret", "User-Agent": "test"},
    )
    cross = handler.redirect_request(
        req, None, 302, "Found", {}, "https://cdn-lfs.hf.co/blob/123"
    )
    assert cross is not None
    assert "Authorization" not in cross.headers
    assert "Authorization" not in cross.unredirected_hdrs

    same = handler.redirect_request(
        req, None, 302, "Found", {}, "https://huggingface.co/repo/resolve/main/other.safetensors"
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret"


def test_safetensors_mmap_bool_i8_i16_and_oob(tmp_path: Path):
    p = tmp_path / "mixed.safetensors"
    b_arr = np.array([True, False, True], dtype=np.bool_)
    i8_arr = np.array([-5, 0, 127], dtype=np.int8)
    i16_arr = np.array([-1000, 42], dtype=np.int16)
    f32_arr = np.array([[1.5, -2.5]], dtype=np.float32)
    _write_safetensors(
        p,
        {
            "b": ("BOOL", [3], b_arr.tobytes()),
            "i8": ("I8", [3], i8_arr.tobytes()),
            "i16": ("I16", [2], i16_arr.tobytes()),
            "f32": ("F32", [1, 2], f32_arr.tobytes()),
        },
    )
    loaded = load_safetensors_numpy(p)
    np.testing.assert_array_equal(loaded["b"], b_arr)
    np.testing.assert_array_equal(loaded["i8"], i8_arr)
    np.testing.assert_array_equal(loaded["i16"], i16_arr)
    np.testing.assert_allclose(loaded["f32"], f32_arr)

    bad = tmp_path / "oob.safetensors"
    hdr = json.dumps({"x": {"dtype": "F32", "shape": [4], "data_offsets": [0, 999]}}).encode("utf-8")
    bad.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        load_safetensors_numpy(bad)


def test_hf_sharded_offline_cache_and_path_traversal(tmp_path: Path):
    repo = "org/fake-sharded-model"
    model_dir = tmp_path / repo.replace("/", "--")
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(model_dir / shard_name, {"w": ("F32", [2], np.ones(2, dtype=np.float32).tobytes())})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": shard_name}}), encoding="utf-8"
    )
    cfg, resolved = download_hf_safetensors_model(repo, cache_dir=tmp_path)
    assert cfg["hidden_size"] == 16
    assert resolved == model_dir

    # Path traversal in sharded index must be rejected
    bad_dir = tmp_path / "org--bad-model"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    (bad_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../escape.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        download_hf_safetensors_model("org/bad-model", cache_dir=tmp_path)


def test_ops_l2_grad_separable_bilinear_clamp_and_rope():
    # Zero-vector L2 norm must have finite gradient
    g = jax.grad(lambda x: jnp.sum(l2_normalize(x, axis=-1, eps=1e-12)))(jnp.zeros((3,), dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g)))

    # Separable bilinear resize exact parity for align_corners=False and True
    rng = np.random.default_rng(0)
    img = jnp.asarray(rng.standard_normal((2, 7, 9, 4)).astype(np.float32))
    for ac in (False, True):
        out = np.asarray(bilinear_resize_nhwc(img, 11, 13, align_corners=ac))
        assert out.shape == (2, 11, 13, 4)
        assert np.all(np.isfinite(out))
        if ac:
            # Corner pixels match exactly when align_corners=True
            np.testing.assert_allclose(out[:, 0, 0, :], np.asarray(img[:, 0, 0, :]), atol=1e-5)
            np.testing.assert_allclose(out[:, -1, -1, :], np.asarray(img[:, -1, -1, :]), atol=1e-5)

    # Huge / infinite coordinates must not overflow int32 indices or emit non-zero weights
    px = jnp.asarray([1e20, -1e20, np.inf, -np.inf, 2.5], dtype=jnp.float64)
    py = jnp.asarray([2.0, 2.0, 2.0, 2.0, 1.5], dtype=jnp.float64)
    y0, y1, x0, x1, w00, w01, w10, w11 = bilinear_zero_indices_and_weights(px, py, 8, 8)
    for idx in (y0, y1, x0, x1):
        arr = np.asarray(idx)
        assert np.all((arr >= 0) & (arr < 8))
    w_sum = np.asarray(w00 + w01 + w10 + w11).reshape(-1)
    assert np.all(np.isfinite(w_sum))
    np.testing.assert_allclose(w_sum[:4], 0.0, atol=1e-6)
    np.testing.assert_allclose(w_sum[4], 1.0, atol=1e-6)

    # RoPE argument validation
    with pytest.raises(ValueError):
        build_axial_rope_2d(0, 4, head_dim=16)
    with pytest.raises(ValueError):
        build_axial_rope_2d(4, 4, head_dim=6)


# ---------------------------------------------------------------------------
# Step 2: Flax NNX Models (SuperPoint, ALIKED, DINO, RoMa v2)
# ---------------------------------------------------------------------------


def test_superpoint_border_descriptor_and_parabolic_refine():
    desc_map = jnp.ones((8, 8, 16), dtype=jnp.float32) / jnp.sqrt(16.0)
    kpts = jnp.asarray([[0.0, 0.0], [63.0, 63.0], [31.5, 31.5]], dtype=jnp.float32)
    descs = np.asarray(sample_superpoint_descriptors(kpts, desc_map, scale=8))
    norms = np.linalg.norm(descs, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    # Concave quadratic peak with true offset (+0.25 in x, -0.25 in y)
    H, W = 7, 7
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    scores_peak = 1.0 - 0.1 * ((xx - 3.25) ** 2 + (yy - 2.75) ** 2)
    rx, ry = _subpixel_refine_parabolic(scores_peak, np.array([3], dtype=np.int32), np.array([3], dtype=np.int32))
    assert np.isclose(rx[0], 3.25, atol=1e-4)
    assert np.isclose(ry[0], 2.75, atol=1e-4)

    # Convex (local min) or flat surface must produce zero shift
    scores_convex = 0.1 * ((xx - 3.2) ** 2 + (yy - 3.2) ** 2)
    cx, cy = _subpixel_refine_parabolic(scores_convex, np.array([3], dtype=np.int32), np.array([3], dtype=np.int32))
    assert cx[0] == 3.0 and cy[0] == 3.0


def test_aliked_spatial_grid_tiebreak():
    # Two cells: cell 0 has score 0.2, cell 1 has score 0.9; requesting 1 keypoint must pick cell 1 (higher score)
    xs = np.array([5.0, 55.0], dtype=np.float32)
    ys = np.array([5.0, 5.0], dtype=np.float32)
    scores = np.array([0.2, 0.9], dtype=np.float32)
    idx = _select_spatial_grid_indices(ys, xs, scores, height=64, width=64, max_kpts=1, grid_cols=2, grid_rows=1)
    assert idx.tolist() == [1]


def test_dino_zero_kpt_mode_validation_and_deterministic_pca():
    empty_feat = ImageFeatures(
        keypoints=np.zeros((0, 4), dtype=np.float32),
        descriptors=np.zeros((0, 128), dtype=np.float32),
        responses=np.zeros((0,), dtype=np.float32),
        width=64,
        height=64,
    )
    pm = np.zeros((4, 4, 32), dtype=np.float32)

    with pytest.raises(ValueError, match="Unsupported DINO mode"):
        _fuse_or_replace_features(
            empty_feat, pm, 64, 64, DINOConfig(enabled=True, mode="bogus", dino_weight=0.5), patch_size=16
        )

    out_hyb = _fuse_or_replace_features(
        empty_feat, pm, 64, 64, DINOConfig(enabled=True, mode="HYBRID", dino_weight=0.5), patch_size=16
    )
    assert out_hyb.descriptors.shape == (0, 160)
    out_only = _fuse_or_replace_features(
        empty_feat, pm, 64, 64, DINOConfig(enabled=True, mode="DINO_ONLY", dino_weight=0.5), patch_size=16
    )
    assert out_only.descriptors.shape == (0, 32)
    out_ret = _fuse_or_replace_features(
        empty_feat, pm, 64, 64, DINOConfig(enabled=True, mode="retrieval", dino_weight=0.5), patch_size=16
    )
    assert out_ret.descriptors.shape == (0, 128)

    # PCA determinism regardless of dict key order + graceful handling of empty image
    rng = np.random.default_rng(7)
    f1 = ImageFeatures(
        np.zeros((20, 4), dtype=np.float32),
        rng.standard_normal((20, 16)).astype(np.float32),
        np.ones(20, dtype=np.float32),
        64,
        64,
    )
    f2 = ImageFeatures(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0, 16), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        64,
        64,
    )
    p_a = project_descriptors_pca({1: f1, 2: f2}, pca_dim=8)
    p_b = project_descriptors_pca({2: f2, 1: f1}, pca_dim=8)
    assert p_a[1].descriptors.shape == (20, 8)
    assert p_a[2].descriptors.shape == (0, 8)
    np.testing.assert_allclose(p_a[1].descriptors, p_b[1].descriptors, atol=1e-6)


def test_romav2_stratified_tiebreak_and_self_pair_skip():
    H, W = 16, 16
    warp = np.zeros((H, W, 2), dtype=np.float32)
    overlap = np.zeros((H, W), dtype=np.float32)
    overlap[2, 2] = 0.4   # top-left cell
    overlap[2, 14] = 0.9  # top-right cell (higher confidence)
    pts_a, _pts_b, confs = sample_stratified_correspondences(
        warp, overlap, (64, 64), (64, 64), cert_threshold=0.25, max_matches=1, grid_cols=2, grid_rows=2
    )
    assert pts_a.shape == (1, 2)
    assert np.isclose(confs[0], 0.9, atol=1e-5)

    # Self-pair (1, 1) and missing image ID (1, 99) must be skipped safely
    pts = np.linspace(10.0, 50.0, 20, dtype=np.float32)
    xy = np.stack([pts, pts], axis=-1)
    c = np.full(20, 0.9, dtype=np.float32)
    feats, matches = merge_dense_matches_to_sfm_tracks(
        {(1, 1): (xy, xy, c), (1, 99): (xy, xy, c), (1, 2): (xy, xy, c)},
        {1: (64, 64), 2: (64, 64)},
        min_num_matches=10,
    )
    assert (1, 1) not in matches
    assert (1, 99) not in matches
    assert (1, 2) in matches
    assert len(feats) == 2


# ---------------------------------------------------------------------------
# Step 3: Geometry, Features & Kernels
# ---------------------------------------------------------------------------


def test_p3p_lambdatwist_symmetric_isosceles():
    # Symmetric isosceles triangle centered at origin (gamma = 0 / |qa| ~ 0)
    X_world = np.array([[-1.0, 0.0, 4.0], [1.0, 0.0, 4.0], [0.0, 1.5, 4.0]], dtype=np.float64)
    theta = 0.2
    R_gt = np.array(
        [[np.cos(theta), 0.0, np.sin(theta)], [0.0, 1.0, 0.0], [-np.sin(theta), 0.0, np.cos(theta)]],
        dtype=np.float64,
    )
    t_gt = np.array([0.3, -0.2, 0.5], dtype=np.float64)
    P_cam = (R_gt @ X_world.T).T + t_gt
    bearings = P_cam / np.linalg.norm(P_cam, axis=-1, keepdims=True)
    Rs, ts, valid = p3p_lambda_twist(jnp.asarray(bearings), jnp.asarray(X_world))
    Rs_np, ts_np, valid_np = np.asarray(Rs), np.asarray(ts), np.asarray(valid)
    assert np.any(valid_np)
    errs = [
        float(np.linalg.norm(Rs_np[k] - R_gt) + np.linalg.norm(ts_np[k] - t_gt))
        for k in range(4)
        if valid_np[k]
    ]
    assert min(errs) < 1e-4


def test_homography_decomposition_rejects_reflections():
    K = np.eye(3, dtype=np.float64)
    H_reflect = np.diag([-1.0, 1.0, 1.0])
    # With reflected correspondences, positive-depth cheirality fixes det(H_norm) = -1 < 0 -> rejected
    uv1 = np.array([[0.1, 0.2], [-0.3, 0.4], [0.2, -0.1], [-0.1, -0.2]], dtype=np.float64)
    uv2 = np.column_stack([-uv1[:, 0], uv1[:, 1]])
    sols = decompose_homography_matrix(H_reflect, K, K, uv1=uv1, uv2=uv2)
    assert len(sols) == 0


def test_transitive_match_pairs_skips_attempted_pairs():
    rng = np.random.default_rng(1)
    kpts = np.column_stack([rng.uniform(0, 100, 30), rng.uniform(0, 100, 30), np.ones(30), np.zeros(30)]).astype(np.float32)
    descs = rng.standard_normal((30, 128)).astype(np.float32)
    descs /= np.linalg.norm(descs, axis=-1, keepdims=True)
    feats = {i: ImageFeatures(kpts, descs, np.ones(30, dtype=np.float32), 100, 100) for i in (1, 2, 3)}
    base_m = np.column_stack([np.arange(20), np.arange(20)]).astype(np.int32)
    existing = {(1, 2): base_m, (2, 3): base_m}
    # Pair (1, 3) is already marked attempted -> must NOT be re-matched
    added = transitive_match_pairs(
        existing, feats, MatchConfig(min_num_matches=5), attempted_pairs={(1, 3)}
    )
    assert (1, 3) not in added


def test_mosaic_sift_float64_fallback_and_pad_with_mask():
    with jax.enable_x64():
        img64 = jnp.ones((32, 32), dtype=jnp.float64) * 0.5
        blurred = mosaic_separable_blur_2d(img64, sigma=1.2)
        assert blurred.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(blurred), 0.5, atol=1e-6)

    with pytest.raises(ValueError, match="target_len"):
        pad_with_mask(jnp.ones((10, 2)), target_len=5)


# ---------------------------------------------------------------------------
# Step 4: Solvers & Dense MVS/Fusion
# ---------------------------------------------------------------------------


def test_ceres_ba_pcg_and_matrix_free_converge():
    rng = np.random.default_rng(123)
    cam = Camera.from_default(1, 640, 480, model="PINHOLE", focal_factor=1.0)
    K = cam.K_matrix()
    N_cam, N_pt = 4, 24
    pts_gt = rng.uniform([-1.5, -1.0, 4.0], [1.5, 1.0, 7.0], size=(N_pt, 3))
    Rs_gt, ts_gt = [], []
    for k in range(N_cam):
        ang = -0.25 + 0.5 * k / (N_cam - 1)
        R = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
        C = np.array([2.0 * np.sin(ang), 0.0, 0.0])
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
    Rs_gt = np.stack(Rs_gt, axis=0)
    ts_gt = np.stack(ts_gt, axis=0)

    obs_img, obs_pt, obs_xy = [], [], []
    for i in range(N_cam):
        xc = (Rs_gt[i] @ pts_gt.T).T + ts_gt[i]
        uv = (K @ xc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        for p in range(N_pt):
            obs_img.append(i)
            obs_pt.append(p)
            obs_xy.append(uv[p])
    obs_img_arr = np.array(obs_img, dtype=np.int32)
    obs_pt_arr = np.array(obs_pt, dtype=np.int32)
    obs_xy_arr = np.array(obs_xy, dtype=np.float64)
    pts_init = pts_gt + rng.normal(0.0, 0.08, size=pts_gt.shape)
    fixed = np.array([True, False, False, False], dtype=bool)
    img_cam_idx = np.zeros(N_cam, dtype=np.int32)

    for cfg in (
        BAConfig(max_iterations=15, dense_schur_max_cams=0, refine_focal_length=False, refine_extra_params=False),
        BAConfig(
            max_iterations=15,
            matrix_free_jvp=True,
            matrix_free_min_obs=1,
            refine_focal_length=False,
            refine_extra_params=False,
        ),
    ):
        res = run_bundle_adjustment(
            Rs_gt.copy(),
            ts_gt.copy(),
            pts_init.copy(),
            [cam],
            img_cam_idx,
            obs_img_arr,
            obs_pt_arr,
            obs_xy_arr,
            fixed_img_mask=fixed,
            config=cfg,
        )
        assert np.all(np.isfinite(res.pts3d))
        assert res.final_rmse < res.initial_rmse * 0.25


def test_global_sfm_triplet_stats_large_graph_nonzero_err():
    # Build > 4000 edges (95-node complete graph has 4465 edges) with slight rotation noise
    n_nodes = 95
    theta = np.deg2rad(2.0)
    R_noise = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    eye = np.eye(3, dtype=np.float64)
    edges = {}
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            edges[(i, j)] = R_noise if (i + j) % 3 == 0 else eye
    assert len(edges) > 4000
    stats = _compute_triplet_stats(edges, max_triplet_err_deg=8.0)
    errs = [v[2] for v in stats.values() if v[1] > 0]
    assert len(errs) == len(edges)
    assert np.mean(errs) > 0.1


def test_global_sfm_planar_edge_r_none_guard():
    from pallax.solvers.global_sfm import GlobalSfMMapper

    cam = Camera.from_default(1, 64, 64)
    metas = {i: ImageMeta(i, f"img_{i}.png", 1) for i in (1, 2, 3)}
    kpts = np.zeros((20, 4), dtype=np.float32)
    descs = np.zeros((20, 128), dtype=np.float32)
    feats = {i: ImageFeatures(kpts, descs, np.ones(20, dtype=np.float32), 64, 64) for i in (1, 2, 3)}
    inliers = np.column_stack([np.arange(20), np.arange(20)]).astype(np.int32)
    tvg_none = TwoViewGeometry(
        config_type="PLANAR",
        E=None,
        F=None,
        H=None,
        R=None,
        t=None,
        inlier_matches=inliers,
        inlier_mask=np.ones(20, dtype=bool),
        num_inliers=20,
        homography_inliers=20,
        median_tri_angle_deg=0.0,
    )
    mapper = GlobalSfMMapper({1: cam}, metas, feats, {(1, 2): tvg_none})
    rot_edges, pos_edges, _rw, _pw, n_added = mapper._integrate_planar_edges({})
    assert n_added == 0 and rot_edges == {} and pos_edges == {}


def test_dense_heterogeneous_valid_bounds():
    H_pad, W_pad = 12, 16
    img_flat = jnp.ones((H_pad * W_pad,), dtype=jnp.float32)
    # Sample inside valid region (6x8) vs inside padded border (y=9, x=12)
    xs = jnp.asarray([3.0, 12.0], dtype=jnp.float32)
    ys = jnp.asarray([3.0, 9.0], dtype=jnp.float32)
    _val, inb = _bilinear_sample_flat(
        img_flat, H_pad, W_pad, xs, ys, valid_h=jnp.float32(6.0), valid_w=jnp.float32(8.0)
    )
    assert bool(inb[0]) is True
    assert bool(inb[1]) is False

    sd = jnp.ones((1, H_pad, W_pad), dtype=jnp.float32)
    sc = jnp.zeros((1, H_pad, W_pad), dtype=jnp.float32)
    sn = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), (1, H_pad, W_pad, 3))
    _d, _c, _n, inb_f = _bilinear_sample_multi_2d(
        sd,
        sc,
        sn,
        xs,
        ys,
        bank_idx=jnp.zeros((2,), dtype=jnp.int32),
        valid_h=jnp.array([6.0, 6.0], dtype=jnp.float32),
        valid_w=jnp.array([8.0, 8.0], dtype=jnp.float32),
    )
    assert bool(inb_f[0]) is True
    assert bool(inb_f[1]) is False


# ---------------------------------------------------------------------------
# Step 5: CLI, Config, API, Pipeline, IO & Data
# ---------------------------------------------------------------------------


def test_cli_no_jax_commands_do_not_import_jax(tmp_path: Path):
    out_json = tmp_path / "cfg.json"
    for argv in (["version"], ["help"], ["export-config", "--output", str(out_json)]):
        code = (
            "import sys; from pallax.cli import main; "
            f"rc = main({argv!r}); "
            "assert rc == 0; "
            "assert 'jax' not in sys.modules, 'jax was unexpectedly imported'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"argv={argv} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert out_json.is_file()


def test_config_validation_and_hierarchical_from_dict():
    with pytest.raises(ValueError, match="None"):
        PipelineConfig.from_dict({"sift": None})
    with pytest.raises(ValueError, match="mapping"):
        PipelineConfig.from_dict({"sift": "bad"})
    with pytest.raises(ValueError, match="preset"):
        load_config(SiftConfig, preset="white_wall")
    with pytest.raises(ValueError):
        apply_overrides(SiftConfig(), ["num_octaves=3.5"])
    with pytest.raises(ValueError, match="integer"):
        apply_overrides(SiftConfig(), [("num_octaves", 3.5)])
    with pytest.raises(ValueError, match="Expected 3 elements"):
        apply_overrides(GlobalSfMConfig(), ["gravity_world=0,1"])
    with pytest.raises(ValueError, match="min bounds"):
        FusionConfig(bounding_box=(1.0, 0.0, 0.0, 0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="nonzero"):
        GlobalSfMConfig(gravity_world=(0.0, 0.0, 0.0))

    hcfg = HierarchicalSfMConfig.from_dict(
        {"sfm_config": {"random_seed": 77, "global_ba": {"backend": "caspar"}}}
    )
    assert hcfg.global_config is not None
    assert hcfg.global_config.random_seed == 77
    assert hcfg.global_config.ba_round1 is not None
    assert hcfg.global_config.ba_round1.backend == "caspar"
    assert hcfg.merge_ba_config is not None
    assert hcfg.merge_ba_config.backend == "caspar"


def test_api_sift_max_image_size_ba_error_and_validations(tmp_path: Path):
    # SIFT in api.extract_features downscales internally while keeping original image dimensions
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)
    feats = api.extract_features([img], backend="sift", config=SiftConfig(max_image_size=120, max_num_features=200))
    assert feats[1].width == 400 and feats[1].height == 300
    if feats[1].keypoints.shape[0] > 0:
        assert float(feats[1].keypoints[:, 0].max()) <= 400.0
        assert float(feats[1].keypoints[:, 1].max()) <= 300.0

    # api.bundle_adjust updates Point3D.error after refinement
    cam = Camera.from_default(1, 320, 240, model="PINHOLE", focal_factor=1.0)
    K = cam.K_matrix()
    pts_gt = rng.uniform([-1.0, -0.8, 4.0], [1.0, 0.8, 6.0], size=(12, 3))
    Rs = [np.eye(3), np.array([[np.cos(0.2), 0.0, np.sin(0.2)], [0.0, 1.0, 0.0], [-np.sin(0.2), 0.0, np.cos(0.2)]])]
    ts = [np.zeros(3), -Rs[1] @ np.array([1.2, 0.0, 0.0])]
    imgs = {}
    for idx in range(2):
        xc = (Rs[idx] @ pts_gt.T).T + ts[idx]
        uv = (K @ xc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        imgs[idx + 1] = RegisteredImage(
            image_id=idx + 1,
            name=f"img_{idx + 1}.png",
            camera_id=1,
            qvec=rotmat_to_qvec_np(Rs[idx]),
            tvec=ts[idx],
            xys=uv,
            point3D_ids=np.arange(1, 13, dtype=np.int64),
        )
    pts3d = {
        k + 1: Point3D(
            point3D_id=k + 1,
            xyz=pts_gt[k] + rng.normal(0.0, 0.05, 3),
            rgb=np.array([128, 128, 128], dtype=np.uint8),
            error=999.0,  # stale pre-BA sentinel
            image_ids=np.array([1, 2], dtype=np.int32),
            point2D_idxs=np.array([k, k], dtype=np.int32),
        )
        for k in range(12)
    }
    rec = Reconstruction(cameras={1: cam}, images=imgs, points3D=pts3d)
    refined, _res = api.bundle_adjust(
        rec,
        config=BAConfig(max_iterations=15, refine_focal_length=False, refine_extra_params=False),
        fixed_image_ids=[1, 2],
    )
    assert refined.mean_reprojection_error() < 0.5

    # Upfront validations in api.reconstruct and pipeline.run_colmap_pipeline
    img_a = np.zeros((64, 64, 3), dtype=np.uint8)
    img_b = np.zeros((64, 80, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="SfM mode"):
        api.reconstruct([img_a, img_a], mapper="unknown")
    with pytest.raises(ValueError, match="meshing method"):
        api.reconstruct([img_a, img_a], mesh_method="marching_cubes")
    with pytest.raises(ValueError, match="identical image resolutions"):
        api.reconstruct(
            [img_a, img_b],
            config=PipelineConfig(sfm=PipelineConfig().sfm.replace(shared_camera=True)),
        )
    bad_lg_dino = PipelineConfig(
        dino=DINOConfig(enabled=True, mode="hybrid"),
        match=MatchConfig(matcher_type="lightglue_sift"),
    )
    with pytest.raises(ValueError, match="dino.mode='retrieval'"):
        api.reconstruct([img_a, img_a], config=bad_lg_dino)
    with pytest.raises(ValueError, match="mapper_type"):
        run_colmap_pipeline(tmp_path, tmp_path / "ws", mapper_type="bogus")
    with pytest.raises(ValueError, match="mesher"):
        run_colmap_pipeline(tmp_path, tmp_path / "ws", mesher="bogus")
    with pytest.raises(ValueError, match="dino.mode='retrieval'"):
        run_colmap_pipeline(tmp_path, tmp_path / "ws", config=bad_lg_dino)


def test_database_4x_gravity_null_blobs_legacy_stats_and_str_rebuild(tmp_path: Path):
    db_path = tmp_path / "db4.db"
    cam = Camera.from_default(1, 64, 64)
    with ColmapDatabase(db_path) as db:
        db.add_camera(cam, camera_id=1)
        db.add_image("a.jpg", 1, image_id=1)
        # Insert gravity-only 4.x pose_prior row (position IS NULL)
        g_vec = np.array([0.0, 1.0, 0.0], dtype="<f8")
        db.conn.execute(
            "INSERT INTO pose_priors(pose_prior_id, corr_data_id, corr_sensor_id, corr_sensor_type, position, position_covariance, gravity, coordinate_system) "
            "VALUES (1, 1, 1, 0, NULL, NULL, ?, 1)",
            (g_vec.tobytes(),),
        )
        # Gravity-only row must NOT appear as NaN in read_pose_priors()
        assert db.read_pose_priors() == {}
        grav = db.read_gravity_priors()
        np.testing.assert_allclose(grav[1], g_vec)

        # Updating position via add_pose_prior must preserve existing gravity
        db.add_pose_prior(PosePrior(1, np.array([1.0, 2.0, 3.0]), coordinate_system=1))
        priors = db.read_pose_priors()
        np.testing.assert_allclose(priors[1].position, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(db.read_gravity_priors()[1], g_vec)

        # NULL data blobs with rows > 0 must decode to empty arrays without crashing
        db.conn.execute("INSERT INTO keypoints(image_id, rows, cols, data) VALUES (1, 5, 6, NULL)")
        db.conn.execute("INSERT INTO descriptors(image_id, type, rows, cols, data) VALUES (1, 0, 5, 128, NULL)")
        assert db.read_keypoints(1).shape == (0, 4)
        assert db.read_descriptors(1).shape == (0, 128)

    # Legacy 3.x database without rigs/pose_priors tables must succeed in stats()
    legacy = tmp_path / "legacy3.db"
    conn = sqlite3.connect(str(legacy))
    conn.executescript(
        "CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY, model INTEGER, width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER);"
        "CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER);"
        "CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
        "CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
        "CREATE TABLE matches(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB);"
        "CREATE TABLE two_view_geometries(pair_id INTEGER PRIMARY KEY, rows INTEGER, cols INTEGER, data BLOB, config INTEGER);"
    )
    conn.close()
    with ColmapDatabase(legacy, read_only=True) as ldb:
        st = ldb.stats()
        assert st["rigs"] == 0 and st["pose_priors"] == 0

    # rebuild_database accepts str path
    str_db = str(tmp_path / "rebuilt.db")
    with rebuild_database(str_db) as rdb:
        rdb.add_camera(cam, camera_id=1)
    assert Path(str_db).is_file()


def test_ply_validation_float_rgb_and_images_binary_nul(tmp_path: Path):
    neg = tmp_path / "neg.ply"
    neg.write_text("ply\nformat ascii 1.0\nelement vertex -1\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
    with pytest.raises(ValueError, match="Negative"):
        read_ply(neg)

    pre = tmp_path / "pre.ply"
    pre.write_text(
        "ply\nformat ascii 1.0\nelement camera 1\nproperty float f\n"
        "element vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n500\n0 0 0\n"
    )
    with pytest.raises(ValueError, match="pre-vertex"):
        read_ply(pre)

    frgb = tmp_path / "float_rgb.ply"
    frgb.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float red\nproperty float green\nproperty float blue\nend_header\n"
        "0 0 0 0.0 0.5 1.0\n1 2 3 1.0 0.0 0.2\n"
    )
    _xyz, _n, rgb = read_ply(frgb)
    assert rgb is not None
    np.testing.assert_array_equal(rgb[0], [0, 128, 255])
    np.testing.assert_array_equal(rgb[1], [255, 0, 51])

    # Unterminated image name in images.bin raises ValueError
    bad_img_bin = tmp_path / "images.bin"
    hdr = struct.pack("<Q", 1) + struct.pack("<I4d3dI", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1) + b"no_nul_here"
    bad_img_bin.write_bytes(hdr)
    with pytest.raises(ValueError, match="Unterminated"):
        read_images_binary(bad_img_bin)


def test_model_tools_synthetic_nan_filter_cam_subdirs_and_split_validation(tmp_path: Path):
    # Synthetic dataset: small resolution + no dangling point3D_ids
    synth_dir = tmp_path / "synth"
    summary = generate_synthetic_dataset(synth_dir, num_images=3, num_points3d=40, width=16, height=16, seed=7)
    assert summary["num_images"] == 3
    from pallax.io.colmap import read_reconstruction

    rec = read_reconstruction(synth_dir / "sparse" / "0", binary=True)
    valid_pids = set(rec.points3D.keys())
    for img in rec.images.values():
        assigned = {int(p) for p in img.point3D_ids if p >= 0}
        assert assigned.issubset(valid_pids)

    # filter_reconstruction_images prunes NaN focal length cameras
    bad_cam = Camera(2, "SIMPLE_RADIAL", 64, 64, np.array([np.nan, 32.0, 32.0, 0.0]))
    good_cam = Camera.from_default(1, 64, 64)
    rec_nan = Reconstruction(
        cameras={1: good_cam, 2: bad_cam},
        images={
            1: RegisteredImage(1, "cam0/0001.jpg", 1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros((15, 2)), np.ones(15, dtype=np.int64)),
            2: RegisteredImage(2, "cam1/0001.jpg", 2, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros((15, 2)), np.ones(15, dtype=np.int64)),
        },
        points3D={},
    )
    filtered = filter_reconstruction_images(rec_nan, min_num_observations=1)
    assert 1 in filtered.images and 2 not in filtered.images

    # export_cam_files preserves nested subdirectories without collision
    cam_out = tmp_path / "cams"
    export_cam_files(rec_nan, cam_out)
    assert (cam_out / "cam0" / "0001.cam").is_file()
    assert (cam_out / "cam1" / "0001.cam").is_file()

    # split_reconstruction input validation
    with pytest.raises(ValueError, match="split_type"):
        split_reconstruction(rec, split_type="invalid")
    with pytest.raises(ValueError, match="empty"):
        split_reconstruction(rec, split_type="tiles", split_params=())
    with pytest.raises(ValueError, match=">= 1"):
        split_reconstruction(rec, split_type="parts", split_params=(0,))


def test_dataloader_pillow_exif_orientation_validation_and_exif_fixes(tmp_path: Path):
    # Create a 40x20 JPEG with EXIF Orientation=6 (90° CW -> displayed as 20x40)
    jpg_path = tmp_path / "rot.jpg"
    im = Image.new("RGB", (40, 20), color=(200, 100, 50))
    exif = im.getexif()
    exif[274] = 6
    im.save(jpg_path, format="JPEG", exif=exif)

    _, rgb_ign, ow_ign, oh_ign, _, _ = decode_image_opencv(
        jpg_path, max_image_size=0, ignore_exif_orientation=True, use_opencv=False
    )
    assert (ow_ign, oh_ign) == (40, 20) and rgb_ign.shape[:2] == (20, 40)

    _, rgb_rot, ow_rot, oh_rot, _, _ = decode_image_opencv(
        jpg_path, max_image_size=0, ignore_exif_orientation=False, use_opencv=False
    )
    assert (ow_rot, oh_rot) == (20, 40) and rgb_rot.shape[:2] == (40, 20)

    mask_rot = decode_mask_opencv(jpg_path, use_opencv=False, ignore_exif_orientation=False)
    assert mask_rot.shape == (40, 20)

    # DataLoaderConfig validation
    with pytest.raises(ValueError, match="backend"):
        list(iter_feature_images([], config=DataLoaderConfig(backend="unknown")))
    with pytest.raises(ValueError, match="image_decoder"):
        list(iter_feature_images([], config=DataLoaderConfig(image_decoder="turbo")))
    with pytest.raises(ValueError, match="shard_count"):
        list(iter_feature_images([], config=DataLoaderConfig(shard_count=0)))

    # EXIF sensor width longest-key match (Nikon D7500 APS-C 23.5mm must not be shadowed by D750 35.9mm)
    assert lookup_sensor_width_mm("NIKON CORPORATION", "NIKON D7500") == 23.5
    assert lookup_sensor_width_mm("NIKON CORPORATION", "NIKON D750") == 35.9

    # EXIF bytes hemisphere ref + GPS bounds & NaN altitude safety
    assert _dms_to_deg(((30, 1), (0, 1), (0, 1)), b"S\x00") == -30.0
    meta_ok = _populate_exif_metadata(
        ExifMetadata(),
        {},
        {1: b"S", 2: ((33, 1), (51, 1), (0, 1)), 3: b"W", 4: ((151, 1), (12, 1), (0, 1)), 6: float("nan")},
        100,
        100,
    )
    assert meta_ok.gps_lat_lon_alt is not None
    assert meta_ok.gps_lat_lon_alt[0] < 0 and meta_ok.gps_lat_lon_alt[1] < 0 and meta_ok.gps_lat_lon_alt[2] == 0.0

    meta_oob = _populate_exif_metadata(
        ExifMetadata(),
        {},
        {1: "N", 2: ((120, 1), (0, 1), (0, 1)), 3: "E", 4: ((10, 1), (0, 1), (0, 1))},
        100,
        100,
    )
    assert meta_oob.gps_lat_lon_alt is None

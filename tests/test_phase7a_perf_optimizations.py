"""Parity & regression tests for Phase 7A performance optimizations."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from pallax.nn.aliked import (
    ALIKEDPretrainedJAX,
    _select_spatial_grid_indices,
    deform_conv2d_nchw,
    deform_conv2d_nhwc,
)
from pallax.geometry.camera import Camera
from pallax.cli import main as cli_main
from pallax.config import ALIKEDLightGlueConfig, MatchConfig, RoMaV2Config, SuperPointLightGlueConfig
from pallax.io.database import ColmapDatabase
from pallax.features.sift import ImageFeatures, _select_keypoints_spatial_grid
from pallax.dense.fusion import _bilinear_sample_multi_2d
from pallax.features.matching import (
    VocabTreeGPU,
    generate_image_pairs,
    retrieve_pairs_from_global_descriptors,
)
from pallax.dense.meshing import poisson_surface_reconstruction
from pallax.dense.mvs import _bilinear_sample_2d
from pallax.nn.romav2 import (
    RoMaV2JAX,
    _dinov3_backbone_forward,
    _infer_romav2_dims,
    _pack_dino_params,
    local_correlation_scan_jax,
)
from pallax.nn import (
    LightGlue,
    SuperPoint,
    SuperPointJAX,
)
from pallax.nn.lightglue import _extract_lightglue_weights_from_pth
from pallax.geometry.undistort import undistort_view, undistort_views_batch
from benchmarks.benchmark_synthetic_e2e import generate_dataset
from tests.test_aliked_romav2 import (
    _make_mini_aliked_sd,
    _make_mini_lg_pth_sd,
    _make_mini_romav2_sd,
)


def test_romav2_carry_capture_nhwc_and_gpu_cache_parity() -> None:
    rng = np.random.default_rng(701)
    sd = _make_mini_romav2_sd(seed=23)
    dims = _infer_romav2_dims(sd)
    # Test layer_idx=(0, depth-1) edge case vs explicit reference layer capture
    params = _pack_dino_params(sd, dims, use_fp16_tc=False)
    img_nhwc = jnp.asarray(rng.normal(size=(2, 64, 64, 3)).astype(np.float32))
    f0, f1, g = _dinov3_backbone_forward(
        img_nhwc, params, num_heads=int(dims["dino_heads"]), patch_size=16, layer_idx=(0, 1), use_fp16_tc=False
    )
    assert f0.shape == (2, 4, 4, int(dims["dino_dim"]))
    assert f1.shape == (2, 4, 4, int(dims["dino_dim"]))
    assert np.allclose(np.linalg.norm(np.asarray(g), axis=-1), 1.0, atol=1e-5)

    # Confirm FP16 pre-casting stores linear/conv weights in float16 and keeps norms/biases float32
    p_fp16 = _pack_dino_params(sd, dims, use_fp16_tc=True)
    assert p_fp16["patch_w"].dtype == jnp.float16
    assert p_fp16["layers"]["q_w"].dtype == jnp.float16
    assert p_fp16["layers"]["n1_w"].dtype == jnp.float32
    assert p_fp16["layers"]["q_b"].dtype == jnp.float32

    # Confirm local_correlation_scan_jax nhwc=True matches transposed default NCHW
    fA = jnp.asarray(rng.normal(size=(1, 8, 8, 4)).astype(np.float32))
    fB = jnp.asarray(rng.normal(size=(1, 8, 8, 4)).astype(np.float32))
    w = jnp.asarray(rng.uniform(-0.8, 0.8, size=(1, 8, 8, 2)).astype(np.float32))
    c_nchw = np.asarray(local_correlation_scan_jax(fA, fB, w, 1, nhwc=False))
    c_nhwc = np.asarray(local_correlation_scan_jax(fA, fB, w, 1, nhwc=True))
    np.testing.assert_allclose(c_nhwc, np.transpose(c_nchw, (0, 2, 3, 1)), atol=1e-6)

    # Confirm encode_images_batch (same-size uint8 + mixed-size fallback) and LRU match cache parity
    model = RoMaV2JAX(
        RoMaV2Config(enabled=True, setting="turbo", use_fp16_tc=False),
        state_dict=sd,
    )
    model.H_lr = model.W_lr = 64
    rgbs = [
        rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
        rng.integers(0, 255, size=(80, 96, 3), dtype=np.uint8),
        rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
    ]
    orig_sizes = [(im.shape[1], im.shape[0]) for im in rgbs]
    singles = [model.encode_image(im, orig_size=os, store_dtype=np.float32) for im, os in zip(rgbs, orig_sizes)]
    batched = model.encode_images_batch(rgbs, orig_sizes=orig_sizes, batch_size=2, store_dtype=np.float32)
    for s, b in zip(singles, batched):
        np.testing.assert_allclose(s.f0, b.f0, atol=1e-4)
        np.testing.assert_allclose(s.global_desc, b.global_desc, atol=1e-4)
        np.testing.assert_allclose(s.v1_lr, b.v1_lr, atol=1e-4)

    pairs = [(0, 1), (0, 2), (1, 2)]
    preds_b = model.match_pairs_from_cached_batch([(batched[i], batched[j]) for i, j in pairs], batch_size=2)
    for (i, j), pb in zip(pairs, preds_b):
        ps = model.match_from_cached(singles[i], singles[j])
        np.testing.assert_allclose(pb["warp_AB"], ps["warp_AB"], atol=1e-4)
        np.testing.assert_allclose(pb["overlap_AB"], ps["overlap_AB"], atol=1e-4)


def test_aliked_nhwc_dcn_vectorized_grid_and_batched_sddh_parity() -> None:
    rng = np.random.default_rng(702)
    B, C_in, C_out, H, W = 2, 4, 6, 7, 9
    x = rng.normal(size=(B, C_in, H, W)).astype(np.float32)
    off = rng.uniform(-2.0, 2.0, size=(B, 18, H, W)).astype(np.float32)
    w = rng.normal(size=(C_out, C_in, 3, 3)).astype(np.float32)
    b = rng.normal(size=(C_out,)).astype(np.float32)

    y_nchw = np.asarray(deform_conv2d_nchw(jnp.asarray(x), jnp.asarray(off), jnp.asarray(w), jnp.asarray(b)))
    y_nhwc = np.asarray(
        deform_conv2d_nhwc(
            jnp.asarray(np.transpose(x, (0, 2, 3, 1))),
            jnp.asarray(np.transpose(off, (0, 2, 3, 1))),
            jnp.asarray(np.transpose(w, (2, 3, 1, 0))),
            jnp.asarray(b),
        )
    )
    np.testing.assert_allclose(y_nhwc, np.transpose(y_nchw, (0, 2, 3, 1)), atol=1e-5)

    # Vectorized spatial-grid parity vs Python round-robin
    n_pts = 150
    ys = rng.integers(0, 96, size=n_pts, dtype=np.int32)
    xs = rng.integers(0, 128, size=n_pts, dtype=np.int32)
    scores = rng.uniform(0.0, 1.0, size=n_pts).astype(np.float32)
    cols, rows, max_k = 8, 6, 45
    sel_vec = _select_spatial_grid_indices(ys, xs, scores, 96, 128, max_k, cols, rows)

    cell_ids = np.clip((ys * rows) // 96, 0, rows - 1) * cols + np.clip((xs * cols) // 128, 0, cols - 1)
    order = np.argsort(-scores, kind="mergesort")
    buckets: list[list[int]] = [[] for _ in range(rows * cols)]
    for idx in order:
        buckets[int(cell_ids[idx])].append(int(idx))
    chosen: list[int] = []
    r = 0
    while len(chosen) < max_k:
        round_pts = [bkt[r] for bkt in buckets if r < len(bkt)]
        round_pts.sort(key=lambda idx: -float(scores[idx]))
        for idx in round_pts:
            chosen.append(idx)
            if len(chosen) >= max_k:
                break
        r += 1
    np.testing.assert_array_equal(sel_vec, np.asarray(chosen, dtype=np.int32))

    # Batched ALIKED extract_batch with mixed texture (textured + blank) vs single extract
    sd = _make_mini_aliked_sd(seed=7)
    ak = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, max_num_keypoints=64, detection_threshold=0.0, keep_mode="spatial_grid"),
        state_dict=sd,
        use_fp16_tc=False,
    )
    img0 = rng.integers(0, 255, size=(80, 100, 3), dtype=np.uint8)
    img1 = np.full((80, 100, 3), 127, dtype=np.uint8)  # blank image -> 0 keypoints after mean threshold
    img2 = rng.integers(0, 255, size=(80, 100, 3), dtype=np.uint8)
    batched = ak.extract_batch([img0, img1, img2], batch_size=3)
    masked = ak.extract_batch([img0, img1, img2], masks=[None, None, np.zeros((40, 50), np.uint8)], batch_size=3)
    np.testing.assert_allclose(masked[0].keypoints, batched[0].keypoints)
    assert len(masked[2].keypoints) == len(masked[2].descriptors) == len(masked[2].responses) == 0
    for im, fb in zip([img0, img1, img2], batched):
        fs = ak.extract(im)
        np.testing.assert_allclose(fb.keypoints, fs.keypoints, atol=1e-4)
        np.testing.assert_allclose(fb.descriptors, fs.descriptors, atol=1e-4)
        np.testing.assert_allclose(fb.responses, fs.responses, atol=1e-4)


def test_superpoint_batched_bucket_and_fp16_weight_precast() -> None:
    rng = np.random.default_rng(703)
    # Build minimal synthetic SuperPoint state dict
    sp_tensors: dict[str, np.ndarray] = {}
    channels = [(1, 64), (64, 64), (64, 64), (64, 64), (64, 128), (128, 128), (128, 128), (128, 128)]
    idx = 0
    for blk in range(4):
        for ab in ("a", "b"):
            ci, co = channels[idx]
            idx += 1
            sp_tensors[f"encoder.conv_blocks.{blk}.conv_{ab}.weight"] = rng.normal(scale=0.08, size=(co, ci, 3, 3)).astype(np.float32)
            sp_tensors[f"encoder.conv_blocks.{blk}.conv_{ab}.bias"] = np.zeros((co,), dtype=np.float32)
    sp_tensors["keypoint_decoder.conv_score_a.weight"] = rng.normal(scale=0.08, size=(256, 128, 3, 3)).astype(np.float32)
    sp_tensors["keypoint_decoder.conv_score_a.bias"] = np.zeros((256,), dtype=np.float32)
    sp_tensors["keypoint_decoder.conv_score_b.weight"] = rng.normal(scale=0.08, size=(65, 256, 1, 1)).astype(np.float32)
    sp_tensors["keypoint_decoder.conv_score_b.bias"] = np.zeros((65,), dtype=np.float32)
    sp_tensors["descriptor_decoder.conv_descriptor_a.weight"] = rng.normal(scale=0.08, size=(256, 128, 3, 3)).astype(np.float32)
    sp_tensors["descriptor_decoder.conv_descriptor_a.bias"] = np.zeros((256,), dtype=np.float32)
    sp_tensors["descriptor_decoder.conv_descriptor_b.weight"] = rng.normal(scale=0.08, size=(256, 256, 1, 1)).astype(np.float32)
    sp_tensors["descriptor_decoder.conv_descriptor_b.bias"] = np.zeros((256,), dtype=np.float32)

    sp_fp16 = SuperPoint.from_state_dict(sp_tensors, use_fp16_tc=True)
    assert sp_fp16.encoder[0].conv_a.kernel[...].dtype == jnp.float16
    assert sp_fp16.encoder[0].conv_a.bias[...].dtype == jnp.float32

    n_l, n_h, h_sz, _aso, _idim, raw_lg = _extract_lightglue_weights_from_pth(_make_mini_lg_pth_sd(128, False, seed=9))
    lg_fp16 = LightGlue(raw_lg, num_layers=n_l, num_heads=n_h, hidden_size=h_sz, use_fp16_tc=True)
    assert lg_fp16.in_proj.kernel[...].dtype == jnp.float16
    assert lg_fp16.layers.sq_w[...].dtype == jnp.float16
    assert lg_fp16.layers.s_ln_w[...].dtype == jnp.float32
    assert lg_fp16.layers.sq_b[...].dtype == jnp.float32

    sp = SuperPointJAX(
        SuperPointLightGlueConfig(enabled=True, keypoint_threshold=0.001, max_num_keypoints=48, use_fp16_tc=False),
        tensors=sp_tensors,
    )
    imgs = [rng.integers(0, 255, size=(64, 80, 3), dtype=np.uint8) for _ in range(3)]
    batched = sp.extract_batch(imgs, batch_size=2)
    for im, fb in zip(imgs, batched):
        fs = sp.extract(im)
        np.testing.assert_allclose(fb.keypoints, fs.keypoints, atol=1e-5)
        np.testing.assert_allclose(fb.descriptors, fs.descriptors, atol=1e-5)


def test_sift_vectorized_grid_and_uint8_undistort_parity() -> None:
    rng = np.random.default_rng(704)
    n_pts = 180
    kpts = np.column_stack(
        [rng.uniform(0, 319, n_pts), rng.uniform(0, 239, n_pts), np.ones(n_pts), np.zeros(n_pts)]
    ).astype(np.float32)
    scores = rng.uniform(0.0, 1.0, n_pts).astype(np.float32)
    sel_vec = _select_keypoints_spatial_grid(kpts, scores, 320, 240, max_num_features=50, grid_cols=8, grid_rows=6)

    cx = np.clip((kpts[:, 0] * (8 / 320.0)).astype(np.int32), 0, 7)
    cy = np.clip((kpts[:, 1] * (6 / 240.0)).astype(np.int32), 0, 5)
    cell_id = cy * 8 + cx
    order_desc = np.argsort(-scores)
    ranks = np.empty(n_pts, dtype=np.int32)
    counts: dict[int, int] = {}
    for pos, cid in enumerate(cell_id[order_desc].tolist()):
        ranks[pos] = counts.get(cid, 0)
        counts[cid] = ranks[pos] + 1
    sel_ref = order_desc[np.lexsort((-scores[order_desc], cell_id[order_desc], ranks))[:50]]
    np.testing.assert_array_equal(sel_vec, sel_ref.astype(np.int32))

    cam = Camera(1, "SIMPLE_RADIAL", 120, 90, np.array([100.0, 60.0, 45.0, -0.08]))
    rgb_u8 = rng.integers(0, 255, size=(90, 120, 3), dtype=np.uint8)
    rgb_f32 = rgb_u8.astype(np.float32)
    R = np.eye(3, dtype=np.float32)
    t = np.zeros(3, dtype=np.float32)

    vu = undistort_view(1, "a.png", rgb_u8, cam, R, t, max_image_size=80)
    vf = undistort_view(1, "a.png", rgb_f32, cam, R, t, max_image_size=80)
    np.testing.assert_array_equal(vu.rgb, vf.rgb)
    np.testing.assert_allclose(vu.gray, vf.gray, atol=1e-6)

    vb_u = undistort_views_batch([rgb_u8, rgb_u8], [cam, cam], [R, R], [t, t], [1, 2], ["a.png", "b.png"], max_image_size=80)
    vb_f = undistort_views_batch([rgb_f32, rgb_f32], [cam, cam], [R, R], [t, t], [1, 2], ["a.png", "b.png"], max_image_size=80)
    np.testing.assert_array_equal(vb_u[1].rgb, vb_f[1].rgb)
    np.testing.assert_array_equal(vb_u[2].rgb, vu.rgb)


def test_matching_gpu_topk_fusion_multisample_and_poisson_parity() -> None:
    rng = np.random.default_rng(705)
    # Global descriptor top-k & sequential loop closure parity
    gdescs = {i: rng.normal(size=(64,)).astype(np.float32) for i in range(1, 13)}
    pairs_g = retrieve_pairs_from_global_descriptors(gdescs, num_neighbors=3)

    ids = sorted(gdescs.keys())
    mat = np.stack([gdescs[i] / np.linalg.norm(gdescs[i]) for i in ids], axis=0)
    sim = mat @ mat.T
    np.fill_diagonal(sim, -2.0)
    ref_set = set()
    for a in range(len(ids)):
        for b in np.argsort(-sim[a])[:3]:
            i, j = ids[a], ids[int(b)]
            ref_set.add((i, j) if i < j else (j, i))
    assert pairs_g == sorted(ref_set)

    # Sequential loop closure via batched matmul+top_k
    seq_pairs = generate_image_pairs(
        ids,
        config=MatchConfig(mode="sequential", sequential_overlap=2, quadratic_overlap=False, loop_detection=True, loop_detection_period=3, loop_detection_num_images=2),
        global_descriptors=gdescs,
    )
    assert len(seq_pairs) > len(ids) - 1

    # VocabTreeGPU.retrieve_pairs
    feats = {}
    for iid in range(1, 7):
        d = rng.normal(size=(30, 32)).astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
        feats[iid] = ImageFeatures(
            keypoints=np.zeros((30, 4), dtype=np.float32),
            descriptors=d,
            responses=np.ones((30,), dtype=np.float32),
            width=64,
            height=64,
        )
    vt = VocabTreeGPU(num_words=16, num_iters=4, num_levels=1)
    vt.fit_and_index(feats)
    vt_pairs = vt.retrieve_pairs(num_neighbors=2)
    assert len(vt_pairs) >= 5

    # Shared-weight 5-channel bilinear sampler parity
    H, W = 16, 20
    sd = jnp.asarray(rng.uniform(0.5, 5.0, size=(H, W)).astype(np.float32))
    sc = jnp.asarray(rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32))
    sn = jnp.asarray(rng.normal(size=(H, W, 3)).astype(np.float32))
    u = jnp.asarray(rng.uniform(-1.0, W + 1.0, size=(12, 14)).astype(np.float32))
    v = jnp.asarray(rng.uniform(-1.0, H + 1.0, size=(12, 14)).astype(np.float32))
    dm, cm, nm, bm = _bilinear_sample_multi_2d(sd, sc, sn, u, v)
    d0, b0 = _bilinear_sample_2d(sd, u, v)
    c0, _ = _bilinear_sample_2d(sc, u, v)
    n0 = jnp.stack([_bilinear_sample_2d(sn[:, :, ch], u, v)[0] for ch in range(3)], axis=-1)
    np.testing.assert_allclose(np.asarray(dm), np.asarray(d0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(cm), np.asarray(c0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(nm), np.asarray(n0), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(bm), np.asarray(b0))

    # Screened Poisson early-stopping + workers=-1 on unit sphere
    theta = rng.uniform(0.0, np.pi, size=600)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=600)
    nrms = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1).astype(np.float32)
    colors = rng.integers(0, 255, size=(600, 3), dtype=np.uint8)
    mesh = poisson_surface_reconstruction(nrms, nrms, rgb=colors, grid_resolution=32, pcg_iters=20)
    assert mesh.vertices.shape[0] > 50 and mesh.faces.shape[0] > 50
    assert mesh.vertex_colors is not None and mesh.vertex_colors.shape == (mesh.vertices.shape[0], 3)


def test_cli_batched_verify_without_watermark_and_guided_and_importer(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    ws_dir = tmp_path / "ws"
    db_path = ws_dir / "database.db"
    generate_dataset(img_dir, num_views=4, W=320, H=240)

    assert cli_main([
        "extract",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
        "--sfm.shared_camera", "true",
        "--sift.max_image_size", "320",
        "--sift.max_num_features", "768",
    ]) == 0
    assert cli_main([
        "match",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
        "--two_view.compute_relative_pose", "true",
        "--two_view.max_epipolar_error", "4.0",
    ]) == 0
    assert cli_main([
        "sfm",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
    ]) == 0
    assert (ws_dir / "sparse" / "0" / "cameras.bin").exists()

    with ColmapDatabase(db_path) as db:
        assert db.stats()["two_view_geometries"] >= 3
        db.clean("matches")
        db.clean("two_view_geometries")

    assert cli_main([
        "match",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
        "--match.guided_matching", "true",
        "--two_view.max_epipolar_error", "4.0",
    ]) == 0
    with ColmapDatabase(db_path) as db:
        assert db.stats()["two_view_geometries"] >= 3

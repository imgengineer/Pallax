"""Tests verifying Phase 6 performance optimizations keep exact parity."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pallax.cli import main as cli_main
from pallax.config import RoMaV2Config
from pallax.io.database import ColmapDatabase
from pallax.features import ImageFeatures
from pallax.nn.romav2 import RoMaV2JAX, sample_stratified_correspondences
from pallax.kernels.runtime import fused_dot_product_attention
from pallax.nn import PretrainedLightGlueJAX
from benchmarks.benchmark_synthetic_e2e import generate_dataset
from tests.test_aliked_romav2 import _make_mini_lg_pth_sd, _make_mini_romav2_sd


def test_fused_dot_product_attention_parity() -> None:
    rng = np.random.default_rng(101)
    q = jnp.asarray(rng.normal(size=(2, 24, 4, 32)).astype(np.float32))
    k = jnp.asarray(rng.normal(size=(2, 20, 4, 32)).astype(np.float32))
    v = jnp.asarray(rng.normal(size=(2, 20, 4, 32)).astype(np.float32))

    # Unmasked FP32 parity
    out_fused = np.asarray(fused_dot_product_attention(q, k, v, use_fp16=False))
    qt, kt, vt = jnp.transpose(q, (0, 2, 1, 3)), jnp.transpose(k, (0, 2, 1, 3)), jnp.transpose(v, (0, 2, 1, 3))
    hi = jax.lax.Precision.HIGHEST
    logits = jnp.matmul(qt, jnp.swapaxes(kt, -1, -2), precision=hi) * jnp.float32(1.0 / np.sqrt(32.0))
    out_ref = np.asarray(
        jnp.transpose(jnp.matmul(jax.nn.softmax(logits, axis=-1), vt, precision=hi), (0, 2, 1, 3))
    )
    assert np.max(np.abs(out_fused - out_ref)) < 1e-5

    # Masked FP32 parity (boolean key-padding mask)
    mask_np = np.zeros((2, 1, 1, 20), dtype=bool)
    mask_np[0, 0, 0, :15] = True
    mask_np[1, 0, 0, :11] = True
    mask_j = jnp.asarray(mask_np)
    out_fused_m = np.asarray(fused_dot_product_attention(q, k, v, mask=mask_j, use_fp16=False))
    bias = jnp.where(mask_j, jnp.float32(0.0), jnp.float32(-1e9))
    out_ref_m = np.asarray(
        jnp.transpose(jnp.matmul(jax.nn.softmax(logits + bias, axis=-1), vt, precision=hi), (0, 2, 1, 3))
    )
    assert np.max(np.abs(out_fused_m - out_ref_m)) < 1e-5


def test_lightglue_batched_match_pairs_exact_parity() -> None:
    rng = np.random.default_rng(202)
    lg = PretrainedLightGlueJAX(
        features="aliked",
        tensors=_make_mini_lg_pth_sd(128, False, seed=5),
        use_fp16_tc=False,
        filter_threshold=0.0,
    )
    feats = {}
    for iid, n_kp in ((1, 20), (2, 24), (3, 18), (4, 22)):
        d = rng.normal(size=(n_kp, 128)).astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
        feats[iid] = ImageFeatures(
            keypoints=np.column_stack(
                [rng.uniform(0, 120, n_kp), rng.uniform(0, 90, n_kp), np.ones(n_kp), np.zeros(n_kp)]
            ).astype(np.float32),
            descriptors=d,
            responses=np.ones((n_kp,), dtype=np.float32),
            width=128,
            height=96,
        )
    pairs = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 4)]  # 5 pairs with batch_size=3 exercises tail padding
    batched = lg.match_pairs_gpu(feats, pairs, min_num_matches=1, filter_threshold=0.0, batch_size=3)
    for i, j in pairs:
        single = lg.match(feats[i], feats[j], filter_threshold=0.0)
        if single.shape[0] >= 1:
            assert (i, j) in batched
            np.testing.assert_array_equal(batched[(i, j)], single)
        else:
            assert (i, j) not in batched


def test_romav2_batched_encode_and_match_parity() -> None:
    rng = np.random.default_rng(303)
    model = RoMaV2JAX(
        RoMaV2Config(enabled=True, setting="turbo", use_fp16_tc=False),
        state_dict=_make_mini_romav2_sd(seed=17),
    )
    model.H_lr = model.W_lr = 64
    rgbs = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(3)]
    orig_sizes = [(64, 64)] * 3

    singles = [model.encode_image(rgb, orig_size=osize, store_dtype=np.float32) for rgb, osize in zip(rgbs, orig_sizes)]
    batched = model.encode_images_batch(rgbs, orig_sizes=orig_sizes, batch_size=2, store_dtype=np.float32)
    assert len(batched) == 3
    for s, b in zip(singles, batched):
        assert np.max(np.abs(s.f0 - b.f0)) < 1e-4
        assert np.max(np.abs(s.global_desc - b.global_desc)) < 1e-4
        assert np.max(np.abs(s.v1_lr - b.v1_lr)) < 1e-4

    pair_idxs = [(0, 1), (0, 2), (1, 2)]  # 3 pairs with batch_size=2 exercises tail padding
    preds_b = model.match_pairs_from_cached_batch(
        [(batched[i], batched[j]) for i, j in pair_idxs], batch_size=2
    )
    assert len(preds_b) == 3
    for (i, j), pb in zip(pair_idxs, preds_b):
        ps = model.match_from_cached(singles[i], singles[j])
        assert np.max(np.abs(pb["warp_AB"] - ps["warp_AB"])) < 1e-4
        assert np.max(np.abs(pb["overlap_AB"] - ps["overlap_AB"])) < 1e-4


def test_vectorized_stratified_sampling_matches_round_robin() -> None:
    rng = np.random.default_rng(404)
    H, W = 32, 40
    cols, rows, max_m = 4, 4, 40
    warp = rng.uniform(-0.9, 0.9, size=(H, W, 2)).astype(np.float32)
    overlap = rng.uniform(0.3, 1.0, size=(H, W)).astype(np.float32)
    # Zero out one pixel band so valid mask is non-trivial
    overlap[5:8, 10:14] = 0.05

    pts_a, pts_b, cfs = sample_stratified_correspondences(
        warp, overlap, (320, 256), (320, 256), cert_threshold=0.25, max_matches=max_m, grid_cols=cols, grid_rows=rows
    )
    assert pts_a.shape == (max_m, 2)
    assert pts_b.shape == (max_m, 2)
    assert cfs.shape == (max_m,)

    # Reference Python round-robin across cells
    margin_x, margin_y = 1.0 / W, 1.0 / H
    valid = (overlap >= 0.25) & (np.abs(warp[..., 0]) <= 1.0 - margin_x) & (np.abs(warp[..., 1]) <= 1.0 - margin_y)
    ys_all, xs_all = np.nonzero(valid)
    confs_all = overlap[ys_all, xs_all].astype(np.float32)
    cell_id = np.clip((ys_all * rows) // H, 0, rows - 1) * cols + np.clip((xs_all * cols) // W, 0, cols - 1)
    order = np.argsort(-confs_all, kind="mergesort")
    buckets: list[list[int]] = [[] for _ in range(rows * cols)]
    for idx in order:
        buckets[int(cell_id[idx])].append(int(idx))
    chosen: list[int] = []
    r = 0
    while len(chosen) < max_m:
        round_pts = [b[r] for b in buckets if r < len(b)]
        round_pts.sort(key=lambda idx: -float(confs_all[idx]))
        for idx in round_pts:
            chosen.append(idx)
            if len(chosen) >= max_m:
                break
        r += 1
    ref_cfs = confs_all[np.asarray(chosen, dtype=np.int32)]
    np.testing.assert_allclose(cfs, ref_cfs, atol=1e-6)


def test_cli_async_sift_and_batched_verification(tmp_path: Path) -> None:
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
        "--two_view.max_epipolar_error", "4.0",
    ]) == 0
    with ColmapDatabase(db_path) as db:
        st_m = db.stats()
        assert st_m["images"] == 4
        assert st_m["matches"] >= 3
        assert st_m["two_view_geometries"] >= 3

    with ColmapDatabase(db_path) as db:
        db.clean("two_view_geometries")
        assert db.stats()["two_view_geometries"] == 0
    assert cli_main([
        "match",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
        "--two_view.max_epipolar_error", "4.0",
    ]) == 0
    with ColmapDatabase(db_path) as db:
        assert db.stats()["two_view_geometries"] >= 3

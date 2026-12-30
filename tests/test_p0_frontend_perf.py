"""Regression tests for P0 frontend performance optimizations."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import jax
import numpy as np
import pytest

from pallax.geometry.camera import Camera
from pallax.config import MatchConfig, SiftConfig, TwoViewConfig
from pallax.io.database import ColmapDatabase
from pallax.features import ImageFeatures, extract_sift_from_gray
from pallax.features.matching import (
    _group_pairs_by_desc_buckets,
    match_descriptors,
    match_image_pairs_gpu,
)
from pallax.solvers.sfm import ImageMeta
from pallax.geometry.two_view import TwoViewGeometry, recover_relative_poses, verify_image_pairs_batch
from pallax.geometry.two_view.verify import _compute_pair_chunk_size


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _make_rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(axis_angle))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = axis_angle / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def test_no_jax_dynamic_slice_before_np_asarray() -> None:
    """Guard against ``np.asarray(jax_arr[:dyn])`` recompilation traps in core modules."""
    root = Path(__file__).resolve().parent.parent / "pallax"
    targets = [
        "features/matching.py",
        "geometry/pnp.py",
        "geometry/triangulation.py",
        "kernels/runtime.py",
        "solvers/global_sfm",
        "features/sift.py",
        "dense/fusion.py",
        "geometry/undistort.py",
        "kernels/distributed.py",
        "solvers/bundle_adjustment",
        "nn/superpoint.py",
        "nn/lightglue.py",
        "nn/aliked.py",
        "nn/romav2",
        "nn/dino.py",
        "nn/ops.py",
    ]
    # Pure-NumPy expressions intentionally allowed inside np.asarray(...)
    allowed_names = {"bbox", "mask_np_all", "vals", "raw", "elems", "props", "hdr", "toks"}
    pat = re.compile(r"(?<!j)np\.(?:asarray|array)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\[[^\]]*:")
    hits: list[str] = []
    for entry in targets:
        target_path = root / entry
        files = sorted(target_path.glob("*.py")) if target_path.is_dir() else [target_path]
        for fpath in files:
            text = fpath.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for m in pat.finditer(line):
                    var = m.group(1)
                    if var not in allowed_names:
                        hits.append(f"{fpath.relative_to(root)}:{lineno}: {line.strip()}")
    assert not hits, "Found dynamic slice before np.asarray:\n" + "\n".join(hits)


def test_group_pairs_by_desc_buckets_merges_sparse_tails() -> None:
    """Sparse description buckets merge upward into dominating larger buckets."""
    # 12 images with ~1000 descs (66 pairs), 1 image with ~1500 descs (12 pairs),
    # 2 images with ~2500 descs (1 pair in (4096,4096), 24 pairs with 1000 -> merged upward).
    counts = dict.fromkeys(range(12), 900)
    counts[12] = 1500
    counts[13] = 2500
    counts[14] = 2500
    ids = sorted(counts.keys())
    pairs = [(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))]
    grouped = _group_pairs_by_desc_buckets(pairs, counts, min_bucket=1024, merge_threshold=32)

    all_out = [p for _k, plist in grouped for p in plist]
    assert sorted(all_out) == sorted(pairs)
    assert len(grouped) <= 4
    # Every pair must still satisfy counts[i] <= B1 and counts[j] <= B2
    for (b1, b2), plist in grouped:
        for i, j in plist:
            assert counts[i] <= b1 and counts[j] <= b2


@pytest.mark.parametrize("cross_check", [True, False])
def test_match_image_pairs_gpu_bucketed_scan_exact_parity(cross_check: bool) -> None:
    """Large-collection bucketed lax.scan matching matches single-pair output bit-for-bit."""
    rng = np.random.default_rng(123)
    counts = [400] * 6 + [1200] * 6 + [2600] * 4  # 16 images -> 120 pairs >= 64
    base_descs = rng.normal(size=(500, 128)).astype(np.float32)
    base_descs /= np.maximum(np.linalg.norm(base_descs, axis=-1, keepdims=True), 1e-8)

    feats: dict[int, ImageFeatures] = {}
    for iid, cnt in enumerate(counts):
        d = rng.normal(size=(cnt, 128)).astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
        n_shared = min(120, cnt)
        perm = rng.permutation(500)[:n_shared]
        noise = rng.normal(scale=0.04, size=(n_shared, 128)).astype(np.float32)
        shared = base_descs[perm] + noise
        shared /= np.maximum(np.linalg.norm(shared, axis=-1, keepdims=True), 1e-8)
        d[:n_shared] = shared
        kpts = np.zeros((cnt, 4), dtype=np.float32)
        kpts[:, :2] = rng.uniform(0, 640, size=(cnt, 2))
        feats[iid] = ImageFeatures(keypoints=kpts, descriptors=d, responses=np.ones(cnt, dtype=np.float32), width=640, height=480)

    ids = sorted(feats.keys())
    pairs = [(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))]
    assert len(pairs) == 120
    cfg = MatchConfig(max_ratio=0.82, max_distance=0.9, cross_check=cross_check, min_num_matches=10)

    batched = match_image_pairs_gpu(feats, pairs, config=cfg)

    # Check exact equality across a diverse subset spanning all bucket combinations
    check_pairs = [
        (0, 1), (0, 6), (0, 12), (6, 7), (6, 13), (12, 13), (14, 15), (3, 15), (5, 11), (11, 14)
    ]
    for i, j in check_pairs:
        ref = match_descriptors(feats[i].descriptors, feats[j].descriptors, config=cfg)
        if ref.shape[0] >= cfg.min_num_matches:
            assert (i, j) in batched
            np.testing.assert_array_equal(batched[(i, j)], ref)
        else:
            assert (i, j) not in batched


def test_verify_image_pairs_batch_multitier_calibrated_and_uncalibrated() -> None:
    """Multi-tier zero-slice verification handles 3D, planar, small-M, garbage, and uncalibrated sets."""
    rng = np.random.default_rng(7)
    W, H, f = 800, 600, 600.0
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    feats: dict[int, ImageFeatures] = {}
    metas: dict[int, ImageMeta] = {}
    raw_matches: dict[tuple[int, int], np.ndarray] = {}
    gt_Rs: dict[tuple[int, int], np.ndarray] = {}
    next_id = 0

    def _add_pair(pts3d: np.ndarray, R_gt: np.ndarray, t_gt: np.ndarray, n_outliers: int = 0) -> tuple[int, int]:
        nonlocal next_id
        p1_h = (K @ pts3d.T).T
        p1 = p1_h[:, :2] / p1_h[:, 2:3]
        p2_cam = (R_gt @ pts3d.T).T + t_gt[None, :]
        p2_h = (K @ p2_cam.T).T
        p2 = p2_h[:, :2] / p2_h[:, 2:3]
        p1 += rng.normal(scale=0.3, size=p1.shape)
        p2 += rng.normal(scale=0.3, size=p2.shape)
        if n_outliers > 0:
            o1 = rng.uniform([20, 20], [W - 20, H - 20], size=(n_outliers, 2))
            o2 = rng.uniform([20, 20], [W - 20, H - 20], size=(n_outliers, 2))
            p1 = np.vstack([p1, o1])
            p2 = np.vstack([p2, o2])
        m_n = p1.shape[0]
        i, j = next_id, next_id + 1
        next_id += 2
        kp1 = np.zeros((m_n, 4), dtype=np.float32)
        kp2 = np.zeros((m_n, 4), dtype=np.float32)
        kp1[:, :2] = p1.astype(np.float32)
        kp2[:, :2] = p2.astype(np.float32)
        feats[i] = ImageFeatures(kp1, np.zeros((m_n, 128), dtype=np.float32), np.ones(m_n, dtype=np.float32), W, H)
        feats[j] = ImageFeatures(kp2, np.zeros((m_n, 128), dtype=np.float32), np.ones(m_n, dtype=np.float32), W, H)
        metas[i] = ImageMeta(image_id=i, name=f"img_{i}.png", camera_id=1)
        metas[j] = ImageMeta(image_id=j, name=f"img_{j}.png", camera_id=1)
        raw_matches[(i, j)] = np.stack([np.arange(m_n, dtype=np.int32), np.arange(m_n, dtype=np.int32)], axis=-1)
        gt_Rs[(i, j)] = R_gt
        return i, j

    # 16 valid general 3D pairs (M=120..300)
    valid_3d = []
    for k in range(16):
        pts = np.column_stack([rng.uniform(-2.0, 2.0, 140), rng.uniform(-1.5, 1.5, 140), rng.uniform(4.0, 9.0, 140)])
        R_gt = _make_rodrigues(rng.normal(scale=0.08, size=3))
        t_gt = np.array([0.8, 0.05 * (k % 3 - 1), 0.1], dtype=np.float64)
        valid_3d.append(_add_pair(pts, R_gt, t_gt, n_outliers=20 + (k % 4) * 30))

    # 8 valid planar pairs (M=120)
    valid_planar = []
    for _k in range(8):
        pts = np.column_stack([rng.uniform(-2.0, 2.0, 120), rng.uniform(-1.5, 1.5, 120), np.full(120, 6.0)])
        R_gt = _make_rodrigues(rng.normal(scale=0.06, size=3))
        t_gt = np.array([0.7, 0.1, 0.0], dtype=np.float64)
        valid_planar.append(_add_pair(pts, R_gt, t_gt, n_outliers=0))

    # 10 small-M valid pairs (M=22, exercises fast stage_5=64 Wave-2.5 tier)
    valid_small = []
    for _k in range(10):
        pts = np.column_stack([rng.uniform(-2.0, 2.0, 22), rng.uniform(-1.5, 1.5, 22), rng.uniform(4.0, 8.0, 22)])
        R_gt = _make_rodrigues(rng.normal(scale=0.05, size=3))
        t_gt = np.array([0.6, 0.0, 0.0], dtype=np.float64)
        valid_small.append(_add_pair(pts, R_gt, t_gt, n_outliers=0))

    # 36 non-overlapping garbage pairs (total pairs = 70 >= 64 -> triggers multi-tier bucketing!)
    garbage = []
    for k in range(36):
        m_n = 24 if k < 18 else 120
        i, j = next_id, next_id + 1
        next_id += 2
        kp1 = np.zeros((m_n, 4), dtype=np.float32)
        kp2 = np.zeros((m_n, 4), dtype=np.float32)
        kp1[:, :2] = rng.uniform([10, 10], [W - 10, H - 10], size=(m_n, 2)).astype(np.float32)
        kp2[:, :2] = rng.uniform([10, 10], [W - 10, H - 10], size=(m_n, 2)).astype(np.float32)
        feats[i] = ImageFeatures(kp1, np.zeros((m_n, 128), dtype=np.float32), np.ones(m_n, dtype=np.float32), W, H)
        feats[j] = ImageFeatures(kp2, np.zeros((m_n, 128), dtype=np.float32), np.ones(m_n, dtype=np.float32), W, H)
        metas[i] = ImageMeta(image_id=i, name=f"g_{i}.png", camera_id=1)
        metas[j] = ImageMeta(image_id=j, name=f"g_{j}.png", camera_id=1)
        raw_matches[(i, j)] = np.stack([np.arange(m_n, dtype=np.int32), np.arange(m_n, dtype=np.int32)], axis=-1)
        garbage.append((i, j))

    assert len(raw_matches) == 70
    tv_cfg = TwoViewConfig(
        num_ransac_iters=4096,
        max_epipolar_error=3.0,
        min_num_inliers=15,
        min_inlier_ratio=0.25,
        seed=42,
    )

    with jax.enable_x64(True):
        cam_cal = {1: Camera(1, "SIMPLE_PINHOLE", W, H, np.array([f, W * 0.5, H * 0.5]), prior_focal_length=True)}
        tvgs_cal = verify_image_pairs_batch(feats, raw_matches, cam_cal, metas, config=tv_cfg)
        for pair in valid_3d:
            assert pair in tvgs_cal
        errs = [_rot_err_deg(tvgs_cal[pair].R, gt_Rs[pair]) for pair in valid_3d]
        assert float(np.median(errs)) < 0.5
        assert sum(e < 2.0 for e in errs) >= 15
        assert max(errs) < 5.0
        for pair in valid_planar:
            assert pair in tvgs_cal
            assert tvgs_cal[pair].config_type in ("PLANAR", "PLANAR_OR_PANORAMIC", "PANORAMIC")
        assert sum(1 for pair in valid_small if pair in tvgs_cal) >= 8
        assert sum(1 for pair in garbage if pair in tvgs_cal) == 0

        # Exercise uncalibrated multi-tier path (>= 64 pairs)
        cam_uncal = {1: Camera(1, "SIMPLE_PINHOLE", W, H, np.array([f * 0.9, W * 0.5, H * 0.5]), prior_focal_length=False)}
        tvgs_uncal = verify_image_pairs_batch(feats, raw_matches, cam_uncal, metas, config=tv_cfg)
        assert sum(1 for pair in valid_3d if pair in tvgs_uncal) >= 14
        assert sum(1 for pair in garbage if pair in tvgs_uncal) == 0


def test_padded_pair_chunks_stay_within_limit():
    for devices in (1, 2, 3, 4, 8):
        for points in (1024, 4096):
            limit, _ = _compute_pair_chunk_size(1, 512, points, devices)
            for n in (15, 16, 17, 64, 65, limit - 1, limit, limit + 1):
                cap, size = _compute_pair_chunk_size(n, 512, points, devices)
                assert cap == limit
                assert min(n, cap) <= size <= cap
                assert size % devices == 0


def test_uncalibrated_fallback_enforces_positive_depth_inliers():
    cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([600., 400., 300.]), prior_focal_length=False)
    cfg = TwoViewConfig(num_ransac_iters=256, min_num_inliers=15, max_epipolar_error=2.)
    R = _make_rodrigues(np.array([0., 0.12, 0.]))
    feats, metas, pairs = {}, {}, {}
    n = 22
    for count in (14, 15, 16):
        points = np.random.default_rng(23).uniform([-1.2, -1., 4.], [1.2, 1., 8.], (n, 3))
        # All matches satisfy F, but only the first count points lie in front of both cameras.
        points[count:] *= -1
        i = 2 * count
        for iid, xyz in ((i, points), (i+1, points @ R.T + [0.7, 0.05, -0.04])):
            xy = xyz[:, :2] / xyz[:, 2:] * 600 + [400, 300]
            feats[iid] = ImageFeatures(xy.astype(np.float32), np.zeros((n, 128)), np.ones(n), 800, 600)
            metas[iid] = ImageMeta(iid, str(iid), 1)
        pairs[i, i+1] = np.repeat(np.arange(n, dtype=np.int32)[:, None], 2, axis=1)
    with jax.enable_x64(True):
        result = verify_image_pairs_batch(feats, pairs, {1: cam}, metas, config=cfg)
    assert {pair: g.num_inliers for pair, g in result.items()} == {(30, 31): 15, (32, 33): 16}


def test_sift_queue_bounds_pending_images_and_keeps_masks(monkeypatch):
    from pallax.features import sift as features

    active = set()
    results = {}

    def enqueue(gray, config, orig_size, mask):
        active.add(gray)
        assert len(active) <= 4
        return gray, orig_size, mask

    def finalize(state):
        active.remove(state[0])
        return state

    monkeypatch.setattr(features, "enqueue_sift_from_gray", enqueue)
    monkeypatch.setattr(features, "finalize_sift_from_pending", finalize)
    queue = features.SiftQueue(SiftConfig(), results.__setitem__)
    for i in range(13):
        queue.submit(100 - i, i, (160, 120), i % 2)
    queue.flush()
    assert not active
    assert results == {100 - i: (i, (160, 120), i % 2) for i in range(13)}


def test_recover_relative_poses_batched_modes_and_validation() -> None:
    """Batched GPU ``recover_relative_poses`` matches GT across E, F, 8-pt, planar, and skips invalid pairs."""
    rng = np.random.default_rng(77)
    W, H, f = 800, 600, 620.0
    cam = Camera(1, "SIMPLE_PINHOLE", W, H, np.array([f, W * 0.5, H * 0.5]), prior_focal_length=True)
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    feats, metas, geoms, gt_Rs, gt_ts = {}, {}, {}, {}, {}
    next_id = 1
    modes = ["keep_existing", "from_E", "from_F", "from_8pt", "planar", "degenerate_E", "watermark"]
    for idx_m, mode in enumerate(modes):
        i, j = next_id, next_id + 1
        next_id += 2
        R_gt = _make_rodrigues(rng.uniform(-0.18, 0.18, size=3))
        t_gt = np.array([0.85, 0.08 * (idx_m - 2), 0.12], dtype=np.float64)
        t_gt /= np.linalg.norm(t_gt)
        gt_Rs[(i, j)] = R_gt
        gt_ts[(i, j)] = t_gt

        n = 48
        if mode == "planar":
            xy = rng.uniform(-1.2, 1.2, size=(n, 2))
            pts = np.column_stack([xy, np.full(n, 5.0)])
        else:
            pts = rng.uniform([-1.5, -1.1, 3.5], [1.5, 1.1, 8.5], size=(n, 3))
        p2 = pts @ R_gt.T + t_gt[None, :]
        uv1 = pts[:, :2] / pts[:, 2:3]
        uv2 = p2[:, :2] / p2[:, 2:3]
        xy1 = (uv1 * f + np.array([W * 0.5, H * 0.5])).astype(np.float32)
        xy2 = (uv2 * f + np.array([W * 0.5, H * 0.5])).astype(np.float32)
        feats[i] = ImageFeatures(
            np.column_stack([xy1, np.ones(n, np.float32), np.zeros(n, np.float32)]),
            np.zeros((n, 128), np.float32),
            np.ones(n, np.float32),
            W,
            H,
        )
        feats[j] = ImageFeatures(
            np.column_stack([xy2, np.ones(n, np.float32), np.zeros(n, np.float32)]),
            np.zeros((n, 128), np.float32),
            np.ones(n, np.float32),
            W,
            H,
        )
        metas[i] = ImageMeta(i, f"im_{i}.png", 1)
        metas[j] = ImageMeta(j, f"im_{j}.png", 1)
        matches = np.column_stack([np.arange(n, dtype=np.int32), np.arange(n, dtype=np.int32)])
        mask = np.ones(n, dtype=bool)

        tx = np.array([[0.0, -t_gt[2], t_gt[1]], [t_gt[2], 0.0, -t_gt[0]], [-t_gt[1], t_gt[0], 0.0]])
        E_gt = tx @ R_gt
        F_gt = K_inv.T @ E_gt @ K_inv
        H_gt = K @ (R_gt + np.outer(t_gt, np.array([0.0, 0.0, 1.0 / 5.0]))) @ K_inv

        if mode == "keep_existing":
            geoms[(i, j)] = TwoViewGeometry("CALIBRATED", E_gt, F_gt, H_gt, R_gt.copy(), t_gt.copy(), matches, mask, n, 0, 12.0)
        elif mode == "from_E":
            geoms[(i, j)] = TwoViewGeometry("CALIBRATED", E_gt, None, None, None, None, matches, mask, n, 0, None)
        elif mode == "from_F":
            geoms[(i, j)] = TwoViewGeometry("UNCALIBRATED", None, F_gt, None, None, None, matches, mask, n, 0, None)
        elif mode == "from_8pt":
            geoms[(i, j)] = TwoViewGeometry("CALIBRATED", None, None, None, None, None, matches, mask, n, 0, None)
        elif mode == "planar":
            geoms[(i, j)] = TwoViewGeometry("PLANAR", None, None, H_gt, None, None, matches, mask, n, n, None)
        elif mode == "degenerate_E":
            geoms[(i, j)] = TwoViewGeometry("CALIBRATED", np.zeros((3, 3)), None, None, None, None, matches, mask, n, 0, None)
        elif mode == "watermark":
            geoms[(i, j)] = TwoViewGeometry("WATERMARK", E_gt, F_gt, H_gt, None, None, matches, mask, n, 0, None)

    with jax.enable_x64(True):
        recovered = recover_relative_poses({1: cam}, metas, feats, geoms)

    # First 5 modes recover cleanly; degenerate_E & watermark are excluded.
    assert set(recovered.keys()) == {(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)}
    for pair in ((1, 2), (3, 4), (5, 6), (7, 8)):
        assert _rot_err_deg(recovered[pair].R, gt_Rs[pair]) < 0.05
        t_dot = abs(float(np.dot(recovered[pair].t, gt_ts[pair])))
        assert t_dot > 0.9999
        assert recovered[pair].median_tri_angle_deg is not None and recovered[pair].median_tri_angle_deg > 1.0
    assert recovered[(9, 10)].R is not None and recovered[(9, 10)].t is not None

    # Invalid keypoint index still raises ValueError
    bad_g = TwoViewGeometry(
        "CALIBRATED", np.eye(3), None, None, None, None,
        np.array([[0, 999]], dtype=np.int32), np.array([True]), 1, 0, None,
    )
    with pytest.raises(ValueError, match="Invalid keypoint index"):
        recover_relative_poses({1: cam}, metas, feats, {(1, 2): bad_g})



def test_single_gpu_minibatch_sift_cli_parity(tmp_path: Path) -> None:
    """CLI feature_extractor mini-batches 6 same-size images (4 + padded 2->4) with exact parity."""
    from PIL import Image
    from pallax.data.dataloader import decode_image_opencv

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    ws_dir = tmp_path / "ws"
    db_path = ws_dir / "database.db"
    rng = np.random.default_rng(99)
    for k in range(6):
        # Smooth random texture with sharp corners so SIFT extracts stable keypoints
        arr = np.zeros((160, 200), dtype=np.float32)
        for _ in range(18):
            x0 = int(rng.integers(15, 165))
            y0 = int(rng.integers(15, 125))
            w0 = int(rng.integers(8, 22))
            h0 = int(rng.integers(8, 22))
            arr[y0 : y0 + h0, x0 : x0 + w0] = float(rng.uniform(0.3, 1.0))
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        rgb = np.stack([u8, u8, u8], axis=-1)
        Image.fromarray(rgb).save(img_dir / f"img_{k:02d}.png")

    cmd = [
        sys.executable,
        "-m",
        "pallax.cli",
        "extract",
        "--images",
        str(img_dir),
        "--workspace",
        str(ws_dir),
        "--sift.max_num_features",
        "256",
        "--sift.first_octave",
        "0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    scfg = SiftConfig(max_num_features=256, first_octave=0, root_sift=True)
    with ColmapDatabase(db_path) as db:
        imgs = db.read_images()
        feats_db = db.read_all_features()
    assert len(imgs) == 6
    name_to_id = {name: iid for iid, (name, _cid) in imgs.items()}
    with jax.enable_x64(False):
        for k in range(6):
            g_dec, *_ = decode_image_opencv(img_dir / f"img_{k:02d}.png", max_image_size=3200)
            ref = extract_sift_from_gray(g_dec, config=scfg, orig_size=(200, 160))
            got = feats_db[name_to_id[f"img_{k:02d}.png"]]
            assert got.keypoints.shape == ref.keypoints.shape
            got_ord = np.lexsort((np.round(got.keypoints[:, 3], 2), np.round(got.keypoints[:, 2], 2), np.round(got.keypoints[:, 1], 2), np.round(got.keypoints[:, 0], 2)))
            ref_ord = np.lexsort((np.round(ref.keypoints[:, 3], 2), np.round(ref.keypoints[:, 2], 2), np.round(ref.keypoints[:, 1], 2), np.round(ref.keypoints[:, 0], 2)))
            np.testing.assert_allclose(got.keypoints[got_ord], ref.keypoints[ref_ord], atol=2e-3)
            np.testing.assert_allclose(got.descriptors[got_ord], ref.descriptors[ref_ord], atol=2e-3)


def test_sift_no_vmap_plane_slice_and_batch_parity() -> None:
    """Ensure SIFT samples 3D gradient stacks directly (no O(K*H*W) vmap slice) with batch parity."""
    from pallax.features import extract_sift_batch_gpu

    features_src = (Path(__file__).resolve().parent.parent / "pallax" / "features" / "sift.py").read_text(
        encoding="utf-8"
    )
    assert "gx_stack[sc]" not in features_src and "gy_stack[sc]" not in features_src

    rng = np.random.default_rng(2025)
    grays = [rng.random((120, 160), dtype=np.float32) for _ in range(4)]
    for dsp in (False, True):
        scfg = SiftConfig(
            max_num_features=256,
            first_octave=-1,
            domain_size_pooling=dsp,
            dsp_num_scales=3 if dsp else 10,
        )
        ref0 = extract_sift_from_gray(grays[0], config=scfg)
        batched = extract_sift_batch_gpu(grays, config=scfg)
        assert len(batched) == 4
        np.testing.assert_allclose(batched[0].keypoints, ref0.keypoints, atol=1e-5)
        np.testing.assert_allclose(batched[0].descriptors, ref0.descriptors, atol=1e-5)


def test_sift_bucket_pad_border_filtering(monkeypatch) -> None:
    """Bucketed 64-px edge padding rounds nearby resolutions to one shape without border leakage."""
    from pallax.features import sift as features

    assert features._sift_pad_bucket_dim(519, 64) == features._sift_pad_bucket_dim(520, 64) == 576
    assert features._sift_pad_bucket_dim(779, 64) == features._sift_pad_bucket_dim(780, 64) == 832

    rng = np.random.default_rng(314)
    scfg = SiftConfig(max_num_features=256, first_octave=0, num_octaves=3)
    gray = rng.random((117, 155), dtype=np.float32)

    ref = extract_sift_from_gray(gray, config=scfg, orig_size=(155, 117))
    # Force the GPU padding path deterministically on CPU too
    class _FakeDev:
        platform = "gpu"

    monkeypatch.setattr(features.jax, "devices", lambda: [_FakeDev()])
    padded = extract_sift_from_gray(gray, config=scfg, orig_size=(155, 117))
    assert padded.keypoints.shape[0] > 0
    assert np.all(padded.keypoints[:, 0] >= 0.0)
    assert np.all(padded.keypoints[:, 0] <= 155.0 - scfg.border_margin)
    assert np.all(padded.keypoints[:, 1] >= 0.0)
    assert np.all(padded.keypoints[:, 1] <= 117.0 - scfg.border_margin)
    assert abs(padded.keypoints.shape[0] - ref.keypoints.shape[0]) <= max(5, int(0.1 * ref.keypoints.shape[0]))

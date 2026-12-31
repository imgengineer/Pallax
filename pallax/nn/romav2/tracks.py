"""Stratified dense correspondence sampling, SfM track merging, and collection orchestration for RoMa v2."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import jax
import numpy as np

from pallax.config import RoMaV2Config
from pallax.features.sift import ImageFeatures, keypoints_in_mask
from pallax.nn.romav2.runner import RoMaV2CachedImage, RoMaV2JAX


def sample_stratified_correspondences(
    warp_AB: np.ndarray,
    overlap_AB: np.ndarray,
    orig_size_A: Tuple[int, int],
    orig_size_B: Tuple[int, int],
    *,
    warp_BA: Optional[np.ndarray] = None,
    cert_threshold: float = 0.25,
    cycle_error_px: float = 2.0,
    max_matches: int = 2048,
    grid_cols: int = 32,
    grid_rows: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spatially stratified sampling of dense RoMa v2 warps in original-image pixel coords.

    Returns ``(pts_A [M, 2], pts_B [M, 2], confs [M])`` where white/low-texture walls keep
    even spatial quota instead of being starved by high-confidence textured areas.
    """
    H, W = overlap_AB.shape
    max_m = int(max_matches)
    if max_m <= 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    wA, hA = float(orig_size_A[0]), float(orig_size_A[1])
    wB, hB = float(orig_size_B[0]), float(orig_size_B[1])

    margin_x = 1.0 / max(W, 1)
    margin_y = 1.0 / max(H, 1)
    valid = (
        np.isfinite(overlap_AB)
        & (overlap_AB >= float(cert_threshold))
        & (np.abs(warp_AB[..., 0]) <= 1.0 - margin_x)
        & (np.abs(warp_AB[..., 1]) <= 1.0 - margin_y)
        & np.isfinite(warp_AB[..., 0])
        & np.isfinite(warp_AB[..., 1])
    )

    if warp_BA is not None and cycle_error_px > 0.0:
        H_ba, W_ba = warp_BA.shape[:2]
        map_x = ((warp_AB[..., 0] + 1.0) * 0.5 * W_ba - 0.5).astype(np.float32)
        map_y = ((warp_AB[..., 1] + 1.0) * 0.5 * H_ba - 0.5).astype(np.float32)
        bw = cv2.remap(
            warp_BA.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(-10.0, -10.0),
        )
        ys_n = np.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=np.float32)
        xs_n = np.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=np.float32)
        gy, gx = np.meshgrid(ys_n, xs_n, indexing="ij")
        dx_px = (bw[..., 0] - gx) * (0.5 * wA)
        dy_px = (bw[..., 1] - gy) * (0.5 * hA)
        err_px = np.hypot(dx_px, dy_px)
        valid &= np.isfinite(err_px) & (err_px <= float(cycle_error_px))

    if not np.any(valid):
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))
    ys_all, xs_all = np.nonzero(valid)
    confs_all = overlap_AB[ys_all, xs_all].astype(np.float32)
    cell_x = np.clip((xs_all * cols) // max(1, W), 0, cols - 1)
    cell_y = np.clip((ys_all * rows) // max(1, H), 0, rows - 1)
    cell_id = cell_y * cols + cell_x

    ord_cell = np.lexsort((-confs_all, cell_id))
    c_sorted = cell_id[ord_cell]
    is_new = np.empty(c_sorted.shape[0], dtype=bool)
    is_new[0] = True
    is_new[1:] = c_sorted[1:] != c_sorted[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, c_sorted.shape[0]))
    rank_in_cell = np.arange(c_sorted.shape[0], dtype=np.int32) - np.repeat(starts, counts)
    ord_rr = np.lexsort((-confs_all[ord_cell], rank_in_cell))
    sel = ord_cell[ord_rr[:max_m]]
    ys_s = ys_all[sel].astype(np.float32)
    xs_s = xs_all[sel].astype(np.float32)
    uA = (xs_s + 0.5) / float(W)
    vA = (ys_s + 0.5) / float(H)
    uB = (warp_AB[ys_all[sel], xs_all[sel], 0] + 1.0) * 0.5
    vB = (warp_AB[ys_all[sel], xs_all[sel], 1] + 1.0) * 0.5

    pts_A = np.stack([uA * wA, vA * hA], axis=-1).astype(np.float32)
    pts_B = np.stack([uB * wB, vB * hB], axis=-1).astype(np.float32)
    confs = confs_all[sel]
    return pts_A, pts_B, confs


def merge_dense_matches_to_sfm_tracks(
    raw_pair_corrs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    orig_sizes: Dict[int, Tuple[int, int]],
    *,
    merge_radius_px: float = 1.5,
    min_num_matches: int = 15,
    descriptor_dim: int = 128,
    masks: Optional[Dict[int, Optional[np.ndarray]]] = None,
) -> Tuple[Dict[int, ImageFeatures], Dict[Tuple[int, int], np.ndarray]]:
    """Quantize and merge dense pairwise correspondences into clean multi-view SfM tracks.

    For each image, greedily clusters correspondence endpoints within ``merge_radius_px``
    using spatial grid hashing across 3x3 neighboring cells, computes confidence-weighted
    subpixel centroids, and remaps every pair ``(i, j)`` to deduplicated integer indices
    (keeping the highest-confidence correspondence on collisions).
    """
    radius = max(float(merge_radius_px), 0.1)
    r2 = radius * radius
    inv_r = 1.0 / radius

    occ_pts: Dict[int, List[np.ndarray]] = {iid: [] for iid in orig_sizes}
    occ_conf: Dict[int, List[np.ndarray]] = {iid: [] for iid in orig_sizes}
    occ_counts: Dict[int, int] = dict.fromkeys(orig_sizes, 0)
    pair_slices: List[Tuple[Tuple[int, int], int, int, np.ndarray]] = []

    for (i, j), (pA, pB, conf) in sorted(raw_pair_corrs.items()):
        if i == j or i not in orig_sizes or j not in orig_sizes:
            continue
        pA = np.asarray(pA, dtype=np.float32)
        pB = np.asarray(pB, dtype=np.float32)
        conf = np.asarray(conf, dtype=np.float32)
        if pA.ndim != 2 or pB.ndim != 2 or pA.shape[1] < 2 or pB.shape[1] < 2:
            continue
        if pA.shape[0] != pB.shape[0] or pA.shape[0] != conf.shape[0]:
            continue
        fin = (
            np.all(np.isfinite(pA[:, :2]), axis=-1)
            & np.all(np.isfinite(pB[:, :2]), axis=-1)
            & np.isfinite(conf)
            & (np.max(np.abs(pA[:, :2]), axis=-1) * inv_r < 1e9)
            & (np.max(np.abs(pB[:, :2]), axis=-1) * inv_r < 1e9)
        )
        if not bool(np.all(fin)):
            pA, pB, conf = pA[fin], pB[fin], conf[fin]
        if masks:
            mi = masks.get(i)
            mj = masks.get(j)
            if mi is not None or mj is not None:
                keep = np.ones(len(conf), dtype=bool)
                if mi is not None:
                    keep &= keypoints_in_mask(pA, mi, *orig_sizes[i])
                if mj is not None:
                    keep &= keypoints_in_mask(pB, mj, *orig_sizes[j])
                pA, pB, conf = pA[keep], pB[keep], conf[keep]
        if pA.shape[0] < int(min_num_matches):
            continue
        start_i = occ_counts[i]
        start_j = occ_counts[j]
        n_m = int(pA.shape[0])
        occ_counts[i] = start_i + n_m
        occ_counts[j] = start_j + n_m
        occ_pts[i].append(pA[:, :2].astype(np.float32, copy=False))
        occ_conf[i].append(conf.astype(np.float32, copy=False))
        occ_pts[j].append(pB[:, :2].astype(np.float32, copy=False))
        occ_conf[j].append(conf.astype(np.float32, copy=False))
        pair_slices.append(((i, j), start_i, start_j, conf.astype(np.float32, copy=False)))

    features: Dict[int, ImageFeatures] = {}
    id_maps: Dict[int, np.ndarray] = {}

    for iid in sorted(orig_sizes.keys()):
        ow, oh = int(orig_sizes[iid][0]), int(orig_sizes[iid][1])
        if not occ_pts[iid]:
            features[iid] = ImageFeatures(
                keypoints=np.zeros((0, 4), dtype=np.float32),
                descriptors=np.zeros((0, descriptor_dim), dtype=np.float32),
                responses=np.zeros((0,), dtype=np.float32),
                width=ow,
                height=oh,
            )
            id_maps[iid] = np.zeros((0,), dtype=np.int32)
            continue

        pts = np.concatenate(occ_pts[iid], axis=0)
        cfs = np.concatenate(occ_conf[iid], axis=0)
        n_occ = pts.shape[0]
        order = np.argsort(-cfs, kind="mergesort")
        xs_l = pts[:, 0].tolist()
        ys_l = pts[:, 1].tolist()
        ws_l = np.maximum(cfs, 1e-6).tolist()
        gxs_l = np.floor(pts[:, 0] * inv_r).astype(np.int32).tolist()
        gys_l = np.floor(pts[:, 1] * inv_r).astype(np.int32).tolist()

        grid: Dict[Tuple[int, int], List[int]] = {}
        c_sum_x: List[float] = []
        c_sum_y: List[float] = []
        c_sum_w: List[float] = []
        c_cx: List[float] = []
        c_cy: List[float] = []
        c_max_w: List[float] = []
        assigned = np.empty((n_occ,), dtype=np.int32)

        for idx in order.tolist():
            px = xs_l[idx]
            py = ys_l[idx]
            w = ws_l[idx]
            gx = gxs_l[idx]
            gy = gys_l[idx]
            best_cid = -1
            best_d2 = r2
            for dy in (-1, 0, 1):
                ny = gy + dy
                for dx in (-1, 0, 1):
                    bucket = grid.get((ny, gx + dx))
                    if bucket is None:
                        continue
                    for cid in bucket:
                        ddx = px - c_cx[cid]
                        ddy = py - c_cy[cid]
                        d2 = ddx * ddx + ddy * ddy
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_cid = cid
            if best_cid < 0:
                best_cid = len(c_sum_w)
                c_sum_x.append(px * w)
                c_sum_y.append(py * w)
                c_sum_w.append(w)
                c_cx.append(px)
                c_cy.append(py)
                c_max_w.append(w)
                grid.setdefault((gy, gx), []).append(best_cid)
            else:
                sx_n = c_sum_x[best_cid] + px * w
                sy_n = c_sum_y[best_cid] + py * w
                sw_n = c_sum_w[best_cid] + w
                c_sum_x[best_cid] = sx_n
                c_sum_y[best_cid] = sy_n
                c_sum_w[best_cid] = sw_n
                inv_sw = 1.0 / sw_n
                c_cx[best_cid] = sx_n * inv_sw
                c_cy[best_cid] = sy_n * inv_sw
                if w > c_max_w[best_cid]:
                    c_max_w[best_cid] = w
            assigned[idx] = best_cid

        n_kpts = len(c_sum_w)
        kpts = np.zeros((n_kpts, 4), dtype=np.float32)
        kpts[:, 0] = np.asarray(c_cx, dtype=np.float32)
        kpts[:, 1] = np.asarray(c_cy, dtype=np.float32)
        kpts[:, 2] = 1.0
        kpts[:, 3] = 0.0
        descs = np.zeros((n_kpts, descriptor_dim), dtype=np.float32)
        descs[:, 0] = 1.0
        features[iid] = ImageFeatures(
            keypoints=kpts,
            descriptors=descs,
            responses=np.asarray(c_max_w, dtype=np.float32),
            width=ow,
            height=oh,
        )
        id_maps[iid] = assigned

    matches: Dict[Tuple[int, int], np.ndarray] = {}
    for (i, j), si, sj, conf in pair_slices:
        m = conf.shape[0]
        idx_i = id_maps[i][si : si + m]
        idx_j = id_maps[j][sj : sj + m]
        order = np.argsort(-conf, kind="mergesort")
        seen_i = np.zeros((features[i].keypoints.shape[0],), dtype=bool)
        seen_j = np.zeros((features[j].keypoints.shape[0],), dtype=bool)
        kept_i: List[int] = []
        kept_j: List[int] = []
        for k in order.tolist():
            ai = int(idx_i[k])
            aj = int(idx_j[k])
            if seen_i[ai] or seen_j[aj]:
                continue
            seen_i[ai] = True
            seen_j[aj] = True
            kept_i.append(ai)
            kept_j.append(aj)
        if len(kept_i) >= int(min_num_matches):
            matches[(i, j)] = np.stack(
                [np.asarray(kept_i, dtype=np.int32), np.asarray(kept_j, dtype=np.int32)],
                axis=-1,
            )
    return features, matches


def _romav2_cached_nbytes(c: RoMaV2CachedImage) -> int:
    if c.dev_entry is not None:
        return int(sum(int(a.size) * int(a.dtype.itemsize) for a in c.dev_entry) + c.global_desc.nbytes)
    total = int(
        c.f0.nbytes + c.f1.nbytes + c.global_desc.nbytes
        + c.v1_lr.nbytes + c.v2_lr.nbytes + c.v4_lr.nbytes
    )
    if c.v1_hr is not None:
        total += int(c.v1_hr.nbytes)
    if c.v2_hr is not None:
        total += int(c.v2_hr.nbytes)
    if c.v4_hr is not None:
        total += int(c.v4_hr.nbytes)
    return total


def _save_romav2_cached(path: Path, c: RoMaV2CachedImage) -> None:
    if c.dev_entry is not None and c.f0.size == 0:
        fetched = jax.device_get(c.dev_entry)
        f0 = np.asarray(fetched[0])[0]
        f1 = np.asarray(fetched[1])[0]
        v4_lr = np.asarray(fetched[2])[0]
        v2_lr = np.asarray(fetched[3])[0]
        v1_lr = np.asarray(fetched[4])[0]
        v4_hr = np.asarray(fetched[5])[0] if len(fetched) >= 8 else None
        v2_hr = np.asarray(fetched[6])[0] if len(fetched) >= 8 else None
        v1_hr = np.asarray(fetched[7])[0] if len(fetched) >= 8 else None
    else:
        f0, f1 = c.f0, c.f1
        v1_lr, v2_lr, v4_lr = c.v1_lr, c.v2_lr, c.v4_lr
        v1_hr, v2_hr, v4_hr = c.v1_hr, c.v2_hr, c.v4_hr
    payload = {
        "f0": f0,
        "f1": f1,
        "global_desc": c.global_desc,
        "v1_lr": v1_lr,
        "v2_lr": v2_lr,
        "v4_lr": v4_lr,
        "orig_wh": np.array([c.orig_w, c.orig_h], dtype=np.int32),
    }
    if v1_hr is not None and v2_hr is not None and v4_hr is not None:
        payload["v1_hr"] = v1_hr
        payload["v2_hr"] = v2_hr
        payload["v4_hr"] = v4_hr
    with open(path, "wb") as f:
        np.savez(f, **payload)


def _load_romav2_cached(path: Path) -> RoMaV2CachedImage:
    with np.load(path, allow_pickle=False) as z:
        ow, oh = int(z["orig_wh"][0]), int(z["orig_wh"][1])
        return RoMaV2CachedImage(
            f0=z["f0"],
            f1=z["f1"],
            global_desc=z["global_desc"],
            v1_lr=z["v1_lr"],
            v2_lr=z["v2_lr"],
            v4_lr=z["v4_lr"],
            v1_hr=z["v1_hr"] if "v1_hr" in z else None,
            v2_hr=z["v2_hr"] if "v2_hr" in z else None,
            v4_hr=z["v4_hr"] if "v4_hr" in z else None,
            orig_w=ow,
            orig_h=oh,
        )


def extract_and_match_romav2_collection(
    rgb_map: Dict[int, np.ndarray | jax.Array],
    orig_sizes: Dict[int, Tuple[int, int]],
    *,
    config: Optional[RoMaV2Config] = None,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    masks: Optional[Dict[int, np.ndarray]] = None,
    min_num_matches: int = 15,
    verbose: bool = True,
    model: Optional[RoMaV2JAX] = None,
    max_host_cache_bytes: int = 4 * 1024 * 1024 * 1024,
) -> Tuple[Dict[int, ImageFeatures], Dict[Tuple[int, int], np.ndarray], Dict[int, np.ndarray]]:
    """Run RoMa v2 over an image collection with memory-bounded cache, on-GPU sampling & track merging."""
    from pallax.features.matching import retrieve_pairs_from_global_descriptors
    from pallax.kernels.runtime import is_gpu_backend

    iids = sorted(rgb_map.keys())
    if not iids:
        return {}, {}, {}
    cfg = config or RoMaV2Config(enabled=True)
    matcher_model = model if model is not None else RoMaV2JAX(cfg)

    cache_budget = max(int(max_host_cache_bytes), 64 * 1024 * 1024)
    host_lru: "OrderedDict[int, Tuple[RoMaV2CachedImage, int]]" = OrderedDict()
    host_bytes = 0
    disk_paths: Dict[int, Path] = {}
    global_descs: Dict[int, np.ndarray] = {}
    tmp_ctx: Optional[tempfile.TemporaryDirectory] = None

    def _ensure_tmp_dir() -> Path:
        nonlocal tmp_ctx
        if tmp_ctx is None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="pallax_romav2_cache_")
        return Path(tmp_ctx.name)

    def _put_cached(iid: int, entry: RoMaV2CachedImage) -> None:
        nonlocal host_bytes
        nb = _romav2_cached_nbytes(entry)
        host_lru[iid] = (entry, nb)
        host_bytes += nb
        while host_bytes > cache_budget and len(host_lru) > 2:
            old_id, (old_entry, old_nb) = host_lru.popitem(last=False)
            host_bytes -= old_nb
            if old_id not in disk_paths:
                p = _ensure_tmp_dir() / f"img_{old_id}.npz"
                _save_romav2_cached(p, old_entry)
                disk_paths[old_id] = p

    def _get_cached(iid: int) -> RoMaV2CachedImage:
        hit = host_lru.get(iid)
        if hit is not None:
            host_lru.move_to_end(iid)
            return hit[0]
        entry = _load_romav2_cached(disk_paths[iid])
        _put_cached(iid, entry)
        return entry

    # Keep encoded DINOv3+VGG features resident on GPU when collection fits comfortably in 1 GiB
    # VRAM (eliminates 100% of multi-GB encode D2H + pair-match H2D round-trips!).
    est_bytes_per_img = int(matcher_model.H_lr * matcher_model.W_lr * 240)
    if matcher_model.H_hr is not None and matcher_model.W_hr is not None:
        est_bytes_per_img += int(matcher_model.H_hr * matcher_model.W_hr * 200)
    keep_dev_resident = is_gpu_backend() and (len(iids) * max(est_bytes_per_img, 1) <= 1024 * 1024 * 1024)

    try:
        enc_chunk = 8
        for start in range(0, len(iids), enc_chunk):
            sub_ids = iids[start : start + enc_chunk]
            enc_list = matcher_model.encode_images_batch(
                [rgb_map[iid] for iid in sub_ids],
                orig_sizes=[orig_sizes[iid] for iid in sub_ids],
                store_dtype=np.float16,
                keep_on_device=keep_dev_resident,
            )
            for iid, c in zip(sub_ids, enc_list):
                global_descs[iid] = c.global_desc
                _put_cached(iid, c)

        if pairs is None:
            if cfg.use_dino_retrieval and len(iids) > int(cfg.retrieval_num_neighbors) + 1:
                cand_pairs = retrieve_pairs_from_global_descriptors(
                    global_descs, num_neighbors=int(cfg.retrieval_num_neighbors)
                )
            else:
                cand_pairs = [
                    (iids[a], iids[b])
                    for a in range(len(iids))
                    for b in range(a + 1, len(iids))
                ]
        else:
            valid_id_set = set(iids)
            cand_pairs = [
                (i, j)
                for i, j in pairs
                if i != j and i in valid_id_set and j in valid_id_set and i in orig_sizes and j in orig_sizes
            ]

        if verbose:
            spill_note = f", spilled={len(disk_paths)}" if disk_paths else ""
            print(
                f"[RoMaV2] Cached {len(iids)} images (DINOv3 ViT-L + VGG19_BN @ {matcher_model.H_lr}x{matcher_model.W_lr}{spill_note}), "
                f"matching {len(cand_pairs)} pairs (bidir={matcher_model.bidirectional})..."
            )

        raw_pair_corrs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        pair_wave = 32 if disk_paths else max(len(cand_pairs), 1)
        for p_start in range(0, len(cand_pairs), pair_wave):
            wave_pairs = cand_pairs[p_start : p_start + pair_wave]
            corr_iter = matcher_model.iter_sample_pairs_from_cached_batch(
                [(_get_cached(i), _get_cached(j)) for i, j in wave_pairs],
                cert_threshold=cfg.cert_threshold,
                cycle_error_px=cfg.cycle_error_px,
                max_matches=cfg.max_matches_per_pair,
                grid_cols=cfg.grid_cols,
                grid_rows=cfg.grid_rows,
                bidirectional=matcher_model.bidirectional,
            )
            for (i, j), (pts_A, pts_B, cfs) in zip(wave_pairs, corr_iter):
                if pts_A.shape[0] >= int(min_num_matches):
                    raw_pair_corrs[(i, j)] = (pts_A, pts_B, cfs)
    finally:
        host_lru.clear()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    features, matches = merge_dense_matches_to_sfm_tracks(
        raw_pair_corrs,
        orig_sizes,
        merge_radius_px=cfg.merge_radius_px,
        masks=masks,
        min_num_matches=min_num_matches,
    )
    return features, matches, global_descs


__all__ = [
    "_load_romav2_cached",
    "_romav2_cached_nbytes",
    "_save_romav2_cached",
    "extract_and_match_romav2_collection",
    "merge_dense_matches_to_sfm_tracks",
    "sample_stratified_correspondences",
]

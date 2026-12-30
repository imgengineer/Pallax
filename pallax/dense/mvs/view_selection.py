"""Vectorized MVS source-view selection and sparse depth range estimation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from pallax.config import MVSConfig
from pallax.io.colmap import Reconstruction
from pallax.geometry.undistort import UndistortedView


def select_source_views_and_depth_ranges(
    rec: Reconstruction,
    views: Dict[int, UndistortedView],
    config: MVSConfig,
) -> Tuple[Dict[int, List[int]], Dict[int, Tuple[float, float]]]:
    """Select optimal source views and depth bounds per reference view from sparse SfM."""
    img_ids = sorted(views.keys())
    V = len(img_ids)
    if V == 0:
        return {}, {}
    img_ids_arr = np.asarray(img_ids, dtype=np.int64)
    R_row2 = np.stack([views[iid].R[2].astype(np.float32) for iid in img_ids], axis=0)
    tz_arr = np.array([float(views[iid].t[2]) for iid in img_ids], dtype=np.float32)
    centers_arr = np.stack(
        [(-views[iid].R.T @ views[iid].t).astype(np.float32) for iid in img_ids], axis=0
    )

    score_mat = np.zeros((V, V), dtype=np.float64)
    depths_by_idx: List[np.ndarray] = [np.empty((0,), dtype=np.float32) for _ in range(V)]

    pts_list = list(rec.points3D.values())
    n_pts = len(pts_list)
    if n_pts > 0:
        xyz_all = np.asarray([pt.xyz for pt in pts_list], dtype=np.float32).reshape(n_pts, 3)
        raw_lens = np.fromiter((len(pt.image_ids) for pt in pts_list), dtype=np.int32, count=n_pts)
        total_raw = int(raw_lens.sum())

        obs_v = np.empty((0,), dtype=np.int32)
        obs_p = np.empty((0,), dtype=np.int32)
        track_lens = np.zeros((n_pts,), dtype=np.int32)
        if total_raw > 0:
            all_raw_iids = np.fromiter(
                (iid for pt in pts_list for iid in pt.image_ids),
                dtype=np.int64,
                count=total_raw,
            )
            raw_p = np.repeat(np.arange(n_pts, dtype=np.int32), raw_lens)
            min_id = int(img_ids_arr[0])
            max_id = int(img_ids_arr[-1])
            if max_id - min_id <= 1_000_000:
                id_lut = np.full(max_id - min_id + 1, -1, dtype=np.int32)
                id_lut[img_ids_arr - min_id] = np.arange(V, dtype=np.int32)
                in_lut = (all_raw_iids >= min_id) & (all_raw_iids <= max_id)
                mapped = np.full(total_raw, -1, dtype=np.int32)
                mapped[in_lut] = id_lut[all_raw_iids[in_lut] - min_id]
            else:
                pos = np.searchsorted(img_ids_arr, all_raw_iids)
                in_b = pos < V
                hit = np.zeros(total_raw, dtype=bool)
                hit[in_b] = img_ids_arr[pos[in_b]] == all_raw_iids[in_b]
                mapped = np.where(hit, pos.astype(np.int32), np.int32(-1))

            keep_obs = mapped >= 0
            if np.any(keep_obs):
                obs_v = mapped[keep_obs]
                obs_p = raw_p[keep_obs]
                track_lens = np.bincount(obs_p, minlength=n_pts).astype(np.int32)

        if obs_v.size > 0:
            # 1. Vectorized camera-frame depths z = R[2] . X + t[2] for all observations
            obs_xyz = xyz_all[obs_p]
            zs_all = np.einsum("mi,mi->m", R_row2[obs_v], obs_xyz) + tz_arr[obs_v]
            pos_mask = np.isfinite(zs_all) & (zs_all > 1e-3)
            if np.any(pos_mask):
                v_pos = obs_v[pos_mask]
                z_pos = zs_all[pos_mask]
                order_v = np.argsort(v_pos, kind="mergesort")
                v_sorted = v_pos[order_v]
                z_sorted = z_pos[order_v]
                splits = np.searchsorted(v_sorted, np.arange(V + 1, dtype=np.int32))
                for v_idx in range(V):
                    s0, s1 = int(splits[v_idx]), int(splits[v_idx + 1])
                    if s1 > s0:
                        depths_by_idx[v_idx] = z_sorted[s0:s1]

            # 2. Vectorized unit viewing rays and pairwise triangulation-angle scores
            rays = obs_xyz - centers_arr[obs_v]
            ray_norms = np.linalg.norm(rays, axis=-1)
            ray_ok = (
                np.all(np.isfinite(rays), axis=-1)
                & np.isfinite(ray_norms)
                & (ray_norms >= 1e-6)
            )
            safe_norms = np.where(ray_ok, ray_norms, 1.0).astype(np.float32)
            unit_rays = np.where(ray_ok[:, None], rays / safe_norms[:, None], 0.0)

            starts = np.empty((n_pts,), dtype=np.int64)
            starts[0] = 0
            if n_pts > 1:
                np.cumsum(track_lens[:-1], out=starts[1:])

            min_ang = float(config.min_tri_angle_deg)
            max_ang = float(config.max_tri_angle_deg)
            chunk_pairs = 524_288
            score_flat = np.zeros((V * V,), dtype=np.float64)

            for L_val in np.unique(track_lens[track_lens >= 2]):
                L = int(L_val)
                t_starts = starts[track_lens == L]
                tri_a, tri_b = np.triu_indices(L, k=1)
                pairs_per_track = int(tri_a.size)
                tracks_per_chunk = max(1, chunk_pairs // max(pairs_per_track, 1))
                for s_off in range(0, t_starts.size, tracks_per_chunk):
                    ts = t_starts[s_off : s_off + tracks_per_chunk]
                    idx_a = (ts[:, None] + tri_a[None, :]).reshape(-1)
                    idx_b = (ts[:, None] + tri_b[None, :]).reshape(-1)
                    both_ok = ray_ok[idx_a] & ray_ok[idx_b]
                    if not np.any(both_ok):
                        continue
                    ia = idx_a[both_ok]
                    ib = idx_b[both_ok]
                    dots = np.clip(np.sum(unit_rays[ia] * unit_rays[ib], axis=-1), -1.0, 1.0)
                    ang_deg = np.degrees(np.arccos(dots))
                    in_rng = np.isfinite(ang_deg) & (ang_deg >= min_ang) & (ang_deg <= max_ang)
                    if not np.any(in_rng):
                        continue
                    ang_ok = ang_deg[in_rng].astype(np.float64)
                    sigma = np.where(ang_ok < 15.0, 5.0, 20.0)
                    w = np.exp(-0.5 * ((ang_ok - 15.0) / sigma) ** 2)
                    flat_pair = (
                        obs_v[ia[in_rng]].astype(np.int64) * V + obs_v[ib[in_rng]].astype(np.int64)
                    )
                    score_flat += np.bincount(flat_pair, weights=w, minlength=V * V)

            score_mat = score_flat.reshape(V, V)
            score_mat = score_mat + score_mat.T
            np.fill_diagonal(score_mat, 0.0)

    # Precompute pairwise camera center distances (V, V) and vectorize top-k source ordering
    diff_c = centers_arr[:, None, :] - centers_arr[None, :, :]
    dist_mat = np.linalg.norm(diff_c, axis=-1)

    src_views_map: Dict[int, List[int]] = {}
    depth_ranges: Dict[int, Tuple[float, float]] = {}
    k_src = max(1, config.num_src_images)
    k_eff = min(k_src, max(V - 1, 0))

    if k_eff > 0:
        score_clean = np.where(np.isfinite(score_mat), score_mat, 0.0)
        dist_clean = np.where(np.isfinite(dist_mat), dist_mat, np.inf)
        diag_idx = np.arange(V)
        score_clean[diag_idx, diag_idx] = -np.inf
        dist_clean[diag_idx, diag_idx] = np.inf
        # lexsort uses the last key as primary: descending score, ascending distance, stable tie-break
        order_all = np.lexsort((dist_clean, -score_clean), axis=1)[:, :k_eff]
        top_ids_all = img_ids_arr[order_all]
    else:
        top_ids_all = np.empty((V, 0), dtype=np.int64)

    for v_idx, iid in enumerate(img_ids):
        src_views_map[iid] = top_ids_all[v_idx].tolist()

        zs = depths_by_idx[v_idx]
        d_min = d_max = float("nan")
        if zs.size >= 5:
            z_lo = float(np.percentile(zs, config.depth_min_percentile))
            z_hi = float(np.percentile(zs, config.depth_max_percentile))
            if np.isfinite(z_lo) and np.isfinite(z_hi):
                d_min = max(1e-2, z_lo * (1.0 - float(config.depth_margin)))
                d_max = max(d_min + 0.1, z_hi * (1.0 + float(config.depth_margin)))
        if not (np.isfinite(d_min) and np.isfinite(d_max) and d_min > 0.0 and d_max > d_min):
            row_d = dist_mat[v_idx]
            ok_d = np.isfinite(row_d) & (row_d > 1e-6)
            ok_d[v_idx] = False
            if np.any(ok_d):
                med_b = float(np.median(row_d[ok_d]))
                d_min = max(1e-2, 0.2 * med_b)
                d_max = max(d_min + 0.1, 10.0 * med_b)
            else:
                d_min, d_max = 0.1, 100.0
        depth_ranges[iid] = (float(d_min), float(d_max))

    return src_views_map, depth_ranges

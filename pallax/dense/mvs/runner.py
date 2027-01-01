"""High-level PatchMatch MVS orchestration (uniform shared-bank GPU, grouped heterogeneous GPU, and Disk LRU)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import tempfile
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec
import numpy as np

from pallax.config import MVSConfig
from pallax.geometry.undistort import UndistortedView
from pallax.kernels.compilation import pallax_jit

from .io import DenseViewEstimate, DiskLRUArrayCache, load_view_mask
from .kernels import (
    _patchmatch_geom_group_batch_gpu,
    _patchmatch_geom_shared_scan_gpu,
    _patchmatch_geom_view_gpu,
    _patchmatch_photo_group_batch_gpu,
    _patchmatch_photo_shared_scan_gpu,
    _patchmatch_photo_view_gpu,
    _prepare_mvs_gray_bank_gpu,
)


@pallax_jit
def _make_prng_keys_batch(seeds: jnp.ndarray) -> jnp.ndarray:
    return jax.vmap(jax.random.key)(seeds)


def _resolve_view_masks(
    img_ids: List[int],
    views: Dict[int, UndistortedView],
    cfg: MVSConfig,
    masks: Optional[Dict[int, np.ndarray]],
) -> Dict[int, np.ndarray]:
    """Resolve optional per-view binary foreground masks from dict or directory."""
    view_masks: Dict[int, np.ndarray] = {}
    for iid in img_ids:
        v = views[iid]
        m_arr: Optional[np.ndarray] = None
        if masks is not None and iid in masks:
            m_arr = np.asarray(masks[iid], dtype=bool)
        elif cfg.mask_path:
            m_arr = load_view_mask(cfg.mask_path, v.name, v.height, v.width)
        if m_arr is not None:
            if m_arr.shape != (v.height, v.width):
                raise ValueError(
                    f"Mask shape {m_arr.shape} for view {iid} does not match view shape {(v.height, v.width)}"
                )
            view_masks[iid] = m_arr
    return view_masks


def _sanitize_gray_f32(gray: np.ndarray) -> np.ndarray:
    arr = np.asarray(gray, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return arr


def _sanitize_depth_ranges(
    img_ids: List[int],
    depth_ranges: Dict[int, Tuple[float, float]],
) -> Dict[int, Tuple[float, float]]:
    clean: Dict[int, Tuple[float, float]] = {}
    for iid in img_ids:
        raw = depth_ranges.get(iid, (0.1, 100.0))
        d_min = float(raw[0])
        d_max = float(raw[1])
        if not np.isfinite(d_min) or d_min <= 0.0:
            d_min = 0.1
        else:
            d_min = max(d_min, 1e-4)
        if not np.isfinite(d_max) or d_max <= d_min:
            d_max = max(d_min + 1e-3, d_min * 100.0 if d_min < 1.0 else d_min + 100.0)
        clean[iid] = (d_min, d_max)
    return clean


def _pack_view_rel_poses(
    ref_v: UndistortedView,
    src_ids: List[int],
    views: Dict[int, UndistortedView],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(src_K, R_rel, t_rel)`` arrays mapping reference camera frame into each source camera."""
    n_s = len(src_ids)
    src_K_np = np.empty((n_s, 3, 3), dtype=np.float32)
    R_rel_np = np.empty((n_s, 3, 3), dtype=np.float32)
    t_rel_np = np.empty((n_s, 3), dtype=np.float32)
    ref_RT = ref_v.R.T
    for k_s, s in enumerate(src_ids):
        sv = views[s]
        src_K_np[k_s] = sv.K
        R_rel = sv.R @ ref_RT
        R_rel_np[k_s] = R_rel
        t_rel_np[k_s] = sv.t - R_rel @ ref_v.t
    return src_K_np, R_rel_np, t_rel_np


def _pack_padded_src_arrays(
    src_ids: List[int],
    views: Dict[int, UndistortedView],
    get_array,
) -> np.ndarray:
    """Stack heterogeneous-resolution 2D source arrays into a zero-padded ``(S, Hs, Ws)`` float32 array."""
    if not src_ids:
        return np.zeros((0, 0, 0), dtype=np.float32)
    Hs = max(views[s].height for s in src_ids)
    Ws = max(views[s].width for s in src_ids)
    out = np.zeros((len(src_ids), Hs, Ws), dtype=np.float32)
    for k_s, s in enumerate(src_ids):
        sv = views[s]
        out[k_s, : sv.height, : sv.width] = get_array(s)
    return out


def _pack_src_hws_np(src_ids: List[int], views: Dict[int, UndistortedView]) -> Optional[np.ndarray]:
    """Return ``(S, 2)`` float32 ``[height, width]`` if source views differ in resolution, else ``None``."""
    if not src_ids:
        return None
    Hs = max(views[s].height for s in src_ids)
    Ws = max(views[s].width for s in src_ids)
    if all(views[s].height == Hs and views[s].width == Ws for s in src_ids):
        return None
    return np.asarray([[views[s].height, views[s].width] for s in src_ids], dtype=np.float32)


def _empty_mvs_arrays(H: int, W: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-depth, front-facing normal, max-cost arrays for views with no source views."""
    d_np = np.zeros((H, W), dtype=np.float32)
    n_np = np.zeros((H, W, 3), dtype=np.float32)
    n_np[..., 2] = -1.0
    c_np = np.full((H, W), 2.0, dtype=np.float32)
    return d_np, n_np, c_np


def _build_estimate(
    iid: int,
    d_arr: np.ndarray | jax.Array,
    n_arr: np.ndarray | jax.Array,
    c_arr: np.ndarray | jax.Array,
    depth_range: Tuple[float, float],
    src_ids: List[int],
    mask: Optional[np.ndarray],
) -> DenseViewEstimate:
    """Apply optional foreground mask and construct a ``DenseViewEstimate``."""
    if mask is not None:
        if isinstance(d_arr, np.ndarray):
            d_arr = np.where(mask, d_arr, np.float32(0.0))
            c_arr = np.where(mask, c_arr, np.float32(2.0))
        else:
            m_j = jax.device_put(mask)
            d_arr = jnp.where(m_j, d_arr, jnp.float32(0.0))
            c_arr = jnp.where(m_j, c_arr, jnp.float32(2.0))
    return DenseViewEstimate(
        image_id=iid,
        depth=d_arr,
        normal=n_arr,
        cost=c_arr,
        depth_min=depth_range[0],
        depth_max=depth_range[1],
        src_ids=list(src_ids),
    )


def _multiscale_schedule(H: int, W: int, cfg: MVSConfig) -> Tuple[bool, int, int]:
    num_iters = max(1, int(cfg.num_iterations))
    use_coarse = bool(cfg.multiscale and max(H, W) >= 240 and num_iters >= 3)
    coarse_iters = max(3, num_iters - 1) if use_coarse else 0
    if use_coarse and max(H, W) >= 1200:
        fine_iters = max(1, num_iters - 3)
    else:
        fine_iters = max(2, num_iters - 2) if use_coarse else num_iters
    return use_coarse, coarse_iters, fine_iters


def _resolve_ncc_sigma_spatial(cfg: MVSConfig, win_rad: int) -> np.float32:
    """Resolve COLMAP ``sigma_spatial <= 0`` convention to ``float(window_radius)``."""
    raw = float(cfg.ncc_sigma_spatial)
    if not np.isfinite(raw) or raw <= 0.0:
        return np.float32(float(win_rad))
    return np.float32(raw)


def _pad_chunk_np(arr_np: np.ndarray, target_n: int) -> np.ndarray:
    cur_n = arr_np.shape[0]
    if cur_n >= target_n:
        return arr_np
    return np.concatenate([arr_np, np.repeat(arr_np[-1:], target_n - cur_n, axis=0)], axis=0)


def _run_patchmatch_lru(
    img_ids: List[int],
    views: Dict[int, UndistortedView],
    src_views_map: Dict[int, List[int]],
    depth_ranges: Dict[int, Tuple[float, float]],
    view_masks: Dict[int, np.ndarray],
    cfg: MVSConfig,
    cache_dir: Optional[str | Path],
    verbose: bool,
    return_device_arrays: bool = False,
) -> Dict[int, DenseViewEstimate]:
    """Disk-backed LRU streaming path with 1-view async double-buffering (``cache_size_gb > 0``)."""
    max_bytes = max(int(cfg.cache_size_gb * (1024 ** 3)), 1024 * 1024)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="pallax_mvs_lru_") if cache_dir is None else None
    lru_root = Path(cache_dir) if cache_dir is not None else Path(tmp_ctx.name)
    win_rad = max(1, int(cfg.window_radius))
    win_step = max(1, int(cfg.window_step))
    top_k = max(1, int(cfg.top_k_views))
    sig_sp = _resolve_ncc_sigma_spatial(cfg, win_rad)
    sig_col = np.float32(cfg.ncc_sigma_color)
    g_w = np.float32(cfg.geom_consistency_weight)
    g_max = np.float32(cfg.geom_consistency_max_cost)
    cache: Optional[DiskLRUArrayCache] = None
    try:
        cache = DiskLRUArrayCache(lru_root, max_bytes=max_bytes)
        for iid in img_ids:
            cache.put(f"gray_{iid}", _sanitize_gray_f32(views[iid].gray))

        # Stage 1: Streamed Photometric PatchMatch with 1-view CPU/GPU async overlap
        pending_p = None

        def _drain_photo(item) -> None:
            p_iid, p_W, p_H, p_nsrc, d_est, n_est, c_est, med_j = item
            d_h, n_h, c_h, med_h = jax.device_get((d_est, n_est, c_est, med_j))
            cache.put(f"pd_{p_iid}", np.asarray(d_h, dtype=np.float32))
            cache.put(f"pn_{p_iid}", np.asarray(n_h, dtype=np.float32))
            cache.put(f"pc_{p_iid}", np.asarray(c_h, dtype=np.float32))
            if verbose:
                print(
                    f"[MVS Photo LRU] View {p_iid} ({p_W}x{p_H}, {p_nsrc} srcs): "
                    f"median_cost={float(med_h):.3f} (evict={cache.evictions})"
                )

        for idx, iid in enumerate(img_ids):
            ref_v = views[iid]
            src_ids = src_views_map.get(iid, [])
            d_min, d_max = depth_ranges[iid]
            H, W = ref_v.height, ref_v.width
            if not src_ids:
                if pending_p is not None:
                    _drain_photo(pending_p)
                    pending_p = None
                d_z, n_z, c_z = _empty_mvs_arrays(H, W)
                cache.put(f"pd_{iid}", d_z)
                cache.put(f"pn_{iid}", n_z)
                cache.put(f"pc_{iid}", c_z)
                continue
            src_g_np = _pack_padded_src_arrays(src_ids, views, lambda s: cache.get(f"gray_{s}"))
            src_K_np, R_rel_np, t_rel_np = _pack_view_rel_poses(ref_v, src_ids, views)
            src_hws_np = _pack_src_hws_np(src_ids, views)

            ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j = jax.device_put(
                (
                    np.asarray(cache.get(f"gray_{iid}"), dtype=np.float32),
                    np.asarray(ref_v.K, dtype=np.float32),
                    src_g_np,
                    src_K_np,
                    R_rel_np,
                    t_rel_np,
                    src_hws_np,
                )
            )
            key = jax.random.key(cfg.seed + idx * 1009)
            use_coarse, coarse_iters, fine_iters = _multiscale_schedule(H, W, cfg)
            d_est, n_est, c_est, med_j = _patchmatch_photo_view_gpu(
                ref_g_j,
                ref_K_j,
                src_g_j,
                src_K_j,
                R_rel_j,
                t_rel_j,
                np.float32(d_min),
                np.float32(d_max),
                sig_sp,
                sig_col,
                g_max,
                key,
                np.int32(coarse_iters),
                np.int32(fine_iters),
                win_rad,
                win_step,
                top_k,
                use_coarse,
                src_hws=src_hws_j,
            )
            if pending_p is not None:
                _drain_photo(pending_p)
            pending_p = (iid, W, H, len(src_ids), d_est, n_est, c_est, med_j)
        if pending_p is not None:
            _drain_photo(pending_p)

        # Stage 2: Streamed Geometric Consistency with 1-view async double-buffering
        out_prefix = "p"
        if cfg.geom_consistency and cfg.geom_consistency_iters > 0:
            out_prefix = "g"
            g_iters = np.int32(int(cfg.geom_consistency_iters))
            pending_g = None

            def _drain_geom(item) -> None:
                g_iid, d_est, n_est, c_est, med_j = item
                d_h, n_h, c_h, med_h = jax.device_get((d_est, n_est, c_est, med_j))
                cache.put(f"gd_{g_iid}", np.asarray(d_h, dtype=np.float32))
                cache.put(f"gn_{g_iid}", np.asarray(n_h, dtype=np.float32))
                cache.put(f"gc_{g_iid}", np.asarray(c_h, dtype=np.float32))
                if verbose:
                    print(f"[MVS Geom LRU]  View {g_iid}: refined median_cost={float(med_h):.3f}")

            for idx, iid in enumerate(img_ids):
                ref_v = views[iid]
                src_ids = src_views_map.get(iid, [])
                if not src_ids:
                    if pending_g is not None:
                        _drain_geom(pending_g)
                        pending_g = None
                    d_z, n_z, c_z = _empty_mvs_arrays(ref_v.height, ref_v.width)
                    cache.put(f"gd_{iid}", d_z)
                    cache.put(f"gn_{iid}", n_z)
                    cache.put(f"gc_{iid}", c_z)
                    continue
                d_min, d_max = depth_ranges[iid]
                src_g_np = _pack_padded_src_arrays(src_ids, views, lambda s: cache.get(f"gray_{s}"))
                src_d_np = _pack_padded_src_arrays(src_ids, views, lambda s: cache.get(f"pd_{s}"))
                src_K_np, R_rel_np, t_rel_np = _pack_view_rel_poses(ref_v, src_ids, views)
                src_hws_np = _pack_src_hws_np(src_ids, views)
                (
                    ref_g_j,
                    ref_K_j,
                    src_g_j,
                    src_K_j,
                    R_rel_j,
                    t_rel_j,
                    src_d_j,
                    pd_j,
                    pn_j,
                    src_hws_j,
                ) = jax.device_put(
                    (
                        np.asarray(cache.get(f"gray_{iid}"), dtype=np.float32),
                        np.asarray(ref_v.K, dtype=np.float32),
                        src_g_np,
                        src_K_np,
                        R_rel_np,
                        t_rel_np,
                        src_d_np,
                        np.asarray(cache.get(f"pd_{iid}"), dtype=np.float32),
                        np.asarray(cache.get(f"pn_{iid}"), dtype=np.float32),
                        src_hws_np,
                    )
                )
                key = jax.random.key(cfg.seed + 50000 + idx * 1009)
                d_est, n_est, c_est, med_j = _patchmatch_geom_view_gpu(
                    ref_g_j,
                    ref_K_j,
                    src_g_j,
                    src_K_j,
                    R_rel_j,
                    t_rel_j,
                    src_d_j,
                    pd_j,
                    pn_j,
                    np.float32(d_min),
                    np.float32(d_max),
                    sig_sp,
                    sig_col,
                    g_w,
                    g_max,
                    key,
                    g_iters,
                    win_rad,
                    win_step,
                    top_k,
                    src_hws=src_hws_j,
                )
                if pending_g is not None:
                    _drain_geom(pending_g)
                pending_g = (iid, d_est, n_est, c_est, med_j)
            if pending_g is not None:
                _drain_geom(pending_g)

        out: Dict[int, DenseViewEstimate] = {}
        for iid in img_ids:
            d_a = cache.get(f"{out_prefix}d_{iid}")
            n_a = cache.get(f"{out_prefix}n_{iid}")
            c_a = cache.get(f"{out_prefix}c_{iid}")
            est = _build_estimate(
                iid,
                d_a,
                n_a,
                c_a,
                depth_ranges[iid],
                src_views_map.get(iid, []),
                view_masks.get(iid),
            )
            if return_device_arrays:
                dj, nj, cj = jax.device_put((est.depth, est.normal, est.cost))
                est = DenseViewEstimate(
                    image_id=est.image_id,
                    depth=dj,
                    normal=nj,
                    cost=cj,
                    depth_min=est.depth_min,
                    depth_max=est.depth_max,
                    src_ids=est.src_ids,
                )
            out[iid] = est
        return out
    finally:
        if tmp_ctx is not None:
            if cache is not None:
                cache.close()
            tmp_ctx.cleanup()


def _run_patchmatch_uniform_batched(
    img_ids: List[int],
    views: Dict[int, UndistortedView],
    src_views_map: Dict[int, List[int]],
    depth_ranges: Dict[int, Tuple[float, float]],
    view_masks: Dict[int, np.ndarray],
    cfg: MVSConfig,
    verbose: bool,
    sharding: Optional[NamedSharding] = None,
    return_device_arrays: bool = False,
) -> Dict[int, DenseViewEstimate]:
    """Uniform-resolution shared-bank scanned GPU/SPMD path (zero S-way copies, zero concat spikes)."""
    V = len(img_ids)
    H0, W0 = views[img_ids[0]].height, views[img_ids[0]].width
    src_lens = [len(src_views_map[iid]) for iid in img_ids]
    S_max = max(src_lens)
    has_var_src = any(n_s != S_max for n_s in src_lens)
    zero_src_indices = [idx for idx, n_s in enumerate(src_lens) if n_s == 0]
    id_to_pos = {iid: idx for idx, iid in enumerate(img_ids)}
    win_rad = max(1, int(cfg.window_radius))
    win_step = max(1, int(cfg.window_step))
    top_k = max(1, int(cfg.top_k_views))

    if sharding is not None:
        axis_name = sharding.spec[0] if len(sharding.spec) > 0 and sharding.spec[0] is not None else "data"
        rep = NamedSharding(sharding.mesh, PartitionSpec())
        chunk_sh = NamedSharding(sharding.mesh, PartitionSpec(None, axis_name))
        n_dev = int(sharding.mesh.shape.get(axis_name, len(sharding.mesh.devices.flat)))
    else:
        rep = None
        chunk_sh = None
        n_dev = 1

    # Prepare host banks ONCE: poses are (V, ...), NOT S-times duplicated!
    all_grays_np = np.stack([_sanitize_gray_f32(views[iid].gray) for iid in img_ids], axis=0)
    all_Ks_np = np.stack([views[iid].K.astype(np.float32, copy=False) for iid in img_ids], axis=0)
    all_Rs_np = np.stack([views[iid].R.astype(np.float32, copy=False) for iid in img_ids], axis=0)
    all_ts_np = np.stack([views[iid].t.astype(np.float32, copy=False) for iid in img_ids], axis=0)

    ref_pos_all_np = np.arange(V, dtype=np.int32)
    src_pos_np = np.zeros((V, S_max), dtype=np.int32)
    src_valid_np = np.zeros((V, S_max), dtype=bool) if has_var_src else None
    d_mins_all_np = np.empty((V,), dtype=np.float32)
    d_maxs_all_np = np.empty((V,), dtype=np.float32)
    photo_seeds_np = np.empty((V,), dtype=np.int32)
    geom_seeds_np = np.empty((V,), dtype=np.int32)

    for idx, iid in enumerate(img_ids):
        d_min, d_max = depth_ranges[iid]
        d_mins_all_np[idx] = float(d_min)
        d_maxs_all_np[idx] = float(d_max)
        photo_seeds_np[idx] = int(cfg.seed + idx * 1009)
        geom_seeds_np[idx] = int(cfg.seed + 50000 + idx * 1009)
        s_ids = src_views_map[iid]
        n_s = len(s_ids)
        if n_s > 0:
            src_pos_np[idx, :n_s] = [id_to_pos[s] for s in s_ids]
            if src_valid_np is not None:
                src_valid_np[idx, :n_s] = True
                if n_s < S_max:
                    src_pos_np[idx, n_s:] = src_pos_np[idx, n_s - 1]
        elif src_valid_np is not None:
            src_pos_np[idx, :] = 0

    # VRAM-bounded chunk size B_v (rounded to multiple of n_dev for SPMD sharding; accounts for bilateral weights)
    win_side = 2 * win_rad + 1
    bytes_per_view = max(1, (64 + 4 * win_side * win_side + 8 * S_max) * H0 * W0)
    per_dev_cap = max(1, min(16, (512 * 1024 * 1024) // bytes_per_view))
    max_bv = per_dev_cap * n_dev
    V_pad_dev = ((V + n_dev - 1) // n_dev) * n_dev
    B_v = V_pad_dev if V_pad_dev <= max_bv else max_bv
    N_c = (V + B_v - 1) // B_v
    total_slots = N_c * B_v

    def _chunk_reshape(arr: np.ndarray) -> np.ndarray:
        padded = _pad_chunk_np(arr, total_slots)
        return padded.reshape((N_c, B_v) + arr.shape[1:])

    rp_c_np = _chunk_reshape(ref_pos_all_np)
    sp_c_np = _chunk_reshape(src_pos_np)
    dmin_c_np = _chunk_reshape(d_mins_all_np)
    dmax_c_np = _chunk_reshape(d_maxs_all_np)
    pseed_c_np = _chunk_reshape(photo_seeds_np)
    gseed_c_np = _chunk_reshape(geom_seeds_np)
    sv_c_np = _chunk_reshape(src_valid_np) if src_valid_np is not None else None

    # Upload all shared image/pose banks and chunk metadata ONCE (zero per-chunk H2D)
    run_stage2 = bool(cfg.geom_consistency and cfg.geom_consistency_iters > 0)
    if sharding is not None:
        all_grays_j, all_Ks_j, all_Rs_j, all_ts_j = jax.device_put(
            (all_grays_np, all_Ks_np, all_Rs_np, all_ts_np), rep
        )
        rp_j, sp_j, dmin_j, dmax_j, pseed_j = jax.device_put(
            (rp_c_np, sp_c_np, dmin_c_np, dmax_c_np, pseed_c_np), chunk_sh
        )
        gseed_j = jax.device_put(gseed_c_np, chunk_sh) if run_stage2 else None
        sv_j = jax.device_put(sv_c_np, chunk_sh) if sv_c_np is not None else None
    else:
        (
            all_grays_j,
            all_Ks_j,
            all_Rs_j,
            all_ts_j,
            rp_j,
            sp_j,
            dmin_j,
            dmax_j,
            pseed_j,
            gseed_j,
            sv_j,
        ) = jax.device_put(
            (
                all_grays_np,
                all_Ks_np,
                all_Rs_np,
                all_ts_np,
                rp_c_np,
                sp_c_np,
                dmin_c_np,
                dmax_c_np,
                pseed_c_np,
                gseed_c_np if run_stage2 else None,
                sv_c_np,
            )
        )

    use_coarse, coarse_iters, fine_iters = _multiscale_schedule(H0, W0, cfg)
    all_grays_c_j, all_g_coarse_j, all_g_coarse_c_j = _prepare_mvs_gray_bank_gpu(
        all_grays_j, use_coarse
    )
    sig_sp = _resolve_ncc_sigma_spatial(cfg, win_rad)
    sig_col = np.float32(cfg.ncc_sigma_color)
    g_max = np.float32(cfg.geom_consistency_max_cost)

    # Stage 1: Single-dispatch scanned Photometric PatchMatch across all chunks
    pd_chunks, pn_chunks, pc_chunks, pmed_chunks = _patchmatch_photo_shared_scan_gpu(
        all_grays_j,
        all_Ks_j,
        all_Rs_j,
        all_ts_j,
        rp_j,
        sp_j,
        dmin_j,
        dmax_j,
        pseed_j,
        sig_sp,
        sig_col,
        g_max,
        np.int32(coarse_iters),
        np.int32(fine_iters),
        win_rad,
        win_step,
        top_k,
        use_coarse,
        not run_stage2,
        all_grays_c=all_grays_c_j,
        all_g_coarse=all_g_coarse_j,
        all_g_coarse_c=all_g_coarse_c_j,
        src_valid_chunks=sv_j,
    )
    del all_g_coarse_j, all_g_coarse_c_j, pseed_j

    pd_flat_j = pd_chunks.reshape((total_slots, H0, W0))[:V]
    z_idx_j = (
        jax.device_put(np.asarray(zero_src_indices, dtype=np.int32), rep)
        if zero_src_indices
        else None
    )
    if z_idx_j is not None:
        if sharding is not None:
            pd_flat_j = jax.device_put(pd_flat_j, rep)
        pd_flat_j = pd_flat_j.at[z_idx_j].set(jnp.float32(0.0))

    pmed_flat_j = pmed_chunks.reshape((total_slots,))[:V]

    # Stage 2: Enqueue BEFORE any verbose host sync so GPU stays 100% saturated
    gmed_flat_j: Optional[jnp.ndarray] = None
    if run_stage2:
        pd_all_j = jax.device_put(pd_flat_j, rep) if sharding is not None else pd_flat_j
        del pd_chunks, pd_flat_j
        gd_chunks, gn_chunks, gc_chunks, gmed_chunks = _patchmatch_geom_shared_scan_gpu(
            all_grays_j,
            all_Ks_j,
            all_Rs_j,
            all_ts_j,
            rp_j,
            sp_j,
            pd_all_j,
            pn_chunks,
            dmin_j,
            dmax_j,
            gseed_j,
            sig_sp,
            sig_col,
            np.float32(cfg.geom_consistency_weight),
            g_max,
            np.int32(int(cfg.geom_consistency_iters)),
            win_rad,
            win_step,
            top_k,
            all_grays_c=all_grays_c_j,
            src_valid_chunks=sv_j,
        )
        del pd_all_j, all_grays_j, all_grays_c_j, pn_chunks, gseed_j
        final_d_j = gd_chunks.reshape((total_slots, H0, W0))[:V]
        final_n_j = gn_chunks.reshape((total_slots, H0, W0, 3))[:V]
        final_c_j = gc_chunks.reshape((total_slots, H0, W0))[:V]
        gmed_flat_j = gmed_chunks.reshape((total_slots,))[:V]
        del gd_chunks, gn_chunks, gc_chunks, gmed_chunks
    else:
        del all_grays_j, all_grays_c_j, pd_chunks
        final_d_j = pd_flat_j
        final_n_j = pn_chunks.reshape((total_slots, H0, W0, 3))[:V]
        assert pc_chunks is not None
        final_c_j = pc_chunks.reshape((total_slots, H0, W0))[:V]
        del pn_chunks, pc_chunks

    if z_idx_j is not None:
        if sharding is not None:
            final_d_j, final_n_j, final_c_j = jax.device_put((final_d_j, final_n_j, final_c_j), rep)
        empty_n_np = np.broadcast_to(
            np.array([0.0, 0.0, -1.0], dtype=np.float32), (len(zero_src_indices), H0, W0, 3)
        ).copy()
        empty_n = jax.device_put(empty_n_np, rep)
        final_d_j = final_d_j.at[z_idx_j].set(jnp.float32(0.0))
        final_n_j = final_n_j.at[z_idx_j].set(empty_n)
        final_c_j = final_c_j.at[z_idx_j].set(jnp.float32(2.0))

    tag = f" SPMD x{n_dev}" if n_dev > 1 else ""
    if verbose:
        if gmed_flat_j is not None:
            pmed_h, gmed_h = jax.device_get((pmed_flat_j, gmed_flat_j))
            pmed_np = np.asarray(pmed_h, dtype=np.float32)
            gmed_np = np.asarray(gmed_h, dtype=np.float32)
        else:
            pmed_np = np.asarray(jax.device_get(pmed_flat_j), dtype=np.float32)
            gmed_np = None
        for idx, iid in enumerate(img_ids):
            d_min, d_max = depth_ranges[iid]
            print(
                f"[MVS Photo{tag}] View {iid} ({W0}x{H0}, {src_lens[idx]} srcs, "
                f"d=[{d_min:.2f},{d_max:.2f}]): median_cost={float(pmed_np[idx]):.3f}"
            )
        if gmed_np is not None:
            for idx, iid in enumerate(img_ids):
                print(f"[MVS Geom{tag}]  View {iid}: refined median_cost={float(gmed_np[idx]):.3f}")

    if return_device_arrays:
        if sharding is not None:
            dev0 = jax.devices()[0]
            final_d_j, final_n_j, final_c_j = jax.device_put((final_d_j, final_n_j, final_c_j), dev0)
        return {
            iid: _build_estimate(
                iid,
                final_d_j[idx],
                final_n_j[idx],
                final_c_j[idx],
                depth_ranges[iid],
                src_views_map[iid],
                view_masks.get(iid),
            )
            for idx, iid in enumerate(img_ids)
        }

    d_all_np, n_all_np, c_all_np = jax.device_get((final_d_j, final_n_j, final_c_j))
    d_all_np = np.asarray(d_all_np, dtype=np.float32)
    n_all_np = np.asarray(n_all_np, dtype=np.float32)
    c_all_np = np.asarray(c_all_np, dtype=np.float32)
    return {
        iid: _build_estimate(
            iid,
            d_all_np[idx],
            n_all_np[idx],
            c_all_np[idx],
            depth_ranges[iid],
            src_views_map[iid],
            view_masks.get(iid),
        )
        for idx, iid in enumerate(img_ids)
    }


def _run_patchmatch_heterogeneous(
    img_ids: List[int],
    views: Dict[int, UndistortedView],
    src_views_map: Dict[int, List[int]],
    depth_ranges: Dict[int, Tuple[float, float]],
    view_masks: Dict[int, np.ndarray],
    cfg: MVSConfig,
    verbose: bool,
    return_device_arrays: bool = False,
) -> Dict[int, DenseViewEstimate]:
    """Resolution-grouped batched / single-view async GPU path for mixed-resolution datasets."""
    win_rad = max(1, int(cfg.window_radius))
    win_step = max(1, int(cfg.window_step))
    top_k = max(1, int(cfg.top_k_views))
    sig_sp = _resolve_ncc_sigma_spatial(cfg, win_rad)
    sig_col = np.float32(cfg.ncc_sigma_color)
    g_w = np.float32(cfg.geom_consistency_weight)
    g_max = np.float32(cfg.geom_consistency_max_cost)
    clean_grays = {iid: _sanitize_gray_f32(views[iid].gray) for iid in img_ids}
    iid_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}

    # Group views sharing (H, W, Hs, Ws, has_hetero_src) so mixed-res datasets batch via vmap
    groups: Dict[Tuple[int, int, int, int, bool], List[int]] = defaultdict(list)
    empty_iids: List[int] = []
    for iid in img_ids:
        ref_v = views[iid]
        src_ids = src_views_map.get(iid, [])
        if not src_ids:
            empty_iids.append(iid)
            continue
        Hs = max(views[s].height for s in src_ids)
        Ws = max(views[s].width for s in src_ids)
        has_hetero_src = any(views[s].height != Hs or views[s].width != Ws for s in src_ids)
        groups[(ref_v.height, ref_v.width, Hs, Ws, has_hetero_src)].append(iid)

    photo_depths: Dict[int, jnp.ndarray] = {}
    photo_normals: Dict[int, jnp.ndarray] = {}
    photo_costs: Dict[int, jnp.ndarray] = {}
    photo_meds: Dict[int, jnp.ndarray] = {}

    for iid in empty_iids:
        ref_v = views[iid]
        d_z, n_z, c_z = _empty_mvs_arrays(ref_v.height, ref_v.width)
        d_j, n_j, c_j = jax.device_put((d_z, n_z, c_z))
        photo_depths[iid] = d_j
        photo_normals[iid] = n_j
        photo_costs[iid] = c_j
        photo_meds[iid] = jnp.float32(2.0)

    # Cache packed metadata per group for Stage 2 reuse without re-uploading grayscale/poses
    group_packed: List[Tuple[Tuple[int, int, int, int, bool], List[int], int, bool, tuple]] = []

    for g_key, g_iids in groups.items():
        H, W, Hs, Ws, has_hetero_src = g_key
        use_coarse, coarse_iters, fine_iters = _multiscale_schedule(H, W, cfg)
        if len(g_iids) == 1:
            iid = g_iids[0]
            ref_v = views[iid]
            src_ids = src_views_map[iid]
            d_min, d_max = depth_ranges[iid]
            src_g_np = _pack_padded_src_arrays(src_ids, views, lambda s: clean_grays[s])
            src_K_np, R_rel_np, t_rel_np = _pack_view_rel_poses(ref_v, src_ids, views)
            src_hws_np = _pack_src_hws_np(src_ids, views)
            ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j = jax.device_put(
                (
                    clean_grays[iid],
                    np.asarray(ref_v.K, dtype=np.float32),
                    src_g_np,
                    src_K_np,
                    R_rel_np,
                    t_rel_np,
                    src_hws_np,
                )
            )
            key = jax.random.key(cfg.seed + iid_to_idx[iid] * 1009)
            d_est, n_est, c_est, med_j = _patchmatch_photo_view_gpu(
                ref_g_j,
                ref_K_j,
                src_g_j,
                src_K_j,
                R_rel_j,
                t_rel_j,
                np.float32(d_min),
                np.float32(d_max),
                sig_sp,
                sig_col,
                g_max,
                key,
                np.int32(coarse_iters),
                np.int32(fine_iters),
                win_rad,
                win_step,
                top_k,
                use_coarse,
                src_hws=src_hws_j,
            )
            photo_depths[iid] = d_est
            photo_normals[iid] = n_est
            photo_costs[iid] = c_est
            photo_meds[iid] = med_j
            group_packed.append(
                (g_key, g_iids, len(src_ids), False, (ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j))
            )
            continue

        G_n = len(g_iids)
        S_g = max(len(src_views_map[iid]) for iid in g_iids)
        has_var_s = any(len(src_views_map[iid]) != S_g for iid in g_iids)
        ref_g_np = np.stack([clean_grays[iid] for iid in g_iids], axis=0)
        ref_K_np = np.stack([views[iid].K.astype(np.float32, copy=False) for iid in g_iids], axis=0)
        src_g_np = np.zeros((G_n, S_g, Hs, Ws), dtype=np.float32)
        src_K_np = np.zeros((G_n, S_g, 3, 3), dtype=np.float32)
        R_rel_np = np.zeros((G_n, S_g, 3, 3), dtype=np.float32)
        t_rel_np = np.zeros((G_n, S_g, 3), dtype=np.float32)
        src_hws_np = np.zeros((G_n, S_g, 2), dtype=np.float32) if has_hetero_src else None
        src_valid_np = np.zeros((G_n, S_g), dtype=bool) if has_var_s else None
        d_mins_np = np.empty((G_n,), dtype=np.float32)
        d_maxs_np = np.empty((G_n,), dtype=np.float32)
        p_seeds_np = np.empty((G_n,), dtype=np.int32)

        for gi, iid in enumerate(g_iids):
            ref_v = views[iid]
            s_ids = src_views_map[iid]
            n_s = len(s_ids)
            d_mins_np[gi], d_maxs_np[gi] = depth_ranges[iid]
            p_seeds_np[gi] = int(cfg.seed + iid_to_idx[iid] * 1009)
            sK, rR, tR = _pack_view_rel_poses(ref_v, s_ids, views)
            src_K_np[gi, :n_s] = sK
            R_rel_np[gi, :n_s] = rR
            t_rel_np[gi, :n_s] = tR
            for ks, s in enumerate(s_ids):
                sv = views[s]
                src_g_np[gi, ks, : sv.height, : sv.width] = clean_grays[s]
                if src_hws_np is not None:
                    src_hws_np[gi, ks] = (sv.height, sv.width)
            if src_valid_np is not None:
                src_valid_np[gi, :n_s] = True
                if n_s < S_g:
                    src_K_np[gi, n_s:] = src_K_np[gi, n_s - 1]
                    R_rel_np[gi, n_s:] = R_rel_np[gi, n_s - 1]
                    t_rel_np[gi, n_s:] = t_rel_np[gi, n_s - 1]
                    if src_hws_np is not None:
                        src_hws_np[gi, n_s:] = src_hws_np[gi, n_s - 1]

        win_side = 2 * win_rad + 1
        bytes_per_view = max(1, (64 + 4 * win_side * win_side + 8 * S_g) * max(H * W, Hs * Ws))
        max_bv = max(1, min(16, (512 * 1024 * 1024) // bytes_per_view))
        B_v = G_n if G_n <= max_bv else max_bv

        ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j, src_valid_j = jax.device_put(
            (ref_g_np, ref_K_np, src_g_np, src_K_np, R_rel_np, t_rel_np, src_hws_np, src_valid_np)
        )
        for st in range(0, G_n, B_v):
            en = min(G_n, st + B_v)
            k_r = en - st
            dmn_j, dmx_j, ps_j = jax.device_put(
                (
                    _pad_chunk_np(d_mins_np[st:en], B_v),
                    _pad_chunk_np(d_maxs_np[st:en], B_v),
                    _pad_chunk_np(p_seeds_np[st:en], B_v),
                )
            )
            if k_r < B_v:
                pad_idx = jnp.concatenate([jnp.arange(st, en, dtype=jnp.int32), jnp.full((B_v - k_r,), en - 1, dtype=jnp.int32)])
                rg_b, rk_b = ref_g_j[pad_idx], ref_K_j[pad_idx]
                sg_b, sk_b, rr_b, tr_b = src_g_j[pad_idx], src_K_j[pad_idx], R_rel_j[pad_idx], t_rel_j[pad_idx]
                shw_b = src_hws_j[pad_idx] if src_hws_j is not None else None
                sv_b = src_valid_j[pad_idx] if src_valid_j is not None else None
            else:
                rg_b, rk_b = ref_g_j[st:en], ref_K_j[st:en]
                sg_b, sk_b, rr_b, tr_b = src_g_j[st:en], src_K_j[st:en], R_rel_j[st:en], t_rel_j[st:en]
                shw_b = src_hws_j[st:en] if src_hws_j is not None else None
                sv_b = src_valid_j[st:en] if src_valid_j is not None else None
            pd_c, pn_c, pc_c, pmed_c = _patchmatch_photo_group_batch_gpu(
                rg_b,
                rk_b,
                sg_b,
                sk_b,
                rr_b,
                tr_b,
                dmn_j,
                dmx_j,
                sig_sp,
                sig_col,
                g_max,
                ps_j,
                np.int32(coarse_iters),
                np.int32(fine_iters),
                win_rad,
                win_step,
                top_k,
                use_coarse,
                src_hws_b=shw_b,
                src_valid_b=sv_b,
            )
            for loc_i in range(k_r):
                iid = g_iids[st + loc_i]
                photo_depths[iid] = pd_c[loc_i]
                photo_normals[iid] = pn_c[loc_i]
                photo_costs[iid] = pc_c[loc_i]
                photo_meds[iid] = pmed_c[loc_i]

        group_packed.append(
            (
                g_key,
                g_iids,
                S_g,
                has_var_s,
                (ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j, src_valid_j, d_mins_np, d_maxs_np, B_v),
            )
        )

    final_depths, final_normals, final_costs = photo_depths, photo_normals, photo_costs
    geom_meds: Optional[Dict[int, jnp.ndarray]] = None

    if cfg.geom_consistency and cfg.geom_consistency_iters > 0:
        g_iters = np.int32(int(cfg.geom_consistency_iters))
        geom_depths: Dict[int, jnp.ndarray] = {}
        geom_normals: Dict[int, jnp.ndarray] = {}
        geom_costs: Dict[int, jnp.ndarray] = {}
        geom_meds = {}

        for iid in empty_iids:
            geom_depths[iid] = photo_depths[iid]
            geom_normals[iid] = photo_normals.pop(iid)
            geom_costs[iid] = photo_costs[iid]
            geom_meds[iid] = photo_meds[iid]

        for g_key, g_iids, S_g, _has_var_s, payload in group_packed:
            _H, _W, Hs, Ws, _has_hetero_src = g_key
            if len(g_iids) == 1:
                iid = g_iids[0]
                src_ids = src_views_map[iid]
                d_min, d_max = depth_ranges[iid]
                ref_g_j, ref_K_j, src_g_j, src_K_j, R_rel_j, t_rel_j, src_hws_j = payload
                src_d_list = []
                for s in src_ids:
                    dm = photo_depths[s]
                    if dm.shape[0] != Hs or dm.shape[1] != Ws:
                        dm = jnp.pad(dm, ((0, Hs - dm.shape[0]), (0, Ws - dm.shape[1])))
                    src_d_list.append(dm)
                src_d = jnp.stack(src_d_list, axis=0)
                key = jax.random.key(cfg.seed + 50000 + iid_to_idx[iid] * 1009)
                d_est, n_est, c_est, med_j = _patchmatch_geom_view_gpu(
                    ref_g_j,
                    ref_K_j,
                    src_g_j,
                    src_K_j,
                    R_rel_j,
                    t_rel_j,
                    src_d,
                    photo_depths[iid],
                    photo_normals.pop(iid),
                    np.float32(d_min),
                    np.float32(d_max),
                    sig_sp,
                    sig_col,
                    g_w,
                    g_max,
                    key,
                    g_iters,
                    win_rad,
                    win_step,
                    top_k,
                    src_hws=src_hws_j,
                )
                geom_depths[iid] = d_est
                geom_normals[iid] = n_est
                geom_costs[iid] = c_est
                geom_meds[iid] = med_j
                continue

            (
                ref_g_j,
                ref_K_j,
                src_g_j,
                src_K_j,
                R_rel_j,
                t_rel_j,
                src_hws_j,
                src_valid_j,
                d_mins_np,
                d_maxs_np,
                B_v,
            ) = payload
            G_n = len(g_iids)
            g_seeds_np = np.array([cfg.seed + 50000 + iid_to_idx[iid] * 1009 for iid in g_iids], dtype=np.int32)
            for st in range(0, G_n, B_v):
                en = min(G_n, st + B_v)
                k_r = en - st
                chunk_iids = g_iids[st:en]
                # Assemble batched source depths & Stage-1 initial depths/normals on device
                sd_rows = []
                id_rows = []
                in_rows = []
                for iid in chunk_iids:
                    s_ids = src_views_map[iid]
                    row_sd = []
                    for s in s_ids:
                        dm = photo_depths[s]
                        if dm.shape[0] != Hs or dm.shape[1] != Ws:
                            dm = jnp.pad(dm, ((0, Hs - dm.shape[0]), (0, Ws - dm.shape[1])))
                        row_sd.append(dm)
                    while len(row_sd) < S_g:
                        row_sd.append(row_sd[-1])
                    sd_rows.append(jnp.stack(row_sd, axis=0))
                    id_rows.append(photo_depths[iid])
                    in_rows.append(photo_normals.pop(iid))
                while len(sd_rows) < B_v:
                    sd_rows.append(sd_rows[-1])
                    id_rows.append(id_rows[-1])
                    in_rows.append(in_rows[-1])
                sd_b = jnp.stack(sd_rows, axis=0)
                id_b = jnp.stack(id_rows, axis=0)
                in_b = jnp.stack(in_rows, axis=0)

                dmn_j, dmx_j, gs_j = jax.device_put(
                    (
                        _pad_chunk_np(d_mins_np[st:en], B_v),
                        _pad_chunk_np(d_maxs_np[st:en], B_v),
                        _pad_chunk_np(g_seeds_np[st:en], B_v),
                    )
                )
                if k_r < B_v:
                    pad_idx = jnp.concatenate([jnp.arange(st, en, dtype=jnp.int32), jnp.full((B_v - k_r,), en - 1, dtype=jnp.int32)])
                    rg_b, rk_b = ref_g_j[pad_idx], ref_K_j[pad_idx]
                    sg_b, sk_b, rr_b, tr_b = src_g_j[pad_idx], src_K_j[pad_idx], R_rel_j[pad_idx], t_rel_j[pad_idx]
                    shw_b = src_hws_j[pad_idx] if src_hws_j is not None else None
                    sv_b = src_valid_j[pad_idx] if src_valid_j is not None else None
                else:
                    rg_b, rk_b = ref_g_j[st:en], ref_K_j[st:en]
                    sg_b, sk_b, rr_b, tr_b = src_g_j[st:en], src_K_j[st:en], R_rel_j[st:en], t_rel_j[st:en]
                    shw_b = src_hws_j[st:en] if src_hws_j is not None else None
                    sv_b = src_valid_j[st:en] if src_valid_j is not None else None

                gd_c, gn_c, gc_c, gmed_c = _patchmatch_geom_group_batch_gpu(
                    rg_b,
                    rk_b,
                    sg_b,
                    sk_b,
                    rr_b,
                    tr_b,
                    sd_b,
                    id_b,
                    in_b,
                    dmn_j,
                    dmx_j,
                    sig_sp,
                    sig_col,
                    g_w,
                    g_max,
                    gs_j,
                    g_iters,
                    win_rad,
                    win_step,
                    top_k,
                    src_hws_b=shw_b,
                    src_valid_b=sv_b,
                )
                for loc_i, iid in enumerate(chunk_iids):
                    geom_depths[iid] = gd_c[loc_i]
                    geom_normals[iid] = gn_c[loc_i]
                    geom_costs[iid] = gc_c[loc_i]
                    geom_meds[iid] = gmed_c[loc_i]

        final_depths, final_normals, final_costs = geom_depths, geom_normals, geom_costs

    if verbose:
        if geom_meds is not None:
            photo_meds_h, geom_meds_h = jax.device_get((photo_meds, geom_meds))
        else:
            photo_meds_h = jax.device_get(photo_meds)
            geom_meds_h = None
        for iid in img_ids:
            ref_v = views[iid]
            d_min, d_max = depth_ranges[iid]
            print(
                f"[MVS Photo] View {iid} ({ref_v.width}x{ref_v.height}, {len(src_views_map.get(iid, []))} srcs, "
                f"d=[{d_min:.2f},{d_max:.2f}]): median_cost={float(photo_meds_h[iid]):.3f}"
            )
        if geom_meds_h is not None:
            for iid in img_ids:
                print(f"[MVS Geom]  View {iid}: refined median_cost={float(geom_meds_h[iid]):.3f}")

    if return_device_arrays:
        return {
            iid: _build_estimate(
                iid,
                final_depths[iid],
                final_normals[iid],
                final_costs[iid],
                depth_ranges[iid],
                src_views_map.get(iid, []),
                view_masks.get(iid),
            )
            for iid in img_ids
        }

    depths_h, normals_h, costs_h = jax.device_get((final_depths, final_normals, final_costs))
    return {
        iid: _build_estimate(
            iid,
            np.asarray(depths_h[iid], dtype=np.float32),
            np.asarray(normals_h[iid], dtype=np.float32),
            np.asarray(costs_h[iid], dtype=np.float32),
            depth_ranges[iid],
            src_views_map.get(iid, []),
            view_masks.get(iid),
        )
        for iid in img_ids
    }


def run_patchmatch_mvs(
    views: Dict[int, UndistortedView],
    src_views_map: Dict[int, List[int]],
    depth_ranges: Dict[int, Tuple[float, float]],
    config: MVSConfig | None = None,
    masks: Optional[Dict[int, np.ndarray]] = None,
    cache_dir: Optional[str | Path] = None,
    verbose: bool = True,
    *,
    sharding: Optional[NamedSharding] = None,
    return_device_arrays: bool = False,
) -> Dict[int, DenseViewEstimate]:
    """Run two-stage (Photometric + Geometric Consistency) JAX-CUDA PatchMatch MVS.

    When ``config.cache_size_gb > 0``, streams grayscale/depth/normal maps through a
    bounded-memory ``DiskLRUArrayCache`` with 1-view async double-buffering so 500+ high-res
    views run without OOM. Supports optional per-view foreground masks via ``config.mask_path``
    or ``masks``, optional multi-device SPMD ``sharding`` (``NamedSharding(mesh, P("data"))``),
    and optional ``return_device_arrays=True`` to keep depth/normal/cost resident on GPU for
    zero-copy chaining into ``fuse_dense_views``.
    """
    cfg = config or MVSConfig()
    img_ids = sorted(views.keys())
    if not img_ids:
        return {}
    clean_src_map = {
        iid: [s for s in src_views_map.get(iid, []) if s in views and s != iid]
        for iid in img_ids
    }
    clean_ranges = _sanitize_depth_ranges(img_ids, depth_ranges)
    view_masks = _resolve_view_masks(img_ids, views, cfg, masks)

    if cfg.cache_size_gb > 0.0:
        return _run_patchmatch_lru(
            img_ids,
            views,
            clean_src_map,
            clean_ranges,
            view_masks,
            cfg,
            cache_dir,
            verbose,
            return_device_arrays=return_device_arrays,
        )

    V = len(img_ids)
    H0, W0 = views[img_ids[0]].height, views[img_ids[0]].width
    S_max = max((len(clean_src_map.get(iid, ())) for iid in img_ids), default=0)
    uniform_res = (
        V >= 2
        and S_max >= 1
        and all(views[iid].height == H0 and views[iid].width == W0 for iid in img_ids)
    )
    if uniform_res:
        return _run_patchmatch_uniform_batched(
            img_ids,
            views,
            clean_src_map,
            clean_ranges,
            view_masks,
            cfg,
            verbose,
            sharding=sharding,
            return_device_arrays=return_device_arrays,
        )
    return _run_patchmatch_heterogeneous(
        img_ids,
        views,
        clean_src_map,
        clean_ranges,
        view_masks,
        cfg,
        verbose,
        return_device_arrays=return_device_arrays,
    )

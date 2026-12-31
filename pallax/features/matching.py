"""Pure JAX-CUDA feature matchers covering all official COLMAP matching modes.

Supports:
  - ``exhaustive_matcher``: all N*(N-1)/2 pairs via bucketed cuBLAS SGEMM
  - ``sequential_matcher``: sliding window + quadratic overlap + GPU visual loop closure
  - ``vocab_tree_matcher``: GPU K-means visual vocabulary + TF-IDF BoW top-K retrieval
  - ``spatial_matcher``: GPS (WGS84 -> ENU) / Cartesian pose-prior KNN pairing
  - ``transitive_matcher``: 2-hop correspondence graph expansion (A-B & B-C -> A-C)
  - ``guided_match_descriptors``: epipolar (F) or homography (H) constrained GPU rematching
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import struct
from typing import Dict, List, Optional, Sequence, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array, pad_with_mask
from pallax.kernels.compilation import pallax_jit
from pallax.config import MatchConfig
from pallax.data.exif import wgs84_to_enu
from pallax.features.sift import ImageFeatures
from pallax.kernels.mosaic import mosaic_match_descriptors_top2
from pallax.kernels.runtime import is_gpu_backend


def _gpu_matmul_precision():
    """Use FP16 Tensor Cores + FP32 accumulation on NVIDIA GPU (JAX 201/precision.html)."""
    if is_gpu_backend():
        return jax.lax.DotAlgorithmPreset.F16_F16_F32
    return None


def _match_descriptors_core(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_fp16_tc: bool = False,
    use_mosaic: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU mutual nearest-neighbor + Lowe ratio test on bucket-padded descriptors."""
    if use_mosaic:
        nn12, top1_sim, top2_sim, nn21 = mosaic_match_descriptors_top2(
            desc1, desc2, valid1, valid2, cross_check=cross_check, use_fp16_tc=use_fp16_tc
        )
    else:
        prec = jax.lax.DotAlgorithmPreset.F16_F16_F32 if use_fp16_tc else None
        sim = jnp.matmul(desc1, desc2.T, precision=prec)  # (B1, B2)
        pair_valid = valid1[:, None] & valid2[None, :]
        sim_masked = jnp.where(pair_valid, sim, -2.0)

        top2_sim_pair, top2_idx = jax.lax.top_k(sim_masked, k=2)
        nn12 = top2_idx[:, 0].astype(jnp.int32)
        top1_sim = top2_sim_pair[:, 0]
        top2_sim = top2_sim_pair[:, 1]
        nn21 = jnp.argmax(sim_masked, axis=0).astype(jnp.int32) if cross_check else None

    d1 = jnp.sqrt(jnp.maximum(2.0 - 2.0 * top1_sim, 0.0))
    d2 = jnp.sqrt(jnp.maximum(2.0 - 2.0 * top2_sim, 0.0))

    ratio_ok = d1 <= max_ratio * jnp.maximum(d2, 1e-8)
    dist_ok = d1 <= max_distance
    valid = valid1 & ratio_ok & dist_ok & (top1_sim > -1.5)

    if cross_check:
        idx1 = jnp.arange(desc1.shape[0], dtype=jnp.int32)
        mutual = valid2[nn12] & (nn21[nn12] == idx1)
        valid = valid & mutual

    return nn12.astype(jnp.int32), valid, d1


@pallax_jit(autotune=True, static_argnames=("cross_check", "use_fp16_tc", "use_mosaic"))
def _match_descriptors_jax(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_fp16_tc: bool = False,
    use_mosaic: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return _match_descriptors_core(
        desc1, desc2, valid1, valid2, max_ratio, max_distance, cross_check, use_fp16_tc, use_mosaic
    )


@pallax_jit(static_argnames=("use_fp16_tc",))
def _normalize_desc_bank_gpu(
    d_bank_raw: jnp.ndarray,
    v_bank_raw: jnp.ndarray,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Sanitize non-finite rows, L2-normalize, and optionally cast descriptor bank to FP16 on GPU."""
    d_f32 = d_bank_raw.astype(jnp.float32)
    fin = v_bank_raw & jnp.all(jnp.isfinite(d_f32), axis=-1)
    d_safe = jnp.where(fin[:, :, None], d_f32, jnp.float32(0.0))
    norms = jnp.maximum(jnp.linalg.norm(d_safe, axis=-1, keepdims=True), jnp.float32(1e-8))
    d_norm = jnp.where(fin[:, :, None], d_safe / norms, jnp.float32(0.0))
    out_dtype = jnp.float16 if use_fp16_tc else jnp.float32
    return d_norm.astype(out_dtype), fin


@pallax_jit(autotune=True, static_argnames=("cross_check", "use_fp16_tc", "use_mosaic"))
def _match_pair_chunk_jax(
    descs1_bank: jnp.ndarray,
    valids1_bank: jnp.ndarray,
    descs2_bank: jnp.ndarray,
    valids2_bank: jnp.ndarray,
    idx1_c: jnp.ndarray,
    idx2_c: jnp.ndarray,
    n_real: jnp.ndarray,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_fp16_tc: bool = False,
    use_mosaic: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Match up to ``chunk_pairs`` pairs inside a single compiled ``fori_loop(0, n_real)``.

    Executes only the ``n_real`` active pairs (zero wasted dummy-pair compute on partial chunks)
    while maintaining one fixed static output shape ``(chunk_pairs, B1)`` for zero recompiles.
    """
    chunk_n = int(idx1_c.shape[0])
    B1 = int(descs1_bank.shape[1])
    nn12_init = jnp.zeros((chunk_n, B1), dtype=jnp.int32)
    valid_init = jnp.zeros((chunk_n, B1), dtype=bool)
    n_lim = jnp.clip(jnp.asarray(n_real, dtype=jnp.int32), jnp.int32(0), jnp.int32(chunk_n))

    def _body(k, state):
        nn12_out, valid_out = state
        a = idx1_c[k]
        b = idx2_c[k]
        nn12, valid, _d1 = _match_descriptors_core(
            descs1_bank[a],
            descs2_bank[b],
            valids1_bank[a],
            valids2_bank[b],
            max_ratio,
            max_distance,
            cross_check,
            use_fp16_tc,
            use_mosaic,
        )
        return (nn12_out.at[k].set(nn12.astype(jnp.int32)), valid_out.at[k].set(valid))

    return jax.lax.fori_loop(jnp.int32(0), n_lim, _body, (nn12_init, valid_init))


def _pairwise_geom_error_sq(
    pts1: jnp.ndarray,
    pts2: jnp.ndarray,
    geom_mat: jnp.ndarray,
    *,
    use_homography: bool,
) -> jnp.ndarray:
    """Pairwise ``(B1, B2)`` squared symmetric transfer (H) or Sampson (F) error matrix."""
    B1, B2 = pts1.shape[0], pts2.shape[0]
    p1_h = jnp.concatenate([pts1, jnp.ones((B1, 1), dtype=pts1.dtype)], axis=-1)
    p2_h = jnp.concatenate([pts2, jnp.ones((B2, 1), dtype=pts2.dtype)], axis=-1)

    if use_homography:
        det_h = jnp.linalg.det(geom_mat)
        h_ok = jnp.all(jnp.isfinite(geom_mat)) & jnp.isfinite(det_h) & (jnp.abs(det_h) > 1e-12)
        H_safe = jnp.where(h_ok, geom_mat, jnp.eye(3, dtype=geom_mat.dtype))
        H_inv = jnp.linalg.inv(H_safe)
        Hp1 = p1_h @ H_safe.T
        hp1_ok = jnp.abs(Hp1[:, 2]) > 1e-9
        Hp1_xy = Hp1[:, :2] / jnp.where(hp1_ok[:, None], Hp1[:, 2:3], 1.0)
        diff_fwd = Hp1_xy[:, None, :] - pts2[None, :, :]
        err_fwd = jnp.sum(diff_fwd * diff_fwd, axis=-1)

        Hinv_p2 = p2_h @ H_inv.T
        hp2_ok = jnp.abs(Hinv_p2[:, 2]) > 1e-9
        Hinv_p2_xy = Hinv_p2[:, :2] / jnp.where(hp2_ok[:, None], Hinv_p2[:, 2:3], 1.0)
        diff_bwd = pts1[:, None, :] - Hinv_p2_xy[None, :, :]
        err_bwd = jnp.sum(diff_bwd * diff_bwd, axis=-1)
        return jnp.where(
            h_ok & hp1_ok[:, None] & hp2_ok[None, :],
            0.5 * (err_fwd + err_bwd),
            jnp.inf,
        )

    # Scale-invariant pairwise Sampson distance matrix (B1, B2) for Fundamental matrix F
    f_max = jnp.max(jnp.abs(geom_mat))
    f_ok = jnp.all(jnp.isfinite(geom_mat)) & (f_max > jnp.asarray(1e-30, dtype=geom_mat.dtype))
    F_s = jnp.where(
        f_ok,
        geom_mat / jnp.where(f_ok, f_max, jnp.asarray(1.0, dtype=geom_mat.dtype)),
        jnp.zeros_like(geom_mat),
    )
    Fp1 = p1_h @ F_s.T  # (B1, 3)
    Ftp2 = p2_h @ F_s  # (B2, 3)
    num = jnp.matmul(Fp1, p2_h.T)  # (B1, B2)
    denom = (
        (Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2)[:, None]
        + (Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2)[None, :]
    )
    err_raw = (num * num) / jnp.maximum(denom, jnp.asarray(1e-24, dtype=pts1.dtype))
    return jnp.where(f_ok & jnp.isfinite(err_raw), err_raw, jnp.inf)


@pallax_jit(autotune=True, static_argnames=("cross_check", "use_homography", "use_fp16_tc"))
def _guided_match_jax(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    pts1: jnp.ndarray,
    pts2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    geom_mat: jnp.ndarray,
    max_geom_error_sq: float,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_homography: bool,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Epipolar (F) or Homography (H) geometry-constrained GPU matching (COLMAP guided_matching)."""
    B1 = pts1.shape[0]
    geom_err_sq = _pairwise_geom_error_sq(pts1, pts2, geom_mat, use_homography=use_homography)
    geom_ok = valid1[:, None] & valid2[None, :] & (geom_err_sq <= max_geom_error_sq)
    prec = jax.lax.DotAlgorithmPreset.F16_F16_F32 if use_fp16_tc else None
    sim = jnp.matmul(desc1, desc2.T, precision=prec)
    sim_masked = jnp.where(geom_ok & jnp.isfinite(sim), sim, -2.0)

    top2_sim, top2_idx = jax.lax.top_k(sim_masked, k=2)
    nn12 = top2_idx[:, 0]
    d1 = jnp.sqrt(jnp.maximum(2.0 - 2.0 * top2_sim[:, 0], 0.0))
    # If only 1 geometric candidate exists (top2_sim[:, 1] == -2.0), ratio test automatically passes
    has_second = top2_sim[:, 1] > -1.5
    d2 = jnp.sqrt(jnp.maximum(2.0 - 2.0 * jnp.maximum(top2_sim[:, 1], -1.0), 0.0))

    ratio_ok = (~has_second) | (d1 <= max_ratio * jnp.maximum(d2, 1e-8))
    dist_ok = d1 <= max_distance
    valid = valid1 & (top2_sim[:, 0] > -1.5) & ratio_ok & dist_ok

    if cross_check:
        nn21 = jnp.argmax(sim_masked, axis=0)
        idx1 = jnp.arange(B1, dtype=jnp.int32)
        valid = valid & valid2[nn12] & (nn21[nn12] == idx1)

    return nn12, valid


@pallax_jit(autotune=True, static_argnames=("use_homography", "use_fp16_tc"))
def _guided_match_tile_jax(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    pts1: jnp.ndarray,
    pts2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    geom_mat: jnp.ndarray,
    max_geom_error_sq: float,
    use_homography: bool,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute top-2 row matches and top-1 col matches for one bounded tile (prevents large-N OOM)."""
    geom_err_sq = _pairwise_geom_error_sq(pts1, pts2, geom_mat, use_homography=use_homography)
    geom_ok = valid1[:, None] & valid2[None, :] & (geom_err_sq <= max_geom_error_sq)
    prec = jax.lax.DotAlgorithmPreset.F16_F16_F32 if use_fp16_tc else None
    sim = jnp.matmul(desc1, desc2.T, precision=prec)
    sim_masked = jnp.where(geom_ok & jnp.isfinite(sim), sim, -2.0)
    top2_sim, top2_idx = jax.lax.top_k(sim_masked, k=2)
    col_idx = jnp.argmax(sim_masked, axis=0).astype(jnp.int32)
    col_sim = jnp.max(sim_masked, axis=0)
    return top2_sim[:, 0], top2_sim[:, 1], top2_idx[:, 0].astype(jnp.int32), col_sim, col_idx


@pallax_jit(autotune=True, static_argnames=("cross_check", "use_homography", "use_fp16_tc"))
def _guided_match_tiled_gpu(
    d1_tiles: jnp.ndarray,
    d2_tiles: jnp.ndarray,
    p1_tiles: jnp.ndarray,
    p2_tiles: jnp.ndarray,
    v1_tiles: jnp.ndarray,
    v2_tiles: jnp.ndarray,
    geom_mat: jnp.ndarray,
    max_geom_error_sq: float,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_homography: bool,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Single-launch VRAM-bounded tiled guided matcher on GPU (1 H2D, 1 D2H, 0 per-tile syncs)."""
    nt1, tile = int(d1_tiles.shape[0]), int(d1_tiles.shape[1])
    nt2 = int(d2_tiles.shape[0])
    neg2 = jnp.float32(-2.0)

    init_b1s = jnp.full((nt1, tile), neg2, dtype=jnp.float32)
    init_s1s = jnp.full((nt1, tile), neg2, dtype=jnp.float32)
    init_b1i = jnp.zeros((nt1, tile), dtype=jnp.int32)
    init_b2s = jnp.full((nt2, tile), neg2, dtype=jnp.float32)
    init_b2i = jnp.zeros((nt2, tile), dtype=jnp.int32)

    def _outer_ti(ti, state):
        b1s_all, s1s_all, b1i_all, b2s_all, b2i_all = state
        d1_i = d1_tiles[ti]
        p1_i = p1_tiles[ti]
        v1_i = v1_tiles[ti]
        i0 = jnp.asarray(ti, dtype=jnp.int32) * jnp.int32(tile)

        def _inner_tj(tj, inner_st):
            cur_b1, cur_s1, cur_i1, b2s, b2i = inner_st
            r1_s, r2_s, r1_i, c_s, c_i = _guided_match_tile_jax(
                d1_i,
                d2_tiles[tj],
                p1_i,
                p2_tiles[tj],
                v1_i,
                v2_tiles[tj],
                geom_mat,
                max_geom_error_sq,
                use_homography,
                use_fp16_tc,
            )
            j0 = jnp.asarray(tj, dtype=jnp.int32) * jnp.int32(tile)
            better = r1_s > cur_b1
            next_s1 = jnp.where(better, jnp.maximum(cur_b1, r2_s), jnp.maximum(cur_s1, r1_s))
            next_b1 = jnp.where(better, r1_s, cur_b1)
            next_i1 = jnp.where(better, r1_i.astype(jnp.int32) + j0, cur_i1)

            old_c_s = b2s[tj]
            old_c_i = b2i[tj]
            better_c = c_s > old_c_s
            b2s = b2s.at[tj].set(jnp.where(better_c, c_s, old_c_s))
            b2i = b2i.at[tj].set(jnp.where(better_c, c_i.astype(jnp.int32) + i0, old_c_i))
            return (next_b1, next_s1, next_i1, b2s, b2i)

        fin_b1, fin_s1, fin_i1, b2s_all, b2i_all = jax.lax.fori_loop(
            0,
            nt2,
            _inner_tj,
            (b1s_all[ti], s1s_all[ti], b1i_all[ti], b2s_all, b2i_all),
        )
        return (
            b1s_all.at[ti].set(fin_b1),
            s1s_all.at[ti].set(fin_s1),
            b1i_all.at[ti].set(fin_i1),
            b2s_all,
            b2i_all,
        )

    b1s_f, s1s_f, b1i_f, b2s_f, b2i_f = jax.lax.fori_loop(
        0, nt1, _outer_ti, (init_b1s, init_s1s, init_b1i, init_b2s, init_b2i)
    )
    best1_s = b1s_f.reshape(-1)
    sec1_s = s1s_f.reshape(-1)
    best1_i = b1i_f.reshape(-1)
    best2_s = b2s_f.reshape(-1)
    best2_i = b2i_f.reshape(-1)

    d1_val = jnp.sqrt(jnp.maximum(jnp.float32(2.0) - jnp.float32(2.0) * best1_s, jnp.float32(0.0)))
    has_sec = sec1_s > jnp.float32(-1.5)
    d2_val = jnp.sqrt(
        jnp.maximum(
            jnp.float32(2.0) - jnp.float32(2.0) * jnp.maximum(sec1_s, jnp.float32(-1.0)),
            jnp.float32(0.0),
        )
    )
    ratio_ok = (~has_sec) | (d1_val <= max_ratio * jnp.maximum(d2_val, jnp.float32(1e-8)))
    valid = (best1_s > jnp.float32(-1.5)) & ratio_ok & (d1_val <= max_distance)
    if cross_check:
        idx_all = jnp.arange(best1_i.shape[0], dtype=jnp.int32)
        valid = valid & (best2_s[best1_i] > jnp.float32(-1.5)) & (best2_i[best1_i] == idx_all)
    return best1_i, valid


def _prepare_bucketed_desc(desc: np.ndarray, min_bucket: int = 512) -> Tuple[jnp.ndarray, jnp.ndarray, int]:
    n = desc.shape[0]
    b = bucket_size(n, min_bucket=min_bucket)
    d = desc.astype(np.float32)
    finite_rows = np.all(np.isfinite(d), axis=-1)
    d_safe = np.where(finite_rows[:, None], d, 0.0)
    norms = np.maximum(np.linalg.norm(d_safe, axis=-1, keepdims=True), 1e-8)
    d_norm = np.where(finite_rows[:, None], d_safe / norms, 0.0)
    d_pad, v_pad = pad_with_mask(d_norm, b, fill_value=0.0)
    v_pad[:n] &= finite_rows
    return jnp.asarray(d_pad, dtype=jnp.float32), jnp.asarray(v_pad, dtype=bool), n


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    config: MatchConfig | None = None,
) -> np.ndarray:
    """Match two descriptor sets on GPU and return ``(M, 2)`` int32 index pairs."""
    cfg = config or MatchConfig()
    if desc1.shape[0] < 2 or desc2.shape[0] < 2:
        return np.zeros((0, 2), dtype=np.int32)

    d1, v1, n1 = _prepare_bucketed_desc(desc1)
    d2, v2, _n2 = _prepare_bucketed_desc(desc2)

    from pallax.kernels.aot_cache import get_active_aot_kernel

    aot_fn = (
        get_active_aot_kernel(
            "match_descriptors",
            (int(d1.shape[0]), int(d2.shape[0]), int(d1.shape[1]), bool(cfg.cross_check)),
        )
        if cfg.cross_check
        else None
    )
    if aot_fn is not None:
        nn12, valid, _dist = aot_fn(
            d1,
            d2,
            v1,
            v2,
            jnp.asarray(cfg.max_ratio, dtype=jnp.float32),
            jnp.asarray(cfg.max_distance, dtype=jnp.float32),
        )
    else:
        use_tc = _gpu_matmul_precision() is not None
        nn12, valid, _dist = _match_descriptors_jax(
            d1, d2, v1, v2, float(cfg.max_ratio), float(cfg.max_distance), cfg.cross_check, use_tc
        )

    nn12_h, valid_h = jax.device_get((nn12, valid))
    valid_np = np.asarray(valid_h, dtype=bool)[:n1]
    idx1 = np.nonzero(valid_np)[0].astype(np.int32)
    if idx1.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    idx2 = np.asarray(nn12_h, dtype=np.int32)[:n1][valid_np]
    return np.stack([idx1, idx2], axis=-1)


def _prepare_guided_inputs_np(
    pts: np.ndarray, desc: np.ndarray, target_len: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize descriptors, sanitize coordinates, and zero-pad to ``target_len``."""
    n = int(desc.shape[0])
    d = desc.astype(np.float32, copy=False)
    d_fin = np.all(np.isfinite(d), axis=-1)
    d_safe = np.where(d_fin[:, None], d, 0.0)
    norms = np.maximum(np.linalg.norm(d_safe, axis=-1, keepdims=True), 1e-8)
    d_norm = np.where(d_fin[:, None], d_safe / norms, 0.0)

    p_raw = pts[:, :2].astype(np.float32, copy=False)
    p_fin = np.all(np.isfinite(p_raw), axis=-1)
    row_ok = d_fin & p_fin
    d_pad, v_pad = pad_with_mask(d_norm, target_len, fill_value=0.0)
    v_pad[:n] &= row_ok
    p_pad = pad_array(np.where(p_fin[:, None], p_raw, 0.0), target_len, fill_value=0.0)
    return d_pad.astype(np.float32, copy=False), p_pad.astype(np.float32, copy=False), v_pad.astype(bool, copy=False)


def guided_match_descriptors(
    pts1: np.ndarray,
    desc1: np.ndarray,
    pts2: np.ndarray,
    desc2: np.ndarray,
    geom_mat: np.ndarray,
    max_geom_error: float = 4.0,
    use_homography: bool = False,
    config: MatchConfig | None = None,
) -> np.ndarray:
    """Re-match two views on GPU constrained by Fundamental matrix ``F`` or Homography ``H``."""
    cfg = config or MatchConfig()
    n1, n2 = desc1.shape[0], desc2.shape[0]
    if n1 < 2 or n2 < 2:
        return np.zeros((0, 2), dtype=np.int32)
    G_np = np.asarray(geom_mat, dtype=np.float32)
    if G_np.shape != (3, 3) or not np.all(np.isfinite(G_np)):
        return np.zeros((0, 2), dtype=np.int32)

    use_tc = _gpu_matmul_precision() is not None
    err_sq_lim = float(max_geom_error * max_geom_error)

    # Single-launch GPU tiled matcher for large pairs (> 4096 x 4096): 1 H2D, 1 D2H, bounded VRAM
    if n1 * n2 > 4096 * 4096:
        tile = 4096
        nt1 = (n1 + tile - 1) // tile
        nt2 = (n2 + tile - 1) // tile
        d1_p, p1_p, v1_p = _prepare_guided_inputs_np(pts1, desc1, nt1 * tile)
        d2_p, p2_p, v2_p = _prepare_guided_inputs_np(pts2, desc2, nt2 * tile)
        D = int(d1_p.shape[1])
        d1_j, d2_j, p1_j, p2_j, v1_j, v2_j, G_j = jax.device_put(
            (
                d1_p.reshape(nt1, tile, D),
                d2_p.reshape(nt2, tile, D),
                p1_p.reshape(nt1, tile, 2),
                p2_p.reshape(nt2, tile, 2),
                v1_p.reshape(nt1, tile),
                v2_p.reshape(nt2, tile),
                G_np,
            )
        )
        nn12, valid = _guided_match_tiled_gpu(
            d1_j,
            d2_j,
            p1_j,
            p2_j,
            v1_j,
            v2_j,
            G_j,
            err_sq_lim,
            float(cfg.max_ratio),
            float(cfg.max_distance),
            bool(cfg.cross_check),
            use_homography,
            use_tc,
        )
        nn12_h, valid_h = jax.device_get((nn12, valid))
        valid_np = np.asarray(valid_h, dtype=bool)[:n1]
        idx1 = np.nonzero(valid_np)[0].astype(np.int32)
        if idx1.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.int32)
        idx2 = np.asarray(nn12_h, dtype=np.int32)[:n1][valid_np]
        return np.stack([idx1, idx2], axis=-1)

    b = bucket_size(max(n1, n2), min_bucket=512)
    d1_p, p1_p, v1_p = _prepare_guided_inputs_np(pts1, desc1, b)
    d2_p, p2_p, v2_p = _prepare_guided_inputs_np(pts2, desc2, b)
    d1, d2, p1, p2, v1, v2, G = jax.device_put((d1_p, d2_p, p1_p, p2_p, v1_p, v2_p, G_np))

    nn12, valid = _guided_match_jax(
        d1,
        d2,
        p1,
        p2,
        v1,
        v2,
        G,
        err_sq_lim,
        float(cfg.max_ratio),
        float(cfg.max_distance),
        cfg.cross_check,
        use_homography,
        use_tc,
    )
    nn12_h, valid_h = jax.device_get((nn12, valid))
    valid_np = np.asarray(valid_h, dtype=bool)[:n1]
    idx1 = np.nonzero(valid_np)[0].astype(np.int32)
    if idx1.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    idx2 = np.asarray(nn12_h, dtype=np.int32)[:n1][valid_np]
    return np.stack([idx1, idx2], axis=-1)


# ---------------------------------------------------------------------------
# Pure JAX-CUDA Visual Vocabulary Tree / TF-IDF BoW Image Retrieval
# ---------------------------------------------------------------------------


@pallax_jit(autotune=True)
def _kmeans_train_gpu(
    descs: jnp.ndarray,
    weights: jnp.ndarray,
    init_centroids: jnp.ndarray,
    num_iters: jnp.ndarray,
) -> jnp.ndarray:
    """Bucket-padded Spherical K-Means codebook training natively on GPU via deterministic cuBLAS."""
    num_words = int(init_centroids.shape[0])
    w_col = weights[:, None]
    w_descs = descs * w_col

    def step(_i, centroids):
        sim = jnp.matmul(descs, centroids.T)  # (N, K)
        assign = jnp.argmax(sim, axis=1)  # (N,)
        if num_words <= 256:
            # Deterministic zero-atomic-contention GEMM accumulation (eliminates FP32 atomicAdd drift)
            oh = jax.nn.one_hot(assign, num_words, dtype=descs.dtype)
            sums = jnp.matmul(oh.T, w_descs)  # (K, D)
            counts = jnp.sum(oh * w_col, axis=0)[:, None]
        else:
            sums = jax.ops.segment_sum(w_descs, assign, num_segments=num_words)  # (K, D)
            counts = jax.ops.segment_sum(w_col, assign, num_segments=num_words)
        new_c = jnp.where(counts > 0.5, sums / jnp.maximum(counts, 1.0), centroids)
        return new_c / jnp.maximum(jnp.linalg.norm(new_c, axis=-1, keepdims=True), 1e-8)

    return jax.lax.fori_loop(0, num_iters, step, init_centroids)


@pallax_jit(autotune=True)
def _kmeans_train_batch_gpu(
    descs_b: jnp.ndarray,
    weights_b: jnp.ndarray,
    init_centroids_b: jnp.ndarray,
    num_iters: jnp.ndarray,
) -> jnp.ndarray:
    """Batched ``jax.vmap`` Spherical K-Means across all level-1 vocabulary branches in 1 launch."""
    return jax.vmap(
        lambda d, w, c: _kmeans_train_gpu(d, w, c, num_iters)
    )(descs_b, weights_b, init_centroids_b)


@pallax_jit(autotune=True)
def _assign_nearest_words_gpu(descs: jnp.ndarray, centroids: jnp.ndarray) -> jnp.ndarray:
    """Assign each descriptor row to its maximum-cosine centroid index on GPU."""
    return jnp.argmax(jnp.matmul(descs, centroids.T), axis=1).astype(jnp.int32)


@pallax_jit(autotune=True)
def _quantize_bow_gpu(descs: jnp.ndarray, weights: jnp.ndarray, centroids: jnp.ndarray) -> jnp.ndarray:
    """Quantize bucket-padded descriptors to a visual-word term-frequency histogram on GPU."""
    assign = jnp.argmax(jnp.matmul(descs, centroids.T), axis=1)
    return jax.ops.segment_sum(weights, assign, num_segments=centroids.shape[0])


@pallax_jit(autotune=True)
def _quantize_hier2_bow_gpu(
    descs: jnp.ndarray,
    weights: jnp.ndarray,
    c0: jnp.ndarray,
    c1: jnp.ndarray,
) -> jnp.ndarray:
    """Quantize bucket-padded descriptors down a 2-level hierarchical vocabulary tree on GPU."""
    K = int(c1.shape[1])
    num_words = int(c1.shape[0] * K)
    coarse = jnp.argmax(jnp.matmul(descs, c0.T), axis=1)
    fine = jnp.argmax(jnp.einsum("nd,nkd->nk", descs, c1[coarse]), axis=1)
    leaf = coarse * K + fine
    return jax.ops.segment_sum(weights, leaf, num_segments=num_words)


@pallax_jit(autotune=True)
def _quantize_bow_batch_gpu(
    descs: jnp.ndarray, weights: jnp.ndarray, centroids: jnp.ndarray
) -> jnp.ndarray:
    return jax.vmap(_quantize_bow_gpu, in_axes=(0, 0, None))(descs, weights, centroids)


@pallax_jit(autotune=True)
def _quantize_hier2_bow_batch_gpu(
    descs: jnp.ndarray, weights: jnp.ndarray, c0: jnp.ndarray, c1: jnp.ndarray
) -> jnp.ndarray:
    return jax.vmap(_quantize_hier2_bow_gpu, in_axes=(0, 0, None, None))(descs, weights, c0, c1)


@pallax_jit(autotune=True, static_argnames=("k",))
def _topk_similarity_chunk_gpu(
    queries: jnp.ndarray,
    gallery: jnp.ndarray,
    valid_q: jnp.ndarray,
    valid_g: jnp.ndarray,
    self_col_idx: jnp.ndarray,
    invalid_fill: jnp.ndarray,
    k: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fused JITted cosine similarity + self-mask + Top-K retrieval for one query chunk."""
    sim = jnp.matmul(queries, gallery.T)
    pair_ok = valid_q[:, None] & valid_g[None, :] & jnp.isfinite(sim)
    sim = jnp.where(pair_ok, sim, invalid_fill)
    sim = sim.at[jnp.arange(queries.shape[0], dtype=jnp.int32), self_col_idx].set(invalid_fill)
    vals, idxs = jax.lax.top_k(sim, k)
    return vals.astype(jnp.float32), idxs.astype(jnp.int32)


class VocabTreeGPU:
    """JAX-CUDA Hierarchical Visual Vocabulary Tree + TF-IDF index (vocab_tree_builder/retriever/matcher)."""

    def __init__(
        self,
        num_words: int = 256,
        num_iters: int = 12,
        seed: int = 0,
        branching_factor: int = 16,
        num_levels: int = 1,
    ) -> None:
        self.num_words = int(num_words)
        self.num_iters = int(num_iters)
        self.seed = int(seed)
        self.branching_factor = int(branching_factor)
        self.num_levels = int(num_levels)
        self.centroids: Optional[jnp.ndarray] = None  # level-0 (K, D) or flat (W, D)
        self.level1_centroids: Optional[jnp.ndarray] = None  # level-1 (K, K, D) when num_levels >= 2
        self.idf: Optional[jnp.ndarray] = None
        self.image_ids: List[int] = []
        self.bow_matrix: Optional[jnp.ndarray] = None

    @property
    def total_visual_words(self) -> int:
        if self.level1_centroids is not None:
            return int(self.level1_centroids.shape[0] * self.level1_centroids.shape[1])
        if self.centroids is not None:
            return int(self.centroids.shape[0])
        return self.num_words

    def fit_vocabulary(
        self,
        features: Dict[int, ImageFeatures],
        max_train_descs: int = 65536,
    ) -> None:
        """Train flat or 2-level hierarchical spherical K-Means visual vocabulary on GPU."""
        all_list = [
            features[iid].descriptors
            for iid in sorted(features)
            if features[iid].descriptors.shape[0] > 0
        ]
        if not all_list:
            return
        all_d = np.concatenate(all_list, axis=0).astype(np.float32)
        finite_d = np.all(np.isfinite(all_d), axis=-1)
        if not np.all(finite_d):
            all_d = all_d[finite_d]
        if all_d.shape[0] == 0:
            return
        rng = np.random.default_rng(self.seed)
        if all_d.shape[0] > max_train_descs:
            idx = rng.choice(all_d.shape[0], size=max_train_descs, replace=False)
            train_d = all_d[idx]
        else:
            train_d = all_d
        train_d = train_d / np.maximum(np.linalg.norm(train_d, axis=-1, keepdims=True), 1e-8)

        if train_d.shape[0] == 1:
            self.centroids = jnp.asarray(train_d[:1], dtype=jnp.float32)
            self.level1_centroids = None
            self.num_words = 1
            return

        if self.num_levels >= 2 and train_d.shape[0] >= 4:
            K = min(self.branching_factor, max(2, int(np.sqrt(train_d.shape[0]))))
            init_idx = rng.choice(train_d.shape[0], size=K, replace=False)
            n_tr = train_d.shape[0]
            b_tr = coarse_bucket_size(n_tr, min_bucket=1024, factor=4)
            tr_pad, tr_mask = pad_with_mask(train_d, b_tr, fill_value=0.0)
            train_j, tr_w, init_c0_j = jax.device_put(
                (tr_pad.astype(np.float32), tr_mask.astype(np.float32), train_d[init_idx].astype(np.float32))
            )
            c0 = _kmeans_train_gpu(train_j, tr_w, init_c0_j, np.int32(self.num_iters))
            coarse_j = _assign_nearest_words_gpu(train_j, c0)
            coarse = np.asarray(jax.device_get(coarse_j), dtype=np.int32)[:n_tr]

            D = train_d.shape[1]
            c1_np = np.zeros((K, K, D), dtype=np.float32)
            subs = [train_d[coarse == b] for b in range(K)]
            full_branches = [b for b in range(K) if subs[b].shape[0] >= K]
            if full_branches:
                max_sub = max(subs[b].shape[0] for b in full_branches)
                b_sub = coarse_bucket_size(max(max_sub, 1), min_bucket=1024, factor=4)
                n_fb = len(full_branches)
                sub_d_all = np.zeros((n_fb, b_sub, D), dtype=np.float32)
                sub_w_all = np.zeros((n_fb, b_sub), dtype=np.float32)
                sub_init_all = np.zeros((n_fb, K, D), dtype=np.float32)
                for idx_b, b in enumerate(full_branches):
                    sub = subs[b]
                    n_s = sub.shape[0]
                    sub_d_all[idx_b, :n_s] = sub
                    sub_w_all[idx_b, :n_s] = 1.0
                    sub_init_all[idx_b] = sub[rng.choice(n_s, size=K, replace=False)]
                sd_j, sw_j, si_j = jax.device_put((sub_d_all, sub_w_all, sub_init_all))
                c1_dev = _kmeans_train_batch_gpu(
                    sd_j, sw_j, si_j, np.int32(max(6, self.num_iters // 2))
                )
                if n_fb == K:
                    self.centroids = c0
                    self.level1_centroids = c1_dev.astype(jnp.float32)
                    self.num_words = K * K
                    return
                c1_batch = np.asarray(jax.device_get(c1_dev), dtype=np.float32)
                for idx_b, b in enumerate(full_branches):
                    c1_np[b] = c1_batch[idx_b]
            empty_branches = [b for b in range(K) if subs[b].shape[0] == 0]
            c0_np = np.asarray(jax.device_get(c0), dtype=np.float32) if empty_branches else None
            for b in range(K):
                sub = subs[b]
                if sub.shape[0] >= K:
                    continue
                if sub.shape[0] > 0:
                    reps = rng.choice(sub.shape[0], size=K, replace=True)
                    c1_np[b] = sub[reps]
                else:
                    assert c0_np is not None
                    c1_np[b] = c0_np[b : b + 1]
            self.centroids = c0
            self.level1_centroids = jnp.asarray(c1_np, dtype=jnp.float32)
            self.num_words = K * K
        else:
            k_eff = min(self.num_words, max(2, train_d.shape[0] // 2), train_d.shape[0])
            init_idx = rng.choice(train_d.shape[0], size=k_eff, replace=False)
            b_tr = coarse_bucket_size(train_d.shape[0], min_bucket=1024, factor=4)
            tr_pad, tr_mask = pad_with_mask(train_d, b_tr, fill_value=0.0)
            tr_j, tw_j, ic_j = jax.device_put(
                (tr_pad.astype(np.float32), tr_mask.astype(np.float32), train_d[init_idx].astype(np.float32))
            )
            self.centroids = _kmeans_train_gpu(tr_j, tw_j, ic_j, np.int32(self.num_iters))
            self.level1_centroids = None
            self.num_words = k_eff

    def _quantize_descriptors(self, descriptors: np.ndarray) -> jnp.ndarray:
        n_w = self.total_visual_words
        if descriptors.shape[0] == 0 or self.centroids is None:
            return jnp.zeros((n_w,), dtype=jnp.float32)
        d = descriptors.astype(np.float32)
        fin = np.all(np.isfinite(d), axis=-1)
        d_safe = np.where(fin[:, None], d, 0.0)
        d_norm = np.where(
            fin[:, None],
            d_safe / np.maximum(np.linalg.norm(d_safe, axis=-1, keepdims=True), 1e-8),
            0.0,
        )
        b_n = coarse_bucket_size(d_norm.shape[0], min_bucket=512, factor=4)
        d_pad, m_pad = pad_with_mask(d_norm, b_n, fill_value=0.0)
        m_pad[: d_norm.shape[0]] &= fin
        dj, wj = jax.device_put((d_pad.astype(np.float32), m_pad.astype(np.float32)))
        if self.level1_centroids is not None:
            return _quantize_hier2_bow_gpu(dj, wj, self.centroids, self.level1_centroids)
        return _quantize_bow_gpu(dj, wj, self.centroids)

    def index_database(self, features: Dict[int, ImageFeatures]) -> None:
        """Index all database images into TF-IDF BoW vectors in batched uniform-bucket GPU calls."""
        self.image_ids = sorted(features.keys())
        if not self.image_ids or self.centroids is None:
            return
        n_w = self.total_visual_words
        max_k = max((features[iid].descriptors.shape[0] for iid in self.image_ids), default=0)
        if max_k == 0:
            self.idf = jnp.ones((n_w,), dtype=jnp.float32)
            self.bow_matrix = jnp.zeros((len(self.image_ids), n_w), dtype=jnp.float32)
            return

        B_uni = coarse_bucket_size(max_k, min_bucket=512, factor=4)
        D = int(next(features[iid].descriptors.shape[1] for iid in self.image_ids if features[iid].descriptors.shape[0] > 0))
        N_imgs = len(self.image_ids)
        chunk_sz = max(16, min(128, (128 * 1024 * 1024) // max(1, B_uni * D * 4)))
        C_b = chunk_sz if N_imgs > chunk_sz else coarse_bucket_size(N_imgs, min_bucket=16, factor=4)

        tf_chunks: List[jnp.ndarray] = []
        for start in range(0, N_imgs, C_b):
            sub_ids = self.image_ids[start : start + C_b]
            K_sub = len(sub_ids)
            d_batch = np.zeros((C_b, B_uni, D), dtype=np.float32)
            w_batch = np.zeros((C_b, B_uni), dtype=np.float32)
            for idx, iid in enumerate(sub_ids):
                raw_d = features[iid].descriptors
                n_d = raw_d.shape[0]
                if n_d > 0:
                    dn = raw_d.astype(np.float32)
                    fin = np.all(np.isfinite(dn), axis=-1)
                    dn_safe = np.where(fin[:, None], dn, 0.0)
                    dn_norm = np.where(
                        fin[:, None],
                        dn_safe / np.maximum(np.linalg.norm(dn_safe, axis=-1, keepdims=True), 1e-8),
                        0.0,
                    )
                    d_batch[idx, :n_d] = dn_norm
                    w_batch[idx, :n_d] = fin.astype(np.float32)
            dj, wj = jax.device_put((d_batch, w_batch))
            if self.level1_centroids is not None:
                tf_b = _quantize_hier2_bow_batch_gpu(dj, wj, self.centroids, self.level1_centroids)
            else:
                tf_b = _quantize_bow_batch_gpu(dj, wj, self.centroids)
            tf_chunks.append(tf_b[:K_sub])

        tf_mat = jnp.concatenate(tf_chunks, axis=0)
        df = jnp.sum((tf_mat > 0.0).astype(jnp.float32), axis=0)
        self.idf = jnp.log((len(self.image_ids) + 1.0) / (df + 1.0)) + 1.0
        tfidf = tf_mat * self.idf[None, :]
        self.bow_matrix = tfidf / jnp.maximum(jnp.linalg.norm(tfidf, axis=-1, keepdims=True), 1e-8)

    def fit_and_index(self, features: Dict[int, ImageFeatures], max_train_descs: int = 65536) -> None:
        """Build spherical k-means vocabulary on GPU and index all images with TF-IDF BoW."""
        self.fit_vocabulary(features, max_train_descs=max_train_descs)
        self.index_database(features)

    def save(self, path: str | Path) -> Path:
        """Persist trained vocabulary tree to disk (``.npz`` or binary ``.bin``)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".bin":
            return self.save_binary(out)
        payload: Dict[str, np.ndarray] = {
            "num_words": np.array([self.total_visual_words], dtype=np.int32),
            "branching_factor": np.array([self.branching_factor], dtype=np.int32),
            "num_levels": np.array([2 if self.level1_centroids is not None else 1], dtype=np.int32),
            "centroids": np.asarray(self.centroids, dtype=np.float32) if self.centroids is not None else np.zeros((0, 128), dtype=np.float32),
            "has_level1": np.array([1 if self.level1_centroids is not None else 0], dtype=np.int32),
            "image_ids": np.array(self.image_ids, dtype=np.int32),
        }
        if self.level1_centroids is not None:
            payload["level1_centroids"] = np.asarray(self.level1_centroids, dtype=np.float32)
        if self.idf is not None:
            payload["idf"] = np.asarray(self.idf, dtype=np.float32)
        if self.bow_matrix is not None:
            payload["bow_matrix"] = np.asarray(self.bow_matrix, dtype=np.float32)
        with open(out, "wb") as f:
            np.savez_compressed(f, **payload)
        return out

    def save_binary(self, path: str | Path) -> Path:
        """Write compact binary vocabulary tree (``CVT1`` header + float32 centroids/TF-IDF)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        c0 = np.ascontiguousarray(
            np.asarray(self.centroids, dtype="<f4") if self.centroids is not None else np.zeros((0, 128), dtype="<f4")
        )
        has_l1 = 1 if self.level1_centroids is not None else 0
        c1 = np.ascontiguousarray(np.asarray(self.level1_centroids, dtype="<f4")) if has_l1 else np.zeros((0,), dtype="<f4")
        idf_arr = np.ascontiguousarray(np.asarray(self.idf, dtype="<f4")) if self.idf is not None else np.zeros((0,), dtype="<f4")
        img_ids_arr = np.ascontiguousarray(np.asarray(self.image_ids, dtype="<i4"))
        bow_arr = np.ascontiguousarray(np.asarray(self.bow_matrix, dtype="<f4")) if self.bow_matrix is not None else np.zeros((0, 0), dtype="<f4")

        with open(out, "wb") as f:
            f.write(b"CVT1")
            f.write(
                struct.pack(
                    "<7I",
                    int(self.total_visual_words),
                    int(self.branching_factor),
                    2 if has_l1 else 1,
                    int(c0.shape[0]),
                    int(c0.shape[1]) if c0.ndim == 2 else 128,
                    int(len(img_ids_arr)),
                    int(idf_arr.size),
                )
            )
            f.write(c0.tobytes())
            if has_l1:
                f.write(struct.pack("<3I", c1.shape[0], c1.shape[1], c1.shape[2]))
                f.write(c1.tobytes())
            if idf_arr.size > 0:
                f.write(idf_arr.tobytes())
            if img_ids_arr.size > 0:
                f.write(img_ids_arr.tobytes())
                f.write(struct.pack("<2I", bow_arr.shape[0], bow_arr.shape[1]))
                f.write(bow_arr.tobytes())
        return out

    @classmethod
    def _load_faiss_index_centroids(cls, raw_bytes: bytes) -> "VocabTreeGPU":
        """Pure-NumPy reader for FAISS binary index files (``IxFI``, ``IxF2``, ``IwFl`` / COLMAP 4.x)."""

        def read_flat(pos: int) -> Tuple[np.ndarray, int]:
            fourcc = raw_bytes[pos : pos + 4]
            if fourcc not in (b"IxFI", b"IxF2", b"IxFl"):
                raise ValueError(f"Unsupported FAISS quantizer fourcc: {fourcc!r}")
            pos += 4
            d, ntotal, _d1, _d2, _trained, _metric = struct.unpack_from("<iqqqBi", raw_bytes, pos)
            pos += struct.calcsize("<iqqqBi")
            n_floats = struct.unpack_from("<q", raw_bytes, pos)[0]
            pos += 8
            arr = np.frombuffer(raw_bytes, dtype="<f4", count=int(n_floats), offset=pos).copy()
            pos += int(n_floats) * 4
            return arr.reshape(int(ntotal), int(d)), pos

        fourcc0 = raw_bytes[:4]
        if fourcc0 in (b"IxFI", b"IxF2", b"IxFl"):
            centroids, _ = read_flat(0)
        elif fourcc0 in (b"IwFl", b"IvFl"):
            # IndexIVFFlat header: fourcc(4) + IndexHeader(d, ntotal, d1, d2, trained, metric) + nlist(q) + nprobe(q) + quantizer
            pos = 4 + struct.calcsize("<iqqqBi") + 16
            centroids, _ = read_flat(pos)
        else:
            raise ValueError(f"Unsupported FAISS index header: {fourcc0!r}")

        norms = np.maximum(np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8)
        centroids = centroids / norms
        vt = cls(num_words=int(centroids.shape[0]), num_levels=1)
        vt.centroids = jnp.asarray(centroids, dtype=jnp.float32)
        return vt

    @classmethod
    def load(cls, path: str | Path) -> "VocabTreeGPU":
        """Load a vocabulary tree from ``.npz``, COLMAP ``CVT1`` binary, or FAISS binary index."""
        p = Path(path)
        with p.open("rb") as f:
            magic = f.read(4)
        if magic == b"PK\x03\x04":
            with np.load(str(p), allow_pickle=False) as data:
                vt = cls(
                    num_words=int(data["num_words"][0]),
                    branching_factor=int(data["branching_factor"][0]),
                    num_levels=int(data["num_levels"][0]),
                )
                c0 = data["centroids"]
                vt.centroids = jnp.asarray(c0, dtype=jnp.float32) if c0.shape[0] > 0 else None
                if int(data["has_level1"][0]) == 1 and "level1_centroids" in data:
                    vt.level1_centroids = jnp.asarray(data["level1_centroids"], dtype=jnp.float32)
                vt.image_ids = [int(x) for x in data["image_ids"].tolist()]
                if "idf" in data:
                    vt.idf = jnp.asarray(data["idf"], dtype=jnp.float32)
                if "bow_matrix" in data:
                    vt.bow_matrix = jnp.asarray(data["bow_matrix"], dtype=jnp.float32)
            return vt

        raw = p.read_bytes()
        if magic == b"CVT1":
            pos = 4
            n_words, branching, n_levels, n_c0, dim, n_imgs, n_idf = struct.unpack_from("<7I", raw, pos)
            pos += 28
            c0 = np.frombuffer(raw, dtype="<f4", count=n_c0 * dim, offset=pos).reshape(n_c0, dim).copy()
            pos += n_c0 * dim * 4
            vt = cls(num_words=int(n_words), branching_factor=int(branching), num_levels=int(n_levels))
            vt.centroids = jnp.asarray(c0, dtype=jnp.float32) if n_c0 > 0 else None
            if n_levels >= 2:
                s0, s1, s2 = struct.unpack_from("<3I", raw, pos)
                pos += 12
                c1 = np.frombuffer(raw, dtype="<f4", count=s0 * s1 * s2, offset=pos).reshape(s0, s1, s2).copy()
                pos += s0 * s1 * s2 * 4
                vt.level1_centroids = jnp.asarray(c1, dtype=jnp.float32)
            if n_idf > 0:
                idf_a = np.frombuffer(raw, dtype="<f4", count=n_idf, offset=pos).copy()
                pos += n_idf * 4
                vt.idf = jnp.asarray(idf_a, dtype=jnp.float32)
            if n_imgs > 0:
                iids = np.frombuffer(raw, dtype="<i4", count=n_imgs, offset=pos).copy()
                pos += n_imgs * 4
                b0, b1 = struct.unpack_from("<2I", raw, pos)
                pos += 8
                bow = np.frombuffer(raw, dtype="<f4", count=b0 * b1, offset=pos).reshape(b0, b1).copy()
                vt.image_ids = [int(x) for x in iids.tolist()]
                vt.bow_matrix = jnp.asarray(bow, dtype=jnp.float32)
            return vt

        if magic in (b"IxFI", b"IxF2", b"IxFl", b"IwFl", b"IvFl"):
            return cls._load_faiss_index_centroids(raw)

        # Fallback: simple COLMAP/FLANN flat binary [uint32 num_words, uint32 dim, float32[num_words*dim]]
        n_w, dim = struct.unpack_from("<2I", raw, 0)
        if 1 <= n_w <= 2_000_000 and 16 <= dim <= 512 and len(raw) >= 8 + n_w * dim * 4:
            c0 = np.frombuffer(raw, dtype="<f4", count=n_w * dim, offset=8).reshape(n_w, dim).copy()
            c0 /= np.maximum(np.linalg.norm(c0, axis=-1, keepdims=True), 1e-8)
            vt = cls(num_words=int(n_w), num_levels=1)
            vt.centroids = jnp.asarray(c0, dtype=jnp.float32)
            return vt
        raise ValueError(f"Unrecognized vocabulary tree binary format in {p} (magic={magic!r})")

    def retrieve_query(
        self,
        descriptors: np.ndarray,
        num_neighbors: int = 20,
        exclude_image_id: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Retrieve top-K ``(image_id, cosine_score)`` database matches for a query image."""
        if self.bow_matrix is None or self.idf is None or not self.image_ids:
            return []
        tf = self._quantize_descriptors(descriptors)
        q_vec = tf * self.idf
        q_vec = q_vec / jnp.maximum(jnp.linalg.norm(q_vec), 1e-8)
        n = len(self.image_ids)
        k = min(max(1, int(num_neighbors)), n)
        excl_idx = (
            self.image_ids.index(exclude_image_id)
            if (exclude_image_id is not None and exclude_image_id in self.image_ids)
            else -1
        )
        bow_clean = jnp.where(jnp.isfinite(self.bow_matrix), self.bow_matrix, jnp.float32(0.0))
        q_clean = jnp.where(jnp.isfinite(q_vec), q_vec, jnp.float32(0.0))[None, :]
        vals_h, idxs_h = jax.device_get(
            _topk_similarity_chunk_gpu(
                q_clean,
                bow_clean,
                jnp.ones((1,), dtype=bool),
                jnp.ones((n,), dtype=bool),
                jnp.asarray([excl_idx], dtype=jnp.int32),
                np.float32(-1.0),
                k,
            )
        )
        vals = np.asarray(vals_h, dtype=np.float32)[0]
        idxs = np.asarray(idxs_h, dtype=np.int32)[0]
        return [
            (self.image_ids[int(idx)], float(val))
            for idx, val in zip(idxs.tolist(), vals.tolist())
            if np.isfinite(val) and val > 0.0
        ]

    def retrieve_pairs(self, num_neighbors: int = 20) -> List[Tuple[int, int]]:
        """Retrieve top-K visually similar pairs across the entire collection via chunked GPU top_k."""
        if self.bow_matrix is None or len(self.image_ids) < 2:
            return []
        N = len(self.image_ids)
        bow_clean = jnp.where(jnp.isfinite(self.bow_matrix), self.bow_matrix, jnp.float32(0.0))
        return _collect_topk_pairs_from_matrix_gpu(
            bow_clean,
            jnp.ones((N,), dtype=bool),
            self.image_ids,
            num_neighbors=num_neighbors,
            invalid_fill=-1.0,
            min_score=0.0,
        )

    def retrieve_for_image(self, image_id: int, num_neighbors: int = 10) -> List[int]:
        if self.bow_matrix is None or image_id not in self.image_ids or len(self.image_ids) < 2:
            return []
        a = self.image_ids.index(image_id)
        n = len(self.image_ids)
        k = min(max(1, int(num_neighbors)), n - 1)
        bow_clean = jnp.where(jnp.isfinite(self.bow_matrix), self.bow_matrix, jnp.float32(0.0))
        vals_h, idxs_h = jax.device_get(
            _topk_similarity_chunk_gpu(
                bow_clean[a : a + 1],
                bow_clean,
                jnp.ones((1,), dtype=bool),
                jnp.ones((n,), dtype=bool),
                jnp.asarray([a], dtype=jnp.int32),
                np.float32(-1.0),
                k,
            )
        )
        vals = np.asarray(vals_h, dtype=np.float32)[0]
        idxs = np.asarray(idxs_h, dtype=np.int32)[0]
        return [
            self.image_ids[int(b)]
            for b, val in zip(idxs.tolist(), vals.tolist())
            if np.isfinite(val) and val > 0.0
        ]


def _collect_topk_pairs_from_matrix_gpu(
    mat_j: jnp.ndarray,
    valid_j: jnp.ndarray,
    gallery_ids: Sequence[int],
    *,
    query_rows: Optional[np.ndarray] = None,
    num_neighbors: int = 20,
    invalid_fill: float = -2.0,
    min_score: float = -1.5,
) -> List[Tuple[int, int]]:
    """Double-buffered chunked GPU Top-K similarity retrieval + vectorized host pair extraction."""
    n_g = len(gallery_ids)
    if n_g < 2:
        return []
    q_rows_all = (
        np.arange(n_g, dtype=np.int32)
        if query_rows is None
        else np.asarray(query_rows, dtype=np.int32)
    )
    n_q = int(q_rows_all.shape[0])
    if n_q == 0:
        return []
    k = min(max(1, int(num_neighbors)), n_g - 1)
    q_chunk = 2048 if n_q > 4096 else n_q
    g_ids_arr = np.asarray(gallery_ids, dtype=np.int64)
    pair_set: Set[Tuple[int, int]] = set()
    prev_pending = None

    def _drain_topk(q_slice: np.ndarray, vals_fut, idxs_fut) -> None:
        vals_h, idxs_h = jax.device_get((vals_fut, idxs_fut))
        vals_np = np.asarray(vals_h, dtype=np.float32)
        idxs_np = np.asarray(idxs_h, dtype=np.int32)
        ok = np.isfinite(vals_np) & (vals_np > min_score)
        rows_ok, cols_ok = np.nonzero(ok)
        if rows_ok.size == 0:
            return
        i_ids = g_ids_arr[q_slice[rows_ok]]
        j_ids = g_ids_arr[idxs_np[rows_ok, cols_ok]]
        neq = i_ids != j_ids
        if not np.any(neq):
            return
        i_ids = i_ids[neq]
        j_ids = j_ids[neq]
        lo = np.minimum(i_ids, j_ids)
        hi = np.maximum(i_ids, j_ids)
        pair_set.update(zip(lo.tolist(), hi.tolist()))

    for q0 in range(0, n_q, q_chunk):
        q1 = min(n_q, q0 + q_chunk)
        q_slice = q_rows_all[q0:q1]
        if query_rows is None:
            q_mat = mat_j[q0:q1]
            q_val = valid_j[q0:q1]
            q_idx_j = jnp.asarray(q_slice, dtype=jnp.int32)
        else:
            q_idx_j = jax.device_put(q_slice)
            q_mat = mat_j[q_idx_j]
            q_val = valid_j[q_idx_j]
        vals_d, idxs_d = _topk_similarity_chunk_gpu(
            q_mat,
            mat_j,
            q_val,
            valid_j,
            q_idx_j,
            np.float32(invalid_fill),
            k,
        )
        if prev_pending is not None:
            _drain_topk(*prev_pending)
        prev_pending = (q_slice, vals_d, idxs_d)
    if prev_pending is not None:
        _drain_topk(*prev_pending)
    return sorted(pair_set)


def write_faiss_flat_index(centroids: np.ndarray, path: str | Path, inner_product: bool = True) -> Path:
    """Write a standard FAISS ``IndexFlatIP`` / ``IndexFlatL2`` binary file (interoperable with FAISS & COLMAP 4.x)."""
    c = np.ascontiguousarray(np.asarray(centroids, dtype="<f4"))
    ntotal, d = c.shape
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = b"IxFI" if inner_product else b"IxF2"
    metric = 0 if inner_product else 1  # FAISS METRIC_INNER_PRODUCT=0, METRIC_L2=1
    with open(out, "wb") as f:
        f.write(fourcc)
        f.write(struct.pack("<iqqqBi", int(d), int(ntotal), 0, 0, 1, int(metric)))
        f.write(struct.pack("<q", int(c.size)))
        f.write(c.tobytes())
    return out


# ---------------------------------------------------------------------------
# Pair Generators for All COLMAP Matching Modes
# ---------------------------------------------------------------------------


def _normalize_global_descriptor_matrix(
    ids: List[int], global_descriptors: Dict[int, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack, sanitize non-finite rows, and L2-normalize global descriptors."""
    mat = np.stack([np.asarray(global_descriptors[i], dtype=np.float32) for i in ids], axis=0)
    finite_rows = np.all(np.isfinite(mat), axis=-1)
    mat_safe = np.where(finite_rows[:, None], mat, 0.0)
    norms = np.linalg.norm(mat_safe, axis=-1, keepdims=True)
    valid_rows = finite_rows & (norms[:, 0] > 1e-8)
    mat_n = np.where(valid_rows[:, None], mat_safe / np.maximum(norms, 1e-8), 0.0)
    return mat_n, valid_rows


def retrieve_pairs_from_global_descriptors(
    global_descriptors: Dict[int, np.ndarray],
    num_neighbors: int = 20,
) -> List[Tuple[int, int]]:
    """Deterministic chunked GPU Top-K pair retrieval from L2-normalized global descriptors (e.g. DINO)."""
    ids = sorted(global_descriptors.keys())
    if len(ids) < 2:
        return []
    mat_n, valid_rows = _normalize_global_descriptor_matrix(ids, global_descriptors)
    mat_j, valid_j = jax.device_put((mat_n.astype(np.float32), valid_rows.astype(bool)))
    return _collect_topk_pairs_from_matrix_gpu(
        mat_j,
        valid_j,
        ids,
        num_neighbors=num_neighbors,
        invalid_fill=-2.0,
        min_score=-1.5,
    )


def retrieve_for_image_global(
    image_id: int,
    global_descriptors: Dict[int, np.ndarray],
    num_neighbors: int = 10,
) -> List[int]:
    """Retrieve top-K neighbor image IDs for ``image_id`` from global descriptors."""
    ids = sorted(global_descriptors.keys())
    if image_id not in global_descriptors or len(ids) < 2:
        return []
    a = ids.index(image_id)
    mat_n, valid_rows = _normalize_global_descriptor_matrix(ids, global_descriptors)
    if not valid_rows[a]:
        return []
    sim = (mat_n @ mat_n[a]).astype(np.float32, copy=False)
    sim = np.where(valid_rows & np.isfinite(sim), sim, -2.0)
    sim[a] = -2.0
    k = min(max(1, int(num_neighbors)), len(ids) - 1)
    order = np.argsort(-sim, kind="stable")[:k]
    return [ids[int(b)] for b in order if np.isfinite(sim[b]) and sim[b] > -1.5]


def generate_image_pairs(
    image_ids: List[int],
    config: MatchConfig | None = None,
    features: Optional[Dict[int, ImageFeatures]] = None,
    pose_priors: Optional[Dict[int, Tuple[np.ndarray, int]]] = None,
    global_descriptors: Optional[Dict[int, np.ndarray]] = None,
) -> List[Tuple[int, int]]:
    """Generate candidate image pairs ``(i, j)`` with ``i < j`` for any COLMAP matcher mode."""
    cfg = config or MatchConfig()
    ids = sorted(image_ids)
    n = len(ids)
    if n < 2:
        return []

    if cfg.mode == "dino" and global_descriptors:
        return retrieve_pairs_from_global_descriptors(
            global_descriptors, num_neighbors=cfg.vocab_tree_num_neighbors
        )

    if cfg.mode == "vocab_tree" and features is not None:
        if global_descriptors and not (cfg.vocab_tree_path and Path(cfg.vocab_tree_path).exists()):
            return retrieve_pairs_from_global_descriptors(
                global_descriptors, num_neighbors=cfg.vocab_tree_num_neighbors
            )
        if cfg.vocab_tree_path and Path(cfg.vocab_tree_path).exists():
            vt = VocabTreeGPU.load(cfg.vocab_tree_path)
            vt.index_database(features)
        else:
            vt = VocabTreeGPU(
                num_words=cfg.vocab_tree_num_words,
                branching_factor=cfg.vocab_tree_branching,
                num_levels=cfg.vocab_tree_num_levels,
            )
            vt.fit_and_index(features)
        return vt.retrieve_pairs(num_neighbors=cfg.vocab_tree_num_neighbors)

    if cfg.mode == "spatial":
        if not pose_priors:
            return []
        from scipy.spatial import cKDTree

        # Group finite pose priors by coordinate system (0=WGS84 -> ENU, non-zero=Cartesian)
        groups: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
        for iid in ids:
            if iid not in pose_priors:
                continue
            pos_raw, coord_sys = pose_priors[iid]
            pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1)
            if pos.size == 3 and np.all(np.isfinite(pos)):
                groups[int(coord_sys)].append((iid, pos))

        pair_set: Set[Tuple[int, int]] = set()
        max_dist = float(cfg.spatial_max_distance)
        for coord_sys, entries in groups.items():
            if len(entries) < 2:
                continue
            grp_ids = [e[0] for e in entries]
            coords = np.stack([e[1] for e in entries], axis=0)
            if coord_sys == 0:
                coords = wgs84_to_enu(coords)
            fin_c = np.all(np.isfinite(coords), axis=-1)
            if not np.all(fin_c):
                grp_ids = [iid for iid, ok in zip(grp_ids, fin_c) if ok]
                coords = coords[fin_c]
            if len(grp_ids) < 2:
                continue
            k_q = min(max(1, int(cfg.spatial_max_num_neighbors)) + 1, len(grp_ids))
            tree = cKDTree(coords)
            dists_q, idxs_q = tree.query(coords, k=k_q, distance_upper_bound=max_dist)
            if dists_q.ndim == 1:
                dists_q = dists_q[:, None]
                idxs_q = idxs_q[:, None]
            m_g = len(grp_ids)
            for a in range(m_g):
                i = grp_ids[a]
                for pos_k in range(k_q):
                    b = int(idxs_q[a, pos_k])
                    d = float(dists_q[a, pos_k])
                    if b >= m_g or b == a or not np.isfinite(d) or d > max_dist:
                        continue
                    j = grp_ids[b]
                    pair_set.add((i, j) if i < j else (j, i))
        return sorted(pair_set)

    if cfg.mode == "sequential":
        overlap = max(1, cfg.sequential_overlap)
        pair_set = set()
        for a in range(n):
            for step in range(1, overlap + 1):
                if a + step < n:
                    pair_set.add((ids[a], ids[a + step]))
            if cfg.quadratic_overlap:
                q = 2
                while a + q < n and q <= overlap * 4:
                    pair_set.add((ids[a], ids[a + q]))
                    q *= 2
        # Batched visual loop closure detection (single GPU matmul + top_k for all keyframes!)
        if cfg.loop_detection and n > overlap + 2:
            period = max(1, cfg.loop_detection_period)
            query_pos = list(range(0, n, period))
            k_loop = min(max(1, int(cfg.loop_detection_num_images)), n - 1)
            if global_descriptors:
                g_ids = sorted(global_descriptors.keys())
                g_pos = {gid: idx for idx, gid in enumerate(g_ids)}
                mat_np, valid_g = _normalize_global_descriptor_matrix(g_ids, global_descriptors)
                valid_q = [ids[a] for a in query_pos if ids[a] in g_pos and valid_g[g_pos[ids[a]]]]
                if valid_q and len(g_ids) > 1:
                    q_rows_np = np.array([g_pos[iid] for iid in valid_q], dtype=np.int32)
                    mat_j, valid_gj = jax.device_put((mat_np.astype(np.float32), valid_g.astype(bool)))
                    pair_set.update(
                        _collect_topk_pairs_from_matrix_gpu(
                            mat_j,
                            valid_gj,
                            g_ids,
                            query_rows=q_rows_np,
                            num_neighbors=k_loop,
                            invalid_fill=-2.0,
                            min_score=-1.5,
                        )
                    )
            elif features is not None:
                vt = VocabTreeGPU(num_words=cfg.vocab_tree_num_words)
                vt.fit_and_index(features)
                if vt.bow_matrix is not None and len(vt.image_ids) > 1:
                    v_pos = {vid: idx for idx, vid in enumerate(vt.image_ids)}
                    valid_q = [ids[a] for a in query_pos if ids[a] in v_pos]
                    if valid_q:
                        q_rows_np = np.array([v_pos[iid] for iid in valid_q], dtype=np.int32)
                        bow_c = jnp.where(jnp.isfinite(vt.bow_matrix), vt.bow_matrix, jnp.float32(0.0))
                        pair_set.update(
                            _collect_topk_pairs_from_matrix_gpu(
                                bow_c,
                                jnp.ones((len(vt.image_ids),), dtype=bool),
                                vt.image_ids,
                                query_rows=q_rows_np,
                                num_neighbors=k_loop,
                                invalid_fill=-1.0,
                                min_score=0.0,
                            )
                        )
        return sorted(pair_set)

    # Default: exhaustive
    return [(ids[a], ids[b]) for a in range(n) for b in range(a + 1, n)]


def _match_bucket_dim(n: int, min_bucket: int = 1024) -> int:
    """Compact descriptor buckets balancing low padding with minimal XLA/Mosaic compiles.

    Uses ``1024, 2048, 3072, 4096, 6144, 8192`` (6 tiers instead of 8) so real 300-image
    collections compile only ~8-10 canonical ``B1 <= B2`` shapes while still avoiding
    2.6x padding at 4.5k->8192.
    """
    if n <= min_bucket:
        return min_bucket
    if n <= 2048:
        return 2048
    if n <= 4096:
        return ((int(n) + 1023) // 1024) * 1024
    if n <= 6144:
        return 6144
    if n <= 8192:
        return 8192
    return bucket_size(n, min_bucket=8192)


def _group_pairs_by_desc_buckets(
    valid_pairs: Sequence[tuple],
    counts_by_id: Dict[int, int],
    min_bucket: int = 1024,
    merge_threshold: int = 32,
) -> List[Tuple[Tuple[int, int], List[tuple]]]:
    """Group ``(i, j, ...)`` pairs by ``(_match_bucket_dim(n_i), _match_bucket_dim(n_j))`` and merge sparse tails."""
    buckets: Dict[Tuple[int, int], List[tuple]] = {}
    for pair in valid_pairs:
        i, j = pair[0], pair[1]
        key = (
            _match_bucket_dim(counts_by_id[i], min_bucket=min_bucket),
            _match_bucket_dim(counts_by_id[j], min_bucket=min_bucket),
        )
        buckets.setdefault(key, []).append(pair)

    # Merge sparse buckets upward into the smallest dominating bucket
    # (preferring one that already has >= merge_threshold pairs).
    keys_sorted = sorted(buckets.keys(), key=lambda kb: (kb[0] * kb[1], kb[0], kb[1]))
    for kb in keys_sorted:
        if kb not in buckets or len(buckets[kb]) >= merge_threshold:
            continue
        b1, b2 = kb
        candidates = [
            tb for tb in buckets if tb != kb and tb[0] >= b1 and tb[1] >= b2
        ]
        if not candidates:
            continue
        dense = [tb for tb in candidates if len(buckets[tb]) >= merge_threshold]
        if dense:
            target = min(dense, key=lambda tb: (tb[0] * tb[1], tb[0], tb[1]))
        else:
            target = max(candidates, key=lambda tb: (len(buckets[tb]), -tb[0] * tb[1]))
        buckets[target].extend(buckets.pop(kb))

    out_keys = sorted(buckets.keys(), key=lambda kb: (kb[0] * kb[1], kb[0], kb[1]))
    return [(kb, buckets[kb]) for kb in out_keys]


def match_image_pairs_gpu(
    features: Dict[int, ImageFeatures],
    pairs: List[Tuple[int, int]],
    config: MatchConfig | None = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Match an explicit list of image pairs on GPU using bucketed ``lax.scan`` chunks."""
    cfg = config or MatchConfig()
    if not pairs:
        return {}
    valid_pairs = [
        (i, j)
        for i, j in pairs
        if i in features
        and j in features
        and features[i].descriptors.shape[0] >= 2
        and features[j].descriptors.shape[0] >= 2
    ]
    if not valid_pairs:
        return {}

    used_ids = sorted({i for i, _j in valid_pairs} | {j for _i, j in valid_pairs})
    counts_by_id = {iid: int(features[iid].descriptors.shape[0]) for iid in used_ids}
    use_tc = _gpu_matmul_precision() is not None
    matches_dict: Dict[Tuple[int, int], np.ndarray] = {}

    # Tiny-pair fast path (<= 4 pairs): single uniform bucket + async dispatch + batched D2H readback
    if len(valid_pairs) <= 4:
        max_n = max(counts_by_id.values())
        uniform_bucket = bucket_size(max_n, min_bucket=512)
        gpu_descs: Dict[int, Tuple[jnp.ndarray, jnp.ndarray, int]] = {
            iid: _prepare_bucketed_desc(features[iid].descriptors, min_bucket=uniform_bucket)
            for iid in used_ids
        }
        pending_meta: List[Tuple[int, int, int]] = []
        pending_dev: List[Tuple[jnp.ndarray, jnp.ndarray]] = []
        for i, j in valid_pairs:
            d1, v1, n1 = gpu_descs[i]
            d2, v2, _n2 = gpu_descs[j]
            nn12, valid, _dist = _match_descriptors_jax(
                d1, d2, v1, v2, float(cfg.max_ratio), float(cfg.max_distance), cfg.cross_check, use_tc
            )
            pending_meta.append((i, j, n1))
            pending_dev.append((nn12, valid))

        pending_host = jax.device_get(pending_dev)
        for (i, j, n1), (nn12_h, valid_h) in zip(pending_meta, pending_host):
            valid_np = np.asarray(valid_h, dtype=bool)[:n1]
            idx1 = np.nonzero(valid_np)[0].astype(np.int32)
            if idx1.shape[0] >= cfg.min_num_matches:
                idx2 = np.asarray(nn12_h, dtype=np.int32)[:n1][valid_np]
                matches_dict[(i, j)] = np.stack([idx1, idx2], axis=-1)
        return matches_dict

    # Batched collection path: canonical (B1 <= B2) bucketing + FP16 GPU banks + double-buffered lax.scan
    chunk_pairs = 32
    max_bank_bytes = 768 * 1024 * 1024
    max_ratio_f = float(cfg.max_ratio)
    max_dist_f = float(cfg.max_distance)
    min_matches = int(cfg.min_num_matches)
    max_n_all = max(counts_by_id.values())
    min_b = 512 if max_n_all <= 512 else 1024
    merge_th = 256 if len(valid_pairs) >= 1024 else 32
    canon_items: List[Tuple[int, int, bool]] = []
    if cfg.cross_check:
        for orig_i, orig_j in valid_pairs:
            if _match_bucket_dim(counts_by_id[orig_i], min_bucket=min_b) > _match_bucket_dim(
                counts_by_id[orig_j], min_bucket=min_b
            ):
                canon_items.append((orig_j, orig_i, True))
            else:
                canon_items.append((orig_i, orig_j, False))
    else:
        canon_items = [(orig_i, orig_j, False) for orig_i, orig_j in valid_pairs]
    grouped = _group_pairs_by_desc_buckets(canon_items, counts_by_id, min_bucket=min_b, merge_threshold=merge_th)
    bank_elem_bytes = 4

    def _build_bank(id_list: List[int], B: int, D: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        K_img = len(id_list)
        d_raw = np.empty((K_img, B, D), dtype=np.float32)
        v_raw = np.zeros((K_img, B), dtype=bool)
        for slot, iid in enumerate(id_list):
            d_i = features[iid].descriptors
            n = d_i.shape[0]
            d_raw[slot, :n] = d_i
            if n < B:
                d_raw[slot, n:] = 0.0
            v_raw[slot, :n] = True
        d_j, v_j = jax.device_put((d_raw, v_raw))
        return _normalize_desc_bank_gpu(d_j, v_j, use_tc)

    for (B1, B2), bucket_pairs in grouped:
        D = int(features[bucket_pairs[0][0]].descriptors.shape[1])
        i_ids_all = sorted({item[0] for item in bucket_pairs})
        j_ids_all = sorted({item[1] for item in bucket_pairs})
        max_imgs_1 = max(1, max_bank_bytes // max(1, B1 * D * bank_elem_bytes))
        max_imgs_2 = max(1, max_bank_bytes // max(1, B2 * D * bank_elem_bytes))

        i_blocks = [i_ids_all[s : s + max_imgs_1] for s in range(0, len(i_ids_all), max_imgs_1)]
        j_blocks = [j_ids_all[s : s + max_imgs_2] for s in range(0, len(j_ids_all), max_imgs_2)]

        i_blk_of = {iid: bi for bi, blk in enumerate(i_blocks) for iid in blk}
        j_blk_of = {iid: bj for bj, blk in enumerate(j_blocks) for iid in blk}
        sub_map: Dict[Tuple[int, int], List[Tuple[int, int, bool]]] = {}
        for item in bucket_pairs:
            key = (i_blk_of[item[0]], j_blk_of[item[1]])
            sub_map.setdefault(key, []).append(item)

        def _drain_chunk(chunk_items, k_real_c, nn12_fut, valid_fut):
            nn12_h, valid_h = jax.device_get((nn12_fut, valid_fut))
            valid_np_c = np.asarray(valid_h, dtype=bool)[:k_real_c]
            nn12_np_c = np.asarray(nn12_h, dtype=np.int32)[:k_real_c]
            for loc, (ci, cj, is_flipped) in enumerate(chunk_items):
                n1 = counts_by_id[ci]
                v_i = valid_np_c[loc, :n1]
                idx1 = np.nonzero(v_i)[0].astype(np.int32)
                if idx1.shape[0] >= min_matches:
                    idx2 = nn12_np_c[loc, idx1]
                    if is_flipped:
                        matches_dict[(cj, ci)] = np.stack([idx2, idx1], axis=-1)
                    else:
                        matches_dict[(ci, cj)] = np.stack([idx1, idx2], axis=-1)

        for bi, i_blk in enumerate(i_blocks):
            needed_j = [bj for bj in range(len(j_blocks)) if (bi, bj) in sub_map]
            if not needed_j:
                continue
            d1_bank, v1_bank = _build_bank(i_blk, B1, D)
            i_pos = {iid: pos for pos, iid in enumerate(i_blk)}

            for bj in needed_j:
                j_blk = j_blocks[bj]
                sub_pairs = sub_map[(bi, bj)]
                if B1 == B2 and i_blk == j_blk:
                    d2_bank, v2_bank = d1_bank, v1_bank
                    j_pos = i_pos
                else:
                    d2_bank, v2_bank = _build_bank(j_blk, B2, D)
                    j_pos = {iid: pos for pos, iid in enumerate(j_blk)}

                prev_pending = None
                for start in range(0, len(sub_pairs), chunk_pairs):
                    chunk = sub_pairs[start : start + chunk_pairs]
                    k_real = len(chunk)
                    idx1_np = np.empty((chunk_pairs,), dtype=np.int32)
                    idx2_np = np.empty((chunk_pairs,), dtype=np.int32)
                    for loc, (i, j, _flipped) in enumerate(chunk):
                        idx1_np[loc] = i_pos[i]
                        idx2_np[loc] = j_pos[j]
                    if k_real < chunk_pairs:
                        idx1_np[k_real:] = idx1_np[k_real - 1]
                        idx2_np[k_real:] = idx2_np[k_real - 1]

                    idx1_j, idx2_j = jax.device_put((idx1_np, idx2_np))
                    nn12_c, valid_c = _match_pair_chunk_jax(
                        d1_bank,
                        v1_bank,
                        d2_bank,
                        v2_bank,
                        idx1_j,
                        idx2_j,
                        np.int32(k_real),
                        max_ratio_f,
                        max_dist_f,
                        cfg.cross_check,
                        use_tc,
                    )
                    if prev_pending is not None:
                        _drain_chunk(*prev_pending)
                    prev_pending = (chunk, k_real, nn12_c, valid_c)
                if prev_pending is not None:
                    _drain_chunk(*prev_pending)

    return matches_dict


def match_image_collection(
    features: Dict[int, ImageFeatures],
    config: MatchConfig | None = None,
    pose_priors: Optional[Dict[int, Tuple[np.ndarray, int]]] = None,
    global_descriptors: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Match candidate pairs in a collection using the configured COLMAP matcher on GPU."""
    cfg = config or MatchConfig()
    pairs = generate_image_pairs(
        sorted(features.keys()),
        config=cfg,
        features=features,
        pose_priors=pose_priors,
        global_descriptors=global_descriptors,
    )
    return match_image_pairs_gpu(features, pairs, config=cfg)


def transitive_match_pairs(
    existing_matches: Dict[Tuple[int, int], np.ndarray],
    features: Optional[Dict[int, ImageFeatures]] = None,
    config: MatchConfig | None = None,
    num_iterations: int = 1,
    min_shared_tracks: int = 15,
    *,
    attempted_pairs: Optional[Set[Tuple[int, int]]] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """COLMAP ``transitive_matcher``: expand matched pairs through 2-hop shared keypoint tracks.

    For every triad (A, B) and (B, C) not yet matched directly, counts transitive
    keypoint chains ``kp_a <-> kp_b <-> kp_c`` via vectorized sorted intersections and
    adds ``(A, C)`` either via GPU descriptor matching (if ``features`` provided) or direct
    transitive matches.
    """
    cfg = config or MatchConfig()
    result: Dict[Tuple[int, int], np.ndarray] = {}
    for (i, j), m in existing_matches.items():
        if i == j:
            continue
        if i < j:
            result[(i, j)] = m
        elif (j, i) not in result:
            m_arr = np.asarray(m, dtype=np.int32)
            result[(j, i)] = m_arr[:, ::-1].copy() if m_arr.ndim == 2 and m_arr.shape[1] == 2 else m_arr
    tried: Set[Tuple[int, int]] = set(result.keys())
    if attempted_pairs is not None:
        tried.update((a, b) if a < b else (b, a) for a, b in attempted_pairs if a != b)

    def _sorted_unique_side(keys_col: np.ndarray, vals_col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if keys_col.size == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
        order = np.argsort(keys_col, kind="mergesort")
        ks = keys_col[order]
        vs = vals_col[order]
        keep = np.empty(ks.size, dtype=bool)
        keep[-1] = True
        if ks.size > 1:
            keep[:-1] = ks[:-1] != ks[1:]
        return ks[keep], vs[keep]

    for _ in range(max(1, num_iterations)):
        adj: Dict[int, List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
        for (i, j), m in result.items():
            m_arr = np.asarray(m, dtype=np.int32)
            if m_arr.ndim != 2 or m_arr.shape[0] == 0:
                continue
            ki, vi = _sorted_unique_side(m_arr[:, 0], m_arr[:, 1])
            kj, vj = _sorted_unique_side(m_arr[:, 1], m_arr[:, 0])
            adj[i].append((j, ki, vi))
            adj[j].append((i, kj, vj))

        new_direct: Dict[Tuple[int, int], List[np.ndarray]] = defaultdict(list)
        for _b, nbs in adj.items():
            for idx1 in range(len(nbs)):
                a, kb_a, ka_arr = nbs[idx1]
                if kb_a.size < min_shared_tracks:
                    continue
                for idx2 in range(idx1 + 1, len(nbs)):
                    c, kb_c, kc_arr = nbs[idx2]
                    if a == c or kb_c.size < min_shared_tracks:
                        continue
                    pair = (a, c) if a < c else (c, a)
                    if pair in tried:
                        continue
                    pos = np.searchsorted(kb_c, kb_a)
                    in_r = pos < kb_c.size
                    pos_s = np.where(in_r, pos, 0)
                    hit = in_r & (kb_c[pos_s] == kb_a)
                    n_hit = int(np.count_nonzero(hit))
                    if n_hit < min_shared_tracks:
                        continue
                    ka_h = ka_arr[hit]
                    kc_h = kc_arr[pos_s[hit]]
                    if a < c:
                        new_direct[pair].append(np.stack([ka_h, kc_h], axis=-1))
                    else:
                        new_direct[pair].append(np.stack([kc_h, ka_h], axis=-1))

        if not new_direct:
            break

        cand_pairs = [
            p for p, parts in new_direct.items() if sum(arr.shape[0] for arr in parts) >= min_shared_tracks
        ]
        if not cand_pairs:
            break
        tried.update(cand_pairs)
        if attempted_pairs is not None:
            attempted_pairs.update(cand_pairs)
        prev_count = len(result)
        if features is not None:
            gpu_matched = match_image_pairs_gpu(features, cand_pairs, config=cfg)
            result.update(gpu_matched)
        else:
            for p in cand_pairs:
                stacked = np.concatenate(new_direct[p], axis=0)
                uniq = np.unique(stacked, axis=0).astype(np.int32, copy=False)
                if uniq.shape[0] >= cfg.min_num_matches:
                    result[p] = uniq
        if len(result) == prev_count:
            break

    return result

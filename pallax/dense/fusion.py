"""Pure JAX-CUDA Multi-View Stereo Fusion (COLMAP-parity consistency filtering & deduplication)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import FusionConfig
from pallax.dense._common import _bilinear_coords_and_weights, _sort_and_group_quantized_coords
from pallax.dense.mvs import DenseViewEstimate, _compute_ray_grid, load_view_mask
from pallax.geometry.se3 import safe_normalize
from pallax.geometry.undistort import UndistortedView
from pallax.kernels.buckets import coarse_bucket_size, pad_array
from pallax.kernels.compilation import pallax_jit


@dataclass
class FusedPointCloud:
    """Dense colored oriented 3D point cloud from Multi-View Stereo Fusion."""

    xyz: np.ndarray  # (N, 3) float32
    normals: np.ndarray  # (N, 3) float32 unit world normals
    rgb: np.ndarray  # (N, 3) uint8
    support_views: np.ndarray  # (N,) int32 number of consistent views


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FusionParams:
    """Dynamic scalar thresholds for multi-view geometric/photometric fusion."""

    max_reproj_error: jax.Array
    max_depth_error: jax.Array
    min_cos_normal: jax.Array
    max_ncc_cost: jax.Array
    src_cost_thresh: jax.Array
    max_cos_tri_angle: jax.Array
    min_consistent: jax.Array
    bmin: jax.Array
    bmax: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FusionViewBank:
    """Device-resident shared bank of uniform-resolution view maps and camera poses."""

    depths: jax.Array   # (V, H0, W0) float32
    normals: jax.Array  # (V, H0, W0, 3) float32
    costs: jax.Array    # (V, H0, W0) float32
    rgb_s: jax.Array    # (V, Hs, Ws, 3) uint8 (pre-strided)
    Ks: jax.Array       # (V, 3, 3) float32
    Rs: jax.Array       # (V, 3, 3) float32
    ts: jax.Array       # (V, 3) float32


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class FusionPoolState:
    """GPU-resident streaming compaction pool carried across fusion view chunks."""

    visited_u8: jax.Array  # (V, H0 * W0) uint8 or (1, 1)
    pool_xyz: jax.Array    # (P_cap, 3) float32
    pool_nrm: jax.Array    # (P_cap, 3) float32
    pool_rgb: jax.Array    # (P_cap, 3) uint8
    pool_cnt: jax.Array    # (P_cap,) int32
    offset: jax.Array      # int32 scalar: kept points written into pool
    g_min: jax.Array       # (3,) float32 running min xyz
    g_max: jax.Array       # (3,) float32 running max xyz


def _bilinear_sample_multi_2d(
    sd: jnp.ndarray,
    sc: jnp.ndarray,
    sn: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    bank_idx: Optional[jnp.ndarray] = None,
    valid_h: Optional[jnp.ndarray] = None,
    valid_w: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample depth, cost, and 3-channel normal at ``(u, v)`` computing weights once."""
    H, W = sd.shape[-2], sd.shape[-1]
    x0, y0, x1, y1, wx, wy, in_b = _bilinear_coords_and_weights(
        H, W, u, v, valid_h=valid_h, valid_w=valid_w
    )
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx

    if bank_idx is not None:
        d_val = (
            w00 * sd[bank_idx, y0, x0]
            + w01 * sd[bank_idx, y0, x1]
            + w10 * sd[bank_idx, y1, x0]
            + w11 * sd[bank_idx, y1, x1]
        )
        c_val = (
            w00 * sc[bank_idx, y0, x0]
            + w01 * sc[bank_idx, y0, x1]
            + w10 * sc[bank_idx, y1, x0]
            + w11 * sc[bank_idx, y1, x1]
        )
        n_val = (
            w00[..., None] * sn[bank_idx, y0, x0]
            + w01[..., None] * sn[bank_idx, y0, x1]
            + w10[..., None] * sn[bank_idx, y1, x0]
            + w11[..., None] * sn[bank_idx, y1, x1]
        )
    else:
        d_val = w00 * sd[y0, x0] + w01 * sd[y0, x1] + w10 * sd[y1, x0] + w11 * sd[y1, x1]
        c_val = w00 * sc[y0, x0] + w01 * sc[y0, x1] + w10 * sc[y1, x0] + w11 * sc[y1, x1]
        n_val = (
            w00[..., None] * sn[y0, x0]
            + w01[..., None] * sn[y0, x1]
            + w10[..., None] * sn[y1, x0]
            + w11[..., None] * sn[y1, x1]
        )
    return d_val, c_val, n_val, in_b


def _fuse_single_view_impl(
    ref_depth: jnp.ndarray,
    ref_normal: jnp.ndarray,
    ref_cost: jnp.ndarray,
    ref_K: jnp.ndarray,
    ref_R: jnp.ndarray,
    ref_t: jnp.ndarray,
    src_depths: jnp.ndarray,
    src_normals: jnp.ndarray,
    src_costs: jnp.ndarray,
    src_Ks: jnp.ndarray,
    src_Rs: jnp.ndarray,
    src_ts: jnp.ndarray,
    max_reproj_error: float,
    max_depth_error: float,
    min_cos_normal: float,
    max_ncc_cost: float,
    src_cost_thresh: float,
    max_cos_tri_angle: float,
    src_indices: Optional[jnp.ndarray] = None,
    stride: int = 1,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Check geometric, normal, triangulation-angle & bidirectional-cost consistency on GPU.

    Returns:
        xyz_fused: ``(H_s, W_s, 3)`` average consistent 3D world position.
        normal_fused: ``(H_s, W_s, 3)`` average consistent unit world normal.
        consistent_count: ``(H_s, W_s)`` int32 count of consistent source views (``-1`` if invalid ref pixel).
        src_flat_indices: ``(S, H_s, W_s)`` int32 flat source pixel index ``iy * Ws + ix`` for
            consistent matches (``-1`` otherwise), enabling fast COLMAP-style cross-view
            ``visited`` deduplication without serial graph traversal.
    """
    H0, W0 = ref_depth.shape
    _pool_n, Hs, Ws = src_depths.shape
    S = int(src_indices.shape[0]) if src_indices is not None else int(_pool_n)
    ref_fx = jnp.where(jnp.isfinite(ref_K[0, 0]) & (jnp.abs(ref_K[0, 0]) > 1e-6), ref_K[0, 0], jnp.float32(1.0))
    ref_fy = jnp.where(jnp.isfinite(ref_K[1, 1]) & (jnp.abs(ref_K[1, 1]) > 1e-6), ref_K[1, 1], jnp.float32(1.0))

    if stride > 1:
        ref_depth_s = ref_depth[::stride, ::stride]
        ref_normal_s = ref_normal[::stride, ::stride]
        ref_cost_s = ref_cost[::stride, ::stride]
        ys = jnp.arange(0, H0, stride, dtype=jnp.float32)
        xs = jnp.arange(0, W0, stride, dtype=jnp.float32)
    else:
        ref_depth_s = ref_depth
        ref_normal_s = ref_normal
        ref_cost_s = ref_cost
        ys = jnp.arange(H0, dtype=jnp.float32)
        xs = jnp.arange(W0, dtype=jnp.float32)
    rays = _compute_ray_grid(H0, W0, ref_K, stride=stride)
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")
    H, W = ref_depth_s.shape

    # Reference 3D points, normals, and unit viewing rays in world coordinates
    ref_valid = (
        jnp.isfinite(ref_depth_s)
        & (ref_depth_s > 1e-4)
        & jnp.isfinite(ref_cost_s)
        & (ref_cost_s <= max_ncc_cost)
        & jnp.all(jnp.isfinite(ref_normal_s), axis=-1)
    )
    ref_depth_safe = jnp.where(ref_valid, ref_depth_s, jnp.float32(1.0))
    ref_normal_safe = jnp.where(
        ref_valid[:, :, None], ref_normal_s, jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
    )
    def _matvec_3x3_hw(M: jnp.ndarray, v: jnp.ndarray, *, transpose: bool = False) -> jnp.ndarray:
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        if transpose:
            return jnp.stack(
                [
                    M[0, 0] * x + M[1, 0] * y + M[2, 0] * z,
                    M[0, 1] * x + M[1, 1] * y + M[2, 1] * z,
                    M[0, 2] * x + M[1, 2] * y + M[2, 2] * z,
                ],
                axis=-1,
            )
        return jnp.stack(
            [
                M[0, 0] * x + M[0, 1] * y + M[0, 2] * z,
                M[1, 0] * x + M[1, 1] * y + M[1, 2] * z,
                M[2, 0] * x + M[2, 1] * y + M[2, 2] * z,
            ],
            axis=-1,
        )

    p_ref_cam = ref_depth_safe[:, :, None] * rays  # (H, W, 3)
    p_world = _matvec_3x3_hw(ref_R, p_ref_cam - ref_t[None, None, :], transpose=True)
    n_world = safe_normalize(_matvec_3x3_hw(ref_R, ref_normal_safe, transpose=True), eps=1e-8)

    C_ref = -jnp.einsum("ji,j->i", ref_R, ref_t)
    ray_ref_u = safe_normalize(p_world - C_ref[None, None, :], eps=1e-8)

    def check_source(carry, s_idx):
        sum_xyz, sum_nrm, count = carry
        b_idx = src_indices[s_idx] if src_indices is not None else s_idx
        Ks = src_Ks[b_idx]
        Rs = src_Rs[b_idx]
        ts = src_ts[b_idx]
        fx_s = jnp.where(jnp.isfinite(Ks[0, 0]) & (jnp.abs(Ks[0, 0]) > 1e-6), Ks[0, 0], jnp.float32(1.0))
        fy_s = jnp.where(jnp.isfinite(Ks[1, 1]) & (jnp.abs(Ks[1, 1]) > 1e-6), Ks[1, 1], jnp.float32(1.0))
        vh = src_hws[s_idx, 0] if src_hws is not None else None
        vw = src_hws[s_idx, 1] if src_hws is not None else None

        # Project reference world point into source view
        p_sc = _matvec_3x3_hw(Rs, p_world) + ts[None, None, :]
        z_proj = p_sc[:, :, 2]
        sz = jnp.where(z_proj > 1e-4, z_proj, 1e-4)
        u_s = fx_s * (p_sc[:, :, 0] / sz) + Ks[0, 2] - 0.5
        v_s = fy_s * (p_sc[:, :, 1] / sz) + Ks[1, 2] - 0.5

        if src_indices is not None:
            d_src, c_src, n_src_cam, in_b = _bilinear_sample_multi_2d(
                src_depths, src_costs, src_normals, u_s, v_s, bank_idx=b_idx, valid_h=vh, valid_w=vw
            )
        else:
            d_src, c_src, n_src_cam, in_b = _bilinear_sample_multi_2d(
                src_depths[b_idx], src_costs[b_idx], src_normals[b_idx], u_s, v_s, valid_h=vh, valid_w=vw
            )
        src_finite = (
            jnp.isfinite(d_src) & jnp.isfinite(c_src) & jnp.all(jnp.isfinite(n_src_cam), axis=-1)
        )
        d_src_safe = jnp.where(src_finite, d_src, jnp.float32(0.0))
        n_src_cam_safe = jnp.where(
            src_finite[:, :, None], n_src_cam, jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
        )
        n_src_w = safe_normalize(_matvec_3x3_hw(Rs, n_src_cam_safe, transpose=True), eps=1e-8)

        # Back-project source estimated 3D point into reference view
        x_sc = (u_s + 0.5 - Ks[0, 2]) / fx_s * d_src_safe
        y_sc = (v_s + 0.5 - Ks[1, 2]) / fy_s * d_src_safe
        p_src_est_cam = jnp.stack([x_sc, y_sc, d_src_safe], axis=-1)
        p_src_w = _matvec_3x3_hw(Rs, p_src_est_cam - ts[None, None, :], transpose=True)

        p_back = _matvec_3x3_hw(ref_R, p_src_w) + ref_t[None, None, :]
        zb = jnp.where(p_back[:, :, 2] > 1e-4, p_back[:, :, 2], 1e-4)
        u_b = ref_fx * (p_back[:, :, 0] / zb) + ref_K[0, 2] - 0.5
        v_b = ref_fy * (p_back[:, :, 1] / zb) + ref_K[1, 2] - 0.5
        reproj_err = jnp.sqrt((u_b - xx) ** 2 + (v_b - yy) ** 2 + 1e-8)

        rel_depth_err = jnp.abs(d_src_safe - z_proj) / jnp.maximum(z_proj, 1e-4)
        cos_nrm = jnp.sum(n_world * n_src_w, axis=-1)

        # Triangulation parallax angle check (rejects distant sky/horizon & weak baseline noise)
        C_src = -jnp.einsum("ji,j->i", Rs, ts)
        ray_src_u = safe_normalize(p_world - C_src[None, None, :], eps=1e-8)
        cos_tri = jnp.sum(ray_ref_u * ray_src_u, axis=-1)
        tri_ok = (cos_tri <= max_cos_tri_angle) & (cos_tri >= -0.99)

        ok = (
            ref_valid
            & in_b
            & src_finite
            & (z_proj > 1e-4)
            & (d_src_safe > 1e-4)
            & (c_src <= src_cost_thresh)
            & tri_ok
            & (rel_depth_err <= max_depth_error)
            & (reproj_err <= max_reproj_error)
            & (cos_nrm >= min_cos_normal)
            & jnp.all(jnp.isfinite(p_src_w), axis=-1)
        )
        if src_valid is not None:
            ok = ok & src_valid[s_idx]

        ok_3 = ok[:, :, None]
        sum_xyz = sum_xyz + jnp.where(ok_3, p_src_w, jnp.float32(0.0))
        sum_nrm = sum_nrm + jnp.where(ok_3, n_src_w, jnp.float32(0.0))
        count = count + ok.astype(jnp.int32)

        u_s_safe = jnp.where(jnp.isfinite(u_s), u_s, jnp.float32(0.0))
        v_s_safe = jnp.where(jnp.isfinite(v_s), v_s, jnp.float32(0.0))
        ix_s = jnp.clip(jnp.rint(u_s_safe).astype(jnp.int32), 0, max(Ws - 1, 0))
        iy_s = jnp.clip(jnp.rint(v_s_safe).astype(jnp.int32), 0, max(Hs - 1, 0))
        src_flat = jnp.where(ok, iy_s * Ws + ix_s, jnp.int32(-1))
        return (sum_xyz, sum_nrm, count), src_flat

    init_carry = (p_world, n_world, jnp.zeros((H, W), dtype=jnp.int32))
    (sum_xyz, sum_nrm, count), src_flat_all = jax.lax.scan(check_source, init_carry, jnp.arange(S))

    denom = (count + 1).astype(jnp.float32)[:, :, None]
    xyz_fused = sum_xyz / denom
    nrm_fused = safe_normalize(sum_nrm, eps=1e-8)
    count_out = jnp.where(ref_valid, count, jnp.int32(-1))
    return xyz_fused, nrm_fused, count_out, src_flat_all


_fuse_single_view_gpu = pallax_jit(_fuse_single_view_impl, static_argnames=("stride",))


@pallax_jit
def _fuse_views_batch_gpu(
    ref_depths: jnp.ndarray,
    ref_normals: jnp.ndarray,
    ref_costs: jnp.ndarray,
    ref_Ks: jnp.ndarray,
    ref_Rs: jnp.ndarray,
    ref_ts: jnp.ndarray,
    src_depths_b: jnp.ndarray,
    src_normals_b: jnp.ndarray,
    src_costs_b: jnp.ndarray,
    src_Ks_b: jnp.ndarray,
    src_Rs_b: jnp.ndarray,
    src_ts_b: jnp.ndarray,
    max_reproj_error: float,
    max_depth_error: float,
    min_cos_normal: float,
    max_ncc_cost: float,
    src_cost_thresh: float,
    max_cos_tri_angle: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched ``jax.vmap`` multi-view geometric consistency fusion across ``B_v`` views."""
    return jax.vmap(
        lambda rd, rn, rc, rK, rR, rt, sd, sn, sc, sK, sR, st: _fuse_single_view_impl(
            rd,
            rn,
            rc,
            rK,
            rR,
            rt,
            sd,
            sn,
            sc,
            sK,
            sR,
            st,
            max_reproj_error,
            max_depth_error,
            min_cos_normal,
            max_ncc_cost,
            src_cost_thresh,
            max_cos_tri_angle,
        )
    )(
        ref_depths,
        ref_normals,
        ref_costs,
        ref_Ks,
        ref_Rs,
        ref_ts,
        src_depths_b,
        src_normals_b,
        src_costs_b,
        src_Ks_b,
        src_Rs_b,
        src_ts_b,
    )


def _apply_chunk_visited_gpu(
    visited_u8: jnp.ndarray,     # (V, H0 * W0) uint8
    xyz_s: jnp.ndarray,          # (B_v, Hs, Ws, 3) float32
    cnt_s: jnp.ndarray,          # (B_v, Hs, Ws) int32
    sflat_s: jnp.ndarray,        # (B_v, S, Hs, Ws) int32
    view_pos_b: jnp.ndarray,     # (B_v,) int32
    src_pos_b: jnp.ndarray,      # (B_v, S) int32
    valid_view_b: jnp.ndarray,   # (B_v,) bool
    mask_s: jnp.ndarray,         # (B_v, Hs, Ws) bool
    min_consistent: jnp.ndarray, # int32 scalar
    bmin: jnp.ndarray,           # (3,) float32
    bmax: jnp.ndarray,           # (3,) float32
    H0: int,
    W0: int,
    stride: int,
    use_bbox: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """GPU-resident sequential cross-view ``visited`` deduplication (zero ``sflat_s`` D2H!)."""
    B_v, S, Hs, Ws = sflat_s.shape
    init_keep = jnp.zeros((B_v, Hs, Ws), dtype=bool)

    def _step_view(loc_i, carry):
        vis_cur, keep_cur = carry
        v_ok = valid_view_b[loc_i]
        vid = view_pos_b[loc_i]

        vis_2d = vis_cur[vid].reshape(H0, W0)
        keep_i = (
            v_ok
            & (cnt_s[loc_i] >= min_consistent)
            & mask_s[loc_i]
            & (vis_2d[::stride, ::stride] == 0)
        )
        if use_bbox:
            xyz_i = xyz_s[loc_i]
            in_box = jnp.all(xyz_i >= bmin[None, None, :], axis=-1) & jnp.all(
                xyz_i <= bmax[None, None, :], axis=-1
            )
            keep_i = keep_i & in_box

        keep_u8 = keep_i.astype(jnp.uint8)
        vis_2d_new = vis_2d.at[::stride, ::stride].max(keep_u8)
        vis_cur = vis_cur.at[vid].set(vis_2d_new.reshape(H0 * W0))

        keep_flat = keep_i.reshape(-1)
        keep_u8_flat = keep_flat.astype(jnp.uint8)

        def _mark_src(k_s, vis_acc):
            sid = src_pos_b[loc_i, k_s]
            hits = sflat_s[loc_i, k_s].reshape(-1)
            mark = keep_flat & (hits >= 0)
            safe_hits = jnp.where(mark, hits, jnp.int32(0))
            return vis_acc.at[sid, safe_hits].max(jnp.where(mark, keep_u8_flat, jnp.uint8(0)))

        vis_cur = jax.lax.fori_loop(0, S, _mark_src, vis_cur)

        keep_cur = keep_cur.at[loc_i].set(keep_i)
        return (vis_cur, keep_cur)

    return jax.lax.fori_loop(0, B_v, _step_view, (visited_u8, init_keep))


def _eval_chunk_consistency_and_keep(
    bank: FusionViewBank,
    visited_u8: jnp.ndarray,
    ref_pos_b: jnp.ndarray,
    src_pos_b: jnp.ndarray,
    valid_view_b: jnp.ndarray,
    mask_s: Optional[jnp.ndarray],
    src_valid_b: Optional[jnp.ndarray],
    params: FusionParams,
    *,
    stride: int,
    use_bbox: bool,
    use_dedup: bool,
    use_mask: bool,
    compute_gsd: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run batched consistency check, visited dedup, and per-view GSD estimation for one view chunk."""
    H0, W0 = bank.depths.shape[1], bank.depths.shape[2]

    def _one_view(rp, sp, sv):
        return _fuse_single_view_impl(
            bank.depths[rp],
            bank.normals[rp],
            bank.costs[rp],
            bank.Ks[rp],
            bank.Rs[rp],
            bank.ts[rp],
            bank.depths,
            bank.normals,
            bank.costs,
            bank.Ks,
            bank.Rs,
            bank.ts,
            params.max_reproj_error,
            params.max_depth_error,
            params.min_cos_normal,
            params.max_ncc_cost,
            params.src_cost_thresh,
            params.max_cos_tri_angle,
            src_indices=sp,
            stride=stride,
            src_valid=sv,
        )

    in_axes = (0, 0, 0 if src_valid_b is not None else None)
    xyz_s, nrm_s, cnt_s, sflat_s = jax.vmap(_one_view, in_axes=in_axes)(ref_pos_b, src_pos_b, src_valid_b)

    if use_dedup:
        mask_eff = mask_s if (use_mask and mask_s is not None) else jnp.ones(xyz_s.shape[:3], dtype=bool)
        visited_u8, keep_b = _apply_chunk_visited_gpu(
            visited_u8,
            xyz_s,
            cnt_s,
            sflat_s,
            ref_pos_b,
            src_pos_b,
            valid_view_b,
            mask_eff,
            params.min_consistent,
            params.bmin,
            params.bmax,
            H0,
            W0,
            stride,
            use_bbox,
        )
    else:
        keep_b = valid_view_b[:, None, None] & (cnt_s >= params.min_consistent)
        if use_mask and mask_s is not None:
            keep_b = keep_b & mask_s
        if use_bbox:
            in_box = jnp.all(xyz_s >= params.bmin[None, None, None, :], axis=-1) & jnp.all(
                xyz_s <= params.bmax[None, None, None, :], axis=-1
            )
            keep_b = keep_b & in_box

    acc_dt = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    if compute_gsd:
        def _view_gsd(rp, kv):
            dv = bank.depths[rp, ::stride, ::stride].reshape(-1)
            kf = kv.reshape(-1)
            nk = jnp.sum(kf, dtype=jnp.int32)
            sd = jnp.sort(jnp.where(kf, dv, jnp.float32(jnp.inf)))
            lo = jnp.maximum((nk - jnp.int32(1)) // jnp.int32(2), jnp.int32(0))
            hi = jnp.maximum(nk // jnp.int32(2), jnp.int32(0))
            med = acc_dt(0.5) * (sd[lo].astype(acc_dt) + sd[hi].astype(acc_dt))
            fx = jnp.maximum(bank.Ks[rp, 0, 0].astype(acc_dt), acc_dt(1.0))
            return jnp.where(nk > jnp.int32(0), med / fx, acc_dt(-1.0))

        gsd_b = jax.vmap(_view_gsd)(ref_pos_b, keep_b)
    else:
        gsd_b = jnp.full((ref_pos_b.shape[0],), acc_dt(-1.0), dtype=acc_dt)

    return visited_u8, xyz_s, nrm_s, cnt_s, keep_b, gsd_b


def _fuse_and_compact_chunk_core(
    bank: FusionViewBank,
    state: FusionPoolState,
    ref_pos_b: jnp.ndarray,
    src_pos_b: jnp.ndarray,
    valid_view_b: jnp.ndarray,
    mask_s: Optional[jnp.ndarray],
    src_valid_b: Optional[jnp.ndarray],
    params: FusionParams,
    *,
    stride: int,
    use_bbox: bool,
    use_dedup: bool,
    use_mask: bool,
    compute_gsd: bool,
) -> Tuple[FusionPoolState, jnp.ndarray]:
    """Fused consistency check + visited dedup + direct prefix-sum scatter into ``FusionPoolState``."""
    visited_u8, xyz_s, nrm_s, cnt_s, keep_b, gsd_b = _eval_chunk_consistency_and_keep(
        bank,
        state.visited_u8,
        ref_pos_b,
        src_pos_b,
        valid_view_b,
        mask_s,
        src_valid_b,
        params,
        stride=stride,
        use_bbox=use_bbox,
        use_dedup=use_dedup,
        use_mask=use_mask,
        compute_gsd=compute_gsd,
    )

    # Prefix-sum compact kept pixels directly into the donated GPU pool (single HBM write, zero sync!)
    B_v, Hs, Ws = keep_b.shape
    n_tot = B_v * Hs * Ws
    P_cap = state.pool_xyz.shape[0]
    keep_f = keep_b.reshape(n_tot)
    pos = jnp.cumsum(keep_f, dtype=jnp.int32) - jnp.int32(1)
    n_kept = jnp.sum(keep_f, dtype=jnp.int32)
    dst = jnp.where(keep_f, state.offset + pos, jnp.int32(P_cap))

    xyz_f = xyz_s.reshape(n_tot, 3)
    nrm_f = nrm_s.reshape(n_tot, 3)
    rgb_f = bank.rgb_s[ref_pos_b].reshape(n_tot, 3)
    cnt_f = cnt_s.reshape(n_tot)

    pool_xyz = state.pool_xyz.at[dst].set(xyz_f, mode="drop")
    pool_nrm = state.pool_nrm.at[dst].set(nrm_f, mode="drop")
    pool_rgb = state.pool_rgb.at[dst].set(rgb_f, mode="drop")
    pool_cnt = state.pool_cnt.at[dst].set(cnt_f, mode="drop")

    c_min = jnp.min(jnp.where(keep_f[:, None], xyz_f, jnp.float32(jnp.inf)), axis=0)
    c_max = jnp.max(jnp.where(keep_f[:, None], xyz_f, jnp.float32(-jnp.inf)), axis=0)
    new_state = FusionPoolState(
        visited_u8=visited_u8,
        pool_xyz=pool_xyz,
        pool_nrm=pool_nrm,
        pool_rgb=pool_rgb,
        pool_cnt=pool_cnt,
        offset=state.offset + n_kept,
        g_min=jnp.minimum(state.g_min, c_min),
        g_max=jnp.maximum(state.g_max, c_max),
    )
    return new_state, gsd_b


@pallax_jit(static_argnames=("stride", "use_bbox", "use_dedup", "use_mask", "compute_gsd", "enable_vox"))
def _fuse_single_chunk_fused_gpu(
    bank: FusionViewBank,
    src_pos_all: jnp.ndarray,              # (V, S) int32
    mask_all: Optional[jnp.ndarray],       # (V, Hs, Ws) bool or None
    src_valid_all: Optional[jnp.ndarray],  # (V, S) bool or None
    params: FusionParams,
    explicit_voxel: jnp.ndarray,           # float32 scalar
    voxel_gsd_factor: jnp.ndarray,         # float32 scalar
    stride: int,
    use_bbox: bool,
    use_dedup: bool,
    use_mask: bool,
    compute_gsd: bool,
    enable_vox: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-launch GPU fusion + visited dedup + GSD median + conditional voxel merge.

    Eliminates all eager host allocations, ``lax.scan`` overhead, intermediate D2H syncs,
    and staging-pool copies for single-chunk scenes (``V <= B_v``, ``V * Hs * Ws <= 524_288``).
    """
    V, H0, W0 = bank.depths.shape
    ref_pos_b = jnp.arange(V, dtype=jnp.int32)
    valid_view_b = jnp.ones((V,), dtype=bool)
    visited_u8 = (
        jnp.zeros((V, H0 * W0), dtype=jnp.uint8)
        if use_dedup
        else jnp.zeros((1, 1), dtype=jnp.uint8)
    )
    _vis, xyz_s, nrm_s, cnt_s, keep_b, gsd_b = _eval_chunk_consistency_and_keep(
        bank,
        visited_u8,
        ref_pos_b,
        src_pos_all,
        valid_view_b,
        mask_all,
        src_valid_all,
        params,
        stride=stride,
        use_bbox=use_bbox,
        use_dedup=use_dedup,
        use_mask=use_mask,
        compute_gsd=compute_gsd,
    )

    B_v, Hs, Ws = keep_b.shape
    n_tot = B_v * Hs * Ws
    xyz_f = xyz_s.reshape(n_tot, 3)
    nrm_f = nrm_s.reshape(n_tot, 3)
    rgb_f = bank.rgb_s.reshape(n_tot, 3)
    cnt_f = cnt_s.reshape(n_tot)
    keep_f = keep_b.reshape(n_tot)
    n_kept = jnp.sum(keep_f, dtype=jnp.int32)

    def _compact_only():
        pos = jnp.cumsum(keep_f, dtype=jnp.int32) - jnp.int32(1)
        dst = jnp.where(keep_f, pos, jnp.int32(n_tot))
        idx = jnp.zeros((n_tot,), dtype=jnp.int32).at[dst].set(
            jnp.arange(n_tot, dtype=jnp.int32), mode="drop"
        )
        return xyz_f[idx], nrm_f[idx], rgb_f[idx], cnt_f[idx], n_kept, jnp.bool_(False)

    use_x64 = bool(jax.config.jax_enable_x64)
    acc_dt = jnp.float64 if use_x64 else jnp.float32
    if not enable_vox:
        xo, no, ro, co, n_out, did_vox = _compact_only()
        return xo, no, ro, co, n_out, did_vox, acc_dt(0.0)

    if compute_gsd:
        valid_g = jnp.isfinite(gsd_b) & (gsd_b > acc_dt(0.0))
        n_g = jnp.sum(valid_g, dtype=jnp.int32)
        sg = jnp.sort(jnp.where(valid_g, gsd_b.astype(acc_dt), acc_dt(jnp.inf)))
        glo = jnp.maximum((n_g - jnp.int32(1)) // jnp.int32(2), jnp.int32(0))
        ghi = jnp.maximum(n_g // jnp.int32(2), jnp.int32(0))
        med_gsd = acc_dt(0.5) * (sg[glo] + sg[ghi])
        eff_voxel = jnp.where(n_g > jnp.int32(0), med_gsd * voxel_gsd_factor.astype(acc_dt), acc_dt(0.0))
    else:
        eff_voxel = explicit_voxel.astype(acc_dt)

    valid_pts = keep_f & jnp.all(jnp.isfinite(xyz_f), axis=-1) & jnp.all(jnp.isfinite(nrm_f), axis=-1)
    n_valid_pts = jnp.sum(valid_pts, dtype=jnp.int32)
    g_min = jnp.min(jnp.where(valid_pts[:, None], xyz_f, jnp.float32(jnp.inf)), axis=0)
    g_max = jnp.max(jnp.where(valid_pts[:, None], xyz_f, jnp.float32(-jnp.inf)), axis=0)

    eff_v_acc = eff_voxel.astype(acc_dt)
    v_pos = jnp.isfinite(eff_v_acc) & (eff_v_acc > acc_dt(0.0))
    inv_v = jnp.where(v_pos, acc_dt(1.0) / jnp.where(v_pos, eff_v_acc, acc_dt(1.0)), acc_dt(0.0))
    max_abs_vox = (
        jnp.maximum(jnp.max(jnp.abs(g_min.astype(acc_dt))), jnp.max(jnp.abs(g_max.astype(acc_dt)))) * inv_v
    )
    span_vox = jnp.max(g_max.astype(acc_dt) - g_min.astype(acc_dt)) * inv_v
    span_lim = acc_dt(1 << 19) if use_x64 else acc_dt(1 << 22)
    abs_lim = acc_dt(1e15) if use_x64 else acc_dt(1e6)
    size_ok = (n_valid_pts > jnp.int32(0)) if use_x64 else (n_valid_pts >= jnp.int32(4096))
    can_vox = (
        size_ok
        & v_pos
        & jnp.isfinite(inv_v)
        & (inv_v > acc_dt(0.0))
        & jnp.all(jnp.isfinite(g_min))
        & jnp.all(jnp.isfinite(g_max))
        & jnp.isfinite(span_vox)
        & (span_vox < span_lim)
        & (max_abs_vox < abs_lim)
    )
    inv_v_safe = jnp.where(can_vox, inv_v, acc_dt(1.0))

    def _do_vox():
        xo, no, ro, co, n_vox = _voxel_merge_impl(xyz_f, nrm_f, rgb_f, cnt_f, valid_pts, inv_v_safe)
        return xo, no, ro, co, n_vox, jnp.bool_(True)

    xo, no, ro, co, n_out, did_vox = jax.lax.cond(can_vox, _do_vox, _compact_only)
    return xo, no, ro, co, n_out, did_vox, eff_voxel


@pallax_jit(static_argnames=("P_cap", "stride", "use_bbox", "use_dedup", "use_mask", "compute_gsd"))
def _fuse_all_chunks_scan_gpu(
    bank: FusionViewBank,
    ref_pos_chunks: jnp.ndarray,     # (N_c, B_v) int32
    src_pos_chunks: jnp.ndarray,     # (N_c, B_v, S) int32
    valid_view_chunks: jnp.ndarray,  # (N_c, B_v) bool
    mask_chunks: Optional[jnp.ndarray],
    src_valid_chunks: Optional[jnp.ndarray],
    params: FusionParams,
    P_cap: int,
    stride: int,
    use_bbox: bool,
    use_dedup: bool,
    use_mask: bool,
    compute_gsd: bool,
) -> Tuple[FusionPoolState, jnp.ndarray]:
    """Single-dispatch ``lax.scan`` allocating & filling a GPU compaction pool across all chunks."""
    V, H0, W0 = bank.depths.shape
    init_state = FusionPoolState(
        visited_u8=(
            jnp.zeros((V, H0 * W0), dtype=jnp.uint8)
            if use_dedup
            else jnp.zeros((1, 1), dtype=jnp.uint8)
        ),
        pool_xyz=jnp.zeros((P_cap, 3), dtype=jnp.float32),
        pool_nrm=jnp.zeros((P_cap, 3), dtype=jnp.float32),
        pool_rgb=jnp.zeros((P_cap, 3), dtype=jnp.uint8),
        pool_cnt=jnp.zeros((P_cap,), dtype=jnp.int32),
        offset=jnp.int32(0),
        g_min=jnp.full((3,), jnp.float32(jnp.inf), dtype=jnp.float32),
        g_max=jnp.full((3,), jnp.float32(-jnp.inf), dtype=jnp.float32),
    )
    has_m = use_mask and (mask_chunks is not None)
    has_sv = src_valid_chunks is not None

    def _scan_body(state: FusionPoolState, chunk_in):
        rp_b, sp_b, vv_b = chunk_in[0], chunk_in[1], chunk_in[2]
        idx_i = 3
        m_b = chunk_in[idx_i] if has_m else None
        if has_m:
            idx_i += 1
        sv_b = chunk_in[idx_i] if has_sv else None
        return _fuse_and_compact_chunk_core(
            bank,
            state,
            rp_b,
            sp_b,
            vv_b,
            m_b,
            sv_b,
            params,
            stride=stride,
            use_bbox=use_bbox,
            use_dedup=use_dedup,
            use_mask=use_mask,
            compute_gsd=compute_gsd,
        )

    xs_list = [ref_pos_chunks, src_pos_chunks, valid_view_chunks]
    if has_m:
        xs_list.append(mask_chunks)
    if has_sv:
        xs_list.append(src_valid_chunks)
    return jax.lax.scan(_scan_body, init_state, tuple(xs_list))


@pallax_jit(
    static_argnames=("stride", "use_bbox", "use_dedup", "use_mask", "compute_gsd"),
    donate_argnames=("state",),
)
def _fuse_one_chunk_into_pool_gpu(
    bank: FusionViewBank,
    state: FusionPoolState,
    ref_pos_b: jnp.ndarray,
    src_pos_b: jnp.ndarray,
    valid_view_b: jnp.ndarray,
    mask_s: Optional[jnp.ndarray],
    src_valid_b: Optional[jnp.ndarray],
    params: FusionParams,
    stride: int,
    use_bbox: bool,
    use_dedup: bool,
    use_mask: bool,
    compute_gsd: bool,
) -> Tuple[FusionPoolState, jnp.ndarray]:
    """Fuse one view chunk directly into a fixed-capacity donated GPU staging pool."""
    return _fuse_and_compact_chunk_core(
        bank,
        state,
        ref_pos_b,
        src_pos_b,
        valid_view_b,
        mask_s,
        src_valid_b,
        params,
        stride=stride,
        use_bbox=use_bbox,
        use_dedup=use_dedup,
        use_mask=use_mask,
        compute_gsd=compute_gsd,
    )


def _voxel_merge_impl(
    xyz_pad: jnp.ndarray,
    nrm_pad: jnp.ndarray,
    rgb_pad: jnp.ndarray,
    cnt_pad: jnp.ndarray,
    valid_pad: jnp.ndarray,
    inv_voxel: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU spatial-hash sort + fused 10-channel sorted ``segment_sum`` voxel merging.

    ``valid_pad`` may be either a 1D boolean mask ``(B,)`` or a scalar ``int32`` valid count.
    Uses a 60-bit CUB radix sort when ``jax_enable_x64`` is active and falls back to a 3-key
    ``int32`` ``jax.lax.sort`` in 32-bit mode so GPU fusion never stalls to CPU.
    """
    B = xyz_pad.shape[0]
    valid_mask = (
        jnp.arange(B, dtype=jnp.int32) < valid_pad.astype(jnp.int32)
        if valid_pad.ndim == 0
        else valid_pad
    )
    use_x64 = bool(jax.config.jax_enable_x64)
    if use_x64:
        q = jnp.floor(xyz_pad.astype(jnp.float64) * inv_voxel.astype(jnp.float64)).astype(jnp.int64)
        big_i64 = jnp.int64(jnp.iinfo(jnp.int64).max)
        q_for_min = jnp.where(valid_mask[:, None], q, big_i64)
        q_min = jnp.min(q_for_min, axis=0)
        q_off = jnp.clip(q - q_min[None, :], 0, (1 << 20) - 1)
    else:
        xyz_f32 = xyz_pad.astype(jnp.float32)
        xyz_min = jnp.min(jnp.where(valid_mask[:, None], xyz_f32, jnp.float32(jnp.inf)), axis=0)
        xyz_min = jnp.where(jnp.isfinite(xyz_min), xyz_min, jnp.float32(0.0))
        q_off = jnp.clip(
            jnp.floor((xyz_f32 - xyz_min[None, :]) * inv_voxel.astype(jnp.float32)),
            jnp.float32(0.0),
            jnp.float32((1 << 23) - 1),
        ).astype(jnp.int32)

    order, seg_ids, _is_first, n_valid_vox = _sort_and_group_quantized_coords(
        q_off, valid_mask, use_60bit_key=use_x64
    )

    v_ord = valid_mask[order]
    cnt_ord = cnt_pad[order]
    w_s = jnp.where(v_ord, cnt_ord.astype(jnp.float32) + jnp.float32(1.0), jnp.float32(0.0))
    # Pack [w, xyz*w, nrm*w, rgb*w] into ONE (B, 10) sorted segment_sum (4x fewer scatter kernels!)
    packed_in = jnp.concatenate(
        [
            w_s[:, None],
            xyz_pad[order].astype(jnp.float32) * w_s[:, None],
            nrm_pad[order].astype(jnp.float32) * w_s[:, None],
            rgb_pad[order].astype(jnp.float32) * w_s[:, None],
        ],
        axis=-1,
    )
    packed_sum = jax.ops.segment_sum(packed_in, seg_ids, num_segments=B, indices_are_sorted=True)
    cnt_max = jax.ops.segment_max(
        jnp.where(v_ord, cnt_ord, jnp.int32(0)),
        seg_ids,
        num_segments=B,
        indices_are_sorted=True,
    )

    inv_w = jnp.float32(1.0) / jnp.maximum(packed_sum[:, 0], jnp.float32(1e-8))
    xyz_out = (packed_sum[:, 1:4] * inv_w[:, None]).astype(jnp.float32)
    nrm_out = safe_normalize(packed_sum[:, 4:7], eps=1e-8)
    rgb_out = jnp.clip(jnp.rint(packed_sum[:, 7:10] * inv_w[:, None]), jnp.float32(0.0), jnp.float32(255.0)).astype(
        jnp.uint8
    )
    return xyz_out, nrm_out, rgb_out, cnt_max, n_valid_vox


_voxel_merge_gpu = pallax_jit(_voxel_merge_impl)
_voxel_merge_donate_gpu = pallax_jit(
    _voxel_merge_impl,
    donate_argnames=("xyz_pad", "nrm_pad", "rgb_pad", "cnt_pad"),
)


@pallax_jit(static_argnames=("B_vox",))
def _slice_and_voxel_merge_gpu(
    xyz_pool: jnp.ndarray,
    nrm_pool: jnp.ndarray,
    rgb_pool: jnp.ndarray,
    cnt_pool: jnp.ndarray,
    n_valid: jnp.ndarray,
    inv_voxel: jnp.ndarray,
    B_vox: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fuse tight-bucket prefix slice + GPU voxel merge into 1 launch (zero eager slice dispatches)."""
    return _voxel_merge_impl(
        xyz_pool[:B_vox],
        nrm_pool[:B_vox],
        rgb_pool[:B_vox],
        cnt_pool[:B_vox],
        n_valid,
        inv_voxel,
    )


def _can_gpu_voxel_merge(
    n_pts: int,
    g_min_xyz: np.ndarray,
    g_max_xyz: np.ndarray,
    eff_voxel: float,
) -> bool:
    """Check whether GPU voxel merge is safe & exact under current precision settings."""
    if not (
        np.isfinite(eff_voxel)
        and eff_voxel > 0.0
        and n_pts >= 4096
        and bool(np.all(np.isfinite(g_min_xyz)))
        and bool(np.all(np.isfinite(g_max_xyz)))
    ):
        return False
    inv_v_f = 1.0 / float(eff_voxel)
    max_abs_vox = (
        max(
            float(np.max(np.abs(g_min_xyz.astype(np.float64)))),
            float(np.max(np.abs(g_max_xyz.astype(np.float64)))),
        )
        * inv_v_f
    )
    span_vox = float(np.max(g_max_xyz.astype(np.float64) - g_min_xyz.astype(np.float64))) * inv_v_f
    if not np.isfinite(span_vox):
        return False
    if jax.config.jax_enable_x64:
        return bool(span_vox < (1 << 19) and max_abs_vox < 1e15)
    # In 32-bit mode, require coordinates fit in float32 voxel precision without UTM loss
    return bool(span_vox < (1 << 22) and max_abs_vox < 1e6)


def voxel_merge_point_cloud(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    support_views: np.ndarray,
    voxel_size: float,
) -> FusedPointCloud:
    """Fast GPU/NumPy 3D spatial-hash voxel averaging (merges overlapping points within ``voxel_size``)."""
    xyz_f = np.asarray(xyz, dtype=np.float32)
    nrm_f = np.asarray(normals, dtype=np.float32)
    rgb_u = np.asarray(rgb, dtype=np.uint8)
    cnt_i = np.asarray(support_views, dtype=np.int32)
    N = xyz_f.shape[0]
    if N == 0 or not np.isfinite(voxel_size) or voxel_size <= 0.0:
        return FusedPointCloud(xyz=xyz_f, normals=nrm_f, rgb=rgb_u, support_views=cnt_i)

    inv_v_f = 1.0 / float(voxel_size)
    if not np.isfinite(inv_v_f) or inv_v_f <= 0.0:
        return FusedPointCloud(xyz=xyz_f, normals=nrm_f, rgb=rgb_u, support_views=cnt_i)

    # Filter non-finite points and extreme coordinates that would overflow int64 voxel quantization
    valid = (
        np.all(np.isfinite(xyz_f), axis=-1)
        & np.all(np.isfinite(nrm_f), axis=-1)
        & (np.max(np.abs(xyz_f.astype(np.float64)), axis=-1) * inv_v_f < 1e15)
    )
    if not bool(np.all(valid)):
        xyz_f = xyz_f[valid]
        nrm_f = nrm_f[valid]
        rgb_u = rgb_u[valid]
        cnt_i = cnt_i[valid]
        N = xyz_f.shape[0]
        if N == 0:
            return FusedPointCloud(
                xyz=np.zeros((0, 3), dtype=np.float32),
                normals=np.zeros((0, 3), dtype=np.float32),
                rgb=np.zeros((0, 3), dtype=np.uint8),
                support_views=np.zeros((0,), dtype=np.int32),
            )

    if _can_gpu_voxel_merge(N, xyz_f.min(axis=0), xyz_f.max(axis=0), float(voxel_size)):
        B = coarse_bucket_size(N, min_bucket=16384, factor=2)
        xyz_p = pad_array(xyz_f, B, fill_value=0.0)
        nrm_p = pad_array(nrm_f, B, fill_value=0.0)
        rgb_p = pad_array(rgb_u, B, fill_value=0)
        cnt_p = pad_array(cnt_i, B, fill_value=0)
        xyz_j, nrm_j, rgb_j, cnt_j = jax.device_put((xyz_p, nrm_p, rgb_p, cnt_p))
        inv_v_scalar = np.float64(inv_v_f) if jax.config.jax_enable_x64 else np.float32(inv_v_f)
        xo_h, no_h, ro_h, co_h, nv_h = jax.device_get(
            _voxel_merge_donate_gpu(xyz_j, nrm_j, rgb_j, cnt_j, np.int32(N), inv_v_scalar)
        )
        k = int(nv_h)
        return FusedPointCloud(
            xyz=np.asarray(xo_h, dtype=np.float32)[:k],
            normals=np.asarray(no_h, dtype=np.float32)[:k],
            rgb=np.asarray(ro_h, dtype=np.uint8)[:k],
            support_views=np.asarray(co_h, dtype=np.int32)[:k],
        )

    inv_v = np.float64(inv_v_f)
    q = np.floor(xyz_f.astype(np.float64) * inv_v).astype(np.int64)
    q_min = q.min(axis=0)
    q_off = q - q_min[None, :]
    if int(q_off.max()) < (1 << 21):
        keys = (q_off[:, 0] << 42) | (q_off[:, 1] << 21) | q_off[:, 2]
        _, inv = np.unique(keys, return_inverse=True)
    else:
        _, inv = np.unique(q, axis=0, return_inverse=True)

    n_vox = int(inv.max()) + 1
    w = np.maximum(cnt_i.astype(np.float64), 0.0) + 1.0
    w_sum = np.bincount(inv, weights=w, minlength=n_vox)
    inv_w = 1.0 / np.maximum(w_sum, 1e-12)

    xyz_f64 = xyz_f.astype(np.float64)
    nrm_f64 = nrm_f.astype(np.float64)
    rgb_f64 = rgb_u.astype(np.float64)
    xyz_sum = np.stack([np.bincount(inv, weights=xyz_f64[:, c] * w, minlength=n_vox) for c in range(3)], axis=-1)
    nrm_sum = np.stack([np.bincount(inv, weights=nrm_f64[:, c] * w, minlength=n_vox) for c in range(3)], axis=-1)
    rgb_sum = np.stack([np.bincount(inv, weights=rgb_f64[:, c] * w, minlength=n_vox) for c in range(3)], axis=-1)
    cnt_max = np.zeros((n_vox,), dtype=np.int32)
    np.maximum.at(cnt_max, inv, cnt_i)

    xyz_out = (xyz_sum * inv_w[:, None]).astype(np.float32)
    nrm_out = nrm_sum.astype(np.float32)
    nrm_out /= np.maximum(np.linalg.norm(nrm_out, axis=-1, keepdims=True), 1e-8)
    rgb_out = np.clip(np.rint(rgb_sum * inv_w[:, None]), 0.0, 255.0).astype(np.uint8)
    return FusedPointCloud(xyz=xyz_out, normals=nrm_out, rgb=rgb_out, support_views=cnt_max)


def _pad_chunk_np(arr_np: np.ndarray, target_n: int) -> np.ndarray:
    cur_n = arr_np.shape[0]
    if cur_n >= target_n:
        return arr_np
    return np.concatenate([arr_np, np.repeat(arr_np[-1:], target_n - cur_n, axis=0)], axis=0)


def _empty_fused_cloud(return_device_arrays: bool) -> FusedPointCloud:
    z_xyz = np.zeros((0, 3), dtype=np.float32)
    z_nrm = np.zeros((0, 3), dtype=np.float32)
    z_rgb = np.zeros((0, 3), dtype=np.uint8)
    z_cnt = np.zeros((0,), dtype=np.int32)
    if return_device_arrays:
        z_xyz, z_nrm, z_rgb, z_cnt = jax.device_put((z_xyz, z_nrm, z_rgb, z_cnt))
    return FusedPointCloud(xyz=z_xyz, normals=z_nrm, rgb=z_rgb, support_views=z_cnt)


def fuse_dense_views(
    views: Dict[int, UndistortedView],
    estimates: Dict[int, DenseViewEstimate],
    config: FusionConfig | None = None,
    masks: Optional[Dict[int, np.ndarray]] = None,
    verbose: bool = True,
    *,
    return_device_arrays: bool = False,
) -> FusedPointCloud:
    """Fuse multi-view depth & normal estimates into a clean, deduplicated dense point cloud.

    Matches official COLMAP ``StereoFusion`` filtering & deduplication:
      - Bidirectional photometric/geometric cost filtering (``ref_cost`` & ``src_cost``)
      - Minimum triangulation parallax angle filtering (``min_triangulation_angle_deg``)
      - Fast vectorized cross-view ``visited`` pixel deduplication (eliminates ~5x overlap bloat)
      - Single-launch fused GPU fusion+voxel-merge (small/medium scenes) & ``lax.scan``
        direct-to-pool GPU compaction (large scenes)
      - Accepts both NumPy and device-resident ``jax.Array`` estimates, with optional
        ``return_device_arrays=True`` for zero-copy GPU chaining into ``poisson_surface_reconstruction``.
    """
    cfg = config or FusionConfig()
    img_ids = sorted(iid for iid in estimates.keys() if iid in views)
    min_num_consistent = max(0, int(cfg.min_num_consistent))
    min_cos = float(np.cos(np.radians(cfg.max_normal_error_deg)))
    max_cos_tri = (
        float(np.cos(np.radians(cfg.min_triangulation_angle_deg)))
        if cfg.min_triangulation_angle_deg > 0.0
        else 1.01
    )
    src_cost_thresh = float(cfg.max_ncc_cost) if cfg.check_src_cost else 1e9
    stride = max(1, int(cfg.stride))

    use_lru = cfg.cache_size_gb > 0.0
    all_xyz: List[np.ndarray] = []
    all_nrm: List[np.ndarray] = []
    all_rgb: List[np.ndarray] = []
    all_cnt: List[np.ndarray] = []
    view_gsds: List[float] = []

    bbox = cfg.bounding_box
    bmin = np.array(bbox[:3], dtype=np.float32) if bbox is not None else None
    bmax = np.array(bbox[3:6], dtype=np.float32) if bbox is not None else None

    # Fast multi-view shared-bank GPU fusion for uniform-resolution datasets (including variable S!)
    valid_src_lists = {
        iid: [s for s in estimates[iid].src_ids if s in estimates and s in views and s != iid]
        for iid in img_ids
    }
    V = len(img_ids)
    H0 = views[img_ids[0]].height if V > 0 else 0
    W0 = views[img_ids[0]].width if V > 0 else 0
    S_max = max((len(valid_src_lists[iid]) for iid in img_ids), default=0)
    uniform_fusion = (
        (not use_lru)
        and V >= 2
        and S_max >= 1
        and all(views[iid].height == H0 and views[iid].width == W0 for iid in img_ids)
    )

    if uniform_fusion:
        id_to_pos = {iid: idx for idx, iid in enumerate(img_ids)}
        Hs = (H0 + stride - 1) // stride
        Ws = (W0 + stride - 1) // stride
        has_var_src = any(len(valid_src_lists[iid]) != S_max for iid in img_ids)
        src_pos_np = np.zeros((V, S_max), dtype=np.int32)
        src_valid_np = np.zeros((V, S_max), dtype=bool) if has_var_src else None
        for idx, iid in enumerate(img_ids):
            s_ids = valid_src_lists[iid]
            n_s = len(s_ids)
            if n_s > 0:
                src_pos_np[idx, :n_s] = [id_to_pos[s] for s in s_ids]
                if src_valid_np is not None:
                    src_valid_np[idx, :n_s] = True
                    if n_s < S_max:
                        src_pos_np[idx, n_s:] = src_pos_np[idx, n_s - 1]
            elif src_valid_np is not None:
                src_pos_np[idx, :] = 0

        # Shared-bank fusion avoids S-way copies: size chunk B_v to fit comfortably in VRAM & pool
        max_gpu_kept = 4_194_304
        pix_per_view = max(1, Hs * Ws)
        bytes_per_view = max(1, (32 + 4 * S_max) * pix_per_view)
        max_bv = max(1, min(16, (512 * 1024 * 1024) // bytes_per_view, max(1, max_gpu_kept // pix_per_view)))
        B_v = V if V <= max_bv else max_bv
        N_c = (V + B_v - 1) // B_v
        total_slots = N_c * B_v
        max_raw_pts = V * pix_per_view

        use_bbox = (bmin is not None) and (bmax is not None)
        bmin_np = bmin if bmin is not None else np.zeros(3, dtype=np.float32)
        bmax_np = bmax if bmax is not None else np.zeros(3, dtype=np.float32)
        use_dedup = bool(cfg.deduplicate)
        has_masks = bool((masks is not None and len(masks) > 0) or cfg.mask_path)
        compute_gsd = bool(
            float(cfg.voxel_size) <= 0.0 and cfg.deduplicate and float(cfg.voxel_gsd_factor) > 0.0
        )
        enable_vox = bool(
            (np.isfinite(cfg.voxel_size) and float(cfg.voxel_size) > 0.0) or compute_gsd
        )

        # Preserve already-on-device jax.Array depth/normal/cost maps without host round-trips
        est_on_device = all(
            isinstance(estimates[iid].depth, jax.Array)
            and isinstance(estimates[iid].normal, jax.Array)
            and isinstance(estimates[iid].cost, jax.Array)
            for iid in img_ids
        )
        all_rgb_s_np = np.stack(
            [views[iid].rgb[::stride, ::stride].astype(np.uint8, copy=False) for iid in img_ids],
            axis=0,
        )
        all_K_np = np.stack([views[iid].K.astype(np.float32, copy=False) for iid in img_ids], axis=0)
        all_R_np = np.stack([views[iid].R.astype(np.float32, copy=False) for iid in img_ids], axis=0)
        all_t_np = np.stack([views[iid].t.astype(np.float32, copy=False) for iid in img_ids], axis=0)

        mask_all_np: Optional[np.ndarray] = None
        if has_masks:
            mask_all_np = np.ones((total_slots, Hs, Ws), dtype=bool)
            for idx, iid in enumerate(img_ids):
                mv: Optional[np.ndarray] = None
                if masks is not None and iid in masks:
                    mv = np.asarray(masks[iid], dtype=bool)
                elif cfg.mask_path:
                    vv = views[iid]
                    mv = load_view_mask(cfg.mask_path, vv.name, vv.height, vv.width)
                if mv is not None:
                    mask_all_np[idx] = mv[::stride, ::stride]

        # Fast path A: Single-chunk fused GPU fusion + GSD + conditional voxel merge (1 H2D, 1 JIT, 1 D2H!)
        if N_c == 1 and max_raw_pts <= 524_288:
            mask_single_np = mask_all_np[:V] if mask_all_np is not None else None
            if est_on_device:
                all_d_j = jnp.stack([estimates[iid].depth.astype(jnp.float32) for iid in img_ids], axis=0)
                all_n_j = jnp.stack([estimates[iid].normal.astype(jnp.float32) for iid in img_ids], axis=0)
                all_c_j = jnp.stack([estimates[iid].cost.astype(jnp.float32) for iid in img_ids], axis=0)
                (
                    all_rgb_s_j,
                    all_K_j,
                    all_R_j,
                    all_t_j,
                    bmin_j,
                    bmax_j,
                    sp_j,
                    m_j,
                    sv_j,
                ) = jax.device_put(
                    (
                        all_rgb_s_np,
                        all_K_np,
                        all_R_np,
                        all_t_np,
                        bmin_np,
                        bmax_np,
                        src_pos_np,
                        mask_single_np,
                        src_valid_np,
                    )
                )
            else:
                all_d_np = np.stack(
                    [np.asarray(estimates[iid].depth, dtype=np.float32) for iid in img_ids], axis=0
                )
                all_n_np = np.stack(
                    [np.asarray(estimates[iid].normal, dtype=np.float32) for iid in img_ids], axis=0
                )
                all_c_np = np.stack(
                    [np.asarray(estimates[iid].cost, dtype=np.float32) for iid in img_ids], axis=0
                )
                (
                    all_d_j,
                    all_n_j,
                    all_c_j,
                    all_rgb_s_j,
                    all_K_j,
                    all_R_j,
                    all_t_j,
                    bmin_j,
                    bmax_j,
                    sp_j,
                    m_j,
                    sv_j,
                ) = jax.device_put(
                    (
                        all_d_np,
                        all_n_np,
                        all_c_np,
                        all_rgb_s_np,
                        all_K_np,
                        all_R_np,
                        all_t_np,
                        bmin_np,
                        bmax_np,
                        src_pos_np,
                        mask_single_np,
                        src_valid_np,
                    )
                )

            bank = FusionViewBank(
                depths=all_d_j,
                normals=all_n_j,
                costs=all_c_j,
                rgb_s=all_rgb_s_j,
                Ks=all_K_j,
                Rs=all_R_j,
                ts=all_t_j,
            )
            params = FusionParams(
                max_reproj_error=np.float32(cfg.max_reproj_error),
                max_depth_error=np.float32(cfg.max_depth_error),
                min_cos_normal=np.float32(min_cos),
                max_ncc_cost=np.float32(cfg.max_ncc_cost),
                src_cost_thresh=np.float32(src_cost_thresh),
                max_cos_tri_angle=np.float32(max_cos_tri),
                min_consistent=np.int32(min_num_consistent),
                bmin=bmin_j,
                bmax=bmax_j,
            )
            vox_scalar = np.float64 if jax.config.jax_enable_x64 else np.float32
            xo_j, no_j, ro_j, co_j, n_out_j, did_vox_j, eff_vox_j = _fuse_single_chunk_fused_gpu(
                bank,
                sp_j,
                m_j,
                sv_j,
                params,
                vox_scalar(cfg.voxel_size),
                vox_scalar(cfg.voxel_gsd_factor),
                stride,
                use_bbox,
                use_dedup,
                has_masks,
                compute_gsd,
                enable_vox,
            )
            del bank, all_d_j, all_n_j, all_c_j, all_rgb_s_j, all_K_j, all_R_j, all_t_j

            if return_device_arrays:
                n_out_h, did_vox_h, eff_vox_h = jax.device_get((n_out_j, did_vox_j, eff_vox_j))
                k = int(n_out_h)
                if k == 0:
                    return _empty_fused_cloud(True)
                eff_vox_val = float(eff_vox_h)
                if bool(did_vox_h) or not (np.isfinite(eff_vox_val) and eff_vox_val > 0.0):
                    fused = FusedPointCloud(
                        xyz=xo_j[:k],
                        normals=no_j[:k],
                        rgb=ro_j[:k],
                        support_views=co_j[:k],
                    )
                    if verbose:
                        co_h_v = np.asarray(jax.device_get(co_j), dtype=np.int32)[:k]
                        mean_sup = float(np.mean(co_h_v)) if k > 0 else 0.0
                        print(
                            f"[Fusion] Fused {k:,} dense 3D points "
                            f"(mean consistent source views={mean_sup:.2f})"
                        )
                    return fused
                xo_h, no_h, ro_h, co_h = jax.device_get((xo_j, no_j, ro_j, co_j))
                fused_cpu = voxel_merge_point_cloud(
                    np.asarray(xo_h, dtype=np.float32)[:k],
                    np.asarray(no_h, dtype=np.float32)[:k],
                    np.asarray(ro_h, dtype=np.uint8)[:k],
                    np.asarray(co_h, dtype=np.int32)[:k],
                    voxel_size=eff_vox_val,
                )
                if verbose:
                    mean_sup = float(np.mean(fused_cpu.support_views)) if fused_cpu.support_views.size > 0 else 0.0
                    print(
                        f"[Fusion] Fused {fused_cpu.xyz.shape[0]:,} dense 3D points "
                        f"(mean consistent source views={mean_sup:.2f})"
                    )
                xj, nj, rj, cj = jax.device_put(
                    (fused_cpu.xyz, fused_cpu.normals, fused_cpu.rgb, fused_cpu.support_views)
                )
                return FusedPointCloud(xyz=xj, normals=nj, rgb=rj, support_views=cj)

            xo_h, no_h, ro_h, co_h, n_out_h, did_vox_h, eff_vox_h = jax.device_get(
                (xo_j, no_j, ro_j, co_j, n_out_j, did_vox_j, eff_vox_j)
            )
            k = int(n_out_h)
            if k == 0:
                return _empty_fused_cloud(False)
            fused = FusedPointCloud(
                xyz=np.asarray(xo_h, dtype=np.float32)[:k],
                normals=np.asarray(no_h, dtype=np.float32)[:k],
                rgb=np.asarray(ro_h, dtype=np.uint8)[:k],
                support_views=np.asarray(co_h, dtype=np.int32)[:k],
            )
            eff_vox_val = float(eff_vox_h)
            if (not bool(did_vox_h)) and np.isfinite(eff_vox_val) and eff_vox_val > 0.0:
                fused = voxel_merge_point_cloud(
                    fused.xyz, fused.normals, fused.rgb, fused.support_views, voxel_size=eff_vox_val
                )
            if verbose:
                mean_sup = float(np.mean(fused.support_views)) if fused.support_views.size > 0 else 0.0
                print(
                    f"[Fusion] Fused {fused.xyz.shape[0]:,} dense 3D points "
                    f"(mean consistent source views={mean_sup:.2f})"
                )
            return fused

        # Multi-chunk / large-scene paths: batch ALL host metadata into ONE single jax.device_put
        all_pos_np = np.arange(V, dtype=np.int32)
        valid_view_all_np = np.zeros((total_slots,), dtype=bool)
        valid_view_all_np[:V] = True
        rp_chunks_np = _pad_chunk_np(all_pos_np, total_slots).reshape(N_c, B_v)
        sp_chunks_np = _pad_chunk_np(src_pos_np, total_slots).reshape(N_c, B_v, S_max)
        vv_chunks_np = valid_view_all_np.reshape(N_c, B_v)
        sv_chunks_np = (
            _pad_chunk_np(src_valid_np, total_slots).reshape(N_c, B_v, S_max)
            if src_valid_np is not None
            else None
        )
        mask_chunks_np = mask_all_np.reshape(N_c, B_v, Hs, Ws) if mask_all_np is not None else None

        if est_on_device:
            all_d_j = jnp.stack([estimates[iid].depth.astype(jnp.float32) for iid in img_ids], axis=0)
            all_n_j = jnp.stack([estimates[iid].normal.astype(jnp.float32) for iid in img_ids], axis=0)
            all_c_j = jnp.stack([estimates[iid].cost.astype(jnp.float32) for iid in img_ids], axis=0)
            (
                all_rgb_s_j,
                all_K_j,
                all_R_j,
                all_t_j,
                bmin_j,
                bmax_j,
                rp_j,
                sp_j,
                vv_j,
                m_j,
                sv_j,
            ) = jax.device_put(
                (
                    all_rgb_s_np,
                    all_K_np,
                    all_R_np,
                    all_t_np,
                    bmin_np,
                    bmax_np,
                    rp_chunks_np,
                    sp_chunks_np,
                    vv_chunks_np,
                    mask_chunks_np,
                    sv_chunks_np,
                )
            )
        else:
            all_d_np = np.stack(
                [np.asarray(estimates[iid].depth, dtype=np.float32) for iid in img_ids], axis=0
            )
            all_n_np = np.stack(
                [np.asarray(estimates[iid].normal, dtype=np.float32) for iid in img_ids], axis=0
            )
            all_c_np = np.stack(
                [np.asarray(estimates[iid].cost, dtype=np.float32) for iid in img_ids], axis=0
            )
            (
                all_d_j,
                all_n_j,
                all_c_j,
                all_rgb_s_j,
                all_K_j,
                all_R_j,
                all_t_j,
                bmin_j,
                bmax_j,
                rp_j,
                sp_j,
                vv_j,
                m_j,
                sv_j,
            ) = jax.device_put(
                (
                    all_d_np,
                    all_n_np,
                    all_c_np,
                    all_rgb_s_np,
                    all_K_np,
                    all_R_np,
                    all_t_np,
                    bmin_np,
                    bmax_np,
                    rp_chunks_np,
                    sp_chunks_np,
                    vv_chunks_np,
                    mask_chunks_np,
                    sv_chunks_np,
                )
            )

        bank = FusionViewBank(
            depths=all_d_j,
            normals=all_n_j,
            costs=all_c_j,
            rgb_s=all_rgb_s_j,
            Ks=all_K_j,
            Rs=all_R_j,
            ts=all_t_j,
        )
        params = FusionParams(
            max_reproj_error=np.float32(cfg.max_reproj_error),
            max_depth_error=np.float32(cfg.max_depth_error),
            min_cos_normal=np.float32(min_cos),
            max_ncc_cost=np.float32(cfg.max_ncc_cost),
            src_cost_thresh=np.float32(src_cost_thresh),
            max_cos_tri_angle=np.float32(max_cos_tri),
            min_consistent=np.int32(min_num_consistent),
            bmin=bmin_j,
            bmax=bmax_j,
        )
        spilled_to_cpu = False

        if max_raw_pts <= max_gpu_kept:
            # Fast single-dispatch lax.scan across ALL chunks: zero per-chunk syncs, zero overflow!
            P_cap = coarse_bucket_size(max_raw_pts, min_bucket=16384, factor=2)
            pool_state, gsd_chunks_j = _fuse_all_chunks_scan_gpu(
                bank,
                rp_j,
                sp_j,
                vv_j,
                m_j,
                sv_j,
                params,
                P_cap,
                stride,
                use_bbox,
                use_dedup,
                has_masks,
                compute_gsd,
            )
            del bank, all_d_j, all_n_j, all_c_j, all_rgb_s_j, all_K_j, all_R_j, all_t_j
            n_tot_h, g_min_h, g_max_h, gsd_h = jax.device_get(
                (pool_state.offset, pool_state.g_min, pool_state.g_max, gsd_chunks_j)
            )
            total_kept_gpu = int(n_tot_h)
            g_min_xyz = np.asarray(g_min_h, dtype=np.float32)
            g_max_xyz = np.asarray(g_max_h, dtype=np.float32)
            if compute_gsd:
                for g_val in np.asarray(gsd_h, dtype=np.float32).reshape(total_slots)[:V].tolist():
                    if np.isfinite(g_val) and g_val > 0.0:
                        view_gsds.append(float(g_val))
        else:
            # Huge-scene direct-to-pool streaming: fixed P_stage (1 XLA compile!), rare lazy syncs only near capacity
            P_stage = max(max_gpu_kept, coarse_bucket_size(B_v * pix_per_view, min_bucket=16384, factor=2))
            visited_u8 = (
                jnp.zeros((V, H0 * W0), dtype=jnp.uint8)
                if use_dedup
                else jnp.zeros((1, 1), dtype=jnp.uint8)
            )
            pool_state = FusionPoolState(
                visited_u8=visited_u8,
                pool_xyz=jnp.zeros((P_stage, 3), dtype=jnp.float32),
                pool_nrm=jnp.zeros((P_stage, 3), dtype=jnp.float32),
                pool_rgb=jnp.zeros((P_stage, 3), dtype=jnp.uint8),
                pool_cnt=jnp.zeros((P_stage,), dtype=jnp.int32),
                offset=jnp.int32(0),
                g_min=jnp.full((3,), jnp.float32(jnp.inf), dtype=jnp.float32),
                g_max=jnp.full((3,), jnp.float32(-jnp.inf), dtype=jnp.float32),
            )
            gsd_list_j: List[jnp.ndarray] = []
            max_possible_in_pool = 0

            def _flush_stage_to_cpu(st: FusionPoolState, n_cur: int) -> FusionPoolState:
                if n_cur > 0:
                    B_fl = coarse_bucket_size(n_cur, min_bucket=16384, factor=2)
                    if B_fl < st.pool_xyz.shape[0]:
                        xh, nh, rh, ch = jax.device_get(
                            (st.pool_xyz[:B_fl], st.pool_nrm[:B_fl], st.pool_rgb[:B_fl], st.pool_cnt[:B_fl])
                        )
                    else:
                        xh, nh, rh, ch = jax.device_get(
                            (st.pool_xyz, st.pool_nrm, st.pool_rgb, st.pool_cnt)
                        )
                    all_xyz.append(np.asarray(xh, dtype=np.float32)[:n_cur])
                    all_nrm.append(np.asarray(nh, dtype=np.float32)[:n_cur])
                    all_rgb.append(np.asarray(rh, dtype=np.uint8)[:n_cur])
                    all_cnt.append(np.asarray(ch, dtype=np.int32)[:n_cur])
                return FusionPoolState(
                    visited_u8=st.visited_u8,
                    pool_xyz=st.pool_xyz,
                    pool_nrm=st.pool_nrm,
                    pool_rgb=st.pool_rgb,
                    pool_cnt=st.pool_cnt,
                    offset=jnp.int32(0),
                    g_min=st.g_min,
                    g_max=st.g_max,
                )

            for c_i in range(N_c):
                k_real = min(B_v, V - c_i * B_v)
                chunk_max_pts = k_real * pix_per_view
                if max_possible_in_pool + chunk_max_pts > P_stage:
                    cur_off = int(jax.device_get(pool_state.offset))
                    if cur_off + chunk_max_pts > P_stage:
                        pool_state = _flush_stage_to_cpu(pool_state, cur_off)
                        spilled_to_cpu = True
                        max_possible_in_pool = 0
                    else:
                        max_possible_in_pool = cur_off

                pool_state, gsd_c = _fuse_one_chunk_into_pool_gpu(
                    bank,
                    pool_state,
                    rp_j[c_i],
                    sp_j[c_i],
                    vv_j[c_i],
                    m_j[c_i] if m_j is not None else None,
                    sv_j[c_i] if sv_j is not None else None,
                    params,
                    stride,
                    use_bbox,
                    use_dedup,
                    has_masks,
                    compute_gsd,
                )
                gsd_list_j.append(gsd_c)
                max_possible_in_pool += chunk_max_pts

            del bank, all_d_j, all_n_j, all_c_j, all_rgb_s_j, all_K_j, all_R_j, all_t_j
            n_tot_h, g_min_h, g_max_h, gsd_list_h = jax.device_get(
                (pool_state.offset, pool_state.g_min, pool_state.g_max, gsd_list_j)
            )
            total_kept_gpu = int(n_tot_h)
            g_min_xyz = np.asarray(g_min_h, dtype=np.float32)
            g_max_xyz = np.asarray(g_max_h, dtype=np.float32)
            if compute_gsd and gsd_list_h:
                gsd_flat = np.concatenate([np.asarray(g, dtype=np.float32) for g in gsd_list_h], axis=0)[:V]
                for g_val in gsd_flat.tolist():
                    if np.isfinite(g_val) and g_val > 0.0:
                        view_gsds.append(float(g_val))
            if spilled_to_cpu and total_kept_gpu > 0:
                _flush_stage_to_cpu(pool_state, total_kept_gpu)
                del pool_state

        if not spilled_to_cpu:
            if total_kept_gpu == 0:
                del pool_state
                return _empty_fused_cloud(return_device_arrays)

            eff_voxel = float(cfg.voxel_size)
            if eff_voxel <= 0.0 and cfg.deduplicate and cfg.voxel_gsd_factor > 0.0 and view_gsds:
                eff_voxel = float(np.median(view_gsds)) * float(cfg.voxel_gsd_factor)

            if _can_gpu_voxel_merge(total_kept_gpu, g_min_xyz, g_max_xyz, eff_voxel):
                inv_v_scalar = np.float64(1.0 / eff_voxel) if jax.config.jax_enable_x64 else np.float32(1.0 / eff_voxel)
                B_vox = coarse_bucket_size(total_kept_gpu, min_bucket=16384, factor=2)
                if B_vox < pool_state.pool_xyz.shape[0]:
                    xo_j, no_j, ro_j, co_j, nv_j = _slice_and_voxel_merge_gpu(
                        pool_state.pool_xyz,
                        pool_state.pool_nrm,
                        pool_state.pool_rgb,
                        pool_state.pool_cnt,
                        np.int32(total_kept_gpu),
                        inv_v_scalar,
                        B_vox,
                    )
                    del pool_state
                else:
                    xo_j, no_j, ro_j, co_j, nv_j = _voxel_merge_donate_gpu(
                        pool_state.pool_xyz,
                        pool_state.pool_nrm,
                        pool_state.pool_rgb,
                        pool_state.pool_cnt,
                        np.int32(total_kept_gpu),
                        inv_v_scalar,
                    )
                    del pool_state
                if return_device_arrays:
                    k = int(jax.device_get(nv_j))
                    fused = FusedPointCloud(
                        xyz=xo_j[:k],
                        normals=no_j[:k],
                        rgb=ro_j[:k],
                        support_views=co_j[:k],
                    )
                    if verbose:
                        co_h_v = np.asarray(jax.device_get(co_j), dtype=np.int32)[:k]
                        mean_sup = float(np.mean(co_h_v)) if k > 0 else 0.0
                        print(
                            f"[Fusion] Fused {k:,} dense 3D points "
                            f"(mean consistent source views={mean_sup:.2f})"
                        )
                    return fused

                xo_h, no_h, ro_h, co_h, nv_h = jax.device_get((xo_j, no_j, ro_j, co_j, nv_j))
                k = int(nv_h)
                fused = FusedPointCloud(
                    xyz=np.asarray(xo_h, dtype=np.float32)[:k],
                    normals=np.asarray(no_h, dtype=np.float32)[:k],
                    rgb=np.asarray(ro_h, dtype=np.uint8)[:k],
                    support_views=np.asarray(co_h, dtype=np.int32)[:k],
                )
                if verbose:
                    mean_sup = float(np.mean(fused.support_views)) if fused.support_views.size > 0 else 0.0
                    print(
                        f"[Fusion] Fused {fused.xyz.shape[0]:,} dense 3D points "
                        f"(mean consistent source views={mean_sup:.2f})"
                    )
                return fused

            # No voxel merge needed (or small/extreme-coord fallback)
            if not (np.isfinite(eff_voxel) and eff_voxel > 0.0) and return_device_arrays:
                k = total_kept_gpu
                fused = FusedPointCloud(
                    xyz=pool_state.pool_xyz[:k],
                    normals=pool_state.pool_nrm[:k],
                    rgb=pool_state.pool_rgb[:k],
                    support_views=pool_state.pool_cnt[:k],
                )
                if verbose:
                    B_cnt = coarse_bucket_size(k, min_bucket=16384, factor=2)
                    cnt_src = pool_state.pool_cnt[:B_cnt] if B_cnt < pool_state.pool_cnt.shape[0] else pool_state.pool_cnt
                    cnt_h_v = np.asarray(jax.device_get(cnt_src), dtype=np.int32)[:k]
                    mean_sup = float(np.mean(cnt_h_v)) if k > 0 else 0.0
                    print(
                        f"[Fusion] Fused {k:,} dense 3D points "
                        f"(mean consistent source views={mean_sup:.2f})"
                    )
                return fused

            B_dl = coarse_bucket_size(total_kept_gpu, min_bucket=16384, factor=2)
            if B_dl < pool_state.pool_xyz.shape[0]:
                xh, nh, rh, ch = jax.device_get(
                    (
                        pool_state.pool_xyz[:B_dl],
                        pool_state.pool_nrm[:B_dl],
                        pool_state.pool_rgb[:B_dl],
                        pool_state.pool_cnt[:B_dl],
                    )
                )
            else:
                xh, nh, rh, ch = jax.device_get(
                    (
                        pool_state.pool_xyz,
                        pool_state.pool_nrm,
                        pool_state.pool_rgb,
                        pool_state.pool_cnt,
                    )
                )
            del pool_state
            all_xyz.append(np.asarray(xh, dtype=np.float32)[:total_kept_gpu])
            all_nrm.append(np.asarray(nh, dtype=np.float32)[:total_kept_gpu])
            all_rgb.append(np.asarray(rh, dtype=np.uint8)[:total_kept_gpu])
            all_cnt.append(np.asarray(ch, dtype=np.int32)[:total_kept_gpu])
    else:
        max_gpu_bytes = max(int(cfg.cache_size_gb * (1024 ** 3)), 4 * 1024 * 1024) if use_lru else 0
        lru_gpu: "OrderedDict[int, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]]" = OrderedDict()
        lru_bytes = [0]

        if not use_lru:
            gpu_depths: Dict[int, jnp.ndarray] = {}
            gpu_normals: Dict[int, jnp.ndarray] = {}
            gpu_costs: Dict[int, jnp.ndarray] = {}
            host_d, host_n, host_c = {}, {}, {}
            for iid in img_ids:
                est = estimates[iid]
                if isinstance(est.depth, jax.Array) and isinstance(est.normal, jax.Array) and isinstance(est.cost, jax.Array):
                    gpu_depths[iid] = est.depth.astype(jnp.float32)
                    gpu_normals[iid] = est.normal.astype(jnp.float32)
                    gpu_costs[iid] = est.cost.astype(jnp.float32)
                else:
                    host_d[iid] = np.asarray(est.depth, dtype=np.float32)
                    host_n[iid] = np.asarray(est.normal, dtype=np.float32)
                    host_c[iid] = np.asarray(est.cost, dtype=np.float32)
            if host_d:
                gd_u, gn_u, gc_u = jax.device_put((host_d, host_n, host_c))
                gpu_depths.update(gd_u)
                gpu_normals.update(gn_u)
                gpu_costs.update(gc_u)

        def get_gpu_dnc(vid: int) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            if not use_lru:
                return gpu_depths[vid], gpu_normals[vid], gpu_costs[vid]
            if vid in lru_gpu:
                lru_gpu.move_to_end(vid)
                d_j, n_j, c_j, _nb = lru_gpu[vid]
                return d_j, n_j, c_j
            est_v = estimates[vid]
            if isinstance(est_v.depth, jax.Array) and isinstance(est_v.normal, jax.Array) and isinstance(est_v.cost, jax.Array):
                d_j, n_j, c_j = est_v.depth.astype(jnp.float32), est_v.normal.astype(jnp.float32), est_v.cost.astype(jnp.float32)
            else:
                d_j, n_j, c_j = jax.device_put(
                    (
                        np.asarray(est_v.depth, dtype=np.float32),
                        np.asarray(est_v.normal, dtype=np.float32),
                        np.asarray(est_v.cost, dtype=np.float32),
                    )
                )
            nb = int(est_v.depth.nbytes + est_v.normal.nbytes + est_v.cost.nbytes)
            lru_gpu[vid] = (d_j, n_j, c_j, nb)
            lru_bytes[0] += nb
            while lru_bytes[0] > max_gpu_bytes and len(lru_gpu) > 1:
                _old_k, (_od, _on, _oc, old_nb) = lru_gpu.popitem(last=False)
                lru_bytes[0] -= old_nb
            return d_j, n_j, c_j

        visited: Optional[Dict[int, np.ndarray]] = (
            {iid: np.zeros((views[iid].height, views[iid].width), dtype=bool) for iid in img_ids}
            if cfg.deduplicate
            else None
        )

        def _accumulate_view_result(
            iid: int,
            src_ids: List[int],
            Hs: int,
            Ws: int,
            xyz_np: np.ndarray,
            nrm_np: np.ndarray,
            cnt_np: np.ndarray,
            src_flat_np: Optional[np.ndarray],
        ) -> None:
            est = estimates[iid]
            v = views[iid]
            rgb_np = v.rgb[::stride, ::stride]

            keep = cnt_np >= min_num_consistent
            if visited is not None:
                keep = keep & (~visited[iid][::stride, ::stride])
            m_view = None
            if masks is not None and iid in masks:
                m_view = np.asarray(masks[iid], dtype=bool)
            elif cfg.mask_path:
                m_view = load_view_mask(cfg.mask_path, v.name, v.height, v.width)
            if m_view is not None:
                keep = keep & m_view[::stride, ::stride]
            if bmin is not None and bmax is not None:
                in_box = np.all(xyz_np >= bmin[None, None, :], axis=-1) & np.all(
                    xyz_np <= bmax[None, None, :], axis=-1
                )
                keep = keep & in_box

            if np.any(keep):
                all_xyz.append(xyz_np[keep].astype(np.float32, copy=False))
                all_nrm.append(nrm_np[keep].astype(np.float32, copy=False))
                all_rgb.append(rgb_np[keep].astype(np.uint8, copy=False))
                all_cnt.append(cnt_np[keep].astype(np.int32, copy=False))
                d_est_np = np.asarray(est.depth, dtype=np.float32)
                d_keep = d_est_np[::stride, ::stride][keep]
                d_keep = d_keep[np.isfinite(d_keep) & (d_keep > 1e-4)]
                if d_keep.size > 0:
                    fx_v = max(float(v.K[0, 0]), 1.0)
                    view_gsds.append(float(np.median(d_keep)) / fx_v)

                if visited is not None and src_flat_np is not None:
                    visited[iid][::stride, ::stride] |= keep
                    for k_s, s in enumerate(src_ids):
                        hits = src_flat_np[k_s][keep]
                        hits = hits[hits >= 0]
                        if hits.size == 0:
                            continue
                        sv = views[s]
                        if sv.height == Hs and sv.width == Ws:
                            visited[s].ravel()[hits] = True
                        else:
                            iy = hits // Ws
                            ix = hits % Ws
                            in_s = (iy < sv.height) & (ix < sv.width)
                            visited[s][iy[in_s], ix[in_s]] = True

        # 1-view async lookahead overlaps host pose prep/H2D & GPU launch with previous view's D2H/visited
        pending = None
        f_reproj = np.float32(cfg.max_reproj_error)
        f_depth = np.float32(cfg.max_depth_error)
        f_cos_n = np.float32(min_cos)
        f_ncc = np.float32(cfg.max_ncc_cost)
        f_src_c = np.float32(src_cost_thresh)
        f_tri = np.float32(max_cos_tri)

        def _drain_pending(item) -> None:
            p_iid, p_src_ids, p_Hs, p_Ws, x_m, n_m, c_m, sf_m = item
            if visited is not None:
                xh, nh, ch, sfh = jax.device_get((x_m, n_m, c_m, sf_m))
                sflat_np = np.asarray(sfh)
            else:
                xh, nh, ch = jax.device_get((x_m, n_m, c_m))
                sflat_np = None
            _accumulate_view_result(
                p_iid, p_src_ids, p_Hs, p_Ws, np.asarray(xh), np.asarray(nh), np.asarray(ch), sflat_np
            )

        for iid in img_ids:
            v = views[iid]
            src_ids = valid_src_lists[iid]
            if not src_ids:
                continue

            Hs = max(views[s].height for s in src_ids)
            Ws = max(views[s].width for s in src_ids)
            has_hetero_src = any(views[s].height != Hs or views[s].width != Ws for s in src_ids)
            src_hws_np = (
                np.asarray([[views[s].height, views[s].width] for s in src_ids], dtype=np.float32)
                if has_hetero_src
                else None
            )
            sd_list, sn_list, sc_list = [], [], []
            for s in src_ids:
                sv = views[s]
                sd, sn, sc = get_gpu_dnc(s)
                if sv.height != Hs or sv.width != Ws:
                    sd = jnp.pad(sd, ((0, Hs - sv.height), (0, Ws - sv.width)))
                    sn = jnp.pad(sn, ((0, Hs - sv.height), (0, Ws - sv.width), (0, 0)))
                    sc = jnp.pad(sc, ((0, Hs - sv.height), (0, Ws - sv.width)), constant_values=2.0)
                sd_list.append(sd)
                sn_list.append(sn)
                sc_list.append(sc)

            ref_K_j, ref_R_j, ref_t_j, src_Ks_j, src_Rs_j, src_ts_j, src_hws = jax.device_put(
                (
                    np.asarray(v.K, dtype=np.float32),
                    np.asarray(v.R, dtype=np.float32),
                    np.asarray(v.t, dtype=np.float32),
                    np.stack([views[s].K.astype(np.float32, copy=False) for s in src_ids], axis=0),
                    np.stack([views[s].R.astype(np.float32, copy=False) for s in src_ids], axis=0),
                    np.stack([views[s].t.astype(np.float32, copy=False) for s in src_ids], axis=0),
                    src_hws_np,
                )
            )

            ref_d, ref_n, ref_c = get_gpu_dnc(iid)
            xyz_map, nrm_map, cnt_map, src_flat_all = _fuse_single_view_gpu(
                ref_d,
                ref_n,
                ref_c,
                ref_K_j,
                ref_R_j,
                ref_t_j,
                jnp.stack(sd_list, axis=0),
                jnp.stack(sn_list, axis=0),
                jnp.stack(sc_list, axis=0),
                src_Ks_j,
                src_Rs_j,
                src_ts_j,
                f_reproj,
                f_depth,
                f_cos_n,
                f_ncc,
                f_src_c,
                f_tri,
                stride=stride,
                src_hws=src_hws,
            )
            if pending is not None:
                _drain_pending(pending)
            pending = (iid, src_ids, Hs, Ws, xyz_map, nrm_map, cnt_map, src_flat_all)
        if pending is not None:
            _drain_pending(pending)

    if not all_xyz:
        return _empty_fused_cloud(return_device_arrays)

    fused = FusedPointCloud(
        xyz=np.concatenate(all_xyz, axis=0),
        normals=np.concatenate(all_nrm, axis=0),
        rgb=np.concatenate(all_rgb, axis=0),
        support_views=np.concatenate(all_cnt, axis=0),
    )
    eff_voxel = float(cfg.voxel_size)
    if eff_voxel <= 0.0 and cfg.deduplicate and cfg.voxel_gsd_factor > 0.0 and view_gsds:
        eff_voxel = float(np.median(view_gsds)) * float(cfg.voxel_gsd_factor)
    if np.isfinite(eff_voxel) and eff_voxel > 0.0:
        fused = voxel_merge_point_cloud(
            fused.xyz, fused.normals, fused.rgb, fused.support_views, voxel_size=eff_voxel
        )
    if verbose:
        mean_sup = float(np.mean(fused.support_views)) if fused.support_views.size > 0 else 0.0
        print(
            f"[Fusion] Fused {fused.xyz.shape[0]:,} dense 3D points "
            f"(mean consistent source views={mean_sup:.2f})"
        )
    if return_device_arrays:
        xj, nj, rj, cj = jax.device_put((fused.xyz, fused.normals, fused.rgb, fused.support_views))
        return FusedPointCloud(xyz=xj, normals=nj, rgb=rj, support_views=cj)
    return fused

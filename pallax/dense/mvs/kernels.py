"""Pure JAX-CUDA Red-Black Checkerboard PatchMatch Stereo GPU kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.dense._common import _bilinear_coords_and_weights
from pallax.geometry.se3 import safe_normalize
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.mosaic import (
    mosaic_mvs_eval_cost_pair,
    mosaic_mvs_precompute_ref_bilateral,
    mosaic_mvs_propagate_planes_8nb,
    pack_mvs_src_quads,
)
from pallax.kernels.mosaic.runtime import has_inline_mgpu
from pallax.types import PatchMatchState


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class NCCAccum:
    """Pre-whitened 4-accumulator bilateral NCC running sums."""

    sv: jax.Array
    ss: jax.Array
    sss: jax.Array
    srs: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MVSRefPrecomp:
    """Precomputed Red/Black reference bilateral weights, rays, and pixel indices for one view."""

    w_norm: jax.Array    # (2, side, side, H, W_half) float16
    w_rhat: jax.Array    # (2, side, side, H, W_half) float16
    ref_ok: jax.Array    # (2, H, W_half) bool
    rays_rb: jax.Array   # (2, H, W_half, 3) float32
    xs_rb: jax.Array     # (2, H, W_half) int32
    ys_act_i: jax.Array  # (H, 1) int32


def _bilinear_sample_2d(img: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Bilinearly sample 2D float32 array ``(H, W)`` at pixel centers ``(x, y)`` (0-based)."""
    H, W = img.shape
    x0, y0, x1, y1, wx, wy, in_bounds = _bilinear_coords_and_weights(H, W, x, y)
    v00 = img[y0, x0].astype(jnp.float32)
    v01 = img[y0, x1].astype(jnp.float32)
    v10 = img[y1, x0].astype(jnp.float32)
    v11 = img[y1, x1].astype(jnp.float32)
    val = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    return val, in_bounds


def _compute_ray_grid(H: int, W: int, K: jnp.ndarray, stride: int = 1) -> jnp.ndarray:
    """Compute reference camera ray grid ``r = K^{-1} [x+0.5, y+0.5, 1]^T`` of shape ``(H_s, W_s, 3)``."""
    if stride > 1:
        ys = jnp.arange(0, H, stride, dtype=jnp.float32) + jnp.float32(0.5)
        xs = jnp.arange(0, W, stride, dtype=jnp.float32) + jnp.float32(0.5)
    else:
        ys = jnp.arange(H, dtype=jnp.float32) + jnp.float32(0.5)
        xs = jnp.arange(W, dtype=jnp.float32) + jnp.float32(0.5)
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")
    fx = jnp.where(jnp.isfinite(K[0, 0]) & (jnp.abs(K[0, 0]) > 1e-6), K[0, 0], jnp.float32(1.0))
    fy = jnp.where(jnp.isfinite(K[1, 1]) & (jnp.abs(K[1, 1]) > 1e-6), K[1, 1], jnp.float32(1.0))
    rx = (xx - K[0, 2]) / fx
    ry = (yy - K[1, 2]) / fy
    rz = jnp.ones_like(rx)
    return jnp.stack([rx, ry, rz], axis=-1)


def _bilinear_sample_flat(
    img_flat: jnp.ndarray,
    H: int,
    W: int,
    x: jnp.ndarray,
    y: jnp.ndarray,
    valid_h: Optional[jnp.ndarray] = None,
    valid_w: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Bilinearly sample flattened 1D image ``(H*W,)`` (single-stride offset arithmetic)."""
    x0, y0, x1, y1, wx, wy, in_bounds = _bilinear_coords_and_weights(
        H, W, x, y, valid_h=valid_h, valid_w=valid_w
    )
    row0 = y0 * W
    row1 = y1 * W
    v00 = img_flat[row0 + x0].astype(jnp.float32)
    v01 = img_flat[row0 + x1].astype(jnp.float32)
    v10 = img_flat[row1 + x0].astype(jnp.float32)
    v11 = img_flat[row1 + x1].astype(jnp.float32)
    top = v00 + wx * (v01 - v00)
    bot = v10 + wx * (v11 - v10)
    val = top + wy * (bot - top)
    return val, in_bounds


def _prepare_plane_params(
    depth: jnp.ndarray,
    normal: jnp.ndarray,
    rays: jnp.ndarray,
    ref_ok: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute front-facing mask, ``1/d``, and ``(n_x, n_y)/D_plane`` for a slanted plane hypothesis."""
    n_dot_r = normal[:, :, 0] * rays[:, :, 0] + normal[:, :, 1] * rays[:, :, 1] + normal[:, :, 2]
    front_ok = (n_dot_r < -0.08) & ref_ok
    D_plane = depth * n_dot_r
    inv_D = 1.0 / jnp.where(jnp.abs(D_plane) > 1e-6, D_plane, -1e-6)
    inv_d = 1.0 / jnp.maximum(depth, 1e-6)
    return front_ok, inv_d, normal[:, :, 0] * inv_D, normal[:, :, 1] * inv_D


def _compute_plane_homography(
    base_qx: jnp.ndarray,
    base_qy: jnp.ndarray,
    base_qz: jnp.ndarray,
    R: jnp.ndarray,
    t: jnp.ndarray,
    fx_s: jnp.ndarray,
    fy_s: jnp.ndarray,
    cx_s: jnp.ndarray,
    cy_s: jnp.ndarray,
    inv_fx_r: jnp.ndarray,
    inv_fy_r: jnp.ndarray,
    inv_d: jnp.ndarray,
    nx_invD: jnp.ndarray,
    ny_invD: jnp.ndarray,
):
    """Compute plane-induced homography columns in pixel-offset basis."""
    qc_x = base_qx + t[0] * inv_d
    qc_y = base_qy + t[1] * inv_d
    qc_z = base_qz + t[2] * inv_d
    c0_x = R[0, 0] + t[0] * nx_invD
    c0_y = R[1, 0] + t[1] * nx_invD
    c0_z = R[2, 0] + t[2] * nx_invD
    c1_x = R[0, 1] + t[0] * ny_invD
    c1_y = R[1, 1] + t[1] * ny_invD
    c1_z = R[2, 1] + t[2] * ny_invD
    return (
        fx_s * qc_x + cx_s * qc_z,
        fy_s * qc_y + cy_s * qc_z,
        qc_z,
        (fx_s * c0_x + cx_s * c0_z) * inv_fx_r,
        (fy_s * c0_y + cy_s * c0_z) * inv_fx_r,
        c0_z * inv_fx_r,
        (fx_s * c1_x + cx_s * c1_z) * inv_fy_r,
        (fy_s * c1_y + cy_s * c1_z) * inv_fy_r,
        c1_z * inv_fy_r,
    )


def _eval_row_plane_from_q(
    qx: jnp.ndarray,
    qy: jnp.ndarray,
    qz: jnp.ndarray,
    R: jnp.ndarray,
    t: jnp.ndarray,
    fx_s: jnp.ndarray,
    fy_s: jnp.ndarray,
    cx_s: jnp.ndarray,
    cy_s: jnp.ndarray,
    inv_fx_r: jnp.ndarray,
    inv_d: jnp.ndarray,
    nx_invD: jnp.ndarray,
    ny_invD: jnp.ndarray,
    dy_s: jnp.ndarray,
):
    """Fold a row's rotated ray ``(qx, qy, qz)`` and ``dy_s`` into 6 row-basis homography planes."""
    a = inv_d + ny_invD * dy_s
    q0x, q0y, q0z = qx + t[0] * a, qy + t[1] * a, qz + t[2] * a
    c0x = R[0, 0] + t[0] * nx_invD
    c0y = R[1, 0] + t[1] * nx_invD
    c0z = R[2, 0] + t[2] * nx_invD
    return (
        fx_s * q0x + cx_s * q0z,
        fy_s * q0y + cy_s * q0z,
        q0z,
        (fx_s * c0x + cx_s * c0z) * inv_fx_r,
        (fy_s * c0y + cy_s * c0z) * inv_fx_r,
        c0z * inv_fx_r,
    )


def _accum_col_ncc(
    ru: jnp.ndarray,
    rv: jnp.ndarray,
    rw: jnp.ndarray,
    hx_u: jnp.ndarray,
    hx_v: jnp.ndarray,
    hx_w: jnp.ndarray,
    dx_f: float,
    wn_k: jnp.ndarray,
    wrh_k: jnp.ndarray,
    src_flat: jnp.ndarray,
    Hs: int,
    Ws: int,
    vh: Optional[jnp.ndarray],
    vw: Optional[jnp.ndarray],
    acc: NCCAccum,
) -> NCCAccum:
    """Warp one column offset ``dx_f``, bilinearly sample source intensity, and update 4 NCC accumulators."""
    if dx_f == 0.0:
        uk, vk, wk = ru, rv, rw
    else:
        uk = ru + hx_u * dx_f
        vk = rv + hx_v * dx_f
        wk = rw + hx_w * dx_f
    w_ok = wk > 1e-4
    inv_wk = 1.0 / jnp.where(w_ok, wk, 1e-4)
    s_val, in_b = _bilinear_sample_flat(
        src_flat, Hs, Ws, uk * inv_wk, vk * inv_wk, valid_h=vh, valid_w=vw
    )
    vf = jnp.where(w_ok & in_b, 1.0, 0.0)
    w_k = wn_k * vf
    return NCCAccum(
        sv=acc.sv + vf,
        ss=acc.ss + w_k * s_val,
        sss=acc.sss + w_k * s_val * s_val,
        srs=acc.srs + (wrh_k * vf) * s_val,
    )


def _geom_consistency_term(
    depth: jnp.ndarray,
    hc_u: jnp.ndarray,
    hc_v: jnp.ndarray,
    hc_w: jnp.ndarray,
    src_depth_flat: jnp.ndarray,
    Hs: int,
    Ws: int,
    inv_fx_s: jnp.ndarray,
    inv_fy_s: jnp.ndarray,
    cx_s: jnp.ndarray,
    cy_s: jnp.ndarray,
    R: jnp.ndarray,
    t: jnp.ndarray,
    ref_K: jnp.ndarray,
    xx_act_f: jnp.ndarray,
    yy_act_f: jnp.ndarray,
    geom_max_cost: float,
    valid_h: Optional[jnp.ndarray] = None,
    valid_w: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Forward-backward geometric consistency reprojection cost against a flattened source depth map."""
    z_src = depth * hc_w
    inv_hc_w = 1.0 / jnp.where(hc_w > 1e-7, hc_w, 1e-7)
    uc = hc_u * inv_hc_w
    vc = hc_v * inv_hc_w
    d_src_est, in_bc = _bilinear_sample_flat(
        src_depth_flat, Hs, Ws, uc, vc, valid_h=valid_h, valid_w=valid_w
    )
    x_sb = (uc - cx_s) * inv_fx_s * d_src_est - t[0]
    y_sb = (vc - cy_s) * inv_fy_s * d_src_est - t[1]
    z_sb = d_src_est - t[2]
    pb_x = R[0, 0] * x_sb + R[1, 0] * y_sb + R[2, 0] * z_sb
    pb_y = R[0, 1] * x_sb + R[1, 1] * y_sb + R[2, 1] * z_sb
    pb_z = R[0, 2] * x_sb + R[1, 2] * y_sb + R[2, 2] * z_sb
    inv_zb = 1.0 / jnp.where(pb_z > 1e-4, pb_z, 1e-4)
    ub = ref_K[0, 0] * (pb_x * inv_zb) + ref_K[0, 2] - 0.5
    vb = ref_K[1, 1] * (pb_y * inv_zb) + ref_K[1, 2] - 0.5
    reproj_err = jnp.sqrt((ub - xx_act_f) ** 2 + (vb - yy_act_f) ** 2 + 1e-8)
    g_ok = (
        in_bc
        & (z_src > 1e-4)
        & jnp.isfinite(d_src_est)
        & (d_src_est > 1e-4)
        & (pb_z > 1e-4)
        & jnp.isfinite(reproj_err)
    )
    return jnp.where(g_ok, jnp.minimum(reproj_err, geom_max_cost), geom_max_cost)


def _eval_center_geom_cost(
    depth: jnp.ndarray,
    base_qx: jnp.ndarray,
    base_qy: jnp.ndarray,
    base_qz: jnp.ndarray,
    inv_d: jnp.ndarray,
    sd_flat: jnp.ndarray,
    Hs: int,
    Ws: int,
    fx_s: jnp.ndarray,
    fy_s: jnp.ndarray,
    inv_fx_s: jnp.ndarray,
    inv_fy_s: jnp.ndarray,
    cx_s: jnp.ndarray,
    cy_s: jnp.ndarray,
    R: jnp.ndarray,
    t: jnp.ndarray,
    ref_K: jnp.ndarray,
    xx_act_f: jnp.ndarray,
    yy_act_f: jnp.ndarray,
    geom_max_cost: float,
    vh: Optional[jnp.ndarray],
    vw: Optional[jnp.ndarray],
) -> jnp.ndarray:
    """Project center pixel from rotated ray ``base_q`` and evaluate geometric consistency cost."""
    qc_x = base_qx + t[0] * inv_d
    qc_y = base_qy + t[1] * inv_d
    qc_z = base_qz + t[2] * inv_d
    return _geom_consistency_term(
        depth,
        fx_s * qc_x + cx_s * qc_z,
        fy_s * qc_y + cy_s * qc_z,
        qc_z,
        sd_flat,
        Hs,
        Ws,
        inv_fx_s,
        inv_fy_s,
        cx_s,
        cy_s,
        R,
        t,
        ref_K,
        xx_act_f,
        yy_act_f,
        geom_max_cost,
        valid_h=vh,
        valid_w=vw,
    )


def _insert_topk(
    tk_tuple: Tuple[jnp.ndarray, ...],
    cost: jnp.ndarray,
    sentinel: jnp.ndarray | float = 1e6,
) -> Tuple[jnp.ndarray, ...]:
    """Online register-only Top-K min insertion (eliminates ``(S, H, W_half)`` sort buffers)."""
    new_tk = []
    cur = jnp.where(jnp.isfinite(cost), cost, jnp.asarray(sentinel, dtype=jnp.float32))
    for tk in tk_tuple:
        new_tk.append(jnp.minimum(tk, cur))
        cur = jnp.maximum(tk, cur)
    return tuple(new_tk)


def _finalize_ncc_cost(
    acc: NCCAccum,
    front_ok: jnp.ndarray,
    min_full_p: float,
) -> jnp.ndarray:
    """Convert pre-whitened 4-accumulator sums into photometric NCC cost ``1 - ncc``."""
    var_s = jnp.maximum(acc.sss - acc.ss * acc.ss, 0.0)
    ncc = jnp.clip(acc.srs * jax.lax.rsqrt(jnp.maximum(var_s, 1e-10)), -1.0, 1.0)
    bad = (~front_ok) | (acc.sv < min_full_p) | (var_s < 1e-6) | (~jnp.isfinite(var_s)) | (~jnp.isfinite(ncc))
    return jnp.where(bad, 2.0, 1.0 - ncc)


def _reduce_topk_tuple(
    topk: Tuple[jnp.ndarray, ...],
    k_act: jnp.ndarray,
    inv_k_act: jnp.ndarray,
    has_any: jnp.ndarray,
    init_fill: jnp.ndarray,
    use_mask: bool,
) -> jnp.ndarray:
    """Average a register Top-K tuple over either static ``k_eff`` or dynamic ``k_act`` valid slots."""
    if not use_mask:
        acc = topk[0]
        for idx_k in range(1, len(topk)):
            acc = acc + topk[idx_k]
        return acc * inv_k_act
    acc = jnp.zeros_like(topk[0])
    for idx_k, tk in enumerate(topk):
        acc = acc + jnp.where(jnp.int32(idx_k) < k_act, tk, jnp.float32(0.0))
    return jnp.where(has_any, acc * inv_k_act, init_fill)


def _aggregate_source_costs(
    eval_fn: Callable[[jnp.ndarray], object],
    S: int,
    k_eff: int,
    H_half: int,
    W_half: int,
    init_fill: jnp.ndarray,
    *,
    is_pair: bool,
    src_valid: Optional[jnp.ndarray] = None,
):
    """Aggregate per-source hypothesis costs via occlusion-robust Top-K mean (supports optional ``src_valid``)."""
    use_mask = src_valid is not None
    sentinel = jnp.maximum(jnp.float32(1e6), init_fill * jnp.float32(2.0) + jnp.float32(10.0))

    if use_mask:
        n_valid = jnp.sum(src_valid, dtype=jnp.int32)
        k_act = jnp.minimum(jnp.int32(k_eff), n_valid)
        inv_k = jnp.float32(1.0) / jnp.maximum(k_act, jnp.int32(1)).astype(jnp.float32)
        has_any = k_act > jnp.int32(0)
    else:
        k_act = jnp.int32(k_eff)
        inv_k = jnp.float32(1.0 / float(k_eff))
        has_any = jnp.bool_(True)

    # Avoid XLA CPU 0.11.x multi-buffer while-loop carry aliasing race on tuple/paired carries.
    use_cpu_collect = jax.default_backend() == "cpu" and ((S > 1) if is_pair else (k_eff > 1))
    if use_cpu_collect:
        def _collect_body(_carry, s_idx):
            return None, eval_fn(s_idx)

        _, collected = jax.lax.scan(_collect_body, None, jnp.arange(S))

        def _reduce_stack(all_c: jnp.ndarray) -> jnp.ndarray:
            if not use_mask:
                if k_eff == S:
                    return jnp.sum(all_c, axis=0) * inv_k
                return jnp.sum(jnp.sort(all_c, axis=0)[:k_eff], axis=0) * inv_k
            if k_eff == S:
                masked = jnp.where(src_valid[:, None, None], all_c, jnp.float32(0.0))
                return jnp.where(has_any, jnp.sum(masked, axis=0) * inv_k, init_fill)
            sorted_k = jnp.sort(all_c, axis=0)[:k_eff]
            mask_k = (jnp.arange(k_eff, dtype=jnp.int32) < k_act)[:, None, None]
            acc = jnp.sum(jnp.where(mask_k, sorted_k, jnp.float32(0.0)), axis=0)
            return jnp.where(has_any, acc * inv_k, init_fill)

        if is_pair:
            all_c0, all_c1 = collected
            return _reduce_stack(all_c0), _reduce_stack(all_c1)
        return _reduce_stack(collected)

    z_acc = jnp.zeros((H_half, W_half), dtype=jnp.float32)
    if k_eff == S:
        if is_pair:
            def _sum_pair_body(carry, s_idx):
                a0, a1 = carry
                c0_s, c1_s = eval_fn(s_idx)
                if use_mask:
                    ok_s = src_valid[s_idx]
                    c0_s = jnp.where(ok_s, c0_s, jnp.float32(0.0))
                    c1_s = jnp.where(ok_s, c1_s, jnp.float32(0.0))
                return (a0 + c0_s, a1 + c1_s), None

            (acc0, acc1), _ = jax.lax.scan(_sum_pair_body, (z_acc, z_acc), jnp.arange(S))
            if use_mask:
                return (
                    jnp.where(has_any, acc0 * inv_k, init_fill),
                    jnp.where(has_any, acc1 * inv_k, init_fill),
                )
            return acc0 * inv_k, acc1 * inv_k

        def _sum_single_body(acc, s_idx):
            c_s = eval_fn(s_idx)
            if use_mask:
                c_s = jnp.where(src_valid[s_idx], c_s, jnp.float32(0.0))
            return acc + c_s, None

        total, _ = jax.lax.scan(_sum_single_body, z_acc, jnp.arange(S))
        return jnp.where(has_any, total * inv_k, init_fill) if use_mask else total * inv_k

    fill_tk = sentinel if use_mask else init_fill
    if is_pair:
        def _topk_pair_body(carry, s_idx):
            tk0, tk1 = carry
            c0_s, c1_s = eval_fn(s_idx)
            return (_insert_topk(tk0, c0_s, sentinel), _insert_topk(tk1, c1_s, sentinel)), None

        init_tk0 = tuple(jnp.full((H_half, W_half), fill_tk, dtype=jnp.float32) for _ in range(k_eff))
        init_tk1 = tuple(jnp.full((H_half, W_half), fill_tk, dtype=jnp.float32) for _ in range(k_eff))
        (fin0, fin1), _ = jax.lax.scan(_topk_pair_body, (init_tk0, init_tk1), jnp.arange(S))
        return (
            _reduce_topk_tuple(fin0, k_act, inv_k, has_any, init_fill, use_mask),
            _reduce_topk_tuple(fin1, k_act, inv_k, has_any, init_fill, use_mask),
        )

    def _topk_single_body(topk_carry, s_idx):
        return _insert_topk(topk_carry, eval_fn(s_idx), sentinel), None

    init_topk = tuple(jnp.full((H_half, W_half), fill_tk, dtype=jnp.float32) for _ in range(k_eff))
    final_topk, _ = jax.lax.scan(_topk_single_body, init_topk, jnp.arange(S))
    return _reduce_topk_tuple(final_topk, k_act, inv_k, has_any, init_fill, use_mask)


def _evaluate_hypothesis_cost_half(
    depth: jnp.ndarray,
    normal: jnp.ndarray,
    rays: jnp.ndarray,
    xs_act_i: jnp.ndarray,
    ys_act_i: jnp.ndarray,
    w_norm_c: jnp.ndarray,    # (side, side, H, W_half) float16 normalized bilateral weights (sum=1)
    w_rhat_c: jnp.ndarray,    # (side, side, H, W_half) float16 pre-whitened w_norm * (r - mu_r) / std_r
    ref_ok: jnp.ndarray,      # (H, W_half) bool (var_r >= 1e-6)
    ref_K: jnp.ndarray,
    row_dys: jnp.ndarray,     # (side,) float32 dy offsets per row
    col_dxs: Tuple[float, ...],  # (side,) compile-time dx offsets per column
    src_grays_c: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: Optional[jnp.ndarray],
    top_k_views: int,
    geom_weight: float,
    geom_max_cost: float,
    src_indices: Optional[jnp.ndarray] = None,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Register-fused pre-whitened 4-accumulator bilateral NCC + optional geom consistency."""
    H_half, W_half = depth.shape
    _pool_n, Hs, Ws = src_grays_c.shape
    S = int(src_Ks.shape[0])
    side = len(col_dxs)
    min_full_p = float(side * side) - 0.5
    k_eff = min(top_k_views, S)
    init_fill = jnp.asarray(
        2.0 + (geom_weight * geom_max_cost if src_depths is not None else 0.0),
        dtype=jnp.float32,
    )
    if S <= 0 or k_eff <= 0:
        return jnp.full((H_half, W_half), init_fill, dtype=jnp.float32)

    sentinel = jnp.maximum(jnp.float32(1e6), init_fill * jnp.float32(2.0) + jnp.float32(10.0))
    front_ok, inv_d, nx_invD, ny_invD = _prepare_plane_params(depth, normal, rays, ref_ok)
    inv_fx_r = 1.0 / jnp.where(jnp.abs(ref_K[0, 0]) > 1e-6, ref_K[0, 0], jnp.float32(1.0))
    inv_fy_r = 1.0 / jnp.where(jnp.abs(ref_K[1, 1]) > 1e-6, ref_K[1, 1], jnp.float32(1.0))
    xx_act_f = xs_act_i.astype(jnp.float32)
    yy_act_f = ys_act_i.astype(jnp.float32)
    rx_c, ry_c = rays[:, :, 0], rays[:, :, 1]

    def eval_one_source(s_idx):
        bank_idx = src_indices[s_idx] if src_indices is not None else s_idx
        src_flat = src_grays_c[bank_idx].reshape(Hs * Ws)
        vh = src_hws[s_idx, 0] if src_hws is not None else None
        vw = src_hws[s_idx, 1] if src_hws is not None else None
        Ks = src_Ks[s_idx]
        R = R_rels[s_idx]
        t = t_rels[s_idx]
        fx_s = jnp.where(jnp.abs(Ks[0, 0]) > 1e-6, Ks[0, 0], jnp.float32(1.0))
        fy_s = jnp.where(jnp.abs(Ks[1, 1]) > 1e-6, Ks[1, 1], jnp.float32(1.0))
        cx_s, cy_s = Ks[0, 2] - 0.5, Ks[1, 2] - 0.5

        z0 = jnp.zeros((H_half, W_half), dtype=jnp.float32)
        acc0 = NCCAccum(sv=z0, ss=z0, sss=z0, srs=z0)

        def _accum_row_from_bases(ru_b, rv_b, rw_b, hx_u, hx_v, hx_w, wn_row, wrh_row, acc):
            for c_idx in range(side):
                wn_k = wn_row[c_idx].astype(jnp.float32)
                wrh_k = wrh_row[c_idx].astype(jnp.float32)
                acc = _accum_col_ncc(
                    ru_b, rv_b, rw_b, hx_u, hx_v, hx_w,
                    col_dxs[c_idx], wn_k, wrh_k, src_flat, Hs, Ws, vh, vw, acc,
                )
            return acc

        if side <= 3 and src_depths is None:
            base_qx = R[0, 0] * rx_c + R[0, 1] * ry_c + R[0, 2]
            base_qy = R[1, 0] * rx_c + R[1, 1] * ry_c + R[1, 2]
            base_qz = R[2, 0] * rx_c + R[2, 1] * ry_c + R[2, 2]
            hc_u, hc_v, hc_w, hx_u, hx_v, hx_w, hy_u, hy_v, hy_w = _compute_plane_homography(
                base_qx, base_qy, base_qz, R, t, fx_s, fy_s, cx_s, cy_s,
                inv_fx_r, inv_fy_r, inv_d, nx_invD, ny_invD,
            )
            acc = acc0
            for r_idx in range(side):
                dy_f = col_dxs[r_idx]
                ru_b = hc_u if dy_f == 0.0 else hc_u + hy_u * dy_f
                rv_b = hc_v if dy_f == 0.0 else hc_v + hy_v * dy_f
                rw_b = hc_w if dy_f == 0.0 else hc_w + hy_w * dy_f
                acc = _accum_row_from_bases(
                    ru_b, rv_b, rw_b, hx_u, hx_v, hx_w, w_norm_c[r_idx], w_rhat_c[r_idx], acc
                )
        else:
            def _row_loop_body(r_i, acc):
                dy_s = row_dys[r_i] * inv_fy_r
                ry_row = ry_c + dy_s
                qx = R[0, 0] * rx_c + R[0, 1] * ry_row + R[0, 2]
                qy = R[1, 0] * rx_c + R[1, 1] * ry_row + R[1, 2]
                qz = R[2, 0] * rx_c + R[2, 1] * ry_row + R[2, 2]
                ru_b, rv_b, rw_b, hx_u, hx_v, hx_w = _eval_row_plane_from_q(
                    qx, qy, qz, R, t, fx_s, fy_s, cx_s, cy_s, inv_fx_r, inv_d, nx_invD, ny_invD, dy_s
                )
                return _accum_row_from_bases(
                    ru_b, rv_b, rw_b, hx_u, hx_v, hx_w, w_norm_c[r_i], w_rhat_c[r_i], acc
                )

            acc = jax.lax.fori_loop(0, side, _row_loop_body, acc0)

        cost = _finalize_ncc_cost(acc, front_ok, min_full_p)
        if src_depths is not None:
            sd_flat = src_depths[bank_idx].reshape(Hs * Ws)
            inv_fx_s, inv_fy_s = 1.0 / fx_s, 1.0 / fy_s
            base_qx = R[0, 0] * rx_c + R[0, 1] * ry_c + R[0, 2]
            base_qy = R[1, 0] * rx_c + R[1, 1] * ry_c + R[1, 2]
            base_qz = R[2, 0] * rx_c + R[2, 1] * ry_c + R[2, 2]
            cost = cost + geom_weight * _eval_center_geom_cost(
                depth, base_qx, base_qy, base_qz, inv_d, sd_flat, Hs, Ws,
                fx_s, fy_s, inv_fx_s, inv_fy_s, cx_s, cy_s, R, t, ref_K,
                xx_act_f, yy_act_f, geom_max_cost, vh, vw,
            )
        c_s = jnp.where(jnp.isfinite(cost), jnp.minimum(cost, init_fill), init_fill)
        if src_valid is not None:
            c_s = jnp.where(src_valid[s_idx], c_s, sentinel)
        return c_s

    return _aggregate_source_costs(
        eval_one_source, S, k_eff, H_half, W_half, init_fill, is_pair=False, src_valid=src_valid
    )


def _evaluate_hypothesis_cost_pair_half(
    depth0: jnp.ndarray,
    normal0: jnp.ndarray,
    depth1: jnp.ndarray,
    normal1: jnp.ndarray,
    rays: jnp.ndarray,
    xs_act_i: jnp.ndarray,
    ys_act_i: jnp.ndarray,
    w_norm_c: jnp.ndarray,    # (side, side, H, W_half) float16
    w_rhat_c: jnp.ndarray,    # (side, side, H, W_half) float16
    ref_ok: jnp.ndarray,      # (H, W_half) bool
    ref_K: jnp.ndarray,
    row_dys: jnp.ndarray,     # (side,) float32
    col_dxs: Tuple[float, ...],
    src_grays_c: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: Optional[jnp.ndarray],
    top_k_views: int,
    geom_weight: float,
    geom_max_cost: float,
    src_indices: Optional[jnp.ndarray] = None,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
    src_quads: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Paired register-fused NCC evaluator loading bilateral weights ONCE for two hypotheses."""
    H_half, W_half = depth0.shape
    _pool_n, Hs, Ws = src_grays_c.shape
    S = int(src_Ks.shape[0])
    side = len(col_dxs)
    min_full_p = float(side * side) - 0.5
    k_eff = min(top_k_views, S)

    init_fill = jnp.asarray(
        2.0 + (geom_weight * geom_max_cost if src_depths is not None else 0.0),
        dtype=jnp.float32,
    )
    if S <= 0 or k_eff <= 0:
        fill_arr = jnp.full((H_half, W_half), init_fill, dtype=jnp.float32)
        return fill_arr, fill_arr

    # Fused Mosaic GPU Lane + inline PTX single-kernel fast path (eliminates ~S*side launches & HBM spills)
    if side >= 3 and (side % 2) == 1:
        step_i = int(round(col_dxs[1] - col_dxs[0]))
        if step_i >= 1:
            fused = mosaic_mvs_eval_cost_pair(
                depth0,
                normal0,
                depth1,
                normal1,
                rays,
                xs_act_i,
                w_norm_c,
                w_rhat_c,
                ref_ok,
                ref_K,
                src_grays_c,
                src_Ks,
                R_rels,
                t_rels,
                src_depths,
                radius=side // 2,
                step=step_i,
                top_k_views=top_k_views,
                geom_weight=geom_weight,
                geom_max_cost=geom_max_cost,
                src_indices=src_indices,
                src_hws=src_hws,
                src_valid=src_valid,
                src_quads=src_quads,
            )
            if fused is not None:
                return fused

    sentinel = jnp.maximum(jnp.float32(1e6), init_fill * jnp.float32(2.0) + jnp.float32(10.0))
    front_ok0, inv_d0, nx_invD0, ny_invD0 = _prepare_plane_params(depth0, normal0, rays, ref_ok)
    front_ok1, inv_d1, nx_invD1, ny_invD1 = _prepare_plane_params(depth1, normal1, rays, ref_ok)

    inv_fx_r = 1.0 / jnp.where(jnp.abs(ref_K[0, 0]) > 1e-6, ref_K[0, 0], jnp.float32(1.0))
    inv_fy_r = 1.0 / jnp.where(jnp.abs(ref_K[1, 1]) > 1e-6, ref_K[1, 1], jnp.float32(1.0))
    xx_act_f = xs_act_i.astype(jnp.float32)
    yy_act_f = ys_act_i.astype(jnp.float32)
    rx_c, ry_c = rays[:, :, 0], rays[:, :, 1]

    def eval_one_source(s_idx):
        bank_idx = src_indices[s_idx] if src_indices is not None else s_idx
        src_flat = src_grays_c[bank_idx].reshape(Hs * Ws)
        vh = src_hws[s_idx, 0] if src_hws is not None else None
        vw = src_hws[s_idx, 1] if src_hws is not None else None
        Ks = src_Ks[s_idx]
        R = R_rels[s_idx]
        t = t_rels[s_idx]
        fx_s = jnp.where(jnp.abs(Ks[0, 0]) > 1e-6, Ks[0, 0], jnp.float32(1.0))
        fy_s = jnp.where(jnp.abs(Ks[1, 1]) > 1e-6, Ks[1, 1], jnp.float32(1.0))
        cx_s, cy_s = Ks[0, 2] - 0.5, Ks[1, 2] - 0.5

        z0 = jnp.zeros((H_half, W_half), dtype=jnp.float32)
        acc_init = (NCCAccum(sv=z0, ss=z0, sss=z0, srs=z0), NCCAccum(sv=z0, ss=z0, sss=z0, srs=z0))

        def _accum_pair_from_bases(
            ru0, rv0, rw0, hx_u0, hx_v0, hx_w0,
            ru1, rv1, rw1, hx_u1, hx_v1, hx_w1,
            wn_row, wrh_row, accs,
        ):
            acc0, acc1 = accs
            for c_idx in range(side):
                dx_f = col_dxs[c_idx]
                # Load bilateral reference weights ONCE and reuse across both candidates
                wn_k = wn_row[c_idx].astype(jnp.float32)
                wrh_k = wrh_row[c_idx].astype(jnp.float32)
                acc0 = _accum_col_ncc(
                    ru0, rv0, rw0, hx_u0, hx_v0, hx_w0, dx_f, wn_k, wrh_k, src_flat, Hs, Ws, vh, vw, acc0
                )
                acc1 = _accum_col_ncc(
                    ru1, rv1, rw1, hx_u1, hx_v1, hx_w1, dx_f, wn_k, wrh_k, src_flat, Hs, Ws, vh, vw, acc1
                )
            return (acc0, acc1)

        if side <= 3 and src_depths is None:
            base_qx = R[0, 0] * rx_c + R[0, 1] * ry_c + R[0, 2]
            base_qy = R[1, 0] * rx_c + R[1, 1] * ry_c + R[1, 2]
            base_qz = R[2, 0] * rx_c + R[2, 1] * ry_c + R[2, 2]
            hc_u0, hc_v0, hc_w0, hx_u0, hx_v0, hx_w0, hy_u0, hy_v0, hy_w0 = _compute_plane_homography(
                base_qx, base_qy, base_qz, R, t, fx_s, fy_s, cx_s, cy_s,
                inv_fx_r, inv_fy_r, inv_d0, nx_invD0, ny_invD0,
            )
            hc_u1, hc_v1, hc_w1, hx_u1, hx_v1, hx_w1, hy_u1, hy_v1, hy_w1 = _compute_plane_homography(
                base_qx, base_qy, base_qz, R, t, fx_s, fy_s, cx_s, cy_s,
                inv_fx_r, inv_fy_r, inv_d1, nx_invD1, ny_invD1,
            )
            accs = acc_init
            for r_idx in range(side):
                dy_f = col_dxs[r_idx]
                ru0 = hc_u0 if dy_f == 0.0 else hc_u0 + hy_u0 * dy_f
                rv0 = hc_v0 if dy_f == 0.0 else hc_v0 + hy_v0 * dy_f
                rw0 = hc_w0 if dy_f == 0.0 else hc_w0 + hy_w0 * dy_f
                ru1 = hc_u1 if dy_f == 0.0 else hc_u1 + hy_u1 * dy_f
                rv1 = hc_v1 if dy_f == 0.0 else hc_v1 + hy_v1 * dy_f
                rw1 = hc_w1 if dy_f == 0.0 else hc_w1 + hy_w1 * dy_f
                accs = _accum_pair_from_bases(
                    ru0, rv0, rw0, hx_u0, hx_v0, hx_w0,
                    ru1, rv1, rw1, hx_u1, hx_v1, hx_w1,
                    w_norm_c[r_idx], w_rhat_c[r_idx], accs,
                )
            acc0, acc1 = accs
        else:
            def _pair_row_loop_body(r_i, accs):
                dy_s = row_dys[r_i] * inv_fy_r
                ry_row = ry_c + dy_s
                qx = R[0, 0] * rx_c + R[0, 1] * ry_row + R[0, 2]
                qy = R[1, 0] * rx_c + R[1, 1] * ry_row + R[1, 2]
                qz = R[2, 0] * rx_c + R[2, 1] * ry_row + R[2, 2]
                ru0, rv0, rw0, hx_u0, hx_v0, hx_w0 = _eval_row_plane_from_q(
                    qx, qy, qz, R, t, fx_s, fy_s, cx_s, cy_s, inv_fx_r, inv_d0, nx_invD0, ny_invD0, dy_s
                )
                ru1, rv1, rw1, hx_u1, hx_v1, hx_w1 = _eval_row_plane_from_q(
                    qx, qy, qz, R, t, fx_s, fy_s, cx_s, cy_s, inv_fx_r, inv_d1, nx_invD1, ny_invD1, dy_s
                )
                return _accum_pair_from_bases(
                    ru0, rv0, rw0, hx_u0, hx_v0, hx_w0,
                    ru1, rv1, rw1, hx_u1, hx_v1, hx_w1,
                    w_norm_c[r_i], w_rhat_c[r_i], accs,
                )

            acc0, acc1 = jax.lax.fori_loop(0, side, _pair_row_loop_body, acc_init)

        c0 = _finalize_ncc_cost(acc0, front_ok0, min_full_p)
        c1 = _finalize_ncc_cost(acc1, front_ok1, min_full_p)

        if src_depths is not None:
            sd_flat = src_depths[bank_idx].reshape(Hs * Ws)
            inv_fx_s, inv_fy_s = 1.0 / fx_s, 1.0 / fy_s
            base_qx = R[0, 0] * rx_c + R[0, 1] * ry_c + R[0, 2]
            base_qy = R[1, 0] * rx_c + R[1, 1] * ry_c + R[1, 2]
            base_qz = R[2, 0] * rx_c + R[2, 1] * ry_c + R[2, 2]
            c0 = c0 + geom_weight * _eval_center_geom_cost(
                depth0, base_qx, base_qy, base_qz, inv_d0, sd_flat, Hs, Ws,
                fx_s, fy_s, inv_fx_s, inv_fy_s, cx_s, cy_s, R, t, ref_K,
                xx_act_f, yy_act_f, geom_max_cost, vh, vw,
            )
            c1 = c1 + geom_weight * _eval_center_geom_cost(
                depth1, base_qx, base_qy, base_qz, inv_d1, sd_flat, Hs, Ws,
                fx_s, fy_s, inv_fx_s, inv_fy_s, cx_s, cy_s, R, t, ref_K,
                xx_act_f, yy_act_f, geom_max_cost, vh, vw,
            )

        c0_s = jnp.where(jnp.isfinite(c0), jnp.minimum(c0, init_fill), init_fill)
        c1_s = jnp.where(jnp.isfinite(c1), jnp.minimum(c1, init_fill), init_fill)
        if src_valid is not None:
            ok_s = src_valid[s_idx]
            c0_s = jnp.where(ok_s, c0_s, sentinel)
            c1_s = jnp.where(ok_s, c1_s, sentinel)
        return c0_s, c1_s

    return _aggregate_source_costs(
        eval_one_source, S, k_eff, H_half, W_half, init_fill, is_pair=True, src_valid=src_valid
    )


def _sample_random_normals(key: jax.Array, H: int, W: int, rays: jnp.ndarray) -> jnp.ndarray:
    """Sample random front-facing unit normals (n . ray < -0.15) on GPU."""
    k1, k2 = jax.random.split(key)
    nx = jax.random.uniform(k1, shape=(H, W), minval=-0.85, maxval=0.85, dtype=jnp.float32)
    ny = jax.random.uniform(k2, shape=(H, W), minval=-0.85, maxval=0.85, dtype=jnp.float32)
    nz = -jnp.ones((H, W), dtype=jnp.float32)
    n = safe_normalize(jnp.stack([nx, ny, nz], axis=-1), eps=1e-8)
    dot = jnp.sum(n * rays, axis=-1, keepdims=True)
    return jnp.where(dot > -0.15, -safe_normalize(rays, eps=1e-8), n)


def _sanitize_mvs_depth_bounds(
    d_min: jnp.ndarray | float,
    d_max: jnp.ndarray | float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Ensure ``0 < d_min < d_max`` are finite float32 scalars (safe under jit/vmap)."""
    dmn_raw = jnp.asarray(d_min, dtype=jnp.float32)
    dmx_raw = jnp.asarray(d_max, dtype=jnp.float32)
    dmn = jnp.where(jnp.isfinite(dmn_raw) & (dmn_raw > 0.0), jnp.maximum(dmn_raw, jnp.float32(1e-4)), jnp.float32(0.1))
    dmx = jnp.where(
        jnp.isfinite(dmx_raw) & (dmx_raw > dmn),
        jnp.maximum(dmx_raw, dmn + jnp.float32(1e-3)),
        dmn + jnp.float32(100.0),
    )
    return dmn, dmx


def _center_gray_fp16(grays: jnp.ndarray) -> jnp.ndarray:
    """Sanitize non-finite/extreme grayscale pixels before FP16 centering (prevents FP16 Inf/NaN)."""
    clean = jnp.where(jnp.isfinite(grays), grays.astype(jnp.float32), jnp.float32(0.0))
    return jnp.clip(clean - jnp.float32(0.5), jnp.float32(-1e3), jnp.float32(1e3)).astype(jnp.float16)


def _patchmatch_solve_view_core(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays_c: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: Optional[jnp.ndarray],
    init_depth: jnp.ndarray,
    init_normal: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    key: jax.Array,
    num_iters: int,
    radius: int,
    step: int,
    top_k_views: int,
    use_geom: bool,
    src_indices: Optional[jnp.ndarray] = None,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
    src_quads: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Packed Red-Black Checkerboard PatchMatch Stereo solver accepting pre-centered FP16 source bank."""
    H, W = ref_gray.shape
    W_pad = W + (W % 2)
    W_half = W_pad // 2

    d_min_s, d_max_s = _sanitize_mvs_depth_bounds(d_min, d_max)
    ref_clean = jnp.where(jnp.isfinite(ref_gray), ref_gray.astype(jnp.float32), jnp.float32(0.0))
    ref_gray_c = jnp.clip(ref_clean - jnp.float32(0.5), jnp.float32(-1e3), jnp.float32(1e3))
    rays = _compute_ray_grid(H, W_pad, ref_K)
    coords_1d = np.arange(-radius, radius + 1, dtype=np.int32) * int(step)
    col_dxs = tuple(float(v) for v in coords_1d)
    row_dys = jnp.asarray(coords_1d, dtype=jnp.float32)

    sd = src_depths if use_geom else None
    if src_quads is None and src_hws is None and has_inline_mgpu():
        src_quads = pack_mvs_src_quads(src_grays_c)

    d_mid = jnp.float32(0.5) * (d_min_s + d_max_s)
    init_d_clean = jnp.clip(
        jnp.where(jnp.isfinite(init_depth), init_depth.astype(jnp.float32), d_mid),
        d_min_s,
        d_max_s,
    )
    default_n = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
    init_n_fin = jnp.all(jnp.isfinite(init_normal), axis=-1, keepdims=True)
    init_n_raw = jnp.where(init_n_fin, init_normal.astype(jnp.float32), default_n)
    init_n_norm = jnp.linalg.norm(init_n_raw, axis=-1, keepdims=True)
    init_n_clean = jnp.where(
        init_n_norm > jnp.float32(1e-6),
        safe_normalize(init_n_raw, eps=1e-8),
        default_n,
    )

    if W_pad > W:
        best_d = jnp.pad(init_d_clean, ((0, 0), (0, 1)), mode="edge")
        best_n = jnp.pad(init_n_clean, ((0, 0), (0, 1), (0, 0)), mode="edge")
    else:
        best_d = init_d_clean
        best_n = init_n_clean

    ys_act_i = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols_half = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs_red = 2 * cols_half + (ys_act_i % 2)
    xs_blk = 2 * cols_half + ((ys_act_i + 1) % 2)
    xs_rb = jnp.stack([xs_red, xs_blk], axis=0)
    rays_rb = jnp.stack([rays[ys_act_i, xs_red], rays[ys_act_i, xs_blk]], axis=0)

    # Precompute pre-whitened reference weights ONCE per view in FP16 via Mosaic GPU kernel
    w_norm_rb, w_rhat_rb, ref_ok_rb = mosaic_mvs_precompute_ref_bilateral(
        ref_gray_c, radius, step, sigma_spatial, sigma_color
    )
    ref_pre = MVSRefPrecomp(
        w_norm=w_norm_rb,
        w_rhat=w_rhat_rb,
        ref_ok=ref_ok_rb,
        rays_rb=rays_rb,
        xs_rb=xs_rb,
        ys_act_i=ys_act_i,
    )

    def eval_cost_pair_color(d0, n0, d1, n1, color):
        return _evaluate_hypothesis_cost_pair_half(
            d0,
            n0,
            d1,
            n1,
            ref_pre.rays_rb[color],
            ref_pre.xs_rb[color],
            ref_pre.ys_act_i,
            ref_pre.w_norm[color],
            ref_pre.w_rhat[color],
            ref_pre.ref_ok[color],
            ref_K,
            row_dys,
            col_dxs,
            src_grays_c,
            src_Ks,
            R_rels,
            t_rels,
            sd,
            top_k_views,
            geom_weight,
            geom_max_cost,
            src_indices=src_indices,
            src_hws=src_hws,
            src_valid=src_valid,
            src_quads=src_quads,
        )

    # Keep Red/Black state packed throughout iter_body (eliminates full-grid gather/scatter)
    d_rb = jnp.stack([best_d[ys_act_i, xs_red], best_d[ys_act_i, xs_blk]], axis=0)
    n_rb = jnp.stack([best_n[ys_act_i, xs_red], best_n[ys_act_i, xs_blk]], axis=0)
    c_rb = jnp.full((2, H, W_half), jnp.inf, dtype=jnp.float32)

    def iter_body(it_idx, state: PatchMatchState) -> PatchMatchState:
        decay = 0.5 ** it_idx.astype(jnp.float32)

        def color_body(color, c_state: PatchMatchState) -> PatchMatchState:
            g_d_rb, g_n_rb, g_c_rb = c_state.depth, c_state.normal, c_state.cost
            c_key, sub_key = jax.random.split(c_state.rng_key)

            rays_act = ref_pre.rays_rb[color]
            act_d = g_d_rb[color]
            act_n = g_n_rb[color]
            act_c = g_c_rb[color]
            orig_d = act_d
            orig_n = act_n

            def _take_pair(cd, cn, cc, d0, n0, d1, n1, c0, c1):
                c0_ok = jnp.isfinite(c0)
                c1_ok = jnp.isfinite(c1)
                c0_s = jnp.where(c0_ok, c0, jnp.inf)
                c1_s = jnp.where(c1_ok, c1, jnp.inf)
                take0 = c0_ok & (c0_s < cc) & (c0_s <= c1_s)
                take1 = c1_ok & (c1_s < cc) & (c1_s < c0_s)
                cd_n = jnp.where(take0, d0, jnp.where(take1, d1, cd))
                cn_n = jnp.where(take0[:, :, None], n0, jnp.where(take1[:, :, None], n1, cn))
                cc_n = jnp.where(take0, c0_s, jnp.where(take1, c1_s, cc))
                return (cd_n, cn_n, cc_n)

            # Coalesced SoA 8-neighbor Red-Black slanted-plane propagation (Mosaic GPU kernel)
            prop_ds, nb_ns = mosaic_mvs_propagate_planes_8nb(
                g_d_rb, g_n_rb, ref_pre.rays_rb, color, d_min_s, d_max_s
            )

            # Pre-draw random refinement noise and fuse propagation + paired refinement into ONE loop
            # so XLA compiles eval_cost_pair_color EXACTLY ONCE per view.
            k_d1, k_n1, k_d2, k_n2 = jax.random.split(sub_key, 4)
            d_rad = decay * 0.25 * (d_max_s - d_min_s)
            n_rad = decay * 0.45
            fine_rad = 0.04 * (d_max_s - d_min_s) * decay
            u_pert_d = jax.random.uniform(k_d1, (H, W_half), minval=-d_rad, maxval=d_rad, dtype=jnp.float32)
            u_pert_n = jax.random.uniform(k_n1, (H, W_half, 3), minval=-n_rad, maxval=n_rad, dtype=jnp.float32)
            u_fine_d = jax.random.uniform(k_d2, (H, W_half), minval=-fine_rad, maxval=fine_rad, dtype=jnp.float32)
            rand_d = (
                None
                if use_geom
                else jax.random.uniform(k_n2, (H, W_half), minval=d_min_s, maxval=d_max_s, dtype=jnp.float32)
            )

            def _make_pert(cd_in, cn_in):
                pert_d = jnp.clip(cd_in + u_pert_d, d_min_s, d_max_s)
                pert_n_u = safe_normalize(cn_in + u_pert_n, eps=1e-8)
                pert_n = jnp.where(jnp.sum(pert_n_u * rays_act, axis=-1, keepdims=True) < -0.1, pert_n_u, cn_in)
                return pert_d, pert_n

            def _get_prop(args):
                p, _cd, _cn = args
                i0 = 2 * p
                i1 = i0 + 1
                return prop_ds[i0], nb_ns[i0], prop_ds[i1], nb_ns[i1]

            def _get_ref(args):
                p, cd_in, cn_in = args
                pert_d, pert_n = _make_pert(cd_in, cn_in)
                fine_p = jnp.clip(cd_in + u_fine_d, d_min_s, d_max_s)
                fine_m = jnp.clip(cd_in - u_fine_d, d_min_s, d_max_s)
                is_p4 = p == jnp.int32(4)
                if not use_geom:
                    d0 = jnp.where(is_p4, pert_d, fine_p)
                    n0 = jnp.where(is_p4, pert_n, cn_in)
                    d1_p5 = jnp.where(it_idx == 0, orig_d, fine_m)
                    n1_p5 = jnp.where(it_idx == 0, orig_n, cn_in)
                    d1 = jnp.where(is_p4, rand_d, d1_p5)
                    n1 = jnp.where(is_p4, cn_in, n1_p5)
                    return d0, n0, d1, n1
                d0 = jnp.where(is_p4, pert_d, orig_d)
                n0 = jnp.where(is_p4, pert_n, orig_n)
                d1 = jnp.where(is_p4, fine_p, fine_m)
                return d0, n0, d1, cn_in

            def unified_pair_body(p_idx, carry):
                cd, cn, cc = carry
                d0, n0, d1, n1 = jax.lax.cond(
                    p_idx < jnp.int32(4), _get_prop, _get_ref, (p_idx, cd, cn)
                )
                c0, c1 = eval_cost_pair_color(d0, n0, d1, n1, color)
                return _take_pair(cd, cn, cc, d0, n0, d1, n1, c0, c1)

            n_pairs = jnp.int32(6) if not use_geom else jnp.where(it_idx == 0, jnp.int32(6), jnp.int32(5))
            act_d, act_n, act_c = jax.lax.fori_loop(
                0, n_pairs, unified_pair_body, (act_d, act_n, act_c)
            )

            return PatchMatchState(
                depth=g_d_rb.at[color].set(act_d),
                normal=g_n_rb.at[color].set(act_n),
                cost=g_c_rb.at[color].set(act_c),
                rng_key=c_key,
            )

        return jax.lax.fori_loop(0, 2, color_body, state)

    fin_pm = jax.lax.fori_loop(
        0, num_iters, iter_body, PatchMatchState(depth=d_rb, normal=n_rb, cost=c_rb, rng_key=key)
    )
    d_rb, n_rb, c_rb = fin_pm.depth, fin_pm.normal, fin_pm.cost
    # Unpack Red/Black halves to full (H, W_pad) once after all iterations
    best_d = jnp.zeros((H, W_pad), dtype=jnp.float32).at[ys_act_i, xs_red].set(d_rb[0]).at[ys_act_i, xs_blk].set(d_rb[1])
    best_n = jnp.zeros((H, W_pad, 3), dtype=jnp.float32).at[ys_act_i, xs_red].set(n_rb[0]).at[ys_act_i, xs_blk].set(n_rb[1])
    best_c = jnp.zeros((H, W_pad), dtype=jnp.float32).at[ys_act_i, xs_red].set(c_rb[0]).at[ys_act_i, xs_blk].set(c_rb[1])
    return best_d[:, :W], best_n[:, :W, :], best_c[:, :W]


def _joint_bilateral_upsample_dn(
    dc: jnp.ndarray,
    nc: jnp.ndarray,
    gc: jnp.ndarray,
    gf: jnp.ndarray,
    d_min_s: jnp.ndarray,
    d_max_s: jnp.ndarray,
    sigma_guide: float = 0.08,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Edge-aware 2x2 joint bilateral upsampling of coarse depth & normal guided by fine grayscale."""
    Hc, Wc = dc.shape
    H, W = gf.shape
    yf = (jnp.arange(H, dtype=jnp.float32) + jnp.float32(0.5)) * jnp.float32(Hc / float(H)) - jnp.float32(0.5)
    xf = (jnp.arange(W, dtype=jnp.float32) + jnp.float32(0.5)) * jnp.float32(Wc / float(W)) - jnp.float32(0.5)
    y0 = jnp.clip(jnp.floor(yf).astype(jnp.int32), 0, Hc - 1)
    x0 = jnp.clip(jnp.floor(xf).astype(jnp.int32), 0, Wc - 1)
    y1 = jnp.minimum(y0 + 1, Hc - 1)
    x1 = jnp.minimum(x0 + 1, Wc - 1)
    wy = jnp.clip(yf - y0.astype(jnp.float32), 0.0, 1.0)[:, None]
    wx = jnp.clip(xf - x0.astype(jnp.float32), 0.0, 1.0)[None, :]

    inv_2s2 = jnp.float32(0.5 / (sigma_guide * sigma_guide))
    gf_f = jnp.where(jnp.isfinite(gf), gf.astype(jnp.float32), jnp.float32(0.0))
    gc_f = jnp.where(jnp.isfinite(gc), gc.astype(jnp.float32), jnp.float32(0.0))

    d_acc = jnp.zeros((H, W), dtype=jnp.float32)
    n_acc = jnp.zeros((H, W, 3), dtype=jnp.float32)
    w_acc = jnp.zeros((H, W), dtype=jnp.float32)
    for yi, w_y in ((y0, jnp.float32(1.0) - wy), (y1, wy)):
        for xi, w_x in ((x0, jnp.float32(1.0) - wx), (x1, wx)):
            g_nb = gc_f[yi[:, None], xi[None, :]]
            diff = gf_f - g_nb
            w = (w_y * w_x) * jnp.exp(-(diff * diff) * inv_2s2) + jnp.float32(1e-6) * (w_y * w_x)
            d_acc = d_acc + w * dc[yi[:, None], xi[None, :]]
            n_acc = n_acc + w[:, :, None] * nc[yi[:, None], xi[None, :]]
            w_acc = w_acc + w
    inv_w = jnp.float32(1.0) / jnp.maximum(w_acc, jnp.float32(1e-8))
    d_up = jnp.clip(d_acc * inv_w, d_min_s, d_max_s)
    n_up = safe_normalize(n_acc, eps=1e-8)
    return d_up, n_up


def _solve_photo_multiscale_core(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays_c: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    d_min: jnp.ndarray | float,
    d_max: jnp.ndarray | float,
    sigma_spatial: float,
    sigma_color: float,
    geom_max_cost: float,
    key: jax.Array,
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    *,
    ref_g_coarse: Optional[jnp.ndarray] = None,
    src_g_coarse_c: Optional[jnp.ndarray] = None,
    ref_K_coarse: Optional[jnp.ndarray] = None,
    src_Ks_coarse: Optional[jnp.ndarray] = None,
    src_hws: Optional[jnp.ndarray] = None,
    src_hws_coarse: Optional[jnp.ndarray] = None,
    src_indices: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
    src_quads: Optional[jnp.ndarray] = None,
    src_quads_coarse: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Shared coarse-to-fine Stage-1 Photometric PatchMatch core (2-level or 3-level for >=1200px)."""
    H, W = ref_gray.shape
    d_min_s, d_max_s = _sanitize_mvs_depth_bounds(d_min, d_max)
    k_d, k_n, k_q, k_c, k_pm = jax.random.split(key, 5)

    if use_coarse:
        assert ref_g_coarse is not None and src_g_coarse_c is not None
        assert ref_K_coarse is not None and src_Ks_coarse is not None
        Hc, Wc = ref_g_coarse.shape
        use_quarter = max(H, W) >= 1200 and min(Hc, Wc) >= 64
        if use_quarter:
            # 3-level pyramid (1/4 -> 1/2 -> 1/1) for high-resolution 1200p-4K MVS.
            Hq, Wq = max(32, Hc // 2), max(32, Wc // 2)
            sx_q, sy_q = Wq / float(Wc), Hq / float(Hc)
            ref_g_q = jax.image.resize(ref_g_coarse, (Hq, Wq), method="bilinear")
            ref_K_q = ref_K_coarse * jnp.array(
                [[sx_q, 1.0, sx_q], [1.0, sy_q, sy_q], [1.0, 1.0, 1.0]], dtype=jnp.float32
            )
            S_src, Hsc, Wsc = src_g_coarse_c.shape
            Hsq, Wsq = max(32, Hsc // 2), max(32, Wsc // 2)
            ssx_q, ssy_q = Wsq / float(Wsc), Hsq / float(Hsc)
            src_g_q_c = jax.image.resize(
                src_g_coarse_c.astype(jnp.float32), (S_src, Hsq, Wsq), method="bilinear"
            ).astype(jnp.float16)
            src_Ks_q = src_Ks_coarse * jnp.array(
                [[[ssx_q, 1.0, ssx_q], [1.0, ssy_q, ssy_q], [1.0, 1.0, 1.0]]], dtype=jnp.float32
            )
            src_hws_q = (
                jnp.stack(
                    [
                        jnp.maximum(jnp.floor(src_hws_coarse[:, 0] * ssy_q), 1.0),
                        jnp.maximum(jnp.floor(src_hws_coarse[:, 1] * ssx_q), 1.0),
                    ],
                    axis=-1,
                )
                if src_hws_coarse is not None
                else None
            )
            rays_q = _compute_ray_grid(Hq, Wq, ref_K_q)
            init_dq = jax.random.uniform(k_d, shape=(Hq, Wq), minval=d_min_s, maxval=d_max_s, dtype=jnp.float32)
            init_nq = _sample_random_normals(k_n, Hq, Wq, rays_q)
            dq, nq, _cq = _patchmatch_solve_view_core(
                ref_g_q,
                ref_K_q,
                src_g_q_c,
                src_Ks_q,
                R_rels,
                t_rels,
                None,
                init_dq,
                init_nq,
                d_min_s,
                d_max_s,
                sigma_spatial,
                sigma_color,
                0.0,
                geom_max_cost,
                k_q,
                coarse_iters,
                radius,
                step,
                top_k_views,
                False,
                src_indices=src_indices,
                src_hws=src_hws_q,
                src_valid=src_valid,
                src_quads=None,
            )
            init_dc, init_nc = _joint_bilateral_upsample_dn(dq, nq, ref_g_q, ref_g_coarse, d_min_s, d_max_s)
            mid_iters = jnp.minimum(coarse_iters, jnp.int32(2))
        else:
            rays_c = _compute_ray_grid(Hc, Wc, ref_K_coarse)
            init_dc = jax.random.uniform(k_d, shape=(Hc, Wc), minval=d_min_s, maxval=d_max_s, dtype=jnp.float32)
            init_nc = _sample_random_normals(k_n, Hc, Wc, rays_c)
            mid_iters = coarse_iters
        dc, nc, _cc = _patchmatch_solve_view_core(
            ref_g_coarse,
            ref_K_coarse,
            src_g_coarse_c,
            src_Ks_coarse,
            R_rels,
            t_rels,
            None,
            init_dc,
            init_nc,
            d_min_s,
            d_max_s,
            sigma_spatial,
            sigma_color,
            0.0,
            geom_max_cost,
            k_c,
            mid_iters,
            radius,
            step,
            top_k_views,
            False,
            src_indices=src_indices,
            src_hws=src_hws_coarse,
            src_valid=src_valid,
            src_quads=src_quads_coarse,
        )
        init_d, init_n = _joint_bilateral_upsample_dn(dc, nc, ref_g_coarse, ref_gray, d_min_s, d_max_s)
    else:
        rays = _compute_ray_grid(H, W, ref_K)
        init_d = jax.random.uniform(k_d, shape=(H, W), minval=d_min_s, maxval=d_max_s, dtype=jnp.float32)
        init_n = _sample_random_normals(k_n, H, W, rays)

    d_est, n_est, c_est = _patchmatch_solve_view_core(
        ref_gray,
        ref_K,
        src_grays_c,
        src_Ks,
        R_rels,
        t_rels,
        None,
        init_d,
        init_n,
        d_min_s,
        d_max_s,
        sigma_spatial,
        sigma_color,
        0.0,
        geom_max_cost,
        k_pm,
        fine_iters,
        radius,
        step,
        top_k_views,
        False,
        src_indices=src_indices,
        src_hws=src_hws,
        src_valid=src_valid,
        src_quads=src_quads,
    )
    return d_est, n_est, c_est, jnp.median(c_est)


@pallax_jit(static_argnames=("radius", "step", "top_k_views", "use_geom"))
def _patchmatch_solve_view_gpu(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: Optional[jnp.ndarray],
    init_depth: jnp.ndarray,
    init_normal: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    key: jax.Array,
    num_iters: int,
    radius: int,
    step: int,
    top_k_views: int,
    use_geom: bool,
    src_hws: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run packed Red-Black Checkerboard PatchMatch Stereo on GPU."""
    src_grays_c = _center_gray_fp16(src_grays)
    return _patchmatch_solve_view_core(
        ref_gray,
        ref_K,
        src_grays_c,
        src_Ks,
        R_rels,
        t_rels,
        src_depths,
        init_depth,
        init_normal,
        d_min,
        d_max,
        sigma_spatial,
        sigma_color,
        geom_weight,
        geom_max_cost,
        key,
        num_iters,
        radius,
        step,
        top_k_views,
        use_geom,
        src_hws=src_hws,
    )


def _patchmatch_photo_view_impl(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_max_cost: float,
    key: jax.Array,
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Core Stage-1 Photometric PatchMatch (shared by single-view jit and batched vmap/SPMD)."""
    H, W = ref_gray.shape
    S, Hs, Ws = src_grays.shape
    src_grays_c = _center_gray_fp16(src_grays)

    ref_g_c = src_g_c_fp16 = ref_K_c = src_Ks_c = src_hws_c = None
    if use_coarse:
        Hc, Wc = max(32, H // 2), max(32, W // 2)
        sx, sy = Wc / float(W), Hc / float(H)
        ref_g_c = jax.image.resize(ref_gray, (Hc, Wc), method="bilinear")
        ref_scale = jnp.array([[sx, 1.0, sx], [1.0, sy, sy], [1.0, 1.0, 1.0]], dtype=jnp.float32)
        ref_K_c = ref_K * ref_scale

        Hs_c, Ws_c = max(32, Hs // 2), max(32, Ws // 2)
        src_g_c = jax.image.resize(src_grays, (S, Hs_c, Ws_c), method="bilinear")
        ssx, ssy = Ws_c / float(Ws), Hs_c / float(Hs)
        src_scale = jnp.array([[[ssx, 1.0, ssx], [1.0, ssy, ssy], [1.0, 1.0, 1.0]]], dtype=jnp.float32)
        src_Ks_c = src_Ks * src_scale
        src_g_c_fp16 = _center_gray_fp16(src_g_c)
        if src_hws is not None:
            src_hws_c = jnp.stack(
                [
                    jnp.maximum(jnp.floor(src_hws[:, 0] * ssy), 1.0),
                    jnp.maximum(jnp.floor(src_hws[:, 1] * ssx), 1.0),
                ],
                axis=-1,
            )

    return _solve_photo_multiscale_core(
        ref_gray,
        ref_K,
        src_grays_c,
        src_Ks,
        R_rels,
        t_rels,
        d_min,
        d_max,
        sigma_spatial,
        sigma_color,
        geom_max_cost,
        key,
        coarse_iters,
        fine_iters,
        radius,
        step,
        top_k_views,
        use_coarse,
        ref_g_coarse=ref_g_c,
        src_g_coarse_c=src_g_c_fp16,
        ref_K_coarse=ref_K_c,
        src_Ks_coarse=src_Ks_c,
        src_hws=src_hws,
        src_hws_coarse=src_hws_c,
        src_valid=src_valid,
    )


@pallax_jit(static_argnames=("radius", "step", "top_k_views", "use_coarse"))
def _patchmatch_photo_view_gpu(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_max_cost: float,
    key: jax.Array,
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused Stage-1 Photometric PatchMatch (eliminates all eager resize/vmap(lambda)/init ops)."""
    return _patchmatch_photo_view_impl(
        ref_gray,
        ref_K,
        src_grays,
        src_Ks,
        R_rels,
        t_rels,
        d_min,
        d_max,
        sigma_spatial,
        sigma_color,
        geom_max_cost,
        key,
        coarse_iters,
        fine_iters,
        radius,
        step,
        top_k_views,
        use_coarse,
        src_hws=src_hws,
        src_valid=src_valid,
    )


def _patchmatch_geom_view_impl(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: jnp.ndarray,
    init_depth: jnp.ndarray,
    init_normal: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    key: jax.Array,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    src_grays_c = _center_gray_fp16(src_grays)
    d_est, n_est, c_est = _patchmatch_solve_view_core(
        ref_gray,
        ref_K,
        src_grays_c,
        src_Ks,
        R_rels,
        t_rels,
        src_depths,
        init_depth,
        init_normal,
        d_min,
        d_max,
        sigma_spatial,
        sigma_color,
        geom_weight,
        geom_max_cost,
        key,
        geom_iters,
        radius,
        step,
        top_k_views,
        True,
        src_hws=src_hws,
        src_valid=src_valid,
    )
    return d_est, n_est, c_est, jnp.median(c_est)


@pallax_jit(
    static_argnames=("radius", "step", "top_k_views"),
    donate_argnames=("init_normal",),  # donate init_normal (never read as cross-view src) for in-place buffer reuse
)
def _patchmatch_geom_view_gpu(
    ref_gray: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: jnp.ndarray,
    init_depth: jnp.ndarray,
    init_normal: jnp.ndarray,
    d_min: float,
    d_max: float,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    key: jax.Array,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    src_hws: Optional[jnp.ndarray] = None,
    src_valid: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused Stage-2 Geometric Consistency PatchMatch returning median cost without eager sync."""
    return _patchmatch_geom_view_impl(
        ref_gray,
        ref_K,
        src_grays,
        src_Ks,
        R_rels,
        t_rels,
        src_depths,
        init_depth,
        init_normal,
        d_min,
        d_max,
        sigma_spatial,
        sigma_color,
        geom_weight,
        geom_max_cost,
        key,
        geom_iters,
        radius,
        step,
        top_k_views,
        src_hws=src_hws,
        src_valid=src_valid,
    )


@pallax_jit(static_argnames=("use_coarse",))
def _prepare_mvs_gray_bank_gpu(
    all_grays: jnp.ndarray,
    use_coarse: bool,
) -> Tuple[jnp.ndarray, Optional[jnp.ndarray], Optional[jnp.ndarray]]:
    """Precompute centered FP16 and optional 0.5x coarse image banks ONCE across all chunks."""
    V_pool, H, W = all_grays.shape
    all_grays_c = _center_gray_fp16(all_grays)
    if use_coarse:
        all_clean = jnp.where(jnp.isfinite(all_grays), all_grays.astype(jnp.float32), jnp.float32(0.0))
        Hc, Wc = max(32, H // 2), max(32, W // 2)
        all_g_coarse = jax.image.resize(all_clean, (V_pool, Hc, Wc), method="bilinear")
        all_g_coarse_c = _center_gray_fp16(all_g_coarse)
        return all_grays_c, all_g_coarse, all_g_coarse_c
    return all_grays_c, None, None


def _compute_rel_poses_from_bank(
    all_Ks: jnp.ndarray,
    all_Rs: jnp.ndarray,
    all_ts: jnp.ndarray,
    ref_pos: jnp.ndarray,
    src_pos: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute ``(ref_Ks, src_Ks, R_rels, t_rels)`` directly on GPU from ``(V, ...)`` camera poses."""
    ref_Ks = all_Ks[ref_pos]
    ref_Rs = all_Rs[ref_pos]
    ref_ts = all_ts[ref_pos]
    src_Ks = all_Ks[src_pos]
    src_Rs = all_Rs[src_pos]
    src_ts = all_ts[src_pos]
    R_rels = jnp.einsum("...sij,...kj->...sik", src_Rs, ref_Rs)
    t_rels = src_ts - jnp.einsum("...sij,...j->...si", R_rels, ref_ts)
    return ref_Ks, src_Ks, R_rels, t_rels


def _photo_shared_chunk_body(
    all_grays: jnp.ndarray,
    all_grays_c: jnp.ndarray,
    all_g_coarse: Optional[jnp.ndarray],
    all_g_coarse_c: Optional[jnp.ndarray],
    k_scale: Optional[jnp.ndarray],
    ref_pos_b: jnp.ndarray,
    ref_Ks: jnp.ndarray,
    src_pos_b: jnp.ndarray,
    src_Ks_b: jnp.ndarray,
    R_rels_b: jnp.ndarray,
    t_rels_b: jnp.ndarray,
    d_mins: jnp.ndarray,
    d_maxs: jnp.ndarray,
    sigma_spatial: float,
    sigma_color: float,
    geom_max_cost: float,
    keys: jax.Array,
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    src_valid_b: Optional[jnp.ndarray] = None,
    all_quads: Optional[jnp.ndarray] = None,
    all_quads_coarse: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vmap body for shared-bank batched Stage-1 Photometric PatchMatch."""
    def _one_view(rp, rk, sp, sk, rr, tr, dmn, dmx, k, sv):
        ref_g_c = all_g_coarse[rp] if (use_coarse and all_g_coarse is not None) else None
        ref_K_c = rk * k_scale if (use_coarse and k_scale is not None) else None
        src_Ks_c = sk * k_scale[None, :, :] if (use_coarse and k_scale is not None) else None
        return _solve_photo_multiscale_core(
            all_grays[rp],
            rk,
            all_grays_c,
            sk,
            rr,
            tr,
            dmn,
            dmx,
            sigma_spatial,
            sigma_color,
            geom_max_cost,
            k,
            coarse_iters,
            fine_iters,
            radius,
            step,
            top_k_views,
            use_coarse,
            ref_g_coarse=ref_g_c,
            src_g_coarse_c=all_g_coarse_c if use_coarse else None,
            ref_K_coarse=ref_K_c,
            src_Ks_coarse=src_Ks_c,
            src_indices=sp,
            src_valid=sv,
            src_quads=all_quads,
            src_quads_coarse=all_quads_coarse if use_coarse else None,
        )

    in_axes = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0 if src_valid_b is not None else None)
    return jax.vmap(_one_view, in_axes=in_axes)(
        ref_pos_b, ref_Ks, src_pos_b, src_Ks_b, R_rels_b, t_rels_b, d_mins, d_maxs, keys, src_valid_b
    )


def _geom_shared_chunk_body(
    all_grays: jnp.ndarray,
    all_grays_c: jnp.ndarray,
    all_depths: jnp.ndarray,
    ref_pos_b: jnp.ndarray,
    ref_Ks: jnp.ndarray,
    src_pos_b: jnp.ndarray,
    src_Ks_b: jnp.ndarray,
    R_rels_b: jnp.ndarray,
    t_rels_b: jnp.ndarray,
    init_normals: jnp.ndarray,
    d_mins: jnp.ndarray,
    d_maxs: jnp.ndarray,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    keys: jax.Array,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    src_valid_b: Optional[jnp.ndarray] = None,
    all_quads: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vmap body for shared-bank batched Stage-2 Geometric Consistency PatchMatch."""
    def _one_view(rp, rk, sp, sk, rr, tr, inm, dmn, dmx, k, sv):
        d_est, n_est, c_est = _patchmatch_solve_view_core(
            all_grays[rp],
            rk,
            all_grays_c,
            sk,
            rr,
            tr,
            all_depths,
            all_depths[rp],
            inm,
            dmn,
            dmx,
            sigma_spatial,
            sigma_color,
            geom_weight,
            geom_max_cost,
            k,
            geom_iters,
            radius,
            step,
            top_k_views,
            True,
            src_indices=sp,
            src_valid=sv,
            src_quads=all_quads,
        )
        return d_est, n_est, c_est, jnp.median(c_est)

    in_axes = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 if src_valid_b is not None else None)
    return jax.vmap(_one_view, in_axes=in_axes)(
        ref_pos_b,
        ref_Ks,
        src_pos_b,
        src_Ks_b,
        R_rels_b,
        t_rels_b,
        init_normals,
        d_mins,
        d_maxs,
        keys,
        src_valid_b,
    )


@pallax_jit(static_argnames=("radius", "step", "top_k_views", "use_coarse"))
def _patchmatch_photo_shared_batch_gpu(
    all_grays: jnp.ndarray,      # (V_pool, H, W) shared image pool (zero S-way duplication!)
    ref_pos_b: jnp.ndarray,      # (B_v,) int32 reference indices into all_grays
    ref_Ks: jnp.ndarray,         # (B_v, 3, 3)
    src_pos_b: jnp.ndarray,      # (B_v, S) int32 source indices into all_grays
    src_Ks_b: jnp.ndarray,       # (B_v, S, 3, 3)
    R_rels_b: jnp.ndarray,       # (B_v, S, 3, 3)
    t_rels_b: jnp.ndarray,       # (B_v, S, 3)
    d_mins: jnp.ndarray,         # (B_v,)
    d_maxs: jnp.ndarray,         # (B_v,)
    sigma_spatial: float,
    sigma_color: float,
    geom_max_cost: float,
    keys: jax.Array,             # (B_v,) PRNG keys
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    all_grays_c: Optional[jnp.ndarray] = None,
    all_g_coarse: Optional[jnp.ndarray] = None,
    all_g_coarse_c: Optional[jnp.ndarray] = None,
    src_valid_b: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Shared-bank batched Stage-1 Photometric PatchMatch (5x smaller L2 working set & VRAM)."""
    V_pool, H, W = all_grays.shape
    if all_grays_c is None:
        all_grays_c = _center_gray_fp16(all_grays)
    use_quads = has_inline_mgpu()
    all_quads = pack_mvs_src_quads(all_grays_c) if use_quads else None
    if use_coarse:
        Hc, Wc = max(32, H // 2), max(32, W // 2)
        sx, sy = Wc / float(W), Hc / float(H)
        if all_g_coarse is None:
            all_clean = jnp.where(jnp.isfinite(all_grays), all_grays.astype(jnp.float32), jnp.float32(0.0))
            all_g_coarse = jax.image.resize(all_clean, (V_pool, Hc, Wc), method="bilinear")
        if all_g_coarse_c is None:
            all_g_coarse_c = _center_gray_fp16(all_g_coarse)
        all_quads_coarse = pack_mvs_src_quads(all_g_coarse_c) if use_quads else None
        k_scale = jnp.array([[sx, 1.0, sx], [1.0, sy, sy], [1.0, 1.0, 1.0]], dtype=jnp.float32)
    else:
        all_g_coarse = None
        all_g_coarse_c = None
        all_quads_coarse = None
        k_scale = None

    return _photo_shared_chunk_body(
        all_grays,
        all_grays_c,
        all_g_coarse,
        all_g_coarse_c,
        k_scale,
        ref_pos_b,
        ref_Ks,
        src_pos_b,
        src_Ks_b,
        R_rels_b,
        t_rels_b,
        d_mins,
        d_maxs,
        sigma_spatial,
        sigma_color,
        geom_max_cost,
        keys,
        coarse_iters,
        fine_iters,
        radius,
        step,
        top_k_views,
        use_coarse,
        src_valid_b=src_valid_b,
        all_quads=all_quads,
        all_quads_coarse=all_quads_coarse,
    )


@pallax_jit(
    static_argnames=("radius", "step", "top_k_views"),
    donate_argnames=("init_normals",),
)
def _patchmatch_geom_shared_batch_gpu(
    all_grays: jnp.ndarray,      # (V_pool, H, W) shared image pool
    ref_pos_b: jnp.ndarray,      # (B_v,) int32
    ref_Ks: jnp.ndarray,         # (B_v, 3, 3)
    src_pos_b: jnp.ndarray,      # (B_v, S) int32
    src_Ks_b: jnp.ndarray,       # (B_v, S, 3, 3)
    R_rels_b: jnp.ndarray,       # (B_v, S, 3, 3)
    t_rels_b: jnp.ndarray,       # (B_v, S, 3)
    all_depths: jnp.ndarray,     # (V_pool, H, W) shared Stage-1 depth pool (zero S-way duplication!)
    init_normals: jnp.ndarray,   # (B_v, H, W, 3) donated buffer
    d_mins: jnp.ndarray,
    d_maxs: jnp.ndarray,
    sigma_spatial: float,
    sigma_color: float,
    geom_weight: float,
    geom_max_cost: float,
    keys: jax.Array,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    all_grays_c: Optional[jnp.ndarray] = None,
    src_valid_b: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Shared-bank batched Stage-2 Geometric Consistency PatchMatch (zero depth/image copies)."""
    if all_grays_c is None:
        all_grays_c = _center_gray_fp16(all_grays)
    all_quads = pack_mvs_src_quads(all_grays_c) if has_inline_mgpu() else None

    return _geom_shared_chunk_body(
        all_grays,
        all_grays_c,
        all_depths,
        ref_pos_b,
        ref_Ks,
        src_pos_b,
        src_Ks_b,
        R_rels_b,
        t_rels_b,
        init_normals,
        d_mins,
        d_maxs,
        sigma_spatial,
        sigma_color,
        geom_weight,
        geom_max_cost,
        keys,
        geom_iters,
        radius,
        step,
        top_k_views,
        src_valid_b=src_valid_b,
        all_quads=all_quads,
    )


@pallax_jit(static_argnames=("radius", "step", "top_k_views", "use_coarse", "return_cost"))
def _patchmatch_photo_shared_scan_gpu(
    all_grays: jnp.ndarray,         # (V_pool, H, W)
    all_Ks: jnp.ndarray,            # (V_pool, 3, 3)
    all_Rs: jnp.ndarray,            # (V_pool, 3, 3)
    all_ts: jnp.ndarray,            # (V_pool, 3)
    ref_pos_chunks: jnp.ndarray,    # (N_c, B_v) int32
    src_pos_chunks: jnp.ndarray,    # (N_c, B_v, S) int32
    d_min_chunks: jnp.ndarray,      # (N_c, B_v) float32
    d_max_chunks: jnp.ndarray,      # (N_c, B_v) float32
    seed_chunks: jnp.ndarray,       # (N_c, B_v) int32
    sigma_spatial: jnp.ndarray,
    sigma_color: jnp.ndarray,
    geom_max_cost: jnp.ndarray,
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    return_cost: bool,
    all_grays_c: Optional[jnp.ndarray] = None,
    all_g_coarse: Optional[jnp.ndarray] = None,
    all_g_coarse_c: Optional[jnp.ndarray] = None,
    src_valid_chunks: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray]:
    """Single-dispatch ``lax.scan`` Stage-1 Photometric PatchMatch over all view chunks.

    Computes relative poses and PRNG keys on GPU per chunk, eliminates per-chunk H2D and
    ``jnp.concatenate`` 2x VRAM spikes, and skips stacking unused Stage-1 cost maps when
    ``return_cost=False`` (Stage 2 follows).
    """
    V_pool, H, W = all_grays.shape
    if all_grays_c is None:
        all_grays_c = _center_gray_fp16(all_grays)
    use_quads = has_inline_mgpu()
    all_quads = pack_mvs_src_quads(all_grays_c) if use_quads else None
    if use_coarse:
        Hc, Wc = max(32, H // 2), max(32, W // 2)
        sx, sy = Wc / float(W), Hc / float(H)
        if all_g_coarse is None:
            all_clean = jnp.where(jnp.isfinite(all_grays), all_grays.astype(jnp.float32), jnp.float32(0.0))
            all_g_coarse = jax.image.resize(all_clean, (V_pool, Hc, Wc), method="bilinear")
        if all_g_coarse_c is None:
            all_g_coarse_c = _center_gray_fp16(all_g_coarse)
        all_quads_coarse = pack_mvs_src_quads(all_g_coarse_c) if use_quads else None
        k_scale = jnp.array([[sx, 1.0, sx], [1.0, sy, sy], [1.0, 1.0, 1.0]], dtype=jnp.float32)
    else:
        all_g_coarse = None
        all_g_coarse_c = None
        all_quads_coarse = None
        k_scale = None

    def _scan_body(_carry, chunk_in):
        if src_valid_chunks is not None:
            rp_b, sp_b, dmn_b, dmx_b, seeds_b, sv_b = chunk_in
        else:
            rp_b, sp_b, dmn_b, dmx_b, seeds_b = chunk_in
            sv_b = None
        ref_Ks, src_Ks, R_rels, t_rels = _compute_rel_poses_from_bank(all_Ks, all_Rs, all_ts, rp_b, sp_b)
        keys_b = jax.vmap(jax.random.key)(seeds_b)
        pd_c, pn_c, pc_c, pmed_c = _photo_shared_chunk_body(
            all_grays,
            all_grays_c,
            all_g_coarse,
            all_g_coarse_c,
            k_scale,
            rp_b,
            ref_Ks,
            sp_b,
            src_Ks,
            R_rels,
            t_rels,
            dmn_b,
            dmx_b,
            sigma_spatial,
            sigma_color,
            geom_max_cost,
            keys_b,
            coarse_iters,
            fine_iters,
            radius,
            step,
            top_k_views,
            use_coarse,
            src_valid_b=sv_b,
            all_quads=all_quads,
            all_quads_coarse=all_quads_coarse,
        )
        if return_cost:
            return None, (pd_c, pn_c, pc_c, pmed_c)
        return None, (pd_c, pn_c, pmed_c)

    xs = (
        (ref_pos_chunks, src_pos_chunks, d_min_chunks, d_max_chunks, seed_chunks, src_valid_chunks)
        if src_valid_chunks is not None
        else (ref_pos_chunks, src_pos_chunks, d_min_chunks, d_max_chunks, seed_chunks)
    )
    _, out = jax.lax.scan(_scan_body, None, xs)
    if return_cost:
        pd_all, pn_all, pc_all, pmed_all = out
        return pd_all, pn_all, pc_all, pmed_all
    pd_all, pn_all, pmed_all = out
    return pd_all, pn_all, None, pmed_all


@pallax_jit(
    static_argnames=("radius", "step", "top_k_views"),
    donate_argnames=("init_normals_chunks",),
)
def _patchmatch_geom_shared_scan_gpu(
    all_grays: jnp.ndarray,            # (V_pool, H, W)
    all_Ks: jnp.ndarray,               # (V_pool, 3, 3)
    all_Rs: jnp.ndarray,               # (V_pool, 3, 3)
    all_ts: jnp.ndarray,               # (V_pool, 3)
    ref_pos_chunks: jnp.ndarray,       # (N_c, B_v) int32
    src_pos_chunks: jnp.ndarray,       # (N_c, B_v, S) int32
    all_depths: jnp.ndarray,           # (V_pool, H, W)
    init_normals_chunks: jnp.ndarray,  # (N_c, B_v, H, W, 3) donated buffer
    d_min_chunks: jnp.ndarray,         # (N_c, B_v) float32
    d_max_chunks: jnp.ndarray,         # (N_c, B_v) float32
    seed_chunks: jnp.ndarray,          # (N_c, B_v) int32
    sigma_spatial: jnp.ndarray,
    sigma_color: jnp.ndarray,
    geom_weight: jnp.ndarray,
    geom_max_cost: jnp.ndarray,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    all_grays_c: Optional[jnp.ndarray] = None,
    src_valid_chunks: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-dispatch ``lax.scan`` Stage-2 Geometric PatchMatch with donated Stage-1 normals."""
    if all_grays_c is None:
        all_grays_c = _center_gray_fp16(all_grays)
    all_quads = pack_mvs_src_quads(all_grays_c) if has_inline_mgpu() else None

    def _scan_body(_carry, chunk_in):
        if src_valid_chunks is not None:
            rp_b, sp_b, inm_b, dmn_b, dmx_b, seeds_b, sv_b = chunk_in
        else:
            rp_b, sp_b, inm_b, dmn_b, dmx_b, seeds_b = chunk_in
            sv_b = None
        ref_Ks, src_Ks, R_rels, t_rels = _compute_rel_poses_from_bank(all_Ks, all_Rs, all_ts, rp_b, sp_b)
        keys_b = jax.vmap(jax.random.key)(seeds_b)
        gd_c, gn_c, gc_c, gmed_c = _geom_shared_chunk_body(
            all_grays,
            all_grays_c,
            all_depths,
            rp_b,
            ref_Ks,
            sp_b,
            src_Ks,
            R_rels,
            t_rels,
            inm_b,
            dmn_b,
            dmx_b,
            sigma_spatial,
            sigma_color,
            geom_weight,
            geom_max_cost,
            keys_b,
            geom_iters,
            radius,
            step,
            top_k_views,
            src_valid_b=sv_b,
            all_quads=all_quads,
        )
        return None, (gd_c, gn_c, gc_c, gmed_c)

    xs = (
        (
            ref_pos_chunks,
            src_pos_chunks,
            init_normals_chunks,
            d_min_chunks,
            d_max_chunks,
            seed_chunks,
            src_valid_chunks,
        )
        if src_valid_chunks is not None
        else (
            ref_pos_chunks,
            src_pos_chunks,
            init_normals_chunks,
            d_min_chunks,
            d_max_chunks,
            seed_chunks,
        )
    )
    _, (gd_all, gn_all, gc_all, gmed_all) = jax.lax.scan(_scan_body, None, xs)
    return gd_all, gn_all, gc_all, gmed_all


@pallax_jit(static_argnames=("radius", "step", "top_k_views", "use_coarse"))
def _patchmatch_photo_group_batch_gpu(
    ref_grays_b: jnp.ndarray,    # (B_v, H, W)
    ref_Ks_b: jnp.ndarray,       # (B_v, 3, 3)
    src_grays_b: jnp.ndarray,    # (B_v, S, Hs, Ws)
    src_Ks_b: jnp.ndarray,       # (B_v, S, 3, 3)
    R_rels_b: jnp.ndarray,       # (B_v, S, 3, 3)
    t_rels_b: jnp.ndarray,       # (B_v, S, 3)
    d_mins: jnp.ndarray,         # (B_v,)
    d_maxs: jnp.ndarray,         # (B_v,)
    sigma_spatial: jnp.ndarray,
    sigma_color: jnp.ndarray,
    geom_max_cost: jnp.ndarray,
    seeds_b: jnp.ndarray,        # (B_v,) int32
    coarse_iters: jnp.ndarray,
    fine_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    use_coarse: bool,
    src_hws_b: Optional[jnp.ndarray] = None,
    src_valid_b: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched Stage-1 Photometric PatchMatch for same-``(H, W, Hs, Ws, S)`` heterogeneous groups."""
    keys_b = jax.vmap(jax.random.key)(seeds_b)
    in_axes = (
        0, 0, 0, 0, 0, 0, 0, 0, 0,
        0 if src_hws_b is not None else None,
        0 if src_valid_b is not None else None,
    )
    return jax.vmap(
        lambda rg, rk, sg, sk, rr, tr, dmn, dmx, k, shw, sv: _patchmatch_photo_view_impl(
            rg, rk, sg, sk, rr, tr, dmn, dmx,
            sigma_spatial, sigma_color, geom_max_cost, k,
            coarse_iters, fine_iters, radius, step, top_k_views, use_coarse,
            src_hws=shw, src_valid=sv,
        ),
        in_axes=in_axes,
    )(ref_grays_b, ref_Ks_b, src_grays_b, src_Ks_b, R_rels_b, t_rels_b, d_mins, d_maxs, keys_b, src_hws_b, src_valid_b)


@pallax_jit(
    static_argnames=("radius", "step", "top_k_views"),
    donate_argnames=("init_normals_b",),
)
def _patchmatch_geom_group_batch_gpu(
    ref_grays_b: jnp.ndarray,     # (B_v, H, W)
    ref_Ks_b: jnp.ndarray,        # (B_v, 3, 3)
    src_grays_b: jnp.ndarray,     # (B_v, S, Hs, Ws)
    src_Ks_b: jnp.ndarray,        # (B_v, S, 3, 3)
    R_rels_b: jnp.ndarray,        # (B_v, S, 3, 3)
    t_rels_b: jnp.ndarray,        # (B_v, S, 3)
    src_depths_b: jnp.ndarray,    # (B_v, S, Hs, Ws)
    init_depths_b: jnp.ndarray,   # (B_v, H, W)
    init_normals_b: jnp.ndarray,  # (B_v, H, W, 3) donated
    d_mins: jnp.ndarray,
    d_maxs: jnp.ndarray,
    sigma_spatial: jnp.ndarray,
    sigma_color: jnp.ndarray,
    geom_weight: jnp.ndarray,
    geom_max_cost: jnp.ndarray,
    seeds_b: jnp.ndarray,
    geom_iters: jnp.ndarray,
    radius: int,
    step: int,
    top_k_views: int,
    src_hws_b: Optional[jnp.ndarray] = None,
    src_valid_b: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched Stage-2 Geometric PatchMatch for same-``(H, W, Hs, Ws, S)`` heterogeneous groups."""
    keys_b = jax.vmap(jax.random.key)(seeds_b)
    in_axes = (
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0 if src_hws_b is not None else None,
        0 if src_valid_b is not None else None,
    )
    return jax.vmap(
        lambda rg, rk, sg, sk, rr, tr, sd, idp, inm, dmn, dmx, k, shw, sv: _patchmatch_geom_view_impl(
            rg, rk, sg, sk, rr, tr, sd, idp, inm, dmn, dmx,
            sigma_spatial, sigma_color, geom_weight, geom_max_cost, k,
            geom_iters, radius, step, top_k_views,
            src_hws=shw, src_valid=sv,
        ),
        in_axes=in_axes,
    )(
        ref_grays_b, ref_Ks_b, src_grays_b, src_Ks_b, R_rels_b, t_rels_b,
        src_depths_b, init_depths_b, init_normals_b, d_mins, d_maxs, keys_b,
        src_hws_b, src_valid_b,
    )

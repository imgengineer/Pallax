"""Pallas Mosaic GPU kernels for PatchMatch MVS bilateral precomputation and propagation."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pallax.kernels.mosaic as _mk
from .runtime import _is_ad_tracing, _sm75_clip, _sm75_max, pl, plgpu

def mosaic_mvs_precompute_ref_bilateral(
    ref_gray_c: jnp.ndarray,
    radius: int,
    step: int,
    sigma_spatial: float,
    sigma_color: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Two-pass parity-split bilateral reference patch pre-whitening (Mosaic GPU + XLA fallback).

    Args:
        ref_gray_c: ``float32[H, W]`` zero-centered reference grayscale image (``gray - 0.5``).
        radius: static patch half-radius (``side = 2 * radius + 1``).
        step: static stride between patch samples.
        sigma_spatial: spatial Gaussian sigma (pixels).
        sigma_color: bilateral intensity sigma.

    Returns:
        ``(w_norm_rb, w_rhat_rb, ref_ok_rb)`` with shapes:
          - ``w_norm_rb``: ``float16[2, side, side, H, W_half]``
          - ``w_rhat_rb``: ``float16[2, side, side, H, W_half]``
          - ``ref_ok_rb``: ``bool[2, H, W_half]``
    """
    H, W = ref_gray_c.shape
    W_pad = W + (W % 2)
    W_half = W_pad // 2
    r = int(radius)
    st = int(step)
    coords_1d = [i * st for i in range(-r, r + 1)]
    side = len(coords_1d)
    inv_2sc2_arr = jnp.asarray(1.0 / (2.0 * sigma_color * sigma_color), dtype=jnp.float32)

    if (
        _mk.has_mosaic_gpu()
        and not _is_ad_tracing(ref_gray_c)
        and ref_gray_c.dtype == jnp.float32
        and 1 <= r <= 5
        and W_half >= 16
    ):
        max_off = r * st
        pad_x = max_off + (max_off % 2)
        col_pad0 = pad_x // 2
        W_half_128 = ((W_half + 127) // 128) * 128
        extra_cols = W_half_128 - W_half
        right_pad_x = pad_x + (W_pad - W) + 2 * extra_cols
        ref_pad = jnp.pad(
            ref_gray_c,
            ((max_off, max_off), (pad_x, right_pad_x)),
            mode="edge",
        )
        # Split even/odd columns so every neighbor slice is contiguous & 128-wide coalesced
        ref_eo = jnp.stack([ref_pad[:, 0::2], ref_pad[:, 1::2]], axis=0)

        inv_2ss2_arr = jnp.asarray(1.0 / (2.0 * sigma_spatial * sigma_spatial), dtype=jnp.float32)
        dx_info = tuple((dx % 2 == 0, dx // 2, float(dx * dx)) for dx in coords_1d)
        sig_params_2 = jnp.stack([inv_2ss2_arr, inv_2sc2_arr])
        n_ct = W_half_128 // 128

        def ref_bilat_kern(ref_eo_g, sig_g, wn_g, wrh_g, ok_g):
            c = jax.lax.axis_index("c")
            y = jax.lax.axis_index("y")
            ct = jax.lax.axis_index("ct")
            col_base = ct * jnp.int32(128)
            p = (y + c) & jnp.int32(1)
            inv_2ss2 = sig_g[0]
            inv_2sc2 = sig_g[1]
            ref_c = ref_eo_g[p, y + jnp.int32(max_off), pl.ds(jnp.int32(col_pad0) + col_base, 128)]

            z = jnp.zeros((128,), dtype=jnp.float32)

            # Pass 1: register-only moments centered around ref_c (cancellation-free)
            def _pass1_row(r_i, accs):
                s_w, s_wd, s_wdd = accs
                dy = (r_i - jnp.int32(r)) * jnp.int32(st)
                ry = y + jnp.int32(max_off) + dy
                dy_f = dy.astype(jnp.float32)
                dy2_f = dy_f * dy_f
                for _c_i, (dx_even, dx_half, dx2_f) in enumerate(dx_info):
                    if dx_even:
                        p_n = p
                        col_off = jnp.int32(dx_half)
                    else:
                        p_n = jnp.int32(1) - p
                        col_off = jnp.int32(dx_half) + p
                    rp = ref_eo_g[p_n, ry, pl.ds(jnp.int32(col_pad0) + col_base + col_off, 128)]
                    diff = rp - ref_c
                    d2 = dy2_f + jnp.float32(dx2_f)
                    wb = jnp.exp(-(d2 * inv_2ss2 + (diff * diff) * inv_2sc2))
                    s_w = s_w + wb
                    wd = wb * diff
                    s_wd = s_wd + wd
                    s_wdd = s_wdd + wd * diff
                return (s_w, s_wd, s_wdd)

            s_w, s_wd, s_wdd = jax.lax.fori_loop(0, side, _pass1_row, (z, z, z))

            w_sum = _sm75_max(s_w, jnp.float32(1e-8))
            inv_w_sum = jnp.float32(1.0) / w_sum
            mu_d = s_wd * inv_w_sum
            var_r = _sm75_max(s_wdd * inv_w_sum - mu_d * mu_d, jnp.float32(0.0))
            ref_ok = var_r >= jnp.float32(1e-6)
            inv_std_r = jnp.where(
                ref_ok,
                jax.lax.rsqrt(_sm75_max(var_r, jnp.float32(1e-10))),
                jnp.float32(0.0),
            )
            ok_g[c, y, pl.ds(col_base, 128)] = jnp.where(ref_ok, jnp.float32(1.0), jnp.float32(0.0))

            # Pass 2: L1-cached recompute & FP16 write of w_norm / w_rhat
            def _pass2_row(r_i, carry):
                dy = (r_i - jnp.int32(r)) * jnp.int32(st)
                ry = y + jnp.int32(max_off) + dy
                dy_f = dy.astype(jnp.float32)
                dy2_f = dy_f * dy_f
                for c_i, (dx_even, dx_half, dx2_f) in enumerate(dx_info):
                    if dx_even:
                        p_n = p
                        col_off = jnp.int32(dx_half)
                    else:
                        p_n = jnp.int32(1) - p
                        col_off = jnp.int32(dx_half) + p
                    rp = ref_eo_g[p_n, ry, pl.ds(jnp.int32(col_pad0) + col_base + col_off, 128)]
                    diff = rp - ref_c
                    d2 = dy2_f + jnp.float32(dx2_f)
                    wb = jnp.exp(-(d2 * inv_2ss2 + (diff * diff) * inv_2sc2))
                    wn = wb * inv_w_sum
                    wrh = wn * (diff - mu_d) * inv_std_r
                    wn_g[c, r_i, c_i, y, pl.ds(col_base, 128)] = wn.astype(jnp.float16)
                    wrh_g[c, r_i, c_i, y, pl.ds(col_base, 128)] = wrh.astype(jnp.float16)
                return carry

            _ = jax.lax.fori_loop(0, side, _pass2_row, jnp.int32(0))

        wn_p, wrh_p, ok_p = plgpu.kernel(
            ref_bilat_kern,
            out_type=(
                jax.ShapeDtypeStruct((2, side, side, H, W_half_128), jnp.float16),
                jax.ShapeDtypeStruct((2, side, side, H, W_half_128), jnp.float16),
                jax.ShapeDtypeStruct((2, H, W_half_128), jnp.float32),
            ),
            grid=(2, H, n_ct),
            grid_names=("c", "y", "ct"),
        )(ref_eo, sig_params_2)
        return wn_p[:, :, :, :, :W_half], wrh_p[:, :, :, :, :W_half], ok_p[:, :, :W_half] > jnp.float32(0.5)

    # Exact XLA fallback matching mvs._precompute_ref_half
    coords_np = np.asarray(coords_1d, dtype=np.int32)
    dy_np, dx_np = np.meshgrid(coords_np, coords_np, indexing="ij")
    dx_off_i = jnp.asarray(dx_np.reshape(-1), dtype=jnp.int32)
    dy_off_i = jnp.asarray(dy_np.reshape(-1), dtype=jnp.int32)
    dx_off_f = dx_off_i.astype(jnp.float32)
    dy_off_f = dy_off_i.astype(jnp.float32)
    dist2 = dx_off_f * dx_off_f + dy_off_f * dy_off_f
    w_spatial = jnp.exp(-dist2 / (2.0 * sigma_spatial * sigma_spatial))

    ys_act_i = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols_half = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs_red = 2 * cols_half + (ys_act_i % 2)
    xs_blk = 2 * cols_half + ((ys_act_i + 1) % 2)

    def _precompute_half(xs_half):
        ref_c = ref_gray_c[ys_act_i, jnp.minimum(xs_half, W - 1)]
        rx_all = jnp.clip(xs_half[None, :, :] + dx_off_i[:, None, None], 0, W - 1)
        ry_all = jnp.clip(ys_act_i[None, :, :] + dy_off_i[:, None, None], 0, H - 1)
        rp = ref_gray_c[ry_all, rx_all]
        wb = w_spatial[:, None, None] * jnp.exp(-((rp - ref_c[None, :, :]) ** 2) * inv_2sc2_arr)
        w_sum = jnp.maximum(jnp.sum(wb, axis=0, keepdims=True), 1e-8)
        w_norm = wb / w_sum
        mu_r = jnp.sum(w_norm * rp, axis=0, keepdims=True)
        r_c = rp - mu_r
        var_r = jnp.sum(w_norm * r_c * r_c, axis=0)
        ref_ok = var_r >= 1e-6
        inv_std_r = jnp.where(ref_ok, 1.0 / jnp.sqrt(jnp.maximum(var_r, 1e-10)), 0.0)
        w_rhat = w_norm * r_c * inv_std_r[None, :, :]
        return (
            w_norm.astype(jnp.float16).reshape(side, side, H, W_half),
            w_rhat.astype(jnp.float16).reshape(side, side, H, W_half),
            ref_ok,
        )

    wn0, wrh0, rok0 = _precompute_half(xs_red)
    wn1, wrh1, rok1 = _precompute_half(xs_blk)
    return (
        jnp.stack([wn0, wn1], axis=0),
        jnp.stack([wrh0, wrh1], axis=0),
        jnp.stack([rok0, rok1], axis=0),
    )


_MVS_RB_STAR_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-5, 0), (5, 0), (0, -5), (0, 5),
)


def mosaic_mvs_propagate_planes_8nb(
    d_rb: jnp.ndarray,
    n_rb: jnp.ndarray,
    rays_rb: jnp.ndarray,
    color: jnp.ndarray | int,
    d_min: jnp.ndarray | float,
    d_max: jnp.ndarray | float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Coalesced SoA 8-neighbor Red-Black checkerboard slanted-plane propagation.

    Args:
        d_rb: ``float32[2, H, W_half]`` packed Red/Black depths.
        n_rb: ``float32[2, H, W_half, 3]`` packed Red/Black unit normals.
        rays_rb: ``float32[2, H, W_half, 3]`` packed Red/Black camera rays.
        color: active color index (``0`` for Red, ``1`` for Black).
        d_min: minimum allowed depth.
        d_max: maximum allowed depth.

    Returns:
        ``(prop_ds float32[8, H, W_half], nb_ns float32[8, H, W_half, 3])``.
    """
    _two, H, W_half = d_rb.shape
    c_i32 = jnp.asarray(color, dtype=jnp.int32)
    d_min_f = jnp.asarray(d_min, dtype=jnp.float32)
    d_max_f = jnp.asarray(d_max, dtype=jnp.float32)

    if (
        _mk.has_mosaic_gpu()
        and not _is_ad_tracing(d_rb, n_rb, rays_rb, d_min, d_max)
        and d_rb.dtype == jnp.float32
        and n_rb.dtype == jnp.float32
        and rays_rb.dtype == jnp.float32
        and W_half >= 16
    ):
        W_half_128 = ((W_half + 127) // 128) * 128
        right_extra = W_half_128 - W_half
        pad_col = 3  # covers horizontal offsets dx in {-5, -1, +1, +5}

        def _prep_soa_2hw(arr: jnp.ndarray) -> jnp.ndarray:
            return jnp.pad(arr, ((0, 0), (0, 0), (pad_col, pad_col + right_extra)), mode="edge")

        d_pad = _prep_soa_2hw(d_rb)
        nx_pad = _prep_soa_2hw(n_rb[..., 0])
        ny_pad = _prep_soa_2hw(n_rb[..., 1])
        nz_pad = _prep_soa_2hw(n_rb[..., 2])
        rx_pad = _prep_soa_2hw(rays_rb[..., 0])
        ry_pad = _prep_soa_2hw(rays_rb[..., 1])
        rz_pad = _prep_soa_2hw(rays_rb[..., 2])

        color_1 = c_i32.reshape((1,))
        dmin_1 = d_min_f.reshape((1,))
        dmax_1 = d_max_f.reshape((1,))
        n_ct = W_half_128 // 128

        def prop_kern(
            d_g, nx_g, ny_g, nz_g, rx_g, ry_g, rz_g,
            c_g, dmin_g, dmax_g,
            o_pd_g, o_nx_g, o_ny_g, o_nz_g,
        ):
            y = jax.lax.axis_index("y")
            ct = jax.lax.axis_index("ct")
            col_base = ct * jnp.int32(128)
            sl_out = pl.ds(col_base, 128)
            sl_cur = pl.ds(jnp.int32(pad_col) + col_base, 128)
            c = c_g[0]
            opp = jnp.int32(1) - c
            p = (y + c) & jnp.int32(1)
            dmin_v = dmin_g[0]
            dmax_v = dmax_g[0]

            rc_x = rx_g[c, y, sl_cur]
            rc_y = ry_g[c, y, sl_cur]
            rc_z = rz_g[c, y, sl_cur]

            for i, (dy, dx) in enumerate(_MVS_RB_STAR_OFFSETS):
                if dx == 0:
                    yc = _sm75_clip(y + jnp.int32(dy), jnp.int32(0), jnp.int32(H - 1))
                    src_c = (yc + p) & jnp.int32(1)
                    sl_src = sl_cur
                else:
                    yc = y
                    src_c = opp
                    sl_src = pl.ds(jnp.int32(pad_col + (dx // 2)) + col_base + p, 128)

                d_nb = d_g[src_c, yc, sl_src]
                nx = nx_g[src_c, yc, sl_src]
                ny = ny_g[src_c, yc, sl_src]
                nz = nz_g[src_c, yc, sl_src]
                rx = rx_g[src_c, yc, sl_src]
                ry = ry_g[src_c, yc, sl_src]
                rz = rz_g[src_c, yc, sl_src]

                D_nb = d_nb * (nx * rx + ny * ry + nz * rz)
                denom = nx * rc_x + ny * rc_y + nz * rc_z
                safe_denom = jnp.where(denom < jnp.float32(-0.08), denom, jnp.float32(-0.08))
                d_prop = _sm75_clip(D_nb / safe_denom, dmin_v, dmax_v)

                o_pd_g[i, y, sl_out] = d_prop
                o_nx_g[i, y, sl_out] = nx
                o_ny_g[i, y, sl_out] = ny
                o_nz_g[i, y, sl_out] = nz

        pd_p, pnx_p, pny_p, pnz_p = plgpu.kernel(
            prop_kern,
            out_type=(
                jax.ShapeDtypeStruct((8, H, W_half_128), jnp.float32),
                jax.ShapeDtypeStruct((8, H, W_half_128), jnp.float32),
                jax.ShapeDtypeStruct((8, H, W_half_128), jnp.float32),
                jax.ShapeDtypeStruct((8, H, W_half_128), jnp.float32),
            ),
            grid=(H, n_ct),
            grid_names=("y", "ct"),
        )(d_pad, nx_pad, ny_pad, nz_pad, rx_pad, ry_pad, rz_pad, color_1, dmin_1, dmax_1)
        nb_ns = jnp.stack([pnx_p[:, :, :W_half], pny_p[:, :, :W_half], pnz_p[:, :, :W_half]], axis=-1)
        return pd_p[:, :, :W_half], nb_ns

    # Exact packed-RB XLA fallback (bit-exact parity with Mosaic GPU border clamping)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    opp = jnp.int32(1) - c_i32
    p = (ys + c_i32) & jnp.int32(1)
    rays_cur = rays_rb[c_i32]

    pd_list = []
    ns_list = []
    for dy, dx in _MVS_RB_STAR_OFFSETS:
        if dx == 0:
            yc = jnp.clip(ys + jnp.int32(dy), 0, H - 1)
            src_c = (yc + p) & jnp.int32(1)
            src_col = cols
        else:
            yc = ys
            src_c = opp
            src_col = jnp.clip(cols + jnp.int32(dx // 2) + p, 0, W_half - 1)
        d_nb = d_rb[src_c, yc, src_col]
        n_nb = n_rb[src_c, yc, src_col]
        r_nb = rays_rb[src_c, yc, src_col]
        D_nb = d_nb * jnp.sum(n_nb * r_nb, axis=-1)
        denom = jnp.sum(n_nb * rays_cur, axis=-1)
        safe_denom = jnp.where(denom < -0.08, denom, -0.08)
        d_prop = jnp.clip(D_nb / safe_denom, d_min_f, d_max_f)
        pd_list.append(d_prop)
        ns_list.append(n_nb)
    return jnp.stack(pd_list, axis=0), jnp.stack(ns_list, axis=0)

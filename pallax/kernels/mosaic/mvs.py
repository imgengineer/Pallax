"""Pallas Mosaic GPU kernels for PatchMatch MVS bilateral precomputation and propagation."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pallax.kernels.mosaic as _mk
from pallax.kernels.backend import resolve_kernel_backend
from .runtime import _is_ad_tracing, _sm75_clip, _sm75_max, pl, plgpu

def mosaic_mvs_precompute_ref_bilateral(
    ref_gray_c: jnp.ndarray,
    radius: int,
    step: int,
    sigma_spatial: float,
    sigma_color: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Two-pass parity-split bilateral reference patch pre-whitening (Mosaic/CuTe/XLA).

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
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.mvs import cute_mvs_precompute_ref_bilateral

        return cute_mvs_precompute_ref_bilateral(
            ref_gray_c, radius, step, sigma_spatial, sigma_color
        )

    H, W = ref_gray_c.shape
    W_pad = W + (W % 2)
    W_half = W_pad // 2
    r = int(radius)
    st = int(step)
    coords_1d = [i * st for i in range(-r, r + 1)]
    side = len(coords_1d)
    sig_sp_raw = jnp.asarray(sigma_spatial, dtype=jnp.float32)
    sig_sp_arr = jnp.where(sig_sp_raw > jnp.float32(0.0), sig_sp_raw, jnp.float32(float(r)))
    inv_2sc2_arr = jnp.asarray(1.0 / (2.0 * sigma_color * sigma_color), dtype=jnp.float32)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(ref_gray_c)
        and ref_gray_c.dtype == jnp.float32
        and 1 <= r <= 6
        and W_half >= 16
    ):
        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_ex2_approx,
            ptx_fma_f32,
            ptx_ld_global_nc_f32,
            ptx_max_f32,
            ptx_rcp_nr1,
            ptx_rsqrt_approx,
        )

        if _mk.has_tma_mosaic_gpu() and r <= 3:
            from .blackwell import mosaic_tma_mvs_bilateral_precompute

            return mosaic_tma_mvs_bilateral_precompute(
                ref_gray_c, r, st, sig_sp_arr, sigma_color
            )

        if has_inline_mgpu():
            # Zero-pad, zero-slice LoweringSemantics.Lane kernel (backported from CuTe DSL: ~2.5x faster!)
            inv_2ss2_arr = jnp.float32(1.0) / (jnp.float32(2.0) * sig_sp_arr * sig_sp_arr)
            sig_2 = jnp.stack([inv_2ss2_arr, inv_2sc2_arr])
            grid_x = (W_half + 127) // 128

            def _pre_lane_kern(ref_r, sig_r, wn_r, wrh_r, ok_r):
                c_ax = jax.lax.axis_index("c")
                y_ax = jax.lax.axis_index("y")
                bx_ax = jax.lax.axis_index("bx")

                @inline_mgpu(
                    arg_types=(
                        REF_RO, REF_RO, REF_WO, REF_WO, REF_WO,
                        plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT,
                    ),
                    return_type=(),
                )
                def _body(ctx, ref_g, sig_g, wn_g, wrh_g, ok_g, c_fa, y_fa, bx_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    i64 = ir.IntegerType.get_signless(64)
                    u8 = ir.IntegerType.get_signless(8)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()
                    f16 = ir.F16Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, v)

                    tid_i32 = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    c_i32 = extract_splat_scalar(c_fa)
                    y_i32 = extract_splat_scalar(y_fa)
                    bx_i32 = extract_splat_scalar(bx_fa)
                    col_i32 = arith.addi(arith.muli(bx_i32, ci(128)), tid_i32)

                    in_b = arith.cmpi(arith.CmpIPredicate.slt, col_i32, ci(W_half))
                    if_op = scf.IfOp(in_b, [], has_else=False)
                    with ir.InsertionPoint(if_op.then_block):
                        ci_idx = arith.index_cast(idx_t, c_i32)
                        yi_idx = arith.index_cast(idx_t, y_i32)
                        col_idx = arith.index_cast(idx_t, col_i32)

                        p = arith.andi(arith.addi(y_i32, c_i32), ci(1))
                        x_raw = arith.addi(arith.shli(col_i32, ci(1)), p)
                        x_c = arith.minsi(x_raw, ci(W - 1))
                        W_i32 = ci(W)
                        H_m1 = ci(H - 1)
                        W_m1 = ci(W - 1)

                        inv_2ss2 = memref_d.load(sig_g, [cx(0)])
                        inv_2sc2 = memref_d.load(sig_g, [cx(1)])
                        neg_l2e = cf(-1.4426950408889634)
                        scale_sp = arith.mulf(inv_2ss2, neg_l2e)
                        scale_co = arith.mulf(inv_2sc2, neg_l2e)

                        ref_c_off = arith.extsi(i64, arith.addi(arith.muli(y_i32, W_i32), x_c))
                        ref_c = ptx_ld_global_nc_f32(ref_g, ref_c_off)

                        f0 = cf(0.0)
                        if side >= 9:
                            # Rolled scf.ForOp for 9x9/11x11/13x13 keeps PTX compact and I-cache resident
                            p1_r = scf.ForOp(cx(0), cx(side), cx(1), [f0, f0, f0])
                            with ir.InsertionPoint(p1_r.body):
                                ri_v = p1_r.induction_variable
                                sw_r, swd_r, swdd_r = list(p1_r.inner_iter_args)
                                dy_i = arith.muli(arith.subi(arith.index_cast(i32, ri_v), ci(r)), ci(st))
                                ry = arith.maxsi(ci(0), arith.minsi(arith.addi(y_i32, dy_i), H_m1))
                                row_off = arith.muli(ry, W_i32)
                                dy2_i = arith.muli(dy_i, dy_i)
                                p1_c = scf.ForOp(cx(0), cx(side), cx(1), [sw_r, swd_r, swdd_r])
                                with ir.InsertionPoint(p1_c.body):
                                    ci_v = p1_c.induction_variable
                                    sw_c, swd_c, swdd_c = list(p1_c.inner_iter_args)
                                    dx_i = arith.muli(arith.subi(arith.index_cast(i32, ci_v), ci(r)), ci(st))
                                    rx = arith.maxsi(ci(0), arith.minsi(arith.addi(x_raw, dx_i), W_m1))
                                    rp = ptx_ld_global_nc_f32(ref_g, arith.extsi(i64, arith.addi(row_off, rx)))
                                    diff = arith.subf(rp, ref_c)
                                    d2 = arith.sitofp(f32, arith.addi(dy2_i, arith.muli(dx_i, dx_i)))
                                    arg = ptx_fma_f32(d2, scale_sp, arith.mulf(arith.mulf(diff, diff), scale_co))
                                    wb = ptx_ex2_approx(arg)
                                    sw_n = arith.addf(sw_c, wb)
                                    wd = arith.mulf(wb, diff)
                                    swd_n = arith.addf(swd_c, wd)
                                    swdd_n = ptx_fma_f32(wd, diff, swdd_c)
                                    scf.yield_([sw_n, swd_n, swdd_n])
                                scf.yield_(list(p1_c.results))
                            s_w, s_wd, s_wdd = list(p1_r.results)
                        else:
                            s_w = f0
                            s_wd = f0
                            s_wdd = f0
                            # Pass 1: centered moments (cancellation-free, L1-cached)
                            for ri in range(side):
                                dy = (ri - r) * st
                                ry = arith.maxsi(ci(0), arith.minsi(arith.addi(y_i32, ci(dy)), H_m1))
                                row_off = arith.muli(ry, W_i32)
                                dy2 = float(dy * dy)
                                for ci_k in range(side):
                                    dx = (ci_k - r) * st
                                    rx = arith.maxsi(ci(0), arith.minsi(arith.addi(x_raw, ci(dx)), W_m1))
                                    rp = ptx_ld_global_nc_f32(ref_g, arith.extsi(i64, arith.addi(row_off, rx)))
                                    diff = arith.subf(rp, ref_c)
                                    d2 = cf(dy2 + float(dx * dx))
                                    arg = ptx_fma_f32(d2, scale_sp, arith.mulf(arith.mulf(diff, diff), scale_co))
                                    wb = ptx_ex2_approx(arg)
                                    s_w = arith.addf(s_w, wb)
                                    wd = arith.mulf(wb, diff)
                                    s_wd = arith.addf(s_wd, wd)
                                    s_wdd = ptx_fma_f32(wd, diff, s_wdd)

                        inv_w = ptx_rcp_nr1(ptx_max_f32(s_w, cf(1e-8)))
                        mu_d = arith.mulf(s_wd, inv_w)
                        var_r = ptx_max_f32(ptx_fma_f32(arith.negf(mu_d), mu_d, arith.mulf(s_wdd, inv_w)), f0)
                        ok_b = arith.cmpf(arith.CmpFPredicate.OGE, var_r, cf(1e-6))
                        inv_std = arith.select(ok_b, ptx_rsqrt_approx(ptx_max_f32(var_r, cf(1e-10))), f0)
                        memref_d.store(
                            arith.select(ok_b, arith.constant(u8, 1), arith.constant(u8, 0)),
                            ok_g,
                            [ci_idx, yi_idx, col_idx],
                        )

                        # Pass 2: L1-hit recompute + direct coalesced FP16 write
                        if side >= 9:
                            p2_r = scf.ForOp(cx(0), cx(side), cx(1), [])
                            with ir.InsertionPoint(p2_r.body):
                                ri_v = p2_r.induction_variable
                                dy_i = arith.muli(arith.subi(arith.index_cast(i32, ri_v), ci(r)), ci(st))
                                ry = arith.maxsi(ci(0), arith.minsi(arith.addi(y_i32, dy_i), H_m1))
                                row_off = arith.muli(ry, W_i32)
                                dy2_i = arith.muli(dy_i, dy_i)
                                p2_c = scf.ForOp(cx(0), cx(side), cx(1), [])
                                with ir.InsertionPoint(p2_c.body):
                                    ci_v = p2_c.induction_variable
                                    dx_i = arith.muli(arith.subi(arith.index_cast(i32, ci_v), ci(r)), ci(st))
                                    rx = arith.maxsi(ci(0), arith.minsi(arith.addi(x_raw, dx_i), W_m1))
                                    rp = ptx_ld_global_nc_f32(ref_g, arith.extsi(i64, arith.addi(row_off, rx)))
                                    diff = arith.subf(rp, ref_c)
                                    d2 = arith.sitofp(f32, arith.addi(dy2_i, arith.muli(dx_i, dx_i)))
                                    arg = ptx_fma_f32(d2, scale_sp, arith.mulf(arith.mulf(diff, diff), scale_co))
                                    wb = ptx_ex2_approx(arg)
                                    wn_v = arith.mulf(wb, inv_w)
                                    wrh_v = arith.mulf(arith.mulf(wn_v, arith.subf(diff, mu_d)), inv_std)
                                    memref_d.store(arith.truncf(f16, wn_v), wn_g, [ci_idx, ri_v, ci_v, yi_idx, col_idx])
                                    memref_d.store(arith.truncf(f16, wrh_v), wrh_g, [ci_idx, ri_v, ci_v, yi_idx, col_idx])
                                    scf.yield_([])
                                scf.yield_([])
                        else:
                            for ri in range(side):
                                dy = (ri - r) * st
                                ry = arith.maxsi(ci(0), arith.minsi(arith.addi(y_i32, ci(dy)), H_m1))
                                row_off = arith.muli(ry, W_i32)
                                dy2 = float(dy * dy)
                                ri_idx = cx(ri)
                                for ci_k in range(side):
                                    dx = (ci_k - r) * st
                                    rx = arith.maxsi(ci(0), arith.minsi(arith.addi(x_raw, ci(dx)), W_m1))
                                    rp = ptx_ld_global_nc_f32(ref_g, arith.extsi(i64, arith.addi(row_off, rx)))
                                    diff = arith.subf(rp, ref_c)
                                    d2 = cf(dy2 + float(dx * dx))
                                    arg = ptx_fma_f32(d2, scale_sp, arith.mulf(arith.mulf(diff, diff), scale_co))
                                    wb = ptx_ex2_approx(arg)
                                    wn_v = arith.mulf(wb, inv_w)
                                    wrh_v = arith.mulf(arith.mulf(wn_v, arith.subf(diff, mu_d)), inv_std)
                                    ci_k_idx = cx(ci_k)
                                    memref_d.store(arith.truncf(f16, wn_v), wn_g, [ci_idx, ri_idx, ci_k_idx, yi_idx, col_idx])
                                    memref_d.store(arith.truncf(f16, wrh_v), wrh_g, [ci_idx, ri_idx, ci_k_idx, yi_idx, col_idx])
                        scf.yield_([])

                _body(ref_r, sig_r, wn_r, wrh_r, ok_r, c_ax, y_ax, bx_ax)

            wn_o, wrh_o, ok_u8 = plgpu.kernel(
                _pre_lane_kern,
                out_type=(
                    jax.ShapeDtypeStruct((2, side, side, H, W_half), jnp.float16),
                    jax.ShapeDtypeStruct((2, side, side, H, W_half), jnp.float16),
                    jax.ShapeDtypeStruct((2, H, W_half), jnp.uint8),
                ),
                grid=(2, H, grid_x),
                grid_names=("c", "y", "bx"),
                compiler_params=LANE_COMPILER_PARAMS,
            )(ref_gray_c, sig_2)
            return wn_o, wrh_o, ok_u8 != jnp.uint8(0)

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

        inv_2ss2_arr = jnp.float32(1.0) / (jnp.float32(2.0) * sig_sp_arr * sig_sp_arr)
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
    w_spatial = jnp.exp(-dist2 / (jnp.float32(2.0) * sig_sp_arr * sig_sp_arr))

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

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.mvs import cute_mvs_propagate_planes_8nb

        return cute_mvs_propagate_planes_8nb(d_rb, n_rb, rays_rb, color, d_min, d_max)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(d_rb, n_rb, rays_rb, d_min, d_max)
        and d_rb.dtype == jnp.float32
        and n_rb.dtype == jnp.float32
        and rays_rb.dtype == jnp.float32
        and W_half >= 16
    ):
        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_fma_f32,
            ptx_max_f32,
            ptx_min_f32,
        )

        if has_inline_mgpu():
            # Zero-pad, zero-stack LoweringSemantics.Lane kernel (backported from CuTe DSL: ~3.2x faster!)
            c_1 = c_i32.reshape((1,))
            dmm_2 = jnp.stack([d_min_f, d_max_f])
            grid_x = (W_half + 127) // 128

            def _prop_lane_kern(d_r, n_r, rays_r, col_r, dmm_r, pd_r, pn_r):
                y_ax = jax.lax.axis_index("y")
                bx_ax = jax.lax.axis_index("bx")

                @inline_mgpu(
                    arg_types=(
                        REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_WO, REF_WO,
                        plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT,
                    ),
                    return_type=(),
                )
                def _body(ctx, d_g, n_g, rays_g, col_g, dmm_g, pd_g, pn_g, y_fa, bx_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, v)

                    tid_i32 = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    y_i32 = extract_splat_scalar(y_fa)
                    bx_i32 = extract_splat_scalar(bx_fa)
                    col_i32 = arith.addi(arith.muli(bx_i32, ci(128)), tid_i32)

                    in_b = arith.cmpi(arith.CmpIPredicate.slt, col_i32, ci(W_half))
                    if_op = scf.IfOp(in_b, [], has_else=False)
                    with ir.InsertionPoint(if_op.then_block):
                        c_v = memref_d.load(col_g, [cx(0)])
                        opp_v = arith.subi(ci(1), c_v)
                        p = arith.andi(arith.addi(y_i32, c_v), ci(1))
                        dmin_v = memref_d.load(dmm_g, [cx(0)])
                        dmax_v = memref_d.load(dmm_g, [cx(1)])
                        neg008 = cf(-0.08)
                        H_m1 = ci(H - 1)
                        Wh_m1 = ci(W_half - 1)
                        c_idx = arith.index_cast(idx_t, c_v)
                        y_idx = arith.index_cast(idx_t, y_i32)
                        col_idx = arith.index_cast(idx_t, col_i32)
                        i0, i1, i2 = cx(0), cx(1), cx(2)

                        rc_x = memref_d.load(rays_g, [c_idx, y_idx, col_idx, i0])
                        rc_y = memref_d.load(rays_g, [c_idx, y_idx, col_idx, i1])
                        rc_z = memref_d.load(rays_g, [c_idx, y_idx, col_idx, i2])

                        for nb_i, (dy, dx) in enumerate(_MVS_RB_STAR_OFFSETS):
                            if dx == 0:
                                yc_i32 = arith.maxsi(ci(0), arith.minsi(arith.addi(y_i32, ci(dy)), H_m1))
                                sc_idx = arith.index_cast(idx_t, arith.andi(arith.addi(yc_i32, p), ci(1)))
                                sy_idx = arith.index_cast(idx_t, yc_i32)
                                scol_idx = col_idx
                            else:
                                sc_idx = arith.index_cast(idx_t, opp_v)
                                sy_idx = y_idx
                                sc_col_i32 = arith.maxsi(
                                    ci(0),
                                    arith.minsi(arith.addi(arith.addi(col_i32, ci(dx // 2)), p), Wh_m1),
                                )
                                scol_idx = arith.index_cast(idx_t, sc_col_i32)

                            d_nb = memref_d.load(d_g, [sc_idx, sy_idx, scol_idx])
                            nx = memref_d.load(n_g, [sc_idx, sy_idx, scol_idx, i0])
                            ny = memref_d.load(n_g, [sc_idx, sy_idx, scol_idx, i1])
                            nz = memref_d.load(n_g, [sc_idx, sy_idx, scol_idx, i2])
                            rx = memref_d.load(rays_g, [sc_idx, sy_idx, scol_idx, i0])
                            ry = memref_d.load(rays_g, [sc_idx, sy_idx, scol_idx, i1])
                            rz = memref_d.load(rays_g, [sc_idx, sy_idx, scol_idx, i2])

                            D_nb = arith.mulf(d_nb, ptx_fma_f32(nx, rx, ptx_fma_f32(ny, ry, arith.mulf(nz, rz))))
                            denom = ptx_fma_f32(nx, rc_x, ptx_fma_f32(ny, rc_y, arith.mulf(nz, rc_z)))
                            safe_den = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OLT, denom, neg008), denom, neg008
                            )
                            d_prop = ptx_max_f32(dmin_v, ptx_min_f32(dmax_v, arith.divf(D_nb, safe_den)))

                            nb_idx = cx(nb_i)
                            memref_d.store(d_prop, pd_g, [nb_idx, y_idx, col_idx])
                            memref_d.store(nx, pn_g, [nb_idx, y_idx, col_idx, i0])
                            memref_d.store(ny, pn_g, [nb_idx, y_idx, col_idx, i1])
                            memref_d.store(nz, pn_g, [nb_idx, y_idx, col_idx, i2])
                        scf.yield_([])

                _body(d_r, n_r, rays_r, col_r, dmm_r, pd_r, pn_r, y_ax, bx_ax)

            return plgpu.kernel(
                _prop_lane_kern,
                out_type=(
                    jax.ShapeDtypeStruct((8, H, W_half), jnp.float32),
                    jax.ShapeDtypeStruct((8, H, W_half, 3), jnp.float32),
                ),
                grid=(H, grid_x),
                grid_names=("y", "bx"),
                compiler_params=LANE_COMPILER_PARAMS,
            )(d_rb, n_rb, rays_rb, c_1, dmm_2)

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


def pack_mvs_src_quads(src_grays_c: jnp.ndarray) -> jnp.ndarray:
    """Pre-pack ``(Pool, Hs, Ws)`` FP16 source images into 8-byte aligned ``(Pool, Hs, Ws, 4)`` FP16 bilinear quads."""
    g_pad = jnp.pad(src_grays_c, ((0, 0), (0, 1), (0, 1)), mode="edge")
    return jnp.stack(
        [g_pad[:, :-1, :-1], g_pad[:, :-1, 1:], g_pad[:, 1:, :-1], g_pad[:, 1:, 1:]],
        axis=-1,
    )


def _mlir_eval_plane_pair_mvs(
    *,
    H_half: int,
    W_half: int,
    Hs: int,
    Ws: int,
    S: int,
    radius: int,
    step: int,
    k_eff: int,
    use_geom: bool,
    use_src_quads: bool,
    has_src_hws: bool,
    has_src_valid: bool,
    coop_dual: bool = False,
    d0_g,
    n0_g,
    d1_g,
    n1_g,
    rays_g,
    xs_g,
    wn_g,
    wrh_g,
    rok_g,
    refK_g,
    srcg_g,
    srcK_g,
    R_g,
    t_g,
    sidx_g,
    gpar_g,
    shw_g,
    sval_g,
    sdep_g,
    out0_g,
    out1_g,
    smem_w,
    y_fa,
    ct_fa,
):
    """Per-lane MLIR + inline PTX body fusing S-source bilateral NCC, geom consistency, and Top-K.

    Packs ``(w_norm, w_rhat)`` FP16 pairs into bank-conflict-free 32-bit SMEM (1 ``LDS.32`` per tap),
    uses single 64-bit ``ld.global.nc.v2.u32`` bilinear quad loads when ``use_src_quads=True``
    (4x fewer L1/TEX ``LDG`` instructions), and switches to a 2-thread-per-pixel ``8x8`` cooperative
    CTA when ``coop_dual=True`` (``radius >= 5``) so 11x11 (30.25 KB) and 13x13 (42.25 KB) fit
    cleanly inside 48 KB static SMEM with 100% active warps and half live register carry.
    """
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith, gpu as gpu_d, memref as memref_d, scf

    from .runtime import (
        extract_splat_scalar,
        ptx_abs_f32,
        ptx_bilinear_from_b64,
        ptx_fma_f32,
        ptx_ld_global_nc_b64_pred_ptr,
        ptx_ld_global_nc_f16_as_f32,
        ptx_ld_global_nc_f16x4_bilinear,
        ptx_ld_global_nc_f32,
        ptx_max_f32,
        ptx_min_f32,
        ptx_pack_f16x2_u32,
        ptx_plane_b64_ptr,
        ptx_rcp_nr1,
        ptx_rsqrt_approx,
        ptx_sqrt_approx,
        ptx_unpack_f16x2_as_f32,
    )

    f32 = ir.F32Type.get()
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    idx_ty = ir.IndexType.get()

    def c_f32(v: float):
        return arith.constant(f32, float(v))

    def c_i32(v: int):
        return arith.constant(i32, int(v))

    def c_idx(v: int):
        return arith.constant(idx_ty, int(v))

    side = 2 * radius + 1
    n_taps = side * side
    min_full_p = float(n_taps) - 0.5
    max_wi_i32 = max(Ws - 1, 0)
    max_hi_i32 = max(Hs - 1, 0)
    stride_src_plane = Hs * Ws

    tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
    tid = arith.index_cast(i32, tid_idx)
    yt_v = extract_splat_scalar(y_fa)
    ct_v = extract_splat_scalar(ct_fa)
    if coop_dual:
        # 2 threads/pixel on an 8x8 tile: Warps 0-1 -> hyp0, Warps 2-3 -> hyp1; share (n_taps, 64) SMEM
        h_slot_i32 = arith.shrsi(tid, c_i32(6))
        is_h0 = arith.cmpi(arith.CmpIPredicate.eq, h_slot_i32, c_i32(0))
        pix_i32 = arith.andi(tid, c_i32(63))
        smem_col_idx = arith.index_cast(idx_ty, pix_i32)
        ly_v = arith.shrsi(pix_i32, c_i32(3))
        lx_v = arith.andi(pix_i32, c_i32(7))
        y_v = arith.addi(arith.muli(yt_v, c_i32(8)), ly_v)
        col = arith.addi(arith.muli(ct_v, c_i32(8)), lx_v)
    else:
        h_slot_i32 = None
        is_h0 = None
        smem_col_idx = tid_idx
        ly_v = arith.shrsi(tid, c_i32(4))
        lx_v = arith.andi(tid, c_i32(15))
        y_v = arith.addi(arith.muli(yt_v, c_i32(8)), ly_v)
        col = arith.addi(arith.muli(ct_v, c_i32(16)), lx_v)
    in_w = arith.andi(
        arith.cmpi(arith.CmpIPredicate.slt, y_v, c_i32(H_half)),
        arith.cmpi(arith.CmpIPredicate.slt, col, c_i32(W_half)),
    )

    if coop_dual:
        # Cooperative stride-2 bilateral SMEM staging BEFORE unconditional CTA barrier (zero deadlock on border tiles)
        stage_if = scf.IfOp(in_w, [], has_else=False)
        with ir.InsertionPoint(stage_if.then_block):
            yi_st = arith.index_cast(idx_ty, y_v)
            ci_st = arith.index_cast(idx_ty, col)
            rok_st = memref_d.load(rok_g, [yi_st, ci_st])
            ref_ok_st = arith.cmpi(
                arith.CmpIPredicate.ne, rok_st, arith.constant(ir.IntegerType.get_signless(8), 0)
            )
            lw_if = scf.IfOp(ref_ok_st, [], has_else=False)
            with ir.InsertionPoint(lw_if.then_block):
                r_start = arith.index_cast(idx_ty, h_slot_i32)
                rw_lp = scf.ForOp(r_start, c_idx(side), c_idx(2), [])
                with ir.InsertionPoint(rw_lp.body):
                    ri_v = rw_lp.induction_variable
                    r_base = arith.muli(ri_v, c_idx(side))
                    cw_lp = scf.ForOp(c_idx(0), c_idx(side), c_idx(1), [])
                    with ir.InsertionPoint(cw_lp.body):
                        ci_v = cw_lp.induction_variable
                        wn_h = memref_d.load(wn_g, [ri_v, ci_v, yi_st, ci_st])
                        wrh_h = memref_d.load(wrh_g, [ri_v, ci_v, yi_st, ci_st])
                        memref_d.store(
                            ptx_pack_f16x2_u32(wn_h, wrh_h),
                            smem_w,
                            [arith.addi(r_base, ci_v), smem_col_idx],
                        )
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])
            scf.yield_([])
        gpu_d.barrier()

    top_if = scf.IfOp(in_w, [], has_else=False)
    with ir.InsertionPoint(top_if.then_block):
        yi = arith.index_cast(idx_ty, y_v)
        ci = arith.index_cast(idx_ty, col)
        i0, i1, i2 = c_idx(0), c_idx(1), c_idx(2)

        f_zero = c_f32(0.0)
        f_one = c_f32(1.0)
        f_two = c_f32(2.0)
        f_half = c_f32(0.5)
        f_eps6 = c_f32(1e-6)
        f_neg_eps6 = c_f32(-1e-6)
        f_eps4 = c_f32(1e-4)
        f_eps7 = c_f32(1e-7)
        f_eps8 = c_f32(1e-8)
        f_eps10 = c_f32(1e-10)
        f_neg008 = c_f32(-0.08)
        f_neg1 = c_f32(-1.0)
        f_neg_rad = c_f32(-float(radius))
        f_min_full_p = c_f32(min_full_p)
        f_step = c_f32(float(step))

        def is_finite_f32(val):
            diff = arith.subf(val, val)
            return arith.cmpf(arith.CmpFPredicate.OEQ, diff, f_zero)

        rx = memref_d.load(rays_g, [yi, ci, i0])
        ry = memref_d.load(rays_g, [yi, ci, i1])
        rok_u8 = memref_d.load(rok_g, [yi, ci])
        ref_ok = arith.cmpi(arith.CmpIPredicate.ne, rok_u8, arith.constant(ir.IntegerType.get_signless(8), 0))

        fx_r = memref_d.load(refK_g, [i0, i0])
        fy_r = memref_d.load(refK_g, [i1, i1])
        inv_fx_r = arith.divf(
            f_one,
            arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fx_r), f_eps6), fx_r, f_one),
        )
        inv_fy_r = arith.divf(
            f_one,
            arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fy_r), f_eps6), fy_r, f_one),
        )
        step_inv_fx_r = arith.mulf(f_step, inv_fx_r)
        step_inv_fy_r = arith.mulf(f_step, inv_fy_r)

        init_fill = (
            ptx_fma_f32(memref_d.load(gpar_g, [i0]), memref_d.load(gpar_g, [i1]), f_two)
            if use_geom
            else f_two
        )
        sentinel = ptx_max_f32(c_f32(1e6), ptx_fma_f32(init_fill, f_two, c_f32(10.0)))

        if not coop_dual:
            # Stage precomputed bilateral weights ONCE into 32-bit packed SMEM (lo=wn, hi=wrh)
            load_w_if = scf.IfOp(ref_ok, [], has_else=False)
            with ir.InsertionPoint(load_w_if.then_block):
                rw_lp = scf.ForOp(c_idx(0), c_idx(side), c_idx(1), [])
                with ir.InsertionPoint(rw_lp.body):
                    ri_v = rw_lp.induction_variable
                    r_base = arith.muli(ri_v, c_idx(side))
                    cw_lp = scf.ForOp(c_idx(0), c_idx(side), c_idx(1), [])
                    with ir.InsertionPoint(cw_lp.body):
                        ci_v = cw_lp.induction_variable
                        wn_h = memref_d.load(wn_g, [ri_v, ci_v, yi, ci])
                        wrh_h = memref_d.load(wrh_g, [ri_v, ci_v, yi, ci])
                        memref_d.store(
                            ptx_pack_f16x2_u32(wn_h, wrh_h),
                            smem_w,
                            [arith.addi(r_base, ci_v), smem_col_idx],
                        )
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        # Compute dynamic valid source count when src_valid is provided
        if has_src_valid:
            nv_loop = scf.ForOp(c_idx(0), c_idx(S), c_idx(1), [c_i32(0)])
            with ir.InsertionPoint(nv_loop.body):
                sv_u8 = memref_d.load(sval_g, [nv_loop.induction_variable])
                ok_sv = arith.cmpi(
                    arith.CmpIPredicate.ne,
                    sv_u8,
                    arith.constant(ir.IntegerType.get_signless(8), 0),
                )
                nxt_nv = arith.addi(
                    nv_loop.inner_iter_args[0],
                    arith.select(ok_sv, c_i32(1), c_i32(0)),
                )
                scf.yield_([nxt_nv])
            n_valid = nv_loop.results[0]
            k_act = arith.minsi(c_i32(k_eff), n_valid)
            has_any = arith.cmpi(arith.CmpIPredicate.sgt, k_act, c_i32(0))
            inv_k = arith.divf(f_one, arith.sitofp(f32, arith.maxsi(k_act, c_i32(1))))
        else:
            k_act = c_i32(k_eff)
            has_any = arith.constant(ir.IntegerType.get_signless(1), 1)
            inv_k = c_f32(1.0 / float(k_eff))

        # Helper for bilinear sample of FP16 source gray (64-bit quad fast path or 4-load path) / FP32 depth
        def _bilinear_sample(mem_g, base_off_i64, u, v, max_xi, max_yi, *, is_f16: bool):
            x0 = arith.maxsi(c_i32(0), arith.minsi(arith.fptosi(i32, u), max_xi))
            y0 = arith.maxsi(c_i32(0), arith.minsi(arith.fptosi(i32, v), max_yi))
            wx = arith.subf(u, arith.sitofp(f32, x0))
            wy = arith.subf(v, arith.sitofp(f32, y0))
            if is_f16 and use_src_quads:
                pix_off = arith.addi(
                    base_off_i64,
                    arith.extsi(i64, arith.addi(arith.muli(y0, c_i32(Ws)), x0)),
                )
                return ptx_ld_global_nc_f16x4_bilinear(mem_g, pix_off, wx, wy)
            x1 = arith.minsi(arith.addi(x0, c_i32(1)), max_xi)
            y1 = arith.minsi(arith.addi(y0, c_i32(1)), max_yi)
            row0 = arith.addi(base_off_i64, arith.extsi(i64, arith.muli(y0, c_i32(Ws))))
            row1 = arith.addi(base_off_i64, arith.extsi(i64, arith.muli(y1, c_i32(Ws))))
            x0_64 = arith.extsi(i64, x0)
            x1_64 = arith.extsi(i64, x1)
            ld_fn = ptx_ld_global_nc_f16_as_f32 if is_f16 else ptx_ld_global_nc_f32
            v00 = ld_fn(mem_g, arith.addi(row0, x0_64))
            v01 = ld_fn(mem_g, arith.addi(row0, x1_64))
            v10 = ld_fn(mem_g, arith.addi(row1, x0_64))
            v11 = ld_fn(mem_g, arith.addi(row1, x1_64))
            top = ptx_fma_f32(wx, arith.subf(v01, v00), v00)
            bot = ptx_fma_f32(wx, arith.subf(v11, v10), v10)
            return ptx_fma_f32(wy, arith.subf(bot, top), top)

        def _eval_geom(
            s_idx, d_g, hc_u, hc_v, hc_w, src_base64, max_x_f, max_y_f, max_xi, max_yi,
        ):
            if d_g is not None:
                depth = memref_d.load(d_g, [yi, ci])
            else:
                # Warp-uniform selection between d0_g and d1_g in coop_dual mode
                dg_if = scf.IfOp(is_h0, [f32], has_else=True)
                with ir.InsertionPoint(dg_if.then_block):
                    scf.yield_([memref_d.load(d0_g, [yi, ci])])
                with ir.InsertionPoint(dg_if.else_block):
                    scf.yield_([memref_d.load(d1_g, [yi, ci])])
                depth = dg_if.results[0]
            z_src = arith.mulf(depth, hc_w)
            hw_ok = arith.cmpf(arith.CmpFPredicate.OGT, hc_w, f_eps7)
            inv_hw = ptx_rcp_nr1(arith.select(hw_ok, hc_w, f_eps7))
            uc = arith.mulf(hc_u, inv_hw)
            vc = arith.mulf(hc_v, inv_hw)
            in_bc = arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, z_src, f_eps4),
                arith.andi(
                    arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGE, uc, f_zero),
                        arith.cmpf(arith.CmpFPredicate.OLE, uc, max_x_f),
                    ),
                    arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGE, vc, f_zero),
                        arith.cmpf(arith.CmpFPredicate.OLE, vc, max_y_f),
                    ),
                ),
            )
            geom_max_g = memref_d.load(gpar_g, [i1])
            g_if = scf.IfOp(in_bc, [f32], has_else=True)
            with ir.InsertionPoint(g_if.then_block):
                d_se = _bilinear_sample(
                    sdep_g, src_base64, uc, vc, max_xi, max_yi, is_f16=False
                )
                # Reload CTA-uniform srcK/R/t/refK and pixel xs from L1 inside g_if so ~25 regs do not stay live across the 5x5 NCC loop
                fx_raw_g = memref_d.load(srcK_g, [s_idx, i0, i0])
                fy_raw_g = memref_d.load(srcK_g, [s_idx, i1, i1])
                fx_sg = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fx_raw_g), f_eps6), fx_raw_g, f_one)
                fy_sg = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fy_raw_g), f_eps6), fy_raw_g, f_one)
                inv_fx_s = ptx_rcp_nr1(fx_sg)
                inv_fy_s = ptx_rcp_nr1(fy_sg)
                cx_s = arith.subf(memref_d.load(srcK_g, [s_idx, i0, i2]), f_half)
                cy_s = arith.subf(memref_d.load(srcK_g, [s_idx, i1, i2]), f_half)
                R00 = memref_d.load(R_g, [s_idx, i0, i0])
                R01 = memref_d.load(R_g, [s_idx, i0, i1])
                R02 = memref_d.load(R_g, [s_idx, i0, i2])
                R10 = memref_d.load(R_g, [s_idx, i1, i0])
                R11 = memref_d.load(R_g, [s_idx, i1, i1])
                R12 = memref_d.load(R_g, [s_idx, i1, i2])
                R20 = memref_d.load(R_g, [s_idx, i2, i0])
                R21 = memref_d.load(R_g, [s_idx, i2, i1])
                R22 = memref_d.load(R_g, [s_idx, i2, i2])
                t0 = memref_d.load(t_g, [s_idx, i0])
                t1 = memref_d.load(t_g, [s_idx, i1])
                t2 = memref_d.load(t_g, [s_idx, i2])
                x_sb = arith.subf(arith.mulf(arith.mulf(arith.subf(uc, cx_s), inv_fx_s), d_se), t0)
                y_sb = arith.subf(arith.mulf(arith.mulf(arith.subf(vc, cy_s), inv_fy_s), d_se), t1)
                z_sb = arith.subf(d_se, t2)
                pb_x = ptx_fma_f32(R00, x_sb, ptx_fma_f32(R10, y_sb, arith.mulf(R20, z_sb)))
                pb_y = ptx_fma_f32(R01, x_sb, ptx_fma_f32(R11, y_sb, arith.mulf(R21, z_sb)))
                pb_z = ptx_fma_f32(R02, x_sb, ptx_fma_f32(R12, y_sb, arith.mulf(R22, z_sb)))
                zb_ok = arith.cmpf(arith.CmpFPredicate.OGT, pb_z, f_eps4)
                inv_zb = ptx_rcp_nr1(arith.select(zb_ok, pb_z, f_eps4))
                fx_rg = memref_d.load(refK_g, [i0, i0])
                fy_rg = memref_d.load(refK_g, [i1, i1])
                cx_rg = arith.subf(memref_d.load(refK_g, [i0, i2]), f_half)
                cy_rg = arith.subf(memref_d.load(refK_g, [i1, i2]), f_half)
                ub = ptx_fma_f32(fx_rg, arith.mulf(pb_x, inv_zb), cx_rg)
                vb = ptx_fma_f32(fy_rg, arith.mulf(pb_y, inv_zb), cy_rg)
                du = arith.subf(ub, arith.sitofp(f32, memref_d.load(xs_g, [yi, ci])))
                dv = arith.subf(vb, arith.sitofp(f32, y_v))
                rerr = ptx_sqrt_approx(ptx_fma_f32(du, du, ptx_fma_f32(dv, dv, f_eps8)))
                g_ok = arith.andi(
                    arith.andi(is_finite_f32(d_se), arith.cmpf(arith.CmpFPredicate.OGT, d_se, f_eps4)),
                    arith.andi(zb_ok, is_finite_f32(rerr)),
                )
                scf.yield_([arith.select(g_ok, ptx_min_f32(rerr, geom_max_g), geom_max_g)])
            with ir.InsertionPoint(g_if.else_block):
                scf.yield_([geom_max_g])
            return g_if.results[0]

        def _insert_topk_reg(tk_vals, cost):
            cur = arith.select(is_finite_f32(cost), cost, sentinel)
            out_tk = []
            for tv in tk_vals:
                out_tk.append(ptx_min_f32(tv, cur))
                cur = ptx_max_f32(tv, cur)
            return out_tk

        is_sum_mode = k_eff == S
        fill_tk = sentinel if has_src_valid else init_fill
        n_c = 1 if is_sum_mode else k_eff

        def _load_hyp(dg, ng):
            d = memref_d.load(dg, [yi, ci])
            nx = memref_d.load(ng, [yi, ci, i0])
            ny = memref_d.load(ng, [yi, ci, i1])
            nz = memref_d.load(ng, [yi, ci, i2])
            ndr = ptx_fma_f32(nx, rx, ptx_fma_f32(ny, ry, nz))
            fok = arith.andi(arith.cmpf(arith.CmpFPredicate.OLT, ndr, f_neg008), ref_ok)
            D_pl = arith.mulf(d, ndr)
            d_big = arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(D_pl), f_eps6)
            inv_D = arith.divf(f_one, arith.select(d_big, D_pl, f_neg_eps6))
            inv_d = arith.divf(f_one, ptx_max_f32(d, f_eps6))
            nxD = arith.mulf(nx, inv_D)
            nyD = arith.mulf(ny, inv_D)
            return inv_d, nxD, nyD, fok

        if coop_dual:
            # Warp-uniform hypothesis load: Warps 0-1 own hyp0, Warps 2-3 own hyp1 (half live regs)
            i1_ty = ir.IntegerType.get_signless(1)
            lh_if = scf.IfOp(is_h0, [f32, f32, f32, i1_ty], has_else=True)
            with ir.InsertionPoint(lh_if.then_block):
                scf.yield_(list(_load_hyp(d0_g, n0_g)))
            with ir.InsertionPoint(lh_if.else_block):
                scf.yield_(list(_load_hyp(d1_g, n1_g)))
            inv_d_my, nxD_my, nyD_my, fok_my = list(lh_if.results)
            inv_d0 = nxD0 = nyD0 = fok0 = inv_d1 = nxD1 = nyD1 = fok1 = None
        else:
            inv_d0, nxD0, nyD0, fok0 = _load_hyp(d0_g, n0_g)
            inv_d1, nxD1, nyD1, fok1 = _load_hyp(d1_g, n1_g)
            inv_d_my = nxD_my = nyD_my = fok_my = None

        def _finalize_carry(fin_h, fok_h):
            if is_sum_mode:
                out = arith.mulf(fin_h[0], inv_k)
                res = arith.select(has_any, out, init_fill) if has_src_valid else out
            elif not has_src_valid:
                s_acc = fin_h[0]
                for idx_k in range(1, k_eff):
                    s_acc = arith.addf(s_acc, fin_h[idx_k])
                res = arith.mulf(s_acc, inv_k)
            else:
                s_acc = f_zero
                for idx_k in range(k_eff):
                    use_slot = arith.cmpi(arith.CmpIPredicate.slt, c_i32(idx_k), k_act)
                    s_acc = arith.addf(s_acc, arith.select(use_slot, fin_h[idx_k], f_zero))
                res = arith.select(has_any, arith.mulf(s_acc, inv_k), init_fill)
            if use_geom:
                return res
            return arith.select(fok_h, res, init_fill)

        def _eval_src_step(s_idx, carry_list):
            bank_idx = memref_d.load(sidx_g, [s_idx])
            src_base64 = arith.muli(
                arith.extsi(i64, bank_idx), arith.constant(i64, stride_src_plane)
            )
            plane_quad_ptr = (
                ptx_plane_b64_ptr(srcg_g, src_base64) if use_src_quads else None
            )
            if has_src_hws:
                vh_f = ptx_max_f32(memref_d.load(shw_g, [s_idx, i0]), f_one)
                vw_f = ptx_max_f32(memref_d.load(shw_g, [s_idx, i1]), f_one)
                max_y_f = ptx_min_f32(arith.subf(vh_f, f_one), c_f32(float(max_hi_i32)))
                max_x_f = ptx_min_f32(arith.subf(vw_f, f_one), c_f32(float(max_wi_i32)))
                max_yi = arith.minsi(arith.fptosi(i32, max_y_f), c_i32(max_hi_i32))
                max_xi = arith.minsi(arith.fptosi(i32, max_x_f), c_i32(max_wi_i32))
            else:
                max_y_f = c_f32(float(max_hi_i32))
                max_x_f = c_f32(float(max_wi_i32))
                max_yi = c_i32(max_hi_i32)
                max_xi = c_i32(max_wi_i32)

            R00 = memref_d.load(R_g, [s_idx, i0, i0])
            R01 = memref_d.load(R_g, [s_idx, i0, i1])
            R02 = memref_d.load(R_g, [s_idx, i0, i2])
            R10 = memref_d.load(R_g, [s_idx, i1, i0])
            R11 = memref_d.load(R_g, [s_idx, i1, i1])
            R12 = memref_d.load(R_g, [s_idx, i1, i2])
            R20 = memref_d.load(R_g, [s_idx, i2, i0])
            R21 = memref_d.load(R_g, [s_idx, i2, i1])
            R22 = memref_d.load(R_g, [s_idx, i2, i2])

            # Shared R_rel @ r_ref computed ONCE per source view (3 regs live across hyp0 & hyp1)
            bqx = ptx_fma_f32(R00, rx, ptx_fma_f32(R01, ry, R02))
            bqy = ptx_fma_f32(R10, rx, ptx_fma_f32(R11, ry, R12))
            bqz = ptx_fma_f32(R20, rx, ptx_fma_f32(R21, ry, R22))

            def _eval_hyp_in_src(d_g, inv_d, nxD, nyD, fok, carry_h):
                def _do_hyp():
                    fx_raw = memref_d.load(srcK_g, [s_idx, i0, i0])
                    fy_raw = memref_d.load(srcK_g, [s_idx, i1, i1])
                    fx_s = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fx_raw), f_eps6), fx_raw, f_one
                    )
                    fy_s = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(fy_raw), f_eps6), fy_raw, f_one
                    )
                    cx_s = arith.subf(memref_d.load(srcK_g, [s_idx, i0, i2]), f_half)
                    cy_s = arith.subf(memref_d.load(srcK_g, [s_idx, i1, i2]), f_half)
                    t0_h = memref_d.load(t_g, [s_idx, i0])
                    t1_h = memref_d.load(t_g, [s_idx, i1])
                    t2_h = memref_d.load(t_g, [s_idx, i2])

                    qcx = ptx_fma_f32(t0_h, inv_d, bqx)
                    qcy = ptx_fma_f32(t1_h, inv_d, bqy)
                    qcz = ptx_fma_f32(t2_h, inv_d, bqz)
                    # Exact IEEE mul+add preserves 0.00e+00 parity at exact image borders
                    hc_u = arith.addf(arith.mulf(fx_s, qcx), arith.mulf(cx_s, qcz))
                    hc_v = arith.addf(arith.mulf(fy_s, qcy), arith.mulf(cy_s, qcz))
                    hc_w = qcz

                    def _run_patch_ncc():
                        r00_h = memref_d.load(R_g, [s_idx, i0, i0])
                        r01_h = memref_d.load(R_g, [s_idx, i0, i1])
                        r10_h = memref_d.load(R_g, [s_idx, i1, i0])
                        r11_h = memref_d.load(R_g, [s_idx, i1, i1])
                        r20_h = memref_d.load(R_g, [s_idx, i2, i0])
                        r21_h = memref_d.load(R_g, [s_idx, i2, i1])
                        c0x = arith.addf(r00_h, arith.mulf(t0_h, nxD))
                        c0y = arith.addf(r10_h, arith.mulf(t1_h, nxD))
                        c0z = arith.addf(r20_h, arith.mulf(t2_h, nxD))
                        c1x = arith.addf(r01_h, arith.mulf(t0_h, nyD))
                        c1y = arith.addf(r11_h, arith.mulf(t1_h, nyD))
                        c1z = arith.addf(r21_h, arith.mulf(t2_h, nyD))
                        hx_u = arith.mulf(arith.addf(arith.mulf(fx_s, c0x), arith.mulf(cx_s, c0z)), step_inv_fx_r)
                        hx_v = arith.mulf(arith.addf(arith.mulf(fy_s, c0y), arith.mulf(cy_s, c0z)), step_inv_fx_r)
                        hx_w = arith.mulf(c0z, step_inv_fx_r)
                        hy_u = arith.mulf(arith.addf(arith.mulf(fx_s, c1x), arith.mulf(cx_s, c1z)), step_inv_fy_r)
                        hy_v = arith.mulf(arith.addf(arith.mulf(fy_s, c1y), arith.mulf(cy_s, c1z)), step_inv_fy_r)
                        hy_w = arith.mulf(c1z, step_inv_fy_r)

                        # Exact IEEE mul+add corner offset avoids -1.19e-7 FMA border rounding
                        ru_0 = arith.addf(arith.addf(hc_u, arith.mulf(f_neg_rad, hx_u)), arith.mulf(f_neg_rad, hy_u))
                        rv_0 = arith.addf(arith.addf(hc_v, arith.mulf(f_neg_rad, hx_v)), arith.mulf(f_neg_rad, hy_v))
                        rw_0 = arith.addf(arith.addf(hc_w, arith.mulf(f_neg_rad, hx_w)), arith.mulf(f_neg_rad, hy_w))

                        row_loop = scf.ForOp(
                            c_idx(0),
                            c_idx(side),
                            c_idx(1),
                            [f_zero, f_zero, f_zero, f_zero, ru_0, rv_0, rw_0],
                        )
                        with ir.InsertionPoint(row_loop.body):
                            r_iv = row_loop.induction_variable
                            sv, ss, sss, srs, ru, rv, rw = list(row_loop.inner_iter_args)
                            row_tap_base = arith.muli(r_iv, c_idx(side))

                            if use_src_quads and side <= 5:
                                # Backported from CuTe DSL: hoisted plane_quad_ptr + fused f16x2 unpack +
                                # 5-way decoupled MLP in photo mode (low-reg sequential in geom mode).
                                uk_c, vk_c, wk_c = ru, rv, rw
                                cv, cs, css, crs = sv, ss, sss, srs
                                if not use_geom and side == 5:
                                    taps_issued = []
                                    for c_i in range(side):
                                        w_ok = arith.cmpf(arith.CmpFPredicate.OGT, wk_c, f_eps4)
                                        inv_wk = ptx_rcp_nr1(arith.select(w_ok, wk_c, f_eps4))
                                        u = arith.mulf(uk_c, inv_wk)
                                        v = arith.mulf(vk_c, inv_wk)
                                        in_b = arith.andi(
                                            w_ok,
                                            arith.andi(
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, u, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, u, max_x_f),
                                                ),
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, v, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, v, max_y_f),
                                                ),
                                            ),
                                        )
                                        x0 = arith.fptosi(i32, u)
                                        y0 = arith.fptosi(i32, v)
                                        wx = arith.subf(u, arith.sitofp(f32, x0))
                                        wy = arith.subf(v, arith.sitofp(f32, y0))
                                        pix_off_i32 = arith.addi(arith.muli(y0, c_i32(Ws)), x0)
                                        q_b64 = ptx_ld_global_nc_b64_pred_ptr(plane_quad_ptr, pix_off_i32, in_b)
                                        taps_issued.append((c_i, in_b, q_b64, wx, wy))
                                        if c_i + 1 < side:
                                            uk_c = arith.addf(uk_c, hx_u)
                                            vk_c = arith.addf(vk_c, hx_v)
                                            wk_c = arith.addf(wk_c, hx_w)
                                    for c_i, in_b, q_b64, wx, wy in taps_issued:
                                        pw_u32 = memref_d.load(
                                            smem_w, [arith.addi(row_tap_base, c_idx(c_i)), smem_col_idx]
                                        )
                                        wn_k, wrh_k = ptx_unpack_f16x2_as_f32(pw_u32)
                                        s_val = arith.select(in_b, ptx_bilinear_from_b64(q_b64, wx, wy), f_zero)
                                        cv = arith.addf(cv, arith.select(in_b, f_one, f_zero))
                                        ws = arith.mulf(wn_k, s_val)
                                        cs = arith.addf(cs, ws)
                                        css = ptx_fma_f32(ws, s_val, css)
                                        crs = ptx_fma_f32(wrh_k, s_val, crs)
                                else:
                                    for c_i in range(side):
                                        w_ok = arith.cmpf(arith.CmpFPredicate.OGT, wk_c, f_eps4)
                                        inv_wk = ptx_rcp_nr1(arith.select(w_ok, wk_c, f_eps4))
                                        u = arith.mulf(uk_c, inv_wk)
                                        v = arith.mulf(vk_c, inv_wk)
                                        in_b = arith.andi(
                                            w_ok,
                                            arith.andi(
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, u, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, u, max_x_f),
                                                ),
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, v, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, v, max_y_f),
                                                ),
                                            ),
                                        )
                                        x0 = arith.fptosi(i32, u)
                                        y0 = arith.fptosi(i32, v)
                                        wx = arith.subf(u, arith.sitofp(f32, x0))
                                        wy = arith.subf(v, arith.sitofp(f32, y0))
                                        pix_off_i32 = arith.addi(arith.muli(y0, c_i32(Ws)), x0)
                                        q_b64 = ptx_ld_global_nc_b64_pred_ptr(plane_quad_ptr, pix_off_i32, in_b)
                                        pw_u32 = memref_d.load(
                                            smem_w, [arith.addi(row_tap_base, c_idx(c_i)), smem_col_idx]
                                        )
                                        wn_k, wrh_k = ptx_unpack_f16x2_as_f32(pw_u32)
                                        s_val = arith.select(in_b, ptx_bilinear_from_b64(q_b64, wx, wy), f_zero)
                                        cv = arith.addf(cv, arith.select(in_b, f_one, f_zero))
                                        ws = arith.mulf(wn_k, s_val)
                                        cs = arith.addf(cs, ws)
                                        css = ptx_fma_f32(ws, s_val, css)
                                        crs = ptx_fma_f32(wrh_k, s_val, crs)
                                        if c_i + 1 < side:
                                            uk_c = arith.addf(uk_c, hx_u)
                                            vk_c = arith.addf(vk_c, hx_v)
                                            wk_c = arith.addf(wk_c, hx_w)

                                scf.yield_(
                                    [
                                        cv,
                                        cs,
                                        css,
                                        crs,
                                        arith.addf(ru, hy_u),
                                        arith.addf(rv, hy_v),
                                        arith.addf(rw, hy_w),
                                    ]
                                )
                            elif use_src_quads:
                                # 4-way chunked decoupled MLP for 7x7..13x13: overlaps 4 predicated 64-bit
                                # quad loads per chunk (and decoupled tail) while keeping register pressure low.
                                mlp_w = 4
                                n_full_col = (side // mlp_w) * mlp_w
                                rem_col = side - n_full_col

                                def _emit_quad_mlp_chunk(
                                    k_taps: int,
                                    c_base_idx,
                                    uk_in,
                                    vk_in,
                                    wk_in,
                                    cv_in,
                                    cs_in,
                                    css_in,
                                    crs_in,
                                    *,
                                    advance_last: bool,
                                ):
                                    uk_c, vk_c, wk_c = uk_in, vk_in, wk_in
                                    taps_issued = []
                                    for j in range(k_taps):
                                        w_ok = arith.cmpf(arith.CmpFPredicate.OGT, wk_c, f_eps4)
                                        inv_wk = ptx_rcp_nr1(arith.select(w_ok, wk_c, f_eps4))
                                        u = arith.mulf(uk_c, inv_wk)
                                        v = arith.mulf(vk_c, inv_wk)
                                        in_b = arith.andi(
                                            w_ok,
                                            arith.andi(
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, u, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, u, max_x_f),
                                                ),
                                                arith.andi(
                                                    arith.cmpf(arith.CmpFPredicate.OGE, v, f_zero),
                                                    arith.cmpf(arith.CmpFPredicate.OLE, v, max_y_f),
                                                ),
                                            ),
                                        )
                                        x0 = arith.fptosi(i32, u)
                                        y0 = arith.fptosi(i32, v)
                                        wx = arith.subf(u, arith.sitofp(f32, x0))
                                        wy = arith.subf(v, arith.sitofp(f32, y0))
                                        pix_off_i32 = arith.addi(arith.muli(y0, c_i32(Ws)), x0)
                                        q_b64 = ptx_ld_global_nc_b64_pred_ptr(plane_quad_ptr, pix_off_i32, in_b)
                                        taps_issued.append((j, in_b, q_b64, wx, wy))
                                        if advance_last or (j + 1 < k_taps):
                                            uk_c = arith.addf(uk_c, hx_u)
                                            vk_c = arith.addf(vk_c, hx_v)
                                            wk_c = arith.addf(wk_c, hx_w)
                                    cv_c, cs_c, css_c, crs_c = cv_in, cs_in, css_in, crs_in
                                    tap_base = arith.addi(row_tap_base, c_base_idx)
                                    for j, in_b, q_b64, wx, wy in taps_issued:
                                        tap_j = tap_base if j == 0 else arith.addi(tap_base, c_idx(j))
                                        pw_u32 = memref_d.load(smem_w, [tap_j, smem_col_idx])
                                        wn_k, wrh_k = ptx_unpack_f16x2_as_f32(pw_u32)
                                        s_val = arith.select(in_b, ptx_bilinear_from_b64(q_b64, wx, wy), f_zero)
                                        cv_c = arith.addf(cv_c, arith.select(in_b, f_one, f_zero))
                                        ws = arith.mulf(wn_k, s_val)
                                        cs_c = arith.addf(cs_c, ws)
                                        css_c = ptx_fma_f32(ws, s_val, css_c)
                                        crs_c = ptx_fma_f32(wrh_k, s_val, crs_c)
                                    return cv_c, cs_c, css_c, crs_c, uk_c, vk_c, wk_c

                                col_loop = scf.ForOp(
                                    c_idx(0),
                                    c_idx(n_full_col),
                                    c_idx(mlp_w),
                                    [sv, ss, sss, srs, ru, rv, rw],
                                )
                                with ir.InsertionPoint(col_loop.body):
                                    c_iv = col_loop.induction_variable
                                    cv_i, cs_i, css_i, crs_i, uk_i, vk_i, wk_i = list(col_loop.inner_iter_args)
                                    nxt = _emit_quad_mlp_chunk(
                                        mlp_w, c_iv, uk_i, vk_i, wk_i, cv_i, cs_i, css_i, crs_i, advance_last=True
                                    )
                                    scf.yield_(list(nxt))

                                cr = list(col_loop.results)
                                if rem_col > 0:
                                    cr = list(
                                        _emit_quad_mlp_chunk(
                                            rem_col,
                                            c_idx(n_full_col),
                                            cr[4],
                                            cr[5],
                                            cr[6],
                                            cr[0],
                                            cr[1],
                                            cr[2],
                                            cr[3],
                                            advance_last=False,
                                        )
                                    )
                                scf.yield_(
                                    [
                                        cr[0],
                                        cr[1],
                                        cr[2],
                                        cr[3],
                                        arith.addf(ru, hy_u),
                                        arith.addf(rv, hy_v),
                                        arith.addf(rw, hy_w),
                                    ]
                                )
                            else:
                                col_loop = scf.ForOp(
                                    c_idx(0),
                                    c_idx(side),
                                    c_idx(1),
                                    [sv, ss, sss, srs, ru, rv, rw],
                                )
                                with ir.InsertionPoint(col_loop.body):
                                    c_iv = col_loop.induction_variable
                                    cv, cs, css, crs, uk, vk, wk = list(col_loop.inner_iter_args)

                                    w_ok = arith.cmpf(arith.CmpFPredicate.OGT, wk, f_eps4)
                                    inv_wk = ptx_rcp_nr1(arith.select(w_ok, wk, f_eps4))
                                    u = arith.mulf(uk, inv_wk)
                                    v = arith.mulf(vk, inv_wk)
                                    in_b = arith.andi(
                                        w_ok,
                                        arith.andi(
                                            arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.OGE, u, f_zero),
                                                arith.cmpf(arith.CmpFPredicate.OLE, u, max_x_f),
                                            ),
                                            arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.OGE, v, f_zero),
                                                arith.cmpf(arith.CmpFPredicate.OLE, v, max_y_f),
                                            ),
                                        ),
                                    )
                                    tap_if = scf.IfOp(in_b, [f32, f32, f32, f32], has_else=True)
                                    with ir.InsertionPoint(tap_if.then_block):
                                        s_val = _bilinear_sample(
                                            srcg_g, src_base64, u, v, max_xi, max_yi, is_f16=True
                                        )
                                        tap_idx = arith.addi(row_tap_base, c_iv)
                                        packed_w = memref_d.load(smem_w, [tap_idx, smem_col_idx])
                                        wn_k, wrh_k = ptx_unpack_f16x2_as_f32(packed_w)
                                        ws = arith.mulf(wn_k, s_val)
                                        scf.yield_(
                                            [
                                                arith.addf(cv, f_one),
                                                arith.addf(cs, ws),
                                                ptx_fma_f32(ws, s_val, css),
                                                ptx_fma_f32(wrh_k, s_val, crs),
                                            ]
                                        )
                                    with ir.InsertionPoint(tap_if.else_block):
                                        scf.yield_([cv, cs, css, crs])
                                    tr = list(tap_if.results)
                                    scf.yield_(
                                        [
                                            tr[0],
                                            tr[1],
                                            tr[2],
                                            tr[3],
                                            arith.addf(uk, hx_u),
                                            arith.addf(vk, hx_v),
                                            arith.addf(wk, hx_w),
                                        ]
                                    )

                                cr = list(col_loop.results)
                                scf.yield_(
                                    [
                                        cr[0],
                                        cr[1],
                                        cr[2],
                                        cr[3],
                                        arith.addf(ru, hy_u),
                                        arith.addf(rv, hy_v),
                                        arith.addf(rw, hy_w),
                                    ]
                                )

                        rr = list(row_loop.results)
                        var_s = ptx_max_f32(ptx_fma_f32(arith.negf(rr[1]), rr[1], rr[2]), f_zero)
                        inv_std = ptx_rsqrt_approx(ptx_max_f32(var_s, f_eps10))
                        ncc = ptx_min_f32(ptx_max_f32(arith.mulf(rr[3], inv_std), f_neg1), f_one)
                        good = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, rr[0], f_min_full_p),
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGE, var_s, f_eps6),
                                arith.andi(is_finite_f32(var_s), is_finite_f32(ncc)),
                            ),
                        )
                        return arith.select(good, arith.subf(f_one, ncc), f_two)

                    if use_geom:
                        ncc_if = scf.IfOp(fok, [f32], has_else=True)
                        with ir.InsertionPoint(ncc_if.then_block):
                            scf.yield_([_run_patch_ncc()])
                        with ir.InsertionPoint(ncc_if.else_block):
                            scf.yield_([f_two])
                        c_val = ncc_if.results[0]
                        gc = _eval_geom(
                            s_idx, d_g, hc_u, hc_v, hc_w, src_base64, max_x_f, max_y_f, max_xi, max_yi,
                        )
                        c_val = ptx_fma_f32(memref_d.load(gpar_g, [i0]), gc, c_val)
                    else:
                        c_val = _run_patch_ncc()

                    c_s = arith.select(is_finite_f32(c_val), ptx_min_f32(c_val, init_fill), init_fill)
                    if is_sum_mode:
                        return [arith.addf(carry_h[0], c_s)]
                    return _insert_topk_reg(carry_h, c_s)

                if use_geom:
                    return _do_hyp()
                h_if = scf.IfOp(fok, [f32] * n_c, has_else=True)
                with ir.InsertionPoint(h_if.then_block):
                    scf.yield_(_do_hyp())
                with ir.InsertionPoint(h_if.else_block):
                    scf.yield_(carry_h)
                return list(h_if.results)

            if coop_dual:
                return _eval_hyp_in_src(None, inv_d_my, nxD_my, nyD_my, fok_my, carry_list)
            c0_in = carry_list[:n_c]
            c1_in = carry_list[n_c:]
            next_c0 = _eval_hyp_in_src(d0_g, inv_d0, nxD0, nyD0, fok0, c0_in)
            next_c1 = _eval_hyp_in_src(d1_g, inv_d1, nxD1, nyD1, fok1, c1_in)
            return next_c0 + next_c1

        if coop_dual:
            def _run_my_sources():
                init_single = [f_zero] if is_sum_mode else [fill_tk] * k_eff
                src_loop = scf.ForOp(c_idx(0), c_idx(S), c_idx(1), init_single)
                with ir.InsertionPoint(src_loop.body):
                    s_idx = src_loop.induction_variable
                    carry_cur = list(src_loop.inner_iter_args)
                    if has_src_valid:
                        sv_u8 = memref_d.load(sval_g, [s_idx])
                        ok_sv = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            sv_u8,
                            arith.constant(ir.IntegerType.get_signless(8), 0),
                        )
                        sv_if = scf.IfOp(ok_sv, [f32] * n_c, has_else=True)
                        with ir.InsertionPoint(sv_if.then_block):
                            scf.yield_(_eval_src_step(s_idx, carry_cur))
                        with ir.InsertionPoint(sv_if.else_block):
                            scf.yield_(carry_cur)
                        scf.yield_(list(sv_if.results))
                    else:
                        scf.yield_(_eval_src_step(s_idx, carry_cur))
                return _finalize_carry(list(src_loop.results), fok_my)

            if use_geom:
                out_v = _run_my_sources()
            else:
                my_if = scf.IfOp(fok_my, [f32], has_else=True)
                with ir.InsertionPoint(my_if.then_block):
                    scf.yield_([_run_my_sources()])
                with ir.InsertionPoint(my_if.else_block):
                    scf.yield_([init_fill])
                out_v = my_if.results[0]

            # Warp-uniform store: Warps 0-1 write out0_g, Warps 2-3 write out1_g
            st_if = scf.IfOp(is_h0, [], has_else=True)
            with ir.InsertionPoint(st_if.then_block):
                memref_d.store(out_v, out0_g, [yi, ci])
                scf.yield_([])
            with ir.InsertionPoint(st_if.else_block):
                memref_d.store(out_v, out1_g, [yi, ci])
                scf.yield_([])
        else:
            def _run_both_sources():
                init_single = [f_zero] if is_sum_mode else [fill_tk] * k_eff
                src_loop = scf.ForOp(c_idx(0), c_idx(S), c_idx(1), init_single + init_single)
                with ir.InsertionPoint(src_loop.body):
                    s_idx = src_loop.induction_variable
                    carry_all = list(src_loop.inner_iter_args)
                    if has_src_valid:
                        sv_u8 = memref_d.load(sval_g, [s_idx])
                        ok_sv = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            sv_u8,
                            arith.constant(ir.IntegerType.get_signless(8), 0),
                        )
                        sv_if = scf.IfOp(ok_sv, [f32] * (2 * n_c), has_else=True)
                        with ir.InsertionPoint(sv_if.then_block):
                            scf.yield_(_eval_src_step(s_idx, carry_all))
                        with ir.InsertionPoint(sv_if.else_block):
                            scf.yield_(carry_all)
                        scf.yield_(list(sv_if.results))
                    else:
                        scf.yield_(_eval_src_step(s_idx, carry_all))

                fin_all = list(src_loop.results)
                return _finalize_carry(fin_all[:n_c], fok0), _finalize_carry(fin_all[n_c:], fok1)

            if use_geom:
                out0_v, out1_v = _run_both_sources()
            else:
                any_fok = arith.ori(fok0, fok1)
                pair_if = scf.IfOp(any_fok, [f32, f32], has_else=True)
                with ir.InsertionPoint(pair_if.then_block):
                    o0, o1 = _run_both_sources()
                    scf.yield_([o0, o1])
                with ir.InsertionPoint(pair_if.else_block):
                    scf.yield_([init_fill, init_fill])
                out0_v, out1_v = pair_if.results[0], pair_if.results[1]

            memref_d.store(out0_v, out0_g, [yi, ci])
            memref_d.store(out1_v, out1_g, [yi, ci])
        scf.yield_([])


def mosaic_mvs_eval_cost_pair(
    depth0: jnp.ndarray,
    normal0: jnp.ndarray,
    depth1: jnp.ndarray,
    normal1: jnp.ndarray,
    rays: jnp.ndarray,
    xs_act_i: jnp.ndarray,
    w_norm_c: jnp.ndarray,
    w_rhat_c: jnp.ndarray,
    ref_ok: jnp.ndarray,
    ref_K: jnp.ndarray,
    src_grays_c: jnp.ndarray,
    src_Ks: jnp.ndarray,
    R_rels: jnp.ndarray,
    t_rels: jnp.ndarray,
    src_depths: jnp.ndarray | None,
    *,
    radius: int,
    step: int,
    top_k_views: int,
    geom_weight: jnp.ndarray | float,
    geom_max_cost: jnp.ndarray | float,
    src_indices: jnp.ndarray | None = None,
    src_hws: jnp.ndarray | None = None,
    src_valid: jnp.ndarray | None = None,
    src_quads: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray] | None:
    """Fused Lane + inline PTX Mosaic GPU PatchMatch MVS pair cost evaluator (returns ``None`` if unsupported).

    Fuses all ``S`` source views, ``(2*radius+1)^2`` bilateral NCC patch warps (``radius`` 1..6),
    optional Stage-2 geometric consistency, and register-only Top-K reduction into a single
    ``LoweringSemantics.Lane`` kernel with 32-bit packed SMEM bilateral weights and 64-bit
    ``ld.global.nc.v2.u32`` bilinear quad loads. For ``radius >= 5`` (11x11 / 13x13 patches),
    automatically switches to a 2-thread-per-pixel ``8x8`` cooperative CTA so SMEM stays under
    the 48 KB static limit across ``sm_75``..``sm_120`` (30.25 KB at ``radius=5``).
    """
    backend = resolve_kernel_backend()
    if backend == "xla":
        return None
    if backend == "cute":
        from pallax.kernels.cute.mvs import cute_mvs_eval_cost_pair

        return cute_mvs_eval_cost_pair(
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
            radius=radius,
            step=step,
            top_k_views=top_k_views,
            geom_weight=geom_weight,
            geom_max_cost=geom_max_cost,
            src_indices=src_indices,
            src_hws=src_hws,
            src_valid=src_valid,
            src_quads=src_quads,
        )

    from .runtime import (
        LANE_COMPILER_PARAMS,
        REF_RO,
        REF_RW,
        REF_WO,
        has_inline_mgpu,
        inline_mgpu,
    )

    H_half, W_half = int(depth0.shape[0]), int(depth0.shape[1])
    _pool_n, Hs, Ws = int(src_grays_c.shape[0]), int(src_grays_c.shape[1]), int(src_grays_c.shape[2])
    S = int(src_Ks.shape[0])
    r = int(radius)
    st = int(step)
    side = 2 * r + 1
    k_eff = min(int(top_k_views), S)
    use_geom = src_depths is not None
    coop_dual = r >= 5

    if (
        not has_inline_mgpu()
        or _is_ad_tracing(depth0, normal0, depth1, normal1, rays, src_grays_c, src_Ks, R_rels, t_rels, src_depths, src_quads)
        or depth0.dtype != jnp.float32
        or normal0.dtype != jnp.float32
        or depth1.dtype != jnp.float32
        or normal1.dtype != jnp.float32
        or rays.dtype != jnp.float32
        or w_norm_c.dtype != jnp.float16
        or w_rhat_c.dtype != jnp.float16
        or src_grays_c.dtype != jnp.float16
        or (use_geom and src_depths.dtype != jnp.float32)
        or r < 1
        or r > 6
        or S < 1
        or k_eff < 1
        or k_eff > 8
        or H_half < 1
        or W_half < (8 if coop_dual else 16)
    ):
        return None

    ref_ok_u8 = ref_ok.astype(jnp.uint8)
    xs_i32 = xs_act_i.astype(jnp.int32)
    sidx_i32 = (
        src_indices.astype(jnp.int32)
        if src_indices is not None
        else jnp.arange(S, dtype=jnp.int32)
    )
    gpar_2 = jnp.stack(
        [
            jnp.asarray(geom_weight, dtype=jnp.float32),
            jnp.asarray(geom_max_cost, dtype=jnp.float32),
        ]
    )
    has_src_hws = src_hws is not None
    has_src_valid = src_valid is not None
    use_src_quads = (
        src_quads is not None
        and not has_src_hws
        and src_quads.dtype == jnp.float16
        and src_quads.ndim == 4
        and tuple(int(d) for d in src_quads.shape) == (_pool_n, Hs, Ws, 4)
    )
    srcg_arg = src_quads if use_src_quads else src_grays_c
    shw_arg = src_hws.astype(jnp.float32) if has_src_hws else jnp.zeros((1, 2), dtype=jnp.float32)
    sval_arg = src_valid.astype(jnp.uint8) if has_src_valid else jnp.ones((1,), dtype=jnp.uint8)
    sdep_arg = src_depths if use_geom else jnp.zeros((1, 1, 1), dtype=jnp.float32)

    tile_x = 8 if coop_dual else 16
    smem_cols = 64 if coop_dual else 128
    n_yt = (H_half + 7) // 8
    n_ct = (W_half + tile_x - 1) // tile_x
    smem_rows = side * side

    def eval_pair_kern(
        d0_r, n0_r, d1_r, n1_r, rays_r, xs_r, wn_r, wrh_r, rok_r, refK_r,
        srcg_r, srcK_r, R_r, t_r, sidx_r, gpar_r, shw_r, sval_r, sdep_r,
        out0_r, out1_r, smem_w_r,
    ):
        y_raw = jax.lax.axis_index("y")
        ct_raw = jax.lax.axis_index("ct")
        if hasattr(plgpu, "planar_snake") and n_yt >= 8 and n_ct >= 8:
            lin = y_raw * jnp.int32(n_ct) + ct_raw
            y, ct = plgpu.planar_snake(lin, (n_yt, n_ct), minor_dim=1, tile_width=8)
        else:
            y, ct = y_raw, ct_raw

        @inline_mgpu(
            arg_types=(
                REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO,
                REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO,
                REF_WO, REF_WO, REF_RW,
                plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _body(
            ctx,
            d0_g, n0_g, d1_g, n1_g, rays_g, xs_g, wn_g, wrh_g, rok_g, refK_g,
            srcg_g, srcK_g, R_g, t_g, sidx_g, gpar_g, shw_g, sval_g, sdep_g,
            out0_g, out1_g, smem_w, y_fa, ct_fa,
        ):
            del ctx
            _mlir_eval_plane_pair_mvs(
                H_half=H_half,
                W_half=W_half,
                Hs=Hs,
                Ws=Ws,
                S=S,
                radius=r,
                step=st,
                k_eff=k_eff,
                use_geom=use_geom,
                use_src_quads=use_src_quads,
                has_src_hws=has_src_hws,
                has_src_valid=has_src_valid,
                coop_dual=coop_dual,
                d0_g=d0_g,
                n0_g=n0_g,
                d1_g=d1_g,
                n1_g=n1_g,
                rays_g=rays_g,
                xs_g=xs_g,
                wn_g=wn_g,
                wrh_g=wrh_g,
                rok_g=rok_g,
                refK_g=refK_g,
                srcg_g=srcg_g,
                srcK_g=srcK_g,
                R_g=R_g,
                t_g=t_g,
                sidx_g=sidx_g,
                gpar_g=gpar_g,
                shw_g=shw_g,
                sval_g=sval_g,
                sdep_g=sdep_g,
                out0_g=out0_g,
                out1_g=out1_g,
                smem_w=smem_w,
                y_fa=y_fa,
                ct_fa=ct_fa,
            )

        _body(
            d0_r, n0_r, d1_r, n1_r, rays_r, xs_r, wn_r, wrh_r, rok_r, refK_r,
            srcg_r, srcK_r, R_r, t_r, sidx_r, gpar_r, shw_r, sval_r, sdep_r,
            out0_r, out1_r, smem_w_r, y, ct,
        )

    return plgpu.kernel(
        eval_pair_kern,
        out_type=(
            jax.ShapeDtypeStruct((H_half, W_half), jnp.float32),
            jax.ShapeDtypeStruct((H_half, W_half), jnp.float32),
        ),
        scratch_types=(plgpu.SMEM((smem_rows, smem_cols), jnp.int32),),
        grid=(n_yt, n_ct),
        grid_names=("y", "ct"),
        compiler_params=LANE_COMPILER_PARAMS,
    )(
        depth0, normal0, depth1, normal1, rays, xs_i32, w_norm_c, w_rhat_c, ref_ok_u8, ref_K,
        srcg_arg, src_Ks, R_rels, t_rels, sidx_i32, gpar_2, shw_arg, sval_arg, sdep_arg,
    )



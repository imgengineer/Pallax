"""Pallas Mosaic GPU kernels for two-view RANSAC, descriptor matching, PnP, and RoMa correlation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pallax.kernels.mosaic as _mk
from pallax.kernels.backend import resolve_kernel_backend
from .blackwell import (
    _homography_cofactor_inv_3x3,
    _homography_msac_tile_accum,
    _sampson_msac_tile_accum,
    mosaic_homography_msac_scores_tma,
    mosaic_match_descriptors_top2_tensorcore,
    mosaic_sampson_msac_scores_tma,
)
from .runtime import (
    _is_ad_tracing,
    _pad_last_zero_multiple,
    _pad_zero_axis0,
    _sm75_clip,
    _sm75_floor_i32,
    _tier_has_tensorcore_ops,
    get_mosaic_gpu_arch_tier,
    has_tma_mosaic_gpu,
    pl,
    plgpu,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _StripMatchState:
    """Registered JAX PyTree carry for strip-tiled descriptor matching."""

    nn12: jax.Array
    t1: jax.Array
    t2: jax.Array
    cv: jax.Array
    ci: jax.Array


def mosaic_sampson_msac_scores(
    Fs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
) -> jnp.ndarray:
    """Fused 4-hypothesis register-blocked Mosaic GPU Sampson MSAC scoring kernel.

    Evaluates ``sum_n min(sampson_err_sq(Fs[h], x1[n], x2[n]), thresh_sq) * mask[n]``
    for all ``H`` candidate Fundamental/Essential matrices without materializing the
    ``(H, N)`` or ``(P, H, N)`` intermediate error matrix in HBM.

    Composes cleanly with ``jax.jit``, ``jax.vmap`` (named grid axis ``"hb"``),
    and ``jax.sharding``. Falls back to exact XLA on CPU, AD tracing, or ``float64`` inputs.
    """
    H = Fs.shape[0]
    N = x1.shape[0]
    mask_f = valid_mask.astype(x1.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=x1.dtype)
    max_cost = jnp.sum(mask_f) * tsq_arr

    # Scale-normalize each F by max(|F|) and flag zero/non-finite matrices (0-homogeneous in Sampson)
    f_max = jnp.max(jnp.abs(Fs), axis=(-1, -2))
    f_ok = jnp.all(jnp.isfinite(Fs), axis=(-1, -2)) & (f_max > jnp.asarray(1e-30, dtype=Fs.dtype))
    Fs_norm = jnp.where(
        f_ok[:, None, None],
        Fs / jnp.where(f_ok, f_max, jnp.asarray(1.0, dtype=Fs.dtype))[:, None, None],
        jnp.zeros_like(Fs),
    )

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.geometry import cute_sampson_msac_scores

        return cute_sampson_msac_scores(Fs, x1, x2, valid_mask, thresh_sq)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Fs, x1, x2, thresh_sq)
        and Fs.dtype == jnp.float32
        and x1.dtype == jnp.float32
        and x2.dtype == jnp.float32
        and H >= 4
        and N >= 128
    ):
        if has_tma_mosaic_gpu() and H >= 8:
            raw_tma = mosaic_sampson_msac_scores_tma(Fs_norm, x1, x2, valid_mask, tsq_arr)
            return jnp.where(f_ok & jnp.isfinite(raw_tma), raw_tma, max_cost)

        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_RW,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_fma_f32,
            ptx_ld_global_nc_f32,
            ptx_ld_global_nc_v2_f32,
            ptx_max_f32,
            ptx_rcp_nr1,
            ptx_syncthreads,
            ptx_warp_reduce_sum_f32,
        )

        if has_inline_mgpu():
            B_H = 4
            n_hb = (H + B_H - 1) // B_H
            tsq_1 = tsq_arr.reshape((1,))

            def _sampson_lane_kern(Fs_r, x1_r, x2_r, m_r, tsq_r, out_r, s_red_r):
                hb_ax = jax.lax.axis_index("hb")

                @inline_mgpu(
                    arg_types=(
                        REF_RO, REF_RO, REF_RO, REF_RO, REF_RO,
                        REF_WO, REF_RW, plgpu.Layout.WG_SPLAT,
                    ),
                    return_type=(),
                )
                def _body(ctx, Fs_g, x1_g, x2_g, m_g, tsq_g, out_g, s_red, hb_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    i64 = ir.IntegerType.get_signless(64)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, float(v))

                    tid = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    lane = arith.andi(tid, ci(31))
                    warp = arith.shrsi(tid, ci(5))
                    hb_i32 = extract_splat_scalar(hb_fa)
                    h0 = arith.muli(hb_i32, ci(B_H))
                    H_m1 = ci(H - 1)

                    c0, c1, c2 = cx(0), cx(1), cx(2)
                    tsq = memref_d.load(tsq_g, [c0])
                    eps = cf(1e-24)
                    zero = cf(0.0)

                    f_mats = []
                    for k in range(B_H):
                        hk_idx = arith.index_cast(idx_t, arith.minsi(arith.addi(h0, ci(k)), H_m1))
                        f_mats.append(
                            (
                                memref_d.load(Fs_g, [hk_idx, c0, c0]),
                                memref_d.load(Fs_g, [hk_idx, c0, c1]),
                                memref_d.load(Fs_g, [hk_idx, c0, c2]),
                                memref_d.load(Fs_g, [hk_idx, c1, c0]),
                                memref_d.load(Fs_g, [hk_idx, c1, c1]),
                                memref_d.load(Fs_g, [hk_idx, c1, c2]),
                                memref_d.load(Fs_g, [hk_idx, c2, c0]),
                                memref_d.load(Fs_g, [hk_idx, c2, c1]),
                                memref_d.load(Fs_g, [hk_idx, c2, c2]),
                            )
                        )

                    c1_64 = arith.constant(i64, 1)
                    lp = scf.ForOp(arith.index_cast(idx_t, tid), cx(N), cx(128), [zero] * B_H)
                    with ir.InsertionPoint(lp.body):
                        iv = lp.induction_variable
                        accs = list(lp.inner_iter_args)
                        iv_i64 = arith.extsi(i64, arith.index_cast(i32, iv))
                        off2 = arith.shli(iv_i64, c1_64)
                        px1, py1 = ptx_ld_global_nc_v2_f32(x1_g, off2)
                        px2, py2 = ptx_ld_global_nc_v2_f32(x2_g, off2)
                        mv = ptx_ld_global_nc_f32(m_g, iv_i64)
                        next_accs = []
                        for k in range(B_H):
                            f00, f01, f02, f10, f11, f12, f20, f21, f22 = f_mats[k]
                            fx0 = ptx_fma_f32(f00, px1, ptx_fma_f32(f01, py1, f02))
                            fx1 = ptx_fma_f32(f10, px1, ptx_fma_f32(f11, py1, f12))
                            fx2 = ptx_fma_f32(f20, px1, ptx_fma_f32(f21, py1, f22))
                            ft0 = ptx_fma_f32(f00, px2, ptx_fma_f32(f10, py2, f20))
                            ft1 = ptx_fma_f32(f01, px2, ptx_fma_f32(f11, py2, f21))
                            num = ptx_fma_f32(px2, fx0, ptx_fma_f32(py2, fx1, fx2))
                            den = ptx_fma_f32(
                                fx0, fx0, ptx_fma_f32(fx1, fx1, ptx_fma_f32(ft0, ft0, arith.mulf(ft1, ft1)))
                            )
                            den_s = ptx_max_f32(den, eps)
                            err = arith.mulf(arith.mulf(num, num), ptx_rcp_nr1(den_s))
                            c_val = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, err, tsq), err, tsq)
                            next_accs.append(ptx_fma_f32(c_val, mv, accs[k]))
                        scf.yield_(next_accs)

                    fin_accs = list(lp.results)
                    w_sums = [ptx_warp_reduce_sum_f32(a) for a in fin_accs]
                    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0)), [], has_else=False)
                    with ir.InsertionPoint(if_l0.then_block):
                        w_idx = arith.index_cast(idx_t, warp)
                        for k in range(B_H):
                            memref_d.store(w_sums[k], s_red, [cx(k), w_idx])
                        scf.yield_([])
                    ptx_syncthreads()

                    if_fin = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, ci(B_H)), [], has_else=False)
                    with ir.InsertionPoint(if_fin.then_block):
                        h_out = arith.addi(h0, tid)
                        if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, h_out, ci(H)), [], has_else=False)
                        with ir.InsertionPoint(if_in.then_block):
                            r_idx = arith.index_cast(idx_t, tid)
                            s0 = memref_d.load(s_red, [r_idx, c0])
                            s1 = memref_d.load(s_red, [r_idx, c1])
                            s2 = memref_d.load(s_red, [r_idx, c2])
                            s3 = memref_d.load(s_red, [r_idx, cx(3)])
                            memref_d.store(
                                arith.addf(arith.addf(s0, s1), arith.addf(s2, s3)),
                                out_g,
                                [arith.index_cast(idx_t, h_out)],
                            )
                            scf.yield_([])
                        scf.yield_([])

                _body(Fs_r, x1_r, x2_r, m_r, tsq_r, out_r, s_red_r, hb_ax)

            raw_costs = plgpu.kernel(
                _sampson_lane_kern,
                out_type=jax.ShapeDtypeStruct((H,), jnp.float32),
                scratch_types=(plgpu.SMEM((B_H, 4), jnp.float32),),
                grid=(n_hb,),
                grid_names=("hb",),
                compiler_params=LANE_COMPILER_PARAMS,
            )(Fs_norm, x1, x2, mask_f, tsq_1)
            return jnp.where(f_ok & jnp.isfinite(raw_costs), raw_costs, max_cost)

        B_H = 4
        Fs_p, orig_h = _pad_zero_axis0(Fs_norm, B_H)
        x1_p, _ = _pad_zero_axis0(x1, 128)
        x2_p, _ = _pad_zero_axis0(x2, 128)
        m_p, _ = _pad_zero_axis0(mask_f, 128)

        H_p = Fs_p.shape[0]
        N_p = x1_p.shape[0]
        n_tiles = N_p // 128
        n_hb = H_p // B_H
        x1x, x1y = x1_p[:, 0], x1_p[:, 1]
        x2x, x2y = x2_p[:, 0], x2_p[:, 1]
        tsq_1 = tsq_arr.reshape((1,))

        def sampson_kern(Fs_g, x1x_g, x1y_g, x2x_g, x2y_g, m_g, tsq_g, out_g):
            hb = jax.lax.axis_index("hb")
            h0 = hb * B_H
            tsq = tsq_g[0]
            f_mats = tuple(
                (
                    Fs_g[h0 + k, 0, 0], Fs_g[h0 + k, 0, 1], Fs_g[h0 + k, 0, 2],
                    Fs_g[h0 + k, 1, 0], Fs_g[h0 + k, 1, 1], Fs_g[h0 + k, 1, 2],
                    Fs_g[h0 + k, 2, 0], Fs_g[h0 + k, 2, 1], Fs_g[h0 + k, 2, 2],
                )
                for k in range(B_H)
            )
            init_accs = tuple(jnp.zeros((128,), dtype=jnp.float32) for _ in range(B_H))

            def body(t, accs):
                sl = pl.ds(t * 128, 128)
                return _sampson_msac_tile_accum(
                    f_mats, accs, x1x_g[sl], x1y_g[sl], x2x_g[sl], x2y_g[sl], m_g[sl], tsq
                )

            final_accs = jax.lax.fori_loop(0, n_tiles, body, init_accs)
            for k in range(B_H):
                out_g[h0 + k] = jnp.sum(final_accs[k])

        costs_p = plgpu.kernel(
            sampson_kern,
            out_type=jax.ShapeDtypeStruct((H_p,), jnp.float32),
            grid=(n_hb,),
            grid_names=("hb",),
        )(Fs_p, x1x, x1y, x2x, x2y, m_p, tsq_1)
        raw_costs = costs_p[:orig_h]
        return jnp.where(f_ok & jnp.isfinite(raw_costs), raw_costs, max_cost)

    # Exact XLA fallback (CPU, AD tracing, float64, or tiny batches)
    ones = jnp.ones((N, 1), dtype=x1.dtype)
    x1h = jnp.concatenate([x1, ones], axis=-1)
    x2h = jnp.concatenate([x2, ones], axis=-1)

    def _score_one(F, ok_f):
        Fx1 = jnp.matmul(x1h, F.T, precision=jax.lax.Precision.HIGHEST)
        Ftx2 = jnp.matmul(x2h, F, precision=jax.lax.Precision.HIGHEST)
        num = jnp.sum(x2h * Fx1, axis=-1)
        den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
        err_sq = (num * num) / jnp.maximum(den, jnp.asarray(1e-24, dtype=x1.dtype))
        clipped = jnp.where(jnp.isfinite(err_sq) & (err_sq < tsq_arr), err_sq, tsq_arr)
        cost = jnp.sum(jnp.where(valid_mask, clipped, jnp.asarray(0.0, dtype=x1.dtype)))
        return jnp.where(ok_f & jnp.isfinite(cost), cost, max_cost)

    return jax.vmap(_score_one)(Fs_norm, f_ok)


def mosaic_homography_msac_scores(
    Hs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
) -> jnp.ndarray:
    """Fused 2-hypothesis register-blocked Homography symmetric transfer MSAC kernel (Mosaic/CuTe/XLA).

    Computes exact 3x3 cofactor inversion ``H^{-1}`` in registers per hypothesis and
    accumulates bidirectional ``0.5 * (err_fwd + err_bwd)`` MSAC costs with zero
    ``(H, N, 3)`` HBM allocations. Singular hypotheses (``|det(H)| <= 1e-12``) receive
    the exact maximum saturated MSAC cost matching ``symmetric_transfer_error_sq``.
    """
    H = Hs.shape[0]
    N = x1.shape[0]
    mask_f = valid_mask.astype(x1.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=x1.dtype)

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.geometry import cute_homography_msac_scores

        return cute_homography_msac_scores(Hs, x1, x2, valid_mask, thresh_sq)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Hs, x1, x2, thresh_sq)
        and Hs.dtype == jnp.float32
        and x1.dtype == jnp.float32
        and x2.dtype == jnp.float32
        and H >= 2
        and N >= 128
    ):
        if has_tma_mosaic_gpu() and H >= 4:
            return mosaic_homography_msac_scores_tma(Hs, x1, x2, valid_mask, tsq_arr)

        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_RW,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_abs_f32,
            ptx_fma_f32,
            ptx_ld_global_nc_f32,
            ptx_ld_global_nc_v2_f32,
            ptx_rcp_nr1,
            ptx_syncthreads,
            ptx_warp_reduce_sum_f32,
        )

        if has_inline_mgpu():
            B_H = 2
            n_hb = (H + B_H - 1) // B_H
            tsq_1 = tsq_arr.reshape((1,))
            max_cost_1 = jnp.sum(mask_f)[None] * jnp.minimum(tsq_1, jnp.float32(1e12))

            def _homog_lane_kern(Hs_r, x1_r, x2_r, m_r, tsq_r, maxc_r, out_r, s_red_r):
                hb_ax = jax.lax.axis_index("hb")

                @inline_mgpu(
                    arg_types=(
                        REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO,
                        REF_WO, REF_RW, plgpu.Layout.WG_SPLAT,
                    ),
                    return_type=(),
                )
                def _body(ctx, Hs_g, x1_g, x2_g, m_g, tsq_g, maxc_g, out_g, s_red, hb_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    i64 = ir.IntegerType.get_signless(64)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, float(v))

                    tid = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    lane = arith.andi(tid, ci(31))
                    warp = arith.shrsi(tid, ci(5))
                    hb_i32 = extract_splat_scalar(hb_fa)
                    h0 = arith.muli(hb_i32, ci(B_H))
                    H_m1 = ci(H - 1)

                    c0, c1, c2 = cx(0), cx(1), cx(2)
                    tsq = memref_d.load(tsq_g, [c0])
                    max_cost = memref_d.load(maxc_g, [c0])
                    zero = cf(0.0)
                    one = cf(1.0)
                    half = cf(0.5)
                    eps_w = cf(1e-9)
                    eps_det = cf(1e-12)

                    h_data = []
                    h_oks = []
                    for k in range(B_H):
                        hk_idx = arith.index_cast(idx_t, arith.minsi(arith.addi(h0, ci(k)), H_m1))
                        a00 = memref_d.load(Hs_g, [hk_idx, c0, c0])
                        a01 = memref_d.load(Hs_g, [hk_idx, c0, c1])
                        a02 = memref_d.load(Hs_g, [hk_idx, c0, c2])
                        a10 = memref_d.load(Hs_g, [hk_idx, c1, c0])
                        a11 = memref_d.load(Hs_g, [hk_idx, c1, c1])
                        a12 = memref_d.load(Hs_g, [hk_idx, c1, c2])
                        a20 = memref_d.load(Hs_g, [hk_idx, c2, c0])
                        a21 = memref_d.load(Hs_g, [hk_idx, c2, c1])
                        a22 = memref_d.load(Hs_g, [hk_idx, c2, c2])
                        cf00 = arith.subf(arith.mulf(a11, a22), arith.mulf(a12, a21))
                        cf01 = arith.subf(arith.mulf(a12, a20), arith.mulf(a10, a22))
                        cf02 = arith.subf(arith.mulf(a10, a21), arith.mulf(a11, a20))
                        cf10 = arith.subf(arith.mulf(a02, a21), arith.mulf(a01, a22))
                        cf11 = arith.subf(arith.mulf(a00, a22), arith.mulf(a02, a20))
                        cf12 = arith.subf(arith.mulf(a01, a20), arith.mulf(a00, a21))
                        cf20 = arith.subf(arith.mulf(a01, a12), arith.mulf(a02, a11))
                        cf21 = arith.subf(arith.mulf(a02, a10), arith.mulf(a00, a12))
                        cf22 = arith.subf(arith.mulf(a00, a11), arith.mulf(a01, a10))
                        det = ptx_fma_f32(a00, cf00, ptx_fma_f32(a01, cf01, arith.mulf(a02, cf02)))
                        ok = arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(det), eps_det)
                        inv_det = arith.select(ok, ptx_rcp_nr1(arith.select(ok, det, one)), zero)
                        h_data.append(
                            (
                                a00, a01, a02, a10, a11, a12, a20, a21, a22,
                                arith.mulf(cf00, inv_det), arith.mulf(cf10, inv_det), arith.mulf(cf20, inv_det),
                                arith.mulf(cf01, inv_det), arith.mulf(cf11, inv_det), arith.mulf(cf21, inv_det),
                                arith.mulf(cf02, inv_det), arith.mulf(cf12, inv_det), arith.mulf(cf22, inv_det),
                            )
                        )
                        h_oks.append(ok)

                    c1_64 = arith.constant(i64, 1)
                    lp = scf.ForOp(arith.index_cast(idx_t, tid), cx(N), cx(128), [zero] * B_H)
                    with ir.InsertionPoint(lp.body):
                        iv = lp.induction_variable
                        accs = list(lp.inner_iter_args)
                        iv_i64 = arith.extsi(i64, arith.index_cast(i32, iv))
                        off2 = arith.shli(iv_i64, c1_64)
                        px1, py1 = ptx_ld_global_nc_v2_f32(x1_g, off2)
                        px2, py2 = ptx_ld_global_nc_v2_f32(x2_g, off2)
                        mv = ptx_ld_global_nc_f32(m_g, iv_i64)
                        next_accs = []
                        for k in range(B_H):
                            (
                                a00, a01, a02, a10, a11, a12, a20, a21, a22,
                                i00, i01, i02, i10, i11, i12, i20, i21, i22,
                            ) = h_data[k]
                            w1 = ptx_fma_f32(a20, px1, ptx_fma_f32(a21, py1, a22))
                            inv_w1 = ptx_rcp_nr1(
                                arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(w1), eps_w), w1, eps_w)
                            )
                            dx1 = arith.subf(
                                arith.mulf(ptx_fma_f32(a00, px1, ptx_fma_f32(a01, py1, a02)), inv_w1), px2
                            )
                            dy1 = arith.subf(
                                arith.mulf(ptx_fma_f32(a10, px1, ptx_fma_f32(a11, py1, a12)), inv_w1), py2
                            )
                            ef = ptx_fma_f32(dx1, dx1, arith.mulf(dy1, dy1))

                            w2 = ptx_fma_f32(i20, px2, ptx_fma_f32(i21, py2, i22))
                            inv_w2 = ptx_rcp_nr1(
                                arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(w2), eps_w), w2, eps_w)
                            )
                            dx2 = arith.subf(
                                arith.mulf(ptx_fma_f32(i00, px2, ptx_fma_f32(i01, py2, i02)), inv_w2), px1
                            )
                            dy2 = arith.subf(
                                arith.mulf(ptx_fma_f32(i10, px2, ptx_fma_f32(i11, py2, i12)), inv_w2), py1
                            )
                            eb = ptx_fma_f32(dx2, dx2, arith.mulf(dy2, dy2))

                            err = arith.mulf(half, arith.addf(ef, eb))
                            c_val = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, err, tsq), err, tsq)
                            next_accs.append(ptx_fma_f32(c_val, mv, accs[k]))
                        scf.yield_(next_accs)

                    fin_accs = list(lp.results)
                    w_sums = [ptx_warp_reduce_sum_f32(a) for a in fin_accs]
                    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0)), [], has_else=False)
                    with ir.InsertionPoint(if_l0.then_block):
                        w_idx = arith.index_cast(idx_t, warp)
                        for k in range(B_H):
                            memref_d.store(w_sums[k], s_red, [cx(k), w_idx])
                        scf.yield_([])
                    ptx_syncthreads()

                    if_fin = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, ci(B_H)), [], has_else=False)
                    with ir.InsertionPoint(if_fin.then_block):
                        h_out = arith.addi(h0, tid)
                        if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, h_out, ci(H)), [], has_else=False)
                        with ir.InsertionPoint(if_in.then_block):
                            r_idx = arith.index_cast(idx_t, tid)
                            s0 = memref_d.load(s_red, [r_idx, c0])
                            s1 = memref_d.load(s_red, [r_idx, c1])
                            s2 = memref_d.load(s_red, [r_idx, c2])
                            s3 = memref_d.load(s_red, [r_idx, cx(3)])
                            tot = arith.addf(arith.addf(s0, s1), arith.addf(s2, s3))
                            ok_t = arith.select(arith.cmpi(arith.CmpIPredicate.eq, tid, ci(0)), h_oks[0], h_oks[1])
                            memref_d.store(
                                arith.select(ok_t, tot, max_cost),
                                out_g,
                                [arith.index_cast(idx_t, h_out)],
                            )
                            scf.yield_([])
                        scf.yield_([])

                _body(Hs_r, x1_r, x2_r, m_r, tsq_r, maxc_r, out_r, s_red_r, hb_ax)

            return plgpu.kernel(
                _homog_lane_kern,
                out_type=jax.ShapeDtypeStruct((H,), jnp.float32),
                scratch_types=(plgpu.SMEM((B_H, 4), jnp.float32),),
                grid=(n_hb,),
                grid_names=("hb",),
                compiler_params=LANE_COMPILER_PARAMS,
            )(Hs, x1, x2, mask_f, tsq_1, max_cost_1)

        B_H = 2
        Hs_p, orig_h = _pad_zero_axis0(Hs, B_H)
        x1_p, _ = _pad_zero_axis0(x1, 128)
        x2_p, _ = _pad_zero_axis0(x2, 128)
        m_p, _ = _pad_zero_axis0(mask_f, 128)

        H_p = Hs_p.shape[0]
        N_p = x1_p.shape[0]
        n_tiles = N_p // 128
        n_hb = H_p // B_H
        x1x, x1y = x1_p[:, 0], x1_p[:, 1]
        x2x, x2y = x2_p[:, 0], x2_p[:, 1]
        tsq_1 = tsq_arr.reshape((1,))
        max_cost_1 = jnp.sum(m_p)[None] * jnp.minimum(tsq_1, jnp.float32(1e12))

        def homography_kern(Hs_g, x1x_g, x1y_g, x2x_g, x2y_g, m_g, tsq_g, maxc_g, out_g):
            hb = jax.lax.axis_index("hb")
            h0 = hb * B_H
            tsq = tsq_g[0]
            max_cost = maxc_g[0]
            h_data = tuple(
                _homography_cofactor_inv_3x3(
                    Hs_g[h0 + k, 0, 0], Hs_g[h0 + k, 0, 1], Hs_g[h0 + k, 0, 2],
                    Hs_g[h0 + k, 1, 0], Hs_g[h0 + k, 1, 1], Hs_g[h0 + k, 1, 2],
                    Hs_g[h0 + k, 2, 0], Hs_g[h0 + k, 2, 1], Hs_g[h0 + k, 2, 2],
                )
                for k in range(B_H)
            )
            init_accs = tuple(jnp.zeros((128,), dtype=jnp.float32) for _ in range(B_H))

            def body(t, accs):
                sl = pl.ds(t * 128, 128)
                return _homography_msac_tile_accum(
                    h_data, accs, x1x_g[sl], x1y_g[sl], x2x_g[sl], x2y_g[sl], m_g[sl], tsq
                )

            final_accs = jax.lax.fori_loop(0, n_tiles, body, init_accs)
            for k in range(B_H):
                ok_k = h_data[k][-1]
                out_g[h0 + k] = jnp.where(ok_k, jnp.sum(final_accs[k]), max_cost)

        costs_p = plgpu.kernel(
            homography_kern,
            out_type=jax.ShapeDtypeStruct((H_p,), jnp.float32),
            grid=(n_hb,),
            grid_names=("hb",),
        )(Hs_p, x1x, x1y, x2x, x2y, m_p, tsq_1, max_cost_1)
        return costs_p[:orig_h]

    # Exact XLA fallback
    ones = jnp.ones((N, 1), dtype=x1.dtype)
    x1h = jnp.concatenate([x1, ones], axis=-1)
    x2h = jnp.concatenate([x2, ones], axis=-1)

    def _score_h(Hm):
        Hx1 = jnp.matmul(x1h, Hm.T, precision=jax.lax.Precision.HIGHEST)
        Hx1_xy = Hx1[:, :2] / jnp.where(jnp.abs(Hx1[:, 2:3]) > 1e-9, Hx1[:, 2:3], 1e-9)
        err_fwd = jnp.sum((Hx1_xy - x2) ** 2, axis=-1)
        det = jnp.linalg.det(Hm)
        det_ok = jnp.isfinite(det) & (jnp.abs(det) > 1e-12)
        H_safe = jnp.where(det_ok, Hm, jnp.eye(3, dtype=Hm.dtype))
        H_inv = jnp.linalg.inv(H_safe)
        Hix2 = jnp.matmul(x2h, H_inv.T, precision=jax.lax.Precision.HIGHEST)
        Hix2_xy = Hix2[:, :2] / jnp.where(jnp.abs(Hix2[:, 2:3]) > 1e-9, Hix2[:, 2:3], 1e-9)
        err_bwd = jnp.sum((Hix2_xy - x1) ** 2, axis=-1)
        err = jnp.where(det_ok, 0.5 * (err_fwd + err_bwd), 1e12)
        clipped = jnp.where(err < tsq_arr, err, tsq_arr)
        return jnp.sum(jnp.where(mask_f > 0.5, clipped, 0.0))

    return jax.vmap(_score_h)(Hs)


def _mosaic_col_argmax_val_split_lane(
    sim: jnp.ndarray,
    row_scale: jnp.ndarray,
    row_bias: jnp.ndarray,
    splits: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Split-Row multi-CTA 4-way unrolled Lane column-wise ``(argmax, max)`` over ``sim (R, C)``."""
    from .runtime import (
        LANE_COMPILER_PARAMS,
        REF_RO,
        REF_WO,
        extract_splat_scalar,
        inline_mgpu,
        ptx_fma_f32,
    )

    R, C = sim.shape
    is_f16 = sim.dtype == jnp.float16
    rows_per_s = (R + splits - 1) // splits
    grid_x = (C + 127) // 128

    def _col_lane_kern(sim_r, rs_r, rb_r, pi_r, pv_r):
        sp_ax = jax.lax.axis_index("sp")
        ct_ax = jax.lax.axis_index("ct")

        @inline_mgpu(
            arg_types=(
                REF_RO, REF_RO, REF_RO, REF_WO, REF_WO,
                plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _body(ctx, sim_g, rs_g, rb_g, pi_g, pv_g, sp_fa, ct_fa):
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
                return arith.constant(f32, float(v))

            def _load_sim(r_idx, c_idx):
                val = memref_d.load(sim_g, [r_idx, c_idx])
                return arith.extf(f32, val) if is_f16 else val

            tid = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
            sp = extract_splat_scalar(sp_fa)
            ct = extract_splat_scalar(ct_fa)
            col = arith.addi(arith.muli(ct, ci(128)), tid)

            if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, col, ci(C)), [], has_else=False)
            with ir.InsertionPoint(if_c.then_block):
                col_idx = arith.index_cast(idx_t, col)
                r_start = arith.muli(sp, ci(rows_per_s))
                r_end = arith.minsi(arith.addi(r_start, ci(rows_per_s)), ci(R))
                r_len = arith.maxsi(ci(0), arith.subi(r_end, r_start))
                n_r4 = arith.shrsi(r_len, ci(2))
                r_tail_start = arith.addi(r_start, arith.shli(n_r4, ci(2)))

                bv0 = cf(-1e9)
                bi0 = ci(0)
                lp4 = scf.ForOp(cx(0), arith.index_cast(idx_t, n_r4), cx(1), [bv0, bi0])
                with ir.InsertionPoint(lp4.body):
                    bv, bi = list(lp4.inner_iter_args)
                    r0 = arith.addi(r_start, arith.shli(arith.index_cast(i32, lp4.induction_variable), ci(2)))
                    r_is = [arith.addi(r0, ci(k)) for k in range(4)]
                    r_idxs = [arith.index_cast(idx_t, rv) for rv in r_is]
                    # Issue all 4 coalesced loads up front for maximum HBM MLP
                    svs = [_load_sim(ri, col_idx) for ri in r_idxs]
                    rss = [memref_d.load(rs_g, [ri]) for ri in r_idxs]
                    rbs = [memref_d.load(rb_g, [ri]) for ri in r_idxs]
                    for k in range(4):
                        xk = ptx_fma_f32(svs[k], rss[k], rbs[k])
                        gt = arith.cmpf(arith.CmpFPredicate.OGT, xk, bv)
                        bv = arith.select(gt, xk, bv)
                        bi = arith.select(gt, r_is[k], bi)
                    scf.yield_([bv, bi])

                bv, bi = list(lp4.results)
                lp_t = scf.ForOp(
                    arith.index_cast(idx_t, r_tail_start),
                    arith.index_cast(idx_t, r_end),
                    cx(1),
                    [bv, bi],
                )
                with ir.InsertionPoint(lp_t.body):
                    cbv, cbi = list(lp_t.inner_iter_args)
                    ri = lp_t.induction_variable
                    r_i32 = arith.index_cast(i32, ri)
                    x = ptx_fma_f32(_load_sim(ri, col_idx), memref_d.load(rs_g, [ri]), memref_d.load(rb_g, [ri]))
                    gt = arith.cmpf(arith.CmpFPredicate.OGT, x, cbv)
                    scf.yield_([arith.select(gt, x, cbv), arith.select(gt, r_i32, cbi)])

                fv, fi = list(lp_t.results)
                sp_idx = arith.index_cast(idx_t, sp)
                memref_d.store(fi, pi_g, [sp_idx, col_idx])
                memref_d.store(fv, pv_g, [sp_idx, col_idx])
                scf.yield_([])

        _body(sim_r, rs_r, rb_r, pi_r, pv_r, sp_ax, ct_ax)

    pi, pv = plgpu.kernel(
        _col_lane_kern,
        out_type=(
            jax.ShapeDtypeStruct((splits, C), jnp.int32),
            jax.ShapeDtypeStruct((splits, C), jnp.float32),
        ),
        grid=(splits, grid_x),
        grid_names=("sp", "ct"),
        compiler_params=LANE_COMPILER_PARAMS,
    )(sim, row_scale, row_bias)
    cols = jnp.arange(C, dtype=jnp.int32)
    best_sp = jnp.argmax(pv, axis=0)
    return pi[best_sp, cols], pv[best_sp, cols]


def _mosaic_col_argmax_val_split(
    sim: jnp.ndarray,
    row_scale: jnp.ndarray,
    row_bias: jnp.ndarray,
    splits: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Split-Row multi-CTA coalesced column-wise ``(argmax, max)`` over ``sim (R, C)``."""
    from .runtime import has_inline_mgpu

    if has_inline_mgpu():
        return _mosaic_col_argmax_val_split_lane(sim, row_scale, row_bias, splits=splits)

    R, C = sim.shape
    rows_per_s = R // splits
    n_c = C // 128

    def kern(sim_g, vs_g, vb_g, o_i_g, o_v_g):
        sp = jax.lax.axis_index("sp")
        ct = jax.lax.axis_index("ct")
        sl = pl.ds(ct * 128, 128)
        r_start = sp * rows_per_s
        best_v = jnp.full((128,), -1e9, dtype=jnp.float32)
        best_i = jnp.zeros((128,), dtype=jnp.int32)

        def body(r4, carry):
            bv, bi = carry
            r0 = r_start + r4 * 4
            for k in range(4):
                rk = r0 + k
                x = sim_g[rk, sl].astype(jnp.float32) * vs_g[rk] + vb_g[rk]
                gt = x > bv
                bv = jnp.where(gt, x, bv)
                bi = jnp.where(gt, jnp.broadcast_to(rk, (128,)), bi)
            return (bv, bi)

        fv, fi = jax.lax.fori_loop(0, rows_per_s // 4, body, (best_v, best_i))
        o_i_g[sp, sl] = fi
        o_v_g[sp, sl] = fv

    pi, pv = plgpu.kernel(
        kern,
        out_type=(
            jax.ShapeDtypeStruct((splits, C), jnp.int32),
            jax.ShapeDtypeStruct((splits, C), jnp.float32),
        ),
        grid=(splits, n_c),
        grid_names=("sp", "ct"),
    )(sim, row_scale, row_bias)
    cols = jnp.arange(C, dtype=jnp.int32)
    best_sp = jnp.argmax(pv, axis=0)
    return pi[best_sp, cols], pv[best_sp, cols]


def _mosaic_col_argmax_split(
    sim: jnp.ndarray,
    row_scale: jnp.ndarray,
    row_bias: jnp.ndarray,
    splits: int = 8,
) -> jnp.ndarray:
    """Split-Row multi-CTA coalesced column-wise ``argmax`` over ``sim (R, C)``."""
    idx, _val = _mosaic_col_argmax_val_split(sim, row_scale, row_bias, splits=splits)
    return idx


def _mosaic_row_top2_lane(
    sim: jnp.ndarray,
    col_scale: jnp.ndarray,
    col_bias: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-pass Lane 4-row-blocked row Top-2 with 2-way ILP and warp-butterfly reduction (zero HBM scratch)."""
    from .runtime import (
        LANE_COMPILER_PARAMS,
        REF_RO,
        REF_RW,
        REF_WO,
        extract_splat_scalar,
        inline_mgpu,
        ptx_fma_f32,
        ptx_max_f32,
        ptx_shfl_bfly_f32,
        ptx_shfl_bfly_i32,
        ptx_syncthreads,
    )

    R, C = sim.shape
    is_f16 = sim.dtype == jnp.float16
    B_R = 4
    n_rb = (R + B_R - 1) // B_R
    n_pairs = C // 256
    rem_start = n_pairs * 256

    def _row_top2_kern(sim_r, cs_r, cb_r, o_i1_r, o_v1_r, o_v2_r, s_v1_r, s_i1_r, s_v2_r):
        rb_ax = jax.lax.axis_index("rb")

        @inline_mgpu(
            arg_types=(
                REF_RO, REF_RO, REF_RO, REF_WO, REF_WO, REF_WO,
                REF_RW, REF_RW, REF_RW,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _body(ctx, sim_g, cs_g, cb_g, o_i1_g, o_v1_g, o_v2_g, s_v1, s_i1, s_v2, rb_fa):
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

            def _load_sim(r_idx, c_idx):
                val = memref_d.load(sim_g, [r_idx, c_idx])
                return arith.extf(f32, val) if is_f16 else val

            def _upd(v1, i1, v2, x, c_i32):
                gt = arith.cmpf(arith.CmpFPredicate.OGT, x, v1)
                nv2 = arith.select(gt, v1, ptx_max_f32(x, v2))
                nv1 = arith.select(gt, x, v1)
                ni1 = arith.select(gt, c_i32, i1)
                return nv1, ni1, nv2

            tid_idx = gpu.thread_id(gpu.Dimension.x)
            tid = arith.index_cast(i32, tid_idx)
            rb_v = extract_splat_scalar(rb_fa)
            r0 = arith.muli(rb_v, ci(B_R))
            R_m1 = ci(R - 1)
            r_idxs = [
                arith.index_cast(idx_t, arith.minsi(arith.addi(r0, ci(k)), R_m1))
                for k in range(B_R)
            ]

            neg_inf = cf(-1e9)
            z0 = ci(0)
            init_carry = [neg_inf, z0, neg_inf] * B_R

            if n_pairs > 0:
                lp = scf.ForOp(cx(0), cx(n_pairs), cx(1), init_carry)
                with ir.InsertionPoint(lp.body):
                    t_i32 = arith.index_cast(i32, lp.induction_variable)
                    col_a = arith.addi(arith.muli(t_i32, ci(256)), tid)
                    col_b = arith.addi(col_a, ci(128))
                    ca_idx = arith.index_cast(idx_t, col_a)
                    cb_idx = arith.index_cast(idx_t, col_b)
                    cs_a = memref_d.load(cs_g, [ca_idx])
                    cb_a = memref_d.load(cb_g, [ca_idx])
                    cs_b = memref_d.load(cs_g, [cb_idx])
                    cb_b = memref_d.load(cb_g, [cb_idx])

                    # Issue all 8 coalesced LDG loads up front to double memory-level parallelism
                    sa = [_load_sim(r_idxs[k], ca_idx) for k in range(B_R)]
                    sb = [_load_sim(r_idxs[k], cb_idx) for k in range(B_R)]

                    cur = list(lp.inner_iter_args)
                    nxt = []
                    for k in range(B_R):
                        v1, i1, v2 = cur[3 * k], cur[3 * k + 1], cur[3 * k + 2]
                        xa = ptx_fma_f32(sa[k], cs_a, cb_a)
                        v1, i1, v2 = _upd(v1, i1, v2, xa, col_a)
                        xb = ptx_fma_f32(sb[k], cs_b, cb_b)
                        v1, i1, v2 = _upd(v1, i1, v2, xb, col_b)
                        nxt.extend([v1, i1, v2])
                    scf.yield_(nxt)
                cur = list(lp.results)
            else:
                cur = init_carry

            # Handle remaining tail (< 256 cols)
            for tail_off in (0, 128):
                if rem_start + tail_off < C:
                    col_t = arith.addi(ci(rem_start + tail_off), tid)
                    in_c = arith.cmpi(arith.CmpIPredicate.slt, col_t, ci(C))
                    if_c = scf.IfOp(in_c, [f32, i32, f32] * B_R, has_else=True)
                    with ir.InsertionPoint(if_c.then_block):
                        ct_idx = arith.index_cast(idx_t, col_t)
                        cs_t = memref_d.load(cs_g, [ct_idx])
                        cb_t = memref_d.load(cb_g, [ct_idx])
                        st = [_load_sim(r_idxs[k], ct_idx) for k in range(B_R)]
                        nxt = []
                        for k in range(B_R):
                            v1, i1, v2 = cur[3 * k], cur[3 * k + 1], cur[3 * k + 2]
                            xt = ptx_fma_f32(st[k], cs_t, cb_t)
                            v1, i1, v2 = _upd(v1, i1, v2, xt, col_t)
                            nxt.extend([v1, i1, v2])
                        scf.yield_(nxt)
                    with ir.InsertionPoint(if_c.else_block):
                        scf.yield_(cur)
                    cur = list(if_c.results)

            # On-chip warp butterfly Top-2 + 4-warp SMEM reduction (192 bytes SMEM, 1 barrier)
            lane = arith.andi(tid, ci(31))
            warp_idx = arith.index_cast(idx_t, arith.shrsi(tid, ci(5)))
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0))

            for k in range(B_R):
                v1, i1, v2 = cur[3 * k], cur[3 * k + 1], cur[3 * k + 2]
                for off in (16, 8, 4, 2, 1):
                    off_c = ci(off)
                    ov1 = ptx_shfl_bfly_f32(v1, off_c)
                    oi1 = ptx_shfl_bfly_i32(i1, off_c)
                    ov2 = ptx_shfl_bfly_f32(v2, off_c)
                    gt_o = arith.cmpf(arith.CmpFPredicate.OGT, ov1, v1)
                    eq_o = arith.cmpf(arith.CmpFPredicate.OEQ, ov1, v1)
                    lt_i = arith.cmpi(arith.CmpIPredicate.slt, oi1, i1)
                    take_o = arith.ori(gt_o, arith.andi(eq_o, lt_i))
                    nv1 = arith.select(take_o, ov1, v1)
                    ni1 = arith.select(take_o, oi1, i1)
                    nv2 = arith.select(take_o, ptx_max_f32(ov2, v1), ptx_max_f32(v2, ov1))
                    v1, i1, v2 = nv1, ni1, nv2
                if_l0 = scf.IfOp(is_l0, [], has_else=False)
                with ir.InsertionPoint(if_l0.then_block):
                    k_idx = cx(k)
                    memref_d.store(v1, s_v1, [k_idx, warp_idx])
                    memref_d.store(i1, s_i1, [k_idx, warp_idx])
                    memref_d.store(v2, s_v2, [k_idx, warp_idx])
                    scf.yield_([])

            ptx_syncthreads()

            if_out = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, ci(B_R)), [], has_else=False)
            with ir.InsertionPoint(if_out.then_block):
                row_out = arith.addi(r0, tid)
                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, row_out, ci(R)), [], has_else=False)
                with ir.InsertionPoint(if_in.then_block):
                    bv1 = memref_d.load(s_v1, [tid_idx, cx(0)])
                    bi1 = memref_d.load(s_i1, [tid_idx, cx(0)])
                    bv2 = memref_d.load(s_v2, [tid_idx, cx(0)])
                    for w in (1, 2, 3):
                        w_idx = cx(w)
                        ov1 = memref_d.load(s_v1, [tid_idx, w_idx])
                        oi1 = memref_d.load(s_i1, [tid_idx, w_idx])
                        ov2 = memref_d.load(s_v2, [tid_idx, w_idx])
                        gt_o = arith.cmpf(arith.CmpFPredicate.OGT, ov1, bv1)
                        eq_o = arith.cmpf(arith.CmpFPredicate.OEQ, ov1, bv1)
                        lt_i = arith.cmpi(arith.CmpIPredicate.slt, oi1, bi1)
                        take_o = arith.ori(gt_o, arith.andi(eq_o, lt_i))
                        nbv1 = arith.select(take_o, ov1, bv1)
                        nbi1 = arith.select(take_o, oi1, bi1)
                        bv2 = arith.select(take_o, ptx_max_f32(ov2, bv1), ptx_max_f32(bv2, ov1))
                        bv1, bi1 = nbv1, nbi1
                    ro_idx = arith.index_cast(idx_t, row_out)
                    memref_d.store(bi1, o_i1_g, [ro_idx])
                    memref_d.store(bv1, o_v1_g, [ro_idx])
                    memref_d.store(bv2, o_v2_g, [ro_idx])
                    scf.yield_([])
                scf.yield_([])

        _body(sim_r, cs_r, cb_r, o_i1_r, o_v1_r, o_v2_r, s_v1_r, s_i1_r, s_v2_r, rb_ax)

    return plgpu.kernel(
        _row_top2_kern,
        out_type=(
            jax.ShapeDtypeStruct((R,), jnp.int32),
            jax.ShapeDtypeStruct((R,), jnp.float32),
            jax.ShapeDtypeStruct((R,), jnp.float32),
        ),
        scratch_types=(
            plgpu.SMEM((B_R, 4), jnp.float32),
            plgpu.SMEM((B_R, 4), jnp.int32),
            plgpu.SMEM((B_R, 4), jnp.float32),
        ),
        grid=(n_rb,),
        grid_names=("rb",),
        compiler_params=LANE_COMPILER_PARAMS,
    )(sim, col_scale, col_bias)


def _mosaic_row_top2_coalesced(
    sim: jnp.ndarray,
    col_scale: jnp.ndarray,
    col_bias: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Zero-transpose 4-row-blocked coalesced row-wise Top-2 ``(idx1, val1, val2)`` over ``sim (R, C)``."""
    from .runtime import has_inline_mgpu

    if has_inline_mgpu():
        return _mosaic_row_top2_lane(sim, col_scale, col_bias)

    R, C = sim.shape
    B_R = 4
    n_rb = R // B_R
    n_ct = C // 128

    def kern(sim_g, cs_g, cb_g, o_i1_g, o_v1_g, o_v2_g):
        rb = jax.lax.axis_index("rb")
        r0 = rb * B_R
        lanes = jnp.arange(128, dtype=jnp.int32)
        init_v1 = tuple(jnp.full((128,), -1e9, dtype=jnp.float32) for _ in range(B_R))
        init_i1 = tuple(jnp.zeros((128,), dtype=jnp.int32) for _ in range(B_R))
        init_v2 = tuple(jnp.full((128,), -1e9, dtype=jnp.float32) for _ in range(B_R))

        def body(t, carry):
            b1s, bi1s, b2s = carry
            c0 = t * 128
            sl = pl.ds(c0, 128)
            cs = cs_g[sl]
            cb = cb_g[sl]
            c_idx = jnp.broadcast_to(c0, (128,)) + lanes
            nb1, nbi1, nb2 = [], [], []
            for k in range(B_R):
                x = sim_g[r0 + k, sl].astype(jnp.float32) * cs + cb
                b1 = b1s[k]
                bi1 = bi1s[k]
                b2 = b2s[k]
                gt1 = x > b1
                b2_cand = jnp.where(x > b2, x, b2)
                nb2.append(jnp.where(gt1, b1, b2_cand))
                nb1.append(jnp.where(gt1, x, b1))
                nbi1.append(jnp.where(gt1, c_idx, bi1))
            return (tuple(nb1), tuple(nbi1), tuple(nb2))

        fb1, fbi1, fb2 = jax.lax.fori_loop(0, n_ct, body, (init_v1, init_i1, init_v2))
        sl_out = pl.ds(0, 128)
        for k in range(B_R):
            o_i1_g[r0 + k, sl_out] = fbi1[k]
            o_v1_g[r0 + k, sl_out] = fb1[k]
            o_v2_g[r0 + k, sl_out] = fb2[k]

    pi1, pv1, pv2 = plgpu.kernel(
        kern,
        out_type=(
            jax.ShapeDtypeStruct((R, 128), jnp.int32),
            jax.ShapeDtypeStruct((R, 128), jnp.float32),
            jax.ShapeDtypeStruct((R, 128), jnp.float32),
        ),
        grid=(n_rb,),
        grid_names=("rb",),
    )(sim, col_scale, col_bias)

    rows = jnp.arange(R, dtype=jnp.int32)
    best_l = jnp.argmax(pv1, axis=1)
    top1_val = pv1[rows, best_l]
    top1_idx = pi1[rows, best_l]
    l_mask = jnp.arange(128, dtype=jnp.int32)[None, :] == best_l[:, None]
    top2_val = jnp.max(jnp.where(l_mask, pv2, pv1), axis=1)
    return top1_idx, top1_val, top2_val


def mosaic_match_descriptors_top2(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    cross_check: bool = True,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
    """Single-GEMM Mosaic GPU descriptor Top-2 + mutual cross-check (zero transpose).

    Computes ``sim = desc1 @ desc2.T`` ONCE, then runs zero-transpose coalesced row Top-2
    and split-row column argmax over ``sim``. When ``use_fp16_tc=True`` with FP16 inputs on
    GPU, accumulates inside Tensor Cores in FP32 (``F16_F16_F32``) and writes ``sim`` in
    FP16 to halve HBM bandwidth (promoted back to FP32 in registers inside the Mosaic
    reduction kernels). Automatically tiles into 1024-row strips above ``8192 x 8192``.
    Returns ``(nn12, top1_sim, top2_sim, nn21_or_none)``.
    """
    prec = (
        jax.lax.DotAlgorithmPreset.F16_F16_F32
        if use_fp16_tc
        else jax.lax.Precision.HIGHEST
    )
    B1, B2 = desc1.shape[0], desc2.shape[0]
    D = desc1.shape[1]

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.geometry import cute_match_descriptors_top2

        return cute_match_descriptors_top2(
            desc1, desc2, valid1, valid2, cross_check=cross_check, use_fp16_tc=use_fp16_tc
        )

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(desc1, desc2)
        and desc1.dtype in (jnp.float16, jnp.float32)
        and desc2.dtype in (jnp.float16, jnp.float32)
        and B1 >= 256
        and B2 >= 256
        and (B1 % 128 == 0)
        and (B2 % 128 == 0)
    ):
        tier = get_mosaic_gpu_arch_tier()
        # Use TMA/WGMMA/tcgen05 fused TensorCore matching on Hopper & Blackwell; on Ampere/Ada
        # the zero-spill BM=64 Split-N plgpu.mma kernel beats cuBLAS+Lane once sim spills L2
        # (1.57x at 4096^2 / 1.79x at 8192^2 cross=False; 1.32x at 4096^2 / 1.35x at 8192^2 cross=True).
        if (
            (use_fp16_tc or (desc1.dtype == jnp.float16 and desc2.dtype == jnp.float16))
            and D >= 64
            and (D % 64 == 0)
            and _tier_has_tensorcore_ops(tier)
            and (
                tier in ("hopper", "blackwell_tcgen05", "blackwell_sm120")
                or (
                    tier == "ampere_ada"
                    and D == 128
                    and (
                        (not cross_check and B1 * B2 >= 2560 * 2560)
                        or (cross_check and B1 * B2 >= 4096 * 4096)
                    )
                )
            )
        ):
            return mosaic_match_descriptors_top2_tensorcore(
                desc1, desc2, valid1, valid2, cross_check=cross_check
            )

        v2_s = valid2.astype(jnp.float32)
        v2_b = jnp.where(valid2, jnp.float32(0.0), jnp.float32(-2.0))
        v1_s = valid1.astype(jnp.float32)
        v1_b = jnp.where(valid1, jnp.float32(0.0), jnp.float32(-2.0))
        sim_dtype = (
            jnp.float16
            if (use_fp16_tc and desc1.dtype == jnp.float16 and desc2.dtype == jnp.float16)
            else jnp.float32
        )

        # Keep full single-GEMM up to 8192x8192 (~128 MB FP16 / ~256 MB FP32, 3-5x faster
        # than XLA top_k and avoids multi-strip launch overhead); strip-tile only above 8192^2.
        if (B1 * B2 > 8192 * 8192) and (B1 >= 2048) and (B1 % 1024 == 0):
            S_row = 1024
            n_strips = B1 // S_row
            init_strip = _StripMatchState(
                nn12=jnp.zeros((B1,), dtype=jnp.int32),
                t1=jnp.full((B1,), -2.0, dtype=jnp.float32),
                t2=jnp.full((B1,), -2.0, dtype=jnp.float32),
                cv=jnp.full((B2,), -1e9, dtype=jnp.float32),
                ci=jnp.zeros((B2,), dtype=jnp.int32),
            )

            def _strip_body(s_idx, st: _StripMatchState) -> _StripMatchState:
                r0 = s_idx * S_row
                d1_s = jax.lax.dynamic_slice(desc1, (r0, 0), (S_row, D))
                sim_s = jnp.matmul(
                    d1_s, desc2.T, precision=prec, preferred_element_type=sim_dtype
                )
                r_idx, r_v1, r_v2 = _mosaic_row_top2_coalesced(sim_s, v2_s, v2_b)
                nn12_a = jax.lax.dynamic_update_slice(st.nn12, r_idx, (r0,))
                t1_a = jax.lax.dynamic_update_slice(st.t1, r_v1, (r0,))
                t2_a = jax.lax.dynamic_update_slice(st.t2, r_v2, (r0,))
                cv_a, ci_a = st.cv, st.ci
                if cross_check:
                    v1_ss = jax.lax.dynamic_slice(v1_s, (r0,), (S_row,))
                    v1_bs = jax.lax.dynamic_slice(v1_b, (r0,), (S_row,))
                    c_i_loc, c_v_loc = _mosaic_col_argmax_val_split(sim_s, v1_ss, v1_bs, splits=4)
                    better = c_v_loc > cv_a
                    cv_a = jnp.where(better, c_v_loc, cv_a)
                    ci_a = jnp.where(better, c_i_loc + r0, ci_a)
                return _StripMatchState(nn12=nn12_a, t1=t1_a, t2=t2_a, cv=cv_a, ci=ci_a)

            fin_strip = jax.lax.fori_loop(0, n_strips, _strip_body, init_strip)
            nn12, top1, top2, nn21_raw = fin_strip.nn12, fin_strip.t1, fin_strip.t2, fin_strip.ci
            nn21 = jnp.where(valid2, nn21_raw, jnp.int32(0)) if cross_check else None
        else:
            sim = jnp.matmul(
                desc1, desc2.T, precision=prec, preferred_element_type=sim_dtype
            )
            nn12, top1, top2 = _mosaic_row_top2_coalesced(sim, v2_s, v2_b)
            if cross_check:
                splits = 16 if B1 >= 2048 else (8 if B1 >= 512 else 4)
                nn21_raw = _mosaic_col_argmax_split(sim, v1_s, v1_b, splits=splits)
                nn21 = jnp.where(valid2, nn21_raw, jnp.int32(0))
            else:
                nn21 = None

        nn12 = jnp.where(valid1, nn12, jnp.int32(0))
        top1 = jnp.where(valid1, top1, jnp.float32(-2.0))
        top2 = jnp.where(valid1, top2, jnp.float32(-2.0))
        return nn12, top1, top2, nn21

    # Exact XLA fallback
    sim = jnp.matmul(desc1, desc2.T, precision=prec, preferred_element_type=jnp.float32)
    pair_valid = valid1[:, None] & valid2[None, :]
    sim_masked = jnp.where(pair_valid, sim, -2.0)
    top2_sim, top2_idx = jax.lax.top_k(sim_masked, k=2)
    nn12 = top2_idx[:, 0]
    nn21 = jnp.argmax(sim_masked, axis=0) if cross_check else None
    return nn12, top2_sim[:, 0], top2_sim[:, 1], nn21


def mosaic_pnp_msac_scores(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    valids: jnp.ndarray,
    pts3d: jnp.ndarray,
    pts2d_px: jnp.ndarray,
    valid_mask: jnp.ndarray,
    cam_unified: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
    is_brown_conrady: bool = True,
) -> jnp.ndarray:
    """Fused 2-pose register-blocked P3P PnP MSAC scoring kernel (Mosaic/CuTe/XLA).

    Evaluates Brown-Conrady projection (``SIMPLE_PINHOLE``, ``PINHOLE``, ``SIMPLE_RADIAL``,
    ``RADIAL``, ``OPENCV``, ``FULL_OPENCV``), positive depth cheirality, and truncated MSAC
    reprojection cost across all ``H`` candidate poses with zero ``(H, N, 3)`` HBM buffers.
    Automatically falls back to exact XLA ``project_cam_points`` for fisheye/FOV cameras,
    CPU backends, or ``float64`` inputs.
    """
    H = Rs.shape[0]
    N = pts3d.shape[0]
    mask_f = valid_mask.astype(pts3d.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=pts3d.dtype)
    invalid_cost = jnp.sum(mask_f) * tsq_arr + 1.0

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.geometry import cute_pnp_msac_scores

        return cute_pnp_msac_scores(
            Rs,
            ts,
            valids,
            pts3d,
            pts2d_px,
            valid_mask,
            cam_unified,
            thresh_sq,
            is_brown_conrady=is_brown_conrady,
        )

    if (
        backend == "mosaic"
        and is_brown_conrady
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Rs, ts, pts3d, pts2d_px, cam_unified, thresh_sq)
        and Rs.dtype == jnp.float32
        and pts3d.dtype == jnp.float32
        and pts2d_px.dtype == jnp.float32
        and cam_unified.dtype == jnp.float32
        and H >= 2
        and N >= 128
    ):
        # Ensure cam_unified has at least 12 Brown-Conrady slots [fx..k6]
        if cam_unified.shape[0] < 12:
            cam_12 = jnp.pad(cam_unified, (0, 12 - cam_unified.shape[0]))
        else:
            cam_12 = cam_unified[:12]

        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_RW,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_abs_f32,
            ptx_fma_f32,
            ptx_ld_global_nc_f32,
            ptx_ld_global_nc_v2_f32,
            ptx_rcp_nr1,
            ptx_syncthreads,
            ptx_warp_reduce_sum_f32,
        )

        if has_inline_mgpu():
            B_H = 2
            n_hb = (H + B_H - 1) // B_H
            tsq_1 = tsq_arr.reshape((1,))

            def _pnp_lane_kern(Rs_r, ts_r, p3_r, p2_r, m_r, cam_r, tsq_r, out_r, s_red_r):
                hb_ax = jax.lax.axis_index("hb")

                @inline_mgpu(
                    arg_types=(
                        REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO, REF_RO,
                        REF_WO, REF_RW, plgpu.Layout.WG_SPLAT,
                    ),
                    return_type=(),
                )
                def _body(ctx, Rs_g, ts_g, p3_g, p2_g, m_g, cam_g, tsq_g, out_g, s_red, hb_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    i64 = ir.IntegerType.get_signless(64)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, float(v))

                    tid = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    lane = arith.andi(tid, ci(31))
                    warp = arith.shrsi(tid, ci(5))
                    hb_i32 = extract_splat_scalar(hb_fa)
                    h0 = arith.muli(hb_i32, ci(B_H))
                    H_m1 = ci(H - 1)

                    c0, c1, c2 = cx(0), cx(1), cx(2)
                    tsq = memref_d.load(tsq_g, [c0])
                    fx = memref_d.load(cam_g, [c0])
                    fy = memref_d.load(cam_g, [c1])
                    cx_p = memref_d.load(cam_g, [c2])
                    cy_p = memref_d.load(cam_g, [cx(3)])
                    k1 = memref_d.load(cam_g, [cx(4)])
                    k2 = memref_d.load(cam_g, [cx(5)])
                    p1 = memref_d.load(cam_g, [cx(6)])
                    p2 = memref_d.load(cam_g, [cx(7)])
                    k3 = memref_d.load(cam_g, [cx(8)])
                    k4 = memref_d.load(cam_g, [cx(9)])
                    k5 = memref_d.load(cam_g, [cx(10)])
                    k6 = memref_d.load(cam_g, [cx(11)])

                    poses = []
                    for k in range(B_H):
                        hk_idx = arith.index_cast(idx_t, arith.minsi(arith.addi(h0, ci(k)), H_m1))
                        poses.append(
                            (
                                memref_d.load(Rs_g, [hk_idx, c0, c0]),
                                memref_d.load(Rs_g, [hk_idx, c0, c1]),
                                memref_d.load(Rs_g, [hk_idx, c0, c2]),
                                memref_d.load(ts_g, [hk_idx, c0]),
                                memref_d.load(Rs_g, [hk_idx, c1, c0]),
                                memref_d.load(Rs_g, [hk_idx, c1, c1]),
                                memref_d.load(Rs_g, [hk_idx, c1, c2]),
                                memref_d.load(ts_g, [hk_idx, c1]),
                                memref_d.load(Rs_g, [hk_idx, c2, c0]),
                                memref_d.load(Rs_g, [hk_idx, c2, c1]),
                                memref_d.load(Rs_g, [hk_idx, c2, c2]),
                                memref_d.load(ts_g, [hk_idx, c2]),
                            )
                        )

                    zero = cf(0.0)
                    one = cf(1.0)
                    two = cf(2.0)
                    z_eps = cf(1e-4)
                    d_eps = cf(1e-9)
                    big = cf(1e12)
                    c1_64 = arith.constant(i64, 1)
                    c3_64 = arith.constant(i64, 3)

                    lp = scf.ForOp(arith.index_cast(idx_t, tid), cx(N), cx(128), [zero] * B_H)
                    with ir.InsertionPoint(lp.body):
                        iv = lp.induction_variable
                        accs = list(lp.inner_iter_args)
                        iv_i64 = arith.extsi(i64, arith.index_cast(i32, iv))
                        off3 = arith.muli(iv_i64, c3_64)
                        px = ptx_ld_global_nc_f32(p3_g, off3)
                        py = ptx_ld_global_nc_f32(p3_g, arith.addi(off3, c1_64))
                        pz = ptx_ld_global_nc_f32(p3_g, arith.addi(off3, arith.constant(i64, 2)))
                        pu, pv = ptx_ld_global_nc_v2_f32(p2_g, arith.shli(iv_i64, c1_64))
                        mv = ptx_ld_global_nc_f32(m_g, iv_i64)
                        next_accs = []
                        for k in range(B_H):
                            r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz = poses[k]
                            cxp = ptx_fma_f32(r00, px, ptx_fma_f32(r01, py, ptx_fma_f32(r02, pz, tx)))
                            cyp = ptx_fma_f32(r10, px, ptx_fma_f32(r11, py, ptx_fma_f32(r12, pz, ty)))
                            czp = ptx_fma_f32(r20, px, ptx_fma_f32(r21, py, ptx_fma_f32(r22, pz, tz)))
                            z_ok = arith.cmpf(arith.CmpFPredicate.OGT, czp, z_eps)
                            inv_z = ptx_rcp_nr1(arith.select(z_ok, czp, one))
                            u = arith.mulf(cxp, inv_z)
                            v = arith.mulf(cyp, inv_z)
                            u2 = arith.mulf(u, u)
                            v2 = arith.mulf(v, v)
                            uv = arith.mulf(u, v)
                            r2 = arith.addf(u2, v2)
                            r4 = arith.mulf(r2, r2)
                            r6 = arith.mulf(r4, r2)
                            den = ptx_fma_f32(k6, r6, ptx_fma_f32(k5, r4, ptx_fma_f32(k4, r2, one)))
                            den_s = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, ptx_abs_f32(den), d_eps), den, d_eps
                            )
                            num = ptx_fma_f32(k3, r6, ptx_fma_f32(k2, r4, ptx_fma_f32(k1, r2, one)))
                            rad = arith.mulf(num, ptx_rcp_nr1(den_s))
                            uv2 = arith.mulf(two, uv)
                            ud = ptx_fma_f32(
                                p2, ptx_fma_f32(two, u2, r2), ptx_fma_f32(p1, uv2, arith.mulf(u, rad))
                            )
                            vd = ptx_fma_f32(
                                p2, uv2, ptx_fma_f32(p1, ptx_fma_f32(two, v2, r2), arith.mulf(v, rad))
                            )
                            du = arith.subf(ptx_fma_f32(fx, ud, cx_p), pu)
                            dv = arith.subf(ptx_fma_f32(fy, vd, cy_p), pv)
                            err_sq = arith.select(z_ok, ptx_fma_f32(du, du, arith.mulf(dv, dv)), big)
                            c_val = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, err_sq, tsq), err_sq, tsq)
                            next_accs.append(ptx_fma_f32(c_val, mv, accs[k]))
                        scf.yield_(next_accs)

                    fin_accs = list(lp.results)
                    w_sums = [ptx_warp_reduce_sum_f32(a) for a in fin_accs]
                    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0)), [], has_else=False)
                    with ir.InsertionPoint(if_l0.then_block):
                        w_idx = arith.index_cast(idx_t, warp)
                        for k in range(B_H):
                            memref_d.store(w_sums[k], s_red, [cx(k), w_idx])
                        scf.yield_([])
                    ptx_syncthreads()

                    if_fin = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, ci(B_H)), [], has_else=False)
                    with ir.InsertionPoint(if_fin.then_block):
                        h_out = arith.addi(h0, tid)
                        if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, h_out, ci(H)), [], has_else=False)
                        with ir.InsertionPoint(if_in.then_block):
                            r_idx = arith.index_cast(idx_t, tid)
                            s0 = memref_d.load(s_red, [r_idx, c0])
                            s1 = memref_d.load(s_red, [r_idx, c1])
                            s2 = memref_d.load(s_red, [r_idx, c2])
                            s3 = memref_d.load(s_red, [r_idx, cx(3)])
                            memref_d.store(
                                arith.addf(arith.addf(s0, s1), arith.addf(s2, s3)),
                                out_g,
                                [arith.index_cast(idx_t, h_out)],
                            )
                            scf.yield_([])
                        scf.yield_([])

                _body(Rs_r, ts_r, p3_r, p2_r, m_r, cam_r, tsq_r, out_r, s_red_r, hb_ax)

            raw_costs = plgpu.kernel(
                _pnp_lane_kern,
                out_type=jax.ShapeDtypeStruct((H,), jnp.float32),
                scratch_types=(plgpu.SMEM((B_H, 4), jnp.float32),),
                grid=(n_hb,),
                grid_names=("hb",),
                compiler_params=LANE_COMPILER_PARAMS,
            )(Rs, ts, pts3d, pts2d_px, mask_f, cam_12, tsq_1)
            return jnp.where(valids, raw_costs, invalid_cost)

        B_H = 2
        Rs_p, orig_h = _pad_zero_axis0(Rs, B_H)
        ts_p, _ = _pad_zero_axis0(ts, B_H)
        p3_p, _ = _pad_zero_axis0(pts3d, 128)
        p2_p, _ = _pad_zero_axis0(pts2d_px, 128)
        m_p, _ = _pad_zero_axis0(mask_f, 128)

        H_p = Rs_p.shape[0]
        N_p = p3_p.shape[0]
        n_tiles = N_p // 128
        n_hb = H_p // B_H
        X, Y, Z = p3_p[:, 0], p3_p[:, 1], p3_p[:, 2]
        U2, V2 = p2_p[:, 0], p2_p[:, 1]
        tsq_1 = tsq_arr.reshape((1,))

        def pnp_kern(Rs_g, ts_g, X_g, Y_g, Z_g, U_g, V_g, m_g, cam_g, tsq_g, out_g):
            hb = jax.lax.axis_index("hb")
            h0 = hb * B_H
            tsq = tsq_g[0]
            fx, fy, cx, cy = cam_g[0], cam_g[1], cam_g[2], cam_g[3]
            k1, k2, p1, p2 = cam_g[4], cam_g[5], cam_g[6], cam_g[7]
            k3, k4, k5, k6 = cam_g[8], cam_g[9], cam_g[10], cam_g[11]
            poses = []
            for k in range(B_H):
                hk = h0 + k
                poses.append(
                    (
                        Rs_g[hk, 0, 0], Rs_g[hk, 0, 1], Rs_g[hk, 0, 2], ts_g[hk, 0],
                        Rs_g[hk, 1, 0], Rs_g[hk, 1, 1], Rs_g[hk, 1, 2], ts_g[hk, 1],
                        Rs_g[hk, 2, 0], Rs_g[hk, 2, 1], Rs_g[hk, 2, 2], ts_g[hk, 2],
                    )
                )
            init_accs = tuple(jnp.zeros((128,), dtype=jnp.float32) for _ in range(B_H))

            def body(ti, accs):
                sl = pl.ds(ti * 128, 128)
                px, py, pz = X_g[sl], Y_g[sl], Z_g[sl]
                pu, pv = U_g[sl], V_g[sl]
                mv = m_g[sl]
                new_accs = []
                for k in range(B_H):
                    r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz = poses[k]
                    cxp = r00 * px + r01 * py + r02 * pz + tx
                    cyp = r10 * px + r11 * py + r12 * pz + ty
                    czp = r20 * px + r21 * py + r22 * pz + tz
                    z_ok = czp > 1e-4
                    inv_z = 1.0 / jnp.where(z_ok, czp, 1.0)
                    u = cxp * inv_z
                    v = cyp * inv_z
                    u2, v2, uv = u * u, v * v, u * v
                    r2 = u2 + v2
                    r4 = r2 * r2
                    r6 = r4 * r2
                    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
                    den_s = jnp.where(jnp.abs(den) > 1e-9, den, 1e-9)
                    rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / den_s
                    ud = u * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2)
                    vd = v * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv
                    du = (fx * ud + cx) - pu
                    dv = (fy * vd + cy) - pv
                    err_sq = jnp.where(z_ok, du * du + dv * dv, 1e12)
                    c = jnp.where(err_sq < tsq, err_sq, tsq) * mv
                    new_accs.append(accs[k] + c)
                return tuple(new_accs)

            final_accs = jax.lax.fori_loop(0, n_tiles, body, init_accs)
            for k in range(B_H):
                out_g[h0 + k] = jnp.sum(final_accs[k])

        raw_costs = plgpu.kernel(
            pnp_kern,
            out_type=jax.ShapeDtypeStruct((H_p,), jnp.float32),
            grid=(n_hb,),
            grid_names=("hb",),
        )(Rs_p, ts_p, X, Y, Z, U2, V2, m_p, cam_12, tsq_1)[:orig_h]
        return jnp.where(valids, raw_costs, invalid_cost)

    # Exact XLA fallback (all 12 COLMAP camera models, CPU, or float64)
    from pallax.geometry.camera import project_cam_points

    def _score_pose(R, t, ok):
        pts_cam = jnp.matmul(pts3d, R.T, precision=jax.lax.Precision.HIGHEST) + t
        proj = project_cam_points(pts_cam, cam_unified)
        err_sq = jnp.sum((proj - pts2d_px) ** 2, axis=-1)
        err_sq = jnp.where((pts_cam[:, 2] > 1e-4) & jnp.isfinite(err_sq), err_sq, 1e12)
        clipped = jnp.where(err_sq < tsq_arr, err_sq, tsq_arr)
        c = jnp.sum(jnp.where(mask_f > 0.5, clipped, 0.0))
        return jnp.where(ok, c, invalid_cost)

    return jax.vmap(_score_pose)(Rs, ts, valids)


# ---------------------------------------------------------------------------
# Phase 7C Mosaic GPU kernels: RoMa v2, SIFT ori/desc, PatchMatch MVS
# ---------------------------------------------------------------------------


def mosaic_local_correlation_nhwc(
    f0_bhwc: jnp.ndarray,
    f1_bhwc: jnp.ndarray,
    warp_bhw2: jnp.ndarray,
    local_radius: int,
    *,
    nhwc: bool = True,
    use_mosaic_kernel: Optional[bool] = None,
) -> jnp.ndarray:
    """Bilinear-linearity factorized local correlation for RoMa v2 (Mosaic/CuTe/XLA).

    Because every offset ``(2*dx/W, 2*dy/H)`` shifts pixel coordinates by an exact integer
    ``(dx, dy)``, the bilinear weights ``(w00, w01, w10, w11)`` are invariant across all
    ``K = (2r+1)^2`` offsets:
      ``corr[dy, dx] = w00*D[dy, dx] + w01*D[dy, dx+1] + w10*D[dy+1, dx] + w11*D[dy+1, dx+1]``
    where ``D[oy, ox] = <f0_scaled[b,y,x], f1[b, y0+oy, x0+ox]>`` for ``oy, ox in [-r, r+1]``.

    When ``use_mosaic_kernel=None`` (default), automatically selects the ``fori_loop``
    ``sm_75``-legal Mosaic GPU kernel for batched RoMa v2 shapes (``B*H*W >= 16384``,
    1.31x-1.53x faster than factorized XLA on T4) and factorized XLA for smaller tensors.

    Returns ``(B, H, W, K)`` when ``nhwc=True`` or ``(B, K, H, W)`` when ``nhwc=False``.
    """
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.geometry import cute_local_correlation_nhwc

        return cute_local_correlation_nhwc(
            f0_bhwc,
            f1_bhwc,
            warp_bhw2,
            local_radius,
            nhwc=nhwc,
            use_mosaic_kernel=use_mosaic_kernel,
        )

    B, H, W, C = f0_bhwc.shape
    r = int(local_radius)
    side = 2 * r + 1
    side_p1 = 2 * r + 2
    K = side * side
    inv_sqrt_c = 1.0 / math.sqrt(float(C))

    from .runtime import has_inline_mgpu as _has_inline_mgpu_corr

    min_pix_corr = 4096 if _has_inline_mgpu_corr() else 16384
    want_mosaic = (
        backend == "mosaic"
        and ((B * H * W >= min_pix_corr) if use_mosaic_kernel is None else bool(use_mosaic_kernel))
        and not _is_ad_tracing(f0_bhwc, f1_bhwc, warp_bhw2)
    )
    if (
        want_mosaic
        and _mk.has_mosaic_gpu()
        and f0_bhwc.dtype == jnp.float32
        and f1_bhwc.dtype == jnp.float32
        and warp_bhw2.dtype == jnp.float32
        and 1 <= r <= 4
        and C >= 64
    ):
        from .runtime import (
            LANE_COMPILER_PARAMS,
            REF_RO,
            REF_WO,
            extract_splat_scalar,
            has_inline_mgpu,
            inline_mgpu,
            ptx_fma_f32,
            ptx_ld_global_nc_v2_f32,
            ptx_ld_global_nc_v4_f32,
            ptx_max_f32,
            ptx_min_f32,
            ptx_warp_reduce_sum_f32,
        )

        half_w = float(W) * 0.5
        half_h = float(H) * 0.5
        px_lo = float(-r - 2)
        px_hi = float(W + r + 1)
        py_lo = float(-r - 2)
        py_hi = float(H + r + 1)

        if has_tma_mosaic_gpu() and C <= 512:
            from .blackwell import mosaic_tma_local_correlation_nhwc

            return mosaic_tma_local_correlation_nhwc(
                f0_bhwc, f1_bhwc, warp_bhw2, r, nhwc=nhwc
            )

        if has_inline_mgpu():
            # Zero-pad, zero-SMEM, warp-per-pixel Lane kernel with 128-bit vec4 loads (C % 128 == 0),
            # 4-register lane-captured row cache, and parallel coalesced warp stores!
            total_pix = B * H * W
            grid_x = (total_pix + 3) // 4
            use_v4 = (C % 128 == 0) and (C <= 512)
            preload_f0 = C <= 512
            n_v4 = C // 128
            n_chunks = (C + 31) // 32

            def _corr_lane_kern(f0_r, f1_r, w_r, out_r):
                bx_ax = jax.lax.axis_index("bx")

                @inline_mgpu(
                    arg_types=(REF_RO, REF_RO, REF_RO, REF_WO, plgpu.Layout.WG_SPLAT),
                    return_type=(),
                )
                def _body(ctx, f0_g, f1_g, w_g, out_g, bx_fa):
                    del ctx
                    from jaxlib.mlir import ir
                    from jaxlib.mlir.dialects import arith, gpu, memref as memref_d, scf

                    i32 = ir.IntegerType.get_signless(32)
                    i64 = ir.IntegerType.get_signless(64)
                    idx_t = ir.IndexType.get()
                    f32 = ir.F32Type.get()

                    def ci(v):
                        return arith.constant(i32, v)

                    def c64(v):
                        return arith.constant(i64, v)

                    def cx(v):
                        return arith.constant(idx_t, v)

                    def cf(v):
                        return arith.constant(f32, float(v))

                    tid = arith.index_cast(i32, gpu.thread_id(gpu.Dimension.x))
                    lane = arith.andi(tid, ci(31))
                    w_local = arith.shrsi(tid, ci(5))
                    bx_v = extract_splat_scalar(bx_fa)
                    pix = arith.addi(arith.muli(bx_v, ci(4)), w_local)

                    # Warp-uniform guard: all 32 lanes of a warp share the same pix
                    if_p = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, pix, ci(total_pix)), [], has_else=False)
                    with ir.InsertionPoint(if_p.then_block):
                        hw_i = ci(H * W)
                        W_i = ci(W)
                        H_i = ci(H)
                        b_i32 = arith.divsi(pix, hw_i)
                        rem = arith.subi(pix, arith.muli(b_i32, hw_i))
                        y_i32 = arith.divsi(rem, W_i)
                        x_i32 = arith.subi(rem, arith.muli(y_i32, W_i))
                        b_idx = arith.index_cast(idx_t, b_i32)
                        y_idx = arith.index_cast(idx_t, y_i32)
                        x_idx = arith.index_cast(idx_t, x_i32)

                        pix_i64 = arith.extsi(i64, pix)
                        wx, wy = ptx_ld_global_nc_v2_f32(w_g, arith.shli(pix_i64, c64(1)))
                        f1_c = cf(1.0)
                        f05_c = cf(0.5)
                        px = arith.subf(arith.mulf(arith.addf(wx, f1_c), cf(half_w)), f05_c)
                        py = arith.subf(arith.mulf(arith.addf(wy, f1_c), cf(half_h)), f05_c)
                        px_c = ptx_max_f32(cf(px_lo), ptx_min_f32(cf(px_hi), px))
                        py_c = ptx_max_f32(cf(py_lo), ptx_min_f32(cf(py_hi), py))
                        tx0 = arith.fptosi(i32, px_c)
                        x0 = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, px_c, arith.sitofp(f32, tx0)),
                            arith.subi(tx0, ci(1)),
                            tx0,
                        )
                        ty0 = arith.fptosi(i32, py_c)
                        y0 = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, py_c, arith.sitofp(f32, ty0)),
                            arith.subi(ty0, ci(1)),
                            ty0,
                        )
                        lx = arith.subf(px_c, arith.sitofp(f32, x0))
                        ly = arith.subf(py_c, arith.sitofp(f32, y0))
                        hx = arith.subf(f1_c, lx)
                        hy = arith.subf(f1_c, ly)
                        w00 = arith.mulf(hy, hx)
                        w01 = arith.mulf(hy, lx)
                        w10 = arith.mulf(ly, hx)
                        w11 = arith.mulf(ly, lx)

                        scale_c = cf(inv_sqrt_c)
                        f0_c = cf(0.0)
                        f0_regs = []
                        c_idxs = []
                        c_valids = []
                        lane4_i64 = arith.extsi(i64, arith.shli(lane, ci(2)))
                        b_h_i32 = arith.muli(b_i32, H_i)
                        C_i64 = c64(C)
                        if use_v4:
                            f0_base = arith.addi(arith.muli(pix_i64, C_i64), lane4_i64)
                            for ck in range(n_v4):
                                off = f0_base if ck == 0 else arith.addi(f0_base, c64(ck * 128))
                                v0, v1, v2, v3 = ptx_ld_global_nc_v4_f32(f0_g, off)
                                f0_regs.append(
                                    (
                                        arith.mulf(v0, scale_c),
                                        arith.mulf(v1, scale_c),
                                        arith.mulf(v2, scale_c),
                                        arith.mulf(v3, scale_c),
                                    )
                                )
                        elif preload_f0:
                            for ck in range(n_chunks):
                                c_v = arith.addi(lane, ci(ck * 32))
                                c_i = arith.index_cast(idx_t, c_v)
                                c_idxs.append(c_i)
                                if (ck + 1) * 32 <= C:
                                    c_valids.append(None)
                                    f0_regs.append(
                                        arith.mulf(memref_d.load(f0_g, [b_idx, y_idx, x_idx, c_i]), scale_c)
                                    )
                                else:
                                    ok_c = arith.cmpi(arith.CmpIPredicate.slt, c_v, ci(C))
                                    c_valids.append(ok_c)
                                    if_ck = scf.IfOp(ok_c, [f32], has_else=True)
                                    with ir.InsertionPoint(if_ck.then_block):
                                        scf.yield_(
                                            [arith.mulf(memref_d.load(f0_g, [b_idx, y_idx, x_idx, c_i]), scale_c)]
                                        )
                                    with ir.InsertionPoint(if_ck.else_block):
                                        scf.yield_([f0_c])
                                    f0_regs.append(if_ck.results[0])

                        lane_p1 = arith.addi(lane, ci(1))
                        lane_lt_side = arith.cmpi(arith.CmpIPredicate.slt, lane, ci(side))

                        def _eval_row_ab(yy_i32):
                            y_ok = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, yy_i32, ci(0)),
                                arith.cmpi(arith.CmpIPredicate.slt, yy_i32, H_i),
                            )
                            yyc_i32 = arith.maxsi(ci(0), arith.minsi(yy_i32, ci(H - 1)))
                            yyc_idx = arith.index_cast(idx_t, yyc_i32)
                            f1_y_pix = arith.muli(arith.addi(b_h_i32, yyc_i32), W_i) if use_v4 else None

                            row_a = f0_c
                            row_b = f0_c
                            for ox_i in range(side_p1):
                                xx = arith.addi(x0, ci(ox_i - r))
                                in_b = arith.andi(
                                    y_ok,
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.sge, xx, ci(0)),
                                        arith.cmpi(arith.CmpIPredicate.slt, xx, W_i),
                                    ),
                                )
                                # Warp-uniform branch: skips all f1 loads + shuffles on OOB offsets!
                                if_in = scf.IfOp(in_b, [f32], has_else=True)
                                with ir.InsertionPoint(if_in.then_block):
                                    acc = f0_c
                                    if use_v4:
                                        f1_pix_i64 = arith.extsi(i64, arith.addi(f1_y_pix, xx))
                                        f1_base = arith.addi(arith.muli(f1_pix_i64, C_i64), lane4_i64)
                                        for ck in range(n_v4):
                                            off = f1_base if ck == 0 else arith.addi(f1_base, c64(ck * 128))
                                            u0, u1, u2, u3 = ptx_ld_global_nc_v4_f32(f1_g, off)
                                            a0, a1, a2, a3 = f0_regs[ck]
                                            acc = ptx_fma_f32(
                                                a0, u0,
                                                ptx_fma_f32(
                                                    a1, u1,
                                                    ptx_fma_f32(a2, u2, ptx_fma_f32(a3, u3, acc)),
                                                ),
                                            )
                                    elif preload_f0:
                                        xxc_idx = arith.index_cast(idx_t, xx)
                                        for ck in range(n_chunks):
                                            if c_valids[ck] is None:
                                                v1 = memref_d.load(f1_g, [b_idx, yyc_idx, xxc_idx, c_idxs[ck]])
                                                acc = ptx_fma_f32(f0_regs[ck], v1, acc)
                                            else:
                                                if_c = scf.IfOp(c_valids[ck], [f32], has_else=True)
                                                with ir.InsertionPoint(if_c.then_block):
                                                    v1 = memref_d.load(f1_g, [b_idx, yyc_idx, xxc_idx, c_idxs[ck]])
                                                    scf.yield_([ptx_fma_f32(f0_regs[ck], v1, acc)])
                                                with ir.InsertionPoint(if_c.else_block):
                                                    scf.yield_([acc])
                                                acc = if_c.results[0]
                                    else:
                                        xxc_idx = arith.index_cast(idx_t, xx)
                                        c_lp = scf.ForOp(
                                            arith.index_cast(idx_t, lane), cx(C), cx(32), [f0_c]
                                        )
                                        with ir.InsertionPoint(c_lp.body):
                                            ci_v = c_lp.induction_variable
                                            v0 = arith.mulf(memref_d.load(f0_g, [b_idx, y_idx, x_idx, ci_v]), scale_c)
                                            v1 = memref_d.load(f1_g, [b_idx, yyc_idx, xxc_idx, ci_v])
                                            scf.yield_([ptx_fma_f32(v0, v1, c_lp.inner_iter_args[0])])
                                        acc = c_lp.results[0]
                                    scf.yield_([ptx_warp_reduce_sum_f32(acc)])
                                with ir.InsertionPoint(if_in.else_block):
                                    scf.yield_([f0_c])
                                dot = if_in.results[0]
                                ox_c = ci(ox_i)
                                if ox_i < side:
                                    row_a = arith.select(arith.cmpi(arith.CmpIPredicate.eq, lane, ox_c), dot, row_a)
                                if ox_i > 0:
                                    row_b = arith.select(arith.cmpi(arith.CmpIPredicate.eq, lane_p1, ox_c), dot, row_b)
                            return row_a, row_b

                        prev_a, prev_b = _eval_row_ab(arith.subi(y0, ci(r)))
                        for dy_i in range(side):
                            curr_a, curr_b = _eval_row_ab(arith.addi(y0, ci(dy_i + 1 - r)))
                            if_w = scf.IfOp(lane_lt_side, [], has_else=False)
                            with ir.InsertionPoint(if_w.then_block):
                                val = ptx_fma_f32(
                                    w00,
                                    prev_a,
                                    ptx_fma_f32(
                                        w01,
                                        prev_b,
                                        ptx_fma_f32(w10, curr_a, arith.mulf(w11, curr_b)),
                                    ),
                                )
                                out_k = arith.index_cast(idx_t, arith.addi(ci(dy_i * side), lane))
                                memref_d.store(val, out_g, [b_idx, y_idx, x_idx, out_k])
                                scf.yield_([])
                            prev_a, prev_b = curr_a, curr_b
                        scf.yield_([])

                _body(f0_r, f1_r, w_r, out_r, bx_ax)

            out_nhwc = plgpu.kernel(
                _corr_lane_kern,
                out_type=jax.ShapeDtypeStruct((B, H, W, K), jnp.float32),
                grid=(grid_x,),
                grid_names=("bx",),
                compiler_params=LANE_COMPILER_PARAMS,
            )(f0_bhwc, f1_bhwc, warp_bhw2)
            return out_nhwc if nhwc else jnp.transpose(out_nhwc, (0, 3, 1, 2))

        f0_scaled = f0_bhwc * jnp.float32(inv_sqrt_c)
        f0_p, _ = _pad_last_zero_multiple(f0_scaled, 128)
        f1_p, _ = _pad_last_zero_multiple(f1_bhwc, 128)
        C_pad = f0_p.shape[-1]
        n_ctiles = C_pad // 128

        def corr_kern(f0_g, f1_g, w_g, out_g):
            b = jax.lax.axis_index("b")
            y = jax.lax.axis_index("y")
            x = jax.lax.axis_index("x")
            wx = w_g[b, y, x, 0]
            wy = w_g[b, y, x, 1]
            px = (wx + jnp.float32(1.0)) * jnp.float32(half_w) - jnp.float32(0.5)
            py = (wy + jnp.float32(1.0)) * jnp.float32(half_h) - jnp.float32(0.5)
            # Clamp to prevent int32 overflow / inf*0=NaN while keeping all offsets OOB
            px_c = _sm75_clip(px, jnp.float32(px_lo), jnp.float32(px_hi))
            py_c = _sm75_clip(py, jnp.float32(py_lo), jnp.float32(py_hi))
            x0 = _sm75_floor_i32(px_c)
            y0 = _sm75_floor_i32(py_c)
            lx = px_c - x0.astype(jnp.float32)
            ly = py_c - y0.astype(jnp.float32)
            hx = jnp.float32(1.0) - lx
            hy = jnp.float32(1.0) - ly
            w00 = hy * hx
            w01 = hy * lx
            w10 = ly * hx
            w11 = ly * lx

            f0_vs = tuple(f0_g[b, y, x, pl.ds(t * 128, 128)] for t in range(n_ctiles))

            def _eval_row(oy_i):
                yy = y0 + (oy_i - jnp.int32(r))
                y_ok = (yy >= jnp.int32(0)) & (yy < jnp.int32(H))
                yyc = _sm75_clip(yy, jnp.int32(0), jnp.int32(H - 1))
                row_vals = []
                for ox_i in range(side_p1):
                    xx = x0 + (jnp.int32(ox_i) - jnp.int32(r))
                    in_b = y_ok & (xx >= jnp.int32(0)) & (xx < jnp.int32(W))
                    xxc = _sm75_clip(xx, jnp.int32(0), jnp.int32(W - 1))
                    acc = f0_vs[0] * f1_g[b, yyc, xxc, pl.ds(0, 128)]
                    for t in range(1, n_ctiles):
                        acc = acc + f0_vs[t] * f1_g[b, yyc, xxc, pl.ds(t * 128, 128)]
                    dot = jnp.sum(acc)
                    row_vals.append(jnp.where(in_b, dot, jnp.float32(0.0)))
                return tuple(row_vals)

            row0 = _eval_row(jnp.int32(0))

            def _corr_row_body(dy_i, prev_row):
                curr_row = _eval_row(dy_i + jnp.int32(1))
                row_base = dy_i * jnp.int32(side)
                for dx_i in range(side):
                    val = (
                        w00 * prev_row[dx_i]
                        + w01 * prev_row[dx_i + 1]
                        + w10 * curr_row[dx_i]
                        + w11 * curr_row[dx_i + 1]
                    )
                    out_g[b, y, x, row_base + jnp.int32(dx_i)] = val
                return curr_row

            _ = jax.lax.fori_loop(0, side, _corr_row_body, row0)

        out_nhwc = plgpu.kernel(
            corr_kern,
            out_type=jax.ShapeDtypeStruct((B, H, W, K), jnp.float32),
            grid=(B, H, W),
            grid_names=("b", "y", "x"),
        )(f0_p, f1_p, warp_bhw2)
        return out_nhwc if nhwc else jnp.transpose(out_nhwc, (0, 3, 1, 2))

    # Factorized XLA fallback: 1 gather of f1 per (oy, ox) in [-r, r+1] instead of 4 per offset!
    f0_scaled = f0_bhwc.astype(jnp.float32) * jnp.float32(inv_sqrt_c)
    f1_f = f1_bhwc.astype(jnp.float32)
    warp_f = warp_bhw2.astype(jnp.float32)
    px = (warp_f[..., 0] + jnp.float32(1.0)) * jnp.float32(float(W) * 0.5) - jnp.float32(0.5)
    py = (warp_f[..., 1] + jnp.float32(1.0)) * jnp.float32(float(H) * 0.5) - jnp.float32(0.5)
    px_c = jnp.clip(px, float(-r - 2), float(W + r + 1))
    py_c = jnp.clip(py, float(-r - 2), float(H + r + 1))
    x0 = jnp.floor(px_c).astype(jnp.int32)
    y0 = jnp.floor(py_c).astype(jnp.int32)
    lx = px_c - x0.astype(jnp.float32)
    ly = py_c - y0.astype(jnp.float32)
    hx = jnp.float32(1.0) - lx
    hy = jnp.float32(1.0) - ly
    w00 = hy * hx
    w01 = hy * lx
    w10 = ly * hx
    w11 = ly * lx

    oy_vals = np.arange(-r, r + 2, dtype=np.int32)
    ox_vals = np.arange(-r, r + 2, dtype=np.int32)
    oy_g, ox_g = np.meshgrid(oy_vals, ox_vals, indexing="ij")
    int_offsets = jnp.asarray(np.stack([oy_g, ox_g], axis=-1).reshape(-1, 2), dtype=jnp.int32)
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None, None]

    def _dot_offset(_carry, oyx):
        yy = y0 + oyx[0]
        xx = x0 + oyx[1]
        in_b = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        yyc = jnp.clip(yy, 0, H - 1)
        xxc = jnp.clip(xx, 0, W - 1)
        v = f1_f[b_idx, yyc, xxc]
        dot = jnp.sum(f0_scaled * v, axis=-1)
        return None, jnp.where(in_b, dot, jnp.float32(0.0))

    _, dots_flat = jax.lax.scan(_dot_offset, None, int_offsets)
    dots = dots_flat.reshape(side_p1, side_p1, B, H, W)
    corr_grid = (
        w00[None, None] * dots[:-1, :-1]
        + w01[None, None] * dots[:-1, 1:]
        + w10[None, None] * dots[1:, :-1]
        + w11[None, None] * dots[1:, 1:]
    )
    corr_kbhw = corr_grid.reshape(K, B, H, W)
    if nhwc:
        return jnp.transpose(corr_kbhw, (1, 2, 3, 0))
    return jnp.transpose(corr_kbhw, (1, 0, 2, 3))

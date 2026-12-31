"""NVIDIA CuTe DSL GPU kernels for two-view RANSAC, descriptor matching, PnP, and RoMa correlation.

Implements all 5 geometric verification & matching kernels with zero HBM padding copies,
on-chip warp-shuffle Top-2 / MSAC reductions, full ``jax.jit`` + ``jax.vmap``
(``vmap_method="expand_dims"``) + CUDA Graph support, and exact XLA fallbacks.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic.geometry import _StripMatchState

from .runtime import (
    _HAS_CUTE_IMPORT,
    _is_ad_tracing,
    batch_shape_from_tensor,
    batch_size_from_shape,
    cmem,
    cuda,
    cute,
    cute_call,
    cutlass,
    has_cute_dsl,
)

if _HAS_CUTE_IMPORT:
    from .runtime import (
        ptx_fma_f32,
        ptx_ld_global_nc_v2_f32,
        ptx_ld_global_nc_v4_u32,
        ptx_mma_m16n8k16_f16_f32,
        ptx_rcp_nr1,
        slice_batch_view,
    )

    _MSAC_TX = 128
    _MSAC_WARPS = 4
    _SAMPSON_BH = 4
    _HOMOG_BH = 2
    _PNP_BH = 2
    _MATCH_TX = 128
    _MATCH_BR = 4
    _CORR_TX = 128  # 4 warps = 4 pixels per CTA

    @cute.jit
    def _warp_top2_reduce(
        v1: cutlass.Float32,
        i1: cutlass.Int32,
        v2: cutlass.Float32,
    ):
        """Butterfly warp reduction of ``(top1_val, top1_idx, top2_val)`` with lowest-idx tie break."""
        for step in cutlass.range_constexpr(5):
            offset = 16 >> step
            ov1 = cute.arch.shuffle_sync_bfly(v1, offset=offset)
            oi1 = cute.arch.shuffle_sync_bfly(i1, offset=offset)
            ov2 = cute.arch.shuffle_sync_bfly(v2, offset=offset)
            # Strict > or equal-value lower index wins (matches jnp.argmax tie-breaking)
            take_other = (ov1 > v1) or ((ov1 == v1) and (oi1 < i1))
            nv1 = cutlass.select_(take_other, ov1, v1)
            ni1 = cutlass.select_(take_other, oi1, i1)
            nv2_other = cute.arch.fmax(ov2, v1)
            nv2_self = cute.arch.fmax(v2, ov1)
            v2 = cutlass.select_(take_other, nv2_other, nv2_self)
            v1 = nv1
            i1 = ni1
        return v1, i1, v2

    @cute.kernel
    def _cute_sampson_msac_kernel(
        g_Fs: cute.Tensor,
        g_x1: cute.Tensor,
        g_x2: cute.Tensor,
        g_mask: cute.Tensor,
        g_tsq: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """4-hypothesis register-blocked CuTe DSL Sampson MSAC scoring kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        Fs = slice_batch_view(g_Fs, bidz, 3, batch_shape)
        x1 = slice_batch_view(g_x1, bidz, 2, batch_shape)
        x2 = slice_batch_view(g_x2, bidz, 2, batch_shape)
        mask = slice_batch_view(g_mask, bidz, 1, batch_shape)
        tsq_v = slice_batch_view(g_tsq, bidz, 1, batch_shape)
        out = slice_batch_view(g_out, bidz, 1, batch_shape)

        H = Fs.shape[0]
        N = x1.shape[0]
        h0 = bidx * _SAMPSON_BH
        tsq = tsq_v[0]
        eps = cutlass.Float32(1e-24)

        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_SAMPSON_BH, _MSAC_WARPS), stride=(_MSAC_WARPS, 1)), byte_alignment=16
        )

        # Load up to 4 candidate 3x3 F matrices into registers
        h_idx0 = h0
        h_idx1 = cutlass.select_(h0 + 1 < H, h0 + 1, H - 1)
        h_idx2 = cutlass.select_(h0 + 2 < H, h0 + 2, H - 1)
        h_idx3 = cutlass.select_(h0 + 3 < H, h0 + 3, H - 1)

        f0_00, f0_01, f0_02 = Fs[h_idx0, 0, 0], Fs[h_idx0, 0, 1], Fs[h_idx0, 0, 2]
        f0_10, f0_11, f0_12 = Fs[h_idx0, 1, 0], Fs[h_idx0, 1, 1], Fs[h_idx0, 1, 2]
        f0_20, f0_21, f0_22 = Fs[h_idx0, 2, 0], Fs[h_idx0, 2, 1], Fs[h_idx0, 2, 2]

        f1_00, f1_01, f1_02 = Fs[h_idx1, 0, 0], Fs[h_idx1, 0, 1], Fs[h_idx1, 0, 2]
        f1_10, f1_11, f1_12 = Fs[h_idx1, 1, 0], Fs[h_idx1, 1, 1], Fs[h_idx1, 1, 2]
        f1_20, f1_21, f1_22 = Fs[h_idx1, 2, 0], Fs[h_idx1, 2, 1], Fs[h_idx1, 2, 2]

        f2_00, f2_01, f2_02 = Fs[h_idx2, 0, 0], Fs[h_idx2, 0, 1], Fs[h_idx2, 0, 2]
        f2_10, f2_11, f2_12 = Fs[h_idx2, 1, 0], Fs[h_idx2, 1, 1], Fs[h_idx2, 1, 2]
        f2_20, f2_21, f2_22 = Fs[h_idx2, 2, 0], Fs[h_idx2, 2, 1], Fs[h_idx2, 2, 2]

        f3_00, f3_01, f3_02 = Fs[h_idx3, 0, 0], Fs[h_idx3, 0, 1], Fs[h_idx3, 0, 2]
        f3_10, f3_11, f3_12 = Fs[h_idx3, 1, 0], Fs[h_idx3, 1, 1], Fs[h_idx3, 1, 2]
        f3_20, f3_21, f3_22 = Fs[h_idx3, 2, 0], Fs[h_idx3, 2, 1], Fs[h_idx3, 2, 2]

        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)
        acc2 = cutlass.Float32(0.0)
        acc3 = cutlass.Float32(0.0)

        x1_base = x1.iterator.toint()
        x2_base = x2.iterator.toint()
        idx = tidx
        while idx < N:
            off2 = cutlass.Int64(idx) * cutlass.Int64(2)
            px1, py1 = ptx_ld_global_nc_v2_f32(x1_base, off2)
            px2, py2 = ptx_ld_global_nc_v2_f32(x2_base, off2)
            mv = mask[idx]

            # Hypothesis 0
            fx0 = f0_00 * px1 + f0_01 * py1 + f0_02
            fx1 = f0_10 * px1 + f0_11 * py1 + f0_12
            fx2 = f0_20 * px1 + f0_21 * py1 + f0_22
            ft0 = f0_00 * px2 + f0_10 * py2 + f0_20
            ft1 = f0_01 * px2 + f0_11 * py2 + f0_21
            num = px2 * fx0 + py2 * fx1 + fx2
            den = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
            err = (num * num) * ptx_rcp_nr1(cute.arch.fmax(den, eps))
            acc0 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc0)

            # Hypothesis 1
            fx0 = f1_00 * px1 + f1_01 * py1 + f1_02
            fx1 = f1_10 * px1 + f1_11 * py1 + f1_12
            fx2 = f1_20 * px1 + f1_21 * py1 + f1_22
            ft0 = f1_00 * px2 + f1_10 * py2 + f1_20
            ft1 = f1_01 * px2 + f1_11 * py2 + f1_21
            num = px2 * fx0 + py2 * fx1 + fx2
            den = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
            err = (num * num) * ptx_rcp_nr1(cute.arch.fmax(den, eps))
            acc1 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc1)

            # Hypothesis 2
            fx0 = f2_00 * px1 + f2_01 * py1 + f2_02
            fx1 = f2_10 * px1 + f2_11 * py1 + f2_12
            fx2 = f2_20 * px1 + f2_21 * py1 + f2_22
            ft0 = f2_00 * px2 + f2_10 * py2 + f2_20
            ft1 = f2_01 * px2 + f2_11 * py2 + f2_21
            num = px2 * fx0 + py2 * fx1 + fx2
            den = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
            err = (num * num) * ptx_rcp_nr1(cute.arch.fmax(den, eps))
            acc2 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc2)

            # Hypothesis 3
            fx0 = f3_00 * px1 + f3_01 * py1 + f3_02
            fx1 = f3_10 * px1 + f3_11 * py1 + f3_12
            fx2 = f3_20 * px1 + f3_21 * py1 + f3_22
            ft0 = f3_00 * px2 + f3_10 * py2 + f3_20
            ft1 = f3_01 * px2 + f3_11 * py2 + f3_21
            num = px2 * fx0 + py2 * fx1 + fx2
            den = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
            err = (num * num) * ptx_rcp_nr1(cute.arch.fmax(den, eps))
            acc3 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc3)

            idx = idx + _MSAC_TX

        # Single-barrier parallel reduction across all 4 hypotheses
        lane = tidx & 31
        warp = tidx >> 5
        w0 = cute.arch.warp_reduction_sum(acc0)
        w1 = cute.arch.warp_reduction_sum(acc1)
        w2 = cute.arch.warp_reduction_sum(acc2)
        w3 = cute.arch.warp_reduction_sum(acc3)
        if lane == 0:
            s_red[0, warp] = w0
            s_red[1, warp] = w1
            s_red[2, warp] = w2
            s_red[3, warp] = w3
        cute.arch.sync_threads()
        if tidx < _SAMPSON_BH:
            h_out = h0 + tidx
            if h_out < H:
                out[h_out] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]

    @cute.jit
    def _cute_sampson_msac_launch(
        stream: cuda.CUstream,
        g_Fs: cute.Tensor,
        g_x1: cute.Tensor,
        g_x2: cute.Tensor,
        g_mask: cute.Tensor,
        g_tsq: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 1)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_out.shape[-1]
        grid_x = (H + _SAMPSON_BH - 1) // _SAMPSON_BH
        _cute_sampson_msac_kernel(
            g_Fs, g_x1, g_x2, g_mask, g_tsq, g_out, batch_shape
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_MSAC_TX, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _cofactor_inv_3x3_cute(
        a00: cutlass.Float32, a01: cutlass.Float32, a02: cutlass.Float32,
        a10: cutlass.Float32, a11: cutlass.Float32, a12: cutlass.Float32,
        a20: cutlass.Float32, a21: cutlass.Float32, a22: cutlass.Float32,
    ):
        c00 = a11 * a22 - a12 * a21
        c01 = a12 * a20 - a10 * a22
        c02 = a10 * a21 - a11 * a20
        c10 = a02 * a21 - a01 * a22
        c11 = a00 * a22 - a02 * a20
        c12 = a01 * a20 - a00 * a21
        c20 = a01 * a12 - a02 * a11
        c21 = a02 * a10 - a00 * a12
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c01 + a02 * c02
        ok = cute.math.absf(det) > cutlass.Float32(1e-12)
        inv_det = cutlass.select_(
            ok,
            cutlass.Float32(1.0) / cutlass.select_(ok, det, cutlass.Float32(1.0)),
            cutlass.Float32(0.0),
        )
        i00, i01, i02 = c00 * inv_det, c10 * inv_det, c20 * inv_det
        i10, i11, i12 = c01 * inv_det, c11 * inv_det, c21 * inv_det
        i20, i21, i22 = c02 * inv_det, c12 * inv_det, c22 * inv_det
        return (
            i00, i01, i02,
            i10, i11, i12,
            i20, i21, i22,
            ok,
        )

    @cute.kernel
    def _cute_homography_msac_kernel(
        g_Hs: cute.Tensor,
        g_x1: cute.Tensor,
        g_x2: cute.Tensor,
        g_mask: cute.Tensor,
        g_tsq: cute.Tensor,
        g_maxc: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """2-hypothesis register-blocked CuTe DSL Homography symmetric transfer MSAC kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        Hs = slice_batch_view(g_Hs, bidz, 3, batch_shape)
        x1 = slice_batch_view(g_x1, bidz, 2, batch_shape)
        x2 = slice_batch_view(g_x2, bidz, 2, batch_shape)
        mask = slice_batch_view(g_mask, bidz, 1, batch_shape)
        tsq_v = slice_batch_view(g_tsq, bidz, 1, batch_shape)
        maxc_v = slice_batch_view(g_maxc, bidz, 1, batch_shape)
        out = slice_batch_view(g_out, bidz, 1, batch_shape)

        H = Hs.shape[0]
        N = x1.shape[0]
        h0 = bidx * _HOMOG_BH
        tsq = tsq_v[0]
        max_cost = maxc_v[0]
        eps_w = cutlass.Float32(1e-9)
        half = cutlass.Float32(0.5)

        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_HOMOG_BH, _MSAC_WARPS), stride=(_MSAC_WARPS, 1)), byte_alignment=16
        )

        h_idx0 = h0
        h_idx1 = cutlass.select_(h0 + 1 < H, h0 + 1, H - 1)

        a0_00, a0_01, a0_02 = Hs[h_idx0, 0, 0], Hs[h_idx0, 0, 1], Hs[h_idx0, 0, 2]
        a0_10, a0_11, a0_12 = Hs[h_idx0, 1, 0], Hs[h_idx0, 1, 1], Hs[h_idx0, 1, 2]
        a0_20, a0_21, a0_22 = Hs[h_idx0, 2, 0], Hs[h_idx0, 2, 1], Hs[h_idx0, 2, 2]
        i0_00, i0_01, i0_02, i0_10, i0_11, i0_12, i0_20, i0_21, i0_22, ok0 = _cofactor_inv_3x3_cute(
            a0_00, a0_01, a0_02, a0_10, a0_11, a0_12, a0_20, a0_21, a0_22
        )

        a1_00, a1_01, a1_02 = Hs[h_idx1, 0, 0], Hs[h_idx1, 0, 1], Hs[h_idx1, 0, 2]
        a1_10, a1_11, a1_12 = Hs[h_idx1, 1, 0], Hs[h_idx1, 1, 1], Hs[h_idx1, 1, 2]
        a1_20, a1_21, a1_22 = Hs[h_idx1, 2, 0], Hs[h_idx1, 2, 1], Hs[h_idx1, 2, 2]
        i1_00, i1_01, i1_02, i1_10, i1_11, i1_12, i1_20, i1_21, i1_22, ok1 = _cofactor_inv_3x3_cute(
            a1_00, a1_01, a1_02, a1_10, a1_11, a1_12, a1_20, a1_21, a1_22
        )

        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)

        x1_base = x1.iterator.toint()
        x2_base = x2.iterator.toint()
        idx = tidx
        while idx < N:
            off2 = cutlass.Int64(idx) * cutlass.Int64(2)
            px1, py1 = ptx_ld_global_nc_v2_f32(x1_base, off2)
            px2, py2 = ptx_ld_global_nc_v2_f32(x2_base, off2)
            mv = mask[idx]

            # Hypothesis 0
            w1 = a0_20 * px1 + a0_21 * py1 + a0_22
            inv_w1 = ptx_rcp_nr1(cutlass.select_(cute.math.absf(w1) > eps_w, w1, eps_w))
            dx1 = (a0_00 * px1 + a0_01 * py1 + a0_02) * inv_w1 - px2
            dy1 = (a0_10 * px1 + a0_11 * py1 + a0_12) * inv_w1 - py2
            ef = dx1 * dx1 + dy1 * dy1
            w2 = i0_20 * px2 + i0_21 * py2 + i0_22
            inv_w2 = ptx_rcp_nr1(cutlass.select_(cute.math.absf(w2) > eps_w, w2, eps_w))
            dx2 = (i0_00 * px2 + i0_01 * py2 + i0_02) * inv_w2 - px1
            dy2 = (i0_10 * px2 + i0_11 * py2 + i0_12) * inv_w2 - py1
            eb = dx2 * dx2 + dy2 * dy2
            err = half * (ef + eb)
            acc0 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc0)

            # Hypothesis 1
            w1 = a1_20 * px1 + a1_21 * py1 + a1_22
            inv_w1 = ptx_rcp_nr1(cutlass.select_(cute.math.absf(w1) > eps_w, w1, eps_w))
            dx1 = (a1_00 * px1 + a1_01 * py1 + a1_02) * inv_w1 - px2
            dy1 = (a1_10 * px1 + a1_11 * py1 + a1_12) * inv_w1 - py2
            ef = dx1 * dx1 + dy1 * dy1
            w2 = i1_20 * px2 + i1_21 * py2 + i1_22
            inv_w2 = ptx_rcp_nr1(cutlass.select_(cute.math.absf(w2) > eps_w, w2, eps_w))
            dx2 = (i1_00 * px2 + i1_01 * py2 + i1_02) * inv_w2 - px1
            dy2 = (i1_10 * px2 + i1_11 * py2 + i1_12) * inv_w2 - py1
            eb = dx2 * dx2 + dy2 * dy2
            err = half * (ef + eb)
            acc1 = ptx_fma_f32(cute.arch.fmin(err, tsq), mv, acc1)

            idx = idx + _MSAC_TX

        lane = tidx & 31
        warp = tidx >> 5
        w0 = cute.arch.warp_reduction_sum(acc0)
        w1 = cute.arch.warp_reduction_sum(acc1)
        if lane == 0:
            s_red[0, warp] = w0
            s_red[1, warp] = w1
        cute.arch.sync_threads()
        if tidx == 0 and h0 < H:
            t0 = s_red[0, 0] + s_red[0, 1] + s_red[0, 2] + s_red[0, 3]
            out[h0] = cutlass.select_(ok0, t0, max_cost)
        if tidx == 1 and h0 + 1 < H:
            t1 = s_red[1, 0] + s_red[1, 1] + s_red[1, 2] + s_red[1, 3]
            out[h0 + 1] = cutlass.select_(ok1, t1, max_cost)

    @cute.jit
    def _cute_homography_msac_launch(
        stream: cuda.CUstream,
        g_Hs: cute.Tensor,
        g_x1: cute.Tensor,
        g_x2: cute.Tensor,
        g_mask: cute.Tensor,
        g_tsq: cute.Tensor,
        g_maxc: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 1)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_out.shape[-1]
        grid_x = (H + _HOMOG_BH - 1) // _HOMOG_BH
        _cute_homography_msac_kernel(
            g_Hs, g_x1, g_x2, g_mask, g_tsq, g_maxc, g_out, batch_shape
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_MSAC_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_row_top2_kernel(
        g_sim: cute.Tensor,
        g_cs: cute.Tensor,
        g_cb: cute.Tensor,
        g_i1: cute.Tensor,
        g_v1: cute.Tensor,
        g_v2: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Fused single-pass 4-row-blocked coalesced row Top-2 kernel with 2-way ILP and warp reduction."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        sim = slice_batch_view(g_sim, bidz, 2, batch_shape)
        cs_t = slice_batch_view(g_cs, bidz, 1, batch_shape)
        cb_t = slice_batch_view(g_cb, bidz, 1, batch_shape)
        o_i1 = slice_batch_view(g_i1, bidz, 1, batch_shape)
        o_v1 = slice_batch_view(g_v1, bidz, 1, batch_shape)
        o_v2 = slice_batch_view(g_v2, bidz, 1, batch_shape)

        R = sim.shape[0]
        C = sim.shape[1]
        r0 = bidx * _MATCH_BR

        r_idx0 = r0
        r_idx1 = cutlass.select_(r0 + 1 < R, r0 + 1, R - 1)
        r_idx2 = cutlass.select_(r0 + 2 < R, r0 + 2, R - 1)
        r_idx3 = cutlass.select_(r0 + 3 < R, r0 + 3, R - 1)

        neg_inf = cutlass.Float32(-1e9)
        v1_0, i1_0, v2_0 = neg_inf, cutlass.Int32(0), neg_inf
        v1_1, i1_1, v2_1 = neg_inf, cutlass.Int32(0), neg_inf
        v1_2, i1_2, v2_2 = neg_inf, cutlass.Int32(0), neg_inf
        v1_3, i1_3, v2_3 = neg_inf, cutlass.Int32(0), neg_inf

        col = tidx
        # 2-way unrolled coalesced column sweep (doubles outstanding LDG MLP on HBM)
        while col + _MATCH_TX < C:
            col_b = col + _MATCH_TX
            cs_a, cb_a = cs_t[col], cb_t[col]
            cs_b, cb_b = cs_t[col_b], cb_t[col_b]
            s0a = cutlass.Float32(sim[r_idx0, col])
            s1a = cutlass.Float32(sim[r_idx1, col])
            s2a = cutlass.Float32(sim[r_idx2, col])
            s3a = cutlass.Float32(sim[r_idx3, col])
            s0b = cutlass.Float32(sim[r_idx0, col_b])
            s1b = cutlass.Float32(sim[r_idx1, col_b])
            s2b = cutlass.Float32(sim[r_idx2, col_b])
            s3b = cutlass.Float32(sim[r_idx3, col_b])

            x0 = s0a * cs_a + cb_a
            gt0 = x0 > v1_0
            v2_0 = cutlass.select_(gt0, v1_0, cute.arch.fmax(x0, v2_0))
            v1_0 = cutlass.select_(gt0, x0, v1_0)
            i1_0 = cutlass.select_(gt0, col, i1_0)
            x0b = s0b * cs_b + cb_b
            gt0b = x0b > v1_0
            v2_0 = cutlass.select_(gt0b, v1_0, cute.arch.fmax(x0b, v2_0))
            v1_0 = cutlass.select_(gt0b, x0b, v1_0)
            i1_0 = cutlass.select_(gt0b, col_b, i1_0)

            x1 = s1a * cs_a + cb_a
            gt1 = x1 > v1_1
            v2_1 = cutlass.select_(gt1, v1_1, cute.arch.fmax(x1, v2_1))
            v1_1 = cutlass.select_(gt1, x1, v1_1)
            i1_1 = cutlass.select_(gt1, col, i1_1)
            x1b = s1b * cs_b + cb_b
            gt1b = x1b > v1_1
            v2_1 = cutlass.select_(gt1b, v1_1, cute.arch.fmax(x1b, v2_1))
            v1_1 = cutlass.select_(gt1b, x1b, v1_1)
            i1_1 = cutlass.select_(gt1b, col_b, i1_1)

            x2 = s2a * cs_a + cb_a
            gt2 = x2 > v1_2
            v2_2 = cutlass.select_(gt2, v1_2, cute.arch.fmax(x2, v2_2))
            v1_2 = cutlass.select_(gt2, x2, v1_2)
            i1_2 = cutlass.select_(gt2, col, i1_2)
            x2b = s2b * cs_b + cb_b
            gt2b = x2b > v1_2
            v2_2 = cutlass.select_(gt2b, v1_2, cute.arch.fmax(x2b, v2_2))
            v1_2 = cutlass.select_(gt2b, x2b, v1_2)
            i1_2 = cutlass.select_(gt2b, col_b, i1_2)

            x3 = s3a * cs_a + cb_a
            gt3 = x3 > v1_3
            v2_3 = cutlass.select_(gt3, v1_3, cute.arch.fmax(x3, v2_3))
            v1_3 = cutlass.select_(gt3, x3, v1_3)
            i1_3 = cutlass.select_(gt3, col, i1_3)
            x3b = s3b * cs_b + cb_b
            gt3b = x3b > v1_3
            v2_3 = cutlass.select_(gt3b, v1_3, cute.arch.fmax(x3b, v2_3))
            v1_3 = cutlass.select_(gt3b, x3b, v1_3)
            i1_3 = cutlass.select_(gt3b, col_b, i1_3)

            col = col + (2 * _MATCH_TX)

        if col < C:
            cs = cs_t[col]
            cb = cb_t[col]

            x0 = cutlass.Float32(sim[r_idx0, col]) * cs + cb
            gt0 = x0 > v1_0
            v2_0 = cutlass.select_(gt0, v1_0, cute.arch.fmax(x0, v2_0))
            v1_0 = cutlass.select_(gt0, x0, v1_0)
            i1_0 = cutlass.select_(gt0, col, i1_0)

            x1 = cutlass.Float32(sim[r_idx1, col]) * cs + cb
            gt1 = x1 > v1_1
            v2_1 = cutlass.select_(gt1, v1_1, cute.arch.fmax(x1, v2_1))
            v1_1 = cutlass.select_(gt1, x1, v1_1)
            i1_1 = cutlass.select_(gt1, col, i1_1)

            x2 = cutlass.Float32(sim[r_idx2, col]) * cs + cb
            gt2 = x2 > v1_2
            v2_2 = cutlass.select_(gt2, v1_2, cute.arch.fmax(x2, v2_2))
            v1_2 = cutlass.select_(gt2, x2, v1_2)
            i1_2 = cutlass.select_(gt2, col, i1_2)

            x3 = cutlass.Float32(sim[r_idx3, col]) * cs + cb
            gt3 = x3 > v1_3
            v2_3 = cutlass.select_(gt3, v1_3, cute.arch.fmax(x3, v2_3))
            v1_3 = cutlass.select_(gt3, x3, v1_3)
            i1_3 = cutlass.select_(gt3, col, i1_3)

        # Warp-level + 4-warp SMEM Top-2 reduction for all 4 rows
        smem = cmem.SmemAllocator()
        s_v1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 4), stride=(4, 1)), byte_alignment=16)
        s_i1 = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4, 4), stride=(4, 1)), byte_alignment=16)
        s_v2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4, 4), stride=(4, 1)), byte_alignment=16)

        lane = tidx & 31
        warp = tidx >> 5

        wv1, wi1, wv2 = _warp_top2_reduce(v1_0, i1_0, v2_0)
        if lane == 0:
            s_v1[0, warp] = wv1
            s_i1[0, warp] = wi1
            s_v2[0, warp] = wv2

        wv1, wi1, wv2 = _warp_top2_reduce(v1_1, i1_1, v2_1)
        if lane == 0:
            s_v1[1, warp] = wv1
            s_i1[1, warp] = wi1
            s_v2[1, warp] = wv2

        wv1, wi1, wv2 = _warp_top2_reduce(v1_2, i1_2, v2_2)
        if lane == 0:
            s_v1[2, warp] = wv1
            s_i1[2, warp] = wi1
            s_v2[2, warp] = wv2

        wv1, wi1, wv2 = _warp_top2_reduce(v1_3, i1_3, v2_3)
        if lane == 0:
            s_v1[3, warp] = wv1
            s_i1[3, warp] = wi1
            s_v2[3, warp] = wv2

        cute.arch.sync_threads()

        # Threads 0..3 each finish one of the 4 rows across the 4 warps!
        if tidx < _MATCH_BR:
            row_out = r0 + tidx
            if row_out < R:
                bv1 = s_v1[tidx, 0]
                bi1 = s_i1[tidx, 0]
                bv2 = s_v2[tidx, 0]
                for w in cutlass.range_constexpr(1, 4):
                    ov1 = s_v1[tidx, w]
                    oi1 = s_i1[tidx, w]
                    ov2 = s_v2[tidx, w]
                    take_o = (ov1 > bv1) or ((ov1 == bv1) and (oi1 < bi1))
                    nbv1 = cutlass.select_(take_o, ov1, bv1)
                    nbi1 = cutlass.select_(take_o, oi1, bi1)
                    bv2 = cutlass.select_(take_o, cute.arch.fmax(ov2, bv1), cute.arch.fmax(bv2, ov1))
                    bv1 = nbv1
                    bi1 = nbi1
                o_i1[row_out] = bi1
                o_v1[row_out] = bv1
                o_v2[row_out] = bv2

    @cute.jit
    def _cute_row_top2_launch(
        stream: cuda.CUstream,
        g_sim: cute.Tensor,
        g_cs: cute.Tensor,
        g_cb: cute.Tensor,
        g_i1: cute.Tensor,
        g_v1: cute.Tensor,
        g_v2: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_i1, 1)
        n_batch = batch_size_from_shape(batch_shape)
        R = g_i1.shape[-1]
        grid_x = (R + _MATCH_BR - 1) // _MATCH_BR
        _cute_row_top2_kernel(
            g_sim, g_cs, g_cb, g_i1, g_v1, g_v2, batch_shape
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_MATCH_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_col_argmax_split_kernel(
        g_sim: cute.Tensor,
        g_rs: cute.Tensor,
        g_rb: cute.Tensor,
        g_pi: cute.Tensor,
        g_pv: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        splits: cutlass.Constexpr[int],
    ):
        """Split-Row multi-CTA 4-way unrolled coalesced column argmax kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        sim = slice_batch_view(g_sim, bidz, 2, batch_shape)
        rs_t = slice_batch_view(g_rs, bidz, 1, batch_shape)
        rb_t = slice_batch_view(g_rb, bidz, 1, batch_shape)
        pi_t = slice_batch_view(g_pi, bidz, 2, batch_shape)
        pv_t = slice_batch_view(g_pv, bidz, 2, batch_shape)

        R = sim.shape[0]
        C = sim.shape[1]
        col = bidx * _MATCH_TX + tidx
        sp = bidy

        rows_per_s = (R + splits - 1) // splits
        r_start = sp * rows_per_s
        r_end = r_start + rows_per_s
        if r_end > R:
            r_end = R

        if col < C:
            best_v = cutlass.Float32(-1e9)
            best_i = cutlass.Int32(0)
            r = r_start
            # 4-way unrolled row sweep (4 outstanding coalesced LDG loads per step!)
            while r + 3 < r_end:
                s0 = cutlass.Float32(sim[r, col])
                s1 = cutlass.Float32(sim[r + 1, col])
                s2 = cutlass.Float32(sim[r + 2, col])
                s3 = cutlass.Float32(sim[r + 3, col])
                x0 = s0 * rs_t[r] + rb_t[r]
                if x0 > best_v:
                    best_v = x0
                    best_i = r
                x1 = s1 * rs_t[r + 1] + rb_t[r + 1]
                if x1 > best_v:
                    best_v = x1
                    best_i = r + 1
                x2 = s2 * rs_t[r + 2] + rb_t[r + 2]
                if x2 > best_v:
                    best_v = x2
                    best_i = r + 2
                x3 = s3 * rs_t[r + 3] + rb_t[r + 3]
                if x3 > best_v:
                    best_v = x3
                    best_i = r + 3
                r = r + 4
            while r < r_end:
                x = cutlass.Float32(sim[r, col]) * rs_t[r] + rb_t[r]
                if x > best_v:
                    best_v = x
                    best_i = r
                r = r + 1
            pi_t[sp, col] = best_i
            pv_t[sp, col] = best_v

    @cute.jit
    def _cute_col_argmax_split_launch(
        stream: cuda.CUstream,
        g_sim: cute.Tensor,
        g_rs: cute.Tensor,
        g_rb: cute.Tensor,
        g_pi: cute.Tensor,
        g_pv: cute.Tensor,
        splits: cutlass.Constexpr[int] = 8,
    ):
        batch_shape = batch_shape_from_tensor(g_pi, 2)
        n_batch = batch_size_from_shape(batch_shape)
        C = g_pi.shape[-1]
        grid_x = (C + _MATCH_TX - 1) // _MATCH_TX
        _cute_col_argmax_split_kernel(
            g_sim, g_rs, g_rb, g_pi, g_pv, batch_shape, splits
        ).launch(
            grid=(grid_x, splits, n_batch),
            block=(_MATCH_TX, 1, 1),
            stream=stream,
        )

    _TC_BM = 64
    _TC_BN = 64
    _TC_SMEM_STRIDE = 68  # 64 u32 + 4 pad -> (groupID*68 + tid_in_group) % 32 == lane (0% bank conflicts!)

    @cute.jit
    def _group4_top2_reduce(
        v1: cutlass.Float32,
        i1: cutlass.Int32,
        v2: cutlass.Float32,
        top1_only: cutlass.Constexpr[bool],
    ):
        """2-step butterfly reduction across the 4 lanes sharing an MMA row (``tid_in_group = 0..3``)."""
        for step in cutlass.range_constexpr(2):
            offset = 2 >> step
            ov1 = cute.arch.shuffle_sync_bfly(v1, offset=offset)
            oi1 = cute.arch.shuffle_sync_bfly(i1, offset=offset)
            take_other = (ov1 > v1) or ((ov1 == v1) and (oi1 < i1))
            nv1 = cutlass.select_(take_other, ov1, v1)
            ni1 = cutlass.select_(take_other, oi1, i1)
            if cutlass.const_expr(not top1_only):
                ov2 = cute.arch.shuffle_sync_bfly(v2, offset=offset)
                v2 = cutlass.select_(
                    take_other, cute.arch.fmax(ov2, v1), cute.arch.fmax(v2, ov1)
                )
            v1 = nv1
            i1 = ni1
        return v1, i1, v2

    @cute.kernel
    def _cute_fused_top2_tc128_kernel(
        g_d1_u32: cute.Tensor,
        g_d2_u32: cute.Tensor,
        g_v2b: cute.Tensor,
        g_oi1: cute.Tensor,
        g_ov1: cute.Tensor,
        g_ov2: cute.Tensor,
        splits: cutlass.Constexpr[int],
        top1_only: cutlass.Constexpr[bool],
    ):
        """Zero-HBM FP32-accum Tensor Core ``m16n8k16`` fused online Top-2 matcher for ``D == 128``.

        Pins the ``(64, 128)`` FP16 query tile in registers (32 ``u32``/thread), streams
        ``(64, 128)`` key tiles via 128-bit coalesced ``ld.global.nc.v4.u32`` into
        bank-conflict-free ``(64, 68)`` SMEM, accumulates ``desc1 @ desc2.T`` in FP32 via
        ``mma.sync.aligned.m16n8k16``, and tracks online Top-2 purely in registers.
        """
        tidx, _, _ = cute.arch.thread_idx()
        mb, sp, _ = cute.arch.block_idx()

        B1 = g_d1_u32.shape[0]
        B2 = g_d2_u32.shape[0]
        lane = tidx & 31
        warp = tidx >> 5
        group_id = lane >> 2
        tid_in_grp = lane & 3

        r_lo = mb * _TC_BM + warp * 16 + group_id
        r_hi = r_lo + 8
        r_lo_c = cutlass.select_(r_lo < B1, r_lo, B1 - 1)
        r_hi_c = cutlass.select_(r_hi < B1, r_hi, B1 - 1)

        # Pin all 8 k-tiles (D = 128 FP16 = 64 u32) of A in registers ONCE!
        a0_r = []
        a1_r = []
        a2_r = []
        a3_r = []
        for kt in cutlass.range_constexpr(8):
            k_col0 = kt * 8 + tid_in_grp
            k_col1 = k_col0 + 4
            a0_r.append(g_d1_u32[r_lo_c, k_col0])
            a1_r.append(g_d1_u32[r_hi_c, k_col0])
            a2_r.append(g_d1_u32[r_lo_c, k_col1])
            a3_r.append(g_d1_u32[r_hi_c, k_col1])

        smem = cmem.SmemAllocator()
        s_b = smem.allocate_tensor(
            cutlass.Uint32,
            cute.make_layout((_TC_BN, _TC_SMEM_STRIDE), stride=(_TC_SMEM_STRIDE, 1)),
            byte_alignment=16,
        )
        s_v2b = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((_TC_BN,), stride=(1,)),
            byte_alignment=16,
        )

        # Split-N range over B2 in multiples of _TC_BN = 64
        n_tiles_tot = (B2 + _TC_BN - 1) // _TC_BN
        tiles_per_sp = (n_tiles_tot + splits - 1) // splits
        t_start = sp * tiles_per_sp
        t_end = t_start + tiles_per_sp
        t_end = cutlass.select_(t_end < n_tiles_tot, t_end, n_tiles_tot)

        neg_inf = cutlass.Float32(-1e9)
        f_zero = cutlass.Float32(0.0)
        v1_lo, i1_lo, v2_lo = neg_inf, cutlass.Int32(0), neg_inf
        v1_hi, i1_hi, v2_hi = neg_inf, cutlass.Int32(0), neg_inf

        d2_base = g_d2_u32.iterator.toint()
        ld_row_loc = tidx >> 4  # 0..7
        ld_col_v4 = tidx & 15   # 0..15 -> u32 col = ld_col_v4 * 4
        ld_col_u32 = ld_col_v4 * 4
        c_off0 = tid_in_grp * 2
        c_off1 = c_off0 + 1

        t_iv = t_start
        while t_iv < t_end:
            col0 = t_iv * _TC_BN
            # Coalesced 128-bit B-tile load: 8 waves x 8 rows = 64 rows x 64 u32
            for wv in cutlass.range_constexpr(8):
                r_loc = wv * 8 + ld_row_loc
                r_glob = col0 + r_loc
                r_safe = cutlass.select_(r_glob < B2, r_glob, B2 - 1)
                off_u32 = cutlass.Int64(r_safe) * cutlass.Int64(64) + cutlass.Int64(ld_col_u32)
                w0, w1, w2, w3 = ptx_ld_global_nc_v4_u32(d2_base, off_u32)
                s_b[r_loc, ld_col_u32] = w0
                s_b[r_loc, ld_col_u32 + 1] = w1
                s_b[r_loc, ld_col_u32 + 2] = w2
                s_b[r_loc, ld_col_u32 + 3] = w3

            if tidx < _TC_BN:
                cg = col0 + tidx
                cg_safe = cutlass.select_(cg < B2, cg, B2 - 1)
                s_v2b[tidx] = cutlass.select_(cg < B2, g_v2b[cg_safe], neg_inf)

            cute.arch.sync_threads()

            # 8 n-strips of 8 columns each (64 columns total) with 0% SMEM bank conflicts
            for ns in cutlass.range_constexpr(8):
                c0, c1, c2, c3 = f_zero, f_zero, f_zero, f_zero
                b_row = ns * 8 + group_id
                for kt in cutlass.range_constexpr(8):
                    bk0 = kt * 8 + tid_in_grp
                    b0 = s_b[b_row, bk0]
                    b1 = s_b[b_row, bk0 + 4]
                    c0, c1, c2, c3 = ptx_mma_m16n8k16_f16_f32(
                        a0_r[kt], a1_r[kt], a2_r[kt], a3_r[kt], b0, b1, c0, c1, c2, c3
                    )

                loc_j0 = ns * 8 + c_off0
                loc_j1 = ns * 8 + c_off1
                bias0 = s_v2b[loc_j0]
                bias1 = s_v2b[loc_j1]
                col_j0 = col0 + loc_j0
                col_j1 = col0 + loc_j1

                s0 = c0 + bias0
                gt = s0 > v1_lo
                if cutlass.const_expr(not top1_only):
                    v2_lo = cutlass.select_(gt, v1_lo, cute.arch.fmax(v2_lo, s0))
                v1_lo = cutlass.select_(gt, s0, v1_lo)
                i1_lo = cutlass.select_(gt, col_j0, i1_lo)

                s1 = c1 + bias1
                gt = s1 > v1_lo
                if cutlass.const_expr(not top1_only):
                    v2_lo = cutlass.select_(gt, v1_lo, cute.arch.fmax(v2_lo, s1))
                v1_lo = cutlass.select_(gt, s1, v1_lo)
                i1_lo = cutlass.select_(gt, col_j1, i1_lo)

                s2 = c2 + bias0
                gt = s2 > v1_hi
                if cutlass.const_expr(not top1_only):
                    v2_hi = cutlass.select_(gt, v1_hi, cute.arch.fmax(v2_hi, s2))
                v1_hi = cutlass.select_(gt, s2, v1_hi)
                i1_hi = cutlass.select_(gt, col_j0, i1_hi)

                s3 = c3 + bias1
                gt = s3 > v1_hi
                if cutlass.const_expr(not top1_only):
                    v2_hi = cutlass.select_(gt, v1_hi, cute.arch.fmax(v2_hi, s3))
                v1_hi = cutlass.select_(gt, s3, v1_hi)
                i1_hi = cutlass.select_(gt, col_j1, i1_hi)

            cute.arch.sync_threads()
            t_iv = t_iv + 1

        # Final 4-lane butterfly reduction per row (no SMEM, no barrier!)
        v1_lo, i1_lo, v2_lo = _group4_top2_reduce(v1_lo, i1_lo, v2_lo, top1_only)
        v1_hi, i1_hi, v2_hi = _group4_top2_reduce(v1_hi, i1_hi, v2_hi, top1_only)

        if tid_in_grp == 0:
            if r_lo < B1:
                g_oi1[sp, r_lo] = i1_lo
                g_ov1[sp, r_lo] = v1_lo
                if cutlass.const_expr(not top1_only):
                    g_ov2[sp, r_lo] = v2_lo
            if r_hi < B1:
                g_oi1[sp, r_hi] = i1_hi
                g_ov1[sp, r_hi] = v1_hi
                if cutlass.const_expr(not top1_only):
                    g_ov2[sp, r_hi] = v2_hi

    @cute.jit
    def _cute_fused_top2_tc128_launch(
        stream: cuda.CUstream,
        g_d1_u32: cute.Tensor,
        g_d2_u32: cute.Tensor,
        g_v2b: cute.Tensor,
        g_oi1: cute.Tensor,
        g_ov1: cute.Tensor,
        g_ov2: cute.Tensor,
        splits: cutlass.Constexpr[int] = 1,
        top1_only: cutlass.Constexpr[bool] = False,
    ):
        B1 = g_d1_u32.shape[0]
        grid_x = (B1 + _TC_BM - 1) // _TC_BM
        _cute_fused_top2_tc128_kernel(
            g_d1_u32, g_d2_u32, g_v2b, g_oi1, g_ov1, g_ov2, splits, top1_only
        ).launch(
            grid=(grid_x, splits, 1),
            block=(_MATCH_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_pnp_msac_kernel(
        g_Rs: cute.Tensor,
        g_ts: cute.Tensor,
        g_pts3d: cute.Tensor,
        g_pts2d: cute.Tensor,
        g_mask: cute.Tensor,
        g_cam: cute.Tensor,
        g_tsq: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """2-pose register-blocked CuTe DSL Brown-Conrady P3P PnP MSAC scoring kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        Rs = slice_batch_view(g_Rs, bidz, 3, batch_shape)
        ts = slice_batch_view(g_ts, bidz, 2, batch_shape)
        pts3d = slice_batch_view(g_pts3d, bidz, 2, batch_shape)
        pts2d = slice_batch_view(g_pts2d, bidz, 2, batch_shape)
        mask = slice_batch_view(g_mask, bidz, 1, batch_shape)
        cam = slice_batch_view(g_cam, bidz, 1, batch_shape)
        tsq_v = slice_batch_view(g_tsq, bidz, 1, batch_shape)
        out = slice_batch_view(g_out, bidz, 1, batch_shape)

        H = Rs.shape[0]
        N = pts3d.shape[0]
        h0 = bidx * _PNP_BH
        tsq = tsq_v[0]

        fx, fy, cx, cy = cam[0], cam[1], cam[2], cam[3]
        k1, k2, p1, p2 = cam[4], cam[5], cam[6], cam[7]
        k3, k4, k5, k6 = cam[8], cam[9], cam[10], cam[11]

        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_PNP_BH, _MSAC_WARPS), stride=(_MSAC_WARPS, 1)), byte_alignment=16
        )

        h_idx0 = h0
        h_idx1 = cutlass.select_(h0 + 1 < H, h0 + 1, H - 1)

        r0_00, r0_01, r0_02, t0_x = Rs[h_idx0, 0, 0], Rs[h_idx0, 0, 1], Rs[h_idx0, 0, 2], ts[h_idx0, 0]
        r0_10, r0_11, r0_12, t0_y = Rs[h_idx0, 1, 0], Rs[h_idx0, 1, 1], Rs[h_idx0, 1, 2], ts[h_idx0, 1]
        r0_20, r0_21, r0_22, t0_z = Rs[h_idx0, 2, 0], Rs[h_idx0, 2, 1], Rs[h_idx0, 2, 2], ts[h_idx0, 2]

        r1_00, r1_01, r1_02, t1_x = Rs[h_idx1, 0, 0], Rs[h_idx1, 0, 1], Rs[h_idx1, 0, 2], ts[h_idx1, 0]
        r1_10, r1_11, r1_12, t1_y = Rs[h_idx1, 1, 0], Rs[h_idx1, 1, 1], Rs[h_idx1, 1, 2], ts[h_idx1, 1]
        r1_20, r1_21, r1_22, t1_z = Rs[h_idx1, 2, 0], Rs[h_idx1, 2, 1], Rs[h_idx1, 2, 2], ts[h_idx1, 2]

        one = cutlass.Float32(1.0)
        two = cutlass.Float32(2.0)
        z_eps = cutlass.Float32(1e-4)
        d_eps = cutlass.Float32(1e-9)
        big = cutlass.Float32(1e12)

        acc0 = cutlass.Float32(0.0)
        acc1 = cutlass.Float32(0.0)

        p2d_base = pts2d.iterator.toint()
        idx = tidx
        while idx < N:
            px = pts3d[idx, 0]
            py = pts3d[idx, 1]
            pz = pts3d[idx, 2]
            pu, pv = ptx_ld_global_nc_v2_f32(p2d_base, cutlass.Int64(idx) * cutlass.Int64(2))
            mv = mask[idx]

            # Pose 0
            cxp = r0_00 * px + r0_01 * py + r0_02 * pz + t0_x
            cyp = r0_10 * px + r0_11 * py + r0_12 * pz + t0_y
            czp = r0_20 * px + r0_21 * py + r0_22 * pz + t0_z
            z_ok = czp > z_eps
            inv_z = ptx_rcp_nr1(cutlass.select_(z_ok, czp, one))
            u = cxp * inv_z
            v = cyp * inv_z
            u2, v2, uv = u * u, v * v, u * v
            r2 = u2 + v2
            r4 = r2 * r2
            r6 = r4 * r2
            den = one + k4 * r2 + k5 * r4 + k6 * r6
            den_s = cutlass.select_(cute.math.absf(den) > d_eps, den, d_eps)
            rad = (one + k1 * r2 + k2 * r4 + k3 * r6) * ptx_rcp_nr1(den_s)
            ud = u * rad + two * p1 * uv + p2 * (r2 + two * u2)
            vd = v * rad + p1 * (r2 + two * v2) + two * p2 * uv
            du = (fx * ud + cx) - pu
            dv = (fy * vd + cy) - pv
            err_sq = cutlass.select_(z_ok, du * du + dv * dv, big)
            acc0 = ptx_fma_f32(cute.arch.fmin(err_sq, tsq), mv, acc0)

            # Pose 1
            cxp = r1_00 * px + r1_01 * py + r1_02 * pz + t1_x
            cyp = r1_10 * px + r1_11 * py + r1_12 * pz + t1_y
            czp = r1_20 * px + r1_21 * py + r1_22 * pz + t1_z
            z_ok = czp > z_eps
            inv_z = ptx_rcp_nr1(cutlass.select_(z_ok, czp, one))
            u = cxp * inv_z
            v = cyp * inv_z
            u2, v2, uv = u * u, v * v, u * v
            r2 = u2 + v2
            r4 = r2 * r2
            r6 = r4 * r2
            den = one + k4 * r2 + k5 * r4 + k6 * r6
            den_s = cutlass.select_(cute.math.absf(den) > d_eps, den, d_eps)
            rad = (one + k1 * r2 + k2 * r4 + k3 * r6) * ptx_rcp_nr1(den_s)
            ud = u * rad + two * p1 * uv + p2 * (r2 + two * u2)
            vd = v * rad + p1 * (r2 + two * v2) + two * p2 * uv
            du = (fx * ud + cx) - pu
            dv = (fy * vd + cy) - pv
            err_sq = cutlass.select_(z_ok, du * du + dv * dv, big)
            acc1 = ptx_fma_f32(cute.arch.fmin(err_sq, tsq), mv, acc1)

            idx = idx + _MSAC_TX

        lane = tidx & 31
        warp = tidx >> 5
        w0 = cute.arch.warp_reduction_sum(acc0)
        w1 = cute.arch.warp_reduction_sum(acc1)
        if lane == 0:
            s_red[0, warp] = w0
            s_red[1, warp] = w1
        cute.arch.sync_threads()
        if tidx < _PNP_BH:
            h_out = h0 + tidx
            if h_out < H:
                out[h_out] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]

    @cute.jit
    def _cute_pnp_msac_launch(
        stream: cuda.CUstream,
        g_Rs: cute.Tensor,
        g_ts: cute.Tensor,
        g_pts3d: cute.Tensor,
        g_pts2d: cute.Tensor,
        g_mask: cute.Tensor,
        g_cam: cute.Tensor,
        g_tsq: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 1)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_out.shape[-1]
        grid_x = (H + _PNP_BH - 1) // _PNP_BH
        _cute_pnp_msac_kernel(
            g_Rs, g_ts, g_pts3d, g_pts2d, g_mask, g_cam, g_tsq, g_out, batch_shape
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_MSAC_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_local_corr_nhwc_kernel(
        g_f0: cute.Tensor,
        g_f1: cute.Tensor,
        g_warp: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        local_radius: cutlass.Constexpr[int],
    ):
        """Warp-per-pixel factorized local correlation kernel (4 pixels/CTA, zero channel padding)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        f0 = slice_batch_view(g_f0, bidz, 4, batch_shape)
        f1 = slice_batch_view(g_f1, bidz, 4, batch_shape)
        warp = slice_batch_view(g_warp, bidz, 4, batch_shape)
        out = slice_batch_view(g_out, bidz, 4, batch_shape)

        B = f0.shape[0]
        H = f0.shape[1]
        W = f0.shape[2]
        C = f0.shape[3]
        side = 2 * local_radius + 1
        side_p1 = 2 * local_radius + 2

        lane = tidx & 31
        w_local = tidx >> 5  # 0..3
        pix = bidx * 4 + w_local
        total_pix = B * H * W

        smem = cmem.SmemAllocator()
        s_prev = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((4, side_p1), stride=(side_p1, 1)), byte_alignment=16
        )
        s_curr = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((4, side_p1), stride=(side_p1, 1)), byte_alignment=16
        )

        if pix < total_pix:
            hw = H * W
            b = pix // hw
            rem = pix - b * hw
            y = rem // W
            x = rem - y * W

            wx = warp[b, y, x, 0]
            wy = warp[b, y, x, 1]
            px = (wx + cutlass.Float32(1.0)) * cutlass.Float32(float(W) * 0.5) - cutlass.Float32(0.5)
            py = (wy + cutlass.Float32(1.0)) * cutlass.Float32(float(H) * 0.5) - cutlass.Float32(0.5)
            px_c = cute.arch.fmax(
                cutlass.Float32(float(-local_radius - 2)),
                cute.arch.fmin(cutlass.Float32(float(W + local_radius + 1)), px),
            )
            py_c = cute.arch.fmax(
                cutlass.Float32(float(-local_radius - 2)),
                cute.arch.fmin(cutlass.Float32(float(H + local_radius + 1)), py),
            )
            px_fl = cute.math.floor(px_c)
            py_fl = cute.math.floor(py_c)
            x0 = cutlass.Int32(px_fl)
            y0 = cutlass.Int32(py_fl)
            lx = px_c - px_fl
            ly = py_c - py_fl
            hx = cutlass.Float32(1.0) - lx
            hy = cutlass.Float32(1.0) - ly
            w00 = hy * hx
            w01 = hy * lx
            w10 = ly * hx
            w11 = ly * lx

            # Preload f0[b, y, x, :] * (1/sqrt(C)) into registers once per pixel (zero f0_scaled HBM copy & 16-36x fewer f0 L1 loads!)
            inv_sqrt_c = cutlass.Float32(1.0 / math.sqrt(float(C)))
            n_chunks = (C + 31) // 32
            if cutlass.const_expr(C <= 512):
                r_f0 = cute.make_rmem_tensor(cute.make_layout((n_chunks,)), cutlass.Float32)
                for ck in cutlass.range_constexpr(n_chunks):
                    c_i = lane + ck * 32
                    if cutlass.const_expr((ck + 1) * 32 <= C):
                        r_f0[ck] = f0[b, y, x, c_i] * inv_sqrt_c
                    else:
                        r_f0[ck] = f0[b, y, x, c_i] * inv_sqrt_c if c_i < C else cutlass.Float32(0.0)

            # Row 0 (oy = -r)
            yy0 = y0 - local_radius
            y_ok0 = (yy0 >= 0) and (yy0 < H)
            yy0c = cutlass.select_(yy0 < 0, cutlass.Int32(0), cutlass.select_(yy0 >= H, cutlass.Int32(H - 1), yy0))
            for ox_i in cutlass.range_constexpr(side_p1):
                xx = x0 + ox_i - local_radius
                in_b = y_ok0 and (xx >= 0) and (xx < W)
                dot = cutlass.Float32(0.0)
                if in_b:
                    acc = cutlass.Float32(0.0)
                    if cutlass.const_expr(C <= 512):
                        for ck in cutlass.range_constexpr(n_chunks):
                            c_i = lane + ck * 32
                            if cutlass.const_expr((ck + 1) * 32 <= C):
                                acc = acc + r_f0[ck] * f1[b, yy0c, xx, c_i]
                            else:
                                if c_i < C:
                                    acc = acc + r_f0[ck] * f1[b, yy0c, xx, c_i]
                    else:
                        c = lane
                        while c < C:
                            acc = acc + (f0[b, y, x, c] * inv_sqrt_c) * f1[b, yy0c, xx, c]
                            c = c + 32
                    dot = cute.arch.warp_reduction_sum(acc)
                if lane == 0:
                    s_prev[w_local, ox_i] = dot

            # Sweep remaining rows dy = 0..side-1
            for dy_i in cutlass.range_constexpr(side):
                yy = y0 + dy_i + 1 - local_radius
                y_ok = (yy >= 0) and (yy < H)
                yyc = cutlass.select_(yy < 0, cutlass.Int32(0), cutlass.select_(yy >= H, cutlass.Int32(H - 1), yy))
                for ox_i in cutlass.range_constexpr(side_p1):
                    xx = x0 + ox_i - local_radius
                    in_b = y_ok and (xx >= 0) and (xx < W)
                    dot = cutlass.Float32(0.0)
                    if in_b:
                        acc = cutlass.Float32(0.0)
                        if cutlass.const_expr(C <= 512):
                            for ck in cutlass.range_constexpr(n_chunks):
                                c_i = lane + ck * 32
                                if cutlass.const_expr((ck + 1) * 32 <= C):
                                    acc = acc + r_f0[ck] * f1[b, yyc, xx, c_i]
                                else:
                                    if c_i < C:
                                        acc = acc + r_f0[ck] * f1[b, yyc, xx, c_i]
                        else:
                            c = lane
                            while c < C:
                                acc = acc + (f0[b, y, x, c] * inv_sqrt_c) * f1[b, yyc, xx, c]
                                c = c + 32
                        dot = cute.arch.warp_reduction_sum(acc)
                    if lane == 0:
                        s_curr[w_local, ox_i] = dot

                if lane == 0:
                    row_base = dy_i * side
                    for dx_i in cutlass.range_constexpr(side):
                        p0 = s_prev[w_local, dx_i]
                        p1 = s_prev[w_local, dx_i + 1]
                        c0 = s_curr[w_local, dx_i]
                        c1 = s_curr[w_local, dx_i + 1]
                        out[b, y, x, row_base + dx_i] = w00 * p0 + w01 * p1 + w10 * c0 + w11 * c1
                    for ox_i in cutlass.range_constexpr(side_p1):
                        s_prev[w_local, ox_i] = s_curr[w_local, ox_i]

    @cute.jit
    def _cute_local_corr_nhwc_launch(
        stream: cuda.CUstream,
        g_f0: cute.Tensor,
        g_f1: cute.Tensor,
        g_warp: cute.Tensor,
        g_out: cute.Tensor,
        local_radius: cutlass.Constexpr[int] = 1,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 4)
        n_batch = batch_size_from_shape(batch_shape)
        B = g_out.shape[-4]
        H = g_out.shape[-3]
        W = g_out.shape[-2]
        total_pix = B * H * W
        grid_x = (total_pix + 3) // 4
        _cute_local_corr_nhwc_kernel(
            g_f0, g_f1, g_warp, g_out, batch_shape, local_radius
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_CORR_TX, 1, 1),
            stream=stream,
        )


def cute_sampson_msac_scores(
    Fs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
) -> jnp.ndarray:
    """Fused 4-hypothesis register-blocked CuTe DSL Sampson MSAC scoring kernel."""
    H = Fs.shape[0]
    N = x1.shape[0]
    mask_f = valid_mask.astype(x1.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=x1.dtype)
    max_cost = jnp.sum(mask_f) * tsq_arr

    f_max = jnp.max(jnp.abs(Fs), axis=(-1, -2))
    f_ok = jnp.all(jnp.isfinite(Fs), axis=(-1, -2)) & (f_max > jnp.asarray(1e-30, dtype=Fs.dtype))
    Fs_norm = jnp.where(
        f_ok[:, None, None],
        Fs / jnp.where(f_ok, f_max, jnp.asarray(1.0, dtype=Fs.dtype))[:, None, None],
        jnp.zeros_like(Fs),
    )

    if (
        has_cute_dsl()
        and not _is_ad_tracing(Fs, x1, x2, thresh_sq)
        and Fs.dtype == jnp.float32
        and x1.dtype == jnp.float32
        and x2.dtype == jnp.float32
        and H >= 1
        and N >= 1
    ):
        tsq_1 = tsq_arr.reshape((1,))
        raw_costs = cute_call(
            _cute_sampson_msac_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((H,), jnp.float32),
        )(Fs_norm, x1, x2, mask_f, tsq_1)
        return jnp.where(f_ok & jnp.isfinite(raw_costs), raw_costs, max_cost)

    # Exact XLA fallback
    ones = jnp.ones((N, 1), dtype=x1.dtype)
    x1h = jnp.concatenate([x1, ones], axis=-1)
    x2h = jnp.concatenate([x2, ones], axis=-1)

    def _score_one(F, ok_f):
        Fx1 = x1h @ F.T
        Ftx2 = x2h @ F
        num = jnp.sum(x2h * Fx1, axis=-1)
        den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
        err_sq = (num * num) / jnp.maximum(den, jnp.asarray(1e-24, dtype=x1.dtype))
        clipped = jnp.where(jnp.isfinite(err_sq) & (err_sq < tsq_arr), err_sq, tsq_arr)
        cost = jnp.sum(jnp.where(valid_mask, clipped, jnp.asarray(0.0, dtype=x1.dtype)))
        return jnp.where(ok_f & jnp.isfinite(cost), cost, max_cost)

    return jax.vmap(_score_one)(Fs_norm, f_ok)


def cute_homography_msac_scores(
    Hs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
) -> jnp.ndarray:
    """Fused 2-hypothesis register-blocked CuTe DSL Homography symmetric transfer MSAC kernel."""
    H = Hs.shape[0]
    N = x1.shape[0]
    mask_f = valid_mask.astype(x1.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=x1.dtype)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(Hs, x1, x2, thresh_sq)
        and Hs.dtype == jnp.float32
        and x1.dtype == jnp.float32
        and x2.dtype == jnp.float32
        and H >= 1
        and N >= 1
    ):
        tsq_1 = tsq_arr.reshape((1,))
        max_cost_1 = jnp.sum(mask_f)[None] * jnp.minimum(tsq_1, jnp.float32(1e12))
        return cute_call(
            _cute_homography_msac_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((H,), jnp.float32),
        )(Hs, x1, x2, mask_f, tsq_1, max_cost_1)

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


def _cute_row_top2(
    sim: jnp.ndarray,
    col_scale: jnp.ndarray,
    col_bias: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    R = sim.shape[0]
    return cute_call(
        _cute_row_top2_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((R,), jnp.int32),
            jax.ShapeDtypeStruct((R,), jnp.float32),
            jax.ShapeDtypeStruct((R,), jnp.float32),
        ),
    )(sim, col_scale, col_bias)


def _cute_col_argmax_val_split(
    sim: jnp.ndarray,
    row_scale: jnp.ndarray,
    row_bias: jnp.ndarray,
    splits: int = 8,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    C = sim.shape[1]
    pi, pv = cute_call(
        _cute_col_argmax_split_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((splits, C), jnp.int32),
            jax.ShapeDtypeStruct((splits, C), jnp.float32),
        ),
        splits=splits,
    )(sim, row_scale, row_bias)
    cols = jnp.arange(C, dtype=jnp.int32)
    best_sp = jnp.argmax(pv, axis=0)
    return pi[best_sp, cols], pv[best_sp, cols]


def _choose_tc_split_n(B1: int, B2: int) -> int:
    """Choose Split-N over ``B2`` to saturate wide GPU grids (108-160 SMs)."""
    n_tiles = (B2 + 63) // 64
    if n_tiles < 4:
        return 1
    m_blocks = (B1 + 63) // 64
    for sp in (8, 4, 2):
        if m_blocks * sp <= 512 and n_tiles >= 2 * sp:
            return sp
    return 1


def _merge_tc_splits(
    pi1: jnp.ndarray,
    pv1: jnp.ndarray,
    pv2: jnp.ndarray,
    *,
    top1_only: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Merge ``(splits, B1)`` Split-N partial Top-2 results with lowest-index tie-breaking."""
    splits = int(pi1.shape[0])
    bi = pi1[0]
    bv1 = pv1[0]
    bv2 = pv2[0]
    for s in range(1, splits):
        sv1 = pv1[s]
        si1 = pi1[s]
        sv2 = pv2[s]
        gt = (sv1 > bv1) | ((sv1 == bv1) & (si1 < bi))
        if not top1_only:
            bv2 = jnp.where(gt, jnp.maximum(bv1, sv2), jnp.maximum(bv2, sv1))
        bv1 = jnp.where(gt, sv1, bv1)
        bi = jnp.where(gt, si1, bi)
    return bi, bv1, bv2


def _cute_row_top2_tc128(
    d1_u32: jnp.ndarray,
    d2_u32: jnp.ndarray,
    v2_bias: jnp.ndarray,
    *,
    top1_only: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    B1 = int(d1_u32.shape[0])
    B2 = int(d2_u32.shape[0])
    splits = _choose_tc_split_n(B1, B2)
    pi1, pv1, pv2 = cute_call(
        _cute_fused_top2_tc128_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((splits, B1), jnp.int32),
            jax.ShapeDtypeStruct((splits, B1), jnp.float32),
            jax.ShapeDtypeStruct((splits, B1), jnp.float32),
        ),
        splits=splits,
        top1_only=top1_only,
    )(d1_u32, d2_u32, v2_bias)
    if splits == 1:
        return pi1[0], pv1[0], pv2[0]
    return _merge_tc_splits(pi1, pv1, pv2, top1_only=top1_only)


def cute_match_descriptors_top2_tensorcore(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    cross_check: bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
    """Zero-HBM FP32-accum Tensor Core ``m16n8k16`` fused Top-2 + mutual cross-check (``D == 128``)."""
    B1, D = int(desc1.shape[0]), int(desc1.shape[1])
    B2 = int(desc2.shape[0])
    if (
        not has_cute_dsl()
        or _is_ad_tracing(desc1, desc2)
        or D != 128
        or B1 < 2
        or B2 < 2
    ):
        return cute_match_descriptors_top2(
            desc1, desc2, valid1, valid2, cross_check=cross_check, use_fp16_tc=True
        )

    d1_16 = desc1.astype(jnp.float16)
    d2_16 = desc2.astype(jnp.float16)
    d1_u32 = jax.lax.bitcast_convert_type(d1_16.reshape(B1, 64, 2), jnp.uint32)
    d2_u32 = jax.lax.bitcast_convert_type(d2_16.reshape(B2, 64, 2), jnp.uint32)
    v2_bias = jnp.where(valid2, jnp.float32(0.0), jnp.float32(-1e9))

    nn12, top1, top2 = _cute_row_top2_tc128(d1_u32, d2_u32, v2_bias, top1_only=False)
    top1 = jnp.where(valid1 & (top1 > jnp.float32(-1e8)), top1, jnp.float32(-2.0))
    top2 = jnp.where(valid1 & (top2 > jnp.float32(-1e8)), top2, jnp.float32(-2.0))
    nn12 = jnp.where(valid1, nn12, jnp.int32(0))

    if cross_check:
        v1_bias = jnp.where(valid1, jnp.float32(0.0), jnp.float32(-1e9))
        nn21_raw, _, _ = _cute_row_top2_tc128(d2_u32, d1_u32, v1_bias, top1_only=True)
        nn21: Optional[jnp.ndarray] = jnp.where(valid2, nn21_raw, jnp.int32(0))
    else:
        nn21 = None
    return nn12, top1, top2, nn21


def cute_match_descriptors_top2(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    cross_check: bool = True,
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray | None]:
    """Single-GEMM / Zero-HBM Tensor Core CuTe DSL descriptor Top-2 + mutual cross-check."""
    prec = (
        jax.lax.DotAlgorithmPreset.F16_F16_F32
        if use_fp16_tc
        else jax.lax.Precision.HIGHEST
    )
    B1, B2 = desc1.shape[0], desc2.shape[0]
    D = desc1.shape[1]

    if (
        has_cute_dsl()
        and not _is_ad_tracing(desc1, desc2)
        and desc1.dtype in (jnp.float16, jnp.float32)
        and desc2.dtype in (jnp.float16, jnp.float32)
        and B1 >= 2
        and B2 >= 2
    ):
        # Zero-HBM FP32-accum m16n8k16 Tensor Core fast path when sim spills L2 (D == 128)
        if (
            (use_fp16_tc or (desc1.dtype == jnp.float16 and desc2.dtype == jnp.float16))
            and D == 128
            and (
                (not cross_check and B1 * B2 >= 2560 * 2560)
                or (cross_check and B1 * B2 >= 4096 * 4096)
            )
        ):
            return cute_match_descriptors_top2_tensorcore(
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
                r_idx, r_v1, r_v2 = _cute_row_top2(sim_s, v2_s, v2_b)
                nn12_a = jax.lax.dynamic_update_slice(st.nn12, r_idx, (r0,))
                t1_a = jax.lax.dynamic_update_slice(st.t1, r_v1, (r0,))
                t2_a = jax.lax.dynamic_update_slice(st.t2, r_v2, (r0,))
                cv_a, ci_a = st.cv, st.ci
                if cross_check:
                    v1_ss = jax.lax.dynamic_slice(v1_s, (r0,), (S_row,))
                    v1_bs = jax.lax.dynamic_slice(v1_b, (r0,), (S_row,))
                    c_i_loc, c_v_loc = _cute_col_argmax_val_split(sim_s, v1_ss, v1_bs, splits=4)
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
            nn12, top1, top2 = _cute_row_top2(sim, v2_s, v2_b)
            if cross_check:
                splits = 16 if B1 >= 2048 else (8 if B1 >= 512 else (4 if B1 >= 16 else 1))
                nn21_raw, _ = _cute_col_argmax_val_split(sim, v1_s, v1_b, splits=splits)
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


def cute_pnp_msac_scores(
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
    """Fused 2-pose register-blocked CuTe DSL P3P PnP MSAC scoring kernel."""
    H = Rs.shape[0]
    N = pts3d.shape[0]
    mask_f = valid_mask.astype(pts3d.dtype)
    tsq_arr = jnp.asarray(thresh_sq, dtype=pts3d.dtype)
    invalid_cost = jnp.sum(mask_f) * tsq_arr + 1.0

    if (
        is_brown_conrady
        and has_cute_dsl()
        and not _is_ad_tracing(Rs, ts, pts3d, pts2d_px, cam_unified, thresh_sq)
        and Rs.dtype == jnp.float32
        and pts3d.dtype == jnp.float32
        and pts2d_px.dtype == jnp.float32
        and cam_unified.dtype == jnp.float32
        and H >= 1
        and N >= 1
    ):
        if cam_unified.shape[0] < 12:
            cam_12 = jnp.pad(cam_unified, (0, 12 - cam_unified.shape[0]))
        else:
            cam_12 = cam_unified[:12]
        tsq_1 = tsq_arr.reshape((1,))
        raw_costs = cute_call(
            _cute_pnp_msac_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((H,), jnp.float32),
        )(Rs, ts, pts3d, pts2d_px, mask_f, cam_12, tsq_1)
        return jnp.where(valids, raw_costs, invalid_cost)

    from pallax.geometry.camera import project_cam_points
    from pallax.geometry.se3 import se3_transform

    def _score_pose(R, t, ok):
        pts_cam = se3_transform(R, t, pts3d)
        proj = project_cam_points(pts_cam, cam_unified)
        err_sq = jnp.sum((proj - pts2d_px) ** 2, axis=-1)
        err_sq = jnp.where((pts_cam[:, 2] > 1e-4) & jnp.isfinite(err_sq), err_sq, 1e12)
        clipped = jnp.where(err_sq < tsq_arr, err_sq, tsq_arr)
        c = jnp.sum(jnp.where(mask_f > 0.5, clipped, 0.0))
        return jnp.where(ok, c, invalid_cost)

    return jax.vmap(_score_pose)(Rs, ts, valids)


def cute_local_correlation_nhwc(
    f0_bhwc: jnp.ndarray,
    f1_bhwc: jnp.ndarray,
    warp_bhw2: jnp.ndarray,
    local_radius: int,
    *,
    nhwc: bool = True,
    use_mosaic_kernel: Optional[bool] = None,
) -> jnp.ndarray:
    """Warp-per-pixel factorized local correlation for RoMa v2 via CuTe DSL."""
    B, H, W, C = f0_bhwc.shape
    r = int(local_radius)
    side = 2 * r + 1
    side_p1 = 2 * r + 2
    K = side * side

    want_custom = (
        ((B * H * W >= 4096) if use_mosaic_kernel is None else bool(use_mosaic_kernel))
        and not _is_ad_tracing(f0_bhwc, f1_bhwc, warp_bhw2)
    )
    if (
        want_custom
        and has_cute_dsl()
        and f0_bhwc.dtype == jnp.float32
        and f1_bhwc.dtype == jnp.float32
        and warp_bhw2.dtype == jnp.float32
        and 1 <= r <= 4
        and C >= 1
    ):
        out_nhwc = cute_call(
            _cute_local_corr_nhwc_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((B, H, W, K), jnp.float32),
            local_radius=r,
        )(f0_bhwc, f1_bhwc, warp_bhw2)
        return out_nhwc if nhwc else jnp.transpose(out_nhwc, (0, 3, 1, 2))

    # Exact factorized XLA fallback
    f0_scaled = f0_bhwc.astype(jnp.float32) * jnp.float32(1.0 / math.sqrt(float(C)))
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


__all__ = [
    "cute_homography_msac_scores",
    "cute_local_correlation_nhwc",
    "cute_match_descriptors_top2",
    "cute_match_descriptors_top2_tensorcore",
    "cute_pnp_msac_scores",
    "cute_sampson_msac_scores",
]

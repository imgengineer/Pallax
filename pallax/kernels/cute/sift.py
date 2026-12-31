"""NVIDIA CuTe DSL GPU kernels for SIFT pyramids, DoG extrema, orientation, and descriptors.

All kernels use ``cutlass.cute`` + ``cutlass.jax.cutlass_call`` with:
  - Zero extra HBM padding copies (in-kernel edge clamping and bounds predicates)
  - Full ``jax.jit`` + ``jax.vmap`` (``vmap_method="expand_dims"``) + CUDA Graph support
  - Automatic exact XLA fallbacks on CPU, ``sm_75``, autodiff traces, or missing ``cutlass``
"""

from __future__ import annotations

import math
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic.sift import (
    _extract_sift_orientation_peaks,
    _xla_separable_blur_2d,
    build_sift_descriptor_cell_tables,
)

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
    from .runtime import ptx_red_shared_add_f32, slice_batch_view

    _BLUR_TX = 128
    _BLUR_MAX_SMEM_R = 64
    _DOG_TX = 128
    _ORI_TX = 128
    _ORI_WARPS = 4
    _DESC_TX = 128

    @cute.kernel
    def _cute_blur_1d_h_kernel(
        g_src: cute.Tensor,
        g_w: cute.Tensor,
        g_dst: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        src = slice_batch_view(g_src, bidz, 2, batch_shape)
        w = slice_batch_view(g_w, bidz, 1, batch_shape)
        dst = slice_batch_view(g_dst, bidz, 2, batch_shape)

        H = dst.shape[0]
        W = dst.shape[1]
        k_len = w.shape[0]
        r = k_len // 2

        smem = cmem.SmemAllocator()
        s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout((k_len,)), byte_alignment=16)

        # Load filter weights into SMEM
        i_w = tidx
        while i_w < k_len:
            s_w[i_w] = w[i_w]
            i_w = i_w + _BLUR_TX

        row = bidy
        base_x = bidx * _BLUR_TX

        if cutlass.const_expr(r <= _BLUR_MAX_SMEM_R):
            tile_w = _BLUR_TX + 2 * r
            s_row = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((tile_w,)), byte_alignment=16
            )
            if row < H:
                p = tidx
                while p < tile_w:
                    gx = base_x + p - r
                    if gx < 0:
                        gx = cutlass.Int32(0)
                    elif gx >= W:
                        gx = cutlass.Int32(W - 1)
                    s_row[p] = src[row, gx]
                    p = p + _BLUR_TX
            cute.arch.sync_threads()

            gx_out = base_x + tidx
            if row < H and gx_out < W:
                acc = cutlass.Float32(0.0)
                for tap in cutlass.range(k_len):
                    acc = acc + s_w[tap] * s_row[tidx + tap]
                dst[row, gx_out] = acc
        else:
            cute.arch.sync_threads()
            gx_out = base_x + tidx
            if row < H and gx_out < W:
                acc = cutlass.Float32(0.0)
                for tap in cutlass.range(k_len):
                    gx = gx_out + tap - r
                    if gx < 0:
                        gx = cutlass.Int32(0)
                    elif gx >= W:
                        gx = cutlass.Int32(W - 1)
                    acc = acc + s_w[tap] * src[row, gx]
                dst[row, gx_out] = acc

    @cute.jit
    def _cute_blur_1d_h_launch(
        stream: cuda.CUstream,
        g_src: cute.Tensor,
        g_w: cute.Tensor,
        g_dst: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_dst, 2)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_dst.shape[-2]
        W = g_dst.shape[-1]
        grid_x = (W + _BLUR_TX - 1) // _BLUR_TX
        _cute_blur_1d_h_kernel(g_src, g_w, g_dst, batch_shape).launch(
            grid=(grid_x, H, n_batch),
            block=(_BLUR_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_blur_1d_v4_kernel(
        g_src: cute.Tensor,
        g_w: cute.Tensor,
        g_dst: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """4-row register-blocked vertical 1D convolution with zero HBM padding copies."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        src = slice_batch_view(g_src, bidz, 2, batch_shape)
        w = slice_batch_view(g_w, bidz, 1, batch_shape)
        dst = slice_batch_view(g_dst, bidz, 2, batch_shape)

        H = dst.shape[0]
        W = dst.shape[1]
        k_len = w.shape[0]
        r = k_len // 2

        smem = cmem.SmemAllocator()
        # Pad weights in SMEM by 3 zeros on each side for branchless 4-row reuse
        s_w = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((k_len + 6,)), byte_alignment=16
        )
        i_w = tidx
        while i_w < k_len + 6:
            if i_w >= 3 and i_w < k_len + 3:
                s_w[i_w] = w[i_w - 3]
            else:
                s_w[i_w] = cutlass.Float32(0.0)
            i_w = i_w + _BLUR_TX
        cute.arch.sync_threads()

        gx = bidx * _BLUR_TX + tidx
        y0 = bidy * 4
        if gx < W:
            a0 = cutlass.Float32(0.0)
            a1 = cutlass.Float32(0.0)
            a2 = cutlass.Float32(0.0)
            a3 = cutlass.Float32(0.0)
            for idx in cutlass.range(k_len + 3):
                gy = y0 + idx - r
                if gy < 0:
                    gy = cutlass.Int32(0)
                elif gy >= H:
                    gy = cutlass.Int32(H - 1)
                v = src[gy, gx]
                a0 = a0 + s_w[idx + 3] * v
                a1 = a1 + s_w[idx + 2] * v
                a2 = a2 + s_w[idx + 1] * v
                a3 = a3 + s_w[idx] * v
            if y0 < H:
                dst[y0, gx] = a0
            if y0 + 1 < H:
                dst[y0 + 1, gx] = a1
            if y0 + 2 < H:
                dst[y0 + 2, gx] = a2
            if y0 + 3 < H:
                dst[y0 + 3, gx] = a3

    @cute.jit
    def _cute_blur_1d_v4_launch(
        stream: cuda.CUstream,
        g_src: cute.Tensor,
        g_w: cute.Tensor,
        g_dst: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_dst, 2)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_dst.shape[-2]
        W = g_dst.shape[-1]
        grid_x = (W + _BLUR_TX - 1) // _BLUR_TX
        grid_y = (H + 3) // 4
        _cute_blur_1d_v4_kernel(g_src, g_w, g_dst, batch_shape).launch(
            grid=(grid_x, grid_y, n_batch),
            block=(_BLUR_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_dog_extrema_3d_kernel(
        g_dog: cute.Tensor,
        g_thresh: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """4-row SMEM-cached single-pass 26-neighbor 3D DoG extrema detector."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        S = g_out.shape[-3]
        batch_idx = bidz // S
        s = bidz - batch_idx * S

        dog = slice_batch_view(g_dog, batch_idx, 3, batch_shape)
        thresh_v = slice_batch_view(g_thresh, batch_idx, 1, batch_shape)
        out = slice_batch_view(g_out, batch_idx, 3, batch_shape)

        H_in = out.shape[1]
        W_in = out.shape[2]
        H = dog.shape[1]
        W = dog.shape[2]

        # SMEM tile: 3 scales x 6 rows x 130 cols = 9,360 bytes (coalesced loads, zero bank conflicts)
        smem = cmem.SmemAllocator()
        s_tile = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout((3, 6, _DOG_TX + 2), stride=(6 * (_DOG_TX + 2), _DOG_TX + 2, 1)),
            byte_alignment=16,
        )

        y0 = bidy * 4
        bx = bidx * _DOG_TX
        for ds in cutlass.range_constexpr(3):
            sc = s + ds
            for r_off in cutlass.range_constexpr(6):
                gy = y0 + r_off
                if gy >= H:
                    gy = cutlass.Int32(H - 1)
                gx = bx + tidx
                if gx >= W:
                    gx = cutlass.Int32(W - 1)
                s_tile[ds, r_off, tidx] = dog[sc, gy, gx]
                if tidx < 2:
                    gx2 = bx + _DOG_TX + tidx
                    if gx2 >= W:
                        gx2 = cutlass.Int32(W - 1)
                    s_tile[ds, r_off, _DOG_TX + tidx] = dog[sc, gy, gx2]
        cute.arch.sync_threads()

        ox = bx + tidx
        if ox < W_in:
            thresh = thresh_v[0]
            tx = tidx + 1
            for k in cutlass.range_constexpr(4):
                oy = y0 + k
                if oy < H_in:
                    r = k + 1
                    c = s_tile[1, r, tx]
                    abs_c = cute.math.absf(c)
                    is_ext = cutlass.Uint8(0)
                    if abs_c > thresh:
                        # 26-neighbor max & min over s-1 (ds=0), s (ds=1), s+1 (ds=2)
                        nb_max = cutlass.Float32(-1e38)
                        nb_min = cutlass.Float32(1e38)
                        for ds in cutlass.range_constexpr(3):
                            for dr in cutlass.range_constexpr(3):
                                rr = r + dr - 1
                                for dc in cutlass.range_constexpr(3):
                                    if cutlass.const_expr(not (ds == 1 and dr == 1 and dc == 1)):
                                        v = s_tile[ds, rr, tx + dc - 1]
                                        nb_max = cute.arch.fmax(nb_max, v)
                                        nb_min = cute.arch.fmin(nb_min, v)
                        is_max = (c > cutlass.Float32(0.0)) and (c > nb_max)
                        is_min = (c < cutlass.Float32(0.0)) and (c < nb_min)
                        if is_max or is_min:
                            is_ext = cutlass.Uint8(1)
                    out[s, oy, ox] = is_ext

    @cute.jit
    def _cute_dog_extrema_3d_launch(
        stream: cuda.CUstream,
        g_dog: cute.Tensor,
        g_thresh: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 3)
        n_batch = batch_size_from_shape(batch_shape)
        S = g_out.shape[-3]
        H_in = g_out.shape[-2]
        W_in = g_out.shape[-1]
        grid_x = (W_in + _DOG_TX - 1) // _DOG_TX
        grid_y = (H_in + 3) // 4
        _cute_dog_extrema_3d_kernel(g_dog, g_thresh, g_out, batch_shape).launch(
            grid=(grid_x, grid_y, n_batch * S),
            block=(_DOG_TX, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _ori_warp_top2(
        v1: cutlass.Float32,
        i1: cutlass.Int32,
        v2: cutlass.Float32,
        i2: cutlass.Int32,
    ):
        """Warp-wide exact Top-2 (val, idx) reduction matching jnp.argmax tie-breaking."""
        for step in cutlass.range_constexpr(5):
            off = 16 >> step
            ov1 = cute.arch.shuffle_sync_bfly(v1, offset=off)
            oi1 = cute.arch.shuffle_sync_bfly(i1, offset=off)
            ov2 = cute.arch.shuffle_sync_bfly(v2, offset=off)
            oi2 = cute.arch.shuffle_sync_bfly(i2, offset=off)
            take_o = (ov1 > v1) or ((ov1 == v1) and (oi1 < i1))
            nv1 = cutlass.select_(take_o, ov1, v1)
            ni1 = cutlass.select_(take_o, oi1, i1)
            # Runner-up candidates: if take_o, max(self v1, other v2); else max(self v2, other v1)
            c1v = cutlass.select_(take_o, v1, v2)
            c1i = cutlass.select_(take_o, i1, i2)
            c2v = cutlass.select_(take_o, ov2, ov1)
            c2i = cutlass.select_(take_o, oi2, oi1)
            take_c2 = (c2v > c1v) or ((c2v == c1v) and (c2i < c1i))
            v2 = cutlass.select_(take_c2, c2v, c1v)
            i2 = cutlass.select_(take_c2, c2i, c1i)
            v1 = nv1
            i1 = ni1
        return v1, i1, v2, i2

    @cute.kernel
    def _cute_sift_ori_peaks_kernel(
        g_b0: cute.Tensor,
        g_w0: cute.Tensor,
        g_w1: cute.Tensor,
        g_ok: cute.Tensor,
        g_oris: cute.Tensor,
        g_valid: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Warp-per-keypoint 36-bin orientation histogram + parallel 2x smooth + warp Top-2 peaks.

        Each 32-lane warp owns 1 keypoint (4 keypoints per 128-thread CTA): reads ``(K, P)``
        100% coalesced along ``P`` directly from GMEM into a tiny ``(4, 36)`` SMEM histogram
        (1.15 KB total SMEM/CTA -> 100% SM occupancy), runs parallel 2x circular smoothing
        and warp-butterfly Top-2 parabolic peak interpolation entirely on-chip.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, bidz = cute.arch.block_idx()

        b0_t = slice_batch_view(g_b0, bidz, 2, batch_shape)
        w0_t = slice_batch_view(g_w0, bidz, 2, batch_shape)
        w1_t = slice_batch_view(g_w1, bidz, 2, batch_shape)
        ok_t = slice_batch_view(g_ok, bidz, 1, batch_shape)
        oris_t = slice_batch_view(g_oris, bidz, 2, batch_shape)
        valid_t = slice_batch_view(g_valid, bidz, 2, batch_shape)

        K = b0_t.shape[0]
        P = b0_t.shape[1]

        warp = tidx >> 5
        lane = tidx & 31
        k_my = bidx * _ORI_WARPS + warp

        smem = cmem.SmemAllocator()
        # Tiny 1.15 KB SMEM per CTA (4 warps x 36 bins x 2 buffers)
        s_h0 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_ORI_WARPS, 36), stride=(36, 1)), byte_alignment=16
        )
        s_h1 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_ORI_WARPS, 36), stride=(36, 1)), byte_alignment=16
        )

        if k_my < K:
            s_h0[warp, lane] = cutlass.Float32(0.0)
            if lane < 4:
                s_h0[warp, lane + 32] = cutlass.Float32(0.0)
            cute.arch.sync_warp()

            h0_warp_addr = cutlass.Int32(s_h0.iterator.toint()) + warp * cutlass.Int32(36 * 4)
            p = lane
            while p < P:
                bv0 = b0_t[k_my, p]
                wv0 = w0_t[k_my, p]
                wv1 = w1_t[k_my, p]
                bv1 = cutlass.select_(bv0 == cutlass.Int32(35), cutlass.Int32(0), bv0 + cutlass.Int32(1))
                ptx_red_shared_add_f32(h0_warp_addr, bv0, wv0)
                ptx_red_shared_add_f32(h0_warp_addr, bv1, wv1)
                p = p + 32
            cute.arch.sync_warp()

            inv3 = cutlass.Float32(1.0 / 3.0)
            # Parallel 2x circular smooth across all 32 lanes (bins 0..31 + lanes 0..3 handle 32..35)
            bm_a = cutlass.select_(lane == 0, cutlass.Int32(35), lane - 1)
            bp_a = lane + 1
            s_h1[warp, lane] = (s_h0[warp, bm_a] + s_h0[warp, lane] + s_h0[warp, bp_a]) * inv3
            if lane < 4:
                b_hi = lane + 32
                bp_b = cutlass.select_(b_hi == 35, cutlass.Int32(0), b_hi + 1)
                s_h1[warp, b_hi] = (s_h0[warp, b_hi - 1] + s_h0[warp, b_hi] + s_h0[warp, bp_b]) * inv3
            cute.arch.sync_warp()

            s_h0[warp, lane] = (s_h1[warp, bm_a] + s_h1[warp, lane] + s_h1[warp, bp_a]) * inv3
            if lane < 4:
                b_hi = lane + 32
                bp_b = cutlass.select_(b_hi == 35, cutlass.Int32(0), b_hi + 1)
                s_h0[warp, b_hi] = (s_h1[warp, b_hi - 1] + s_h1[warp, b_hi] + s_h1[warp, bp_b]) * inv3
            cute.arch.sync_warp()

            # Parallel local-maximum detection & warp butterfly Top-2
            neg1 = cutlass.Float32(-1.0)
            hc_a = s_h0[warp, lane]
            is_pk_a = (hc_a > s_h0[warp, bm_a]) and (hc_a >= s_h0[warp, bp_a])
            v1 = cutlass.select_(is_pk_a, hc_a, neg1)
            i1 = lane
            v2 = neg1
            i2 = cutlass.Int32(0)

            if lane < 4:
                b_hi = lane + 32
                bp_b = cutlass.select_(b_hi == 35, cutlass.Int32(0), b_hi + 1)
                hc_b = s_h0[warp, b_hi]
                is_pk_b = (hc_b > s_h0[warp, b_hi - 1]) and (hc_b >= s_h0[warp, bp_b])
                pv_b = cutlass.select_(is_pk_b, hc_b, neg1)
                if pv_b > v1:
                    v2 = v1
                    i2 = i1
                    v1 = pv_b
                    i1 = b_hi
                elif pv_b > v2:
                    v2 = pv_b
                    i2 = b_hi

            v_top0, b_top0, v_top1, b_top1 = _ori_warp_top2(v1, i1, v2, i2)

            if lane == 0:
                # Match jnp.argmax fallback (bin 0) if no positive peak exists
                if v_top0 < cutlass.Float32(0.0):
                    b_top0 = cutlass.Int32(0)
                if v_top1 < cutlass.Float32(0.0):
                    b_top1 = cutlass.Int32(0)

                two_pi_36 = cutlass.Float32(2.0 * math.pi / 36.0)
                pi_f = cutlass.Float32(math.pi)
                two_pi = cutlass.Float32(2.0 * math.pi)

                # Peak 0 parabolic interpolation
                bm0 = cutlass.select_(b_top0 == cutlass.Int32(0), cutlass.Int32(35), b_top0 - cutlass.Int32(1))
                bp0 = cutlass.select_(b_top0 == cutlass.Int32(35), cutlass.Int32(0), b_top0 + cutlass.Int32(1))
                hl0 = s_h0[warp, bm0]
                hc0 = s_h0[warp, b_top0]
                hr0 = s_h0[warp, bp0]
                den0 = hl0 - cutlass.Float32(2.0) * hc0 + hr0
                ok_d0 = cute.math.absf(den0) > cutlass.Float32(1e-9)
                d0 = cutlass.select_(
                    ok_d0,
                    cutlass.Float32(0.5) * (hl0 - hr0) / cutlass.select_(ok_d0, den0, cutlass.Float32(1.0)),
                    cutlass.Float32(0.0),
                )
                d0 = cute.arch.fmax(cutlass.Float32(-0.5), cute.arch.fmin(cutlass.Float32(0.5), d0))
                pos0 = cutlass.Float32(b_top0) + d0
                if pos0 < cutlass.Float32(0.0):
                    pos0 = pos0 + cutlass.Float32(36.0)
                elif pos0 >= cutlass.Float32(36.0):
                    pos0 = pos0 - cutlass.Float32(36.0)
                ang0 = pos0 * two_pi_36
                ori0 = cutlass.select_(ang0 > pi_f, ang0 - two_pi, ang0)

                # Peak 1 parabolic interpolation
                bm1 = cutlass.select_(b_top1 == cutlass.Int32(0), cutlass.Int32(35), b_top1 - cutlass.Int32(1))
                bp1 = cutlass.select_(b_top1 == cutlass.Int32(35), cutlass.Int32(0), b_top1 + cutlass.Int32(1))
                hl1 = s_h0[warp, bm1]
                hc1 = s_h0[warp, b_top1]
                hr1 = s_h0[warp, bp1]
                den1 = hl1 - cutlass.Float32(2.0) * hc1 + hr1
                ok_d1 = cute.math.absf(den1) > cutlass.Float32(1e-9)
                d1 = cutlass.select_(
                    ok_d1,
                    cutlass.Float32(0.5) * (hl1 - hr1) / cutlass.select_(ok_d1, den1, cutlass.Float32(1.0)),
                    cutlass.Float32(0.0),
                )
                d1 = cute.arch.fmax(cutlass.Float32(-0.5), cute.arch.fmin(cutlass.Float32(0.5), d1))
                pos1 = cutlass.Float32(b_top1) + d1
                if pos1 < cutlass.Float32(0.0):
                    pos1 = pos1 + cutlass.Float32(36.0)
                elif pos1 >= cutlass.Float32(36.0):
                    pos1 = pos1 - cutlass.Float32(36.0)
                ang1 = pos1 * two_pi_36
                ori1 = cutlass.select_(ang1 > pi_f, ang1 - two_pi, ang1)

                ok_in = ok_t[k_my] != cutlass.Uint8(0)
                ok0 = ok_in and (v_top0 > cutlass.Float32(0.0))
                ok1 = ok0 and (v_top1 >= cutlass.Float32(0.8) * v_top0)

                oris_t[k_my, 0] = ori0
                oris_t[k_my, 1] = ori1
                valid_t[k_my, 0] = cutlass.select_(ok0, cutlass.Uint8(1), cutlass.Uint8(0))
                valid_t[k_my, 1] = cutlass.select_(ok1, cutlass.Uint8(1), cutlass.Uint8(0))

    @cute.jit
    def _cute_sift_ori_peaks_launch(
        stream: cuda.CUstream,
        g_b0: cute.Tensor,
        g_w0: cute.Tensor,
        g_w1: cute.Tensor,
        g_ok: cute.Tensor,
        g_oris: cute.Tensor,
        g_valid: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_oris, 2)
        n_batch = batch_size_from_shape(batch_shape)
        K = g_oris.shape[-2]
        grid_x = (K + _ORI_WARPS - 1) // _ORI_WARPS
        _cute_sift_ori_peaks_kernel(
            g_b0, g_w0, g_w1, g_ok, g_oris, g_valid, batch_shape
        ).launch(
            grid=(grid_x, 1, n_batch),
            block=(_ORI_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_sift_desc_hist_128_kernel(
        g_bo0: cute.Tensor,
        g_m0: cute.Tensor,
        g_m1: cute.Tensor,
        g_pidx: cute.Tensor,
        g_wsp: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Spatial-cell coalesced 128-D SIFT descriptor histogram (8 regs/thread)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        bo0_t = slice_batch_view(g_bo0, bidz, 2, batch_shape)
        m0_t = slice_batch_view(g_m0, bidz, 2, batch_shape)
        m1_t = slice_batch_view(g_m1, bidz, 2, batch_shape)
        pidx_t = slice_batch_view(g_pidx, bidz, 2, batch_shape)
        wsp_t = slice_batch_view(g_wsp, bidz, 2, batch_shape)
        out_t = slice_batch_view(g_out, bidz, 2, batch_shape)

        K = out_t.shape[1]
        cell = bidy

        smem = cmem.SmemAllocator()
        s_pidx = smem.allocate_tensor(cutlass.Int32, cute.make_layout((64,)), byte_alignment=16)
        s_wsp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), byte_alignment=16)
        if tidx < 64:
            s_pidx[tidx] = pidx_t[cell, tidx]
            s_wsp[tidx] = wsp_t[cell, tidx]
        cute.arch.sync_threads()

        k = bidx * _DESC_TX + tidx
        if k < K:
            z = cutlass.Float32(0.0)
            h0 = z
            h1 = z
            h2 = z
            h3 = z
            h4 = z
            h5 = z
            h6 = z
            h7 = z

            for i in cutlass.range(64):
                p_idx = s_pidx[i]
                w_sp = s_wsp[i]
                b0 = bo0_t[p_idx, k]
                w0 = m0_t[p_idx, k] * w_sp
                w1 = m1_t[p_idx, k] * w_sp
                b1 = cutlass.select_(b0 == cutlass.Int32(7), cutlass.Int32(0), b0 + cutlass.Int32(1))

                h0 = h0 + cutlass.select_(b0 == cutlass.Int32(0), w0, z) + cutlass.select_(b1 == cutlass.Int32(0), w1, z)
                h1 = h1 + cutlass.select_(b0 == cutlass.Int32(1), w0, z) + cutlass.select_(b1 == cutlass.Int32(1), w1, z)
                h2 = h2 + cutlass.select_(b0 == cutlass.Int32(2), w0, z) + cutlass.select_(b1 == cutlass.Int32(2), w1, z)
                h3 = h3 + cutlass.select_(b0 == cutlass.Int32(3), w0, z) + cutlass.select_(b1 == cutlass.Int32(3), w1, z)
                h4 = h4 + cutlass.select_(b0 == cutlass.Int32(4), w0, z) + cutlass.select_(b1 == cutlass.Int32(4), w1, z)
                h5 = h5 + cutlass.select_(b0 == cutlass.Int32(5), w0, z) + cutlass.select_(b1 == cutlass.Int32(5), w1, z)
                h6 = h6 + cutlass.select_(b0 == cutlass.Int32(6), w0, z) + cutlass.select_(b1 == cutlass.Int32(6), w1, z)
                h7 = h7 + cutlass.select_(b0 == cutlass.Int32(7), w0, z) + cutlass.select_(b1 == cutlass.Int32(7), w1, z)

            base_out = cell * 8
            out_t[base_out + 0, k] = h0
            out_t[base_out + 1, k] = h1
            out_t[base_out + 2, k] = h2
            out_t[base_out + 3, k] = h3
            out_t[base_out + 4, k] = h4
            out_t[base_out + 5, k] = h5
            out_t[base_out + 6, k] = h6
            out_t[base_out + 7, k] = h7

    @cute.jit
    def _cute_sift_desc_hist_128_launch(
        stream: cuda.CUstream,
        g_bo0: cute.Tensor,
        g_m0: cute.Tensor,
        g_m1: cute.Tensor,
        g_pidx: cute.Tensor,
        g_wsp: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 2)
        n_batch = batch_size_from_shape(batch_shape)
        K = g_out.shape[-1]
        grid_x = (K + _DESC_TX - 1) // _DESC_TX
        _cute_sift_desc_hist_128_kernel(
            g_bo0, g_m0, g_m1, g_pidx, g_wsp, g_out, batch_shape
        ).launch(
            grid=(grid_x, 16, n_batch),
            block=(_DESC_TX, 1, 1),
            stream=stream,
        )


def cute_blur_1d_horizontal_dynamic(img_2d: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight SMEM-tiled CuTe DSL horizontal 1D edge-clamped convolution."""
    H, W = img_2d.shape
    w_f32 = w_1d.astype(jnp.float32)
    if (
        has_cute_dsl()
        and not _is_ad_tracing(img_2d, w_1d)
        and img_2d.dtype == jnp.float32
        and img_2d.ndim == 2
        and H >= 1
        and W >= 1
    ):
        return cute_call(
            _cute_blur_1d_h_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((H, W), jnp.float32),
        )(img_2d, w_f32)
    r = int(w_f32.shape[0]) // 2
    x_p = jnp.pad(img_2d, ((0, 0), (r, r)), mode="edge")[None, :, :, None]
    out = jax.lax.conv_general_dilated(
        x_p,
        w_f32.astype(img_2d.dtype)[None, :, None, None],
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return out[0, :, :, 0]


def cute_blur_1d_vertical_dynamic(img_2d: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight 4-row register-blocked CuTe DSL vertical 1D edge-clamped convolution."""
    H, W = img_2d.shape
    w_f32 = w_1d.astype(jnp.float32)
    if (
        has_cute_dsl()
        and not _is_ad_tracing(img_2d, w_1d)
        and img_2d.dtype == jnp.float32
        and img_2d.ndim == 2
        and H >= 1
        and W >= 1
    ):
        return cute_call(
            _cute_blur_1d_v4_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((H, W), jnp.float32),
        )(img_2d, w_f32)
    r = int(w_f32.shape[0]) // 2
    x_p = jnp.pad(img_2d, ((r, r), (0, 0)), mode="edge")[None, :, :, None]
    out = jax.lax.conv_general_dilated(
        x_p,
        w_f32.astype(img_2d.dtype)[:, None, None, None],
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return out[0, :, :, 0]


def cute_blur_1d_horizontal(img_2d: jnp.ndarray, weights: Tuple[float, ...]) -> jnp.ndarray:
    """Static-weight CuTe DSL horizontal 1D convolution."""
    return cute_blur_1d_horizontal_dynamic(img_2d, jnp.asarray(weights, dtype=jnp.float32))


def cute_blur_1d_vertical(img_2d: jnp.ndarray, weights: Tuple[float, ...]) -> jnp.ndarray:
    """Static-weight 4-row register-blocked CuTe DSL vertical 1D convolution."""
    return cute_blur_1d_vertical_dynamic(img_2d, jnp.asarray(weights, dtype=jnp.float32))


def cute_separable_blur_2d_dynamic(img: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight 2D separable Gaussian blur via CuTe DSL (auto-fallback to XLA)."""
    if (
        has_cute_dsl()
        and not _is_ad_tracing(img, w_1d)
        and img.dtype == jnp.float32
        and img.ndim == 2
        and img.shape[0] >= 16
        and img.shape[1] >= 16
    ):
        tmp = cute_blur_1d_horizontal_dynamic(img, w_1d)
        return cute_blur_1d_vertical_dynamic(tmp, w_1d)
    return _xla_separable_blur_2d(img, w_1d)


def cute_separable_blur_2d(img: jnp.ndarray, sigma: float, truncate: float = 3.0) -> jnp.ndarray:
    """2D separable Gaussian blur via CuTe DSL (auto-fallback to XLA)."""
    if sigma < 1e-4:
        return img
    radius = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k = k / np.sum(k)
    w_1d = jnp.asarray(k, dtype=img.dtype)
    if (
        has_cute_dsl()
        and not _is_ad_tracing(img)
        and img.dtype == jnp.float32
        and img.ndim == 2
        and img.shape[0] >= 16
        and img.shape[1] >= 16
    ):
        tmp = cute_blur_1d_horizontal_dynamic(img, w_1d)
        return cute_blur_1d_vertical_dynamic(tmp, w_1d)
    return _xla_separable_blur_2d(img, w_1d)


def cute_dog_extrema_3d(dog: jnp.ndarray, peak_thresh_pre: float) -> jnp.ndarray:
    """Single-pass SMEM-tiled CuTe DSL 26-neighbor 3D DoG extrema detector with fused threshold."""
    L, H, W = dog.shape
    S = L - 2
    H_in, W_in = H - 2, W - 2

    if (
        has_cute_dsl()
        and not _is_ad_tracing(dog, peak_thresh_pre)
        and dog.dtype == jnp.float32
        and S >= 1
        and H_in >= 8
        and W_in >= 16
    ):
        thresh_arr = jnp.asarray([peak_thresh_pre], dtype=jnp.float32)
        mask_u8 = cute_call(
            _cute_dog_extrema_3d_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((S, H_in, W_in), jnp.uint8),
        )(dog, thresh_arr)
        return mask_u8 != jnp.uint8(0)

    # Exact XLA fallback
    center = dog[1 : S + 1, 1:-1, 1:-1]
    max_2d = jax.lax.reduce_window(
        dog, -jnp.inf, jax.lax.max, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    min_2d = jax.lax.reduce_window(
        dog, jnp.inf, jax.lax.min, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    is_max = (center > peak_thresh_pre) & (center > max_2d[0:S]) & (center > max_2d[2 : S + 2])
    is_min = (center < -peak_thresh_pre) & (center < min_2d[0:S]) & (center < min_2d[2 : S + 2])
    for dy in (-1, 0, 1):
        y_slice = slice(1 + dy, H - 1 + dy)
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = dog[1 : S + 1, y_slice, slice(1 + dx, W - 1 + dx)]
            is_max = is_max & (center > nb)
            is_min = is_min & (center < nb)
    return is_max | is_min


def cute_sift_orientation_hist_peaks(
    b0: jnp.ndarray,
    w0: jnp.ndarray,
    w1: jnp.ndarray,
    ok: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fused zero-atomic CuTe DSL 36-bin SIFT orientation histogram + 2x smooth + top-2 peaks."""
    K, P = b0.shape
    if K == 0:
        return jnp.zeros((0, 2), dtype=jnp.float32), jnp.zeros((0, 2), dtype=bool)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(w0, w1)
        and b0.dtype == jnp.int32
        and w0.dtype == jnp.float32
        and w1.dtype == jnp.float32
        and P >= 1
    ):
        ok_u8 = ok.astype(jnp.uint8)
        oris, valid_u8 = cute_call(
            _cute_sift_ori_peaks_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((K, 2), jnp.float32),
                jax.ShapeDtypeStruct((K, 2), jnp.uint8),
            ),
        )(b0, w0, w1, ok_u8)
        return oris, valid_u8 != jnp.uint8(0)

    def _one_hist(b0_k, w0_k, w1_k):
        b1_k = (b0_k + 1) % 36
        return (
            jnp.zeros((36,), dtype=jnp.float32)
            .at[b0_k]
            .add(w0_k)
            .at[b1_k]
            .add(w1_k)
        )

    hist_k36 = jax.vmap(_one_hist)(b0, w0, w1)
    return _extract_sift_orientation_peaks(hist_k36.T, ok)


def cute_sift_descriptor_hist_128(
    bo0: jnp.ndarray,
    m0: jnp.ndarray,
    m1: jnp.ndarray,
    cell_pidx: jnp.ndarray,
    cell_wsp: jnp.ndarray,
) -> jnp.ndarray:
    """Spatial-cell coalesced CuTe DSL 128-D SIFT descriptor histogram."""
    K = bo0.shape[1]
    if K == 0:
        return jnp.zeros((128, 0), dtype=jnp.float32)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(m0, m1, cell_wsp)
        and bo0.dtype == jnp.int32
        and m0.dtype == jnp.float32
        and m1.dtype == jnp.float32
        and cell_pidx.dtype == jnp.int32
        and cell_wsp.dtype == jnp.float32
        and K >= 1
    ):
        return cute_call(
            _cute_sift_desc_hist_128_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((128, K), jnp.float32),
        )(bo0, m0, m1, cell_pidx, cell_wsp)

    o_bins = jnp.arange(8, dtype=jnp.int32)[:, None, None]

    def _cell_hist(_carry, cw):
        p_idx, w_sp = cw
        b0_c = bo0[p_idx]
        b1_c = (b0_c + 1) % 8
        w0_c = m0[p_idx] * w_sp[:, None]
        w1_c = m1[p_idx] * w_sp[:, None]
        h_c = (
            jnp.sum(jnp.where(b0_c[None] == o_bins, w0_c[None], 0.0), axis=1)
            + jnp.sum(jnp.where(b1_c[None] == o_bins, w1_c[None], 0.0), axis=1)
        )
        return None, h_c

    _, h_16 = jax.lax.scan(_cell_hist, None, (cell_pidx, cell_wsp))
    return h_16.reshape(128, K)


__all__ = [
    "build_sift_descriptor_cell_tables",
    "cute_blur_1d_horizontal",
    "cute_blur_1d_horizontal_dynamic",
    "cute_blur_1d_vertical",
    "cute_blur_1d_vertical_dynamic",
    "cute_dog_extrema_3d",
    "cute_separable_blur_2d",
    "cute_separable_blur_2d_dynamic",
    "cute_sift_descriptor_hist_128",
    "cute_sift_orientation_hist_peaks",
]

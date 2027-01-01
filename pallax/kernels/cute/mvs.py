"""NVIDIA CuTe DSL GPU kernels for PatchMatch MVS bilateral precomputation, propagation, and cost evaluation.

Implements all 3 production PatchMatch MVS kernels:
  1. ``cute_mvs_precompute_ref_bilateral``: Two-pass parity-split bilateral reference patch
     pre-whitening with zero extra HBM padding copies.
  2. ``cute_mvs_propagate_planes_8nb``: Coalesced 8-neighbor Red-Black checkerboard slanted-plane
     propagation with zero extra HBM padding or stack copies.
  3. ``cute_mvs_eval_cost_pair``: Fused 8x16 2D CTA dual-hypothesis PatchMatch MVS cost evaluator
     combining S-source loop interchange, 32-bit packed bank-conflict-free SMEM bilateral weights,
     64-bit predicated ``ld.global.nc.v2.u32`` bilinear quad loads, exact IEEE border parity,
     deferred geometric-consistency camera reloads, and on-chip Top-K view aggregation.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic.mvs import _MVS_RB_STAR_OFFSETS, pack_mvs_src_quads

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
        ptx_bilinear_from_u32x2,
        ptx_ex2_approx,
        ptx_fma_f32,
        ptx_ld_global_nc_f16_as_f32,
        ptx_ld_global_nc_f16x4_bilinear,
        ptx_ld_global_nc_f32,
        ptx_ld_global_nc_u32x2_pred_plane,
        ptx_pack_f16x2_u32,
        ptx_rcp_nr1,
        ptx_rsqrt_approx,
        ptx_sqrt_approx,
        ptx_unpack_f16x2_as_f32,
        slice_batch_view,
    )

    _MVS_PRE_TX = 128
    _MVS_PROP_TX = 128

    @cute.jit
    def _ieee_add_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
        """Non-contracted IEEE FP32 add preserving exact border parity with XLA."""
        return cute.arch.inline_ptx(
            "add.rn.f32 $0, $1, $2;",
            write_only_types=[cutlass.Float32],
            read_only_args=[a, b],
            has_side_effects=False,
        )

    @cute.jit
    def _ieee_mul_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
        """Non-contracted IEEE FP32 mul preserving exact border parity with XLA."""
        return cute.arch.inline_ptx(
            "mul.rn.f32 $0, $1, $2;",
            write_only_types=[cutlass.Float32],
            read_only_args=[a, b],
            has_side_effects=False,
        )

    @cute.jit
    def _is_finite_f32(val: cutlass.Float32) -> cutlass.Boolean:
        return (val - val) == cutlass.Float32(0.0)

    @cute.kernel
    def _cute_mvs_precompute_ref_bilateral_kernel(
        g_ref: cute.Tensor,
        g_sig: cute.Tensor,
        g_wn: cute.Tensor,
        g_wrh: cute.Tensor,
        g_ok: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        radius: cutlass.Constexpr[int],
        step: cutlass.Constexpr[int],
    ):
        """Two-pass parity-split bilateral reference pre-whitening (zero HBM pad copy)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        batch_idx = bidz >> 1
        c = bidz & 1

        ref = slice_batch_view(g_ref, batch_idx, 2, batch_shape)
        sig = slice_batch_view(g_sig, batch_idx, 1, batch_shape)
        wn = slice_batch_view(g_wn, batch_idx, 5, batch_shape)
        wrh = slice_batch_view(g_wrh, batch_idx, 5, batch_shape)
        ok = slice_batch_view(g_ok, batch_idx, 3, batch_shape)

        H = ref.shape[0]
        W = ref.shape[1]
        W_half = ok.shape[2]
        side = 2 * radius + 1

        y = bidy
        col = bidx * _MVS_PRE_TX + tidx
        if y < H and col < W_half:
            inv_2ss2 = sig[0]
            inv_2sc2 = sig[1]
            neg_l2e = cutlass.Float32(-1.4426950408889634)
            scale_sp = inv_2ss2 * neg_l2e
            scale_co = inv_2sc2 * neg_l2e
            p = (y + c) & 1
            gx = col * 2 + p
            gx_c = cutlass.select_(gx >= W, cutlass.Int32(W - 1), gx)
            ref_c = ref[y, gx_c]

            s_w = cutlass.Float32(0.0)
            s_wd = cutlass.Float32(0.0)
            s_wdd = cutlass.Float32(0.0)

            # Pass 1: cancellation-free moments centered at ref_c (SFU ex2.approx ~1.3x faster)
            if cutlass.const_expr(side >= 9):
                for r1 in cutlass.range(side):
                    dy1 = (r1 - radius) * step
                    ry1_raw = y + dy1
                    ry1 = cutlass.select_(
                        ry1_raw < 0,
                        cutlass.Int32(0),
                        cutlass.select_(ry1_raw >= H, cutlass.Int32(H - 1), ry1_raw),
                    )
                    dy1_sq = dy1 * dy1
                    for c1 in cutlass.range(side):
                        dx1 = (c1 - radius) * step
                        rx1_raw = gx + dx1
                        rx1 = cutlass.select_(
                            rx1_raw < 0,
                            cutlass.Int32(0),
                            cutlass.select_(rx1_raw >= W, cutlass.Int32(W - 1), rx1_raw),
                        )
                        rp1 = ref[ry1, rx1]
                        df1 = rp1 - ref_c
                        d21 = cutlass.Float32(dy1_sq + dx1 * dx1)
                        wb1 = ptx_ex2_approx(ptx_fma_f32(d21, scale_sp, (df1 * df1) * scale_co))
                        s_w = s_w + wb1
                        wd1 = wb1 * df1
                        s_wd = s_wd + wd1
                        s_wdd = ptx_fma_f32(wd1, df1, s_wdd)
            else:
                for r_i in cutlass.range_constexpr(side):
                    dy = (r_i - radius) * step
                    ry = y + dy
                    if ry < 0:
                        ry = cutlass.Int32(0)
                    elif ry >= H:
                        ry = cutlass.Int32(H - 1)
                    dy2 = cutlass.Float32(float(dy * dy))
                    for c_i in cutlass.range_constexpr(side):
                        dx = (c_i - radius) * step
                        rx = gx + dx
                        if rx < 0:
                            rx = cutlass.Int32(0)
                        elif rx >= W:
                            rx = cutlass.Int32(W - 1)
                        rp = ref[ry, rx]
                        diff = rp - ref_c
                        d2 = dy2 + cutlass.Float32(float(dx * dx))
                        wb = ptx_ex2_approx(ptx_fma_f32(d2, scale_sp, (diff * diff) * scale_co))
                        s_w = s_w + wb
                        wd = wb * diff
                        s_wd = s_wd + wd
                        s_wdd = ptx_fma_f32(wd, diff, s_wdd)

            w_sum = cute.arch.fmax(s_w, cutlass.Float32(1e-8))
            inv_w_sum = ptx_rcp_nr1(w_sum)
            mu_d = s_wd * inv_w_sum
            var_r = cute.arch.fmax(ptx_fma_f32(-mu_d, mu_d, s_wdd * inv_w_sum), cutlass.Float32(0.0))
            ref_ok = var_r >= cutlass.Float32(1e-6)
            inv_std_r = cutlass.select_(
                ref_ok,
                ptx_rsqrt_approx(cute.arch.fmax(var_r, cutlass.Float32(1e-10))),
                cutlass.Float32(0.0),
            )
            ok[c, y, col] = cutlass.select_(ref_ok, cutlass.Uint8(1), cutlass.Uint8(0))

            # Pass 2: L1-cached recompute & FP16 write
            if cutlass.const_expr(side >= 9):
                for r2 in cutlass.range(side):
                    dy2_i = (r2 - radius) * step
                    ry2_raw = y + dy2_i
                    ry2 = cutlass.select_(
                        ry2_raw < 0,
                        cutlass.Int32(0),
                        cutlass.select_(ry2_raw >= H, cutlass.Int32(H - 1), ry2_raw),
                    )
                    dy2_sq = dy2_i * dy2_i
                    for c2 in cutlass.range(side):
                        dx2 = (c2 - radius) * step
                        rx2_raw = gx + dx2
                        rx2 = cutlass.select_(
                            rx2_raw < 0,
                            cutlass.Int32(0),
                            cutlass.select_(rx2_raw >= W, cutlass.Int32(W - 1), rx2_raw),
                        )
                        rp2 = ref[ry2, rx2]
                        df2 = rp2 - ref_c
                        d22 = cutlass.Float32(dy2_sq + dx2 * dx2)
                        wb2 = ptx_ex2_approx(ptx_fma_f32(d22, scale_sp, (df2 * df2) * scale_co))
                        wn2 = wb2 * inv_w_sum
                        wrh2 = wn2 * (df2 - mu_d) * inv_std_r
                        wn[c, r2, c2, y, col] = cutlass.Float16(wn2)
                        wrh[c, r2, c2, y, col] = cutlass.Float16(wrh2)
            else:
                for r_i in cutlass.range_constexpr(side):
                    dy = (r_i - radius) * step
                    ry = y + dy
                    if ry < 0:
                        ry = cutlass.Int32(0)
                    elif ry >= H:
                        ry = cutlass.Int32(H - 1)
                    dy2 = cutlass.Float32(float(dy * dy))
                    for c_i in cutlass.range_constexpr(side):
                        dx = (c_i - radius) * step
                        rx = gx + dx
                        if rx < 0:
                            rx = cutlass.Int32(0)
                        elif rx >= W:
                            rx = cutlass.Int32(W - 1)
                        rp = ref[ry, rx]
                        diff = rp - ref_c
                        d2 = dy2 + cutlass.Float32(float(dx * dx))
                        wb = ptx_ex2_approx(ptx_fma_f32(d2, scale_sp, (diff * diff) * scale_co))
                        wn_v = wb * inv_w_sum
                        wrh_v = wn_v * (diff - mu_d) * inv_std_r
                        wn[c, r_i, c_i, y, col] = cutlass.Float16(wn_v)
                        wrh[c, r_i, c_i, y, col] = cutlass.Float16(wrh_v)

    @cute.jit
    def _cute_mvs_precompute_ref_bilateral_launch(
        stream: cuda.CUstream,
        g_ref: cute.Tensor,
        g_sig: cute.Tensor,
        g_wn: cute.Tensor,
        g_wrh: cute.Tensor,
        g_ok: cute.Tensor,
        radius: cutlass.Constexpr[int] = 2,
        step: cutlass.Constexpr[int] = 2,
    ):
        batch_shape = batch_shape_from_tensor(g_ok, 3)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_ok.shape[-2]
        W_half = g_ok.shape[-1]
        grid_x = (W_half + _MVS_PRE_TX - 1) // _MVS_PRE_TX
        _cute_mvs_precompute_ref_bilateral_kernel(
            g_ref, g_sig, g_wn, g_wrh, g_ok, batch_shape, radius, step
        ).launch(
            grid=(grid_x, H, n_batch * 2),
            block=(_MVS_PRE_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_mvs_propagate_planes_8nb_kernel(
        g_d: cute.Tensor,
        g_n: cute.Tensor,
        g_rays: cute.Tensor,
        g_col: cute.Tensor,
        g_dmm: cute.Tensor,
        g_pd: cute.Tensor,
        g_pn: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Coalesced 8-neighbor Red-Black slanted-plane propagation (zero HBM pad/stack copies)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, bidz = cute.arch.block_idx()

        d_rb = slice_batch_view(g_d, bidz, 3, batch_shape)
        n_rb = slice_batch_view(g_n, bidz, 4, batch_shape)
        rays_rb = slice_batch_view(g_rays, bidz, 4, batch_shape)
        col_v = slice_batch_view(g_col, bidz, 1, batch_shape)
        dmm_v = slice_batch_view(g_dmm, bidz, 1, batch_shape)
        pd_out = slice_batch_view(g_pd, bidz, 3, batch_shape)
        pn_out = slice_batch_view(g_pn, bidz, 4, batch_shape)

        H = d_rb.shape[1]
        W_half = d_rb.shape[2]
        y = bidy
        col = bidx * _MVS_PROP_TX + tidx

        if y < H and col < W_half:
            c = col_v[0]
            opp = cutlass.Int32(1) - c
            p = (y + c) & 1
            dmin = dmm_v[0]
            dmax = dmm_v[1]
            neg008 = cutlass.Float32(-0.08)

            rc_x = rays_rb[c, y, col, 0]
            rc_y = rays_rb[c, y, col, 1]
            rc_z = rays_rb[c, y, col, 2]

            for i in cutlass.range_constexpr(8):
                dy = _MVS_RB_STAR_OFFSETS[i][0]
                dx = _MVS_RB_STAR_OFFSETS[i][1]
                if cutlass.const_expr(dx == 0):
                    yc = y + dy
                    if yc < 0:
                        yc = cutlass.Int32(0)
                    elif yc >= H:
                        yc = cutlass.Int32(H - 1)
                    src_c = (yc + p) & 1
                    src_col = col
                else:
                    yc = y
                    src_c = opp
                    src_col = col + (dx // 2) + p
                    if src_col < 0:
                        src_col = cutlass.Int32(0)
                    elif src_col >= W_half:
                        src_col = cutlass.Int32(W_half - 1)

                d_nb = d_rb[src_c, yc, src_col]
                nx = n_rb[src_c, yc, src_col, 0]
                ny = n_rb[src_c, yc, src_col, 1]
                nz = n_rb[src_c, yc, src_col, 2]
                rx = rays_rb[src_c, yc, src_col, 0]
                ry = rays_rb[src_c, yc, src_col, 1]
                rz = rays_rb[src_c, yc, src_col, 2]

                D_nb = d_nb * (nx * rx + ny * ry + nz * rz)
                denom = nx * rc_x + ny * rc_y + nz * rc_z
                safe_denom = cutlass.select_(denom < neg008, denom, neg008)
                d_prop = cute.arch.fmax(dmin, cute.arch.fmin(dmax, D_nb / safe_denom))

                pd_out[i, y, col] = d_prop
                pn_out[i, y, col, 0] = nx
                pn_out[i, y, col, 1] = ny
                pn_out[i, y, col, 2] = nz

    @cute.jit
    def _cute_mvs_propagate_planes_8nb_launch(
        stream: cuda.CUstream,
        g_d: cute.Tensor,
        g_n: cute.Tensor,
        g_rays: cute.Tensor,
        g_col: cute.Tensor,
        g_dmm: cute.Tensor,
        g_pd: cute.Tensor,
        g_pn: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_pd, 3)
        n_batch = batch_size_from_shape(batch_shape)
        H = g_pd.shape[-2]
        W_half = g_pd.shape[-1]
        grid_x = (W_half + _MVS_PROP_TX - 1) // _MVS_PROP_TX
        _cute_mvs_propagate_planes_8nb_kernel(
            g_d, g_n, g_rays, g_col, g_dmm, g_pd, g_pn, batch_shape
        ).launch(
            grid=(grid_x, H, n_batch),
            block=(_MVS_PROP_TX, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _bilinear_sample_cute(
        base_addr: cutlass.Int64,
        base_off: cutlass.Int64,
        u: cutlass.Float32,
        v: cutlass.Float32,
        max_xi: cutlass.Int32,
        max_yi: cutlass.Int32,
        Ws: cutlass.Constexpr[int],
        is_f16: cutlass.Constexpr[bool],
        use_src_quads: cutlass.Constexpr[bool],
    ) -> cutlass.Float32:
        x0 = cutlass.Int32(u)
        if x0 < 0:
            x0 = cutlass.Int32(0)
        elif x0 > max_xi:
            x0 = max_xi
        y0 = cutlass.Int32(v)
        if y0 < 0:
            y0 = cutlass.Int32(0)
        elif y0 > max_yi:
            y0 = max_yi
        wx = u - cutlass.Float32(x0)
        wy = v - cutlass.Float32(y0)
        if cutlass.const_expr(is_f16 and use_src_quads):
            pix_off = base_off + cutlass.Int64(y0 * Ws + x0)
            return ptx_ld_global_nc_f16x4_bilinear(base_addr, pix_off, wx, wy)
        x1 = x0 + 1
        if x1 > max_xi:
            x1 = max_xi
        y1 = y0 + 1
        if y1 > max_yi:
            y1 = max_yi
        row0 = base_off + cutlass.Int64(y0 * Ws)
        row1 = base_off + cutlass.Int64(y1 * Ws)
        x0_64 = cutlass.Int64(x0)
        x1_64 = cutlass.Int64(x1)
        if cutlass.const_expr(is_f16):
            v00 = ptx_ld_global_nc_f16_as_f32(base_addr, row0 + x0_64)
            v01 = ptx_ld_global_nc_f16_as_f32(base_addr, row0 + x1_64)
            v10 = ptx_ld_global_nc_f16_as_f32(base_addr, row1 + x0_64)
            v11 = ptx_ld_global_nc_f16_as_f32(base_addr, row1 + x1_64)
        else:
            v00 = ptx_ld_global_nc_f32(base_addr, row0 + x0_64)
            v01 = ptx_ld_global_nc_f32(base_addr, row0 + x1_64)
            v10 = ptx_ld_global_nc_f32(base_addr, row1 + x0_64)
            v11 = ptx_ld_global_nc_f32(base_addr, row1 + x1_64)
        top = ptx_fma_f32(wx, v01 - v00, v00)
        bot = ptx_fma_f32(wx, v11 - v10, v10)
        return ptx_fma_f32(wy, bot - top, top)

    @cute.kernel
    def _cute_mvs_eval_cost_pair_kernel(
        g_d0: cute.Tensor,
        g_n0: cute.Tensor,
        g_d1: cute.Tensor,
        g_n1: cute.Tensor,
        g_rays: cute.Tensor,
        g_xs: cute.Tensor,
        g_wn: cute.Tensor,
        g_wrh: cute.Tensor,
        g_rok: cute.Tensor,
        g_refK: cute.Tensor,
        g_srcg: cute.Tensor,
        g_srcK: cute.Tensor,
        g_R: cute.Tensor,
        g_t: cute.Tensor,
        g_sidx: cute.Tensor,
        g_gpar: cute.Tensor,
        g_shw: cute.Tensor,
        g_sval: cute.Tensor,
        g_sdep: cute.Tensor,
        g_out0: cute.Tensor,
        g_out1: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        Hs: cutlass.Constexpr[int],
        Ws: cutlass.Constexpr[int],
        S: cutlass.Constexpr[int],
        radius: cutlass.Constexpr[int],
        step: cutlass.Constexpr[int],
        k_eff: cutlass.Constexpr[int],
        use_geom: cutlass.Constexpr[bool],
        use_src_quads: cutlass.Constexpr[bool],
        has_src_hws: cutlass.Constexpr[bool],
        has_src_valid: cutlass.Constexpr[bool],
    ):
        """Fused 8x16 2D CTA dual-hypothesis PatchMatch MVS cost evaluator in CuTe DSL."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx_raw, bidy_raw, bidz = cute.arch.block_idx()
        gdim_x, gdim_y, _ = cute.arch.grid_dim()
        bidx = bidx_raw
        bidy = bidy_raw
        if gdim_y >= 8 and gdim_x >= 8:
            # 2D planar-snake CTA swizzling (tile_width=8) matching plgpu.planar_snake L2 locality
            lin_cta = bidy_raw * gdim_x + bidx_raw
            n_full_x = gdim_x >> 3
            rem_x = gdim_x & 7
            strip_ctas = gdim_y << 3
            full_ctas = n_full_x * strip_ctas
            if lin_cta < full_ctas:
                strip_i = lin_cta // strip_ctas
                in_strip = lin_cta - strip_i * strip_ctas
                row_f = in_strip >> 3
                col_f = in_strip & 7
                bidy = cutlass.select_((strip_i & 1) != 0, gdim_y - 1 - row_f, row_f)
                bidx = (strip_i << 3) + col_f
            else:
                in_tail = lin_cta - full_ctas
                rem_safe = cutlass.select_(rem_x > 0, rem_x, cutlass.Int32(1))
                row_t = in_tail // rem_safe
                col_t = in_tail - row_t * rem_safe
                bidy = cutlass.select_((n_full_x & 1) != 0, gdim_y - 1 - row_t, row_t)
                bidx = (n_full_x << 3) + col_t

        srcg_ndim = 4 if cutlass.const_expr(use_src_quads) else 3
        d0_t = slice_batch_view(g_d0, bidz, 2, batch_shape)
        n0_t = slice_batch_view(g_n0, bidz, 3, batch_shape)
        d1_t = slice_batch_view(g_d1, bidz, 2, batch_shape)
        n1_t = slice_batch_view(g_n1, bidz, 3, batch_shape)
        rays_t = slice_batch_view(g_rays, bidz, 3, batch_shape)
        xs_t = slice_batch_view(g_xs, bidz, 2, batch_shape)
        wn_t = slice_batch_view(g_wn, bidz, 4, batch_shape)
        wrh_t = slice_batch_view(g_wrh, bidz, 4, batch_shape)
        rok_t = slice_batch_view(g_rok, bidz, 2, batch_shape)
        refK_t = slice_batch_view(g_refK, bidz, 2, batch_shape)
        srcg_t = slice_batch_view(g_srcg, bidz, srcg_ndim, batch_shape)
        srcK_t = slice_batch_view(g_srcK, bidz, 3, batch_shape)
        R_t = slice_batch_view(g_R, bidz, 3, batch_shape)
        t_t = slice_batch_view(g_t, bidz, 2, batch_shape)
        sidx_t = slice_batch_view(g_sidx, bidz, 1, batch_shape)
        gpar_t = slice_batch_view(g_gpar, bidz, 1, batch_shape)
        shw_t = slice_batch_view(g_shw, bidz, 2, batch_shape)
        sval_t = slice_batch_view(g_sval, bidz, 1, batch_shape)
        sdep_t = slice_batch_view(g_sdep, bidz, 3, batch_shape)
        out0_t = slice_batch_view(g_out0, bidz, 2, batch_shape)
        out1_t = slice_batch_view(g_out1, bidz, 2, batch_shape)

        H_half = d0_t.shape[0]
        W_half = d0_t.shape[1]
        side = 2 * radius + 1
        n_taps = side * side
        coop_dual = radius >= 5
        smem_cols = 64 if cutlass.const_expr(coop_dual) else 128
        tk_hyps = 1 if cutlass.const_expr(coop_dual) else 2
        is_sum_mode = k_eff == S
        use_smem_tk = (not is_sum_mode) and (k_eff > 4)
        smem_tk_slots = k_eff if cutlass.const_expr(use_smem_tk) else 1

        smem = cmem.SmemAllocator()
        # 32-bit packed bank-conflict-free bilateral weights:
        #   r<=4 (8x16): (n_taps, 128) uint32 (<= 40.5 KB)
        #   r=5..6 (8x8 coop_dual, 2 threads/pixel): (n_taps, 64) uint32 (30.25 KB at r=5, 42.25 KB at r=6)
        s_w = smem.allocate_tensor(
            cutlass.Uint32, cute.make_layout((n_taps, smem_cols), stride=(smem_cols, 1)), byte_alignment=16
        )
        # Only allocate Top-K SMEM when k_eff > 4 (k_eff <= 4 & sum mode stay in registers)
        s_tk = (
            smem.allocate_tensor(
                cutlass.Float32,
                cute.make_layout((tk_hyps, smem_tk_slots, 128), stride=(smem_tk_slots * 128, 128, 1)),
                byte_alignment=16,
            )
            if cutlass.const_expr(use_smem_tk)
            else s_w
        )

        if cutlass.const_expr(coop_dual):
            h_my = tidx >> 6
            is_h0_my = h_my == 0
            smem_c = tidx & 63
            ly = smem_c >> 3
            lx = smem_c & 7
            y = bidy * 8 + ly
            col = bidx * 8 + lx
            # Cooperative stride-2 bilateral SMEM staging BEFORE unconditional CTA sync_threads()
            if y < H_half and col < W_half:
                if rok_t[y, col] != cutlass.Uint8(0):
                    for k_r in cutlass.range((side + 1) // 2):
                        ri_s = k_r * 2 + h_my
                        if ri_s < side:
                            row_bs = ri_s * side
                            for ci_s in cutlass.range(side):
                                s_w[row_bs + ci_s, smem_c] = ptx_pack_f16x2_u32(
                                    wn_t[ri_s, ci_s, y, col], wrh_t[ri_s, ci_s, y, col]
                                )
            cute.arch.sync_threads()
        else:
            h_my = cutlass.Int32(0)
            is_h0_my = cutlass.Boolean(True)
            smem_c = tidx
            ly = tidx >> 4
            lx = tidx & 15
            y = bidy * 8 + ly
            col = bidx * 16 + lx

        if y < H_half and col < W_half:
            f_zero = cutlass.Float32(0.0)
            f_one = cutlass.Float32(1.0)
            f_two = cutlass.Float32(2.0)
            f_half = cutlass.Float32(0.5)
            f_eps6 = cutlass.Float32(1e-6)
            f_neg_eps6 = cutlass.Float32(-1e-6)
            f_eps4 = cutlass.Float32(1e-4)
            f_eps7 = cutlass.Float32(1e-7)
            f_eps8 = cutlass.Float32(1e-8)
            f_eps10 = cutlass.Float32(1e-10)
            f_neg008 = cutlass.Float32(-0.08)
            f_neg1 = cutlass.Float32(-1.0)
            f_neg_rad = cutlass.Float32(-float(radius))
            f_min_full_p = cutlass.Float32(float(n_taps) - 0.5)
            f_step = cutlass.Float32(float(step))
            max_wi_i32 = Ws - 1 if cutlass.const_expr(Ws > 0) else 0
            max_hi_i32 = Hs - 1 if cutlass.const_expr(Hs > 0) else 0
            stride_src_plane = Hs * Ws

            rx = rays_t[y, col, 0]
            ry = rays_t[y, col, 1]
            ref_ok = rok_t[y, col] != cutlass.Uint8(0)

            fx_r_0 = refK_t[0, 0]
            fy_r_0 = refK_t[1, 1]
            inv_fx_r = f_one / cutlass.select_(cute.math.absf(fx_r_0) > f_eps6, fx_r_0, f_one)
            inv_fy_r = f_one / cutlass.select_(cute.math.absf(fy_r_0) > f_eps6, fy_r_0, f_one)
            step_inv_fx_r = f_step * inv_fx_r
            step_inv_fy_r = f_step * inv_fy_r

            init_fill = ptx_fma_f32(gpar_t[0], gpar_t[1], f_two) if cutlass.const_expr(use_geom) else f_two
            sentinel = (
                cute.arch.fmax(cutlass.Float32(1e6), ptx_fma_f32(init_fill, f_two, cutlass.Float32(10.0)))
                if cutlass.const_expr(use_geom)
                else cutlass.Float32(1e6)
            )

            if cutlass.const_expr(not coop_dual):
                # Stage bilateral weights into 32-bit packed SMEM once per pixel
                if ref_ok:
                    for ri in cutlass.range_constexpr(side):
                        for ci in cutlass.range_constexpr(side):
                            wn_h = wn_t[ri, ci, y, col]
                            wrh_h = wrh_t[ri, ci, y, col]
                            s_w[ri * side + ci, smem_c] = ptx_pack_f16x2_u32(wn_h, wrh_h)

            # Valid source count
            k_act = cutlass.Int32(k_eff)
            has_any = cutlass.Boolean(True)
            inv_k = cutlass.Float32(1.0 / float(k_eff))
            if cutlass.const_expr(has_src_valid):
                n_valid = cutlass.Int32(0)
                for si in cutlass.range_constexpr(S):
                    if sval_t[si] != cutlass.Uint8(0):
                        n_valid = n_valid + 1
                k_act = cutlass.select_(n_valid < cutlass.Int32(k_eff), n_valid, cutlass.Int32(k_eff))
                has_any = k_act > cutlass.Int32(0)
                k_den = cutlass.select_(k_act > cutlass.Int32(1), k_act, cutlass.Int32(1))
                inv_k = f_one / cutlass.Float32(k_den)

            # Load plane hypotheses (in coop_dual mode, each thread loads ONLY its warp-uniform hypothesis)
            if cutlass.const_expr(coop_dual):
                d0 = f_zero
                nx0 = f_zero
                ny0 = f_zero
                nz0 = f_neg1
                if is_h0_my:
                    d0 = d0_t[y, col]
                    nx0 = n0_t[y, col, 0]
                    ny0 = n0_t[y, col, 1]
                    nz0 = n0_t[y, col, 2]
                else:
                    d0 = d1_t[y, col]
                    nx0 = n1_t[y, col, 0]
                    ny0 = n1_t[y, col, 1]
                    nz0 = n1_t[y, col, 2]
                ndr0 = nx0 * rx + ny0 * ry + nz0
                fok0 = (ndr0 < f_neg008) and ref_ok
                D_pl0 = d0 * ndr0
                inv_D0 = f_one / cutlass.select_(cute.math.absf(D_pl0) > f_eps6, D_pl0, f_neg_eps6)
                inv_d0 = f_one / cute.arch.fmax(d0, f_eps6)
                nxD0 = nx0 * inv_D0
                nyD0 = ny0 * inv_D0
                fok1 = fok0
                inv_d1 = inv_d0
                nxD1 = nxD0
                nyD1 = nyD0
            else:
                d0 = d0_t[y, col]
                nx0 = n0_t[y, col, 0]
                ny0 = n0_t[y, col, 1]
                nz0 = n0_t[y, col, 2]
                ndr0 = nx0 * rx + ny0 * ry + nz0
                fok0 = (ndr0 < f_neg008) and ref_ok
                D_pl0 = d0 * ndr0
                inv_D0 = f_one / cutlass.select_(cute.math.absf(D_pl0) > f_eps6, D_pl0, f_neg_eps6)
                inv_d0 = f_one / cute.arch.fmax(d0, f_eps6)
                nxD0 = nx0 * inv_D0
                nyD0 = ny0 * inv_D0

                d1 = d1_t[y, col]
                nx1 = n1_t[y, col, 0]
                ny1 = n1_t[y, col, 1]
                nz1 = n1_t[y, col, 2]
                ndr1 = nx1 * rx + ny1 * ry + nz1
                fok1 = (ndr1 < f_neg008) and ref_ok
                D_pl1 = d1 * ndr1
                inv_D1 = f_one / cutlass.select_(cute.math.absf(D_pl1) > f_eps6, D_pl1, f_neg_eps6)
                inv_d1 = f_one / cute.arch.fmax(d1, f_eps6)
                nxD1 = nx1 * inv_D1
                nyD1 = ny1 * inv_D1

            fill_tk = sentinel if cutlass.const_expr(has_src_valid) else init_fill
            init_acc_v = f_zero if cutlass.const_expr(is_sum_mode) else fill_tk

            # In-register Top-K / sum accumulators (used whenever not use_smem_tk)
            a0, a1, a2, a3 = init_acc_v, init_acc_v, init_acc_v, init_acc_v
            b0, b1, b2, b3 = init_acc_v, init_acc_v, init_acc_v, init_acc_v
            if cutlass.const_expr(use_smem_tk):
                for slot in cutlass.range_constexpr(k_eff):
                    s_tk[0, slot, tidx] = init_acc_v
                    if cutlass.const_expr(not coop_dual):
                        s_tk[1, slot, tidx] = init_acc_v

            srcg_base = srcg_t.iterator.toint()

            run_sources = (
                cutlass.Boolean(True)
                if cutlass.const_expr(use_geom)
                else (fok0 if cutlass.const_expr(coop_dual) else (fok0 or fok1))
            )
            if run_sources:
                for s_idx in cutlass.range(S):
                    ok_sv = cutlass.Boolean(True)
                    if cutlass.const_expr(has_src_valid):
                        ok_sv = sval_t[s_idx] != cutlass.Uint8(0)
                    if ok_sv:
                        bank_idx = sidx_t[s_idx]
                        src_base64 = cutlass.Int64(bank_idx) * cutlass.Int64(stride_src_plane)
                        plane_quad_addr = srcg_base + src_base64 * cutlass.Int64(8)

                        max_y_f = cutlass.Float32(float(max_hi_i32))
                        max_x_f = cutlass.Float32(float(max_wi_i32))
                        max_yi = cutlass.Int32(max_hi_i32)
                        max_xi = cutlass.Int32(max_wi_i32)
                        if cutlass.const_expr(has_src_hws):
                            vh_f = cute.arch.fmax(shw_t[s_idx, 0], f_one)
                            vw_f = cute.arch.fmax(shw_t[s_idx, 1], f_one)
                            max_y_f = cute.arch.fmin(vh_f - f_one, cutlass.Float32(float(max_hi_i32)))
                            max_x_f = cute.arch.fmin(vw_f - f_one, cutlass.Float32(float(max_wi_i32)))
                            myi = cutlass.Int32(max_y_f)
                            mxi = cutlass.Int32(max_x_f)
                            max_yi = cutlass.select_(myi < cutlass.Int32(max_hi_i32), myi, cutlass.Int32(max_hi_i32))
                            max_xi = cutlass.select_(mxi < cutlass.Int32(max_wi_i32), mxi, cutlass.Int32(max_wi_i32))

                        # Shared R_rel @ r_ref computed ONCE per source view
                        R00, R01, R02 = R_t[s_idx, 0, 0], R_t[s_idx, 0, 1], R_t[s_idx, 0, 2]
                        R10, R11, R12 = R_t[s_idx, 1, 0], R_t[s_idx, 1, 1], R_t[s_idx, 1, 2]
                        R20, R21, R22 = R_t[s_idx, 2, 0], R_t[s_idx, 2, 1], R_t[s_idx, 2, 2]
                        bqx = R00 * rx + R01 * ry + R02
                        bqy = R10 * rx + R11 * ry + R12
                        bqz = R20 * rx + R21 * ry + R22

                        # 1 hypothesis/thread when coop_dual, else 2-iteration runtime loop
                        for h_slot in cutlass.range(1 if cutlass.const_expr(coop_dual) else 2):
                            is_h0 = cutlass.Boolean(True) if cutlass.const_expr(coop_dual) else (h_slot == 0)
                            fok_h = fok0 if cutlass.const_expr(coop_dual) else cutlass.select_(is_h0, fok0, fok1)

                            do_h = cutlass.Boolean(True) if cutlass.const_expr(use_geom) else fok_h
                            if do_h:
                                inv_dh = inv_d0 if cutlass.const_expr(coop_dual) else cutlass.select_(is_h0, inv_d0, inv_d1)
                                nxDh = nxD0 if cutlass.const_expr(coop_dual) else cutlass.select_(is_h0, nxD0, nxD1)
                                nyDh = nyD0 if cutlass.const_expr(coop_dual) else cutlass.select_(is_h0, nyD0, nyD1)
                                fx_raw = srcK_t[s_idx, 0, 0]
                                fy_raw = srcK_t[s_idx, 1, 1]
                                fx_s = cutlass.select_(cute.math.absf(fx_raw) > f_eps6, fx_raw, f_one)
                                fy_s = cutlass.select_(cute.math.absf(fy_raw) > f_eps6, fy_raw, f_one)
                                cx_s = srcK_t[s_idx, 0, 2] - f_half
                                cy_s = srcK_t[s_idx, 1, 2] - f_half
                                t0_h = t_t[s_idx, 0]
                                t1_h = t_t[s_idx, 1]
                                t2_h = t_t[s_idx, 2]

                                qcx = bqx + t0_h * inv_dh
                                qcy = bqy + t1_h * inv_dh
                                qcz = bqz + t2_h * inv_dh
                                # Exact IEEE mul+add preserves border parity
                                hc_u = _ieee_add_f32(_ieee_mul_f32(fx_s, qcx), _ieee_mul_f32(cx_s, qcz))
                                hc_v = _ieee_add_f32(_ieee_mul_f32(fy_s, qcy), _ieee_mul_f32(cy_s, qcz))
                                hc_w = qcz

                                c_val = f_two
                                if fok_h:
                                    c0x = R00 + t0_h * nxDh
                                    c0y = R10 + t1_h * nxDh
                                    c0z = R20 + t2_h * nxDh
                                    c1x = R01 + t0_h * nyDh
                                    c1y = R11 + t1_h * nyDh
                                    c1z = R21 + t2_h * nyDh
                                    hx_u = (fx_s * c0x + cx_s * c0z) * step_inv_fx_r
                                    hx_v = (fy_s * c0y + cy_s * c0z) * step_inv_fx_r
                                    hx_w = c0z * step_inv_fx_r
                                    hy_u = (fx_s * c1x + cx_s * c1z) * step_inv_fy_r
                                    hy_v = (fy_s * c1y + cy_s * c1z) * step_inv_fy_r
                                    hy_w = c1z * step_inv_fy_r

                                    ru = _ieee_add_f32(_ieee_add_f32(hc_u, _ieee_mul_f32(f_neg_rad, hx_u)), _ieee_mul_f32(f_neg_rad, hy_u))
                                    rv = _ieee_add_f32(_ieee_add_f32(hc_v, _ieee_mul_f32(f_neg_rad, hx_v)), _ieee_mul_f32(f_neg_rad, hy_v))
                                    rw = _ieee_add_f32(_ieee_add_f32(hc_w, _ieee_mul_f32(f_neg_rad, hx_w)), _ieee_mul_f32(f_neg_rad, hy_w))

                                    sv = f_zero
                                    ss = f_zero
                                    sss = f_zero
                                    srs = f_zero

                                    for r_iv in cutlass.range(side):
                                        row_tap_base = r_iv * side
                                        if cutlass.const_expr(use_src_quads and side == 5):
                                            # 5-way decoupled MLP: issue all 5 predicated 64-bit quad loads first,
                                            # overlapping L1/TEX latencies across the entire 5-tap row!
                                            w_ok0 = rw > f_eps4
                                            iw0 = ptx_rcp_nr1(cutlass.select_(w_ok0, rw, f_eps4))
                                            u0 = ru * iw0
                                            v0 = rv * iw0
                                            ib0 = w_ok0 and (u0 >= f_zero) and (u0 <= max_x_f) and (v0 >= f_zero) and (v0 <= max_y_f)
                                            x00 = cutlass.Int32(u0)
                                            y00 = cutlass.Int32(v0)
                                            wx0 = u0 - cutlass.Float32(x00)
                                            wy0 = v0 - cutlass.Float32(y00)
                                            p0a, p0b = ptx_ld_global_nc_u32x2_pred_plane(
                                                plane_quad_addr, y00 * Ws + x00, cutlass.select_(ib0, cutlass.Int32(1), cutlass.Int32(0))
                                            )

                                            uk1, vk1, wk1 = ru + hx_u, rv + hx_v, rw + hx_w
                                            w_ok1 = wk1 > f_eps4
                                            iw1 = ptx_rcp_nr1(cutlass.select_(w_ok1, wk1, f_eps4))
                                            u1 = uk1 * iw1
                                            v1 = vk1 * iw1
                                            ib1 = w_ok1 and (u1 >= f_zero) and (u1 <= max_x_f) and (v1 >= f_zero) and (v1 <= max_y_f)
                                            x01 = cutlass.Int32(u1)
                                            y01 = cutlass.Int32(v1)
                                            wx1 = u1 - cutlass.Float32(x01)
                                            wy1 = v1 - cutlass.Float32(y01)
                                            p1a, p1b = ptx_ld_global_nc_u32x2_pred_plane(
                                                plane_quad_addr, y01 * Ws + x01, cutlass.select_(ib1, cutlass.Int32(1), cutlass.Int32(0))
                                            )

                                            uk2, vk2, wk2 = uk1 + hx_u, vk1 + hx_v, wk1 + hx_w
                                            w_ok2 = wk2 > f_eps4
                                            iw2 = ptx_rcp_nr1(cutlass.select_(w_ok2, wk2, f_eps4))
                                            u2 = uk2 * iw2
                                            v2 = vk2 * iw2
                                            ib2 = w_ok2 and (u2 >= f_zero) and (u2 <= max_x_f) and (v2 >= f_zero) and (v2 <= max_y_f)
                                            x02 = cutlass.Int32(u2)
                                            y02 = cutlass.Int32(v2)
                                            wx2 = u2 - cutlass.Float32(x02)
                                            wy2 = v2 - cutlass.Float32(y02)
                                            p2a, p2b = ptx_ld_global_nc_u32x2_pred_plane(
                                                plane_quad_addr, y02 * Ws + x02, cutlass.select_(ib2, cutlass.Int32(1), cutlass.Int32(0))
                                            )

                                            uk3, vk3, wk3 = uk2 + hx_u, vk2 + hx_v, wk2 + hx_w
                                            w_ok3 = wk3 > f_eps4
                                            iw3 = ptx_rcp_nr1(cutlass.select_(w_ok3, wk3, f_eps4))
                                            u3 = uk3 * iw3
                                            v3 = vk3 * iw3
                                            ib3 = w_ok3 and (u3 >= f_zero) and (u3 <= max_x_f) and (v3 >= f_zero) and (v3 <= max_y_f)
                                            x03 = cutlass.Int32(u3)
                                            y03 = cutlass.Int32(v3)
                                            wx3 = u3 - cutlass.Float32(x03)
                                            wy3 = v3 - cutlass.Float32(y03)
                                            p3a, p3b = ptx_ld_global_nc_u32x2_pred_plane(
                                                plane_quad_addr, y03 * Ws + x03, cutlass.select_(ib3, cutlass.Int32(1), cutlass.Int32(0))
                                            )

                                            uk4, vk4, wk4 = uk3 + hx_u, vk3 + hx_v, wk3 + hx_w
                                            w_ok4 = wk4 > f_eps4
                                            iw4 = ptx_rcp_nr1(cutlass.select_(w_ok4, wk4, f_eps4))
                                            u4 = uk4 * iw4
                                            v4 = vk4 * iw4
                                            ib4 = w_ok4 and (u4 >= f_zero) and (u4 <= max_x_f) and (v4 >= f_zero) and (v4 <= max_y_f)
                                            x04 = cutlass.Int32(u4)
                                            y04 = cutlass.Int32(v4)
                                            wx4 = u4 - cutlass.Float32(x04)
                                            wy4 = v4 - cutlass.Float32(y04)
                                            p4a, p4b = ptx_ld_global_nc_u32x2_pred_plane(
                                                plane_quad_addr, y04 * Ws + x04, cutlass.select_(ib4, cutlass.Int32(1), cutlass.Int32(0))
                                            )

                                            # Consume all 5 quads + fused SMEM weight unpacks
                                            for ib_k, pa_k, pb_k, wx_k, wy_k, ci_k in (
                                                (ib0, p0a, p0b, wx0, wy0, 0),
                                                (ib1, p1a, p1b, wx1, wy1, 1),
                                                (ib2, p2a, p2b, wx2, wy2, 2),
                                                (ib3, p3a, p3b, wx3, wy3, 3),
                                                (ib4, p4a, p4b, wx4, wy4, 4),
                                            ):
                                                wn_k, wrh_k = ptx_unpack_f16x2_as_f32(s_w[row_tap_base + ci_k, tidx])
                                                s_val = cutlass.select_(ib_k, ptx_bilinear_from_u32x2(pa_k, pb_k, wx_k, wy_k), f_zero)
                                                sv = sv + cutlass.select_(ib_k, f_one, f_zero)
                                                ws_v = wn_k * s_val
                                                ss = ss + ws_v
                                                sss = sss + ws_v * s_val
                                                srs = srs + wrh_k * s_val
                                        elif cutlass.const_expr(use_src_quads and side < 5):
                                            uk_c, vk_c, wk_c = ru, rv, rw
                                            for c_i in cutlass.range_constexpr(side):
                                                w_ok = wk_c > f_eps4
                                                inv_wk = ptx_rcp_nr1(cutlass.select_(w_ok, wk_c, f_eps4))
                                                u = uk_c * inv_wk
                                                v = vk_c * inv_wk
                                                in_b = w_ok and (u >= f_zero) and (u <= max_x_f) and (v >= f_zero) and (v <= max_y_f)
                                                x0 = cutlass.Int32(u)
                                                y0 = cutlass.Int32(v)
                                                wx = u - cutlass.Float32(x0)
                                                wy = v - cutlass.Float32(y0)
                                                p0, p1 = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y0 * Ws + x0, cutlass.select_(in_b, cutlass.Int32(1), cutlass.Int32(0))
                                                )
                                                wn_k, wrh_k = ptx_unpack_f16x2_as_f32(s_w[row_tap_base + c_i, tidx])
                                                s_val = cutlass.select_(in_b, ptx_bilinear_from_u32x2(p0, p1, wx, wy), f_zero)
                                                sv = sv + cutlass.select_(in_b, f_one, f_zero)
                                                ws_v = wn_k * s_val
                                                ss = ss + ws_v
                                                sss = sss + ws_v * s_val
                                                srs = srs + wrh_k * s_val
                                                if cutlass.const_expr(c_i + 1 < side):
                                                    uk_c = uk_c + hx_u
                                                    vk_c = vk_c + hx_v
                                                    wk_c = wk_c + hx_w
                                        elif cutlass.const_expr(use_src_quads):
                                            # 4-way chunked decoupled MLP for 7x7..13x13 (side is odd -> rem_col in {1, 3})
                                            n_full_col = (side // 4) * 4
                                            rem_col = side - n_full_col
                                            uk_q, vk_q, wk_q = ru, rv, rw
                                            for c_blk in cutlass.range(0, n_full_col, 4):
                                                w_ok_q0 = wk_q > f_eps4
                                                iw_q0 = ptx_rcp_nr1(cutlass.select_(w_ok_q0, wk_q, f_eps4))
                                                u_q0 = uk_q * iw_q0
                                                v_q0 = vk_q * iw_q0
                                                ib_q0 = w_ok_q0 and (u_q0 >= f_zero) and (u_q0 <= max_x_f) and (v_q0 >= f_zero) and (v_q0 <= max_y_f)
                                                x_q0 = cutlass.Int32(u_q0)
                                                y_q0 = cutlass.Int32(v_q0)
                                                wx_q0 = u_q0 - cutlass.Float32(x_q0)
                                                wy_q0 = v_q0 - cutlass.Float32(y_q0)
                                                p_q0a, p_q0b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_q0 * Ws + x_q0, cutlass.select_(ib_q0, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                uk_q1, vk_q1, wk_q1 = uk_q + hx_u, vk_q + hx_v, wk_q + hx_w
                                                w_ok_q1 = wk_q1 > f_eps4
                                                iw_q1 = ptx_rcp_nr1(cutlass.select_(w_ok_q1, wk_q1, f_eps4))
                                                u_q1 = uk_q1 * iw_q1
                                                v_q1 = vk_q1 * iw_q1
                                                ib_q1 = w_ok_q1 and (u_q1 >= f_zero) and (u_q1 <= max_x_f) and (v_q1 >= f_zero) and (v_q1 <= max_y_f)
                                                x_q1 = cutlass.Int32(u_q1)
                                                y_q1 = cutlass.Int32(v_q1)
                                                wx_q1 = u_q1 - cutlass.Float32(x_q1)
                                                wy_q1 = v_q1 - cutlass.Float32(y_q1)
                                                p_q1a, p_q1b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_q1 * Ws + x_q1, cutlass.select_(ib_q1, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                uk_q2, vk_q2, wk_q2 = uk_q1 + hx_u, vk_q1 + hx_v, wk_q1 + hx_w
                                                w_ok_q2 = wk_q2 > f_eps4
                                                iw_q2 = ptx_rcp_nr1(cutlass.select_(w_ok_q2, wk_q2, f_eps4))
                                                u_q2 = uk_q2 * iw_q2
                                                v_q2 = vk_q2 * iw_q2
                                                ib_q2 = w_ok_q2 and (u_q2 >= f_zero) and (u_q2 <= max_x_f) and (v_q2 >= f_zero) and (v_q2 <= max_y_f)
                                                x_q2 = cutlass.Int32(u_q2)
                                                y_q2 = cutlass.Int32(v_q2)
                                                wx_q2 = u_q2 - cutlass.Float32(x_q2)
                                                wy_q2 = v_q2 - cutlass.Float32(y_q2)
                                                p_q2a, p_q2b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_q2 * Ws + x_q2, cutlass.select_(ib_q2, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                uk_q3, vk_q3, wk_q3 = uk_q2 + hx_u, vk_q2 + hx_v, wk_q2 + hx_w
                                                w_ok_q3 = wk_q3 > f_eps4
                                                iw_q3 = ptx_rcp_nr1(cutlass.select_(w_ok_q3, wk_q3, f_eps4))
                                                u_q3 = uk_q3 * iw_q3
                                                v_q3 = vk_q3 * iw_q3
                                                ib_q3 = w_ok_q3 and (u_q3 >= f_zero) and (u_q3 <= max_x_f) and (v_q3 >= f_zero) and (v_q3 <= max_y_f)
                                                x_q3 = cutlass.Int32(u_q3)
                                                y_q3 = cutlass.Int32(v_q3)
                                                wx_q3 = u_q3 - cutlass.Float32(x_q3)
                                                wy_q3 = v_q3 - cutlass.Float32(y_q3)
                                                p_q3a, p_q3b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_q3 * Ws + x_q3, cutlass.select_(ib_q3, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                tap_blk = row_tap_base + c_blk
                                                for ib_k, pa_k, pb_k, wx_k, wy_k, j_k in (
                                                    (ib_q0, p_q0a, p_q0b, wx_q0, wy_q0, 0),
                                                    (ib_q1, p_q1a, p_q1b, wx_q1, wy_q1, 1),
                                                    (ib_q2, p_q2a, p_q2b, wx_q2, wy_q2, 2),
                                                    (ib_q3, p_q3a, p_q3b, wx_q3, wy_q3, 3),
                                                ):
                                                    wn_k, wrh_k = ptx_unpack_f16x2_as_f32(s_w[tap_blk + j_k, smem_c])
                                                    s_val = cutlass.select_(ib_k, ptx_bilinear_from_u32x2(pa_k, pb_k, wx_k, wy_k), f_zero)
                                                    sv = sv + cutlass.select_(ib_k, f_one, f_zero)
                                                    ws_v = wn_k * s_val
                                                    ss = ss + ws_v
                                                    sss = sss + ws_v * s_val
                                                    srs = srs + wrh_k * s_val

                                                uk_q = uk_q3 + hx_u
                                                vk_q = vk_q3 + hx_v
                                                wk_q = wk_q3 + hx_w

                                            if cutlass.const_expr(rem_col == 3):
                                                w_ok_t0 = wk_q > f_eps4
                                                iw_t0 = ptx_rcp_nr1(cutlass.select_(w_ok_t0, wk_q, f_eps4))
                                                u_t0 = uk_q * iw_t0
                                                v_t0 = vk_q * iw_t0
                                                ib_t0 = w_ok_t0 and (u_t0 >= f_zero) and (u_t0 <= max_x_f) and (v_t0 >= f_zero) and (v_t0 <= max_y_f)
                                                x_t0 = cutlass.Int32(u_t0)
                                                y_t0 = cutlass.Int32(v_t0)
                                                wx_t0 = u_t0 - cutlass.Float32(x_t0)
                                                wy_t0 = v_t0 - cutlass.Float32(y_t0)
                                                p_t0a, p_t0b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_t0 * Ws + x_t0, cutlass.select_(ib_t0, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                uk_t1, vk_t1, wk_t1 = uk_q + hx_u, vk_q + hx_v, wk_q + hx_w
                                                w_ok_t1 = wk_t1 > f_eps4
                                                iw_t1 = ptx_rcp_nr1(cutlass.select_(w_ok_t1, wk_t1, f_eps4))
                                                u_t1 = uk_t1 * iw_t1
                                                v_t1 = vk_t1 * iw_t1
                                                ib_t1 = w_ok_t1 and (u_t1 >= f_zero) and (u_t1 <= max_x_f) and (v_t1 >= f_zero) and (v_t1 <= max_y_f)
                                                x_t1 = cutlass.Int32(u_t1)
                                                y_t1 = cutlass.Int32(v_t1)
                                                wx_t1 = u_t1 - cutlass.Float32(x_t1)
                                                wy_t1 = v_t1 - cutlass.Float32(y_t1)
                                                p_t1a, p_t1b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_t1 * Ws + x_t1, cutlass.select_(ib_t1, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                uk_t2, vk_t2, wk_t2 = uk_t1 + hx_u, vk_t1 + hx_v, wk_t1 + hx_w
                                                w_ok_t2 = wk_t2 > f_eps4
                                                iw_t2 = ptx_rcp_nr1(cutlass.select_(w_ok_t2, wk_t2, f_eps4))
                                                u_t2 = uk_t2 * iw_t2
                                                v_t2 = vk_t2 * iw_t2
                                                ib_t2 = w_ok_t2 and (u_t2 >= f_zero) and (u_t2 <= max_x_f) and (v_t2 >= f_zero) and (v_t2 <= max_y_f)
                                                x_t2 = cutlass.Int32(u_t2)
                                                y_t2 = cutlass.Int32(v_t2)
                                                wx_t2 = u_t2 - cutlass.Float32(x_t2)
                                                wy_t2 = v_t2 - cutlass.Float32(y_t2)
                                                p_t2a, p_t2b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_t2 * Ws + x_t2, cutlass.select_(ib_t2, cutlass.Int32(1), cutlass.Int32(0))
                                                )

                                                tap_tail = row_tap_base + n_full_col
                                                for ib_k, pa_k, pb_k, wx_k, wy_k, j_k in (
                                                    (ib_t0, p_t0a, p_t0b, wx_t0, wy_t0, 0),
                                                    (ib_t1, p_t1a, p_t1b, wx_t1, wy_t1, 1),
                                                    (ib_t2, p_t2a, p_t2b, wx_t2, wy_t2, 2),
                                                ):
                                                    wn_k, wrh_k = ptx_unpack_f16x2_as_f32(s_w[tap_tail + j_k, smem_c])
                                                    s_val = cutlass.select_(ib_k, ptx_bilinear_from_u32x2(pa_k, pb_k, wx_k, wy_k), f_zero)
                                                    sv = sv + cutlass.select_(ib_k, f_one, f_zero)
                                                    ws_v = wn_k * s_val
                                                    ss = ss + ws_v
                                                    sss = sss + ws_v * s_val
                                                    srs = srs + wrh_k * s_val
                                            elif cutlass.const_expr(rem_col == 1):
                                                w_ok_s0 = wk_q > f_eps4
                                                iw_s0 = ptx_rcp_nr1(cutlass.select_(w_ok_s0, wk_q, f_eps4))
                                                u_s0 = uk_q * iw_s0
                                                v_s0 = vk_q * iw_s0
                                                ib_s0 = w_ok_s0 and (u_s0 >= f_zero) and (u_s0 <= max_x_f) and (v_s0 >= f_zero) and (v_s0 <= max_y_f)
                                                x_s0 = cutlass.Int32(u_s0)
                                                y_s0 = cutlass.Int32(v_s0)
                                                wx_s0 = u_s0 - cutlass.Float32(x_s0)
                                                wy_s0 = v_s0 - cutlass.Float32(y_s0)
                                                p_s0a, p_s0b = ptx_ld_global_nc_u32x2_pred_plane(
                                                    plane_quad_addr, y_s0 * Ws + x_s0, cutlass.select_(ib_s0, cutlass.Int32(1), cutlass.Int32(0))
                                                )
                                                wn_s0, wrh_s0 = ptx_unpack_f16x2_as_f32(s_w[row_tap_base + n_full_col, smem_c])
                                                sv_s0 = cutlass.select_(ib_s0, ptx_bilinear_from_u32x2(p_s0a, p_s0b, wx_s0, wy_s0), f_zero)
                                                sv = sv + cutlass.select_(ib_s0, f_one, f_zero)
                                                ws_s0 = wn_s0 * sv_s0
                                                ss = ss + ws_s0
                                                sss = sss + ws_s0 * sv_s0
                                                srs = srs + wrh_s0 * sv_s0
                                        else:
                                            uk_c, vk_c, wk_c = ru, rv, rw
                                            for c_i in cutlass.range(side):
                                                w_ok = wk_c > f_eps4
                                                inv_wk = ptx_rcp_nr1(cutlass.select_(w_ok, wk_c, f_eps4))
                                                u = uk_c * inv_wk
                                                v = vk_c * inv_wk
                                                in_b = w_ok and (u >= f_zero) and (u <= max_x_f) and (v >= f_zero) and (v <= max_y_f)
                                                if in_b:
                                                    s_val = _bilinear_sample_cute(
                                                        srcg_base, src_base64, u, v, max_xi, max_yi, Ws, True, False
                                                    )
                                                    wn_k, wrh_k = ptx_unpack_f16x2_as_f32(s_w[row_tap_base + c_i, smem_c])
                                                    sv = sv + f_one
                                                    ws_v = wn_k * s_val
                                                    ss = ss + ws_v
                                                    sss = sss + ws_v * s_val
                                                    srs = srs + wrh_k * s_val
                                                uk_c = uk_c + hx_u
                                                vk_c = vk_c + hx_v
                                                wk_c = wk_c + hx_w
                                        ru = ru + hy_u
                                        rv = rv + hy_v
                                        rw = rw + hy_w

                                    var_s = cute.arch.fmax(sss - ss * ss, f_zero)
                                    inv_std = ptx_rsqrt_approx(cute.arch.fmax(var_s, f_eps10))
                                    ncc = cute.arch.fmin(cute.arch.fmax(srs * inv_std, f_neg1), f_one)
                                    good = (sv >= f_min_full_p) and (var_s >= f_eps6) and _is_finite_f32(var_s) and _is_finite_f32(ncc)
                                    c_val = cutlass.select_(good, f_one - ncc, f_two)

                                if cutlass.const_expr(use_geom):
                                    is_h0_geom = is_h0_my if cutlass.const_expr(coop_dual) else is_h0
                                    d_h = d0_t[y, col] if is_h0_geom else d1_t[y, col]
                                    geom_w = gpar_t[0]
                                    geom_max = gpar_t[1]
                                    z_src = d_h * hc_w
                                    hw_ok = hc_w > f_eps7
                                    inv_hw = ptx_rcp_nr1(cutlass.select_(hw_ok, hc_w, f_eps7))
                                    uc = hc_u * inv_hw
                                    vc = hc_v * inv_hw
                                    in_bc = (z_src > f_eps4) and (uc >= f_zero) and (uc <= max_x_f) and (vc >= f_zero) and (vc <= max_y_f)
                                    gc = geom_max
                                    if in_bc:
                                        d_se = _bilinear_sample_cute(
                                            sdep_t.iterator.toint(), src_base64, uc, vc, max_xi, max_yi, Ws, False, False
                                        )
                                        # Deferred CTA-uniform camera reloads from L1
                                        fx_rg = srcK_t[s_idx, 0, 0]
                                        fy_rg = srcK_t[s_idx, 1, 1]
                                        fx_sg = cutlass.select_(cute.math.absf(fx_rg) > f_eps6, fx_rg, f_one)
                                        fy_sg = cutlass.select_(cute.math.absf(fy_rg) > f_eps6, fy_rg, f_one)
                                        inv_fx_s = ptx_rcp_nr1(fx_sg)
                                        inv_fy_s = ptx_rcp_nr1(fy_sg)
                                        cx_sg = srcK_t[s_idx, 0, 2] - f_half
                                        cy_sg = srcK_t[s_idx, 1, 2] - f_half
                                        Rg00, Rg01, Rg02 = R_t[s_idx, 0, 0], R_t[s_idx, 0, 1], R_t[s_idx, 0, 2]
                                        Rg10, Rg11, Rg12 = R_t[s_idx, 1, 0], R_t[s_idx, 1, 1], R_t[s_idx, 1, 2]
                                        Rg20, Rg21, Rg22 = R_t[s_idx, 2, 0], R_t[s_idx, 2, 1], R_t[s_idx, 2, 2]
                                        tg0, tg1, tg2 = t_t[s_idx, 0], t_t[s_idx, 1], t_t[s_idx, 2]
                                        x_sb = ((uc - cx_sg) * inv_fx_s) * d_se - tg0
                                        y_sb = ((vc - cy_sg) * inv_fy_s) * d_se - tg1
                                        z_sb = d_se - tg2
                                        pb_x = Rg00 * x_sb + Rg10 * y_sb + Rg20 * z_sb
                                        pb_y = Rg01 * x_sb + Rg11 * y_sb + Rg21 * z_sb
                                        pb_z = Rg02 * x_sb + Rg12 * y_sb + Rg22 * z_sb
                                        zb_ok = pb_z > f_eps4
                                        inv_zb = ptx_rcp_nr1(cutlass.select_(zb_ok, pb_z, f_eps4))
                                        ub = refK_t[0, 0] * (pb_x * inv_zb) + (refK_t[0, 2] - f_half)
                                        vb = refK_t[1, 1] * (pb_y * inv_zb) + (refK_t[1, 2] - f_half)
                                        du = ub - cutlass.Float32(xs_t[y, col])
                                        dv = vb - cutlass.Float32(y)
                                        rerr = ptx_sqrt_approx(du * du + dv * dv + f_eps8)
                                        g_ok = _is_finite_f32(d_se) and (d_se > f_eps4) and zb_ok and _is_finite_f32(rerr)
                                        gc = cutlass.select_(g_ok, cute.arch.fmin(rerr, geom_max), geom_max)
                                    c_val = c_val + geom_w * gc

                                c_s = cutlass.select_(_is_finite_f32(c_val), cute.arch.fmin(c_val, init_fill), init_fill)
                                if cutlass.const_expr(is_sum_mode):
                                    if cutlass.const_expr(coop_dual):
                                        a0 = a0 + c_s
                                    elif is_h0:
                                        a0 = a0 + c_s
                                    else:
                                        b0 = b0 + c_s
                                elif cutlass.const_expr(not use_smem_tk):
                                    cur = cutlass.select_(_is_finite_f32(c_s), c_s, sentinel)
                                    if cutlass.const_expr(coop_dual):
                                        t_v = cute.arch.fmin(a0, cur)
                                        cur = cute.arch.fmax(a0, cur)
                                        a0 = t_v
                                        if cutlass.const_expr(k_eff >= 2):
                                            t_v = cute.arch.fmin(a1, cur)
                                            cur = cute.arch.fmax(a1, cur)
                                            a1 = t_v
                                        if cutlass.const_expr(k_eff >= 3):
                                            t_v = cute.arch.fmin(a2, cur)
                                            cur = cute.arch.fmax(a2, cur)
                                            a2 = t_v
                                        if cutlass.const_expr(k_eff >= 4):
                                            a3 = cute.arch.fmin(a3, cur)
                                    elif is_h0:
                                        t_v = cute.arch.fmin(a0, cur)
                                        cur = cute.arch.fmax(a0, cur)
                                        a0 = t_v
                                        if cutlass.const_expr(k_eff >= 2):
                                            t_v = cute.arch.fmin(a1, cur)
                                            cur = cute.arch.fmax(a1, cur)
                                            a1 = t_v
                                        if cutlass.const_expr(k_eff >= 3):
                                            t_v = cute.arch.fmin(a2, cur)
                                            cur = cute.arch.fmax(a2, cur)
                                            a2 = t_v
                                        if cutlass.const_expr(k_eff >= 4):
                                            a3 = cute.arch.fmin(a3, cur)
                                    else:
                                        t_v = cute.arch.fmin(b0, cur)
                                        cur = cute.arch.fmax(b0, cur)
                                        b0 = t_v
                                        if cutlass.const_expr(k_eff >= 2):
                                            t_v = cute.arch.fmin(b1, cur)
                                            cur = cute.arch.fmax(b1, cur)
                                            b1 = t_v
                                        if cutlass.const_expr(k_eff >= 3):
                                            t_v = cute.arch.fmin(b2, cur)
                                            cur = cute.arch.fmax(b2, cur)
                                            b2 = t_v
                                        if cutlass.const_expr(k_eff >= 4):
                                            b3 = cute.arch.fmin(b3, cur)
                                else:
                                    cur = cutlass.select_(_is_finite_f32(c_s), c_s, sentinel)
                                    for slot in cutlass.range_constexpr(k_eff):
                                        tv = s_tk[h_slot, slot, tidx]
                                        s_tk[h_slot, slot, tidx] = cute.arch.fmin(tv, cur)
                                        cur = cute.arch.fmax(tv, cur)

            # Finalize and store hypothesis outputs
            if cutlass.const_expr(coop_dual):
                out_my = init_fill
                if run_sources:
                    if cutlass.const_expr(is_sum_mode):
                        out_h = a0 * inv_k
                        res_h = cutlass.select_(has_any, out_h, init_fill) if cutlass.const_expr(has_src_valid) else out_h
                    elif cutlass.const_expr(not use_smem_tk):
                        if cutlass.const_expr(not has_src_valid):
                            s_acc = a0
                            if cutlass.const_expr(k_eff >= 2):
                                s_acc = s_acc + a1
                            if cutlass.const_expr(k_eff >= 3):
                                s_acc = s_acc + a2
                            if cutlass.const_expr(k_eff >= 4):
                                s_acc = s_acc + a3
                            res_h = s_acc * inv_k
                        else:
                            s_acc = cutlass.select_(cutlass.Int32(0) < k_act, a0, f_zero)
                            if cutlass.const_expr(k_eff >= 2):
                                s_acc = s_acc + cutlass.select_(cutlass.Int32(1) < k_act, a1, f_zero)
                            if cutlass.const_expr(k_eff >= 3):
                                s_acc = s_acc + cutlass.select_(cutlass.Int32(2) < k_act, a2, f_zero)
                            if cutlass.const_expr(k_eff >= 4):
                                s_acc = s_acc + cutlass.select_(cutlass.Int32(3) < k_act, a3, f_zero)
                            res_h = cutlass.select_(has_any, s_acc * inv_k, init_fill)
                    elif cutlass.const_expr(not has_src_valid):
                        s_acc = s_tk[0, 0, tidx]
                        for slot in cutlass.range_constexpr(1, k_eff):
                            s_acc = s_acc + s_tk[0, slot, tidx]
                        res_h = s_acc * inv_k
                    else:
                        s_acc = f_zero
                        for slot in cutlass.range_constexpr(k_eff):
                            use_slot = cutlass.Int32(slot) < k_act
                            s_acc = s_acc + cutlass.select_(use_slot, s_tk[0, slot, tidx], f_zero)
                        res_h = cutlass.select_(has_any, s_acc * inv_k, init_fill)
                    if cutlass.const_expr(not use_geom):
                        res_h = cutlass.select_(fok0, res_h, init_fill)
                    out_my = res_h
                if is_h0_my:
                    out0_t[y, col] = out_my
                else:
                    out1_t[y, col] = out_my
            else:
                out0_v = init_fill
                out1_v = init_fill
                if run_sources:
                    for h_slot in cutlass.range_constexpr(2):
                        fok_h = fok0 if cutlass.const_expr(h_slot == 0) else fok1
                        if cutlass.const_expr(is_sum_mode):
                            raw_s = a0 if cutlass.const_expr(h_slot == 0) else b0
                            out_h = raw_s * inv_k
                            res_h = cutlass.select_(has_any, out_h, init_fill) if cutlass.const_expr(has_src_valid) else out_h
                        elif cutlass.const_expr(not use_smem_tk):
                            v0 = a0 if cutlass.const_expr(h_slot == 0) else b0
                            v1 = a1 if cutlass.const_expr(h_slot == 0) else b1
                            v2 = a2 if cutlass.const_expr(h_slot == 0) else b2
                            v3 = a3 if cutlass.const_expr(h_slot == 0) else b3
                            if cutlass.const_expr(not has_src_valid):
                                s_acc = v0
                                if cutlass.const_expr(k_eff >= 2):
                                    s_acc = s_acc + v1
                                if cutlass.const_expr(k_eff >= 3):
                                    s_acc = s_acc + v2
                                if cutlass.const_expr(k_eff >= 4):
                                    s_acc = s_acc + v3
                                res_h = s_acc * inv_k
                            else:
                                s_acc = cutlass.select_(cutlass.Int32(0) < k_act, v0, f_zero)
                                if cutlass.const_expr(k_eff >= 2):
                                    s_acc = s_acc + cutlass.select_(cutlass.Int32(1) < k_act, v1, f_zero)
                                if cutlass.const_expr(k_eff >= 3):
                                    s_acc = s_acc + cutlass.select_(cutlass.Int32(2) < k_act, v2, f_zero)
                                if cutlass.const_expr(k_eff >= 4):
                                    s_acc = s_acc + cutlass.select_(cutlass.Int32(3) < k_act, v3, f_zero)
                                res_h = cutlass.select_(has_any, s_acc * inv_k, init_fill)
                        elif cutlass.const_expr(not has_src_valid):
                            s_acc = s_tk[h_slot, 0, tidx]
                            for slot in cutlass.range_constexpr(1, k_eff):
                                s_acc = s_acc + s_tk[h_slot, slot, tidx]
                            res_h = s_acc * inv_k
                        else:
                            s_acc = f_zero
                            for slot in cutlass.range_constexpr(k_eff):
                                use_slot = cutlass.Int32(slot) < k_act
                                s_acc = s_acc + cutlass.select_(use_slot, s_tk[h_slot, slot, tidx], f_zero)
                            res_h = cutlass.select_(has_any, s_acc * inv_k, init_fill)
                        if cutlass.const_expr(not use_geom):
                            res_h = cutlass.select_(fok_h, res_h, init_fill)
                        if cutlass.const_expr(h_slot == 0):
                            out0_v = res_h
                        else:
                            out1_v = res_h

                out0_t[y, col] = out0_v
                out1_t[y, col] = out1_v

    @cute.jit
    def _cute_mvs_eval_cost_pair_launch(
        stream: cuda.CUstream,
        g_d0: cute.Tensor,
        g_n0: cute.Tensor,
        g_d1: cute.Tensor,
        g_n1: cute.Tensor,
        g_rays: cute.Tensor,
        g_xs: cute.Tensor,
        g_wn: cute.Tensor,
        g_wrh: cute.Tensor,
        g_rok: cute.Tensor,
        g_refK: cute.Tensor,
        g_srcg: cute.Tensor,
        g_srcK: cute.Tensor,
        g_R: cute.Tensor,
        g_t: cute.Tensor,
        g_sidx: cute.Tensor,
        g_gpar: cute.Tensor,
        g_shw: cute.Tensor,
        g_sval: cute.Tensor,
        g_sdep: cute.Tensor,
        g_out0: cute.Tensor,
        g_out1: cute.Tensor,
        Hs: cutlass.Constexpr[int] = 1,
        Ws: cutlass.Constexpr[int] = 1,
        S: cutlass.Constexpr[int] = 1,
        radius: cutlass.Constexpr[int] = 2,
        step: cutlass.Constexpr[int] = 2,
        k_eff: cutlass.Constexpr[int] = 4,
        use_geom: cutlass.Constexpr[bool] = False,
        use_src_quads: cutlass.Constexpr[bool] = False,
        has_src_hws: cutlass.Constexpr[bool] = False,
        has_src_valid: cutlass.Constexpr[bool] = False,
    ):
        batch_shape = batch_shape_from_tensor(g_out0, 2)
        n_batch = batch_size_from_shape(batch_shape)
        H_half = g_out0.shape[-2]
        W_half = g_out0.shape[-1]
        coop_dual = radius >= 5
        grid_x = (W_half + 7) // 8 if cutlass.const_expr(coop_dual) else (W_half + 15) // 16
        grid_y = (H_half + 7) // 8
        side = 2 * radius + 1
        use_smem_tk = (k_eff != S) and (k_eff > 4)
        min_b = (
            2
            if cutlass.const_expr(radius >= 6)
            else (6 if cutlass.const_expr(not use_geom and side <= 5 and not use_smem_tk) else 4)
        )
        _cute_mvs_eval_cost_pair_kernel(
            g_d0, g_n0, g_d1, g_n1, g_rays, g_xs, g_wn, g_wrh, g_rok, g_refK,
            g_srcg, g_srcK, g_R, g_t, g_sidx, g_gpar, g_shw, g_sval, g_sdep,
            g_out0, g_out1,
            batch_shape, Hs, Ws, S, radius, step, k_eff,
            use_geom, use_src_quads, has_src_hws, has_src_valid,
        ).launch(
            grid=(grid_x, grid_y, n_batch),
            block=(128, 1, 1),
            min_blocks_per_mp=min_b,
            stream=stream,
        )


def cute_mvs_precompute_ref_bilateral(
    ref_gray_c: jnp.ndarray,
    radius: int,
    step: int,
    sigma_spatial: float,
    sigma_color: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Two-pass parity-split bilateral reference patch pre-whitening via CuTe DSL."""
    H, W = ref_gray_c.shape
    W_pad = W + (W % 2)
    W_half = W_pad // 2
    r = int(radius)
    st = int(step)
    side = 2 * r + 1
    sig_sp_raw = jnp.asarray(sigma_spatial, dtype=jnp.float32)
    sig_sp_arr = jnp.where(sig_sp_raw > jnp.float32(0.0), sig_sp_raw, jnp.float32(float(r)))
    inv_2ss2_arr = jnp.float32(1.0) / (jnp.float32(2.0) * sig_sp_arr * sig_sp_arr)
    inv_2sc2_arr = jnp.asarray(1.0 / (2.0 * sigma_color * sigma_color), dtype=jnp.float32)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(ref_gray_c)
        and ref_gray_c.dtype == jnp.float32
        and 1 <= r <= 6
        and W_half >= 1
    ):
        sig_2 = jnp.stack([inv_2ss2_arr, inv_2sc2_arr])
        wn, wrh, ok_u8 = cute_call(
            _cute_mvs_precompute_ref_bilateral_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((2, side, side, H, W_half), jnp.float16),
                jax.ShapeDtypeStruct((2, side, side, H, W_half), jnp.float16),
                jax.ShapeDtypeStruct((2, H, W_half), jnp.uint8),
            ),
            radius=r,
            step=st,
        )(ref_gray_c, sig_2)
        return wn, wrh, ok_u8 != jnp.uint8(0)

    # Exact XLA fallback
    coords_1d = [i * st for i in range(-r, r + 1)]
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


def cute_mvs_propagate_planes_8nb(
    d_rb: jnp.ndarray,
    n_rb: jnp.ndarray,
    rays_rb: jnp.ndarray,
    color: jnp.ndarray | int,
    d_min: jnp.ndarray | float,
    d_max: jnp.ndarray | float,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Coalesced 8-neighbor Red-Black checkerboard slanted-plane propagation via CuTe DSL."""
    _two, H, W_half = d_rb.shape
    c_i32 = jnp.asarray(color, dtype=jnp.int32)
    d_min_f = jnp.asarray(d_min, dtype=jnp.float32)
    d_max_f = jnp.asarray(d_max, dtype=jnp.float32)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(d_rb, n_rb, rays_rb, d_min, d_max)
        and d_rb.dtype == jnp.float32
        and n_rb.dtype == jnp.float32
        and rays_rb.dtype == jnp.float32
        and W_half >= 1
    ):
        col_1 = c_i32.reshape((1,))
        dmm_2 = jnp.stack([d_min_f, d_max_f])
        return cute_call(
            _cute_mvs_propagate_planes_8nb_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((8, H, W_half), jnp.float32),
                jax.ShapeDtypeStruct((8, H, W_half, 3), jnp.float32),
            ),
        )(d_rb, n_rb, rays_rb, col_1, dmm_2)

    # Exact packed-RB XLA fallback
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


def cute_mvs_eval_cost_pair(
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
    """Fused 2D CTA CuTe DSL PatchMatch MVS pair cost evaluator (``radius`` 1..6; returns ``None`` if unsupported)."""
    H_half, W_half = int(depth0.shape[0]), int(depth0.shape[1])
    _pool_n, Hs, Ws = int(src_grays_c.shape[0]), int(src_grays_c.shape[1]), int(src_grays_c.shape[2])
    S = int(src_Ks.shape[0])
    r = int(radius)
    st = int(step)
    k_eff = min(int(top_k_views), S)
    use_geom = src_depths is not None

    if (
        not has_cute_dsl()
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
        or W_half < 1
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

    wn_u16 = jax.lax.bitcast_convert_type(w_norm_c, jnp.uint16)
    wrh_u16 = jax.lax.bitcast_convert_type(w_rhat_c, jnp.uint16)

    return cute_call(
        _cute_mvs_eval_cost_pair_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((H_half, W_half), jnp.float32),
            jax.ShapeDtypeStruct((H_half, W_half), jnp.float32),
        ),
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
    )(
        depth0, normal0, depth1, normal1, rays, xs_i32, wn_u16, wrh_u16, ref_ok_u8, ref_K,
        srcg_arg, src_Ks, R_rels, t_rels, sidx_i32, gpar_2, shw_arg, sval_arg, sdep_arg,
    )


__all__ = [
    "cute_mvs_eval_cost_pair",
    "cute_mvs_precompute_ref_bilateral",
    "cute_mvs_propagate_planes_8nb",
    "pack_mvs_src_quads",
]

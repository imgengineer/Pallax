"""NVIDIA CuTe DSL camera-tiled GPU kernels for the CASPAR Bundle Adjustment backend.

Implements all 4 CASPAR BA kernels with single-barrier parallel warp-to-SMEM block
reductions (128 observations/tile per CTA), ``jax.jit`` + ``jax.vmap`` + CUDA Graph
support, and exact XLA fallbacks on CPU, ``float64``, or autodiff traces:
  1. ``cute_caspar_tiled_bc_linearize``
  2. ``cute_caspar_tiled_schur_precond``
  3. ``cute_caspar_tiled_schur_fwd``
  4. ``cute_caspar_tiled_schur_bwd``
"""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from pallax.kernels.mosaic.caspar import (
    _bc_linearize_tile,
    _extract_R_tile_xla,
    _schur_bwd_tile,
    _schur_fwd_tile,
    _schur_precond_tile,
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
    from .runtime import slice_batch_view

    _CASPAR_TX = 128

    @cute.jit
    def _clip_f32(x: cutlass.Float32, lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Float32:
        return cute.arch.fmax(lo, cute.arch.fmin(hi, x))

    @cute.jit
    def _cap_hi_f32(x: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Float32:
        return cute.arch.fmin(x, hi)

    @cute.kernel
    def _cute_caspar_bc_lin_kernel(
        g_Rs: cute.Tensor,
        g_ts: cute.Tensor,
        g_cm: cute.Tensor,
        g_X: cute.Tensor,
        g_r: cute.Tensor,
        g_w: cute.Tensor,
        g_ti: cute.Tensor,
        g_tc: cute.Tensor,
        g_jxc: cute.Tensor,
        g_vs: cute.Tensor,
        g_gpt: cute.Tensor,
        g_tud: cute.Tensor,
        g_tgp: cute.Tensor,
        g_ic: cute.Tensor,
        g_tuid: cute.Tensor,
        g_tgi: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        compute_intr_cache: cutlass.Constexpr[bool],
    ):
        """Camera-tiled 128-wide FP32 fused Brown-Conrady linearization kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        t, _, bidz = cute.arch.block_idx()

        Rs = slice_batch_view(g_Rs, bidz, 3, batch_shape)
        ts = slice_batch_view(g_ts, bidz, 2, batch_shape)
        cm = slice_batch_view(g_cm, bidz, 2, batch_shape)
        X = slice_batch_view(g_X, bidz, 2, batch_shape)
        r_obs = slice_batch_view(g_r, bidz, 2, batch_shape)
        w_obs = slice_batch_view(g_w, bidz, 1, batch_shape)
        ti = slice_batch_view(g_ti, bidz, 1, batch_shape)
        tc = slice_batch_view(g_tc, bidz, 1, batch_shape)

        jxc = slice_batch_view(g_jxc, bidz, 2, batch_shape)
        vs = slice_batch_view(g_vs, bidz, 2, batch_shape)
        gpt = slice_batch_view(g_gpt, bidz, 2, batch_shape)
        tud = slice_batch_view(g_tud, bidz, 2, batch_shape)
        tgp = slice_batch_view(g_tgp, bidz, 2, batch_shape)
        ic = slice_batch_view(g_ic, bidz, 2, batch_shape)
        tuid = slice_batch_view(g_tuid, bidz, 2, batch_shape)
        tgi = slice_batch_view(g_tgi, bidz, 2, batch_shape)

        m = t * _CASPAR_TX + tidx
        ci = ti[t]
        cid = tc[t]
        lane = tidx & 31
        warp = tidx >> 5

        r00, r01, r02 = Rs[ci, 0, 0], Rs[ci, 0, 1], Rs[ci, 0, 2]
        r10, r11, r12 = Rs[ci, 1, 0], Rs[ci, 1, 1], Rs[ci, 1, 2]
        r20, r21, r22 = Rs[ci, 2, 0], Rs[ci, 2, 1], Rs[ci, 2, 2]
        tx, ty, tz = ts[ci, 0], ts[ci, 1], ts[ci, 2]

        fx, fy = cm[cid, 0], cm[cid, 1]
        k1, k2, p1, p2 = cm[cid, 4], cm[cid, 5], cm[cid, 6], cm[cid, 7]
        k3, k4, k5, k6 = cm[cid, 8], cm[cid, 9], cm[cid, 10], cm[cid, 11]

        xx, xy, xz = X[m, 0], X[m, 1], X[m, 2]
        rx, ry = r_obs[m, 0], r_obs[m, 1]
        w = w_obs[m]

        zero = cutlass.Float32(0.0)
        one = cutlass.Float32(1.0)
        two = cutlass.Float32(2.0)
        three = cutlass.Float32(3.0)
        six = cutlass.Float32(6.0)
        eps = cutlass.Float32(1e-9)
        uv_lim = cutlass.Float32(1e3)
        j_lim = cutlass.Float32(1e6)

        px = r00 * xx + r01 * xy + r02 * xz
        py = r10 * xx + r11 * xy + r12 * xz
        pz = r20 * xx + r21 * xy + r22 * xz
        cx_p = px + tx
        cy_p = py + ty
        cz_p = pz + tz

        w_ok = w > zero
        z_ok = cute.math.absf(cz_p) > eps
        safe_z = cutlass.select_(z_ok, cz_p, cutlass.select_(cz_p >= zero, eps, -eps))
        inv_z = one / safe_z
        z_ok_f = cutlass.select_(z_ok, one, zero)

        u = cutlass.select_(w_ok, _clip_f32(cx_p * inv_z, -uv_lim, uv_lim), zero)
        v = cutlass.select_(w_ok, _clip_f32(cy_p * inv_z, -uv_lim, uv_lim), zero)
        u2 = u * u
        v2 = v * v
        uv = u * v
        r2 = u2 + v2
        r4 = r2 * r2
        r6 = r4 * r2

        num = one + k1 * r2 + k2 * r4 + k3 * r6
        den = one + k4 * r2 + k5 * r4 + k6 * r6
        den_ok = cute.math.absf(den) > eps
        safe_den = cutlass.select_(den_ok, den, eps)
        inv_den = one / safe_den
        rho = num * inv_den

        dnum_dr2 = k1 + two * k2 * r2 + three * k3 * r4
        dden_dr2 = cutlass.select_(den_ok, k4 + two * k5 * r2 + three * k6 * r4, zero)
        drho_dr2 = (dnum_dr2 - rho * dden_dr2) * inv_den

        wrx = w * rx
        wry = w * ry

        n_red = 36 if cutlass.const_expr(compute_intr_cache) else 12
        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((n_red, 4), stride=(4, 1)), byte_alignment=16
        )

        if cutlass.const_expr(compute_intr_cache):
            ud = u * rho + two * p1 * uv + p2 * (r2 + two * u2)
            vd = v * rho + p1 * (r2 + two * v2) + two * p2 * uv
            fx_uid = fx * u * inv_den
            fy_vid = fy * v * inv_den
            neg_rok = -rho * cutlass.select_(den_ok, one, zero)

            ic[0, m] = ud
            ic[1, m] = vd
            ic[2, m] = u
            ic[3, m] = v
            ic[4, m] = fx_uid
            ic[5, m] = fy_vid
            ic[6, m] = neg_rok
            ic[7, m] = r2

            uv2 = two * uv
            r2_2u2 = r2 + two * u2
            r2_2v2 = r2 + two * v2
            d_rad_sq = _cap_hi_f32(fx_uid * fx_uid + fy_vid * fy_vid, cutlass.Float32(1e16))
            neg_sq = _cap_hi_f32(neg_rok * neg_rok, cutlass.Float32(1e10))
            d_den_sq = _cap_hi_f32(d_rad_sq * neg_sq, cutlass.Float32(1e16))
            r4_d = _cap_hi_f32(r4, cutlass.Float32(1e9))
            r6_d = _cap_hi_f32(r6, cutlass.Float32(1e9))
            p1_0 = fx * uv2
            p1_1 = fy * r2_2v2
            p2_0 = fx * r2_2u2
            p2_1 = fy * uv2
            comb_rad = fx_uid * wrx + fy_vid * wry
            comb_den = comb_rad * neg_rok

            sq_cap = cutlass.Float32(1e30)
            ud2 = _cap_hi_f32(ud * ud, sq_cap)
            vd2 = _cap_hi_f32(vd * vd, sq_cap)
            p1_sq = _cap_hi_f32(p1_0 * p1_0 + p1_1 * p1_1, sq_cap)
            p2_sq = _cap_hi_f32(p2_0 * p2_0 + p2_1 * p2_1, sq_cap)

            w_sum_w = cute.arch.warp_reduction_sum(w)
            tuid_vals = (
                cute.arch.warp_reduction_sum(w * ud2),
                cute.arch.warp_reduction_sum(w * vd2),
                w_sum_w,
                w_sum_w,
                cute.arch.warp_reduction_sum(w * (d_rad_sq * r4_d)),
                cute.arch.warp_reduction_sum(w * (d_rad_sq * (r4_d * r4_d))),
                cute.arch.warp_reduction_sum(w * p1_sq),
                cute.arch.warp_reduction_sum(w * p2_sq),
                cute.arch.warp_reduction_sum(w * (d_rad_sq * (r6_d * r6_d))),
                cute.arch.warp_reduction_sum(w * (d_den_sq * r4_d)),
                cute.arch.warp_reduction_sum(w * (d_den_sq * (r4_d * r4_d))),
                cute.arch.warp_reduction_sum(w * (d_den_sq * (r6_d * r6_d))),
            )
            tgi_vals = (
                cute.arch.warp_reduction_sum(ud * wrx),
                cute.arch.warp_reduction_sum(vd * wry),
                cute.arch.warp_reduction_sum(wrx),
                cute.arch.warp_reduction_sum(wry),
                cute.arch.warp_reduction_sum(comb_rad * r2),
                cute.arch.warp_reduction_sum(comb_rad * r4),
                cute.arch.warp_reduction_sum(p1_0 * wrx + p1_1 * wry),
                cute.arch.warp_reduction_sum(p2_0 * wrx + p2_1 * wry),
                cute.arch.warp_reduction_sum(comb_rad * r6),
                cute.arch.warp_reduction_sum(comb_den * r2),
                cute.arch.warp_reduction_sum(comb_den * r4),
                cute.arch.warp_reduction_sum(comb_den * r6),
            )
            if lane == 0:
                for k in cutlass.range_constexpr(12):
                    s_red[12 + k, warp] = tuid_vals[k]
                    s_red[24 + k, warp] = tgi_vals[k]

        dud_du = rho + two * u2 * drho_dr2 + two * p1 * v + six * p2 * u
        dud_dv = two * uv * drho_dr2 + two * p1 * u + two * p2 * v
        dvd_du = dud_dv
        dvd_dv = rho + two * v2 * drho_dr2 + six * p1 * v + two * p2 * u

        fx_iz = cutlass.select_(w_ok, fx * inv_z, zero)
        fy_iz = cutlass.select_(w_ok, fy * inv_z, zero)
        j00 = _clip_f32(fx_iz * dud_du, -j_lim, j_lim)
        j01 = _clip_f32(fx_iz * dud_dv, -j_lim, j_lim)
        j02 = _clip_f32(-fx_iz * (dud_du * u + dud_dv * v) * z_ok_f, -j_lim, j_lim)
        j10 = _clip_f32(fy_iz * dvd_du, -j_lim, j_lim)
        j11 = _clip_f32(fy_iz * dvd_dv, -j_lim, j_lim)
        j12 = _clip_f32(-fy_iz * (dvd_du * u + dvd_dv * v) * z_ok_f, -j_lim, j_lim)

        jxc[0, m] = j00
        jxc[1, m] = j01
        jxc[2, m] = j02
        jxc[3, m] = j10
        jxc[4, m] = j11
        jxc[5, m] = j12
        jxc[6, m] = px
        jxc[7, m] = py
        jxc[8, m] = pz

        jp00 = _clip_f32(j00 * r00 + j01 * r10 + j02 * r20, -j_lim, j_lim)
        jp01 = _clip_f32(j00 * r01 + j01 * r11 + j02 * r21, -j_lim, j_lim)
        jp02 = _clip_f32(j00 * r02 + j01 * r12 + j02 * r22, -j_lim, j_lim)
        jp10 = _clip_f32(j10 * r00 + j11 * r10 + j12 * r20, -j_lim, j_lim)
        jp11 = _clip_f32(j10 * r01 + j11 * r11 + j12 * r21, -j_lim, j_lim)
        jp12 = _clip_f32(j10 * r02 + j11 * r12 + j12 * r22, -j_lim, j_lim)

        vs[m, 0] = w * (jp00 * jp00 + jp10 * jp10)
        vs[m, 1] = w * (jp00 * jp01 + jp10 * jp11)
        vs[m, 2] = w * (jp00 * jp02 + jp10 * jp12)
        vs[m, 3] = w * (jp01 * jp01 + jp11 * jp11)
        vs[m, 4] = w * (jp01 * jp02 + jp11 * jp12)
        vs[m, 5] = w * (jp02 * jp02 + jp12 * jp12)

        gpt[m, 0] = jp00 * wrx + jp10 * wry
        gpt[m, 1] = jp01 * wrx + jp11 * wry
        gpt[m, 2] = jp02 * wrx + jp12 * wry

        jw0_0 = _clip_f32(-pz * j01 + py * j02, -j_lim, j_lim)
        jw1_0 = _clip_f32(pz * j00 - px * j02, -j_lim, j_lim)
        jw2_0 = _clip_f32(-py * j00 + px * j01, -j_lim, j_lim)
        jw0_1 = _clip_f32(-pz * j11 + py * j12, -j_lim, j_lim)
        jw1_1 = _clip_f32(pz * j10 - px * j12, -j_lim, j_lim)
        jw2_1 = _clip_f32(-py * j10 + px * j11, -j_lim, j_lim)

        pose_vals = (
            cute.arch.warp_reduction_sum(w * (jw0_0 * jw0_0 + jw0_1 * jw0_1)),
            cute.arch.warp_reduction_sum(w * (jw1_0 * jw1_0 + jw1_1 * jw1_1)),
            cute.arch.warp_reduction_sum(w * (jw2_0 * jw2_0 + jw2_1 * jw2_1)),
            cute.arch.warp_reduction_sum(w * (j00 * j00 + j10 * j10)),
            cute.arch.warp_reduction_sum(w * (j01 * j01 + j11 * j11)),
            cute.arch.warp_reduction_sum(w * (j02 * j02 + j12 * j12)),
            cute.arch.warp_reduction_sum(jw0_0 * wrx + jw0_1 * wry),
            cute.arch.warp_reduction_sum(jw1_0 * wrx + jw1_1 * wry),
            cute.arch.warp_reduction_sum(jw2_0 * wrx + jw2_1 * wry),
            cute.arch.warp_reduction_sum(j00 * wrx + j10 * wry),
            cute.arch.warp_reduction_sum(j01 * wrx + j11 * wry),
            cute.arch.warp_reduction_sum(j02 * wrx + j12 * wry),
        )
        if lane == 0:
            for k in cutlass.range_constexpr(12):
                s_red[k, warp] = pose_vals[k]

        cute.arch.sync_threads()

        # Parallel 4-warp finalization across threads 0..n_red-1
        if tidx < 6:
            tud[t, tidx] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]
        elif tidx < 12:
            tgp[t, tidx - 6] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]
        elif cutlass.const_expr(compute_intr_cache):
            if tidx < 24:
                tuid[t, tidx - 12] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]
            elif tidx < 36:
                tgi[t, tidx - 24] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]

    @cute.jit
    def _cute_caspar_bc_lin_launch(
        stream: cuda.CUstream,
        g_Rs: cute.Tensor,
        g_ts: cute.Tensor,
        g_cm: cute.Tensor,
        g_X: cute.Tensor,
        g_r: cute.Tensor,
        g_w: cute.Tensor,
        g_ti: cute.Tensor,
        g_tc: cute.Tensor,
        g_jxc: cute.Tensor,
        g_vs: cute.Tensor,
        g_gpt: cute.Tensor,
        g_tud: cute.Tensor,
        g_tgp: cute.Tensor,
        g_ic: cute.Tensor,
        g_tuid: cute.Tensor,
        g_tgi: cute.Tensor,
        compute_intr_cache: cutlass.Constexpr[bool] = False,
    ):
        batch_shape = batch_shape_from_tensor(g_tud, 2)
        n_batch = batch_size_from_shape(batch_shape)
        T = g_tud.shape[-2]
        _cute_caspar_bc_lin_kernel(
            g_Rs, g_ts, g_cm, g_X, g_r, g_w, g_ti, g_tc,
            g_jxc, g_vs, g_gpt, g_tud, g_tgp, g_ic, g_tuid, g_tgi,
            batch_shape, compute_intr_cache,
        ).launch(
            grid=(T, 1, n_batch),
            block=(_CASPAR_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_caspar_schur_precond_kernel(
        g_Rs: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_vinv: cute.Tensor,
        g_ti: cute.Tensor,
        g_out: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Single-pass camera-tiled exact 6x6 Schur-Jacobi block preconditioner (single barrier)."""
        tidx, _, _ = cute.arch.thread_idx()
        t, _, bidz = cute.arch.block_idx()

        Rs = slice_batch_view(g_Rs, bidz, 3, batch_shape)
        jxc = slice_batch_view(g_jxc, bidz, 2, batch_shape)
        w_obs = slice_batch_view(g_w, bidz, 1, batch_shape)
        vinv = slice_batch_view(g_vinv, bidz, 2, batch_shape)
        ti = slice_batch_view(g_ti, bidz, 1, batch_shape)
        out = slice_batch_view(g_out, bidz, 2, batch_shape)

        m = t * _CASPAR_TX + tidx
        ci = ti[t]
        lane = tidx & 31
        warp = tidx >> 5

        r00, r01, r02 = Rs[ci, 0, 0], Rs[ci, 0, 1], Rs[ci, 0, 2]
        r10, r11, r12 = Rs[ci, 1, 0], Rs[ci, 1, 1], Rs[ci, 1, 2]
        r20, r21, r22 = Rs[ci, 2, 0], Rs[ci, 2, 1], Rs[ci, 2, 2]

        j00, j01, j02 = jxc[0, m], jxc[1, m], jxc[2, m]
        j10, j11, j12 = jxc[3, m], jxc[4, m], jxc[5, m]
        px, py, pz = jxc[6, m], jxc[7, m], jxc[8, m]
        w = w_obs[m]
        v00, v01, v02 = vinv[m, 0], vinv[m, 1], vinv[m, 2]
        v11, v12, v22 = vinv[m, 3], vinv[m, 4], vinv[m, 5]
        w2 = w * w

        jp00 = j00 * r00 + j01 * r10 + j02 * r20
        jp01 = j00 * r01 + j01 * r11 + j02 * r21
        jp02 = j00 * r02 + j01 * r12 + j02 * r22
        jp10 = j10 * r00 + j11 * r10 + j12 * r20
        jp11 = j10 * r01 + j11 * r11 + j12 * r21
        jp12 = j10 * r02 + j11 * r12 + j12 * r22

        vj0_0 = v00 * jp00 + v01 * jp01 + v02 * jp02
        vj0_1 = v01 * jp00 + v11 * jp01 + v12 * jp02
        vj0_2 = v02 * jp00 + v12 * jp01 + v22 * jp02
        vj1_0 = v00 * jp10 + v01 * jp11 + v02 * jp12
        vj1_1 = v01 * jp10 + v11 * jp11 + v12 * jp12
        vj1_2 = v02 * jp10 + v12 * jp11 + v22 * jp12

        c00 = w - w2 * (jp00 * vj0_0 + jp01 * vj0_1 + jp02 * vj0_2)
        c01 = -w2 * (jp00 * vj1_0 + jp01 * vj1_1 + jp02 * vj1_2)
        c11 = w - w2 * (jp10 * vj1_0 + jp11 * vj1_1 + jp12 * vj1_2)

        jw0_0 = -pz * j01 + py * j02
        jw1_0 = pz * j00 - px * j02
        jw2_0 = -py * j00 + px * j01
        jw0_1 = -pz * j11 + py * j12
        jw1_1 = pz * j10 - px * j12
        jw2_1 = -py * j10 + px * j11

        cols0 = (jw0_0, jw1_0, jw2_0, j00, j01, j02)
        cols1 = (jw0_1, jw1_1, jw2_1, j10, j11, j12)

        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((21, 4), stride=(4, 1)), byte_alignment=16
        )

        idx_out = 0
        for a in cutlass.range_constexpr(6):
            ca0 = cols0[a]
            ca1 = cols1[a]
            t0 = c00 * ca0 + c01 * ca1
            t1 = c01 * ca0 + c11 * ca1
            for b in cutlass.range_constexpr(a, 6):
                wsum = cute.arch.warp_reduction_sum(t0 * cols0[b] + t1 * cols1[b])
                if lane == 0:
                    s_red[idx_out, warp] = wsum
                idx_out = idx_out + 1

        cute.arch.sync_threads()
        if tidx < 21:
            out[t, tidx] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]

    @cute.jit
    def _cute_caspar_schur_precond_launch(
        stream: cuda.CUstream,
        g_Rs: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_vinv: cute.Tensor,
        g_ti: cute.Tensor,
        g_out: cute.Tensor,
    ):
        batch_shape = batch_shape_from_tensor(g_out, 2)
        n_batch = batch_size_from_shape(batch_shape)
        T = g_out.shape[-2]
        _cute_caspar_schur_precond_kernel(
            g_Rs, g_jxc, g_w, g_vinv, g_ti, g_out, batch_shape
        ).launch(
            grid=(T, 1, n_batch),
            block=(_CASPAR_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_caspar_schur_fwd_kernel(
        g_Rs: cute.Tensor,
        g_xp: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_ti: cute.Tensor,
        g_cm: cute.Tensor,
        g_duc: cute.Tensor,
        g_ic: cute.Tensor,
        g_tc: cute.Tensor,
        g_uex: cute.Tensor,
        g_wu: cute.Tensor,
        g_vp: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        has_bc: cutlass.Constexpr[bool],
        has_ext: cutlass.Constexpr[bool],
        soa_vp: cutlass.Constexpr[bool],
    ):
        """Camera-tiled Stage-1 implicit Schur matvec kernel."""
        tidx, _, _ = cute.arch.thread_idx()
        t, _, bidz = cute.arch.block_idx()

        Rs = slice_batch_view(g_Rs, bidz, 3, batch_shape)
        xp = slice_batch_view(g_xp, bidz, 2, batch_shape)
        jxc = slice_batch_view(g_jxc, bidz, 2, batch_shape)
        w_obs = slice_batch_view(g_w, bidz, 1, batch_shape)
        ti = slice_batch_view(g_ti, bidz, 1, batch_shape)
        cm = slice_batch_view(g_cm, bidz, 2, batch_shape)
        duc = slice_batch_view(g_duc, bidz, 2, batch_shape)
        ic = slice_batch_view(g_ic, bidz, 2, batch_shape)
        tc = slice_batch_view(g_tc, bidz, 1, batch_shape)
        uex = slice_batch_view(g_uex, bidz, 2, batch_shape)
        wu = slice_batch_view(g_wu, bidz, 2, batch_shape)
        vp = slice_batch_view(g_vp, bidz, 2, batch_shape)

        m = t * _CASPAR_TX + tidx
        ci = ti[t]

        r00, r01, r02 = Rs[ci, 0, 0], Rs[ci, 0, 1], Rs[ci, 0, 2]
        r10, r11, r12 = Rs[ci, 1, 0], Rs[ci, 1, 1], Rs[ci, 1, 2]
        r20, r21, r22 = Rs[ci, 2, 0], Rs[ci, 2, 1], Rs[ci, 2, 2]
        wx, wy, wz = xp[ci, 0], xp[ci, 1], xp[ci, 2]
        dtx, dty, dtz = xp[ci, 3], xp[ci, 4], xp[ci, 5]

        j00, j01, j02 = jxc[0, m], jxc[1, m], jxc[2, m]
        j10, j11, j12 = jxc[3, m], jxc[4, m], jxc[5, m]
        px, py, pz = jxc[6, m], jxc[7, m], jxc[8, m]
        w = w_obs[m]

        dxc0 = (wy * pz - wz * py) + dtx
        dxc1 = (wz * px - wx * pz) + dty
        dxc2 = (wx * py - wy * px) + dtz

        u0 = j00 * dxc0 + j01 * dxc1 + j02 * dxc2
        u1 = j10 * dxc0 + j11 * dxc1 + j12 * dxc2

        if cutlass.const_expr(has_bc):
            cid = tc[t]
            fx, fy = cm[cid, 0], cm[cid, 1]
            ud, vd = ic[0, m], ic[1, m]
            u_n, v_n = ic[2, m], ic[3, m]
            fx_uid, fy_vid = ic[4, m], ic[5, m]
            neg_rok, r2 = ic[6, m], ic[7, m]
            two = cutlass.Float32(2.0)
            r4 = r2 * r2
            r6 = r4 * r2
            uv2 = two * u_n * v_n
            r2_2u2 = r2 + two * u_n * u_n
            r2_2v2 = r2 + two * v_n * v_n
            d_rad = (
                duc[cid, 4] * r2
                + duc[cid, 5] * r4
                + duc[cid, 8] * r6
                + neg_rok * (duc[cid, 9] * r2 + duc[cid, 10] * r4 + duc[cid, 11] * r6)
            )
            dp1, dp2 = duc[cid, 6], duc[cid, 7]
            u0 = u0 + ud * duc[cid, 0] + duc[cid, 2] + fx_uid * d_rad + fx * (dp1 * uv2 + dp2 * r2_2u2)
            u1 = u1 + vd * duc[cid, 1] + duc[cid, 3] + fy_vid * d_rad + fy * (dp1 * r2_2v2 + dp2 * uv2)
        elif cutlass.const_expr(has_ext):
            u0 = u0 + uex[0, m]
            u1 = u1 + uex[1, m]

        wu0 = w * u0
        wu1 = w * u1
        gxc0 = j00 * wu0 + j10 * wu1
        gxc1 = j01 * wu0 + j11 * wu1
        gxc2 = j02 * wu0 + j12 * wu1
        vp0 = r00 * gxc0 + r10 * gxc1 + r20 * gxc2
        vp1 = r01 * gxc0 + r11 * gxc1 + r21 * gxc2
        vp2 = r02 * gxc0 + r12 * gxc1 + r22 * gxc2

        wu[0, m] = wu0
        wu[1, m] = wu1
        if cutlass.const_expr(soa_vp):
            vp[0, m] = vp0
            vp[1, m] = vp1
            vp[2, m] = vp2
        else:
            vp[m, 0] = vp0
            vp[m, 1] = vp1
            vp[m, 2] = vp2

    @cute.jit
    def _cute_caspar_schur_fwd_launch(
        stream: cuda.CUstream,
        g_Rs: cute.Tensor,
        g_xp: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_ti: cute.Tensor,
        g_cm: cute.Tensor,
        g_duc: cute.Tensor,
        g_ic: cute.Tensor,
        g_tc: cute.Tensor,
        g_uex: cute.Tensor,
        g_wu: cute.Tensor,
        g_vp: cute.Tensor,
        has_bc: cutlass.Constexpr[bool] = False,
        has_ext: cutlass.Constexpr[bool] = False,
        soa_vp: cutlass.Constexpr[bool] = False,
    ):
        batch_shape = batch_shape_from_tensor(g_wu, 2)
        n_batch = batch_size_from_shape(batch_shape)
        M = g_wu.shape[-1]
        T = M // _CASPAR_TX
        _cute_caspar_schur_fwd_kernel(
            g_Rs, g_xp, g_jxc, g_w, g_ti, g_cm, g_duc, g_ic, g_tc, g_uex, g_wu, g_vp,
            batch_shape, has_bc, has_ext, soa_vp,
        ).launch(
            grid=(T, 1, n_batch),
            block=(_CASPAR_TX, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def _cute_caspar_schur_bwd_kernel(
        g_Rs: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_wu: cute.Tensor,
        g_qp: cute.Tensor,
        g_ti: cute.Tensor,
        g_cm: cute.Tensor,
        g_ic: cute.Tensor,
        g_tc: cute.Tensor,
        g_out_p: cute.Tensor,
        g_out_i: cute.Tensor,
        g_diff: cute.Tensor,
        batch_shape: cutlass.Constexpr[tuple],
        has_bc: cutlass.Constexpr[bool],
        return_diff: cutlass.Constexpr[bool],
        soa_q: cutlass.Constexpr[bool],
    ):
        """Camera-tiled Stage-2 implicit Schur matvec & RHS kernel (single barrier)."""
        tidx, _, _ = cute.arch.thread_idx()
        t, _, bidz = cute.arch.block_idx()

        Rs = slice_batch_view(g_Rs, bidz, 3, batch_shape)
        jxc = slice_batch_view(g_jxc, bidz, 2, batch_shape)
        w_obs = slice_batch_view(g_w, bidz, 1, batch_shape)
        wu = slice_batch_view(g_wu, bidz, 2, batch_shape)
        qp = slice_batch_view(g_qp, bidz, 2, batch_shape)
        ti = slice_batch_view(g_ti, bidz, 1, batch_shape)
        cm = slice_batch_view(g_cm, bidz, 2, batch_shape)
        ic = slice_batch_view(g_ic, bidz, 2, batch_shape)
        tc = slice_batch_view(g_tc, bidz, 1, batch_shape)
        out_p = slice_batch_view(g_out_p, bidz, 2, batch_shape)
        out_i = slice_batch_view(g_out_i, bidz, 2, batch_shape)
        diff_o = slice_batch_view(g_diff, bidz, 2, batch_shape)

        m = t * _CASPAR_TX + tidx
        ci = ti[t]
        lane = tidx & 31
        warp = tidx >> 5

        r00, r01, r02 = Rs[ci, 0, 0], Rs[ci, 0, 1], Rs[ci, 0, 2]
        r10, r11, r12 = Rs[ci, 1, 0], Rs[ci, 1, 1], Rs[ci, 1, 2]
        r20, r21, r22 = Rs[ci, 2, 0], Rs[ci, 2, 1], Rs[ci, 2, 2]

        j00, j01, j02 = jxc[0, m], jxc[1, m], jxc[2, m]
        j10, j11, j12 = jxc[3, m], jxc[4, m], jxc[5, m]
        px, py, pz = jxc[6, m], jxc[7, m], jxc[8, m]
        w = w_obs[m]
        wu0, wu1 = wu[0, m], wu[1, m]

        qx = qp[0, m] if cutlass.const_expr(soa_q) else qp[m, 0]
        qy = qp[1, m] if cutlass.const_expr(soa_q) else qp[m, 1]
        qz = qp[2, m] if cutlass.const_expr(soa_q) else qp[m, 2]

        rq0 = r00 * qx + r01 * qy + r02 * qz
        rq1 = r10 * qx + r11 * qy + r12 * qz
        rq2 = r20 * qx + r21 * qy + r22 * qz

        d0 = wu0 - w * (j00 * rq0 + j01 * rq1 + j02 * rq2)
        d1 = wu1 - w * (j10 * rq0 + j11 * rq1 + j12 * rq2)

        if cutlass.const_expr(return_diff and not has_bc):
            diff_o[0, m] = d0
            diff_o[1, m] = d1

        gxc0 = j00 * d0 + j10 * d1
        gxc1 = j01 * d0 + j11 * d1
        gxc2 = j02 * d0 + j12 * d1

        n_red = 18 if cutlass.const_expr(has_bc) else 6
        smem = cmem.SmemAllocator()
        s_red = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((n_red, 4), stride=(4, 1)), byte_alignment=16
        )

        yp_vals = (
            cute.arch.warp_reduction_sum(py * gxc2 - pz * gxc1),
            cute.arch.warp_reduction_sum(pz * gxc0 - px * gxc2),
            cute.arch.warp_reduction_sum(px * gxc1 - py * gxc0),
            cute.arch.warp_reduction_sum(gxc0),
            cute.arch.warp_reduction_sum(gxc1),
            cute.arch.warp_reduction_sum(gxc2),
        )
        if lane == 0:
            for k in cutlass.range_constexpr(6):
                s_red[k, warp] = yp_vals[k]

        if cutlass.const_expr(has_bc):
            cid = tc[t]
            fx, fy = cm[cid, 0], cm[cid, 1]
            ud, vd = ic[0, m], ic[1, m]
            u_n, v_n = ic[2, m], ic[3, m]
            fx_uid, fy_vid = ic[4, m], ic[5, m]
            neg_rok, r2 = ic[6, m], ic[7, m]
            two = cutlass.Float32(2.0)
            r4 = r2 * r2
            r6 = r4 * r2
            uv2 = two * u_n * v_n
            r2_2u2 = r2 + two * u_n * u_n
            r2_2v2 = r2 + two * v_n * v_n
            comb_rad = d0 * fx_uid + d1 * fy_vid
            comb_den = comb_rad * neg_rok
            yi_vals = (
                cute.arch.warp_reduction_sum(d0 * ud),
                cute.arch.warp_reduction_sum(d1 * vd),
                cute.arch.warp_reduction_sum(d0),
                cute.arch.warp_reduction_sum(d1),
                cute.arch.warp_reduction_sum(comb_rad * r2),
                cute.arch.warp_reduction_sum(comb_rad * r4),
                cute.arch.warp_reduction_sum(d0 * (fx * uv2) + d1 * (fy * r2_2v2)),
                cute.arch.warp_reduction_sum(d0 * (fx * r2_2u2) + d1 * (fy * uv2)),
                cute.arch.warp_reduction_sum(comb_rad * r6),
                cute.arch.warp_reduction_sum(comb_den * r2),
                cute.arch.warp_reduction_sum(comb_den * r4),
                cute.arch.warp_reduction_sum(comb_den * r6),
            )
            if lane == 0:
                for k in cutlass.range_constexpr(12):
                    s_red[6 + k, warp] = yi_vals[k]

        cute.arch.sync_threads()
        if tidx < 6:
            out_p[t, tidx] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]
        elif cutlass.const_expr(has_bc):
            if tidx < 18:
                out_i[t, tidx - 6] = s_red[tidx, 0] + s_red[tidx, 1] + s_red[tidx, 2] + s_red[tidx, 3]

    @cute.jit
    def _cute_caspar_schur_bwd_launch(
        stream: cuda.CUstream,
        g_Rs: cute.Tensor,
        g_jxc: cute.Tensor,
        g_w: cute.Tensor,
        g_wu: cute.Tensor,
        g_qp: cute.Tensor,
        g_ti: cute.Tensor,
        g_cm: cute.Tensor,
        g_ic: cute.Tensor,
        g_tc: cute.Tensor,
        g_out_p: cute.Tensor,
        g_out_i: cute.Tensor,
        g_diff: cute.Tensor,
        has_bc: cutlass.Constexpr[bool] = False,
        return_diff: cutlass.Constexpr[bool] = False,
        soa_q: cutlass.Constexpr[bool] = False,
    ):
        batch_shape = batch_shape_from_tensor(g_out_p, 2)
        n_batch = batch_size_from_shape(batch_shape)
        T = g_out_p.shape[-2]
        _cute_caspar_schur_bwd_kernel(
            g_Rs, g_jxc, g_w, g_wu, g_qp, g_ti, g_cm, g_ic, g_tc, g_out_p, g_out_i, g_diff,
            batch_shape, has_bc, return_diff, soa_q,
        ).launch(
            grid=(T, 1, n_batch),
            block=(_CASPAR_TX, 1, 1),
            stream=stream,
        )


def cute_caspar_tiled_bc_linearize(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_bc: jnp.ndarray,
    X_m: jnp.ndarray,
    r_m: jnp.ndarray,
    w_m: jnp.ndarray,
    tile_img: jnp.ndarray,
    tile_cam: jnp.ndarray,
    *,
    compute_intr_cache: bool = False,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    Optional[jnp.ndarray],
    Optional[jnp.ndarray],
    Optional[jnp.ndarray],
]:
    """Camera-tiled 128-wide FP32 fused Brown-Conrady CASPAR linearization via CuTe DSL."""
    T = int(tile_img.shape[0])
    M = int(X_m.shape[0])
    assert M == T * 128, f"Expected M == T * 128, got M={M}, T={T}"

    if (
        has_cute_dsl()
        and not _is_ad_tracing(Rs, ts, cam_bc, X_m, r_m, w_m)
        and Rs.dtype == jnp.float32
        and ts.dtype == jnp.float32
        and cam_bc.dtype == jnp.float32
        and X_m.dtype == jnp.float32
        and r_m.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and T >= 1
    ):
        ic_shape = (8, M) if compute_intr_cache else (1, 1)
        ti_shape = (T, 12) if compute_intr_cache else (1, 1)
        jxc_o, vs_o, gpt_o, tud_o, tgp_o, ic_o, tuid_o, tgi_o = cute_call(
            _cute_caspar_bc_lin_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((9, M), jnp.float32),
                jax.ShapeDtypeStruct((M, 6), jnp.float32),
                jax.ShapeDtypeStruct((M, 3), jnp.float32),
                jax.ShapeDtypeStruct((T, 6), jnp.float32),
                jax.ShapeDtypeStruct((T, 6), jnp.float32),
                jax.ShapeDtypeStruct(ic_shape, jnp.float32),
                jax.ShapeDtypeStruct(ti_shape, jnp.float32),
                jax.ShapeDtypeStruct(ti_shape, jnp.float32),
            ),
            compute_intr_cache=compute_intr_cache,
        )(Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam)
        if compute_intr_cache:
            return jxc_o, vs_o, gpt_o, tud_o, tgp_o, ic_o, tuid_o, tgi_o
        return jxc_o, vs_o, gpt_o, tud_o, tgp_o, None, None, None

    # Exact XLA fallback
    dtype = Rs.dtype
    R_t = Rs[tile_img]
    t_t = ts[tile_img]
    c_t = cam_bc[tile_cam]
    X_t = X_m.reshape(T, 128, 3)
    r_t = r_m.reshape(T, 128, 2)
    w_t = w_m.reshape(T, 128)
    jxc_t, vs_t, gpt_t, tud_t, tgp_t, ic_t, tuid_t, tgi_t = _bc_linearize_tile(
        _extract_R_tile_xla(R_t),
        (t_t[:, 0:1], t_t[:, 1:2], t_t[:, 2:3]),
        (
            c_t[:, 0:1], c_t[:, 1:2],
            c_t[:, 4:5], c_t[:, 5:6], c_t[:, 6:7], c_t[:, 7:8],
            c_t[:, 8:9], c_t[:, 9:10], c_t[:, 10:11], c_t[:, 11:12],
        ),
        X_t[..., 0],
        X_t[..., 1],
        X_t[..., 2],
        r_t[..., 0],
        r_t[..., 1],
        w_t,
        dtype=dtype,
        compute_intr_cache=compute_intr_cache,
        reduce_axis=1,
    )
    jxc_prot = jnp.stack(jxc_t, axis=0).reshape(9, M)
    V_sym_m = jnp.stack(vs_t, axis=-1).reshape(M, 6)
    g_pt_m = jnp.stack(gpt_t, axis=-1).reshape(M, 3)
    tile_U_diag = jnp.stack(tud_t, axis=-1)
    tile_g_pose = jnp.stack(tgp_t, axis=-1)
    if not compute_intr_cache:
        return jxc_prot, V_sym_m, g_pt_m, tile_U_diag, tile_g_pose, None, None, None
    bc_ic = jnp.stack(ic_t, axis=0).reshape(8, M)
    tile_U_intr_diag = jnp.stack(tuid_t, axis=-1)
    tile_g_intr = jnp.stack(tgi_t, axis=-1)
    return jxc_prot, V_sym_m, g_pt_m, tile_U_diag, tile_g_pose, bc_ic, tile_U_intr_diag, tile_g_intr


def cute_caspar_tiled_schur_precond(
    Rs: jnp.ndarray,
    jxc_prot: jnp.ndarray,
    w_m: jnp.ndarray,
    V_inv_m: jnp.ndarray,
    tile_img: jnp.ndarray,
) -> jnp.ndarray:
    """Single-pass camera-tiled exact 6x6 Schur-Jacobi block preconditioner via CuTe DSL."""
    T = int(tile_img.shape[0])
    if (
        has_cute_dsl()
        and not _is_ad_tracing(Rs, jxc_prot, w_m, V_inv_m)
        and Rs.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and V_inv_m.dtype == jnp.float32
        and T >= 1
    ):
        return cute_call(
            _cute_caspar_schur_precond_launch,
            output_shape_dtype=jax.ShapeDtypeStruct((T, 21), jnp.float32),
        )(Rs, jxc_prot, w_m, V_inv_m, tile_img)

    R_t = Rs[tile_img]
    j_t = jxc_prot.reshape(9, T, 128)
    w_t = w_m.reshape(T, 128)
    v_t = V_inv_m.reshape(T, 128, 6)
    outs = _schur_precond_tile(
        _extract_R_tile_xla(R_t),
        tuple(j_t[k] for k in range(9)),
        w_t,
        tuple(v_t[..., k] for k in range(6)),
        reduce_axis=1,
    )
    return jnp.stack(outs, axis=-1)


def cute_caspar_tiled_schur_fwd(
    Rs: jnp.ndarray,
    x_pose: jnp.ndarray,
    jxc_prot: jnp.ndarray,
    w_m: jnp.ndarray,
    tile_img: jnp.ndarray,
    *,
    cam_bc: Optional[jnp.ndarray] = None,
    du_cam_12: Optional[jnp.ndarray] = None,
    bc_ic: Optional[jnp.ndarray] = None,
    tile_cam: Optional[jnp.ndarray] = None,
    u_intr_ext: Optional[jnp.ndarray] = None,
    soa_vp: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Camera-tiled Stage-1 implicit Schur matvec via CuTe DSL."""
    T = int(tile_img.shape[0])
    M = int(w_m.shape[0])
    has_bc = (
        cam_bc is not None
        and du_cam_12 is not None
        and bc_ic is not None
        and tile_cam is not None
    )
    has_ext = (not has_bc) and (u_intr_ext is not None)

    if (
        has_cute_dsl()
        and not _is_ad_tracing(Rs, x_pose, jxc_prot, w_m, cam_bc, du_cam_12, bc_ic, u_intr_ext)
        and Rs.dtype == jnp.float32
        and x_pose.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and ((not has_bc) or (cam_bc.dtype == jnp.float32 and du_cam_12.dtype == jnp.float32 and bc_ic.dtype == jnp.float32))
        and ((not has_ext) or u_intr_ext.dtype == jnp.float32)
        and T >= 1
    ):
        cm_a = cam_bc if has_bc else jnp.zeros((1, 12), dtype=jnp.float32)
        duc_a = du_cam_12 if has_bc else jnp.zeros((1, 12), dtype=jnp.float32)
        ic_a = bc_ic if has_bc else jnp.zeros((1, 1), dtype=jnp.float32)
        tc_a = tile_cam if has_bc else jnp.zeros((1,), dtype=jnp.int32)
        uex_a = u_intr_ext if has_ext else jnp.zeros((1, 1), dtype=jnp.float32)
        return cute_call(
            _cute_caspar_schur_fwd_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((2, M), jnp.float32),
                jax.ShapeDtypeStruct((3, M) if soa_vp else (M, 3), jnp.float32),
            ),
            has_bc=has_bc,
            has_ext=has_ext,
            soa_vp=soa_vp,
        )(Rs, x_pose, jxc_prot, w_m, tile_img, cm_a, duc_a, ic_a, tc_a, uex_a)

    # Exact XLA fallback
    dtype = Rs.dtype
    R_t = Rs[tile_img]
    xp_t = x_pose[tile_img]
    j_t = jxc_prot.reshape(9, T, 128)
    w_t = w_m.reshape(T, 128)
    bc_args = None
    u_ext = None
    if has_bc:
        c_t = cam_bc[tile_cam]
        du_t = du_cam_12[tile_cam]
        ic_t = bc_ic.reshape(8, T, 128)
        bc_args = (
            c_t[:, 0:1],
            c_t[:, 1:2],
            tuple(ic_t[k] for k in range(8)),
            tuple(du_t[:, k : k + 1] for k in range(12)),
        )
    elif has_ext:
        ue = u_intr_ext.reshape(2, T, 128)
        u_ext = (ue[0], ue[1])
    wu0, wu1, vp0, vp1, vp2 = _schur_fwd_tile(
        _extract_R_tile_xla(R_t),
        tuple(xp_t[:, k : k + 1] for k in range(6)),
        tuple(j_t[k] for k in range(9)),
        w_t,
        bc_args=bc_args,
        u_ext=u_ext,
        dtype=dtype,
    )
    if soa_vp:
        vp_m = jnp.stack([vp0, vp1, vp2], axis=0).reshape(3, M)
    else:
        vp_m = jnp.stack([vp0, vp1, vp2], axis=-1).reshape(M, 3)
    return jnp.stack([wu0, wu1], axis=0).reshape(2, M), vp_m


def cute_caspar_tiled_schur_bwd(
    Rs: jnp.ndarray,
    jxc_prot: jnp.ndarray,
    w_m: jnp.ndarray,
    wu: jnp.ndarray,
    q_pt_m: jnp.ndarray,
    tile_img: jnp.ndarray,
    *,
    cam_bc: Optional[jnp.ndarray] = None,
    bc_ic: Optional[jnp.ndarray] = None,
    tile_cam: Optional[jnp.ndarray] = None,
    return_diff: bool = False,
    soa_q: bool = False,
):
    """Camera-tiled Stage-2 implicit Schur matvec & RHS kernel via CuTe DSL."""
    T = int(tile_img.shape[0])
    M = int(w_m.shape[0])
    has_bc = cam_bc is not None and bc_ic is not None and tile_cam is not None

    if (
        has_cute_dsl()
        and not _is_ad_tracing(Rs, jxc_prot, w_m, wu, q_pt_m, cam_bc, bc_ic)
        and Rs.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and wu.dtype == jnp.float32
        and q_pt_m.dtype == jnp.float32
        and ((not has_bc) or (cam_bc.dtype == jnp.float32 and bc_ic.dtype == jnp.float32))
        and T >= 1
    ):
        cm_a = cam_bc if has_bc else jnp.zeros((1, 12), dtype=jnp.float32)
        ic_a = bc_ic if has_bc else jnp.zeros((1, 1), dtype=jnp.float32)
        tc_a = tile_cam if has_bc else jnp.zeros((1,), dtype=jnp.int32)
        oi_shape = (T, 12) if has_bc else (1, 1)
        df_shape = (2, M) if (return_diff and not has_bc) else (1, 1)
        out_p, out_i, diff_o = cute_call(
            _cute_caspar_schur_bwd_launch,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((T, 6), jnp.float32),
                jax.ShapeDtypeStruct(oi_shape, jnp.float32),
                jax.ShapeDtypeStruct(df_shape, jnp.float32),
            ),
            has_bc=has_bc,
            return_diff=return_diff,
            soa_q=soa_q,
        )(Rs, jxc_prot, w_m, wu, q_pt_m, tile_img, cm_a, ic_a, tc_a)
        if has_bc:
            return out_p, out_i
        if return_diff:
            return out_p, diff_o
        return out_p

    # Exact XLA fallback
    dtype = Rs.dtype
    R_t = Rs[tile_img]
    j_t = jxc_prot.reshape(9, T, 128)
    w_t = w_m.reshape(T, 128)
    wu_t = wu.reshape(2, T, 128)
    if soa_q:
        q_t = q_pt_m.reshape(3, T, 128)
        qx, qy, qz = q_t[0], q_t[1], q_t[2]
    else:
        q_t = q_pt_m.reshape(T, 128, 3)
        qx, qy, qz = q_t[..., 0], q_t[..., 1], q_t[..., 2]
    bc_args = None
    if has_bc:
        c_t = cam_bc[tile_cam]
        ic_t = bc_ic.reshape(8, T, 128)
        bc_args = (c_t[:, 0:1], c_t[:, 1:2], tuple(ic_t[k] for k in range(8)))
    d0, d1, yp_t, yi_t = _schur_bwd_tile(
        _extract_R_tile_xla(R_t),
        tuple(j_t[k] for k in range(9)),
        w_t,
        wu_t[0],
        wu_t[1],
        qx,
        qy,
        qz,
        bc_args=bc_args,
        dtype=dtype,
        reduce_axis=1,
    )
    tile_y_pose = jnp.stack(yp_t, axis=-1)
    if has_bc:
        return tile_y_pose, jnp.stack(yi_t, axis=-1)
    if return_diff:
        return tile_y_pose, jnp.stack([d0, d1], axis=0).reshape(2, M)
    return tile_y_pose


__all__ = [
    "cute_caspar_tiled_bc_linearize",
    "cute_caspar_tiled_schur_bwd",
    "cute_caspar_tiled_schur_fwd",
    "cute_caspar_tiled_schur_precond",
]

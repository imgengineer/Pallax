"""Pallas Mosaic GPU camera-tiled kernels for the CASPAR Bundle Adjustment backend."""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp

import pallax.kernels.mosaic as _mk
from pallax.kernels.backend import resolve_kernel_backend
from .runtime import _is_ad_tracing, _sm75_clip, pl, plgpu


def _cap_hi(val, hi):
    """``sm_75``-safe upper cap via ``jnp.where`` (avoids ``min.NaN.f32`` PTX)."""
    return jnp.where(val > hi, hi, val)


def _sum_tile(val, reduce_axis: Optional[int]):
    return jnp.sum(val) if reduce_axis is None else jnp.sum(val, axis=reduce_axis)


def _bc_linearize_tile(
    R_entries,
    t_entries,
    cam_entries,
    xx,
    xy,
    xz,
    rx,
    ry,
    w,
    *,
    dtype,
    compute_intr_cache: bool,
    reduce_axis: Optional[int],
):
    """Shared Pallas/XLA Brown-Conrady linearization algebra for 128-obs camera tiles."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R_entries
    tx, ty, tz = t_entries
    fx, fy, k1, k2, p1, p2, k3, k4, k5, k6 = cam_entries

    is_f32 = dtype == jnp.float32
    eps = jnp.asarray(1e-9, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    six = jnp.asarray(6.0, dtype=dtype)

    px = r00 * xx + r01 * xy + r02 * xz
    py = r10 * xx + r11 * xy + r12 * xz
    pz = r20 * xx + r21 * xy + r22 * xz

    cx_p = px + tx
    cy_p = py + ty
    cz_p = pz + tz

    w_ok = w > zero
    z_ok = jnp.abs(cz_p) > eps
    safe_z = jnp.where(z_ok, cz_p, jnp.where(cz_p >= zero, eps, -eps))
    inv_z = one / safe_z
    z_ok_f = z_ok.astype(dtype)

    uv_lim = jnp.asarray(1e3 if is_f32 else 1e6, dtype=dtype)
    u = jnp.where(w_ok, _sm75_clip(cx_p * inv_z, -uv_lim, uv_lim), zero)
    v = jnp.where(w_ok, _sm75_clip(cy_p * inv_z, -uv_lim, uv_lim), zero)
    u2 = u * u
    v2 = v * v
    uv = u * v
    r2 = u2 + v2
    r4 = r2 * r2
    r6 = r4 * r2

    num = one + k1 * r2 + k2 * r4 + k3 * r6
    den = one + k4 * r2 + k5 * r4 + k6 * r6
    den_ok = jnp.abs(den) > eps
    safe_den = jnp.where(den_ok, den, eps)
    inv_den = one / safe_den
    rho = num * inv_den

    dnum_dr2 = k1 + two * k2 * r2 + three * k3 * r4
    dden_dr2 = jnp.where(den_ok, k4 + two * k5 * r2 + three * k6 * r4, zero)
    drho_dr2 = (dnum_dr2 - rho * dden_dr2) * inv_den

    wrx = w * rx
    wry = w * ry

    ic_tuple = None
    tuid_tuple = None
    tgi_tuple = None
    if compute_intr_cache:
        ud = u * rho + two * p1 * uv + p2 * (r2 + two * u2)
        vd = v * rho + p1 * (r2 + two * v2) + two * p2 * uv
        fx_uid = fx * u * inv_den
        fy_vid = fy * v * inv_den
        neg_rok = -rho * den_ok.astype(dtype)
        ic_tuple = (ud, vd, u, v, fx_uid, fy_vid, neg_rok, r2)

        uv2 = two * uv
        r2_2u2 = r2 + two * u2
        r2_2v2 = r2 + two * v2
        d_rad_raw = fx_uid * fx_uid + fy_vid * fy_vid
        d_rad_sq = _cap_hi(d_rad_raw, jnp.asarray(1e16, dtype=dtype)) if is_f32 else d_rad_raw
        neg_sq = _cap_hi(neg_rok * neg_rok, jnp.asarray(1e10, dtype=dtype)) if is_f32 else neg_rok * neg_rok
        d_den_sq = _cap_hi(d_rad_sq * neg_sq, jnp.asarray(1e16, dtype=dtype)) if is_f32 else d_rad_sq * neg_sq
        r4_d = _cap_hi(r4, jnp.asarray(1e9, dtype=dtype)) if is_f32 else r4
        r6_d = _cap_hi(r6, jnp.asarray(1e9, dtype=dtype)) if is_f32 else r6
        p1_0 = fx * uv2
        p1_1 = fy * r2_2v2
        p2_0 = fx * r2_2u2
        p2_1 = fy * uv2
        comb_rad = fx_uid * wrx + fy_vid * wry
        comb_den = comb_rad * neg_rok

        sq_cap = jnp.asarray(1e30, dtype=dtype)
        ud2 = _cap_hi(ud * ud, sq_cap) if is_f32 else ud * ud
        vd2 = _cap_hi(vd * vd, sq_cap) if is_f32 else vd * vd
        p1_sq = _cap_hi(p1_0 * p1_0 + p1_1 * p1_1, sq_cap) if is_f32 else p1_0 * p1_0 + p1_1 * p1_1
        p2_sq = _cap_hi(p2_0 * p2_0 + p2_1 * p2_1, sq_cap) if is_f32 else p2_0 * p2_0 + p2_1 * p2_1
        sum_w = _sum_tile(w, reduce_axis)
        tuid_tuple = (
            _sum_tile(w * ud2, reduce_axis),
            _sum_tile(w * vd2, reduce_axis),
            sum_w,
            sum_w,
            _sum_tile(w * (d_rad_sq * r4_d), reduce_axis),
            _sum_tile(w * (d_rad_sq * (r4_d * r4_d)), reduce_axis),
            _sum_tile(w * p1_sq, reduce_axis),
            _sum_tile(w * p2_sq, reduce_axis),
            _sum_tile(w * (d_rad_sq * (r6_d * r6_d)), reduce_axis),
            _sum_tile(w * (d_den_sq * r4_d), reduce_axis),
            _sum_tile(w * (d_den_sq * (r4_d * r4_d)), reduce_axis),
            _sum_tile(w * (d_den_sq * (r6_d * r6_d)), reduce_axis),
        )
        tgi_tuple = (
            _sum_tile(ud * wrx, reduce_axis),
            _sum_tile(vd * wry, reduce_axis),
            _sum_tile(wrx, reduce_axis),
            _sum_tile(wry, reduce_axis),
            _sum_tile(comb_rad * r2, reduce_axis),
            _sum_tile(comb_rad * r4, reduce_axis),
            _sum_tile(p1_0 * wrx + p1_1 * wry, reduce_axis),
            _sum_tile(p2_0 * wrx + p2_1 * wry, reduce_axis),
            _sum_tile(comb_rad * r6, reduce_axis),
            _sum_tile(comb_den * r2, reduce_axis),
            _sum_tile(comb_den * r4, reduce_axis),
            _sum_tile(comb_den * r6, reduce_axis),
        )

    dud_du = rho + two * u2 * drho_dr2 + two * p1 * v + six * p2 * u
    dud_dv = two * uv * drho_dr2 + two * p1 * u + two * p2 * v
    dvd_du = dud_dv
    dvd_dv = rho + two * v2 * drho_dr2 + six * p1 * v + two * p2 * u

    fx_iz = jnp.where(w_ok, fx * inv_z, zero)
    fy_iz = jnp.where(w_ok, fy * inv_z, zero)
    j_lim = jnp.asarray(1e6 if is_f32 else 1e12, dtype=dtype)
    j00 = _sm75_clip(fx_iz * dud_du, -j_lim, j_lim)
    j01 = _sm75_clip(fx_iz * dud_dv, -j_lim, j_lim)
    j02 = _sm75_clip(-fx_iz * (dud_du * u + dud_dv * v) * z_ok_f, -j_lim, j_lim)
    j10 = _sm75_clip(fy_iz * dvd_du, -j_lim, j_lim)
    j11 = _sm75_clip(fy_iz * dvd_dv, -j_lim, j_lim)
    j12 = _sm75_clip(-fy_iz * (dvd_du * u + dvd_dv * v) * z_ok_f, -j_lim, j_lim)

    jxc_tuple = (j00, j01, j02, j10, j11, j12, px, py, pz)

    # J_pt = J_xc @ R[ci] -> store V_sym_m (M, 6) and g_pt_m (M, 3) ONLY (no J_pt HBM!)
    jp00 = _sm75_clip(j00 * r00 + j01 * r10 + j02 * r20, -j_lim, j_lim)
    jp01 = _sm75_clip(j00 * r01 + j01 * r11 + j02 * r21, -j_lim, j_lim)
    jp02 = _sm75_clip(j00 * r02 + j01 * r12 + j02 * r22, -j_lim, j_lim)
    jp10 = _sm75_clip(j10 * r00 + j11 * r10 + j12 * r20, -j_lim, j_lim)
    jp11 = _sm75_clip(j10 * r01 + j11 * r11 + j12 * r21, -j_lim, j_lim)
    jp12 = _sm75_clip(j10 * r02 + j11 * r12 + j12 * r22, -j_lim, j_lim)

    vs_tuple = (
        w * (jp00 * jp00 + jp10 * jp10),
        w * (jp00 * jp01 + jp10 * jp11),
        w * (jp00 * jp02 + jp10 * jp12),
        w * (jp01 * jp01 + jp11 * jp11),
        w * (jp01 * jp02 + jp11 * jp12),
        w * (jp02 * jp02 + jp12 * jp12),
    )
    gpt_tuple = (
        jp00 * wrx + jp10 * wry,
        jp01 * wrx + jp11 * wry,
        jp02 * wrx + jp12 * wry,
    )

    jw0_0 = _sm75_clip(-pz * j01 + py * j02, -j_lim, j_lim)
    jw1_0 = _sm75_clip(pz * j00 - px * j02, -j_lim, j_lim)
    jw2_0 = _sm75_clip(-py * j00 + px * j01, -j_lim, j_lim)
    jw0_1 = _sm75_clip(-pz * j11 + py * j12, -j_lim, j_lim)
    jw1_1 = _sm75_clip(pz * j10 - px * j12, -j_lim, j_lim)
    jw2_1 = _sm75_clip(-py * j10 + px * j11, -j_lim, j_lim)

    tud_tuple = (
        _sum_tile(w * (jw0_0 * jw0_0 + jw0_1 * jw0_1), reduce_axis),
        _sum_tile(w * (jw1_0 * jw1_0 + jw1_1 * jw1_1), reduce_axis),
        _sum_tile(w * (jw2_0 * jw2_0 + jw2_1 * jw2_1), reduce_axis),
        _sum_tile(w * (j00 * j00 + j10 * j10), reduce_axis),
        _sum_tile(w * (j01 * j01 + j11 * j11), reduce_axis),
        _sum_tile(w * (j02 * j02 + j12 * j12), reduce_axis),
    )
    tgp_tuple = (
        _sum_tile(jw0_0 * wrx + jw0_1 * wry, reduce_axis),
        _sum_tile(jw1_0 * wrx + jw1_1 * wry, reduce_axis),
        _sum_tile(jw2_0 * wrx + jw2_1 * wry, reduce_axis),
        _sum_tile(j00 * wrx + j10 * wry, reduce_axis),
        _sum_tile(j01 * wrx + j11 * wry, reduce_axis),
        _sum_tile(j02 * wrx + j12 * wry, reduce_axis),
    )
    return jxc_tuple, vs_tuple, gpt_tuple, tud_tuple, tgp_tuple, ic_tuple, tuid_tuple, tgi_tuple


def _schur_precond_tile(R_entries, j_entries, w, v_entries, *, reduce_axis: Optional[int]):
    """Shared Pallas/XLA 6x6 upper-triangle Schur-Jacobi preconditioner contraction."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R_entries
    j00, j01, j02, j10, j11, j12, px, py, pz = j_entries
    v00, v01, v02, v11, v12, v22 = v_entries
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
    outs = []
    for a in range(6):
        ca0, ca1 = cols0[a], cols1[a]
        t0 = c00 * ca0 + c01 * ca1
        t1 = c01 * ca0 + c11 * ca1
        for b in range(a, 6):
            outs.append(_sum_tile(t0 * cols0[b] + t1 * cols1[b], reduce_axis))
    return tuple(outs)


def _schur_fwd_tile(R_entries, xp_entries, j_entries, w, *, bc_args=None, u_ext=None, dtype):
    """Shared Pallas/XLA Stage-1 implicit Schur forward matvec tile."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R_entries
    wx, wy, wz, dtx, dty, dtz = xp_entries
    j00, j01, j02, j10, j11, j12, px, py, pz = j_entries
    two = jnp.asarray(2.0, dtype=dtype)

    dxc0 = (wy * pz - wz * py) + dtx
    dxc1 = (wz * px - wx * pz) + dty
    dxc2 = (wx * py - wy * px) + dtz

    u0 = j00 * dxc0 + j01 * dxc1 + j02 * dxc2
    u1 = j10 * dxc0 + j11 * dxc1 + j12 * dxc2

    if bc_args is not None:
        fx, fy, ic_entries, duc_entries = bc_args
        ud, vd, u_n, v_n, fx_uid, fy_vid, neg_rok, r2 = ic_entries
        r4 = r2 * r2
        r6 = r4 * r2
        uv2 = two * u_n * v_n
        r2_2u2 = r2 + two * u_n * u_n
        r2_2v2 = r2 + two * v_n * v_n
        d_rad = (
            duc_entries[4] * r2
            + duc_entries[5] * r4
            + duc_entries[8] * r6
            + neg_rok * (duc_entries[9] * r2 + duc_entries[10] * r4 + duc_entries[11] * r6)
        )
        dp1, dp2 = duc_entries[6], duc_entries[7]
        u0 = u0 + ud * duc_entries[0] + duc_entries[2] + fx_uid * d_rad + fx * (dp1 * uv2 + dp2 * r2_2u2)
        u1 = u1 + vd * duc_entries[1] + duc_entries[3] + fy_vid * d_rad + fy * (dp1 * r2_2v2 + dp2 * uv2)
    elif u_ext is not None:
        u0 = u0 + u_ext[0]
        u1 = u1 + u_ext[1]

    wu0 = w * u0
    wu1 = w * u1
    gxc0 = j00 * wu0 + j10 * wu1
    gxc1 = j01 * wu0 + j11 * wu1
    gxc2 = j02 * wu0 + j12 * wu1
    vp0 = r00 * gxc0 + r10 * gxc1 + r20 * gxc2
    vp1 = r01 * gxc0 + r11 * gxc1 + r21 * gxc2
    vp2 = r02 * gxc0 + r12 * gxc1 + r22 * gxc2
    return wu0, wu1, vp0, vp1, vp2


def _schur_bwd_tile(
    R_entries,
    j_entries,
    w,
    wu0,
    wu1,
    qx,
    qy,
    qz,
    *,
    bc_args=None,
    dtype,
    reduce_axis: Optional[int],
):
    """Shared Pallas/XLA Stage-2 implicit Schur backward matvec tile."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = R_entries
    j00, j01, j02, j10, j11, j12, px, py, pz = j_entries
    two = jnp.asarray(2.0, dtype=dtype)

    rq0 = r00 * qx + r01 * qy + r02 * qz
    rq1 = r10 * qx + r11 * qy + r12 * qz
    rq2 = r20 * qx + r21 * qy + r22 * qz

    d0 = wu0 - w * (j00 * rq0 + j01 * rq1 + j02 * rq2)
    d1 = wu1 - w * (j10 * rq0 + j11 * rq1 + j12 * rq2)

    gxc0 = j00 * d0 + j10 * d1
    gxc1 = j01 * d0 + j11 * d1
    gxc2 = j02 * d0 + j12 * d1

    yp_tuple = (
        _sum_tile(py * gxc2 - pz * gxc1, reduce_axis),
        _sum_tile(pz * gxc0 - px * gxc2, reduce_axis),
        _sum_tile(px * gxc1 - py * gxc0, reduce_axis),
        _sum_tile(gxc0, reduce_axis),
        _sum_tile(gxc1, reduce_axis),
        _sum_tile(gxc2, reduce_axis),
    )

    yi_tuple = None
    if bc_args is not None:
        fx, fy, ic_entries = bc_args
        ud, vd, u_n, v_n, fx_uid, fy_vid, neg_rok, r2 = ic_entries
        r4 = r2 * r2
        r6 = r4 * r2
        uv2 = two * u_n * v_n
        r2_2u2 = r2 + two * u_n * u_n
        r2_2v2 = r2 + two * v_n * v_n
        comb_rad = d0 * fx_uid + d1 * fy_vid
        comb_den = comb_rad * neg_rok
        yi_tuple = (
            _sum_tile(d0 * ud, reduce_axis),
            _sum_tile(d1 * vd, reduce_axis),
            _sum_tile(d0, reduce_axis),
            _sum_tile(d1, reduce_axis),
            _sum_tile(comb_rad * r2, reduce_axis),
            _sum_tile(comb_rad * r4, reduce_axis),
            _sum_tile(d0 * (fx * uv2) + d1 * (fy * r2_2v2), reduce_axis),
            _sum_tile(d0 * (fx * r2_2u2) + d1 * (fy * uv2), reduce_axis),
            _sum_tile(comb_rad * r6, reduce_axis),
            _sum_tile(comb_den * r2, reduce_axis),
            _sum_tile(comb_den * r4, reduce_axis),
            _sum_tile(comb_den * r6, reduce_axis),
        )
    return d0, d1, yp_tuple, yi_tuple


def _extract_R_tile_xla(R_t: jnp.ndarray):
    return (
        R_t[:, 0:1, 0], R_t[:, 0:1, 1], R_t[:, 0:1, 2],
        R_t[:, 1:2, 0], R_t[:, 1:2, 1], R_t[:, 1:2, 2],
        R_t[:, 2:3, 0], R_t[:, 2:3, 1], R_t[:, 2:3, 2],
    )


def _extract_R_gmem(Rs_g, ci):
    return (
        Rs_g[ci, 0, 0], Rs_g[ci, 0, 1], Rs_g[ci, 0, 2],
        Rs_g[ci, 1, 0], Rs_g[ci, 1, 1], Rs_g[ci, 1, 2],
        Rs_g[ci, 2, 0], Rs_g[ci, 2, 1], Rs_g[ci, 2, 2],
    )


def mosaic_caspar_tiled_bc_linearize(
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
    """Camera-tiled 128-wide FP32 fused Brown-Conrady CASPAR linearization kernel.

    Each CTA processes one 128-observation tile belonging to a single image
    ``tile_img[t]`` and camera ``tile_cam[t]``, loading pose/intrinsics scalars once
    and register-reducing pose/intrinsics diagonal & gradient sums 128x.

    Returns ``(jxc_prot, V_sym_m, g_pt_m, tile_U_diag, tile_g_pose,
               bc_ic, tile_U_intr_diag, tile_g_intr)`` where the last 3 are ``None``
    when ``compute_intr_cache=False``.
    """
    T = int(tile_img.shape[0])
    M = int(X_m.shape[0])
    assert M == T * 128, f"Expected M == T * 128, got M={M}, T={T}"

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.caspar import cute_caspar_tiled_bc_linearize

        return cute_caspar_tiled_bc_linearize(
            Rs,
            ts,
            cam_bc,
            X_m,
            r_m,
            w_m,
            tile_img,
            tile_cam,
            compute_intr_cache=compute_intr_cache,
        )

    use_mosaic = (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Rs, ts, cam_bc, X_m, r_m, w_m)
        and Rs.dtype == jnp.float32
        and ts.dtype == jnp.float32
        and cam_bc.dtype == jnp.float32
        and X_m.dtype == jnp.float32
        and r_m.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and T >= 1
    )

    if use_mosaic:
        def _lin_body(
            Rs_g, ts_g, cm_g, X_g, r_g, w_g, ti_g, tc_g,
            jxc_g, vs_g, gpt_g, tud_g, tgp_g,
            ic_g, tuid_g, tgi_g,
        ):
            t = jax.lax.axis_index("t")
            sl = pl.ds(t * 128, 128)
            ci = ti_g[t]
            cid = tc_g[t]
            R_e = _extract_R_gmem(Rs_g, ci)
            t_e = (ts_g[ci, 0], ts_g[ci, 1], ts_g[ci, 2])
            c_e = (
                cm_g[cid, 0], cm_g[cid, 1],
                cm_g[cid, 4], cm_g[cid, 5], cm_g[cid, 6], cm_g[cid, 7],
                cm_g[cid, 8], cm_g[cid, 9], cm_g[cid, 10], cm_g[cid, 11],
            )
            jxc_t, vs_t, gpt_t, tud_t, tgp_t, ic_t, tuid_t, tgi_t = _bc_linearize_tile(
                R_e,
                t_e,
                c_e,
                X_g[sl, 0],
                X_g[sl, 1],
                X_g[sl, 2],
                r_g[sl, 0],
                r_g[sl, 1],
                w_g[sl],
                dtype=jnp.float32,
                compute_intr_cache=ic_g is not None,
                reduce_axis=None,
            )
            for k in range(9):
                jxc_g[k, sl] = jxc_t[k]
            for k in range(6):
                vs_g[sl, k] = vs_t[k]
                tud_g[t, k] = tud_t[k]
                tgp_g[t, k] = tgp_t[k]
            for k in range(3):
                gpt_g[sl, k] = gpt_t[k]
            if ic_g is not None:
                for k in range(8):
                    ic_g[k, sl] = ic_t[k]
                for k in range(12):
                    tuid_g[t, k] = tuid_t[k]
                    tgi_g[t, k] = tgi_t[k]

        if compute_intr_cache:
            def kern_ic(Rs_g, ts_g, cm_g, X_g, r_g, w_g, ti_g, tc_g,
                        jxc_g, vs_g, gpt_g, tud_g, tgp_g, ic_g, tuid_g, tgi_g):
                _lin_body(Rs_g, ts_g, cm_g, X_g, r_g, w_g, ti_g, tc_g,
                          jxc_g, vs_g, gpt_g, tud_g, tgp_g, ic_g, tuid_g, tgi_g)

            return plgpu.kernel(
                kern_ic,
                out_type=(
                    jax.ShapeDtypeStruct((9, M), jnp.float32),
                    jax.ShapeDtypeStruct((M, 6), jnp.float32),
                    jax.ShapeDtypeStruct((M, 3), jnp.float32),
                    jax.ShapeDtypeStruct((T, 6), jnp.float32),
                    jax.ShapeDtypeStruct((T, 6), jnp.float32),
                    jax.ShapeDtypeStruct((8, M), jnp.float32),
                    jax.ShapeDtypeStruct((T, 12), jnp.float32),
                    jax.ShapeDtypeStruct((T, 12), jnp.float32),
                ),
                grid=(T,),
                grid_names=("t",),
            )(Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam)

        def kern_no_ic(Rs_g, ts_g, cm_g, X_g, r_g, w_g, ti_g, tc_g,
                       jxc_g, vs_g, gpt_g, tud_g, tgp_g):
            _lin_body(Rs_g, ts_g, cm_g, X_g, r_g, w_g, ti_g, tc_g,
                      jxc_g, vs_g, gpt_g, tud_g, tgp_g, None, None, None)

        jxc_o, vs_o, gpt_o, tud_o, tgp_o = plgpu.kernel(
            kern_no_ic,
            out_type=(
                jax.ShapeDtypeStruct((9, M), jnp.float32),
                jax.ShapeDtypeStruct((M, 6), jnp.float32),
                jax.ShapeDtypeStruct((M, 3), jnp.float32),
                jax.ShapeDtypeStruct((T, 6), jnp.float32),
                jax.ShapeDtypeStruct((T, 6), jnp.float32),
            ),
            grid=(T,),
            grid_names=("t",),
        )(Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam)
        return jxc_o, vs_o, gpt_o, tud_o, tgp_o, None, None, None

    # Exact XLA fallback (CPU, AD tracing, float64, or no Mosaic GPU)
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


def mosaic_caspar_tiled_schur_precond(
    Rs: jnp.ndarray,
    jxc_prot: jnp.ndarray,
    w_m: jnp.ndarray,
    V_inv_m: jnp.ndarray,
    tile_img: jnp.ndarray,
) -> jnp.ndarray:
    """Single-pass camera-tiled exact 6x6 Schur-Jacobi block preconditioner.

    Computes ``sum_{m in tile} J_pose^T (w I_2 - w^2 J_pt V_inv J_pt^T) J_pose``
    in registers, returning row-major upper triangle ``tile_S_sym (T, 21)`` and
    eliminating the 6-pass probing loop and intermediate ``VJ_m``/``B_m``/``C_m`` tensors.
    """
    T = int(tile_img.shape[0])
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.caspar import cute_caspar_tiled_schur_precond

        return cute_caspar_tiled_schur_precond(Rs, jxc_prot, w_m, V_inv_m, tile_img)

    use_mosaic = (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Rs, jxc_prot, w_m, V_inv_m)
        and Rs.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and V_inv_m.dtype == jnp.float32
        and T >= 1
    )

    if use_mosaic:
        def precond_kern(Rs_g, jg, wg, vig, ti_g, out_g):
            t = jax.lax.axis_index("t")
            sl = pl.ds(t * 128, 128)
            ci = ti_g[t]
            outs = _schur_precond_tile(
                _extract_R_gmem(Rs_g, ci),
                tuple(jg[k, sl] for k in range(9)),
                wg[sl],
                tuple(vig[sl, k] for k in range(6)),
                reduce_axis=None,
            )
            for idx, val in enumerate(outs):
                out_g[t, idx] = val

        return plgpu.kernel(
            precond_kern,
            out_type=jax.ShapeDtypeStruct((T, 21), jnp.float32),
            grid=(T,),
            grid_names=("t",),
        )(Rs, jxc_prot, w_m, V_inv_m, tile_img)

    # Exact XLA fallback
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


def mosaic_caspar_tiled_schur_fwd(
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
    """Camera-tiled Stage-1 implicit Schur matvec: ``(wu (2, M), vp_m)``.

    Evaluates ``wu = w * (J_pose x_pose + u_intr)`` and ``vp_m = R^T (J_xc^T wu)``
    with optional inline Brown-Conrady intrinsics JVP in registers (zero extra HBM passes!).
    When ``soa_vp=True``, returns ``vp_m`` in coalesced ``(3, M)`` SoA layout; otherwise ``(M, 3)``.
    """
    T = int(tile_img.shape[0])
    M = int(w_m.shape[0])
    has_bc = (
        cam_bc is not None
        and du_cam_12 is not None
        and bc_ic is not None
        and tile_cam is not None
    )
    has_ext = (not has_bc) and (u_intr_ext is not None)
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.caspar import cute_caspar_tiled_schur_fwd

        return cute_caspar_tiled_schur_fwd(
            Rs,
            x_pose,
            jxc_prot,
            w_m,
            tile_img,
            cam_bc=cam_bc,
            du_cam_12=du_cam_12,
            bc_ic=bc_ic,
            tile_cam=tile_cam,
            u_intr_ext=u_intr_ext,
            soa_vp=soa_vp,
        )

    use_mosaic = (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Rs, x_pose, jxc_prot, w_m, cam_bc, du_cam_12, bc_ic, u_intr_ext)
        and Rs.dtype == jnp.float32
        and x_pose.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and ((not has_bc) or (cam_bc.dtype == jnp.float32 and du_cam_12.dtype == jnp.float32 and bc_ic.dtype == jnp.float32))
        and ((not has_ext) or u_intr_ext.dtype == jnp.float32)
        and T >= 1
    )

    if use_mosaic:
        def _fwd_body(Rs_g, xp_g, jg, wg, tig, cm_g, duc_g, ic_g, tcg, uex_g, wu_g, vp_g):
            t = jax.lax.axis_index("t")
            sl = pl.ds(t * 128, 128)
            ci = tig[t]
            bc_args = None
            u_ext = None
            if cm_g is not None:
                cid = tcg[t]
                bc_args = (
                    cm_g[cid, 0],
                    cm_g[cid, 1],
                    tuple(ic_g[k, sl] for k in range(8)),
                    tuple(duc_g[cid, k] for k in range(12)),
                )
            elif uex_g is not None:
                u_ext = (uex_g[0, sl], uex_g[1, sl])

            wu0, wu1, vp0, vp1, vp2 = _schur_fwd_tile(
                _extract_R_gmem(Rs_g, ci),
                tuple(xp_g[ci, k] for k in range(6)),
                tuple(jg[k, sl] for k in range(9)),
                wg[sl],
                bc_args=bc_args,
                u_ext=u_ext,
                dtype=jnp.float32,
            )
            wu_g[0, sl] = wu0
            wu_g[1, sl] = wu1
            if soa_vp:
                vp_g[0, sl] = vp0
                vp_g[1, sl] = vp1
                vp_g[2, sl] = vp2
            else:
                vp_g[sl, 0] = vp0
                vp_g[sl, 1] = vp1
                vp_g[sl, 2] = vp2

        out_t = (
            jax.ShapeDtypeStruct((2, M), jnp.float32),
            jax.ShapeDtypeStruct((3, M) if soa_vp else (M, 3), jnp.float32),
        )
        if has_bc:
            def kern_bc(Rs_g, xp_g, jg, wg, tig, cm_g, duc_g, ic_g, tcg, wu_g, vp_g):
                _fwd_body(Rs_g, xp_g, jg, wg, tig, cm_g, duc_g, ic_g, tcg, None, wu_g, vp_g)

            return plgpu.kernel(kern_bc, out_type=out_t, grid=(T,), grid_names=("t",))(
                Rs, x_pose, jxc_prot, w_m, tile_img, cam_bc, du_cam_12, bc_ic, tile_cam
            )
        if has_ext:
            def kern_ext(Rs_g, xp_g, jg, wg, tig, uex_g, wu_g, vp_g):
                _fwd_body(Rs_g, xp_g, jg, wg, tig, None, None, None, None, uex_g, wu_g, vp_g)

            return plgpu.kernel(kern_ext, out_type=out_t, grid=(T,), grid_names=("t",))(
                Rs, x_pose, jxc_prot, w_m, tile_img, u_intr_ext
            )

        def kern_plain(Rs_g, xp_g, jg, wg, tig, wu_g, vp_g):
            _fwd_body(Rs_g, xp_g, jg, wg, tig, None, None, None, None, None, wu_g, vp_g)

        return plgpu.kernel(kern_plain, out_type=out_t, grid=(T,), grid_names=("t",))(
            Rs, x_pose, jxc_prot, w_m, tile_img
        )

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


def mosaic_caspar_tiled_schur_bwd(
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
    """Camera-tiled Stage-2 implicit Schur matvec & RHS kernel.

    Computes ``diff = wu - w * (J_xc @ (R[ci] @ q_pt_m))`` and 128x in-register
    ``tile_y_pose (T, 6) = sum_128 J_pose^T diff``:
      - When ``soa_q=True``, expects ``q_pt_m`` in coalesced ``(3, M)`` SoA layout;
        otherwise ``(M, 3)``.
      - When Brown-Conrady ``(cam_bc, bc_ic, tile_cam)`` are passed, also returns
        ``tile_y_intr (T, 12) = sum_128 J_u_12^T diff`` in the same kernel pass.
      - Else when ``return_diff=True``, also returns ``diff (2, M)``.
      - Else returns ``tile_y_pose (T, 6)``.
    """
    T = int(tile_img.shape[0])
    M = int(w_m.shape[0])
    has_bc = cam_bc is not None and bc_ic is not None and tile_cam is not None
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.caspar import cute_caspar_tiled_schur_bwd

        return cute_caspar_tiled_schur_bwd(
            Rs,
            jxc_prot,
            w_m,
            wu,
            q_pt_m,
            tile_img,
            cam_bc=cam_bc,
            bc_ic=bc_ic,
            tile_cam=tile_cam,
            return_diff=return_diff,
            soa_q=soa_q,
        )

    use_mosaic = (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(Rs, jxc_prot, w_m, wu, q_pt_m, cam_bc, bc_ic)
        and Rs.dtype == jnp.float32
        and jxc_prot.dtype == jnp.float32
        and w_m.dtype == jnp.float32
        and wu.dtype == jnp.float32
        and q_pt_m.dtype == jnp.float32
        and ((not has_bc) or (cam_bc.dtype == jnp.float32 and bc_ic.dtype == jnp.float32))
        and T >= 1
    )

    if use_mosaic:
        def _bwd_body(Rs_g, jg, wg, wug, qpg, tig, cm_g, ic_g, tcg, out_p_g, out_i_g, diff_g):
            t = jax.lax.axis_index("t")
            sl = pl.ds(t * 128, 128)
            ci = tig[t]
            if soa_q:
                qx, qy, qz = qpg[0, sl], qpg[1, sl], qpg[2, sl]
            else:
                qx, qy, qz = qpg[sl, 0], qpg[sl, 1], qpg[sl, 2]
            bc_args = None
            if cm_g is not None:
                cid = tcg[t]
                bc_args = (cm_g[cid, 0], cm_g[cid, 1], tuple(ic_g[k, sl] for k in range(8)))

            d0, d1, yp_t, yi_t = _schur_bwd_tile(
                _extract_R_gmem(Rs_g, ci),
                tuple(jg[k, sl] for k in range(9)),
                wg[sl],
                wug[0, sl],
                wug[1, sl],
                qx,
                qy,
                qz,
                bc_args=bc_args,
                dtype=jnp.float32,
                reduce_axis=None,
            )
            if diff_g is not None:
                diff_g[0, sl] = d0
                diff_g[1, sl] = d1
            for k in range(6):
                out_p_g[t, k] = yp_t[k]
            if cm_g is not None:
                for k in range(12):
                    out_i_g[t, k] = yi_t[k]

        if has_bc:
            def kern_bc(Rs_g, jg, wg, wug, qpg, tig, cm_g, ic_g, tcg, out_p_g, out_i_g):
                _bwd_body(Rs_g, jg, wg, wug, qpg, tig, cm_g, ic_g, tcg, out_p_g, out_i_g, None)

            return plgpu.kernel(
                kern_bc,
                out_type=(
                    jax.ShapeDtypeStruct((T, 6), jnp.float32),
                    jax.ShapeDtypeStruct((T, 12), jnp.float32),
                ),
                grid=(T,),
                grid_names=("t",),
            )(Rs, jxc_prot, w_m, wu, q_pt_m, tile_img, cam_bc, bc_ic, tile_cam)
        if return_diff:
            def kern_diff(Rs_g, jg, wg, wug, qpg, tig, out_p_g, diff_g):
                _bwd_body(Rs_g, jg, wg, wug, qpg, tig, None, None, None, out_p_g, None, diff_g)

            return plgpu.kernel(
                kern_diff,
                out_type=(
                    jax.ShapeDtypeStruct((T, 6), jnp.float32),
                    jax.ShapeDtypeStruct((2, M), jnp.float32),
                ),
                grid=(T,),
                grid_names=("t",),
            )(Rs, jxc_prot, w_m, wu, q_pt_m, tile_img)

        def kern_plain(Rs_g, jg, wg, wug, qpg, tig, out_p_g):
            _bwd_body(Rs_g, jg, wg, wug, qpg, tig, None, None, None, out_p_g, None, None)

        return plgpu.kernel(
            kern_plain,
            out_type=jax.ShapeDtypeStruct((T, 6), jnp.float32),
            grid=(T,),
            grid_names=("t",),
        )(Rs, jxc_prot, w_m, wu, q_pt_m, tile_img)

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

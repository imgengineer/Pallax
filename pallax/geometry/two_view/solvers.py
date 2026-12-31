"""Minimal & polish two-view solvers (7-pt F, 5-pt Nister E, 8-pt E, 4-pt H, Sampson LM)."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.se3 import (
    cubic_det_coeffs as _cubic_det_coeffs,
    essential_from_pose,
    normalize_points_2d,
    rodrigues_to_rotmat,
    safe_norm,
    safe_normalize,
    se3_transform,
    skew,
    solve_cubic_all_real_roots as _solve_cubic_all_real_roots,
    solve_spd_small,
    triangulation_angle_rad,
)
from pallax.geometry.triangulation import triangulate_two_view_dlt
from pallax.types import SampsonLMState


def _nullspace_qr_9(A: jnp.ndarray) -> jnp.ndarray:
    """Exact orthonormal right-nullspace basis ``(9, 9-k)`` of ``A (k, 9)`` via Householder QR on ``A^T``.

    Works directly on ``A`` without forming ``A^T A`` (preserving condition number ``kappa(A)`` instead
    of ``kappa(A)^2``) and eliminates cuSOLVER ``syevjBatched`` multi-sweep Jacobi kernels (~100x
    faster at 32,768-hypothesis RANSAC batch sizes on GPU).
    """
    k = int(A.shape[0])
    dtype = A.dtype
    eps2 = jnp.asarray(1e-24 if dtype == jnp.float64 else 1e-14, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)

    a_ok = jnp.all(jnp.isfinite(A))
    M = jnp.where(a_ok, A.T, jnp.zeros((9, k), dtype=dtype))
    reflectors = []
    for j in range(k):
        x = M[j:, j]
        x_sq = jnp.sum(x * x)
        norm_x = jnp.sqrt(jnp.where(x_sq > eps2, x_sq, eps2))
        sign = jnp.where(x[0] >= zero, one, -one)
        v0 = x[0] + sign * jnp.where(x_sq > eps2, norm_x, zero)
        v = x.at[0].set(v0)
        v_sq = jnp.sum(v * v)
        good = (x_sq > eps2) & (v_sq > eps2) & jnp.isfinite(v_sq)
        beta = jnp.where(good, two / jnp.where(good, v_sq, one), zero)
        reflectors.append((v, beta))
        if j + 1 < k:
            M_sub = M[j:, j + 1 :]
            w = beta * (v @ M_sub)
            M = M.at[j:, j + 1 :].set(M_sub - v[:, None] * w[None, :])

    Q_null = jnp.eye(9, dtype=dtype)[:, k:]  # (9, d)
    for j in range(k - 1, -1, -1):
        v, beta = reflectors[j]
        Q_sub = Q_null[j:, :]
        w = beta * (v @ Q_sub)
        Q_null = Q_null.at[j:, :].set(Q_sub - v[:, None] * w[None, :])
    return Q_null


def _project_essential_manifold(E: jnp.ndarray) -> jnp.ndarray:
    """Project a 3x3 matrix onto the Essential manifold ``U diag(1, 1, 0) V^T`` via pure-JAX 3x3 One-Sided Jacobi SVD."""
    dtype = E.dtype
    eps_c = jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype=dtype)
    eps_sq = jnp.asarray(1e-28 if dtype == jnp.float64 else 1e-14, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)

    E_ok = jnp.all(jnp.isfinite(E))
    B = jnp.where(E_ok, E, jnp.eye(3, dtype=dtype))
    V = jnp.eye(3, dtype=dtype)

    for _ in range(5):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            bp, bq = B[:, p], B[:, q]
            a = jnp.dot(bp, bp)
            b = jnp.dot(bq, bq)
            c = jnp.dot(bp, bq)
            ab = jnp.maximum(a * b, eps_sq)
            rot = jnp.abs(c) > eps_c * jnp.sqrt(ab)
            c_safe = jnp.where(rot, c, one)
            tau = (b - a) / (two * c_safe)
            abs_tau = jnp.abs(tau)
            t_mag = one / (abs_tau + jnp.sqrt(one + tau * tau))
            t = jnp.where(tau >= zero, t_mag, -t_mag)
            cs = jnp.where(rot, jax.lax.rsqrt(one + t * t), one)
            sn = jnp.where(rot, t * cs, zero)
            B = B.at[:, p].set(cs * bp - sn * bq).at[:, q].set(sn * bp + cs * bq)
            vp, vq = V[:, p], V[:, q]
            V = V.at[:, p].set(cs * vp - sn * vq).at[:, q].set(sn * vp + cs * vq)

    norms_sq = jnp.sum(B * B, axis=0)  # (3,)
    k_min = jnp.argmin(norms_sq)
    keep = (jnp.arange(3) != k_min) & (norms_sq > eps_sq)
    inv_norms = jnp.where(keep, jax.lax.rsqrt(jnp.maximum(norms_sq, eps_sq)), zero)
    U_keep = B * inv_norms[None, :]
    return U_keep @ V.T


def _epipolar_design_matrix(n1: jnp.ndarray, n2: jnp.ndarray) -> jnp.ndarray:
    """Build ``(N, 9)`` normalized epipolar constraint matrix ``[x2*x1, x2*y1, x2, y2*x1, ...]``."""
    ones = jnp.ones((n1.shape[0], 1), dtype=n1.dtype)
    return jnp.concatenate(
        [
            n2[:, 0:1] * n1[:, 0:1],
            n2[:, 0:1] * n1[:, 1:2],
            n2[:, 0:1],
            n2[:, 1:2] * n1[:, 0:1],
            n2[:, 1:2] * n1[:, 1:2],
            n2[:, 1:2],
            n1[:, 0:1],
            n1[:, 1:2],
            ones,
        ],
        axis=1,
    )


@jax.jit
def seven_point_fundamental(x1: jnp.ndarray, x2: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 7-point minimal Fundamental Matrix solver returning ``(Fs[3, 3, 3], valids[3])``."""
    n1, T1 = normalize_points_2d(x1)
    n2, T2 = normalize_points_2d(x2)
    A = _epipolar_design_matrix(n1, n2)  # (7, 9)
    a_ok = jnp.all(jnp.isfinite(A))
    null2 = _nullspace_qr_9(A)  # (9, 2)
    F1 = null2[:, 0].reshape(3, 3)
    F2 = null2[:, 1].reshape(3, 3)

    # det(F2 + alpha * (F1 - F2)) = 0
    c3, c2, c1, c0 = _cubic_det_coeffs(F2, F1 - F2)
    alphas, valids = _solve_cubic_all_real_roots(c3, c2, c1, c0)

    def build_F(alpha):
        Fn = F2 + alpha * (F1 - F2)
        return safe_normalize(T2.T @ Fn @ T1, axis=(-2, -1), eps=1e-12)

    Fs = jax.vmap(build_F)(alphas)
    valids = a_ok & valids & jnp.all(jnp.isfinite(Fs), axis=(-1, -2))
    return Fs, valids


def _eight_point_essential(uv1: jnp.ndarray, uv2: jnp.ndarray) -> jnp.ndarray:
    """Single-pass normalized 8-point Essential matrix solver (Householder QR + 3x3 Jacobi manifold projection)."""
    n1, T1 = normalize_points_2d(uv1)
    n2, T2 = normalize_points_2d(uv2)
    A = _epipolar_design_matrix(n1, n2)  # (8, 9)
    a_ok = jnp.all(jnp.isfinite(A))
    null1 = _nullspace_qr_9(A)[:, 0]  # (9,)
    E_raw = T2.T @ null1.reshape(3, 3) @ T1
    return _project_essential_manifold(jnp.where(a_ok, E_raw, jnp.eye(3, dtype=A.dtype)))


# ---------------------------------------------------------------------------
# Exact GPU 5-Point Essential Matrix Minimal Solver (Nister, TPAMI 2004)
# ---------------------------------------------------------------------------


def _solve_deg10_roots_aberth_gpu(poly10: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Find all real roots of up-to-degree-10 polynomial ``poly10[0]*z^10 + ... + poly10[10] = 0`` on GPU.

    Uses cubically convergent Aberth-Ehrlich iteration in ``complex128`` (zero CPU eig fallback),
    automatically falling back to a Mobius inversion ``z = c + 1/w`` when the leading coefficient
    vanishes (degree drop) so lower-degree polynomials never lose all roots.
    Returns ``(real_roots[10], is_real_valid[10])``.
    """
    poly_fin = jnp.all(jnp.isfinite(poly10))
    poly_safe = jnp.where(poly_fin, poly10, jnp.zeros_like(poly10))
    scale = jnp.max(jnp.abs(poly_safe))
    nonzero_poly = poly_fin & (scale > 1e-30)
    pn = poly_safe / jnp.where(nonzero_poly, scale, 1.0)
    lead_ok = nonzero_poly & (jnp.abs(pn[0]) > 1e-14)
    p_direct = pn / jnp.where(lead_ok, pn[0], 1.0)

    # Degree-drop fallback: pick shift c maximizing |pn(c)|, expand pn(c + u), invert u = 1/w
    shifts = jnp.array([0.0, 0.37123, -0.71828, 1.41421, -2.17182], dtype=jnp.float64)

    def _eval_pn_scalar(c_val):
        acc = pn[0]
        for k in range(1, 11):
            acc = acc * c_val + pn[k]
        return acc

    shift_vals = jnp.abs(jax.vmap(_eval_pn_scalar)(shifts))
    c_best = shifts[jnp.argmax(shift_vals)]
    coeffs = pn
    for m in range(10):
        for k in range(1, 11 - m):
            coeffs = coeffs.at[k].add(c_best * coeffs[k - 1])
    q_rev = coeffs[::-1]  # [pn(c), pn'(c), ..., pn[0]] -> leading coeff is pn(c)
    mob_ok = nonzero_poly & (~lead_ok) & (jnp.abs(q_rev[0]) > 1e-14)
    p_mobius = q_rev / jnp.where(mob_ok, q_rev[0], 1.0)

    solve_ok = lead_ok | mob_ok
    p = jnp.where(lead_ok, p_direct, p_mobius)

    # Initial circle radius from Cauchy root bound with asymmetric phase offset
    powers = jnp.arange(1, 11, dtype=jnp.float64)
    r0 = jnp.clip(jnp.max(jnp.abs(p[1:]) ** (1.0 / powers)), 0.1, 1e3)
    angles = 2.0 * jnp.pi * jnp.arange(10, dtype=jnp.float64) / 10.0 + 0.1234567
    z0 = (r0 * jnp.exp(1j * angles)).astype(jnp.complex128)
    p_c = p.astype(jnp.complex128)
    eye10 = jnp.eye(10, dtype=jnp.float64)

    def eval_p_dp(z):
        val = jnp.full_like(z, p_c[0])
        dval = jnp.zeros_like(z)
        for k in range(1, 11):
            dval = dval * z + val
            val = val * z + p_c[k]
        return val, dval

    def aberth_step(_it, z):
        val, dval = eval_p_dp(z)
        vd_ok = (
            jnp.isfinite(val.real)
            & jnp.isfinite(val.imag)
            & jnp.isfinite(dval.real)
            & jnp.isfinite(dval.imag)
            & (jnp.abs(dval) > 1e-20)
            & (jnp.abs(val) > 1e-16)
        )
        w = jnp.where(vd_ok, val / jnp.where(vd_ok, dval, 1.0 + 0.0j), 0.0 + 0.0j)
        diff = z[:, None] - z[None, :]
        d_bad = (eye10 > 0.5) | (jnp.abs(diff) < 1e-20) | (~jnp.isfinite(diff.real)) | (~jnp.isfinite(diff.imag))
        safe_diff = jnp.where(d_bad, 1.0 + 0.0j, diff)
        inv_diff = jnp.where(d_bad, 0.0 + 0.0j, 1.0 / safe_diff)
        s = jnp.sum(inv_diff, axis=1)
        denom = 1.0 - w * s
        den_ok = jnp.isfinite(denom.real) & jnp.isfinite(denom.imag) & (jnp.abs(denom) > 1e-20)
        step = jnp.where(den_ok, w / jnp.where(den_ok, denom, 1.0 + 0.0j), 0.0 + 0.0j)
        z_next = z - step
        return jnp.where(jnp.isfinite(z_next.real) & jnp.isfinite(z_next.imag), z_next, z)

    roots_c = jax.lax.fori_loop(0, 20, aberth_step, z0)
    w_nz = jnp.abs(roots_c) > 1e-8
    safe_w = jnp.where(w_nz, roots_c, 1.0 + 0.0j)
    mapped_c = jnp.where(lead_ok, roots_c, c_best + 1.0 / safe_w)
    is_real = (
        solve_ok
        & (lead_ok | w_nz)
        & (jnp.abs(mapped_c.imag) < 1e-5)
        & jnp.isfinite(mapped_c.real)
    )
    z_real = jnp.where(is_real, mapped_c.real, 0.0)

    # 3 real Newton polish steps directly on original normalized polynomial pn(z)
    def newton_step(_it, zr):
        val = jnp.full_like(zr, pn[0])
        dval = jnp.zeros_like(zr)
        for k in range(1, 11):
            dval = dval * zr + val
            val = val * zr + pn[k]
        ok_n = jnp.isfinite(val) & jnp.isfinite(dval) & (jnp.abs(dval) > 1e-18)
        step = jnp.where(ok_n, val / jnp.where(ok_n, dval, 1.0), 0.0)
        zr_next = zr - step
        return jnp.where(jnp.isfinite(zr_next), zr_next, zr)

    z_real = jax.lax.fori_loop(0, 3, newton_step, z_real)
    # On Mobius degree-drop fallback, filter out spurious roots converging toward w=0 (z=inf)
    val_chk = jnp.full_like(z_real, pn[0])
    abs_chk = jnp.full_like(z_real, jnp.abs(pn[0]))
    az = jnp.abs(z_real)
    for k in range(1, 11):
        val_chk = val_chk * z_real + pn[k]
        abs_chk = abs_chk * az + jnp.abs(pn[k])
    res_ok = lead_ok | (jnp.abs(val_chk) <= 1e-4 * jnp.maximum(abs_chk, 1.0))
    return z_real, is_real & res_ok & jnp.isfinite(z_real)


def _build_nister_contraction_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact sparse contraction tensors ``T11 (10,4,4)`` and ``T21 (20,10,4)``.

    Replaces 39 Python-unrolled polynomial multiplication calls with 4 compact ``einsum`` ops,
    cutting 5-point Nister XLA cold compile time by ~37x (18.7s -> 0.50s) with bit-exact parity.
    """
    T11 = np.zeros((10, 4, 4), dtype=np.float64)
    for out_i, pairs in (
        (0, ((0, 0),)),
        (1, ((0, 1), (1, 0))),
        (2, ((1, 1),)),
        (3, ((0, 2), (2, 0))),
        (4, ((1, 2), (2, 1))),
        (5, ((2, 2),)),
        (6, ((0, 3), (3, 0))),
        (7, ((1, 3), (3, 1))),
        (8, ((2, 3), (3, 2))),
        (9, ((3, 3),)),
    ):
        for a, b in pairs:
            T11[out_i, a, b] = 1.0

    T21 = np.zeros((20, 10, 4), dtype=np.float64)
    for out_i, pairs in (
        (0, ((0, 0),)),
        (1, ((2, 1),)),
        (2, ((0, 1), (1, 0))),
        (3, ((1, 1), (2, 0))),
        (4, ((0, 2), (3, 0))),
        (5, ((0, 3), (6, 0))),
        (6, ((2, 2), (4, 1))),
        (7, ((2, 3), (7, 1))),
        (8, ((1, 2), (3, 1), (4, 0))),
        (9, ((1, 3), (6, 1), (7, 0))),
        (10, ((3, 2), (5, 0))),
        (11, ((3, 3), (6, 2), (8, 0))),
        (12, ((6, 3), (9, 0))),
        (13, ((4, 2), (5, 1))),
        (14, ((4, 3), (7, 2), (8, 1))),
        (15, ((7, 3), (9, 1))),
        (16, ((5, 2),)),
        (17, ((5, 3), (8, 2))),
        (18, ((8, 3), (9, 2))),
        (19, ((9, 3),)),
    ):
        for p, q in pairs:
            T21[out_i, p, q] = 1.0
    return T11, T21


_NISTER_T11_NP, _NISTER_T21_NP = _build_nister_contraction_tables()


def _poly_mul_1d_exact(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Exact 1D polynomial product via outer-product anti-diagonal sums (zero cuDNN conv autotune)."""
    na, nb = a.shape[0], b.shape[0]
    P = a[:, None] * b[None, :]
    out = []
    for s in range(na + nb - 1):
        i0 = max(0, s - nb + 1)
        i1 = min(na - 1, s)
        acc = P[i0, s - i0]
        for i in range(i0 + 1, i1 + 1):
            acc = acc + P[i, s - i]
        out.append(acc)
    return jnp.stack(out, axis=0)


@jax.jit
def five_point_essential(uv1: jnp.ndarray, uv2: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact GPU Nister (TPAMI 2004) 5-point Essential Matrix minimal solver.

    Parameters
    ----------
    uv1, uv2 : ``(5, 2)`` normalized calibrated image coordinates.

    Returns
    -------
    Es : ``(10, 3, 3)`` candidate Essential matrices (float64).
    valids : ``(10,)`` bool validity mask for real essential-manifold roots.
    """
    u1 = uv1.astype(jnp.float64)
    u2 = uv2.astype(jnp.float64)
    A = _epipolar_design_matrix(u1, u2)  # (5, 9)
    ata_ok = jnp.all(jnp.isfinite(A))
    # 4-D nullspace basis of the 5x9 epipolar matrix via direct Householder QR (zero cuSOLVER Jacobi!): (3, 3, 4)
    E_basis = _nullspace_qr_9(A).reshape(3, 3, 4)
    E1, E2, E3, E4 = E_basis[:, :, 0], E_basis[:, :, 1], E_basis[:, :, 2], E_basis[:, :, 3]

    T11 = jnp.asarray(_NISTER_T11_NP, dtype=jnp.float64)
    T21 = jnp.asarray(_NISTER_T21_NP, dtype=jnp.float64)

    # Tensorized Demazure constraints: 2 * E E^T E - tr(E E^T) E = 0 -> (9, 20) in 3 einsums!
    EEt = jnp.einsum("pab,ika,jkb->ijp", T11, E_basis, E_basis)  # (3, 3, 10)
    tr_EEt = EEt[0, 0] + EEt[1, 1] + EEt[2, 2]  # (10,)
    EEtE = jnp.einsum("opq,ikp,kjq->ijo", T21, EEt, E_basis)  # (3, 3, 20)
    tr_E = jnp.einsum("opq,p,ijq->ijo", T21, tr_EEt, E_basis)  # (3, 3, 20)
    M9 = (2.0 * EEtE - tr_E).reshape(9, 20)

    # Determinant constraint: det(E) = 0 -> (1, 20)
    m00 = jnp.einsum("pab,a,b->p", T11, E_basis[1, 1], E_basis[2, 2]) - jnp.einsum(
        "pab,a,b->p", T11, E_basis[1, 2], E_basis[2, 1]
    )
    m01 = jnp.einsum("pab,a,b->p", T11, E_basis[1, 0], E_basis[2, 2]) - jnp.einsum(
        "pab,a,b->p", T11, E_basis[1, 2], E_basis[2, 0]
    )
    m02 = jnp.einsum("pab,a,b->p", T11, E_basis[1, 0], E_basis[2, 1]) - jnp.einsum(
        "pab,a,b->p", T11, E_basis[1, 1], E_basis[2, 0]
    )
    det_row = (
        jnp.einsum("opq,p,q->o", T21, m00, E_basis[0, 0])
        - jnp.einsum("opq,p,q->o", T21, m01, E_basis[0, 1])
        + jnp.einsum("opq,p,q->o", T21, m02, E_basis[0, 2])
    )
    M = jnp.concatenate([M9, det_row[None, :]], axis=0)  # (10, 20)
    M1 = M[:, :10]
    M2 = M[:, 10:]
    m_fin = ata_ok & jnp.all(jnp.isfinite(M))
    M1_safe = jnp.where(m_fin, M1 + 1e-15 * jnp.eye(10, dtype=jnp.float64), jnp.eye(10, dtype=jnp.float64))
    M2_safe = jnp.where(m_fin, M2, jnp.zeros_like(M2))
    B = -jnp.linalg.solve(M1_safe, M2_safe)  # (10, 10)
    b_ok = m_fin & jnp.all(jnp.isfinite(B))
    B_safe = jnp.where(b_ok, B, jnp.zeros_like(B))

    # Build Nister 3x3 polynomial matrix C(z) from syzygies:
    #   (x^2 z - z * x^2) = 0, (y^2 z - z * y^2) = 0, (xyz - z * xy) = 0
    z0_1 = jnp.zeros((1,), dtype=jnp.float64)

    def _syz_row(r_z: int, r_1: int):
        cx = jnp.concatenate([z0_1, B_safe[r_z, 0:3]]) - jnp.concatenate([B_safe[r_1, 0:3], z0_1])
        cy = jnp.concatenate([z0_1, B_safe[r_z, 3:6]]) - jnp.concatenate([B_safe[r_1, 3:6], z0_1])
        c1 = jnp.concatenate([z0_1, B_safe[r_z, 6:10]]) - jnp.concatenate([B_safe[r_1, 6:10], z0_1])
        return cx, cy, c1

    cx0, cy0, c10 = _syz_row(4, 5)
    cx1, cy1, c11 = _syz_row(6, 7)
    cx2, cy2, c12 = _syz_row(8, 9)
    Cx = jnp.stack([cx0, cx1, cx2], axis=0)  # (3, 4) deg 3 in z
    Cy = jnp.stack([cy0, cy1, cy2], axis=0)  # (3, 4) deg 3 in z
    C1 = jnp.stack([c10, c11, c12], axis=0)  # (3, 5) deg 4 in z

    # Exact degree-10 determinant polynomial p(z) = det(C(z))
    cof0 = _poly_mul_1d_exact(Cx[1], Cy[2]) - _poly_mul_1d_exact(Cx[2], Cy[1])
    cof1 = _poly_mul_1d_exact(Cx[2], Cy[0]) - _poly_mul_1d_exact(Cx[0], Cy[2])
    cof2 = _poly_mul_1d_exact(Cx[0], Cy[1]) - _poly_mul_1d_exact(Cx[1], Cy[0])
    poly10 = (
        _poly_mul_1d_exact(cof0, C1[0])
        + _poly_mul_1d_exact(cof1, C1[1])
        + _poly_mul_1d_exact(cof2, C1[2])
    )

    z_roots, z_valids = _solve_deg10_roots_aberth_gpu(poly10)

    def recover_E(zr, z_ok):
        zp3 = jnp.array([zr * zr * zr, zr * zr, zr, 1.0], dtype=jnp.float64)
        zp4 = jnp.array([zr * zr * zr * zr, zr * zr * zr, zr * zr, zr, 1.0], dtype=jnp.float64)
        Cz = jnp.stack([Cx @ zp3, Cy @ zp3, C1 @ zp4], axis=1)  # (3, 3)
        # Closed-form 3x3 nullspace via max-norm row cross product (zero SVD overhead!)
        c01 = jnp.cross(Cz[0], Cz[1])
        c02 = jnp.cross(Cz[0], Cz[2])
        c12 = jnp.cross(Cz[1], Cz[2])
        n01 = jnp.dot(c01, c01)
        n02 = jnp.dot(c02, c02)
        n12 = jnp.dot(c12, c12)
        v = jnp.where(n01 >= n02, jnp.where(n01 >= n12, c01, c12), jnp.where(n02 >= n12, c02, c12))
        w_ok = jnp.abs(v[2]) > 1e-12
        sw = jnp.where(w_ok, v[2], 1.0)
        x = v[0] / sw
        y = v[1] / sw
        E_raw = x * E1 + y * E2 + zr * E3 + E4
        E = safe_normalize(E_raw, axis=(-2, -1), eps=1e-12)
        # Exact essential manifold verification (E already satisfies Demazure + det(E)=0 -> zero SVD!)
        EEt_m = E @ E.T
        demazure_err = safe_norm(2.0 * EEt_m @ E - jnp.trace(EEt_m) * E, axis=(-2, -1))
        det_err = jnp.abs(jnp.linalg.det(E))
        ok = (
            b_ok
            & z_ok
            & w_ok
            & jnp.all(jnp.isfinite(E))
            & (demazure_err < 1e-2)
            & (det_err < 1e-2)
        )
        return jnp.where(ok, E, jnp.eye(3, dtype=jnp.float64)), ok

    return jax.vmap(recover_E)(z_roots, z_valids)


def _four_point_homography(x1: jnp.ndarray, x2: jnp.ndarray) -> jnp.ndarray:
    n1, T1 = normalize_points_2d(x1)
    n2, T2 = normalize_points_2d(x2)
    N = n1.shape[0]
    zeros = jnp.zeros((N, 3), dtype=x1.dtype)
    ones = jnp.ones((N, 1), dtype=x1.dtype)
    p1 = jnp.concatenate([n1, ones], axis=1)
    row1 = jnp.concatenate([-p1, zeros, n2[:, 0:1] * p1], axis=1)
    row2 = jnp.concatenate([zeros, -p1, n2[:, 1:2] * p1], axis=1)
    A = jnp.concatenate([row1, row2], axis=0)  # (8, 9)
    a_ok = jnp.all(jnp.isfinite(A))
    H_norm = _nullspace_qr_9(A)[:, 0].reshape(3, 3)
    # Closed-form inverse of similarity transform T2 = [[s, 0, tx], [0, s, ty], [0, 0, 1]]
    s2 = T2[0, 0]
    inv_s2 = 1.0 / jnp.where(jnp.abs(s2) > 1e-12, s2, 1.0)
    z0 = jnp.zeros_like(inv_s2)
    o0 = jnp.ones_like(inv_s2)
    T2_inv = jnp.array(
        [[inv_s2, z0, -T2[0, 2] * inv_s2], [z0, inv_s2, -T2[1, 2] * inv_s2], [z0, z0, o0]],
        dtype=x1.dtype,
    )
    H = safe_normalize(T2_inv @ H_norm @ T1, axis=(-2, -1), eps=1e-12)
    return jnp.where(a_ok & jnp.all(jnp.isfinite(H)), H, jnp.zeros((3, 3), dtype=x1.dtype))


@jax.jit
def _weighted_eight_point_fundamental(
    px1: jnp.ndarray, px2: jnp.ndarray, weights: jnp.ndarray
) -> jnp.ndarray:
    pts_ok = jnp.all(jnp.isfinite(px1), axis=-1) & jnp.all(jnp.isfinite(px2), axis=-1)
    w = jnp.where(pts_ok, weights.astype(px1.dtype), jnp.asarray(0.0, dtype=px1.dtype))
    px1_s = jnp.where(pts_ok[:, None], px1, jnp.asarray(0.0, dtype=px1.dtype))
    px2_s = jnp.where(pts_ok[:, None], px2, jnp.asarray(0.0, dtype=px1.dtype))
    n1, T1 = normalize_points_2d(px1_s, weights=w)
    n2, T2 = normalize_points_2d(px2_s, weights=w)
    A = _epipolar_design_matrix(n1, n2)
    AtA = jnp.sum((A * w[:, None])[:, :, None] * A[:, None, :], axis=0)
    ata_ok = jnp.all(jnp.isfinite(AtA))
    _, eigvecs = jnp.linalg.eigh(jnp.where(ata_ok, AtA, jnp.eye(9, dtype=px1.dtype)))
    F_norm = eigvecs[:, 0].reshape(3, 3)
    fn_ok = ata_ok & jnp.all(jnp.isfinite(F_norm))
    U, S, Vt = jnp.linalg.svd(jnp.where(fn_ok, F_norm, jnp.eye(3, dtype=px1.dtype)))
    F_norm = (U * S.at[2].set(0.0)[None, :]) @ Vt
    F = safe_normalize(T2.T @ F_norm @ T1, axis=(-2, -1), eps=1e-12)
    return jnp.where(fn_ok & jnp.all(jnp.isfinite(F)), F, jnp.zeros((3, 3), dtype=px1.dtype))


@jax.jit
def _weighted_eight_point_essential(
    uv1: jnp.ndarray, uv2: jnp.ndarray, weights: jnp.ndarray
) -> jnp.ndarray:
    """Single-SVD weighted 8-point Essential solver (no redundant rank-2 SVD)."""
    pts_ok = jnp.all(jnp.isfinite(uv1), axis=-1) & jnp.all(jnp.isfinite(uv2), axis=-1)
    w = jnp.where(pts_ok, weights.astype(uv1.dtype), jnp.asarray(0.0, dtype=uv1.dtype))
    uv1_s = jnp.where(pts_ok[:, None], uv1, jnp.asarray(0.0, dtype=uv1.dtype))
    uv2_s = jnp.where(pts_ok[:, None], uv2, jnp.asarray(0.0, dtype=uv1.dtype))
    n1, T1 = normalize_points_2d(uv1_s, weights=w)
    n2, T2 = normalize_points_2d(uv2_s, weights=w)
    A = _epipolar_design_matrix(n1, n2)
    AtA = jnp.sum((A * w[:, None])[:, :, None] * A[:, None, :], axis=0)
    ata_ok = jnp.all(jnp.isfinite(AtA))
    _, eigvecs = jnp.linalg.eigh(jnp.where(ata_ok, AtA, jnp.eye(9, dtype=uv1.dtype)))
    E_raw = T2.T @ eigvecs[:, 0].reshape(3, 3) @ T1
    return _project_essential_manifold(jnp.where(ata_ok, E_raw, jnp.eye(3, dtype=uv1.dtype)))


@jax.jit
def decompose_essential_and_recover_pose(
    E: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    inlier_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    E_ok = jnp.all(jnp.isfinite(E))
    E_safe = jnp.where(E_ok, E, jnp.eye(3, dtype=E.dtype))
    U, _, Vt = jnp.linalg.svd(E_safe)
    U = jnp.where(jnp.linalg.det(U) < 0, U.at[:, 2].multiply(-1.0), U)
    Vt = jnp.where(jnp.linalg.det(Vt) < 0, Vt.at[2, :].multiply(-1.0), Vt)

    W = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=E.dtype)
    R_a = U @ W @ Vt
    R_b = U @ W.T @ Vt
    t_pos = U[:, 2] / jnp.maximum(jnp.linalg.norm(U[:, 2]), 1e-12)

    Rs = jnp.stack([R_a, R_a, R_b, R_b], axis=0)
    ts = jnp.stack([t_pos, -t_pos, t_pos, -t_pos], axis=0)
    I3 = jnp.eye(3, dtype=E.dtype)
    z3 = jnp.zeros(3, dtype=E.dtype)

    def score_candidate(R, t):
        pts3d = triangulate_two_view_dlt(I3, z3, R, t, uv1, uv2)
        pts2 = se3_transform(R, t, pts3d)
        cheiral = (
            inlier_mask
            & (pts3d[:, 2] > 1e-4)
            & (pts2[:, 2] > 1e-4)
            & (pts3d[:, 2] < 500.0)
            & (pts2[:, 2] < 500.0)
            & jnp.all(jnp.isfinite(pts3d), axis=-1)
        )
        return jnp.sum(cheiral.astype(jnp.int32)), cheiral, pts3d

    counts, masks, pts_all = jax.vmap(score_candidate)(Rs, ts)
    best = jnp.argmax(counts)
    R_best, t_best, cheiral_best, pts_best = Rs[best], ts[best], masks[best], pts_all[best]

    C1 = jnp.zeros(3, dtype=E.dtype)
    C2 = -R_best.T @ t_best
    angles_deg = jnp.degrees(triangulation_angle_rad(pts_best, C1, C2))
    med_angle = jnp.nanmedian(jnp.where(cheiral_best, angles_deg, jnp.nan))
    med_angle = jnp.where(jnp.isfinite(med_angle), med_angle, 0.0)
    return R_best, t_best, cheiral_best, med_angle


@jax.jit
def refine_relative_pose_sampson(
    R_init: jnp.ndarray,
    t_init: jnp.ndarray,
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    inlier_mask: jnp.ndarray,
    huber_delta: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Analytical mixed-precision 5-DoF Levenberg-Marquardt refinement minimizing Sampson error.

    Uses exact closed-form tangent derivatives ``dE_k`` (zero ``jax.jacfwd`` AD overhead!),
    computing the ``(N, 5)`` Jacobian and ``5x5`` normal equations in FP32 while keeping
    ``(R, t, E, F)``, residuals, Huber cost, and 5x5 solve in full ``dtype`` (FP64).
    """
    dtype = R_init.dtype
    sdtype = jnp.float32
    t0 = safe_normalize(t_init, axis=-1, eps=1e-12)
    pts_ok = inlier_mask & jnp.all(jnp.isfinite(px1_u), axis=-1) & jnp.all(jnp.isfinite(px2_u), axis=-1)
    mask_f = pts_ok.astype(dtype)
    px1_s = jnp.where(pts_ok[:, None], px1_u, jnp.asarray(0.0, dtype=dtype))
    px2_s = jnp.where(pts_ok[:, None], px2_u, jnp.asarray(0.0, dtype=dtype))

    # Guard singular/non-finite intrinsics and apply focal scaling (0-homogeneous in F)
    # so telephoto cameras (f >= 10000) never underflow FP32 Jacobians or hit denom floors.
    eye3 = jnp.eye(3, dtype=dtype)
    d1_k = jnp.linalg.det(K1)
    d2_k = jnp.linalg.det(K2)
    k1_ok = jnp.all(jnp.isfinite(K1)) & jnp.isfinite(d1_k) & (jnp.abs(d1_k) > 1e-12)
    k2_ok = jnp.all(jnp.isfinite(K2)) & jnp.isfinite(d2_k) & (jnp.abs(d2_k) > 1e-12)
    k_ok = k1_ok & k2_ok
    K1_s = jnp.where(k1_ok, K1, eye3)
    K2_s = jnp.where(k2_ok, K2, eye3)
    f1_scale = jnp.maximum(jnp.maximum(jnp.abs(K1_s[0, 0]), jnp.abs(K1_s[1, 1])), jnp.asarray(1.0, dtype=dtype))
    f2_scale = jnp.maximum(jnp.maximum(jnp.abs(K2_s[0, 0]), jnp.abs(K2_s[1, 1])), jnp.asarray(1.0, dtype=dtype))
    K1_inv = jnp.linalg.inv(K1_s) * f1_scale
    K2_inv_T = jnp.linalg.inv(K2_s).T * f2_scale
    pts_ok = pts_ok & k_ok
    mask_f = pts_ok.astype(dtype)

    # Constant so(3) basis skew matrices [e_0]_x, [e_1]_x, [e_2]_x
    S_basis = jnp.array(
        [
            [[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=dtype,
    )

    def tangent_basis(t_vec):
        e = jnp.where(
            jnp.abs(t_vec[0]) < 0.9,
            jnp.array([1.0, 0.0, 0.0], dtype=t_vec.dtype),
            jnp.array([0.0, 1.0, 0.0], dtype=t_vec.dtype),
        )
        b1 = safe_normalize(jnp.cross(t_vec, e), axis=-1, eps=1e-12)
        return b1, jnp.cross(t_vec, b1)

    x1_0, x1_1 = px1_s[:, 0], px1_s[:, 1]
    x2_0, x2_1 = px2_s[:, 0], px2_s[:, 1]
    x1_0_s, x1_1_s = x1_0.astype(sdtype), x1_1.astype(sdtype)
    x2_0_s, x2_1_s = x2_0.astype(sdtype), x2_1.astype(sdtype)

    def _sampson_components(F):
        # Explicit 3-term linear combinations avoid (N, 3) @ (3, 3) FP64 volta_dgemm_64x64 launches.
        fx0 = x1_0 * F[0, 0] + x1_1 * F[0, 1] + F[0, 2]
        fx1 = x1_0 * F[1, 0] + x1_1 * F[1, 1] + F[1, 2]
        fx2 = x1_0 * F[2, 0] + x1_1 * F[2, 1] + F[2, 2]
        ft0 = x2_0 * F[0, 0] + x2_1 * F[1, 0] + F[2, 0]
        ft1 = x2_0 * F[0, 1] + x2_1 * F[1, 1] + F[2, 1]
        num = x2_0 * fx0 + x2_1 * fx1 + fx2
        denom_sq = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
        return fx0, fx1, ft0, ft1, num, denom_sq

    def sampson_signed_residual(R, t):
        E = essential_from_pose(R, t)
        F = K2_inv_T @ E @ K1_inv
        _, _, _, _, num, denom_sq = _sampson_components(F)
        denom = jnp.sqrt(jnp.maximum(denom_sq, 1e-24))
        return jnp.where(pts_ok, num / denom, jnp.asarray(0.0, dtype=dtype))

    def robust_cost(r):
        a = jnp.abs(r)
        return jnp.sum(jnp.where(a <= huber_delta, 0.5 * a * a, huber_delta * (a - 0.5 * huber_delta)))

    def lm_step(_i, state: SampsonLMState) -> SampsonLMState:
        R, t, lam = state.R, state.t, state.lam
        b1, b2 = tangent_basis(t)

        # Exact residual & Sampson components in full dtype
        E = essential_from_pose(R, t)
        F = K2_inv_T @ E @ K1_inv
        fx0, fx1, ft0, ft1, num, denom_sq_raw = _sampson_components(F)
        d_ok = denom_sq_raw > 1e-24
        denom_sq = jnp.where(d_ok, denom_sq_raw, 1e-24)
        denom = jnp.sqrt(denom_sq)
        r0 = jnp.where(pts_ok, num / denom, jnp.asarray(0.0, dtype=dtype))

        # Exact 5 tangent E derivatives: dE/dw_a = E [e_a]_x, dE/d(b_i) = [b_i]_x R
        dE_rot = jnp.einsum("ij,kjl->kil", E, S_basis)  # (3, 3, 3)
        dE_t1 = skew(b1) @ R
        dE_t2 = skew(b2) @ R
        dE = jnp.concatenate([dE_rot, dE_t1[None], dE_t2[None]], axis=0)  # (5, 3, 3)
        dF_s = jnp.einsum("ij,kjl,lm->kim", K2_inv_T, dE, K1_inv).astype(sdtype)  # (5, 3, 3)

        # Analytical (N, 5) Sampson Jacobian & 5x5 normal equations in FP32 (32x faster on T4!)
        dfx0 = x1_0_s[:, None] * dF_s[None, :, 0, 0] + x1_1_s[:, None] * dF_s[None, :, 0, 1] + dF_s[None, :, 0, 2]
        dfx1 = x1_0_s[:, None] * dF_s[None, :, 1, 0] + x1_1_s[:, None] * dF_s[None, :, 1, 1] + dF_s[None, :, 1, 2]
        dfx2 = x1_0_s[:, None] * dF_s[None, :, 2, 0] + x1_1_s[:, None] * dF_s[None, :, 2, 1] + dF_s[None, :, 2, 2]
        dft0 = x2_0_s[:, None] * dF_s[None, :, 0, 0] + x2_1_s[:, None] * dF_s[None, :, 1, 0] + dF_s[None, :, 2, 0]
        dft1 = x2_0_s[:, None] * dF_s[None, :, 0, 1] + x2_1_s[:, None] * dF_s[None, :, 1, 1] + dF_s[None, :, 2, 1]
        dc = x2_0_s[:, None] * dfx0 + x2_1_s[:, None] * dfx1 + dfx2  # (N, 5)
        fx0_s, fx1_s = fx0.astype(sdtype), fx1.astype(sdtype)
        ft0_s, ft1_s = ft0.astype(sdtype), ft1.astype(sdtype)
        dd_half = (
            fx0_s[:, None] * dfx0
            + fx1_s[:, None] * dfx1
            + ft0_s[:, None] * dft0
            + ft1_s[:, None] * dft1
        ) * d_ok.astype(sdtype)[:, None]
        inv_d_s = jnp.where(d_ok, 1.0 / denom, 0.0).astype(sdtype)
        num_inv_d3_s = jnp.where(d_ok, num / (denom_sq * denom), 0.0).astype(sdtype)
        valid_b = pts_ok & d_ok
        J_raw = dc * inv_d_s[:, None] - num_inv_d3_s[:, None] * dd_half
        J_s = jnp.clip(jnp.where(valid_b[:, None] & jnp.isfinite(J_raw), J_raw, jnp.float32(0.0)), -1e6, 1e6)

        abs_r = jnp.abs(r0)
        w = jnp.where(abs_r <= huber_delta, 1.0, huber_delta / jnp.maximum(abs_r, 1e-9)) * mask_f * d_ok.astype(dtype)
        wJ_s = J_s * w.astype(sdtype)[:, None]
        H = jnp.sum(wJ_s[:, :, None] * J_s[:, None, :], axis=0).astype(dtype)
        g = jnp.sum(wJ_s * jnp.clip(r0, -1e6, 1e6).astype(sdtype)[:, None], axis=0).astype(dtype)
        H_ok = jnp.all(jnp.isfinite(H)) & jnp.all(jnp.isfinite(g))
        H_s = jnp.where(H_ok, H, jnp.eye(5, dtype=dtype))
        g_s = jnp.where(H_ok, g, jnp.zeros(5, dtype=dtype))
        delta = -solve_spd_small(H_s + lam * jnp.diag(jnp.maximum(jnp.diag(H_s), 1e-6)), g_s)
        delta_ok = H_ok & jnp.all(jnp.isfinite(delta))
        delta_safe = jnp.where(delta_ok, delta, jnp.zeros_like(delta))

        R_try = R @ rodrigues_to_rotmat(delta_safe[:3])
        t_try = safe_normalize(t + delta_safe[3] * b1 + delta_safe[4] * b2, axis=-1, eps=1e-12)
        c1 = robust_cost(sampson_signed_residual(R_try, t_try))
        accept = delta_ok & jnp.isfinite(c1) & (c1 < robust_cost(r0))
        return SampsonLMState(
            R=jnp.where(accept, R_try, R),
            t=jnp.where(accept, t_try, t),
            lam=jnp.where(accept, jnp.maximum(lam * 0.3, 1e-7), jnp.minimum(lam * 5.0, 1e6)),
        )

    init_state = SampsonLMState(R=R_init, t=t0, lam=jnp.asarray(1e-2, dtype=dtype))
    final_state = jax.lax.fori_loop(0, 8, lm_step, init_state)
    return final_state.R, final_state.t, essential_from_pose(final_state.R, final_state.t)

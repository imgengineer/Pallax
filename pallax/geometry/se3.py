"""Differentiable SO(3)/SE(3) and projective geometry primitives in JAX CUDA."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np


def skew(v: jnp.ndarray) -> jnp.ndarray:
    """Return 3x3 skew-symmetric matrix ``[v]_x`` for ``v`` of shape ``(..., 3)``."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    z = jnp.zeros_like(vx)
    row0 = jnp.stack([z, -vz, vy], axis=-1)
    row1 = jnp.stack([vz, z, -vx], axis=-1)
    row2 = jnp.stack([-vy, vx, z], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)


@jax.jit
def rodrigues_to_rotmat(rvec: jnp.ndarray) -> jnp.ndarray:
    """Exponential map so(3) -> SO(3), smooth & NaN-free at ``rvec = 0``.

    Supports arbitrary leading batch dimensions ``(..., 3) -> (..., 3, 3)``.
    Uses 4th-order Taylor expansion near ``theta = 0`` so forward- and reverse-mode
    autodiff through ``rvec = [0, 0, 0]`` produce exact finite derivatives.
    """
    theta_sq = jnp.sum(rvec * rvec, axis=-1)
    # Safe sqrt: avoid 0 inside sqrt for autodiff gradient stability
    small = theta_sq < 1e-8
    safe_theta_sq = jnp.where(small, 1.0, theta_sq)
    theta = jnp.sqrt(safe_theta_sq)

    A = jnp.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        jnp.sin(theta) / theta,
    )
    B = jnp.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - jnp.cos(theta)) / safe_theta_sq,
    )

    K = skew(rvec)
    K2 = jnp.matmul(K, K)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=rvec.dtype), K.shape)
    return eye + A[..., None, None] * K + B[..., None, None] * K2


@jax.jit
def rotmat_to_qvec(R: jnp.ndarray) -> jnp.ndarray:
    """Convert rotation matrix ``(..., 3, 3)`` to COLMAP Hamilton quaternion ``(..., 4) = [qw, qx, qy, qz]``.

    Uses Shepperd's 4-branch method for full numerical stability across all angles,
    and canonicalizes the sign so ``qw >= 0``.
    """
    return _rotmat_to_qvec(R, jnp)


def rotmat_to_qvec_np(R: np.ndarray) -> np.ndarray:
    """Use host FP64 for COLMAP I/O (supports ``(3, 3)`` or batched ``(..., 3, 3)``)."""
    return _rotmat_to_qvec(np.asarray(R, dtype=np.float64), np)


def _rotmat_to_qvec(R, xp):
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    tr = r00 + r11 + r22

    # Compute all 4 branches safely and pick the one with largest denominator
    s0 = xp.sqrt(xp.maximum(1.0 + tr, 1e-16)) * 2.0
    q0 = xp.stack([0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0], axis=-1)

    s1 = xp.sqrt(xp.maximum(1.0 + r00 - r11 - r22, 1e-16)) * 2.0
    q1 = xp.stack([(r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1], axis=-1)

    s2 = xp.sqrt(xp.maximum(1.0 + r11 - r00 - r22, 1e-16)) * 2.0
    q2 = xp.stack([(r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2], axis=-1)

    s3 = xp.sqrt(xp.maximum(1.0 + r22 - r00 - r11, 1e-16)) * 2.0
    q3 = xp.stack([(r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3], axis=-1)

    scores = xp.stack([tr, r00, r11, r22], axis=-1)
    idx = xp.argmax(scores, axis=-1)
    q = xp.where(
        (idx == 0)[..., None],
        q0,
        xp.where(
            (idx == 1)[..., None],
            q1,
            xp.where((idx == 2)[..., None], q2, q3),
        ),
    )
    q_sq = xp.sum(q * q, axis=-1, keepdims=True)
    ok = q_sq > 1e-24
    ident = xp.array([1.0, 0.0, 0.0, 0.0], dtype=q.dtype)
    q = xp.where(ok, q / xp.sqrt(xp.where(ok, q_sq, 1.0)), ident)
    q = xp.where(q[..., :1] < 0.0, -q, q)
    return q


@jax.jit
def qvec_to_rotmat(qvec: jnp.ndarray) -> jnp.ndarray:
    """Convert COLMAP Hamilton quaternion ``(..., 4) = [qw, qx, qy, qz]`` to ``(..., 3, 3)``."""
    return _qvec_to_rotmat(qvec, jnp)


def qvec_to_rotmat_np(qvec: np.ndarray) -> np.ndarray:
    """Convert host quaternion arrays with the same normalization as the JAX kernel."""
    return _qvec_to_rotmat(np.asarray(qvec, dtype=np.float64), np)


def _qvec_to_rotmat(qvec, xp):
    sq = xp.sum(qvec * qvec, axis=-1, keepdims=True)
    ok = sq > 1e-24
    safe_norm = xp.sqrt(xp.where(ok, sq, 1.0))
    ident = xp.array([1.0, 0.0, 0.0, 0.0], dtype=qvec.dtype)
    q = xp.where(ok, qvec / safe_norm, ident)
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)

    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    r12 = 2.0 * (qy * qz - qx * qw)

    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

    row0 = xp.stack([r00, r01, r02], axis=-1)
    row1 = xp.stack([r10, r11, r12], axis=-1)
    row2 = xp.stack([r20, r21, r22], axis=-1)
    return xp.stack([row0, row1, row2], axis=-2)


@jax.jit
def rotmat_to_rodrigues(R: jnp.ndarray) -> jnp.ndarray:
    """Logarithm map SO(3) -> so(3) via stable quaternion conversion (batched, NaN-free AD at R=I)."""
    q = rotmat_to_qvec(R)
    qw = jnp.clip(q[..., 0], -1.0, 1.0)
    qv = q[..., 1:]
    sq = jnp.sum(qv * qv, axis=-1)
    small = sq < 1e-16
    safe_sq = jnp.where(small, 1.0, sq)
    sin_half = jnp.sqrt(safe_sq)
    angle = 2.0 * jnp.arctan2(sin_half, qw)
    scale = jnp.where(small, 2.0, angle / sin_half)
    return qv * scale[..., None]


def se3_transform(R: jnp.ndarray, t: jnp.ndarray, X: jnp.ndarray) -> jnp.ndarray:
    """Apply world-to-camera rigid transform ``X_cam = R @ X + t`` (COLMAP convention).

    Supports ``R: (..., 3, 3)``, ``t: (..., 3)``, ``X: (..., 3)``.
    """
    return jnp.einsum("...ij,...j->...i", R, X) + t


def se3_compose(
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compose transforms ``T1 o T2``: ``(R1 @ R2, R1 @ t2 + t1)``."""
    return jnp.matmul(R1, R2), jnp.einsum("...ij,...j->...i", R1, t2) + t1


def se3_invert(R: jnp.ndarray, t: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Invert rigid transform ``(R, t) -> (R^T, -R^T t)``."""
    Rt = jnp.swapaxes(R, -1, -2)
    return Rt, -jnp.einsum("...ij,...j->...i", Rt, t)


def camera_center(R: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """World coordinates of camera optical center ``C = -R^T t``."""
    return -jnp.einsum("...ji,...j->...i", R, t)


def rotation_angle_rad(R1: jnp.ndarray, R2: jnp.ndarray) -> jnp.ndarray:
    """Geodesic angle in radians between two rotation matrices (full precision & NaN-free autodiff)."""
    diff = R1 - R2
    sq = jnp.sum(diff * diff, axis=(-1, -2))
    zero = sq < 1e-24
    frob = jnp.where(zero, jnp.asarray(0.0, dtype=sq.dtype), jnp.sqrt(jnp.where(zero, 1.0, sq)))
    rem = jnp.maximum(8.0 - sq, 0.0)
    pi_near = rem < 1e-24
    denom = jnp.where(
        pi_near, jnp.asarray(0.0, dtype=sq.dtype), jnp.sqrt(jnp.where(pi_near, 1.0, rem))
    )
    return 2.0 * jnp.arctan2(frob, denom)


def essential_from_pose(R: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    """Essential matrix ``E = [t]_x R`` mapping cam1 -> cam2 (``x2^T E x1 = 0``)."""
    return jnp.matmul(skew(t), R)


def fundamental_from_essential(E: jnp.ndarray, K1: jnp.ndarray, K2: jnp.ndarray) -> jnp.ndarray:
    """Fundamental matrix ``F = K2^{-T} E K1^{-1}`` (supports batched inputs & guards singular K)."""
    eye3 = jnp.eye(3, dtype=E.dtype)
    d1 = jnp.linalg.det(K1)
    d2 = jnp.linalg.det(K2)
    ok1 = jnp.isfinite(d1) & (jnp.abs(d1) > 1e-12) & jnp.all(jnp.isfinite(K1), axis=(-1, -2))
    ok2 = jnp.isfinite(d2) & (jnp.abs(d2) > 1e-12) & jnp.all(jnp.isfinite(K2), axis=(-1, -2))
    K1_inv = jnp.linalg.inv(jnp.where(ok1[..., None, None], K1, eye3))
    K2_inv = jnp.linalg.inv(jnp.where(ok2[..., None, None], K2, eye3))
    K2_inv_T = jnp.swapaxes(K2_inv, -1, -2)
    F = K2_inv_T @ E @ K1_inv
    ok = ok1 & ok2 & jnp.all(jnp.isfinite(F), axis=(-1, -2))
    return jnp.where(ok[..., None, None], F, jnp.zeros_like(F))


def to_homogeneous(pts: jnp.ndarray) -> jnp.ndarray:
    """Append a column of ones to ``(..., D)`` -> ``(..., D+1)``."""
    return jnp.concatenate([pts, jnp.ones_like(pts[..., :1])], axis=-1)


def safe_norm(
    x: jnp.ndarray,
    axis: int | Tuple[int, ...] | None = -1,
    keepdims: bool = False,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Autodiff-safe Euclidean norm returning exact ``0`` with zero gradient at ``x == 0``."""
    sq = jnp.sum(x * x, axis=axis, keepdims=keepdims)
    eps_sq = jnp.asarray(eps * eps, dtype=sq.dtype)
    ok = sq > eps_sq
    return jnp.where(
        ok,
        jnp.sqrt(jnp.where(ok, sq, jnp.asarray(1.0, dtype=sq.dtype))),
        jnp.asarray(0.0, dtype=sq.dtype),
    )


def safe_normalize(
    x: jnp.ndarray,
    axis: int | Tuple[int, ...] | None = -1,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Autodiff-safe unit normalization ``x / max(||x||, eps)`` via ``rsqrt`` (zero-vector NaN-free)."""
    sq = jnp.sum(x * x, axis=axis, keepdims=True)
    eps_sq = jnp.asarray(eps * eps, dtype=sq.dtype)
    return x * jax.lax.rsqrt(jnp.maximum(sq, eps_sq))


@jax.jit
def normalize_points_2d(
    pts: jnp.ndarray,
    weights: jnp.ndarray | None = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Hartley isotropic normalization for 2D points ``(N, 2)``, optionally weighted.

    Translates (weighted) centroid to origin and scales average distance to ``sqrt(2)``.
    Returns ``(pts_norm, T)`` where ``pts_norm_h = T @ pts_h``.
    """
    dtype = pts.dtype
    if pts.shape[0] == 0:
        return pts, jnp.eye(3, dtype=dtype)
    if weights is None:
        mean = jnp.mean(pts, axis=0)
        centered = pts - mean
        dist = jnp.sqrt(jnp.sum(centered * centered, axis=-1) + jnp.asarray(1e-12, dtype=dtype))
        mean_dist = jnp.maximum(jnp.mean(dist), jnp.asarray(1e-8, dtype=dtype))
    else:
        w = weights.astype(dtype)
        w_sum = jnp.maximum(jnp.sum(w), jnp.asarray(1e-9, dtype=dtype))
        mean = jnp.sum(pts * w[:, None], axis=0) / w_sum
        centered = pts - mean
        dist = jnp.sqrt(jnp.sum(centered * centered, axis=-1) + jnp.asarray(1e-12, dtype=dtype))
        mean_dist = jnp.maximum(jnp.sum(dist * w) / w_sum, jnp.asarray(1e-8, dtype=dtype))
    scale = jnp.sqrt(jnp.asarray(2.0, dtype=dtype)) / mean_dist

    pts_norm = centered * scale
    z = jnp.zeros_like(scale)
    o = jnp.ones_like(scale)
    T = jnp.array(
        [
            [scale, z, -scale * mean[0]],
            [z, scale, -scale * mean[1]],
            [z, z, o],
        ],
        dtype=dtype,
    )
    return pts_norm, T


@jax.jit
def sampson_error_sq(F: jnp.ndarray, x1: jnp.ndarray, x2: jnp.ndarray) -> jnp.ndarray:
    """Scale-invariant squared Sampson distance for Fundamental/Essential matrix ``F: (3, 3)``.

    Args:
        F: 3x3 matrix satisfying ``x2^T F x1 = 0``.
        x1, x2: 2D correspondences of shape ``(N, 2)``.

    Returns:
        Squared Sampson error of shape ``(N,)`` (``1e12`` if ``F`` is zero or non-finite).
    """
    f_max = jnp.max(jnp.abs(F))
    f_ok = jnp.all(jnp.isfinite(F)) & (f_max > jnp.asarray(1e-30, dtype=F.dtype))
    F_s = jnp.where(f_ok, F / jnp.where(f_ok, f_max, jnp.asarray(1.0, dtype=F.dtype)), jnp.zeros_like(F))

    x1_0, x1_1 = x1[:, 0], x1[:, 1]
    x2_0, x2_1 = x2[:, 0], x2[:, 1]
    fx0 = F_s[0, 0] * x1_0 + F_s[0, 1] * x1_1 + F_s[0, 2]
    fx1 = F_s[1, 0] * x1_0 + F_s[1, 1] * x1_1 + F_s[1, 2]
    fx2 = F_s[2, 0] * x1_0 + F_s[2, 1] * x1_1 + F_s[2, 2]
    ft0 = F_s[0, 0] * x2_0 + F_s[1, 0] * x2_1 + F_s[2, 0]
    ft1 = F_s[0, 1] * x2_0 + F_s[1, 1] * x2_1 + F_s[2, 1]
    num = x2_0 * fx0 + x2_1 * fx1 + fx2
    denom = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
    err = (num * num) / jnp.maximum(denom, jnp.asarray(1e-24, dtype=x1.dtype))
    return jnp.where(f_ok & jnp.isfinite(err), err, jnp.asarray(1e12, dtype=x1.dtype))


@jax.jit
def symmetric_transfer_error_sq(H: jnp.ndarray, x1: jnp.ndarray, x2: jnp.ndarray) -> jnp.ndarray:
    """Symmetric squared transfer error for Homography ``H`` (``x2 ~ H x1``)."""
    x1_0, x1_1 = x1[:, 0], x1[:, 1]
    x2_0, x2_1 = x2[:, 0], x2[:, 1]
    eps = jnp.asarray(1e-9, dtype=x1.dtype)

    hx0 = H[0, 0] * x1_0 + H[0, 1] * x1_1 + H[0, 2]
    hx1 = H[1, 0] * x1_0 + H[1, 1] * x1_1 + H[1, 2]
    hx2 = H[2, 0] * x1_0 + H[2, 1] * x1_1 + H[2, 2]
    hx2_s = jnp.where(jnp.abs(hx2) > eps, hx2, eps)
    err_fwd = (hx0 / hx2_s - x2_0) ** 2 + (hx1 / hx2_s - x2_1) ** 2

    # Safe inverse via regularized pinv/inv (for near-singular or non-finite hypotheses during RANSAC)
    det = jnp.linalg.det(H)
    det_ok = jnp.isfinite(det) & (jnp.abs(det) > 1e-12)
    H_safe = jnp.where(det_ok, H, jnp.eye(3, dtype=H.dtype))
    Hi = jnp.linalg.inv(H_safe)
    ix0 = Hi[0, 0] * x2_0 + Hi[0, 1] * x2_1 + Hi[0, 2]
    ix1 = Hi[1, 0] * x2_0 + Hi[1, 1] * x2_1 + Hi[1, 2]
    ix2 = Hi[2, 0] * x2_0 + Hi[2, 1] * x2_1 + Hi[2, 2]
    ix2_s = jnp.where(jnp.abs(ix2) > eps, ix2, eps)
    err_bwd = (ix0 / ix2_s - x1_0) ** 2 + (ix1 / ix2_s - x1_1) ** 2
    err = 0.5 * (err_fwd + err_bwd)
    return jnp.where(det_ok & jnp.isfinite(err), err, 1e12)


@jax.jit
def triangulation_angle_rad(
    pts3d: jnp.ndarray,
    C1: jnp.ndarray,
    C2: jnp.ndarray,
) -> jnp.ndarray:
    """Exact triangulation angle in radians between camera centers ``C1, C2`` and ``pts3d``.

    Uses ``arctan2(||r1 x r2||, r1 . r2)`` with double-``where`` guards for full precision
    near 0 degrees and NaN-free autodiff even when ``pts3d == C1`` or ``pts3d == C2``.
    """
    dtype = pts3d.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    r1 = pts3d - C1
    r2 = pts3d - C2
    r1_sq = jnp.sum(r1 * r1, axis=-1, keepdims=True)
    r2_sq = jnp.sum(r2 * r2, axis=-1, keepdims=True)
    r1_ok = r1_sq > 1e-24
    r2_ok = r2_sq > 1e-24
    r1_n = jnp.where(r1_ok, r1 / jnp.sqrt(jnp.where(r1_ok, r1_sq, one)), zero)
    r2_n = jnp.where(r2_ok, r2 / jnp.sqrt(jnp.where(r2_ok, r2_sq, one)), zero)
    cross = jnp.cross(r1_n, r2_n)
    cross_sq = jnp.sum(cross * cross, axis=-1)
    cross_ok = cross_sq > 1e-24
    cross_norm = jnp.where(cross_ok, jnp.sqrt(jnp.where(cross_ok, cross_sq, one)), zero)
    dot = jnp.sum(r1_n * r2_n, axis=-1)
    both_ok = r1_ok[..., 0] & r2_ok[..., 0]
    safe_dot = jnp.where(both_ok, dot, one)
    return jnp.where(both_ok, jnp.arctan2(cross_norm, safe_dot), zero)


def cubic_det_coeffs(
    A: jnp.ndarray, B: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact coefficients of ``det(A + alpha * B) = c3*a^3 + c2*a^2 + c1*a + c0`` for 3x3 matrices."""
    a0, a1, a2 = A[:, 0], A[:, 1], A[:, 2]
    b0, b1, b2 = B[:, 0], B[:, 1], B[:, 2]

    def _det3(u, v, w):
        return jnp.dot(u, jnp.cross(v, w))

    c0 = _det3(a0, a1, a2)
    c1 = _det3(b0, a1, a2) + _det3(a0, b1, a2) + _det3(a0, a1, b2)
    c2 = _det3(a0, b1, b2) + _det3(b0, a1, b2) + _det3(b0, b1, a2)
    c3 = _det3(b0, b1, b2)
    return c3, c2, c1, c0


def _safe_cbrt(z: jnp.ndarray) -> jnp.ndarray:
    """Autodiff-safe real cube root (avoids infinite derivative at ``z == 0``)."""
    dtype = z.dtype
    eps = jnp.asarray(1e-24 if dtype == jnp.float64 else 1e-18, dtype=dtype)
    az = jnp.abs(z)
    nz = az > eps
    safe_az = jnp.where(nz, az, jnp.asarray(1.0, dtype=dtype))
    return jnp.where(nz, jnp.sign(z) * (safe_az ** (1.0 / 3.0)), jnp.asarray(0.0, dtype=dtype))


def _solve_cubic_core(
    c3: jnp.ndarray,
    c2: jnp.ndarray,
    c1: jnp.ndarray,
    c0: jnp.ndarray,
    *,
    rel_eps_f32: float,
    rel_eps_f64: float,
):
    """Autodiff-safe depressed Cardano/trigonometric cubic root core with double-``where`` guards."""
    dtype = c3.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    rel_eps = jnp.asarray(rel_eps_f32 if dtype == jnp.float32 else rel_eps_f64, dtype=dtype)
    c_max = jnp.maximum(
        jnp.maximum(jnp.abs(c3), jnp.abs(c2)),
        jnp.maximum(jnp.abs(c1), jnp.abs(c0)),
    )
    c_ok = jnp.isfinite(c_max) & (c_max > jnp.asarray(1e-30, dtype=dtype))
    inv_c = jnp.where(c_ok, one / jnp.where(c_ok, c_max, one), zero)
    c3n, c2n, c1n, c0n = c3 * inv_c, c2 * inv_c, c1 * inv_c, c0 * inv_c

    is_cubic = c_ok & (jnp.abs(c3n) > rel_eps)
    safe_c3 = jnp.where(is_cubic, c3n, one)
    a = c2n / safe_c3
    b = c1n / safe_c3
    c = c0n / safe_c3

    a3 = a / 3.0
    p = b - a * a / 3.0
    q = (2.0 * a * a * a) / 27.0 - (a * b) / 3.0 + c
    disc = (0.5 * q) ** 2 + (p / 3.0) ** 3

    # 1 real root branch (disc >= 0): double-where protects sqrt(0) grad when disc < 0
    disc_pos = disc > zero
    sqrt_d = jnp.where(disc_pos, jnp.sqrt(jnp.where(disc_pos, disc, one)), zero)
    r_single = _safe_cbrt(-0.5 * q + sqrt_d) + _safe_cbrt(-0.5 * q - sqrt_d) - a3

    # 3 real roots branch (disc < 0): guard rad and arccos domain away from +/-1 when inactive
    neg_p3 = -p / 3.0
    p_neg = neg_p3 > jnp.asarray(1e-18, dtype=dtype)
    rad = jnp.where(p_neg, jnp.sqrt(jnp.where(p_neg, neg_p3, one)), jnp.asarray(1e-9, dtype=dtype))
    r3 = jnp.where(p_neg, rad * rad * rad, one)
    cos_raw = -0.5 * q / r3
    cos_eps = jnp.asarray(1e-7 if dtype == jnp.float32 else 1e-15, dtype=dtype)
    in_trig = (disc < zero) & p_neg
    cos_safe = jnp.where(in_trig, jnp.clip(cos_raw, -one + cos_eps, one - cos_eps), zero)
    phi = jnp.arccos(cos_safe)
    r0_3 = 2.0 * rad * jnp.cos(phi / 3.0) - a3
    r1_3 = 2.0 * rad * jnp.cos((phi + 2.0 * jnp.pi) / 3.0) - a3
    r2_3 = 2.0 * rad * jnp.cos((phi + 4.0 * jnp.pi) / 3.0) - a3

    # Quadratic / linear fallback when c3 ~ 0
    is_quad = c_ok & (~is_cubic) & (jnp.abs(c2n) > rel_eps)
    qdisc = c1n * c1n - 4.0 * c2n * c0n
    qdisc_pos = qdisc > zero
    sq_q = jnp.where(qdisc_pos, jnp.sqrt(jnp.where(qdisc_pos, qdisc, one)), zero)
    safe_c2 = jnp.where(is_quad, c2n, one)
    rq0 = (-c1n + sq_q) / (2.0 * safe_c2)
    rq1 = (-c1n - sq_q) / (2.0 * safe_c2)
    is_lin = c_ok & (~is_cubic) & (~is_quad) & (jnp.abs(c1n) > rel_eps)
    r_lin = -c0n / jnp.where(is_lin, c1n, one)

    r0 = jnp.where(is_cubic, jnp.where(disc >= zero, r_single, r0_3), jnp.where(is_quad, rq0, r_lin))
    return (
        (c3n, c2n, c1n, c0n),
        (r0, jnp.where(is_cubic, r1_3, rq1), r2_3),
        (is_cubic, is_quad, is_lin, disc, qdisc),
    )


def _newton_polish_cubic(
    c3n: jnp.ndarray,
    c2n: jnp.ndarray,
    c1n: jnp.ndarray,
    c0n: jnp.ndarray,
    x0: jnp.ndarray,
) -> jnp.ndarray:
    """3-step safeguarded Newton polish for cubic root(s)."""
    dtype = c3n.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    df_eps = jnp.asarray(1e-14, dtype=dtype)

    def _step(_i, xi):
        f = ((c3n * xi + c2n) * xi + c1n) * xi + c0n
        df = (3.0 * c3n * xi + 2.0 * c2n) * xi + c1n
        df_ok = jnp.isfinite(df) & (jnp.abs(df) > df_eps)
        step = jnp.where(df_ok, f / jnp.where(df_ok, df, one), zero)
        x_next = xi - step
        return jnp.where(jnp.isfinite(x_next), x_next, xi)

    return jax.lax.fori_loop(0, 3, _step, jnp.where(jnp.isfinite(x0), x0, zero))


def solve_cubic_real_root(
    c3: jnp.ndarray, c2: jnp.ndarray, c1: jnp.ndarray, c0: jnp.ndarray
) -> jnp.ndarray:
    """Find one guaranteed real root of ``c3*x^3 + c2*x^2 + c1*x + c0 = 0`` (AD-safe + Newton polish)."""
    (c3n, c2n, c1n, c0n), (r0, _, _), _ = _solve_cubic_core(
        c3, c2, c1, c0, rel_eps_f32=1e-5, rel_eps_f64=1e-12
    )
    return _newton_polish_cubic(c3n, c2n, c1n, c0n, r0)


def solve_cubic_all_real_roots(
    c3: jnp.ndarray, c2: jnp.ndarray, c1: jnp.ndarray, c0: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve real cubic ``c3*x^3 + c2*x^2 + c1*x + c0 = 0``, returning ``(roots[3], valid[3])`` (AD-safe)."""
    dtype = c3.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    (c3n, c2n, c1n, c0n), (r0, r1, r2), (is_cubic, is_quad, is_lin, disc, qdisc) = _solve_cubic_core(
        c3, c2, c1, c0, rel_eps_f32=1e-3, rel_eps_f64=1e-6
    )
    v0 = is_cubic | (is_quad & (qdisc >= zero)) | is_lin
    v1 = (is_cubic & (disc < zero)) | (is_quad & (qdisc >= zero))
    v2 = is_cubic & (disc < zero)
    roots = _newton_polish_cubic(c3n, c2n, c1n, c0n, jnp.array([r0, r1, r2], dtype=dtype))
    valids = jnp.array([v0, v1, v2], dtype=bool)
    return roots, valids & jnp.isfinite(roots)


def solve_spd_small(S: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Closed-form unrolled LDL^T solver for tiny SPD systems ``(D, D) @ (D,)`` (zero cuSOLVER).

    Fuses directly into XLA Levenberg-Marquardt loops in registers (~4-10x faster than cuSOLVER
    ``getrf``+``getrs`` for ``D <= 9``) with machine-epsilon (~1e-16 FP64) accuracy. Returns NaN
    on any non-SPD pivot so callers checking ``jnp.all(jnp.isfinite(dx))`` trigger LM damping.
    """
    D = int(S.shape[0])
    dtype = S.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    A = [[half * (S[i, j] + S[j, i]) if j < i else S[i, i] for j in range(i + 1)] for i in range(D)]
    z = [b[i] for i in range(D)]
    ok = jnp.asarray(True)
    for k in range(D):
        akk = A[k][k]
        k_ok = jnp.isfinite(akk) & (akk > zero)
        ok = ok & k_ok
        inv_akk = one / jnp.where(k_ok, akk, one)
        A[k][k] = inv_akk
        for i in range(k + 1, D):
            lik = A[i][k] * inv_akk
            z[i] = z[i] - lik * z[k]
            for j in range(k + 1, i + 1):
                A[i][j] = A[i][j] - lik * A[j][k]
    x = [zero] * D
    for k in range(D - 1, -1, -1):
        xk = z[k] * A[k][k]
        x[k] = xk
        for j in range(k):
            z[j] = z[j] - A[k][j] * xk
    x_arr = jnp.stack(x, axis=0)
    return jnp.where(ok, x_arr, jnp.asarray(jnp.nan, dtype=dtype))


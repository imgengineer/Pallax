"""Pure JAX-CUDA two-view and multi-view triangulation with nonlinear refinement."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array
from pallax.kernels.compilation import pallax_jit
from pallax.geometry.camera import (
    FAMILY_SLOT,
    project_cam_points,
    unproject_pixels,
    unproject_pixels_brown_conrady,
)
from pallax.geometry.se3 import camera_center, se3_transform, triangulation_angle_rad


def _inv_sym_3x3(H: jnp.ndarray) -> jnp.ndarray:
    """Closed-form scale-normalized cofactor inverse of symmetric 3x3 matrix (zero cuSOLVER calls)."""
    dtype = H.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    s = jnp.max(jnp.abs(H), axis=(-2, -1))
    s_ok = jnp.isfinite(s) & (s > jnp.asarray(1e-30, dtype=dtype))
    inv_s = jnp.where(s_ok, one / jnp.where(s_ok, s, one), zero)
    Hn = H * inv_s[..., None, None]

    a = Hn[..., 0, 0]
    b = Hn[..., 0, 1]
    c = Hn[..., 0, 2]
    d = Hn[..., 1, 1]
    e = Hn[..., 1, 2]
    f = Hn[..., 2, 2]

    c00 = d * f - e * e
    c01 = c * e - b * f
    c02 = b * e - c * d
    c11 = a * f - c * c
    c12 = b * c - a * e
    c22 = a * d - b * b

    det = a * c00 + b * c01 + c * c02
    det_eps = jnp.asarray(1e-18 if dtype == jnp.float64 else 1e-12, dtype=dtype)
    det_ok = s_ok & jnp.isfinite(det) & (jnp.abs(det) > det_eps)
    safe_det = jnp.where(det_ok, det, one)
    scale_out = jnp.where(det_ok, inv_s / safe_det, zero)

    r0 = jnp.stack([c00, c01, c02], axis=-1)
    r1 = jnp.stack([c01, c11, c12], axis=-1)
    r2 = jnp.stack([c02, c12, c22], axis=-1)
    adj = jnp.stack([r0, r1, r2], axis=-2)
    return jnp.where(det_ok[..., None, None], adj * scale_out[..., None, None], zero)


@pallax_jit
def triangulate_two_view_dlt(
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
) -> jnp.ndarray:
    """Batched closed-form exact ray-ray midpoint two-view triangulation on GPU.

    Supports both shared single-pair poses ``(3, 3)/(3,)`` and per-point batched poses
    ``(N, 3, 3)/(N, 3)``. Solves the exact 2x2 least-squares closest-ray intersection
    in ~35 fused FLOPs per point with zero cuSOLVER SVD overhead.
    """
    ones = jnp.ones((uv1.shape[0], 1), dtype=uv1.dtype)
    r1_c = jnp.concatenate([uv1, ones], axis=-1)
    r2_c = jnp.concatenate([uv2, ones], axis=-1)

    if R1.ndim == 3:
        C1 = -jnp.sum(R1 * t1[:, :, None], axis=1)  # (N, 3)
        C2 = -jnp.sum(R2 * t2[:, :, None], axis=1)  # (N, 3)
        d1 = jnp.sum(r1_c[:, :, None] * R1, axis=1)  # (N, 3)
        d2 = jnp.sum(r2_c[:, :, None] * R2, axis=1)  # (N, 3)
        delta = C2 - C1  # (N, 3)
        C1_b, C2_b = C1, C2
    else:
        C1 = -R1.T @ t1  # (3,)
        C2 = -R2.T @ t2  # (3,)
        d1 = uv1[:, 0:1] * R1[0:1, :] + uv1[:, 1:2] * R1[1:2, :] + R1[2:3, :]
        d2 = uv2[:, 0:1] * R2[0:1, :] + uv2[:, 1:2] * R2[1:2, :] + R2[2:3, :]
        delta = (C2 - C1)[None, :]  # (1, 3)
        C1_b, C2_b = C1[None, :], C2[None, :]

    a = jnp.sum(d1 * d1, axis=-1)
    c = jnp.sum(d2 * d2, axis=-1)
    cross = jnp.cross(d1, d2)
    det = jnp.sum(cross * cross, axis=-1)  # == a*c - b^2 >= 0 without FP32 cancellation
    det_ok = jnp.isfinite(det) & (det > jnp.maximum(1e-12 * a * c, 1e-24))
    safe_det = jnp.where(det_ok, det, jnp.asarray(1.0, dtype=d1.dtype))
    lam1 = jnp.sum(jnp.cross(delta, d2) * cross, axis=-1) / safe_det
    lam2 = jnp.sum(jnp.cross(delta, d1) * cross, axis=-1) / safe_det

    p1 = C1_b + lam1[:, None] * d1
    p2 = C2_b + lam2[:, None] * d2
    mid = 0.5 * (p1 + p2)
    return jnp.where(det_ok[:, None], mid, jnp.full_like(mid, jnp.nan))


@pallax_jit
def triangulate_multiview_dlt(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    uvs: jnp.ndarray,
    valid_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Triangulate a single 3D point from up to ``V`` views via UTM-centered weighted DLT."""
    from pallax.geometry.se3 import safe_normalize

    dtype = Rs.dtype
    ok_v = (
        (valid_mask > 0)
        & jnp.all(jnp.isfinite(uvs), axis=-1)
        & jnp.all(jnp.isfinite(Rs), axis=(-1, -2))
        & jnp.all(jnp.isfinite(ts), axis=-1)
    )
    w = jnp.where(ok_v, valid_mask.astype(dtype), jnp.asarray(0.0, dtype=dtype))
    eye3 = jnp.eye(3, dtype=dtype)
    Rs_safe = jnp.where(ok_v[:, None, None], Rs, eye3[None, :, :])
    ts_safe = jnp.where(ok_v[:, None], ts, jnp.asarray(0.0, dtype=dtype))
    uvs_safe = jnp.where(ok_v[:, None], uvs, jnp.asarray(0.0, dtype=dtype))

    # Shift origin to weighted camera center centroid so UTM coordinates stay well-conditioned
    Cs = -jnp.sum(Rs_safe * ts_safe[:, :, None], axis=1)
    w_sum = jnp.sum(w)
    C_ref = jnp.sum(w[:, None] * Cs, axis=0) / jnp.maximum(w_sum, jnp.asarray(1e-12, dtype=dtype))
    ts_local = ts_safe + jnp.sum(Rs_safe * C_ref[None, None, :], axis=-1)
    Ps = jnp.concatenate([Rs_safe, ts_local[:, :, None]], axis=2)

    ax = safe_normalize(uvs_safe[:, 0:1] * Ps[:, 2, :] - Ps[:, 0, :], axis=-1, eps=1e-12)
    ay = safe_normalize(uvs_safe[:, 1:2] * Ps[:, 2, :] - Ps[:, 1, :], axis=-1, eps=1e-12)

    AtA = jnp.sum(
        w[:, None, None] * (ax[:, :, None] * ax[:, None, :] + ay[:, :, None] * ay[:, None, :]),
        axis=0,
    )
    has_two = jnp.sum(ok_v.astype(jnp.int32)) >= 2
    ata_ok = has_two & jnp.all(jnp.isfinite(AtA))
    AtA_safe = jnp.where(ata_ok, AtA, jnp.eye(4, dtype=dtype))
    _, eigvecs = jnp.linalg.eigh(AtA_safe)
    X_h = eigvecs[:, 0]
    w_ok = ata_ok & jnp.isfinite(X_h[3]) & (jnp.abs(X_h[3]) > 1e-12)
    denom = jnp.where(w_ok, X_h[3], jnp.asarray(1.0, dtype=dtype))
    X_world = X_h[:3] / denom + C_ref
    return jnp.where(w_ok & jnp.all(jnp.isfinite(X_world)), X_world, jnp.full((3,), jnp.nan, dtype=dtype))


def _refine_two_view_gn(
    X_init: jnp.ndarray,
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
) -> jnp.ndarray:
    """Analytical damped Gauss-Newton refinement (4 iters) supporting single (3,3) or batched (N,3,3) poses."""
    dtype = X_init.dtype
    eye3_eps = 1e-6 * jnp.eye(3, dtype=dtype)
    batched = R1.ndim == 3
    r1_0, r1_1, r1_2 = (R1[:, 0, :], R1[:, 1, :], R1[:, 2, :]) if batched else (R1[0][None, :], R1[1][None, :], R1[2][None, :])
    r2_0, r2_1, r2_2 = (R2[:, 0, :], R2[:, 1, :], R2[:, 2, :]) if batched else (R2[0][None, :], R2[1][None, :], R2[2][None, :])

    def _cam_pts(X):
        if batched:
            c1 = jnp.sum(R1 * X[:, None, :], axis=-1) + t1
            c2 = jnp.sum(R2 * X[:, None, :], axis=-1) + t2
            return c1, c2
        x0, x1, x2 = X[:, 0], X[:, 1], X[:, 2]
        c1 = jnp.stack(
            [
                x0 * R1[0, 0] + x1 * R1[0, 1] + x2 * R1[0, 2] + t1[0],
                x0 * R1[1, 0] + x1 * R1[1, 1] + x2 * R1[1, 2] + t1[1],
                x0 * R1[2, 0] + x1 * R1[2, 1] + x2 * R1[2, 2] + t1[2],
            ],
            axis=-1,
        )
        c2 = jnp.stack(
            [
                x0 * R2[0, 0] + x1 * R2[0, 1] + x2 * R2[0, 2] + t2[0],
                x0 * R2[1, 0] + x1 * R2[1, 1] + x2 * R2[1, 2] + t2[1],
                x0 * R2[2, 0] + x1 * R2[2, 1] + x2 * R2[2, 2] + t2[2],
            ],
            axis=-1,
        )
        return c1, c2

    def _eval_res_and_jac(X):
        c1, c2 = _cam_pts(X)
        iz1 = 1.0 / jnp.where(jnp.abs(c1[:, 2]) > 1e-9, c1[:, 2], 1e-9)
        iz2 = 1.0 / jnp.where(jnp.abs(c2[:, 2]) > 1e-9, c2[:, 2], 1e-9)
        p1x, p1y = c1[:, 0] * iz1, c1[:, 1] * iz1
        p2x, p2y = c2[:, 0] * iz2, c2[:, 1] * iz2
        r = jnp.stack([p1x - uv1[:, 0], p1y - uv1[:, 1], p2x - uv2[:, 0], p2y - uv2[:, 1]], axis=-1)
        # Analytical Jacobian d(proj)/dX = (1/z) * (R_row - proj * R_2)
        j0 = (r1_0 - p1x[:, None] * r1_2) * iz1[:, None]
        j1 = (r1_1 - p1y[:, None] * r1_2) * iz1[:, None]
        j2 = (r2_0 - p2x[:, None] * r2_2) * iz2[:, None]
        j3 = (r2_1 - p2y[:, None] * r2_2) * iz2[:, None]
        J = jnp.stack([j0, j1, j2, j3], axis=1)
        r = jnp.clip(jnp.where(jnp.isfinite(r), r, jnp.asarray(0.0, dtype=dtype)), -1e6, 1e6)
        J = jnp.clip(jnp.where(jnp.isfinite(J), J, jnp.asarray(0.0, dtype=dtype)), -1e6, 1e6)
        return r, J

    def _eval_cost_and_cheiral(X):
        c1, c2 = _cam_pts(X)
        cheiral = (c1[:, 2] > 1e-4) & (c2[:, 2] > 1e-4)
        z1 = jnp.where(jnp.abs(c1[:, 2]) > 1e-9, c1[:, 2], 1e-9)
        z2 = jnp.where(jnp.abs(c2[:, 2]) > 1e-9, c2[:, 2], 1e-9)
        e1x, e1y = c1[:, 0] / z1 - uv1[:, 0], c1[:, 1] / z1 - uv1[:, 1]
        e2x, e2y = c2[:, 0] / z2 - uv2[:, 0], c2[:, 1] / z2 - uv2[:, 1]
        return e1x * e1x + e1y * e1y + e2x * e2x + e2y * e2y, cheiral

    def step(_i, X):
        x_fin = jnp.all(jnp.isfinite(X), axis=-1)
        X_safe = jnp.where(x_fin[:, None], X, jnp.asarray(0.0, dtype=dtype))
        r, J = _eval_res_and_jac(X_safe)
        # Explicit fused reductions avoid batched 3x4@4x3 FP64 cuBLAS volta_dgemm_64x64_nt launches.
        H = jnp.sum(J[:, :, :, None] * J[:, :, None, :], axis=1) + eye3_eps[None, :, :]
        g = jnp.sum(J * r[:, :, None], axis=1)
        dx = -jnp.sum(_inv_sym_3x3(H) * g[:, None, :], axis=-1)
        dx_ok = x_fin & jnp.all(jnp.isfinite(dx), axis=-1)
        X_new = X_safe + jnp.where(dx_ok[:, None], dx, jnp.asarray(0.0, dtype=dtype))
        c_old = jnp.sum(r * r, axis=-1)
        c_new, cheiral_new = _eval_cost_and_cheiral(X_new)
        accept = (
            dx_ok
            & cheiral_new
            & jnp.isfinite(c_new)
            & (c_new < c_old)
            & jnp.all(jnp.isfinite(X_new), axis=-1)
        )
        return jnp.where(accept[:, None], X_new, X)

    return jax.lax.fori_loop(0, 4, step, X_init)


def _filter_triangulated_two_view(
    pts3d: jnp.ndarray,
    cam1_pts: jnp.ndarray,
    cam2_pts: jnp.ndarray,
    cam1_unified: jnp.ndarray,
    cam2_unified: jnp.ndarray,
    pts1_px: jnp.ndarray,
    pts2_px: jnp.ndarray,
    C1: jnp.ndarray,
    C2: jnp.ndarray,
    max_reproj_error: float,
    min_tri_angle_deg: float,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cheirality, reprojection, parallax-angle, and depth-bound filter for triangulated 3D points."""
    from pallax.geometry.se3 import safe_norm

    cheiral = (cam1_pts[:, 2] > 1e-4) & (cam2_pts[:, 2] > 1e-4)
    proj1 = project_cam_points(cam1_pts, cam1_unified)
    proj2 = project_cam_points(cam2_pts, cam2_unified)
    err1 = safe_norm(proj1 - pts1_px, axis=-1)
    err2 = safe_norm(proj2 - pts2_px, axis=-1)
    reproj_ok = (err1 <= max_reproj_error) & (err2 <= max_reproj_error)

    tri_deg = jnp.degrees(triangulation_angle_rad(pts3d, C1, C2))
    angle_ok = tri_deg >= min_tri_angle_deg
    finite = jnp.all(jnp.isfinite(pts3d), axis=-1)
    baseline = jnp.maximum(safe_norm(C2 - C1, axis=-1), 1e-6)
    dist1 = safe_norm(pts3d - C1, axis=-1)
    dist2 = safe_norm(pts3d - C2, axis=-1)
    depth_bounded = (dist1 < 500.0 * baseline) & (dist2 < 500.0 * baseline)

    valid = finite & cheiral & reproj_ok & angle_ok & depth_bounded
    return pts3d, valid, 0.5 * (err1 + err2), tri_deg


@pallax_jit
def refine_two_view_points(
    X_init: jnp.ndarray,
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
) -> jnp.ndarray:
    """Vectorized analytical damped Gauss-Newton refinement (4 iterations) with closed-form 3x3 solve."""
    return _refine_two_view_gn(X_init, R1, t1, R2, t2, uv1, uv2)


@pallax_jit
def triangulate_and_filter_two_view(
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    cam1_unified: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
    cam2_unified: jnp.ndarray,
    pts1_px: jnp.ndarray,
    pts2_px: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Triangulate, refine, and geometrically filter two-view correspondences on GPU."""
    pts3d_lin = triangulate_two_view_dlt(R1, t1, R2, t2, uv1, uv2)
    pts3d = _refine_two_view_gn(pts3d_lin, R1, t1, R2, t2, uv1, uv2)
    return _filter_triangulated_two_view(
        pts3d,
        se3_transform(R1, t1, pts3d),
        se3_transform(R2, t2, pts3d),
        cam1_unified,
        cam2_unified,
        pts1_px,
        pts2_px,
        camera_center(R1, t1),
        camera_center(R2, t2),
        max_reproj_error,
        min_tri_angle_deg,
    )


@pallax_jit(static_argnames=("is_brown_conrady",))
def _triangulate_and_filter_from_px_gpu(
    R1: jnp.ndarray,
    t1: jnp.ndarray,
    cam1_unified: jnp.ndarray,
    R2: jnp.ndarray,
    t2: jnp.ndarray,
    cam2_unified: jnp.ndarray,
    pts1_px: jnp.ndarray,
    pts2_px: jnp.ndarray,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
    is_brown_conrady: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-kernel unprojection + DLT + GN refinement + geometric filtering."""
    if is_brown_conrady:
        uv1 = unproject_pixels_brown_conrady(pts1_px, cam1_unified)
        uv2 = unproject_pixels_brown_conrady(pts2_px, cam2_unified)
    else:
        uv1 = unproject_pixels(pts1_px, cam1_unified)
        uv2 = unproject_pixels(pts2_px, cam2_unified)
    return triangulate_and_filter_two_view(
        R1, t1, cam1_unified, R2, t2, cam2_unified, pts1_px, pts2_px, uv1, uv2,
        max_reproj_error=max_reproj_error, min_tri_angle_deg=min_tri_angle_deg,
    )


def triangulate_and_filter_two_view_bucketed(
    R1: np.ndarray,
    t1: np.ndarray,
    cam1_unified: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
    cam2_unified: np.ndarray,
    pts1_px: np.ndarray,
    pts2_px: np.ndarray,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bucket-padded GPU wrapper around ``triangulate_and_filter_two_view`` (zero XLA churn)."""
    from pallax.kernels.runtime import is_gpu_backend

    N = pts1_px.shape[0]
    if N == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    on_gpu = is_gpu_backend()
    B = coarse_bucket_size(N, min_bucket=2048, factor=4) if on_gpu else bucket_size(N, min_bucket=512)
    p1_pad = pad_array(pts1_px.astype(np_dtype), B, fill_value=0.0)
    p2_pad = pad_array(pts2_px.astype(np_dtype), B, fill_value=0.0)
    is_bc = bool(
        int(round(float(cam1_unified[FAMILY_SLOT]))) == 0
        and int(round(float(cam2_unified[FAMILY_SLOT]))) == 0
    )
    pts3d, valid, err, ang = jax.device_get(
        _triangulate_and_filter_from_px_gpu(
            np.asarray(R1, dtype=np_dtype),
            np.asarray(t1, dtype=np_dtype),
            np.asarray(cam1_unified, dtype=np_dtype),
            np.asarray(R2, dtype=np_dtype),
            np.asarray(t2, dtype=np_dtype),
            np.asarray(cam2_unified, dtype=np_dtype),
            p1_pad,
            p2_pad,
            max_reproj_error=float(max_reproj_error),
            min_tri_angle_deg=float(min_tri_angle_deg),
            is_brown_conrady=is_bc,
        )
    )
    return (
        np.asarray(pts3d, dtype=np.float64)[:N],
        np.asarray(valid, dtype=bool)[:N],
        np.asarray(err, dtype=np.float64)[:N],
        np.asarray(ang, dtype=np.float64)[:N],
    )


@pallax_jit(static_argnames=("is_brown_conrady",))
def _triangulate_and_filter_multi_pair_gpu(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_u: jnp.ndarray,
    img1_idx: jnp.ndarray,
    img2_idx: jnp.ndarray,
    pts1_px: jnp.ndarray,
    pts2_px: jnp.ndarray,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
    is_brown_conrady: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-kernel batched multi-pair unprojection + DLT + 4-iter GN + geometric filtering."""
    R1 = Rs[img1_idx]
    t1 = ts[img1_idx]
    cu1 = cam_u[img1_idx]
    R2 = Rs[img2_idx]
    t2 = ts[img2_idx]
    cu2 = cam_u[img2_idx]

    if is_brown_conrady:
        uv1 = unproject_pixels_brown_conrady(pts1_px, cu1)
        uv2 = unproject_pixels_brown_conrady(pts2_px, cu2)
    else:
        uv1 = unproject_pixels(pts1_px, cu1)
        uv2 = unproject_pixels(pts2_px, cu2)

    pts3d_lin = triangulate_two_view_dlt(R1, t1, R2, t2, uv1, uv2)
    pts3d = _refine_two_view_gn(pts3d_lin, R1, t1, R2, t2, uv1, uv2)
    return _filter_triangulated_two_view(
        pts3d,
        se3_transform(R1, t1, pts3d),
        se3_transform(R2, t2, pts3d),
        cu1,
        cu2,
        pts1_px,
        pts2_px,
        camera_center(R1, t1),
        camera_center(R2, t2),
        max_reproj_error,
        min_tri_angle_deg,
    )


def triangulate_and_filter_multi_pair_bucketed(
    Rs: np.ndarray,
    ts: np.ndarray,
    cam_u: np.ndarray,
    img1_idx: np.ndarray,
    img2_idx: np.ndarray,
    pts1_px: np.ndarray,
    pts2_px: np.ndarray,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bucket-padded GPU wrapper triangulating correspondences across many camera pairs in ONE launch."""
    from pallax.kernels.runtime import is_gpu_backend

    N = pts1_px.shape[0]
    if N == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=bool),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    on_gpu = is_gpu_backend()

    V = Rs.shape[0]
    V_b = coarse_bucket_size(V, min_bucket=16, factor=4)
    B = coarse_bucket_size(N, min_bucket=2048, factor=4) if on_gpu else bucket_size(N, min_bucket=512)

    from pallax.kernels.buckets import pad_camera_pose_tables

    Rs_pad, ts_pad, cu_pad = pad_camera_pose_tables(Rs, ts, cam_u, V_b, np_dtype)

    i1_pad = pad_array(img1_idx.astype(np.int32), B, fill_value=0)
    i2_pad = pad_array(img2_idx.astype(np.int32), B, fill_value=0)
    p1_pad = pad_array(pts1_px.astype(np_dtype), B, fill_value=0.0)
    p2_pad = pad_array(pts2_px.astype(np_dtype), B, fill_value=0.0)
    is_bc = bool(np.all(np.round(cam_u[:, FAMILY_SLOT]).astype(np.int32) == 0))

    pts3d, valid, err, ang = jax.device_get(
        _triangulate_and_filter_multi_pair_gpu(
            Rs_pad,
            ts_pad,
            cu_pad,
            i1_pad,
            i2_pad,
            p1_pad,
            p2_pad,
            max_reproj_error=float(max_reproj_error),
            min_tri_angle_deg=float(min_tri_angle_deg),
            is_brown_conrady=is_bc,
        )
    )
    return (
        np.asarray(pts3d, dtype=np.float64)[:N],
        np.asarray(valid, dtype=bool)[:N],
        np.asarray(err, dtype=np.float64)[:N],
        np.asarray(ang, dtype=np.float64)[:N],
    )

"""Pure JAX-CUDA Absolute Pose Estimation: Bucketed Lambda-Twist P3P RANSAC + LM Refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import PnPConfig
from pallax.kernels.compilation import pallax_jit
from pallax.geometry.camera import (
    FAMILY_SLOT,
    Camera,
    analytical_brown_conrady_jac,
    project_cam_points,
    project_cam_points_brown_conrady,
    unproject_pixels_brown_conrady,
    unproject_pixels_homogeneous,
)
from pallax.geometry.se3 import (
    cubic_det_coeffs as _cubic_det_coeffs,
    rodrigues_to_rotmat,
    safe_norm,
    se3_transform,
    skew,
    solve_cubic_real_root as _solve_cubic_real_root,
    solve_spd_small,
)
from pallax.kernels.buckets import (
    bucket_size,
    coarse_bucket_size,
    pad_array,
    pad_with_mask,
    sample_distinct_indices_from_key,
)
from pallax.kernels.mosaic import mosaic_pnp_msac_scores
from pallax.kernels.runtime import is_gpu_backend
from pallax.types import PnPLMState


@dataclass
class PnPResult:
    """Result of GPU absolute pose estimation."""

    R: np.ndarray  # (3, 3) world-to-camera rotation
    t: np.ndarray  # (3,) world-to-camera translation
    inlier_mask: np.ndarray  # (N,) bool mask
    num_inliers: int
    mean_reproj_error: float


def _kabsch_3pts(X_world: jnp.ndarray, P_cam: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact rigid alignment ``P_cam = R @ X_world + t`` for 3 non-collinear points."""
    mu_x = jnp.mean(X_world, axis=0)
    mu_p = jnp.mean(P_cam, axis=0)
    Xc = X_world - mu_x
    Pc = P_cam - mu_p
    H = Xc.T @ Pc
    H_ok = jnp.all(jnp.isfinite(H))
    H_safe = jnp.where(H_ok, H, jnp.eye(3, dtype=X_world.dtype))
    U, _, Vt = jnp.linalg.svd(H_safe)
    V = Vt.T
    d = jnp.sign(jnp.linalg.det(V @ U.T))
    D = jnp.diag(jnp.array([1.0, 1.0, jnp.where(d < 0, -1.0, 1.0)], dtype=X_world.dtype))
    R = V @ D @ U.T
    t = mu_p - R @ mu_x
    return R, t


@pallax_jit
def p3p_lambda_twist(
    bearings: jnp.ndarray,
    pts3d: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Closed-form Lambda-Twist P3P solver returning up to 4 candidate (R, t) poses."""
    dtype = pts3d.dtype
    z = jnp.zeros((), dtype=dtype)
    o = jnp.ones((), dtype=dtype)
    y1, y2, y3 = bearings[0], bearings[1], bearings[2]
    b12 = jnp.dot(y1, y2)
    b13 = jnp.dot(y1, y3)
    b23 = jnp.dot(y2, y3)

    # Center and unit-scale 3D points so cubic/eigensystem stay O(1) across millimeter..UTM scenes
    center = jnp.mean(pts3d, axis=0)
    pts_c = pts3d - center[None, :]
    d12 = jnp.sum((pts_c[0] - pts_c[1]) ** 2)
    d13 = jnp.sum((pts_c[0] - pts_c[2]) ** 2)
    d23 = jnp.sum((pts_c[1] - pts_c[2]) ** 2)
    sum_sq = d12 + d13 + d23
    scale_eps = jnp.asarray(1e-24 if dtype == jnp.float64 else 1e-18, dtype=dtype)
    scale_ok = jnp.isfinite(sum_sq) & (sum_sq > scale_eps)
    scale = jnp.sqrt(jnp.where(scale_ok, sum_sq, o))
    inv_scale = o / scale
    pts_n = pts_c * inv_scale
    inv_sq = inv_scale * inv_scale
    a12 = d12 * inv_sq
    a13 = d13 * inv_sq
    a23 = d23 * inv_sq

    M12 = jnp.array([[o, -b12, z], [-b12, o, z], [z, z, z]], dtype=dtype)
    M13 = jnp.array([[o, z, -b13], [z, z, z], [-b13, z, o]], dtype=dtype)
    M23 = jnp.array([[z, z, z], [z, o, -b23], [z, -b23, o]], dtype=dtype)

    D1 = M12 * a23 - M23 * a12
    D2 = M13 * a23 - M23 * a13

    c3, c2, c1, c0 = _cubic_det_coeffs(D1, D2)
    gamma = _solve_cubic_real_root(c3, c2, c1, c0)

    D0 = D1 + gamma * D2
    D0 = 0.5 * (D0 + D0.T)
    D0_ok = scale_ok & jnp.all(jnp.isfinite(D0))
    D0_safe = jnp.where(D0_ok, D0, jnp.eye(3, dtype=dtype))
    eigvals, eigvecs = jnp.linalg.eigh(D0_safe)

    abs_e = jnp.abs(eigvals)
    zero_idx = jnp.argmin(abs_e)
    idx_a = jnp.where(zero_idx == 0, 1, 0)
    idx_b = jnp.where(zero_idx == 2, 1, 2)

    la = eigvals[idx_a]
    lb = eigvals[idx_b]
    ea = eigvecs[:, idx_a]
    eb = eigvecs[:, idx_b]
    e0 = eigvecs[:, zero_idx]

    ratio = -lb / jnp.where(jnp.abs(la) > 1e-14, la, 1e-14)
    has_real_tau = D0_ok & (ratio >= 0.0)
    ratio_pos = ratio > z
    tau = jnp.where(ratio_pos, jnp.sqrt(jnp.where(ratio_pos, ratio, o)), z)

    D_check = jnp.where(
        jnp.abs(gamma) * safe_norm(D2, axis=(-2, -1)) <= safe_norm(D1, axis=(-2, -1)),
        D2,
        D1,
    )

    def solve_for_sign_and_branch(sign_tau: jnp.ndarray, sign_quad: jnp.ndarray):
        w0 = eb + sign_tau * tau * ea
        w1 = e0

        qa = w0 @ D_check @ w0
        qb = 2.0 * (w0 @ D_check @ w1)
        qc = w1 @ D_check @ w1

        disc = qb * qb - 4.0 * qa * qc
        disc_pos = disc > z
        sqrt_disc = jnp.where(disc_pos, jnp.sqrt(jnp.where(disc_pos, disc, o)), z)

        use_quad = jnp.abs(qa) > 1e-12
        has_linear = jnp.abs(qb) > 1e-12
        alpha_q = (-qb + sign_quad * sqrt_disc) / jnp.where(use_quad, 2.0 * qa, 1.0)
        alpha_l = -qc / jnp.where(has_linear, qb, 1.0)

        # When |qa| <= 1e-12, homogeneous beta*(qb*alpha + qc*beta)=0 has roots
        # (alpha=1, beta=0) -> w0 and (alpha=-qc/qb, beta=1) -> alpha_l*w0 + w1.
        use_homog_w0 = (~use_quad) & (sign_quad > 0.0)
        lam_lin = jnp.where(use_homog_w0, w0, alpha_l * w0 + w1)
        lam_raw = jnp.where(use_quad, alpha_q * w0 + w1, lam_lin)
        ok_disc = jnp.where(
            use_quad,
            has_real_tau & (disc >= -1e-10),
            has_real_tau & (use_homog_w0 | has_linear),
        )
        lam_raw = jnp.where(lam_raw[0] < 0.0, -lam_raw, lam_raw)
        all_pos = jnp.all(lam_raw > 1e-9)

        q12 = lam_raw @ M12 @ lam_raw
        q13 = lam_raw @ M13 @ lam_raw
        q23 = lam_raw @ M23 @ lam_raw
        scale_sq = (a12 + a13 + a23) / jnp.maximum(q12 + q13 + q23, 1e-14)
        ss_pos = scale_sq > z
        lam = lam_raw * jnp.where(ss_pos, jnp.sqrt(jnp.where(ss_pos, scale_sq, o)), z)

        def polish_step(_i, l_cur):
            l1, l2, l3 = l_cur[0], l_cur[1], l_cur[2]
            r0 = l1 * l1 + l2 * l2 - 2.0 * b12 * l1 * l2 - a12
            r1 = l1 * l1 + l3 * l3 - 2.0 * b13 * l1 * l3 - a13
            r2 = l2 * l2 + l3 * l3 - 2.0 * b23 * l2 * l3 - a23
            # Exact closed-form cofactor inverse of J = 2 * [[j00, j01, 0], [j10, 0, j12], [0, j21, j22]]
            j00 = l1 - b12 * l2
            j01 = l2 - b12 * l1
            j10 = l1 - b13 * l3
            j12 = l3 - b13 * l1
            j21 = l2 - b23 * l3
            j22 = l3 - b23 * l2
            det_m = -j00 * j12 * j21 - j01 * j10 * j22
            j_ok = jnp.isfinite(det_m) & (jnp.abs(det_m) > 1.25e-13)
            inv_2det = jnp.where(j_ok, jnp.asarray(0.5, dtype=dtype) / jnp.where(j_ok, det_m, o), z)
            dl0 = inv_2det * (-j12 * j21 * r0 - j01 * j22 * r1 + j01 * j12 * r2)
            dl1 = inv_2det * (-j10 * j22 * r0 + j00 * j22 * r1 - j00 * j12 * r2)
            dl2 = inv_2det * (j10 * j21 * r0 - j00 * j21 * r1 - j01 * j10 * r2)
            l_next = l_cur - jnp.stack([dl0, dl1, dl2], axis=0)
            return jnp.where(jnp.all(jnp.isfinite(l_next)) & jnp.all(l_next > 1e-9), l_next, l_cur)

        lam = jax.lax.fori_loop(0, 3, polish_step, lam)

        l1, l2, l3 = lam[0], lam[1], lam[2]
        res_err = (
            jnp.abs(l1 * l1 + l2 * l2 - 2.0 * b12 * l1 * l2 - a12)
            + jnp.abs(l1 * l1 + l3 * l3 - 2.0 * b13 * l1 * l3 - a13)
            + jnp.abs(l2 * l2 + l3 * l3 - 2.0 * b23 * l2 * l3 - a23)
        ) / jnp.maximum(a12 + a13 + a23, 1e-9)

        P_cam_n = lam[:, None] * bearings
        R, t_n = _kabsch_3pts(pts_n, P_cam_n)
        t = scale * t_n - R @ center
        ok = ok_disc & all_pos & (res_err < 1e-2) & jnp.all(jnp.isfinite(R)) & jnp.all(jnp.isfinite(t))
        return R, t, ok

    signs_tau = jnp.array([1.0, 1.0, -1.0, -1.0], dtype=dtype)
    signs_q = jnp.array([1.0, -1.0, 1.0, -1.0], dtype=dtype)
    Rs, ts, valids = jax.vmap(solve_for_sign_and_branch)(signs_tau, signs_q)
    return Rs, ts, valids


@pallax_jit(static_argnames=("is_brown_conrady",))
def _prepare_pnp_bearings_gpu(
    p2: jnp.ndarray, cam_u: jnp.ndarray, is_brown_conrady: bool = False
) -> jnp.ndarray:
    if is_brown_conrady:
        uv = unproject_pixels_brown_conrady(p2, cam_u)
        bearings = jnp.concatenate([uv, jnp.ones_like(uv[..., :1])], axis=-1)
    else:
        bearings = unproject_pixels_homogeneous(p2, cam_u)
    from pallax.geometry.se3 import safe_normalize

    return safe_normalize(bearings, axis=-1, eps=1e-12)


@pallax_jit(static_argnames=("is_brown_conrady",))
def _ransac_p3p_gpu(
    pts2d_px: jnp.ndarray,
    bearings: jnp.ndarray,
    pts3d: jnp.ndarray,
    valid_mask: jnp.ndarray,
    triplets: jnp.ndarray,
    cam_unified: jnp.ndarray,
    thresh_px: jnp.ndarray,
    is_brown_conrady: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fully vectorized bucketed GPU P3P MSAC-RANSAC evaluating ``4 * I`` poses via Mosaic GPU."""
    thresh_sq = thresh_px * thresh_px
    Rs_all, ts_all, valids_all = jax.vmap(
        lambda idx: p3p_lambda_twist(bearings[idx], pts3d[idx])
    )(triplets)
    Rs_flat = Rs_all.reshape(-1, 3, 3)
    ts_flat = ts_all.reshape(-1, 3)
    valids_flat = valids_all.reshape(-1)

    costs_flat = mosaic_pnp_msac_scores(
        Rs_flat,
        ts_flat,
        valids_flat,
        pts3d,
        pts2d_px,
        valid_mask,
        cam_unified,
        thresh_sq,
        is_brown_conrady=is_brown_conrady,
    )
    best_idx = jnp.argmin(costs_flat)
    best_R = Rs_flat[best_idx]
    best_t = ts_flat[best_idx]
    best_cost = costs_flat[best_idx]
    best_valid = valids_flat[best_idx]

    pts_cam = se3_transform(best_R, best_t, pts3d)
    proj = (
        project_cam_points_brown_conrady(pts_cam, cam_unified)
        if is_brown_conrady
        else project_cam_points(pts_cam, cam_unified)
    )
    err_sq = jnp.sum((proj - pts2d_px) ** 2, axis=-1)
    inliers = (
        best_valid
        & valid_mask
        & (pts_cam[:, 2] > 1e-4)
        & jnp.isfinite(err_sq)
        & (err_sq < thresh_sq)
    )
    return best_R, best_t, inliers, best_cost, jnp.sum(inliers, dtype=jnp.int32)


@pallax_jit(static_argnames=("is_brown_conrady",))
def refine_pnp_lm(
    R_init: jnp.ndarray,
    t_init: jnp.ndarray,
    pts2d_px: jnp.ndarray,
    pts3d: jnp.ndarray,
    cam_unified: jnp.ndarray,
    inlier_mask: jnp.ndarray,
    huber_delta: jnp.ndarray,
    is_brown_conrady: bool = False,
    num_iters: jnp.ndarray | int = 12,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """6-DoF Huber-weighted Levenberg-Marquardt PnP refinement in JAX.

    Uses closed-form analytical Brown-Conrady Jacobians + FP32 normal equations
    when ``is_brown_conrady=True`` (eliminates ``jax.jacfwd`` compile & runtime overhead).
    """
    dtype = R_init.dtype
    sdtype = jnp.float32
    mask_f = inlier_mask.astype(dtype)
    u_b = jnp.broadcast_to(cam_unified[None, :], (pts3d.shape[0], cam_unified.shape[0]))
    u_b_s = u_b.astype(sdtype)

    def residuals(R, t):
        pts_cam = se3_transform(R, t, pts3d)
        z_ok = (pts_cam[:, 2] > 1e-4) & inlier_mask
        xc_safe = jnp.where(z_ok[:, None], pts_cam, jnp.array([[0.0, 0.0, 1.0]], dtype=dtype))
        proj = (
            project_cam_points_brown_conrady(xc_safe, u_b)
            if is_brown_conrady
            else project_cam_points(xc_safe, cam_unified)
        )
        raw_r = proj - pts2d_px
        raw_r = jnp.where(jnp.isfinite(raw_r), raw_r, jnp.asarray(1e3, dtype=dtype))
        r_penalized = jnp.where(z_ok[:, None], raw_r, jnp.asarray(1e3, dtype=dtype))
        return r_penalized * mask_f[:, None]

    def huber_cost(res):
        r_norm = jnp.sqrt(jnp.sum(res * res, axis=-1) + 1e-12)
        return jnp.sum(
            jnp.where(
                r_norm <= huber_delta,
                0.5 * r_norm * r_norm,
                huber_delta * (r_norm - 0.5 * huber_delta),
            )
            * mask_f
        )

    def lm_step(_i, state: PnPLMState) -> PnPLMState:
        R, t, lam = state.R, state.t, state.lam
        if is_brown_conrady:
            pts_cam = se3_transform(R, t, pts3d)
            z_ok = (pts_cam[:, 2] > 1e-4) & inlier_mask
            z_ok_f = z_ok.astype(dtype)
            xc_safe = jnp.where(z_ok[:, None], pts_cam, jnp.array([[0.0, 0.0, 1.0]], dtype=dtype))
            raw_r = project_cam_points_brown_conrady(xc_safe, u_b) - pts2d_px
            raw_r = jnp.where(jnp.isfinite(raw_r), raw_r, jnp.asarray(1e3, dtype=dtype))
            r2d = jnp.where(z_ok[:, None], raw_r, jnp.asarray(1e3, dtype=dtype)) * mask_f[:, None]
            r_norm = jnp.sqrt(jnp.sum(r2d * r2d, axis=-1) + 1e-12)
            w = jnp.where(r_norm <= huber_delta, 1.0, huber_delta / r_norm) * z_ok_f

            xc_s = xc_safe.astype(sdtype)
            J_xc, _ = analytical_brown_conrady_jac(xc_s, u_b_s, False)
            J_rot = jnp.einsum("nri,nij->nrj", J_xc, -skew(xc_s))
            J_pose = jnp.concatenate([J_rot, J_xc], axis=-1) * z_ok.astype(sdtype)[:, None, None]
            J_pose = jnp.clip(jnp.where(jnp.isfinite(J_pose), J_pose, jnp.float32(0.0)), -1e6, 1e6)
            wJ = J_pose * w.astype(sdtype)[:, None, None]
            H = jnp.sum(wJ[:, :, :, None] * J_pose[:, :, None, :], axis=(0, 1)).astype(dtype)
            g = jnp.sum(wJ * jnp.clip(r2d, -1e6, 1e6).astype(sdtype)[:, :, None], axis=(0, 1)).astype(dtype)
        else:
            def local_res(delta):
                dR = rodrigues_to_rotmat(delta[:3])
                return residuals(dR @ R, dR @ t + delta[3:]).reshape(-1)

            r0 = local_res(jnp.zeros(6, dtype=dtype))
            J = jax.jacfwd(local_res)(jnp.zeros(6, dtype=dtype))
            r0 = jnp.clip(jnp.where(jnp.isfinite(r0), r0, jnp.asarray(0.0, dtype=dtype)), -1e6, 1e6)
            J = jnp.clip(jnp.where(jnp.isfinite(J), J, jnp.asarray(0.0, dtype=dtype)), -1e6, 1e6)

            r2d = r0.reshape(-1, 2)
            r_norm = jnp.sqrt(jnp.sum(r2d * r2d, axis=-1) + 1e-12)
            w = jnp.where(r_norm <= huber_delta, 1.0, huber_delta / r_norm) * mask_f
            w_flat = jnp.repeat(w, 2)

            wJ_f = J * w_flat[:, None]
            H = jnp.sum(wJ_f[:, :, None] * J[:, None, :], axis=0)
            g = jnp.sum(wJ_f * r0[:, None], axis=0)

        H_ok = jnp.all(jnp.isfinite(H)) & jnp.all(jnp.isfinite(g))
        H_safe = jnp.where(H_ok, H, jnp.eye(6, dtype=dtype))
        g_safe = jnp.where(H_ok, g, jnp.zeros(6, dtype=dtype))
        diag = jnp.maximum(jnp.diag(H_safe), 1e-6)
        delta = -solve_spd_small(H_safe + lam * jnp.diag(diag), g_safe)
        delta_ok = H_ok & jnp.all(jnp.isfinite(delta))
        delta_safe = jnp.where(delta_ok, delta, jnp.zeros_like(delta))

        dR = rodrigues_to_rotmat(delta_safe[:3])
        R_try = dR @ R
        t_try = dR @ t + delta_safe[3:]

        c0 = huber_cost(r2d)
        c1 = huber_cost(residuals(R_try, t_try))
        accept = delta_ok & jnp.isfinite(c1) & (c1 < c0)

        return PnPLMState(
            R=jnp.where(accept, R_try, R),
            t=jnp.where(accept, t_try, t),
            lam=jnp.where(accept, jnp.maximum(lam * 0.3, 1e-7), jnp.minimum(lam * 5.0, 1e6)),
        )

    n_iters = jnp.maximum(jnp.asarray(num_iters, dtype=jnp.int32), jnp.int32(0))
    init_state = PnPLMState(R=R_init, t=t_init, lam=jnp.asarray(1e-3, dtype=dtype))
    final_state = jax.lax.fori_loop(jnp.int32(0), n_iters, lm_step, init_state)
    return final_state.R, final_state.t


@pallax_jit(static_argnames=("is_brown_conrady",))
def _refine_pnp_two_pass_gpu(
    R_init: jnp.ndarray,
    t_init: jnp.ndarray,
    pts2d_px: jnp.ndarray,
    pts3d: jnp.ndarray,
    cam_unified: jnp.ndarray,
    valid_mask: jnp.ndarray,
    inlier_mask: jnp.ndarray,
    huber_delta: jnp.ndarray,
    max_reproj_err: jnp.ndarray,
    is_brown_conrady: bool = False,
    refine_iters: jnp.ndarray | int = 12,
):
    """Fused two-pass FP64 Huber-LM PnP polish + inlier mask update (1 GPU launch)."""
    R1, t1 = refine_pnp_lm(
        R_init, t_init, pts2d_px, pts3d, cam_unified, inlier_mask, huber_delta,
        is_brown_conrady=is_brown_conrady,
        num_iters=refine_iters,
    )
    pc1 = se3_transform(R1, t1, pts3d)
    proj1 = project_cam_points_brown_conrady(pc1, cam_unified) if is_brown_conrady else project_cam_points(pc1, cam_unified)
    err1 = safe_norm(proj1 - pts2d_px, axis=-1)
    in1 = valid_mask & (pc1[:, 2] > 1e-4) & jnp.isfinite(err1) & (err1 < max_reproj_err)

    R2, t2 = refine_pnp_lm(
        R1, t1, pts2d_px, pts3d, cam_unified, in1, huber_delta,
        is_brown_conrady=is_brown_conrady,
        num_iters=refine_iters,
    )
    pc2 = se3_transform(R2, t2, pts3d)
    proj2 = project_cam_points_brown_conrady(pc2, cam_unified) if is_brown_conrady else project_cam_points(pc2, cam_unified)
    err2 = safe_norm(proj2 - pts2d_px, axis=-1)
    in2 = valid_mask & (pc2[:, 2] > 1e-4) & jnp.isfinite(err2) & (err2 < max_reproj_err)
    return R2, t2, in2, err2, jnp.sum(in2, dtype=jnp.int32)


@pallax_jit(static_argnames=("round_iters", "is_brown_conrady"))
def _pnp_adaptive_and_refine_gpu(
    p2: jnp.ndarray,
    p3: jnp.ndarray,
    valid_mask: jnp.ndarray,
    finite_idx_pad: jnp.ndarray,
    cam_u: jnp.ndarray,
    thresh_32: jnp.ndarray,
    huber_delta: jnp.ndarray,
    max_reproj_err: jnp.ndarray,
    n_finite: jnp.ndarray,
    min_inliers: jnp.ndarray,
    max_it: jnp.ndarray,
    seed: jnp.ndarray,
    round_iters: int = 256,
    is_brown_conrady: bool = False,
    refine_iters: jnp.ndarray | int = 12,
):
    """Single-launch fused on-device adaptive P3P-RANSAC + conditional FP64 two-pass LM."""
    dtype = p2.dtype
    bearings = _prepare_pnp_bearings_gpu(p2, cam_u, is_brown_conrady=is_brown_conrady)
    p2_32 = p2.astype(jnp.float32)
    b_32 = bearings.astype(jnp.float32)
    p3_32 = p3.astype(jnp.float32)
    cam_32 = cam_u.astype(jnp.float32)

    init_R = jnp.eye(3, dtype=jnp.float32)
    init_t = jnp.zeros((3,), dtype=jnp.float32)
    init_in = jnp.zeros((p2.shape[0],), dtype=bool)
    init_cost = jnp.float32(jnp.inf)
    init_nin = jnp.int32(0)
    init_done = jnp.int32(0)
    init_key = jax.random.key(seed)
    n_fin_f = jnp.maximum(n_finite.astype(jnp.float32), jnp.float32(1.0))

    def _adaptive_needed(n_in_i: jnp.ndarray) -> jnp.ndarray:
        w_est = jnp.clip(n_in_i.astype(jnp.float32) / n_fin_f, jnp.float32(1e-3), jnp.float32(0.999))
        p3_all = w_est * w_est * w_est
        return jnp.where(
            p3_all >= jnp.float32(1.0 - 1e-6),
            jnp.int32(1),
            jnp.ceil(jnp.float32(-9.21034) / jnp.log1p(-jnp.minimum(p3_all, jnp.float32(0.9999)))).astype(
                jnp.int32
            ),
        )

    def _cond(state):
        _R, _t, _inl, _cost, n_in, done, _key = state
        target = jnp.minimum(max_it, jnp.where(n_in >= min_inliers, _adaptive_needed(n_in), max_it))
        return (done == jnp.int32(0)) | (done < target)

    def _body(state):
        R_b, t_b, in_b, cost_b, nin_b, done, key = state
        key, subkey = jax.random.split(key)
        rel_triplets = sample_distinct_indices_from_key(n_finite, 3, round_iters, subkey)
        triplets = finite_idx_pad[rel_triplets]
        R_r, t_r, in_r, cost_r, nin_r = _ransac_p3p_gpu(
            p2_32, b_32, p3_32, valid_mask, triplets, cam_32, thresh_32, is_brown_conrady=is_brown_conrady
        )
        take = cost_r < cost_b
        return (
            jnp.where(take, R_r, R_b),
            jnp.where(take, t_r, t_b),
            jnp.where(take, in_r, in_b),
            jnp.where(take, cost_r, cost_b),
            jnp.where(take, nin_r, nin_b),
            done + jnp.int32(round_iters),
            key,
        )

    R_raw, t_raw, in_best, _cost_best, n_in_best, _done, _key = jax.lax.while_loop(
        _cond,
        _body,
        (init_R, init_t, init_in, init_cost, init_nin, init_done, init_key),
    )

    def _do_refine(_):
        return _refine_pnp_two_pass_gpu(
            R_raw.astype(dtype),
            t_raw.astype(dtype),
            p2,
            p3,
            cam_u,
            valid_mask,
            in_best,
            huber_delta,
            max_reproj_err,
            is_brown_conrady=is_brown_conrady,
            refine_iters=refine_iters,
        )

    def _skip_refine(_):
        return (
            R_raw.astype(dtype),
            t_raw.astype(dtype),
            in_best,
            jnp.zeros((p2.shape[0],), dtype=dtype),
            jnp.int32(0),
        )

    R_ref, t_ref, final_inliers, errs, num_in = jax.lax.cond(
        n_in_best >= min_inliers, _do_refine, _skip_refine, operand=None
    )
    return n_in_best, R_ref, t_ref, final_inliers, errs, num_in


def estimate_absolute_pose(
    pts2d_px: np.ndarray,
    pts3d: np.ndarray,
    camera: Camera,
    config: PnPConfig | None = None,
    seed_offset: int = 0,
) -> PnPResult | None:
    """Estimate camera pose (R, t) from 2D-3D correspondences using single-launch GPU P3P-RANSAC + LM."""
    cfg = config or PnPConfig()
    pts2d_arr = np.asarray(pts2d_px, dtype=np.float64)
    pts3d_arr = np.asarray(pts3d, dtype=np.float64)
    N = pts3d_arr.shape[0]
    min_in = max(4, cfg.min_num_inliers)
    if N < min_in or pts2d_arr.shape[0] != N:
        return None

    # Filter non-finite rows & center 3D coordinates in FP64 before FP32 P3P-RANSAC (UTM-safe)
    finite_rows = np.all(np.isfinite(pts2d_arr[:, :2]), axis=-1) & np.all(
        np.isfinite(pts3d_arr[:, :3]), axis=-1
    )
    finite_idx = np.flatnonzero(finite_rows).astype(np.int32)
    n_finite = int(finite_idx.size)
    if n_finite < min_in:
        return None

    p3_center = np.mean(pts3d_arr[finite_idx, :3], axis=0)
    p2_clean = np.where(finite_rows[:, None], pts2d_arr[:, :2], 0.0)
    p3_centered = np.where(finite_rows[:, None], pts3d_arr[:, :3] - p3_center[None, :], 1.0)

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32

    if is_gpu_backend():
        B = 256 if N <= 256 else coarse_bucket_size(N, min_bucket=2048, factor=4)
    else:
        B = bucket_size(N, min_bucket=256)
    p2_pad, valid_np = pad_with_mask(p2_clean.astype(np_dtype), B, fill_value=0.0)
    valid_np[:N] &= finite_rows
    p3_pad = pad_array(p3_centered.astype(np_dtype), B, fill_value=1.0)
    fin_pad = pad_array(finite_idx, B, fill_value=int(finite_idx[0]))

    cam_u_np = camera.to_unified()
    is_brown_conrady = int(round(float(cam_u_np[FAMILY_SLOT]))) == 0
    max_it = max(1, int(cfg.num_ransac_iters))
    round_it = min(256, max_it)

    # Single batched H2D transfer + single GPU launch + single D2H sync (even for hard high-outlier frames!)
    p2, p3, valid_mask, fin_d, cam_u = jax.device_put(
        (p2_pad, p3_pad, valid_np, fin_pad, cam_u_np.astype(np_dtype))
    )
    n_in_raw_h, R_ref, t_ref, final_inliers, errs, num_in_h = jax.device_get(
        _pnp_adaptive_and_refine_gpu(
            p2,
            p3,
            valid_mask,
            fin_d,
            cam_u,
            np.float32(cfg.max_reproj_error),
            np_dtype(cfg.huber_delta),
            np_dtype(cfg.max_reproj_error),
            np.int32(n_finite),
            np.int32(cfg.min_num_inliers),
            np.int32(max_it),
            np.int32(int(cfg.seed) + int(seed_offset)),
            round_iters=round_it,
            is_brown_conrady=is_brown_conrady,
            refine_iters=np.int32(max(0, int(cfg.refine_iters))),
        )
    )
    if int(n_in_raw_h) < cfg.min_num_inliers:
        return None

    R_raw = np.asarray(R_ref, dtype=np.float64)
    t_raw = np.asarray(t_ref, dtype=np.float64)
    if not (np.all(np.isfinite(R_raw)) and np.all(np.isfinite(t_raw))):
        return None
    U, _, Vt = np.linalg.svd(R_raw)
    R_out = U @ Vt
    if np.linalg.det(R_out) < 0.0:
        U[:, -1] *= -1.0
        R_out = U @ Vt
    t_out = t_raw - R_out @ p3_center
    if (
        int(num_in_h) < cfg.min_num_inliers
        or not (np.all(np.isfinite(R_out)) and np.all(np.isfinite(t_out)))
    ):
        return None

    mask_np = np.asarray(final_inliers, dtype=bool)[:N] & finite_rows
    if int(np.sum(mask_np)) < cfg.min_num_inliers:
        return None
    mean_err = float(np.mean(np.asarray(errs, dtype=np.float64)[:N][mask_np]))
    return PnPResult(
        R=R_out,
        t=t_out,
        inlier_mask=mask_np,
        num_inliers=int(np.sum(mask_np)),
        mean_reproj_error=mean_err,
    )

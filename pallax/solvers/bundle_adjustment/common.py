"""Shared dataclasses, analytical Brown-Conrady Jacobians, PCG/LM primitives & intrinsics mapping."""

from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import (
    FAMILY_FOV,
    FAMILY_SLOT,
    UNIFIED_DIM,
    Camera,
    analytical_brown_conrady_jac as _canonical_analytical_brown_conrady_jac,
    model_param_refine_mask,
    project_cam_points,
    project_cam_points_brown_conrady,
)
from pallax.geometry.se3 import (
    camera_center,
    rodrigues_to_rotmat,
    se3_transform,
    skew,
)
from pallax.geometry.triangulation import _inv_sym_3x3
from pallax.types import BAOuterState, LMInnerState, PCGState


def _with_highest_matmul_precision(fn):
    """Trace a JIT body with ``Precision.HIGHEST`` so Ampere+ GPUs avoid 10-bit TF32 in BA."""

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with jax.default_matmul_precision("highest"):
            return fn(*args, **kwargs)

    _wrapped._pallax_exec_cache_safe = True
    return _wrapped


@dataclass
class BAResult:
    """Outputs and diagnostics from GPU Bundle Adjustment."""

    Rs: np.ndarray  # (N_img, 3, 3) refined rotations
    ts: np.ndarray  # (N_img, 3) refined translations
    pts3d: np.ndarray  # (N_pts, 3) refined 3D points
    cam_unified: np.ndarray  # (N_cam, UNIFIED_DIM=17) refined unified camera intrinsics
    initial_cost: float
    final_cost: float
    initial_rmse: float
    final_rmse: float
    num_iterations: int
    solver_mode: str  # "cholesky", "pcg", "pcg_matrix_free", or "caspar"
    obs_errors: Optional[np.ndarray] = None  # optional (M,) per-observation reprojection errors (px)


@dataclass
class RigBAResult:
    """Outputs from GPU Multi-Camera Rig Bundle Adjustment."""

    frame_Rs: np.ndarray  # (N_frames, 3, 3) world-to-rig rotations
    frame_ts: np.ndarray  # (N_frames, 3) world-to-rig translations
    sensor_Rs: np.ndarray  # (N_sensors, 3, 3) rig-to-sensor rotations
    sensor_ts: np.ndarray  # (N_sensors, 3) rig-to-sensor translations
    pts3d: np.ndarray  # (N_pts, 3) refined 3D points
    initial_rmse: float
    final_rmse: float
    num_iterations: int


_LOSS_TYPE_TO_ID = {"linear": 0, "huber": 1, "cauchy": 2}


def _robust_loss_and_weight(
    r: jnp.ndarray,
    obs_mask: jnp.ndarray,
    loss_type: str | jnp.ndarray,
    scale: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    r2 = jnp.sum(r * r, axis=-1)
    r_norm = jnp.sqrt(r2 + 1e-16)
    s2 = scale * scale

    if isinstance(loss_type, str):
        if loss_type == "linear":
            cost = 0.5 * r2
            weight = jnp.ones_like(r2)
        elif loss_type == "cauchy":
            ratio = r2 / s2
            cost = 0.5 * s2 * jnp.log1p(ratio)
            weight = 1.0 / (1.0 + ratio)
        else:  # "huber"
            in_quad = r_norm <= scale
            cost = jnp.where(in_quad, 0.5 * r2, scale * (r_norm - 0.5 * scale))
            weight = jnp.where(in_quad, 1.0, scale / r_norm)
    else:
        # Dynamic int32 loss selector (0=linear, 1=huber, 2=cauchy) so all losses share 1 XLA binary!
        in_quad = r_norm <= scale
        cost_h = jnp.where(in_quad, 0.5 * r2, scale * (r_norm - 0.5 * scale))
        weight_h = jnp.where(in_quad, 1.0, scale / r_norm)
        ratio = r2 / s2
        cost_c = 0.5 * s2 * jnp.log1p(ratio)
        weight_c = 1.0 / (1.0 + ratio)
        is_lin = loss_type == 0
        is_cau = loss_type == 2
        cost = jnp.where(is_lin, 0.5 * r2, jnp.where(is_cau, cost_c, cost_h))
        weight = jnp.where(is_lin, jnp.ones_like(r2), jnp.where(is_cau, weight_c, weight_h))

    return cost * obs_mask, weight * obs_mask


def _proj_single_xc_u(X_cam, u_k):
    return project_cam_points(X_cam, u_k)


# Reverse-mode AD fallback for non-Brown-Conrady models (fisheye / FOV / thin-prism)
_PROJ_JAC_XC_U = jax.jacrev(_proj_single_xc_u, argnums=(0, 1))
_PROJ_JAC_XC = jax.jacrev(_proj_single_xc_u, argnums=0)


def _project_brown_conrady_fast(X_cam: jnp.ndarray, u_m: jnp.ndarray) -> jnp.ndarray:
    """Exact Family-0 Brown-Conrady projection (delegates to canonical geometry helper)."""
    return project_cam_points_brown_conrady(X_cam, u_m)


def _analytical_brown_conrady_jac(
    X_cam: jnp.ndarray,
    u_m: jnp.ndarray,
    has_intr: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact closed-form (J_xc, J_u) for Family-0 Brown-Conrady models (delegates to geometry.camera)."""
    return _canonical_analytical_brown_conrady_jac(X_cam, u_m, has_intr)


def _pose_jac_from_jxc_prot(
    J_xc: jnp.ndarray,
    p_rot: jnp.ndarray,
    j_lim: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Compute exact SE(3) pose Jacobian ``(M, 2, 6) = [J_xc @ -[p_rot]_x, J_xc]``."""
    px, py, pz = p_rot[:, 0:1], p_rot[:, 1:2], p_rot[:, 2:3]
    j_wx = -pz * J_xc[:, :, 1] + py * J_xc[:, :, 2]
    j_wy = pz * J_xc[:, :, 0] - px * J_xc[:, :, 2]
    j_wz = -py * J_xc[:, :, 0] + px * J_xc[:, :, 1]
    if j_lim is not None:
        j_wx = jnp.clip(j_wx, -j_lim, j_lim)
        j_wy = jnp.clip(j_wy, -j_lim, j_lim)
        j_wz = jnp.clip(j_wz, -j_lim, j_lim)
    J_rot = jnp.stack([j_wx, j_wy, j_wz], axis=-1)
    return jnp.concatenate([J_rot, J_xc], axis=-1)


def _compute_obs_jacobians_batch(
    R_m,
    t_m,
    u_m,
    X_m,
    has_intr: bool,
    is_brown_conrady: bool = False,
    obs_mask: Optional[jnp.ndarray] = None,
):
    """Exact analytical SE(3) chain rule + analytical Brown-Conrady (or 2-pass jacrev fallback)."""
    p_rot = jnp.einsum("mij,mj->mi", R_m, X_m)  # (M, 3) = R_i @ X_j
    X_cam = p_rot + t_m
    if obs_mask is not None:
        valid_obs = (obs_mask > 0.5)[:, None]
        X_cam = jnp.where(valid_obs, X_cam, jnp.array([0.0, 0.0, 1.0], dtype=R_m.dtype))
        p_rot = jnp.where(valid_obs, p_rot, jnp.zeros((1, 3), dtype=R_m.dtype))
    if is_brown_conrady:
        J_xc, J_u = _analytical_brown_conrady_jac(X_cam, u_m, has_intr)
    elif has_intr:
        J_xc, J_u = jax.vmap(_PROJ_JAC_XC_U)(X_cam, u_m)  # (M, 2, 3), (M, 2, UNIFIED_DIM)
    else:
        J_xc = jax.vmap(_PROJ_JAC_XC)(X_cam, u_m)  # (M, 2, 3)
        J_u = jnp.zeros((0,), dtype=R_m.dtype)

    j_lim = jnp.asarray(1e6 if R_m.dtype == jnp.float32 else 1e12, dtype=R_m.dtype)
    zero_j = jnp.asarray(0.0, dtype=R_m.dtype)
    J_xc = jnp.clip(jnp.where(jnp.isfinite(J_xc), J_xc, zero_j), -j_lim, j_lim)
    if has_intr:
        J_u = jnp.clip(jnp.where(jnp.isfinite(J_u), J_u, zero_j), -j_lim, j_lim)

    # dX_cam / d(omega) = -[p_rot]_x  (since R_new = exp([omega]_x) R_i, t_new = t_i + dt)
    J_pose = _pose_jac_from_jxc_prot(J_xc, p_rot, j_lim=j_lim)  # (M, 2, 6); dX_cam/dt = I_3
    J_pt = jnp.clip(jnp.einsum("mri,mij->mrj", J_xc, R_m), -j_lim, j_lim)  # (M, 2, 3)
    return J_pose, J_u, J_pt


def _analytical_prior_residual_and_jac(
    Rs_c: jnp.ndarray,
    ts_c: jnp.ndarray,
    prior_pos: jnp.ndarray,
    prior_w: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact closed-form camera-center pose-prior residual ``(N, 3)`` and Jacobian ``(N, 3, 6)``.

    For ``R_new = exp([w]_x) R``, ``t_new = t + dt``, ``C = -R^T t``:
      ``dC/dw = -R^T [t]_x``, ``dC/dt = -R^T`` (zero ``jacfwd`` / ``rodrigues`` AD!).
    """
    p_ok = jnp.all(jnp.isfinite(prior_pos), axis=-1) & jnp.all(jnp.isfinite(prior_w), axis=-1)
    prior_pos_s = jnp.where(p_ok[:, None], prior_pos, jnp.asarray(0.0, dtype=prior_pos.dtype))
    prior_w_s = jnp.where(p_ok[:, None], prior_w, jnp.asarray(0.0, dtype=prior_w.dtype))
    Rt = jnp.swapaxes(Rs_c, -1, -2)  # (N, 3, 3)
    Cs = -jnp.einsum("cij,cj->ci", Rt, ts_c)
    r_prior = prior_w_s * (Cs - prior_pos_s)
    t_skew = skew(ts_c)  # (N, 3, 3)
    dC_dw = -jnp.matmul(Rt, t_skew)  # (N, 3, 3)
    dC_dt = -Rt  # (N, 3, 3)
    J_prior = prior_w_s[:, :, None] * jnp.concatenate([dC_dw, dC_dt], axis=-1)  # (N, 3, 6)
    return r_prior, J_prior


def _eval_residuals_and_cost(
    Rs_c,
    ts_c,
    pts_c,
    cam_u_c,
    obs_img,
    obs_cam,
    obs_pt,
    xy_obs,
    obs_mask,
    prior_pos,
    prior_w,
    loss_type: str,
    loss_scale,
    is_brown_conrady: bool = False,
):
    R_m = Rs_c[obs_img]
    t_m = ts_c[obs_img]
    X_m = pts_c[obs_pt]
    u_m = cam_u_c[obs_cam]
    X_cam = se3_transform(R_m, t_m, X_m)
    proj = (
        _project_brown_conrady_fast(X_cam, u_m)
        if is_brown_conrady
        else project_cam_points(X_cam, u_m)
    )
    obs_active = obs_mask > 0.5
    obs_ok = obs_active & (X_cam[:, 2] > 1e-4) & jnp.all(jnp.isfinite(proj), axis=-1)
    r = jnp.where(obs_ok[:, None], proj - xy_obs, 0.0)
    costs, weights = _robust_loss_and_weight(
        r, obs_ok.astype(obs_mask.dtype), loss_type, loss_scale
    )
    valid_z = obs_ok | (~obs_active)
    cost_dtype = jnp.float64 if jax.config.jax_enable_x64 else r.dtype
    reproj_cost = jnp.sum(jnp.where(valid_z, costs, costs + 1e6), dtype=cost_dtype)

    # Pose-prior camera-center cost: 0.5 * ||w * (C_i - C_prior_i)||^2
    Cs = camera_center(Rs_c, ts_c)
    p_ok = jnp.all(jnp.isfinite(prior_pos), axis=-1) & jnp.all(jnp.isfinite(prior_w), axis=-1)
    prior_pos_s = jnp.where(p_ok[:, None], prior_pos, jnp.asarray(0.0, dtype=prior_pos.dtype))
    prior_w_s = jnp.where(p_ok[:, None], prior_w, jnp.asarray(0.0, dtype=prior_w.dtype))
    r_prior = prior_w_s * (Cs - prior_pos_s)
    prior_cost = jnp.asarray(0.5, dtype=cost_dtype) * jnp.sum(r_prior * r_prior, dtype=cost_dtype)

    obs_ok_c = obs_ok.astype(cost_dtype)
    n_valid = jnp.maximum(jnp.sum(obs_ok_c, dtype=cost_dtype), jnp.asarray(1.0, dtype=cost_dtype))
    rmse = jnp.sqrt(
        jnp.sum(jnp.sum(r * r, axis=-1) * obs_ok.astype(r.dtype), dtype=cost_dtype) / n_valid
    ).astype(r.dtype)
    return r, weights, reproj_cost + prior_cost, rmse


def _apply_ba_step_and_eval(
    Rs_c,
    ts_c,
    pts_c,
    cam_u_c,
    dx_c,
    dx_pt,
    *,
    N_img: int,
    D_pose: int,
    has_intr: bool,
    intr_cam_idx,
    intr_basis,
    intr_scales,
    obs_img,
    obs_cam,
    obs_pt,
    xy_obs,
    obs_mask,
    prior_pos,
    prior_w,
    loss_type,
    loss_scale,
    is_brown_conrady: bool,
):
    """Apply SE(3) + 3D-point + intrinsics update and evaluate exact robust residuals, cost & RMSE."""
    n_pose = D_pose // 6
    dx_pose = dx_c[:D_pose].reshape(n_pose, 6)
    dR = rodrigues_to_rotmat(dx_pose[:, :3])
    if n_pose == N_img:
        Rs_new = jnp.matmul(dR, Rs_c)
        ts_new = ts_c + dx_pose[:, 3:]
    else:
        Rs_new = Rs_c.at[:n_pose].set(jnp.matmul(dR, Rs_c[:n_pose]))
        ts_new = ts_c.at[:n_pose].add(dx_pose[:, 3:])
    pts_new = pts_c + dx_pt
    if has_intr:
        scaled_d = dx_c[D_pose:] * intr_scales
        cam_u_new = cam_u_c.at[intr_cam_idx].add(scaled_d[:, None] * intr_basis)
    else:
        cam_u_new = cam_u_c

    is_fov = (
        jnp.abs(cam_u_new[:, FAMILY_SLOT] - jnp.asarray(float(FAMILY_FOV), dtype=cam_u_new.dtype))
        < 0.5
    )
    fov_ok = jnp.all(
        jnp.where(is_fov, jnp.abs(cam_u_new[:, 4]) < (jnp.asarray(jnp.pi, dtype=cam_u_new.dtype) - 0.05), True)
    )
    intr_ok = (
        jnp.all(jnp.isfinite(dx_c))
        & jnp.all(jnp.isfinite(dx_pt))
        & jnp.all(jnp.isfinite(Rs_new))
        & jnp.all(jnp.isfinite(ts_new))
        & jnp.all(jnp.isfinite(pts_new))
        & jnp.all(jnp.isfinite(cam_u_new))
        & jnp.all(cam_u_new[:, 0] > 10.0)
        & jnp.all(cam_u_new[:, 1] > 10.0)
        & jnp.all(jnp.abs(cam_u_new[:, 4]) < 5.0)
        & jnp.all(jnp.abs(cam_u_new[:, 5]) < 5.0)
        & fov_ok
    )
    r_new, w_new, cost_new, rmse_new = _eval_residuals_and_cost(
        Rs_new, ts_new, pts_new, cam_u_new,
        obs_img, obs_cam, obs_pt, xy_obs, obs_mask,
        prior_pos, prior_w, loss_type, loss_scale,
        is_brown_conrady=is_brown_conrady,
    )
    cost_new = jnp.where(
        intr_ok & jnp.isfinite(cost_new),
        cost_new,
        jnp.asarray(jnp.inf, dtype=cost_new.dtype),
    )
    return Rs_new, ts_new, pts_new, cam_u_new, r_new, w_new, cost_new, rmse_new


def _run_pcg_linear_solve(
    matvec,
    precond,
    rhs,
    active_c,
    pcg_tol,
    pcg_max_iters,
    tiny,
    x0=None,
):
    """SPD Preconditioned Conjugate Gradient ``jax.lax.while_loop`` returning ``(dx, r_final)``.

    Supports arbitrary array shapes (1D vectors or multi-axis block tensors), optional
    ``active_c`` mask (bool or float), dynamic ``pcg_max_iters``, and optional warm-start ``x0``.
    """
    sdtype = rhs.dtype
    zero = jnp.asarray(0.0, dtype=sdtype)
    one = jnp.asarray(1.0, dtype=sdtype)
    max_iters_i = jnp.asarray(pcg_max_iters, dtype=jnp.int32)
    if active_c is None:
        active_mask = jnp.ones_like(rhs, dtype=jnp.bool_)
    elif active_c.dtype == jnp.bool_:
        active_mask = jnp.broadcast_to(active_c, rhs.shape)
    else:
        active_mask = jnp.broadcast_to(active_c > 0.5, rhs.shape)

    r0_raw = jnp.where(active_mask & jnp.isfinite(rhs), rhs, zero)
    rhs_scale = jnp.maximum(jnp.max(jnp.abs(r0_raw)), one) if rhs.size > 0 else one
    rhs_scaled = r0_raw / rhs_scale
    if x0 is None:
        x_init = jnp.zeros_like(rhs)
        r0 = rhs_scaled
    else:
        x_init = jnp.where(active_mask & jnp.isfinite(x0), x0, zero) / rhs_scale
        r0 = rhs_scaled - matvec(x_init)
        r0 = jnp.where(active_mask & jnp.isfinite(r0), r0, zero)
    z0 = precond(r0)
    z0 = jnp.where(jnp.isfinite(z0), z0, zero)
    p0 = z0
    rz0 = jnp.sum(r0 * z0)
    rz0 = jnp.where(jnp.isfinite(rz0), rz0, zero)
    b_norm = jnp.maximum(
        jnp.sqrt(jnp.sum(rhs_scaled * rhs_scaled)),
        jnp.asarray(1e-12, dtype=sdtype),
    )

    def pcg_cond(pstate: PCGState):
        r_norm = jnp.sqrt(jnp.sum(pstate.r * pstate.r))
        return (
            (pstate.k < max_iters_i)
            & jnp.isfinite(pstate.rz)
            & (pstate.rz > tiny)
            & (r_norm > pcg_tol * b_norm)
        )

    def pcg_body(pstate: PCGState) -> PCGState:
        Sp = matvec(pstate.p)
        pSp = jnp.sum(pstate.p * Sp)
        step_ok = jnp.isfinite(pSp) & (pSp > tiny)
        alpha = jnp.where(step_ok, pstate.rz / jnp.where(step_ok, pSp, one), zero)
        x_n = pstate.x + alpha * pstate.p
        r_n = pstate.r - alpha * Sp
        z_n = precond(r_n)
        rz_n = jnp.sum(r_n * z_n)
        beta = jnp.where(
            step_ok & jnp.isfinite(rz_n),
            rz_n / jnp.maximum(pstate.rz, tiny),
            zero,
        )
        valid = (
            step_ok
            & jnp.isfinite(alpha)
            & jnp.isfinite(beta)
            & jnp.all(jnp.isfinite(x_n))
            & jnp.all(jnp.isfinite(r_n))
            & jnp.all(jnp.isfinite(z_n))
            & jnp.isfinite(rz_n)
        )
        return PCGState(
            k=pstate.k + jnp.int32(1),
            x=jnp.where(valid, x_n, pstate.x),
            r=jnp.where(valid, r_n, pstate.r),
            z=jnp.where(valid, z_n, pstate.z),
            p=jnp.where(valid, z_n + beta * pstate.p, jnp.zeros_like(pstate.p)),
            rz=jnp.where(valid, rz_n, zero),
        )

    fin_pcg = jax.lax.while_loop(
        pcg_cond,
        pcg_body,
        PCGState(k=jnp.int32(0), x=x_init, r=r0, z=z0, p=p0, rz=rz0),
    )
    dx_scaled = fin_pcg.x * rhs_scale
    r_scaled = fin_pcg.r * rhs_scale
    dx_ok = jnp.all(jnp.isfinite(dx_scaled))
    x_fallback = x_init * rhs_scale if x0 is not None else zero
    dx_out = jnp.where(dx_ok & active_mask, dx_scaled, x_fallback)
    r_out = jnp.where(jnp.all(jnp.isfinite(r_scaled)), r_scaled, r0_raw)
    return dx_out, r_out


def _accumulate_sparse_schur_upper(
    pair_m1: jnp.ndarray,
    pair_m2: jnp.ndarray,
    n_pairs_real: jnp.ndarray | int,
    obs_idx: jnp.ndarray,
    out_shape: Tuple[int, ...],
    out_dtype,
    block_fn,
    *,
    weight_dtype=None,
    max_chunk: int = 131072,
) -> jnp.ndarray:
    """Chunked O(nnz) within-track upper-triangular Schur accumulation returning ``S_half``."""
    p_pairs_b = int(pair_m1.shape[0])
    pair_chunk = min(max_chunk, max(p_pairs_b, 1))
    n_pairs_i32 = jnp.asarray(n_pairs_real, dtype=jnp.int32)
    w_dtype = weight_dtype if weight_dtype is not None else out_dtype
    half_w = jnp.asarray(0.5, dtype=w_dtype)
    one_w = jnp.asarray(1.0, dtype=w_dtype)
    zero_w = jnp.asarray(0.0, dtype=w_dtype)

    def _cond(st):
        return st[0] < n_pairs_i32

    def _body(st):
        pos, s_half = st
        actual = jnp.minimum(pos, jnp.int32(p_pairs_b - pair_chunk))
        g_idx = actual + jnp.arange(pair_chunk, dtype=jnp.int32)
        m1_c = jax.lax.dynamic_slice(pair_m1, (actual,), (pair_chunk,))
        m2_c = jax.lax.dynamic_slice(pair_m2, (actual,), (pair_chunk,))
        valid_p = (g_idx >= pos) & (g_idx < n_pairs_i32)
        w_p = jnp.where(valid_p, jnp.where(m1_c == m2_c, half_w, one_w), zero_w)
        blk = block_fn(m1_c, m2_c, w_p).astype(out_dtype)
        s_half = s_half.at[obs_idx[m1_c], obs_idx[m2_c]].add(blk)
        return (pos + jnp.int32(pair_chunk), s_half)

    _, s_half_out = jax.lax.while_loop(
        _cond, _body, (jnp.int32(0), jnp.zeros(out_shape, dtype=out_dtype))
    )
    return s_half_out


def _lm_step_decision(
    cost_lin,
    c_try,
    pred_red,
    dx_c,
    dx_pt,
    lam_i,
    nu_i,
    *,
    min_damping,
    max_damping,
    tol_cost,
    tol_step,
    diag_scaling_up,
    diag_scaling_down,
):
    """Nielsen smooth Levenberg-Marquardt accept/reject update & convergence flag."""
    c_dtype = cost_lin.dtype
    eps_c = jnp.asarray(1e-12, dtype=c_dtype)
    actual_red = cost_lin - c_try
    ok = (
        jnp.isfinite(c_try)
        & jnp.isfinite(actual_red)
        & (actual_red > jnp.asarray(0.0, dtype=c_dtype))
    )
    pred_c = pred_red.astype(c_dtype)
    pred_safe = jnp.where(jnp.isfinite(pred_c), jnp.maximum(pred_c, eps_c), eps_c)
    rho_raw = (actual_red / pred_safe).astype(lam_i.dtype)
    rho = jnp.where(
        jnp.isfinite(rho_raw),
        jnp.clip(rho_raw, jnp.asarray(-1e6, dtype=lam_i.dtype), jnp.asarray(1e6, dtype=lam_i.dtype)),
        jnp.asarray(0.0, dtype=lam_i.dtype),
    )
    lam_acc_raw = jnp.maximum(
        min_damping, lam_i * jnp.maximum(diag_scaling_down, 1.0 - (2.0 * rho - 1.0) ** 3)
    )
    lam_acc = jnp.where(jnp.isfinite(lam_acc_raw), jnp.minimum(max_damping, lam_acc_raw), lam_i)
    step_norm = jnp.linalg.norm(dx_c) + jnp.linalg.norm(dx_pt)
    rel_red = actual_red / jnp.maximum(cost_lin, eps_c)
    conv_acc = (rel_red < tol_cost.astype(c_dtype)) | (step_norm < tol_step)
    lam_rej = jnp.minimum(max_damping, lam_i * nu_i)
    nu_rej = jnp.minimum(jnp.asarray(1e12, dtype=nu_i.dtype), nu_i * diag_scaling_up)
    return (
        ok,
        jnp.where(ok, lam_acc, lam_rej),
        jnp.where(ok, diag_scaling_up, nu_rej),
        jnp.where(ok, conv_acc, False),
    )


_SYM6_UNPACK_IDX = np.array(
    [
        [0, 1, 2, 3, 4, 5],
        [1, 6, 7, 8, 9, 10],
        [2, 7, 11, 12, 13, 14],
        [3, 8, 12, 15, 16, 17],
        [4, 9, 13, 16, 18, 19],
        [5, 10, 14, 17, 19, 20],
    ],
    dtype=np.int32,
)
_SYM3_UNPACK_IDX = np.array(
    [
        [0, 1, 2],
        [1, 3, 4],
        [2, 4, 5],
    ],
    dtype=np.int32,
)


def _unpack_sym_6x6(sym21: jnp.ndarray) -> jnp.ndarray:
    """Expand row-major upper-triangle ``(N, 21)`` into symmetric ``(N, 6, 6)`` blocks."""
    return sym21[:, _SYM6_UNPACK_IDX]


def _unpack_sym_3x3(sym6: jnp.ndarray) -> jnp.ndarray:
    """Expand row-major upper-triangle ``(N, 6)`` into symmetric ``(N, 3, 3)`` blocks."""
    return sym6[:, _SYM3_UNPACK_IDX]


def _bc_intr_cache_from_xcam(
    X_cam_s: jnp.ndarray,
    u_m_bc: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
) -> jnp.ndarray:
    """Build Brown-Conrady SoA intrinsics cache ``ic (8, M)`` in ``X_cam_s.dtype``.

    Masks padded slots strictly to ``0.0`` so downstream JVP/VJP/diag never see ``0.0 * Inf``.
    """
    sdtype = X_cam_s.dtype
    zero = jnp.asarray(0.0, dtype=sdtype)
    one = jnp.asarray(1.0, dtype=sdtype)
    two = jnp.asarray(2.0, dtype=sdtype)
    eps_z = jnp.asarray(1e-8, dtype=sdtype)
    eps_d = jnp.asarray(1e-9, dtype=sdtype)

    valid = obs_mask_s > jnp.asarray(0.5, dtype=sdtype)
    m_f = valid.astype(sdtype)
    z = X_cam_s[:, 2]
    z_ok = valid & (jnp.abs(z) > eps_z)
    z_safe = jnp.where(z_ok, z, one)
    inv_z = one / z_safe
    uv_lim = jnp.asarray(1e3 if sdtype == jnp.float32 else 1e6, dtype=sdtype)
    u = jnp.where(valid, jnp.clip(X_cam_s[:, 0] * inv_z, -uv_lim, uv_lim), zero)
    v = jnp.where(valid, jnp.clip(X_cam_s[:, 1] * inv_z, -uv_lim, uv_lim), zero)
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    r4 = r2 * r2
    r6 = r4 * r2

    fx, fy = u_m_bc[:, 0], u_m_bc[:, 1]
    k1, k2, p1, p2 = u_m_bc[:, 4], u_m_bc[:, 5], u_m_bc[:, 6], u_m_bc[:, 7]
    k3, k4, k5, k6 = u_m_bc[:, 8], u_m_bc[:, 9], u_m_bc[:, 10], u_m_bc[:, 11]

    num = one + k1 * r2 + k2 * r4 + k3 * r6
    den = one + k4 * r2 + k5 * r4 + k6 * r6
    den_ok = valid & (jnp.abs(den) > eps_d)
    safe_den = jnp.where(den_ok, den, eps_d)
    inv_den = jnp.where(valid, one / safe_den, zero)
    rho = num * inv_den

    ud = (u * rho + two * p1 * uv + p2 * (r2 + two * u2)) * m_f
    vd = (v * rho + p1 * (r2 + two * v2) + two * p2 * uv) * m_f
    fx_uid = fx * u * inv_den * m_f
    fy_vid = fy * v * inv_den * m_f
    neg_rok = -rho * den_ok.astype(sdtype)
    return jnp.stack([ud, vd, u * m_f, v * m_f, fx_uid, fy_vid, neg_rok, r2 * m_f], axis=0)


def _bc_intr_jvp_soa(
    du_cam_12: jnp.ndarray,
    obs_cam: jnp.ndarray,
    fx_m: jnp.ndarray,
    fy_m: jnp.ndarray,
    ic: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact analytical Brown-Conrady intrinsics JVP in SoA layout (zero AD overhead).

    ``ic (8, M)`` = ``[ud, vd, u, v, fx_u_id, fy_v_id, neg_rho_ok, r2]``.
    """
    sdtype = ic.dtype
    two = jnp.asarray(2.0, dtype=sdtype)
    ud, vd, u, v, fx_u_id, fy_v_id, neg_rho_ok, r2 = (
        ic[0], ic[1], ic[2], ic[3], ic[4], ic[5], ic[6], ic[7]
    )
    r4 = r2 * r2
    r6 = r4 * r2
    uv2 = two * u * v
    r2_2u2 = r2 + two * u * u
    r2_2v2 = r2 + two * v * v

    dfx = du_cam_12[obs_cam, 0]
    dfy = du_cam_12[obs_cam, 1]
    dcx = du_cam_12[obs_cam, 2]
    dcy = du_cam_12[obs_cam, 3]
    dk1 = du_cam_12[obs_cam, 4]
    dk2 = du_cam_12[obs_cam, 5]
    dp1 = du_cam_12[obs_cam, 6]
    dp2 = du_cam_12[obs_cam, 7]
    dk3 = du_cam_12[obs_cam, 8]
    dk4 = du_cam_12[obs_cam, 9]
    dk5 = du_cam_12[obs_cam, 10]
    dk6 = du_cam_12[obs_cam, 11]

    d_rad_num = dk1 * r2 + dk2 * r4 + dk3 * r6
    d_rad_den = neg_rho_ok * (dk4 * r2 + dk5 * r4 + dk6 * r6)
    d_rad = d_rad_num + d_rad_den

    u0 = ud * dfx + dcx + fx_u_id * d_rad + fx_m * (dp1 * uv2 + dp2 * r2_2u2)
    u1 = vd * dfy + dcy + fy_v_id * d_rad + fy_m * (dp1 * r2_2v2 + dp2 * uv2)
    return u0 * obs_mask_s, u1 * obs_mask_s


def _bc_intr_vjp_soa(
    v0: jnp.ndarray,
    v1: jnp.ndarray,
    obs_cam: jnp.ndarray,
    n_cam: int,
    fx_m: jnp.ndarray,
    fy_m: jnp.ndarray,
    ic: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
) -> jnp.ndarray:
    """Exact analytical Brown-Conrady intrinsics VJP returning ``g_cam_12 (n_cam, 12)``."""
    sdtype = ic.dtype
    two = jnp.asarray(2.0, dtype=sdtype)
    d0 = v0 * obs_mask_s
    d1 = v1 * obs_mask_s
    ud, vd, u, v, fx_u_id, fy_v_id, neg_rho_ok, r2 = (
        ic[0], ic[1], ic[2], ic[3], ic[4], ic[5], ic[6], ic[7]
    )
    r4 = r2 * r2
    r6 = r4 * r2
    uv2 = two * u * v
    r2_2u2 = r2 + two * u * u
    r2_2v2 = r2 + two * v * v
    comb_rad = d0 * fx_u_id + d1 * fy_v_id
    comb_den = comb_rad * neg_rho_ok
    g_m = jnp.stack(
        [
            d0 * ud,
            d1 * vd,
            d0,
            d1,
            comb_rad * r2,
            comb_rad * r4,
            d0 * (fx_m * uv2) + d1 * (fy_m * r2_2v2),
            d0 * (fx_m * r2_2u2) + d1 * (fy_m * uv2),
            comb_rad * r6,
            comb_den * r2,
            comb_den * r4,
            comb_den * r6,
        ],
        axis=-1,
    )
    return jnp.zeros((n_cam, 12), dtype=sdtype).at[obs_cam].add(g_m)


def _bc_intr_diag_soa(
    obs_cam: jnp.ndarray,
    n_cam: int,
    fx_m: jnp.ndarray,
    fy_m: jnp.ndarray,
    ic: jnp.ndarray,
    w_s: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
) -> jnp.ndarray:
    """Exact analytical Brown-Conrady intrinsics weighted diagonal ``(n_cam, 12)``."""
    sdtype = ic.dtype
    two = jnp.asarray(2.0, dtype=sdtype)
    wm = w_s * obs_mask_s
    ud, vd, u, v, fx_u_id, fy_v_id, neg_rho_ok, r2 = (
        ic[0], ic[1], ic[2], ic[3], ic[4], ic[5], ic[6], ic[7]
    )
    r4 = r2 * r2
    r6 = r4 * r2
    uv2 = two * u * v
    r2_2u2 = r2 + two * u * u
    r2_2v2 = r2 + two * v * v
    is_f32 = sdtype == jnp.float32
    d_rad_raw = fx_u_id * fx_u_id + fy_v_id * fy_v_id
    d_rad_sq = jnp.minimum(d_rad_raw, jnp.asarray(1e16, dtype=sdtype)) if is_f32 else d_rad_raw
    neg_sq = jnp.minimum(neg_rho_ok * neg_rho_ok, jnp.asarray(1e10, dtype=sdtype)) if is_f32 else neg_rho_ok * neg_rho_ok
    d_den_sq = jnp.minimum(d_rad_sq * neg_sq, jnp.asarray(1e16, dtype=sdtype)) if is_f32 else d_rad_sq * neg_sq
    r4_d = jnp.minimum(r4, jnp.asarray(1e9, dtype=sdtype)) if is_f32 else r4
    r6_d = jnp.minimum(r6, jnp.asarray(1e9, dtype=sdtype)) if is_f32 else r6
    sq_cap = jnp.asarray(1e30, dtype=sdtype)
    p1_0 = fx_m * uv2
    p1_1 = fy_m * r2_2v2
    p2_0 = fx_m * r2_2u2
    p2_1 = fy_m * uv2
    sq_m = jnp.stack(
        [
            wm * (jnp.minimum(ud * ud, sq_cap) if is_f32 else ud * ud),
            wm * (jnp.minimum(vd * vd, sq_cap) if is_f32 else vd * vd),
            wm,
            wm,
            wm * (d_rad_sq * r4_d),
            wm * (d_rad_sq * (r4_d * r4_d)),
            wm * (jnp.minimum(p1_0 * p1_0 + p1_1 * p1_1, sq_cap) if is_f32 else p1_0 * p1_0 + p1_1 * p1_1),
            wm * (jnp.minimum(p2_0 * p2_0 + p2_1 * p2_1, sq_cap) if is_f32 else p2_0 * p2_0 + p2_1 * p2_1),
            wm * (d_rad_sq * (r6_d * r6_d)),
            wm * (d_den_sq * r4_d),
            wm * (d_den_sq * (r4_d * r4_d)),
            wm * (d_den_sq * (r6_d * r6_d)),
        ],
        axis=-1,
    )
    sq_m = jnp.where(jnp.isfinite(sq_m), sq_m, jnp.asarray(0.0, dtype=sdtype))
    return jnp.zeros((n_cam, 12), dtype=sdtype).at[obs_cam].add(sq_m)


def _bc_intr_basis_tile_hessian(
    bc_ic: jnp.ndarray,
    cam_bc_s: jnp.ndarray,
    tile_cam: jnp.ndarray,
    w_s: jnp.ndarray,
    B_cam_s: jnp.ndarray,
    n_cam: int,
    *,
    max_tile_chunk: int = 256,
) -> jnp.ndarray:
    """Compute per-camera Brown-Conrady intrinsics Hessian blocks ``(n_cam, K_c, K_c)`` in one fused pass.

    Projects directly into each camera's active ``K_c``-dimensional basis ``B_cam_s (n_cam, K_c, 12)``
    in bounded-VRAM tile chunks, eliminating 12-pass sequential probing and redundant HBM reads.
    """
    sdtype = bc_ic.dtype
    T_b = int(tile_cam.shape[0])
    K_c = int(B_cam_s.shape[1])
    two = jnp.asarray(2.0, dtype=sdtype)
    zero = jnp.asarray(0.0, dtype=sdtype)
    ic_t = bc_ic.reshape(8, T_b, 128)
    w_t = w_s.reshape(T_b, 128)

    def _chunk_contrib(ic_c: jnp.ndarray, tc_c: jnp.ndarray, w_c: jnp.ndarray) -> jnp.ndarray:
        ud, vd, u, v, fx_uid, fy_vid, neg_rok, r2 = (
            ic_c[0], ic_c[1], ic_c[2], ic_c[3], ic_c[4], ic_c[5], ic_c[6], ic_c[7]
        )
        r4 = r2 * r2
        r6 = r4 * r2
        uv2 = two * u * v
        r2_2u2 = r2 + two * u * u
        r2_2v2 = r2 + two * v * v
        c_t = cam_bc_s[tc_c]  # (tc, 12)
        fx = c_t[:, 0:1, None]  # (tc, 1, 1)
        fy = c_t[:, 1:2, None]  # (tc, 1, 1)
        b = B_cam_s[tc_c]  # (tc, K_c, 12)

        r2_e = r2[:, :, None]
        r4_e = r4[:, :, None]
        r6_e = r6[:, :, None]
        d_rad = (
            r2_e * b[:, None, :, 4]
            + r4_e * b[:, None, :, 5]
            + r6_e * b[:, None, :, 8]
            + neg_rok[:, :, None]
            * (r2_e * b[:, None, :, 9] + r4_e * b[:, None, :, 10] + r6_e * b[:, None, :, 11])
        )
        u0 = (
            ud[:, :, None] * b[:, None, :, 0]
            + b[:, None, :, 2]
            + fx_uid[:, :, None] * d_rad
            + fx * (uv2[:, :, None] * b[:, None, :, 6] + r2_2u2[:, :, None] * b[:, None, :, 7])
        )
        u1 = (
            vd[:, :, None] * b[:, None, :, 1]
            + b[:, None, :, 3]
            + fy_vid[:, :, None] * d_rad
            + fy * (r2_2v2[:, :, None] * b[:, None, :, 6] + uv2[:, :, None] * b[:, None, :, 7])
        )
        w_e = w_c[:, :, None]
        H_tile = jnp.einsum("tlk,tlm->tkm", u0 * w_e, u0) + jnp.einsum("tlk,tlm->tkm", u1 * w_e, u1)
        return jnp.where(jnp.isfinite(H_tile), H_tile, zero)

    H0 = jnp.zeros((n_cam, K_c, K_c), dtype=sdtype)
    if T_b <= max_tile_chunk:
        H_cam = H0.at[tile_cam].add(_chunk_contrib(ic_t, tile_cam, w_t))
    elif T_b % max_tile_chunk == 0:
        n_chunks = T_b // max_tile_chunk
        ic_chunks = jnp.swapaxes(ic_t.reshape(8, n_chunks, max_tile_chunk, 128), 0, 1)
        tc_chunks = tile_cam.reshape(n_chunks, max_tile_chunk)
        w_chunks = w_t.reshape(n_chunks, max_tile_chunk, 128)

        def _scan_body(H_acc, xs):
            ic_c, tc_c, w_c = xs
            return H_acc.at[tc_c].add(_chunk_contrib(ic_c, tc_c, w_c)), None

        H_cam, _ = jax.lax.scan(_scan_body, H0, (ic_chunks, tc_chunks, w_chunks))
    else:
        n_full = T_b // max_tile_chunk
        t_full = n_full * max_tile_chunk
        ic_chunks = jnp.swapaxes(ic_t[:, :t_full, :].reshape(8, n_full, max_tile_chunk, 128), 0, 1)
        tc_chunks = tile_cam[:t_full].reshape(n_full, max_tile_chunk)
        w_chunks = w_t[:t_full].reshape(n_full, max_tile_chunk, 128)

        def _scan_body_rem(H_acc, xs):
            ic_c, tc_c, w_c = xs
            return H_acc.at[tc_c].add(_chunk_contrib(ic_c, tc_c, w_c)), None

        H_cam, _ = jax.lax.scan(_scan_body_rem, H0, (ic_chunks, tc_chunks, w_chunks))
        H_cam = H_cam.at[tile_cam[t_full:]].add(
            _chunk_contrib(ic_t[:, t_full:, :], tile_cam[t_full:], w_t[t_full:])
        )

    return jnp.asarray(0.5, dtype=sdtype) * (H_cam + jnp.swapaxes(H_cam, -1, -2))


def _build_intrinsics_mapping(
    cameras: List[Camera],
    refine_focal_length: bool,
    refine_principal_point: bool,
    refine_extra_params: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam_init = np.stack([c.to_unified() for c in cameras], axis=0)
    cam_idx_list: List[int] = []
    basis_list: List[np.ndarray] = []

    for ci, cam in enumerate(cameras):
        mask, tie_focal = model_param_refine_mask(
            cam.model,
            refine_focal_length=refine_focal_length,
            refine_principal_point=refine_principal_point,
            refine_extra_params=refine_extra_params,
        )
        for p_idx in range(UNIFIED_DIM - 1):  # exclude FAMILY_SLOT
            if not mask[p_idx]:
                continue
            b = np.zeros(UNIFIED_DIM, dtype=np.float64)
            if p_idx == 0 and tie_focal:
                b[0] = 1.0
                b[1] = 1.0
            else:
                b[p_idx] = 1.0
            cam_idx_list.append(ci)
            basis_list.append(b)

    if not cam_idx_list:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0, UNIFIED_DIM), dtype=np.float64),
            cam_init,
        )
    return (
        np.array(cam_idx_list, dtype=np.int32),
        np.stack(basis_list, axis=0),
        cam_init,
    )


def _make_ad_intr_proj_fn(
    X_cam_s: jnp.ndarray,
    u_m_s: jnp.ndarray,
    obs_cam: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
    intr_cam_idx: jnp.ndarray,
    sb_s: jnp.ndarray,
    n_cam: int,
):
    """Build masked per-observation projection function ``x_intr -> (M, 2)`` for non-BC AD intrinsics."""
    sdtype = X_cam_s.dtype

    def intr_proj_fn(x_intr_vec: jnp.ndarray) -> jnp.ndarray:
        du_cam = (
            jnp.zeros((n_cam, UNIFIED_DIM), dtype=sdtype)
            .at[intr_cam_idx]
            .add(x_intr_vec[:, None] * sb_s)
        )
        return project_cam_points(X_cam_s, u_m_s + du_cam[obs_cam]) * obs_mask_s[:, None]

    return intr_proj_fn


def _make_ad_intr_linear_ops(
    X_cam_s: jnp.ndarray,
    u_m_s: jnp.ndarray,
    obs_cam: jnp.ndarray,
    obs_mask_s: jnp.ndarray,
    intr_cam_idx: jnp.ndarray,
    sb_s: jnp.ndarray,
    n_cam: int,
    x_intr_zero_s: jnp.ndarray,
):
    """Linearize non-BC intrinsics projection ONCE via ``jax.linearize`` + ``jax.linear_transpose``.

    Returns ``(intr_jvp_fn, intr_vjp_fn)`` reusing a single primal trace across all probing passes
    and PCG iterations (zero primal re-evaluation inside PCG!).
    """
    intr_proj_fn = _make_ad_intr_proj_fn(
        X_cam_s, u_m_s, obs_cam, obs_mask_s, intr_cam_idx, sb_s, n_cam
    )
    _, intr_jvp_fn = jax.linearize(intr_proj_fn, x_intr_zero_s)
    vjp_raw = jax.linear_transpose(intr_jvp_fn, x_intr_zero_s)

    def intr_vjp_fn(v_mr: jnp.ndarray) -> jnp.ndarray:
        (gi,) = vjp_raw(v_mr)
        return gi

    return intr_jvp_fn, intr_vjp_fn


def _probe_ad_intr_diag(
    intr_fn,
    x_intr_zero_s: jnp.ndarray,
    intr_primary_slot: jnp.ndarray,
    intr_cam_idx: jnp.ndarray,
    obs_cam: jnp.ndarray,
    w_s: jnp.ndarray,
    n_cam: int,
    *,
    is_linearized: bool = False,
) -> jnp.ndarray:
    """Compute exact per-intrinsic weighted Hessian diagonal via at most ``UNIFIED_DIM - 1`` JVPs."""
    sdtype = x_intr_zero_s.dtype
    d_intr = x_intr_zero_s.shape[0]

    def _probe_intr_slot(slot_p, diag_acc):
        slot_mask = intr_primary_slot == slot_p

        def _run_slot(acc):
            e_intr = slot_mask.astype(sdtype)
            if is_linearized:
                u_slot = intr_fn(e_intr)
            else:
                _, u_slot = jax.jvp(intr_fn, (x_intr_zero_s,), (e_intr,))
            sq_cam = jnp.zeros((n_cam,), dtype=sdtype).at[obs_cam].add(
                jnp.sum(u_slot * u_slot, axis=-1) * w_s
            )
            return jnp.where(slot_mask, sq_cam[intr_cam_idx], acc)

        return jax.lax.cond(jnp.any(slot_mask), _run_slot, lambda acc: acc, diag_acc)

    return jax.lax.fori_loop(
        0, UNIFIED_DIM - 1, _probe_intr_slot, jnp.zeros((d_intr,), dtype=sdtype)
    )


def _compute_lm_damping(
    diag: jnp.ndarray,
    lam: jnp.ndarray,
    eps: jnp.ndarray,
) -> jnp.ndarray:
    """Compute finite-clamped LM diagonal damping ``clip(diag, 1e-6, 1e12) * lam + eps``."""
    dt = diag.dtype
    return (
        jnp.clip(
            jnp.where(jnp.isfinite(diag), diag, jnp.asarray(1.0, dtype=dt)),
            jnp.asarray(1e-6, dtype=dt),
            jnp.asarray(1e12, dtype=dt),
        )
        * lam.astype(dt)
        + jnp.asarray(eps, dtype=dt)
    )


def _invert_damped_v_blocks(
    V_blocks: jnp.ndarray,
    V_diag: jnp.ndarray,
    lam: jnp.ndarray,
    eps: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Apply LM diagonal damping to ``V_blocks (P, 3, 3)`` and return ``(V_damp_diag, V_inv)``."""
    V_damp_diag = _compute_lm_damping(V_diag, lam, eps)
    eye3 = jnp.eye(3, dtype=V_blocks.dtype)[None, :, :]
    V_lam = V_blocks + V_damp_diag[:, :, None] * eye3
    return V_damp_diag, _inv_sym_3x3(V_lam)


def _finalize_lm_step_and_pred_red(
    dx_c_raw: jnp.ndarray,
    dx_pt_raw: jnp.ndarray,
    r_c_raw: jnp.ndarray,
    active_c: jnp.ndarray,
    g_c: jnp.ndarray,
    u_damp: jnp.ndarray,
    g_pt: jnp.ndarray,
    v_damp: jnp.ndarray,
    *,
    out_dtype,
    extra_ok: jnp.ndarray | bool = True,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Finite-guard LM updates ``(dx_c, dx_pt)`` and compute exact LM predicted reduction."""
    zero = jnp.asarray(0.0, dtype=out_dtype)
    act = active_c > 0.5
    dx_c_d = dx_c_raw.astype(out_dtype)
    dx_pt_d = dx_pt_raw.astype(out_dtype)
    r_c_d = jnp.where(act, r_c_raw.astype(out_dtype), zero)
    step_ok = (
        jnp.asarray(extra_ok, dtype=jnp.bool_)
        & jnp.all(jnp.isfinite(dx_c_d))
        & jnp.all(jnp.isfinite(dx_pt_d))
        & jnp.all(jnp.isfinite(r_c_d))
    )
    dx_c = jnp.where(step_ok & act, dx_c_d, jnp.zeros_like(dx_c_d))
    dx_pt = jnp.where(step_ok, dx_pt_d, jnp.zeros_like(dx_pt_d))
    r_c_f = jnp.where(step_ok, r_c_d, jnp.zeros_like(r_c_d))

    g_c_d = g_c.astype(out_dtype)
    u_damp_d = u_damp.astype(out_dtype)
    g_pt_d = g_pt.astype(out_dtype)
    v_damp_d = v_damp.astype(out_dtype)
    g_c_eff = jnp.where(act & jnp.isfinite(g_c_d), g_c_d, zero)
    u_damp_eff = jnp.where(act & jnp.isfinite(u_damp_d), u_damp_d, zero)
    g_pt_eff = jnp.where(jnp.isfinite(g_pt_d), g_pt_d, zero)
    v_damp_eff = jnp.where(jnp.isfinite(v_damp_d), v_damp_d, zero)
    pred_red = jnp.asarray(0.5, dtype=out_dtype) * (
        jnp.dot(dx_c, u_damp_eff * dx_c - g_c_eff + r_c_f)
        + jnp.sum(dx_pt * (v_damp_eff * dx_pt - g_pt_eff))
    )
    return dx_c, dx_pt, pred_red


def _compute_chunked_schur_schedule(
    obs_pt: jnp.ndarray,
    N_pts: int,
    n_pts_real: jnp.ndarray | int,
    *,
    block_bytes_per_pt: int,
    mem_budget_bytes: int,
    max_chunk: int,
) -> Tuple[int, jnp.ndarray, jnp.ndarray, int, jnp.ndarray]:
    """Compute sorted-slice chunked point-block Schur schedule ``(p_chunk, n_active_chunks, chunk_bounds, m_slice, n_pts_eff)``."""
    M_obs = int(obs_pt.shape[0])
    max_pc_mem = max(256, mem_budget_bytes // max(block_bytes_per_pt, 1))
    p_chunk_cap = 256
    while p_chunk_cap * 2 <= min(max_chunk, max_pc_mem):
        p_chunk_cap *= 2
    p_chunk = min(p_chunk_cap, N_pts)
    n_chunks = (N_pts + p_chunk - 1) // p_chunk
    n_pts_eff = jnp.asarray(n_pts_real, dtype=jnp.int32)
    n_pts_eff = jnp.where(n_pts_eff > 0, jnp.minimum(n_pts_eff, jnp.int32(N_pts)), jnp.int32(N_pts))
    n_active_chunks = (n_pts_eff + jnp.int32(p_chunk - 1)) // jnp.int32(p_chunk)
    chunk_bounds = jnp.searchsorted(
        obs_pt,
        jnp.arange(n_chunks + 1, dtype=jnp.int32) * p_chunk,
        side="left",
    )
    m_slice = min(M_obs, max(512, (M_obs + n_chunks - 1) // n_chunks))
    return p_chunk, n_active_chunks, chunk_bounds, m_slice, n_pts_eff


def _run_chunked_point_loop(
    obs_pt: jnp.ndarray,
    chunk_bounds: jnp.ndarray,
    n_active_chunks: jnp.ndarray,
    p_chunk: int,
    m_slice: int,
    init_acc,
    init_chunk_state_fn,
    slice_step_fn,
    finish_chunk_fn,
    *,
    mask_dtype,
):
    """Shared two-level sorted-slice ``while_loop`` for O(M) chunked point-block Schur accumulation."""
    M_obs = int(obs_pt.shape[0])

    def _chunk_cond(cst):
        return cst[0] < n_active_chunks

    def _chunk_body(cst):
        c_idx, outer_acc = cst
        p0 = c_idx * p_chunk
        s_start = chunk_bounds[c_idx].astype(jnp.int32)
        s_end = chunk_bounds[c_idx + 1].astype(jnp.int32)
        inner_0 = init_chunk_state_fn()

        def _sub_cond(st):
            return st[0] < s_end

        def _sub_body(st):
            pos, inner_st = st
            actual_start = jnp.minimum(pos, jnp.int32(M_obs - m_slice))
            g_idx = actual_start + jnp.arange(m_slice, dtype=jnp.int32)
            op_s = jax.lax.dynamic_slice(obs_pt, (actual_start,), (m_slice,))
            p_local = op_s - p0
            in_sub = (
                (g_idx >= pos)
                & (g_idx < s_end)
                & (p_local >= 0)
                & (p_local < p_chunk)
            ).astype(mask_dtype)
            p_loc_c = jnp.clip(p_local, 0, p_chunk - 1)
            next_inner = slice_step_fn(actual_start, p_loc_c, in_sub, inner_st)
            return (pos + jnp.int32(m_slice), next_inner)

        _, inner_fin = jax.lax.while_loop(_sub_cond, _sub_body, (s_start, inner_0))
        next_outer = finish_chunk_fn(p0, inner_fin, outer_acc)
        return (c_idx + jnp.int32(1), next_outer)

    _, out_acc = jax.lax.while_loop(_chunk_cond, _chunk_body, (jnp.int32(0), init_acc))
    return out_acc


def _invert_spd_blocks_with_fallback(
    S_blocks: jnp.ndarray,
    I_batch: jnp.ndarray,
    *,
    L_fallback: jnp.ndarray | None = None,
    U_fallback: jnp.ndarray | None = None,
    inv_fallback: jnp.ndarray | None = None,
    diag_fallback: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Invert batched SPD blocks via Cholesky with guaranteed-SPD finite fallback.

    Pass ``U_fallback`` instead of eager ``L_fallback`` to skip computing the fallback Cholesky
    factorization on the 99.9% fast path where all Schur-Jacobi blocks are SPD and finite.
    """
    sdtype = S_blocks.dtype
    S_sym = jnp.asarray(0.5, dtype=sdtype) * (S_blocks + jnp.swapaxes(S_blocks, -1, -2))
    L_sj = jnp.linalg.cholesky(S_sym)
    ok_sj = jnp.all(jnp.isfinite(L_sj), axis=(-1, -2))

    def _solve_with_l_fb(L_fb: jnp.ndarray) -> jnp.ndarray:
        ok_fb = jnp.all(jnp.isfinite(L_fb), axis=(-1, -2))
        eps = jnp.asarray(1e-7 if sdtype == jnp.float32 else 1e-12, dtype=sdtype)
        if diag_fallback is None:
            diag_src = jnp.abs(jnp.diagonal(S_sym, axis1=-2, axis2=-1))
            diag_fb = jnp.sqrt(
                jnp.where(jnp.isfinite(diag_src), jnp.maximum(diag_src, eps), jnp.asarray(1.0, dtype=sdtype))
            )
        else:
            diag_fb = jnp.where(
                jnp.isfinite(diag_fallback), jnp.maximum(diag_fallback, eps), jnp.asarray(1.0, dtype=sdtype)
            )
        L_safe_fb = jnp.where(ok_fb[:, None, None], L_fb, jax.vmap(jnp.diag)(diag_fb))
        L_use = jnp.where(ok_sj[:, None, None], L_sj, L_safe_fb)
        inv_use = jax.vmap(lambda Lb, Ib: jax.scipy.linalg.cho_solve((Lb, True), Ib))(L_use, I_batch)
        ok_inv = jnp.all(jnp.isfinite(inv_use), axis=(-1, -2))
        if inv_fallback is not None:
            ok_ifb = jnp.all(jnp.isfinite(inv_fallback), axis=(-1, -2))
            inv_safe_fb = jnp.where(ok_ifb[:, None, None], inv_fallback, I_batch)
        else:
            inv_safe_fb = jax.vmap(jnp.diag)(jnp.asarray(1.0, dtype=sdtype) / (diag_fb * diag_fb))
        return jnp.where(ok_inv[:, None, None], inv_use, inv_safe_fb)

    if L_fallback is not None:
        return _solve_with_l_fb(L_fallback)

    inv_raw = jax.vmap(lambda Lb, Ib: jax.scipy.linalg.cho_solve((Lb, True), Ib))(L_sj, I_batch)
    ok_fast = ok_sj & jnp.all(jnp.isfinite(inv_raw), axis=(-1, -2))

    if U_fallback is not None:
        return jax.lax.cond(
            jnp.all(ok_fast),
            lambda _: inv_raw,
            lambda _: _solve_with_l_fb(jnp.linalg.cholesky(U_fallback)),
            None,
        )

    assert inv_fallback is not None
    ok_ifb = jnp.all(jnp.isfinite(inv_fallback), axis=(-1, -2))
    inv_safe_fb = jnp.where(ok_ifb[:, None, None], inv_fallback, I_batch)
    return jnp.where(ok_fast[:, None, None], inv_raw, inv_safe_fb)


def _run_lm_inner_damping_loop(
    solve_step_at_lam,
    apply_and_eval,
    outer: BAOuterState,
    *,
    min_damping: jnp.ndarray,
    max_damping: jnp.ndarray,
    tol_cost: jnp.ndarray,
    tol_step: jnp.ndarray,
    diag_scaling_up: jnp.ndarray,
    diag_scaling_down: jnp.ndarray,
    max_trials: int = 8,
    inclusive_max_damping: bool = False,
    has_aux: bool = False,
) -> BAOuterState:
    """Shared GPU inner LM trust-region damping loop operating on registered PyTree states."""

    def inner_cond(istate: LMInnerState):
        lam_ok = (istate.lam <= max_damping) if inclusive_max_damping else (istate.lam < max_damping)
        return (istate.trial < max_trials) & (~istate.accepted) & lam_ok

    def inner_body(istate: LMInnerState) -> LMInnerState:
        step_out = solve_step_at_lam(istate.lam)
        if has_aux:
            dx_c, dx_pt, pred_red, aux_next = step_out
        else:
            dx_c, dx_pt, pred_red = step_out
            aux_next = istate.aux
        R_try, t_try, p_try, u_try, r_try, w_try, c_try, rm_try = apply_and_eval(
            outer.Rs, outer.ts, outer.pts, outer.cam_u, dx_c, dx_pt
        )
        ok, lam_next, nu_next, conv_next = _lm_step_decision(
            outer.cost, c_try, pred_red, dx_c, dx_pt, istate.lam, istate.nu,
            min_damping=min_damping, max_damping=max_damping,
            tol_cost=tol_cost, tol_step=tol_step,
            diag_scaling_up=diag_scaling_up,
            diag_scaling_down=diag_scaling_down,
        )
        return LMInnerState(
            trial=istate.trial + 1,
            Rs=jnp.where(ok, R_try, istate.Rs),
            ts=jnp.where(ok, t_try, istate.ts),
            pts=jnp.where(ok, p_try, istate.pts),
            cam_u=jnp.where(ok, u_try, istate.cam_u),
            r=jnp.where(ok, r_try, istate.r),
            w=jnp.where(ok, w_try, istate.w),
            cost=jnp.where(ok, c_try, istate.cost),
            rmse=jnp.where(ok, rm_try, istate.rmse),
            lam=lam_next,
            nu=nu_next,
            aux=aux_next,
            accepted=ok,
            converged=conv_next,
        )

    init_inner = LMInnerState(
        trial=jnp.int32(0),
        Rs=outer.Rs,
        ts=outer.ts,
        pts=outer.pts,
        cam_u=outer.cam_u,
        r=outer.r,
        w=outer.w,
        cost=outer.cost,
        rmse=outer.rmse,
        lam=outer.lam,
        nu=outer.nu,
        aux=outer.aux,
        accepted=jnp.asarray(False),
        converged=jnp.asarray(False),
    )
    fin = jax.lax.while_loop(inner_cond, inner_body, init_inner)
    return BAOuterState(
        it=outer.it + 1,
        Rs=fin.Rs,
        ts=fin.ts,
        pts=fin.pts,
        cam_u=fin.cam_u,
        r=fin.r,
        w=fin.w,
        cost=fin.cost,
        rmse=fin.rmse,
        lam=fin.lam,
        nu=fin.nu,
        aux=fin.aux,
        done=(~fin.accepted) | fin.converged,
    )




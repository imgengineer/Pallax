"""Multi-Camera Rig Bundle Adjustment (COLMAP rig_bundle_adjuster)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pallax.solvers.bundle_adjustment as _ba_pkg
from pallax.kernels.buckets import bucket_size, coarse_bucket_size, dummy_spread, pad_array
from pallax.geometry.camera import FAMILY_SLOT, Camera, project_cam_points
from pallax.config import BAConfig
from pallax.geometry.se3 import rodrigues_to_rotmat, se3_compose, se3_transform
from pallax.types import x64_context
from .common import (
    _LOSS_TYPE_TO_ID,
    _PROJ_JAC_XC,
    RigBAResult,
    _analytical_brown_conrady_jac,
    _compute_lm_damping,
    _finalize_lm_step_and_pred_red,
    _invert_damped_v_blocks,
    _invert_spd_blocks_with_fallback,
    _lm_step_decision,
    _pose_jac_from_jxc_prot,
    _project_brown_conrady_fast,
    _robust_loss_and_weight,
    _run_pcg_linear_solve,
    _with_highest_matmul_precision,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _RigOuterCarry:
    """Internal Rig BA outer carry preserving (r, w, nu) across accepted steps."""

    it: jax.Array
    frame_Rs: jax.Array
    frame_ts: jax.Array
    sensor_Rs: jax.Array
    sensor_ts: jax.Array
    pts: jax.Array
    r: jax.Array
    w: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    nu: jax.Array
    done: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _RigInnerCarry:
    """Internal Rig BA inner LM damping trial carry."""

    trial: jax.Array
    frame_Rs: jax.Array
    frame_ts: jax.Array
    sensor_Rs: jax.Array
    sensor_ts: jax.Array
    pts: jax.Array
    r: jax.Array
    w: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    nu: jax.Array
    accepted: jax.Array
    converged: jax.Array


def _rig_obs_residual(Rf, tf, Rs, ts, u_k, X_j, xy_m, df, ds, dX):
    Rf_n = rodrigues_to_rotmat(df[:3]) @ Rf
    tf_n = tf + df[3:]
    Rs_n = rodrigues_to_rotmat(ds[:3]) @ Rs
    ts_n = ts + ds[3:]
    R_cam, t_cam = se3_compose(Rs_n, ts_n, Rf_n, tf_n)
    return project_cam_points(R_cam @ (X_j + dX) + t_cam, u_k) - xy_m


_RIG_OBS_JAC = jax.jacfwd(_rig_obs_residual, argnums=(7, 8, 9))


def _compute_rig_obs_jacobians_batch(
    Rf_m: jnp.ndarray,
    tf_m: jnp.ndarray,
    Rs_m: jnp.ndarray,
    ts_m: jnp.ndarray,
    u_m: jnp.ndarray,
    X_m: jnp.ndarray,
    *,
    is_brown_conrady: bool = False,
    obs_mask: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact closed-form analytical Jacobians ``(J_f, J_s, J_p)`` for Multi-Camera Rig BA.

    For ``Rf' = exp([wf]_x) Rf``, ``tf' = tf + dtf``, ``Rs' = exp([ws]_x) Rs``,
    ``ts' = ts + dts``, ``X' = X + dX``, with ``R_cam = Rs Rf`` and ``t_cam = Rs tf + ts``:
      - ``p_f = Rf X``, ``p_s = Rs (p_f + tf)``, ``X_cam = p_s + ts``
      - ``J_f = (J_xc Rs) [-[p_f]_x, I_3]``, ``J_s = J_xc [-[p_s]_x, I_3]``, ``J_p = J_xc R_cam``.
    """
    p_f = jnp.einsum("mij,mj->mi", Rf_m, X_m)
    p_s = jnp.einsum("mij,mj->mi", Rs_m, p_f + tf_m)
    X_cam = p_s + ts_m
    if obs_mask is not None:
        valid_obs = (obs_mask > 0.5)[:, None]
        X_cam = jnp.where(valid_obs, X_cam, jnp.array([0.0, 0.0, 1.0], dtype=Rf_m.dtype))
        p_f = jnp.where(valid_obs, p_f, jnp.zeros((1, 3), dtype=Rf_m.dtype))
        p_s = jnp.where(valid_obs, p_s, jnp.zeros((1, 3), dtype=Rf_m.dtype))

    if is_brown_conrady:
        J_xc, _ = _analytical_brown_conrady_jac(X_cam, u_m, False)
    else:
        J_xc = jax.vmap(_PROJ_JAC_XC)(X_cam, u_m)

    J_xf = jnp.einsum("mri,mij->mrj", J_xc, Rs_m)
    J_f = _pose_jac_from_jxc_prot(J_xf, p_f)
    J_s = _pose_jac_from_jxc_prot(J_xc, p_s)
    J_p = jnp.einsum("mri,mij->mrj", J_xf, Rf_m)
    return J_f, J_s, J_p


@jax.jit(
    static_argnames=("use_cholesky", "is_brown_conrady"),
    donate_argnames=("fRs_init", "fts_init", "sRs_init", "sts_init", "pts_init"),
)
@_with_highest_matmul_precision
def _run_rig_ba_lm_gpu(
    fRs_init,
    fts_init,
    sRs_init,
    sts_init,
    pts_init,
    cam_u,
    o_f,
    o_s,
    o_c,
    o_p,
    xy_obs,
    obs_mask,
    active_c,
    loss_scale,
    init_damping,
    min_damping,
    max_damping,
    tol_cost,
    max_iterations,
    loss_id,
    use_cholesky: bool,
    is_brown_conrady: bool,
    pcg_max_iters: jnp.ndarray | int = 100,
    tol_step: jnp.ndarray | float = 1e-6,
):
    """Module-level fused LM GPU Multi-Camera Rig BA (direct Schur Cholesky or 6x6 PCG)."""
    dtype = fRs_init.dtype
    N_f = fRs_init.shape[0]
    N_s = sRs_init.shape[0]
    N_p = pts_init.shape[0]
    D_f, D_s = 6 * N_f, 6 * N_s
    D_c = D_f + D_s
    if use_cholesky:
        active_outer = active_c[:, None] * active_c[None, :]
        inactive_diag = jnp.diag(1.0 - active_c)
        eye_f = jnp.eye(N_f, dtype=dtype)
        eye_s = jnp.eye(N_s, dtype=dtype)
    else:
        eye6 = jnp.eye(6, dtype=dtype)
        I6_f = jnp.broadcast_to(eye6, (N_f, 6, 6))
        I6_s = jnp.broadcast_to(eye6, (N_s, 6, 6))
    tol_step_d = jnp.asarray(tol_step, dtype=dtype)
    cost_dtype = jnp.float64 if jax.config.jax_enable_x64 else dtype

    def eval_cost(fR, ft, sR, st, P):
        Rc, tc = se3_compose(sR[o_s], st[o_s], fR[o_f], ft[o_f])
        Xc = se3_transform(Rc, tc, P[o_p])
        obs_active = obs_mask > 0.5
        Xc_safe = jnp.where(obs_active[:, None], Xc, jnp.array([0.0, 0.0, 1.0], dtype=dtype))
        proj = _project_brown_conrady_fast(Xc_safe, cam_u[o_c]) if is_brown_conrady else project_cam_points(Xc_safe, cam_u[o_c])
        obs_ok = obs_active & (Xc[:, 2] > 1e-4) & jnp.all(jnp.isfinite(proj), axis=-1)
        r = jnp.where(obs_ok[:, None], proj - xy_obs, 0.0)
        costs, w = _robust_loss_and_weight(r, obs_ok.astype(obs_mask.dtype), loss_id, loss_scale)
        valid_z = obs_ok | (~obs_active)
        tot = jnp.sum(jnp.where(valid_z, costs, costs + 1e6), dtype=cost_dtype)
        n_ok = jnp.maximum(jnp.sum(obs_ok.astype(cost_dtype), dtype=cost_dtype), jnp.asarray(1.0, dtype=cost_dtype))
        rmse = jnp.sqrt(
            jnp.sum(jnp.sum(r * r, axis=-1) * obs_ok.astype(dtype), dtype=cost_dtype) / n_ok
        ).astype(dtype)
        return r, w, tot, rmse

    init_r, init_w, init_cost, init_rmse = eval_cost(fRs_init, fts_init, sRs_init, sts_init, pts_init)

    def outer_cond(state: _RigOuterCarry):
        return (state.it < max_iterations) & (~state.done)

    def outer_body(state: _RigOuterCarry) -> _RigOuterCarry:
        fR, ft = state.frame_Rs, state.frame_ts
        sR, st = state.sensor_Rs, state.sensor_ts
        P = state.pts
        r, w = state.r, state.w

        Jf, Js, Jp = _compute_rig_obs_jacobians_batch(
            fR[o_f], ft[o_f], sR[o_s], st[o_s], cam_u[o_c], P[o_p],
            is_brown_conrady=is_brown_conrady,
            obs_mask=obs_mask,
        )
        j_lim = jnp.asarray(1e6 if dtype == jnp.float32 else 1e12, dtype=dtype)
        Jf = jnp.clip(jnp.where(jnp.isfinite(Jf), Jf, jnp.asarray(0.0, dtype=dtype)), -j_lim, j_lim)
        Js = jnp.clip(jnp.where(jnp.isfinite(Js), Js, jnp.asarray(0.0, dtype=dtype)), -j_lim, j_lim)
        Jp = jnp.clip(jnp.where(jnp.isfinite(Jp), Jp, jnp.asarray(0.0, dtype=dtype)), -j_lim, j_lim)

        wJp = Jp * w[:, None, None]
        V_blk = jnp.zeros((N_p, 3, 3), dtype=dtype).at[o_p].add(jnp.einsum("mri,mrj->mij", wJp, Jp))
        gp = jnp.zeros((N_p, 3), dtype=dtype).at[o_p].add(jnp.einsum("mri,mr->mi", wJp, r))
        V_diag = jnp.diagonal(V_blk, axis1=-2, axis2=-1)

        wJf = Jf * w[:, None, None]
        wJs = Js * w[:, None, None]
        Uf_blk = jnp.zeros((N_f, 6, 6), dtype=dtype).at[o_f].add(jnp.einsum("mri,mrj->mij", wJf, Jf))
        Us_blk = jnp.zeros((N_s, 6, 6), dtype=dtype).at[o_s].add(jnp.einsum("mri,mrj->mij", wJs, Js))
        gf = jnp.zeros((N_f, 6), dtype=dtype).at[o_f].add(jnp.einsum("mri,mr->mi", wJf, r)).reshape(D_f)
        gs = jnp.zeros((N_s, 6), dtype=dtype).at[o_s].add(jnp.einsum("mri,mr->mi", wJs, r)).reshape(D_s)
        gc = jnp.concatenate([gf, gs], axis=0)
        U_diag = jnp.concatenate(
            [
                jnp.diagonal(Uf_blk, axis1=-2, axis2=-1).reshape(D_f),
                jnp.diagonal(Us_blk, axis1=-2, axis2=-1).reshape(D_s),
            ],
            axis=0,
        )

        if use_cholesky:
            U_ff = jnp.einsum("ij,ikl->ikjl", eye_f, Uf_blk).reshape(D_f, D_f)
            U_ss = jnp.einsum("ij,ikl->ikjl", eye_s, Us_blk).reshape(D_s, D_s)
            U_fs = (
                jnp.zeros((N_f, N_s, 6, 6), dtype=dtype)
                .at[o_f, o_s]
                .add(jnp.einsum("mri,mrj->mij", wJf, Js))
                .transpose(0, 2, 1, 3)
                .reshape(D_f, D_s)
            )
            U_mat = jnp.concatenate(
                [
                    jnp.concatenate([U_ff, U_fs], axis=1),
                    jnp.concatenate([U_fs.T, U_ss], axis=1),
                ],
                axis=0,
            )
            Wf_T = (
                jnp.zeros((N_p, N_f, 6, 3), dtype=dtype)
                .at[o_p, o_f]
                .add(jnp.einsum("mri,mrj->mij", wJf, Jp))
                .reshape(N_p, D_f, 3)
            )
            Ws_T = (
                jnp.zeros((N_p, N_s, 6, 3), dtype=dtype)
                .at[o_p, o_s]
                .add(jnp.einsum("mri,mrj->mij", wJs, Jp))
                .reshape(N_p, D_s, 3)
            )
            W_T = jnp.concatenate([Wf_T, Ws_T], axis=1)
            W_T_mat = jnp.transpose(W_T, (0, 2, 1)).reshape(3 * N_p, D_c)

        def solve_at_lam(lam_val):
            eps_d = jnp.asarray(1e-7 if dtype == jnp.float32 else 1e-9, dtype=dtype)
            Vd, Vinv = _invert_damped_v_blocks(V_blk, V_diag, lam_val, eps_d)
            Vinv_gp = jnp.einsum("pij,pj->pi", Vinv, gp)
            Ud = _compute_lm_damping(U_diag, lam_val, eps_d)

            if use_cholesky:
                W_Vinv_gp = jnp.einsum("pdj,pj->d", W_T, Vinv_gp)
                rhs_c = jnp.where(active_c > 0.5, -(gc - W_Vinv_gp), jnp.asarray(0.0, dtype=dtype))
                WVinv = jnp.einsum("pdi,pij->pdj", W_T, Vinv)
                W_Vinv_WT = jnp.transpose(WVinv, (1, 0, 2)).reshape(D_c, 3 * N_p) @ W_T_mat
                S = jnp.where(active_outer > 0.5, U_mat + jnp.diag(Ud) - W_Vinv_WT, inactive_diag)
                S = 0.5 * (S + S.T)
                L = jnp.linalg.cholesky(S)
                dxc_sol = jax.scipy.linalg.cho_solve((L, True), rhs_c)
                extra_ok = jnp.all(jnp.isfinite(L)) & jnp.all(jnp.isfinite(dxc_sol))
                dxc_raw = jnp.where(extra_ok & (active_c > 0.5), dxc_sol, jnp.zeros_like(dxc_sol))
                WT_dxc = jnp.einsum("pdj,d->pj", W_T, dxc_raw)
                dxp_raw = -jnp.einsum("pij,pj->pi", Vinv, gp + WT_dxc)
                rc_raw = jnp.zeros_like(dxc_raw)
            else:
                we_gp = jnp.einsum("mrj,mj->mr", Jp, Vinv_gp[o_p]) * w[:, None]
                Wgp_f = jnp.zeros((N_f, 6), dtype=dtype).at[o_f].add(jnp.einsum("mri,mr->mi", Jf, we_gp)).reshape(D_f)
                Wgp_s = jnp.zeros((N_s, 6), dtype=dtype).at[o_s].add(jnp.einsum("mri,mr->mi", Js, we_gp)).reshape(D_s)
                rhs_c = jnp.where(
                    active_c > 0.5, -(gc - jnp.concatenate([Wgp_f, Wgp_s], axis=0)), jnp.asarray(0.0, dtype=dtype)
                )

                # 6x6 Cholesky Schur-Jacobi preconditioner with lazy U_fallback Cholesky
                VJ_m = jnp.einsum("mij,mrj->mri", Vinv[o_p], Jp)
                B_m = jnp.einsum("mri,msi->mrs", Jp, VJ_m) * (w * w)[:, None, None]
                Sf_sub = jnp.zeros((N_f, 6, 6), dtype=dtype).at[o_f].add(jnp.einsum("mri,mrs,msj->mij", Jf, B_m, Jf))
                Ss_sub = jnp.zeros((N_s, 6, 6), dtype=dtype).at[o_s].add(jnp.einsum("mri,mrs,msj->mij", Js, B_m, Js))
                Uf_d = Uf_blk + Ud[:D_f].reshape(N_f, 6)[:, :, None] * eye6[None, :, :]
                Us_d = Us_blk + Ud[D_f:].reshape(N_s, 6)[:, :, None] * eye6[None, :, :]

                Uf_sym = 0.5 * (Uf_d + jnp.swapaxes(Uf_d, -1, -2))
                Us_sym = 0.5 * (Us_d + jnp.swapaxes(Us_d, -1, -2))
                Sf_inv = _invert_spd_blocks_with_fallback(
                    Uf_d - Sf_sub,
                    I6_f,
                    U_fallback=Uf_sym,
                    diag_fallback=jnp.sqrt(jnp.maximum(jnp.diagonal(Uf_sym, axis1=-2, axis2=-1), eps_d)),
                )
                Ss_inv = _invert_spd_blocks_with_fallback(
                    Us_d - Ss_sub,
                    I6_s,
                    U_fallback=Us_sym,
                    diag_fallback=jnp.sqrt(jnp.maximum(jnp.diagonal(Us_sym, axis1=-2, axis2=-1), eps_d)),
                )

                def schur_mv(x):
                    xa = jnp.where(active_c > 0.5, x, jnp.asarray(0.0, dtype=dtype))
                    xf, xs = xa[:D_f].reshape(N_f, 6), xa[D_f:].reshape(N_s, 6)
                    u = jnp.einsum("mri,mi->mr", Jf, xf[o_f]) + jnp.einsum("mri,mi->mr", Js, xs[o_s])
                    wu = u * w[:, None]
                    vp = jnp.zeros((N_p, 3), dtype=dtype).at[o_p].add(jnp.einsum("mri,mr->mi", Jp, wu))
                    qp = jnp.einsum("pij,pj->pi", Vinv, vp)
                    diff = wu - jnp.einsum("mrj,mj->mr", Jp, qp[o_p]) * w[:, None]
                    Sxf = jnp.zeros((N_f, 6), dtype=dtype).at[o_f].add(jnp.einsum("mri,mr->mi", Jf, diff)).reshape(D_f)
                    Sxs = jnp.zeros((N_s, 6), dtype=dtype).at[o_s].add(jnp.einsum("mri,mr->mi", Js, diff)).reshape(D_s)
                    Sx = jnp.concatenate([Sxf, Sxs], axis=0) + Ud * xa
                    return jnp.where(active_c > 0.5, Sx, x)

                def precond(v):
                    va = jnp.where(active_c > 0.5, v, jnp.asarray(0.0, dtype=dtype))
                    zf = jnp.einsum("nij,nj->ni", Sf_inv, va[:D_f].reshape(N_f, 6)).reshape(D_f)
                    zs = jnp.einsum("nij,nj->ni", Ss_inv, va[D_f:].reshape(N_s, 6)).reshape(D_s)
                    out = jnp.concatenate([zf, zs], axis=0)
                    return jnp.where(active_c > 0.5, out, jnp.asarray(0.0, dtype=dtype))

                dxc_raw, rc_raw = _run_pcg_linear_solve(
                    schur_mv,
                    precond,
                    rhs_c,
                    active_c,
                    jnp.asarray(1e-5, dtype=dtype),
                    pcg_max_iters,
                    jnp.asarray(1e-26 if dtype == jnp.float32 else 1e-30, dtype=dtype),
                )
                u_dx = (
                    jnp.einsum("mri,mi->mr", Jf, dxc_raw[:D_f].reshape(N_f, 6)[o_f])
                    + jnp.einsum("mri,mi->mr", Js, dxc_raw[D_f:].reshape(N_s, 6)[o_s])
                )
                WT_dxc = jnp.zeros((N_p, 3), dtype=dtype).at[o_p].add(
                    jnp.einsum("mri,mr->mi", Jp, u_dx * w[:, None])
                )
                dxp_raw = -jnp.einsum("pij,pj->pi", Vinv, gp + WT_dxc)
                extra_ok = True

            return _finalize_lm_step_and_pred_red(
                dxc_raw,
                dxp_raw,
                rc_raw,
                active_c,
                gc,
                Ud,
                gp,
                Vd,
                out_dtype=dtype,
                extra_ok=extra_ok,
            )

        diag_up = jnp.asarray(2.0, dtype=dtype)
        diag_dn = jnp.asarray(1.0 / 3.0, dtype=dtype)

        def inner_cond(istate: _RigInnerCarry):
            return (istate.trial < 8) & (~istate.accepted) & (istate.lam < max_damping)

        def inner_body(istate: _RigInnerCarry) -> _RigInnerCarry:
            dxc, dxp, pred_red = solve_at_lam(istate.lam)
            dxf = dxc[:D_f].reshape(N_f, 6)
            dxs = dxc[D_f:].reshape(N_s, 6)
            fR_n = jnp.matmul(rodrigues_to_rotmat(dxf[:, :3]), fR)
            ft_n = ft + dxf[:, 3:]
            sR_n = jnp.matmul(rodrigues_to_rotmat(dxs[:, :3]), sR)
            st_n = st + dxs[:, 3:]
            P_n = P + dxp
            r_new, w_new, c_new_raw, rm_new = eval_cost(fR_n, ft_n, sR_n, st_n, P_n)
            state_ok = (
                jnp.all(jnp.isfinite(fR_n))
                & jnp.all(jnp.isfinite(ft_n))
                & jnp.all(jnp.isfinite(sR_n))
                & jnp.all(jnp.isfinite(st_n))
                & jnp.all(jnp.isfinite(P_n))
            )
            c_new = jnp.where(
                state_ok & jnp.isfinite(c_new_raw),
                c_new_raw,
                jnp.asarray(jnp.inf, dtype=cost_dtype),
            )
            ok, lam_next, nu_next, conv_next = _lm_step_decision(
                state.cost,
                c_new,
                pred_red,
                dxc,
                dxp,
                istate.lam,
                istate.nu,
                min_damping=min_damping,
                max_damping=max_damping,
                tol_cost=tol_cost,
                tol_step=tol_step_d,
                diag_scaling_up=diag_up,
                diag_scaling_down=diag_dn,
            )
            return _RigInnerCarry(
                trial=istate.trial + jnp.int32(1),
                frame_Rs=jnp.where(ok, fR_n, istate.frame_Rs),
                frame_ts=jnp.where(ok, ft_n, istate.frame_ts),
                sensor_Rs=jnp.where(ok, sR_n, istate.sensor_Rs),
                sensor_ts=jnp.where(ok, st_n, istate.sensor_ts),
                pts=jnp.where(ok, P_n, istate.pts),
                r=jnp.where(ok, r_new, istate.r),
                w=jnp.where(ok, w_new, istate.w),
                cost=jnp.where(ok, c_new, istate.cost),
                rmse=jnp.where(ok, rm_new, istate.rmse),
                lam=lam_next,
                nu=nu_next,
                accepted=ok,
                converged=conv_next,
            )

        init_inner = _RigInnerCarry(
            trial=jnp.int32(0),
            frame_Rs=fR,
            frame_ts=ft,
            sensor_Rs=sR,
            sensor_ts=st,
            pts=P,
            r=r,
            w=w,
            cost=state.cost,
            rmse=state.rmse,
            lam=state.lam,
            nu=state.nu,
            accepted=jnp.asarray(False),
            converged=jnp.asarray(False),
        )
        fin_in = jax.lax.while_loop(inner_cond, inner_body, init_inner)
        return _RigOuterCarry(
            it=state.it + jnp.int32(1),
            frame_Rs=fin_in.frame_Rs,
            frame_ts=fin_in.frame_ts,
            sensor_Rs=fin_in.sensor_Rs,
            sensor_ts=fin_in.sensor_ts,
            pts=fin_in.pts,
            r=fin_in.r,
            w=fin_in.w,
            cost=fin_in.cost,
            rmse=fin_in.rmse,
            lam=fin_in.lam,
            nu=fin_in.nu,
            done=(~fin_in.accepted) | fin_in.converged,
        )

    init_outer = _RigOuterCarry(
        it=jnp.int32(0),
        frame_Rs=fRs_init,
        frame_ts=fts_init,
        sensor_Rs=sRs_init,
        sensor_ts=sts_init,
        pts=pts_init,
        r=init_r,
        w=init_w,
        cost=init_cost,
        rmse=init_rmse,
        lam=init_damping,
        nu=jnp.asarray(2.0, dtype=dtype),
        done=jnp.asarray(False),
    )
    fin = jax.lax.while_loop(outer_cond, outer_body, init_outer)
    return fin.frame_Rs, fin.frame_ts, fin.sensor_Rs, fin.sensor_ts, fin.pts, init_rmse, fin.rmse, fin.it


def run_rig_bundle_adjustment(
    frame_Rs_init: np.ndarray,
    frame_ts_init: np.ndarray,
    sensor_Rs_init: np.ndarray,
    sensor_ts_init: np.ndarray,
    pts3d_init: np.ndarray,
    cameras: List[Camera],
    obs_frame_idx: np.ndarray,
    obs_sensor_idx: np.ndarray,
    obs_cam_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    refine_sensor_extrinsics: bool = True,
    ref_sensor_idx: int = 0,
    config: BAConfig | None = None,
) -> RigBAResult:
    """Jointly optimize multi-camera rig frame poses, shared sensor extrinsics, & 3D points on GPU."""
    cfg = config or BAConfig()
    with x64_context(cfg.use_float64):
        return _run_rig_bundle_adjustment_impl(
            frame_Rs_init,
            frame_ts_init,
            sensor_Rs_init,
            sensor_ts_init,
            pts3d_init,
            cameras,
            obs_frame_idx,
            obs_sensor_idx,
            obs_cam_idx,
            obs_pt_idx,
            obs_xy,
            refine_sensor_extrinsics=refine_sensor_extrinsics,
            ref_sensor_idx=ref_sensor_idx,
            cfg=cfg,
        )


def _run_rig_bundle_adjustment_impl(
    frame_Rs_init: np.ndarray,
    frame_ts_init: np.ndarray,
    sensor_Rs_init: np.ndarray,
    sensor_ts_init: np.ndarray,
    pts3d_init: np.ndarray,
    cameras: List[Camera],
    obs_frame_idx: np.ndarray,
    obs_sensor_idx: np.ndarray,
    obs_cam_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    *,
    refine_sensor_extrinsics: bool,
    ref_sensor_idx: int,
    cfg: BAConfig,
) -> RigBAResult:
    dtype = jnp.float64 if (cfg.use_float64 and jax.config.jax_enable_x64) else jnp.float32
    np_dtype = np.float64 if (cfg.use_float64 and jax.config.jax_enable_x64) else np.float32

    N_f = frame_Rs_init.shape[0]
    N_s = sensor_Rs_init.shape[0]
    N_p = pts3d_init.shape[0]
    N_c = len(cameras)
    M = obs_xy.shape[0]

    if N_f == 0 or N_s == 0 or N_p == 0 or N_c == 0 or M == 0:
        return RigBAResult(
            frame_Rs=np.asarray(frame_Rs_init, dtype=np_dtype).copy(),
            frame_ts=np.asarray(frame_ts_init, dtype=np_dtype).copy(),
            sensor_Rs=np.asarray(sensor_Rs_init, dtype=np_dtype).copy(),
            sensor_ts=np.asarray(sensor_ts_init, dtype=np_dtype).copy(),
            pts3d=np.asarray(pts3d_init, dtype=np_dtype).copy(),
            initial_rmse=0.0,
            final_rmse=0.0,
            num_iterations=0,
        )

    # Decoupled coarse bucketing matching standard BA (avoids inflating N_p_b on dense rigs!)
    N_f_b = bucket_size(max(N_f, 1), min_bucket=16)
    N_s_b = coarse_bucket_size(max(N_s, 1), min_bucket=4, factor=4)
    N_c_b = coarse_bucket_size(max(N_c, 1), min_bucket=4, factor=4)
    N_p_b = coarse_bucket_size(max(N_p, 1), min_bucket=512, factor=4)
    M_b = coarse_bucket_size(max(M, 1), min_bucket=2048, factor=4)

    D_f_b, D_s_b = 6 * N_f_b, 6 * N_s_b
    elem_bytes = 8 if dtype == jnp.float64 else 4
    w_t_bytes = N_p_b * (D_f_b + D_s_b) * 3 * elem_bytes
    use_cholesky = (N_f <= _ba_pkg._RIG_CHOLESKY_MAX_FRAMES) and (w_t_bytes <= _ba_pkg._RIG_CHOLESKY_MAX_WT_BYTES)

    active_f = np.ones(6 * N_f, dtype=bool)
    active_f[:6] = False
    active_s = np.ones(6 * N_s, dtype=bool) if refine_sensor_extrinsics else np.zeros(6 * N_s, dtype=bool)
    active_s[6 * ref_sensor_idx : 6 * (ref_sensor_idx + 1)] = False

    # Fixed non-zero sensor baselines already anchor global scale; otherwise anchor
    # the 7th DoF around C_0 on an observed median-baseline frame (not an outlier!).
    has_fixed_sensor_baseline = (
        (not refine_sensor_extrinsics)
        and N_s >= 2
        and float(
            np.max(
                np.linalg.norm(
                    sensor_ts_init - sensor_ts_init[ref_sensor_idx : ref_sensor_idx + 1],
                    axis=-1,
                )
            )
        )
        > 1e-8
    )
    if refine_sensor_extrinsics or not has_fixed_sensor_baseline:
        scale_anchored = False
        if N_f >= 2:
            obs_frames = np.unique(np.asarray(obs_frame_idx, dtype=np.int64))
            cand_frames = obs_frames[(obs_frames >= 1) & (obs_frames < N_f)]
            if cand_frames.size == 0:
                cand_frames = np.arange(1, N_f, dtype=np.int64)
            c0 = -(frame_Rs_init[0].T @ frame_ts_init[0])
            frame_cs = -np.einsum(
                "nji,nj->ni", frame_Rs_init[cand_frames], frame_ts_init[cand_frames]
            )
            scale_vecs = -np.einsum(
                "nij,nj->ni", frame_Rs_init[cand_frames], frame_cs - c0[None, :]
            )
            f_norms = np.linalg.norm(scale_vecs, axis=-1)
            valid_f = np.isfinite(f_norms) & (f_norms > 1e-8)
            if np.any(valid_f):
                v_idx = np.nonzero(valid_f)[0]
                order = v_idx[np.argsort(f_norms[v_idx])]
                med_local = int(order[len(order) // 2])
                best_f = int(cand_frames[med_local])
                dom_ax = int(np.argmax(np.abs(scale_vecs[med_local])))
                active_f[6 * best_f + 3 + dom_ax] = False
                scale_anchored = True
        if not scale_anchored and refine_sensor_extrinsics and N_s >= 2:
            c_ref = -(sensor_Rs_init[ref_sensor_idx].T @ sensor_ts_init[ref_sensor_idx])
            best_s = -1
            best_sn = 0.0
            best_sv = np.zeros(3, dtype=np.float64)
            for s_i in range(N_s):
                if s_i == ref_sensor_idx:
                    continue
                c_si = -(sensor_Rs_init[s_i].T @ sensor_ts_init[s_i])
                sv = -(sensor_Rs_init[s_i] @ (c_si - c_ref))
                sn = float(np.linalg.norm(sv))
                if np.isfinite(sn) and sn > best_sn:
                    best_sn = sn
                    best_s = s_i
                    best_sv = sv
            if best_s >= 0 and best_sn > 1e-8:
                dom_ax = int(np.argmax(np.abs(best_sv)))
                active_s[6 * best_s + 3 + dom_ax] = False
    active_c_b = np.concatenate(
        [
            pad_array(active_f, D_f_b, fill_value=False),
            pad_array(active_s, D_s_b, fill_value=False),
        ],
        axis=0,
    )

    fRs_pad = np.broadcast_to(np.eye(3, dtype=np_dtype), (N_f_b, 3, 3)).copy()
    fRs_pad[:N_f] = frame_Rs_init.astype(np_dtype)
    fts_pad = pad_array(frame_ts_init.astype(np_dtype), N_f_b, fill_value=0.0)
    sRs_pad = np.broadcast_to(np.eye(3, dtype=np_dtype), (N_s_b, 3, 3)).copy()
    sRs_pad[:N_s] = sensor_Rs_init.astype(np_dtype)
    sts_pad = pad_array(sensor_ts_init.astype(np_dtype), N_s_b, fill_value=0.0)
    pts_pad = np.zeros((N_p_b, 3), dtype=np_dtype)
    pts_pad[:, 2] = 1.0
    pts_pad[:N_p] = pts3d_init.astype(np_dtype)
    cam_u_np = np.stack([c.to_unified() for c in cameras], axis=0).astype(np_dtype)
    cam_u_pad = np.repeat(cam_u_np[0:1], N_c_b, axis=0)
    cam_u_pad[:N_c] = cam_u_np

    n_pad = M_b - M
    o_f_pad = np.concatenate([obs_frame_idx.astype(np.int32), dummy_spread(n_pad, N_f, N_f_b)])
    o_s_pad = np.concatenate([obs_sensor_idx.astype(np.int32), dummy_spread(n_pad, N_s, N_s_b)])
    o_c_pad = np.concatenate([obs_cam_idx.astype(np.int32), dummy_spread(n_pad, N_c, N_c_b)])
    o_p_pad = np.concatenate([obs_pt_idx.astype(np.int32), dummy_spread(n_pad, N_p, N_p_b)])
    xy_pad = pad_array(obs_xy.astype(np_dtype), M_b, fill_value=0.0)
    mask_pad = np.zeros(M_b, dtype=np_dtype)
    mask_pad[:M] = 1.0

    is_brown_conrady = bool(
        all(int(round(float(cam_u_np[ci, FAMILY_SLOT]))) == 0 for ci in range(N_c))
    )
    loss_id_np = np.int32(_LOSS_TYPE_TO_ID.get(cfg.loss_type, 1))

    (
        fRs_j,
        fts_j,
        sRs_j,
        sts_j,
        pts_j,
        cam_u_j,
        o_f_j,
        o_s_j,
        o_c_j,
        o_p_j,
        xy_j,
        mask_j,
        active_c_j,
    ) = jax.device_put(
        (
            fRs_pad,
            fts_pad,
            sRs_pad,
            sts_pad,
            pts_pad,
            cam_u_pad,
            o_f_pad,
            o_s_pad,
            o_c_pad,
            o_p_pad,
            xy_pad,
            mask_pad,
            active_c_b.astype(np_dtype),
        )
    )
    fRf, ftf, sRf, stf, Pf, init_rmse_h, final_rmse_h, iters_h = jax.device_get(
        _run_rig_ba_lm_gpu(
            fRs_j,
            fts_j,
            sRs_j,
            sts_j,
            pts_j,
            cam_u_j,
            o_f_j,
            o_s_j,
            o_c_j,
            o_p_j,
            xy_j,
            mask_j,
            active_c_j,
            np_dtype(cfg.loss_scale),
            np_dtype(cfg.init_damping),
            np_dtype(cfg.min_damping),
            np_dtype(cfg.max_damping),
            np_dtype(cfg.tol_cost),
            np.int32(cfg.max_iterations),
            loss_id_np,
            use_cholesky,
            is_brown_conrady,
            np.int32(cfg.pcg_max_iters),
            np_dtype(cfg.tol_step),
        )
    )

    return RigBAResult(
        frame_Rs=np.asarray(fRf, dtype=np.float64)[:N_f],
        frame_ts=np.asarray(ftf, dtype=np.float64)[:N_f],
        sensor_Rs=np.asarray(sRf, dtype=np.float64)[:N_s],
        sensor_ts=np.asarray(stf, dtype=np.float64)[:N_s],
        pts3d=np.asarray(Pf, dtype=np.float64)[:N_p],
        initial_rmse=float(init_rmse_h),
        final_rmse=float(final_rmse_h),
        num_iterations=int(iters_h),
    )

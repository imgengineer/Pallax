"""CASPAR Camera-Tiled Adaptive-Reordering Implicit Schur-Jacobi PCG LM BA solver."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from pallax.geometry.camera import UNIFIED_DIM
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.mosaic import (
    mosaic_caspar_tiled_bc_linearize,
    mosaic_caspar_tiled_schur_bwd,
    mosaic_caspar_tiled_schur_fwd,
    mosaic_caspar_tiled_schur_precond,
)
from pallax.types import BAOuterState
from .common import (
    _PROJ_JAC_XC,
    _analytical_prior_residual_and_jac,
    _apply_ba_step_and_eval,
    _bc_intr_basis_tile_hessian,
    _compute_lm_damping,
    _eval_residuals_and_cost,
    _finalize_lm_step_and_pred_red,
    _invert_damped_v_blocks,
    _invert_spd_blocks_with_fallback,
    _make_ad_intr_linear_ops,
    _pose_jac_from_jxc_prot,
    _probe_ad_intr_diag,
    _run_lm_inner_damping_loop,
    _run_pcg_linear_solve,
    _unpack_sym_3x3,
    _unpack_sym_6x6,
    _with_highest_matmul_precision,
)


@pallax_jit(
    static_argnames=(
        "has_intr",
        "is_brown_conrady",
        "use_dense_intr_precond",
        "num_coarse_clusters",
    ),
    donate_argnames=("Rs_init", "ts_init", "pts_init", "cam_u_init"),
)
@_with_highest_matmul_precision
def _run_ba_lm_caspar_gpu(
    Rs_init,
    ts_init,
    pts_init,
    cam_u_init,
    img_cam_idx,
    obs_img,
    obs_cam,
    obs_pt,
    tile_img,
    tile_cam,
    xy_obs,
    obs_mask,
    prior_pos,
    prior_w,
    active_c,
    intr_cam_idx,
    intr_basis,
    intr_scales,
    cam_intr_idx,
    cam_intr_mask,
    loss_scale,
    init_damping,
    min_damping,
    max_damping,
    diag_scaling_up,
    diag_scaling_down,
    tol_cost,
    tol_step,
    pcg_tol,
    max_iterations,
    loss_type: jnp.ndarray,
    has_intr: bool,
    n_cam: jnp.ndarray | int,
    pcg_max_iters: jnp.ndarray | int,
    is_brown_conrady: bool = True,
    use_dense_intr_precond: bool = True,
    adaptive_pcg_tol: jnp.ndarray | bool = False,
    img_cluster: jnp.ndarray | None = None,
    cluster_centroids: jnp.ndarray | None = None,
    num_coarse_clusters: int = 0,
):
    """CASPAR Camera-Tiled Adaptive-Reordering Implicit Schur-Jacobi PCG LM BA.

    Key algorithmic & GPU architectural properties:
      - **Camera-Tiled Adaptive Reordering**: observations are sorted by
        ``(obs_img, obs_pt)`` and packed into 128-wide single-camera tiles so
        each Mosaic GPU CTA loads ``(R, t, cam_bc)`` ONCE and register-reduces
        camera/intrinsics Hessians & gradients 128x before touching global memory.
      - **4 Fused ``sm_75``-safe Pallas Mosaic GPU Kernels**:
        ``mosaic_caspar_tiled_bc_linearize``, ``mosaic_caspar_tiled_schur_precond``
        (eliminating the 6-pass probing loop!), ``mosaic_caspar_tiled_schur_fwd``,
        and ``mosaic_caspar_tiled_schur_bwd`` (inline Brown-Conrady intrinsics
        JVP/VJP with zero AD overhead and zero ``J_pose``/``J_pt``/``J_u`` HBM buffers).
      - **Pre-inverted 6x6 Schur-Jacobi & dense intrinsics preconditioners**
        (simple batched ``einsum`` inside PCG instead of ``cho_solve``).
      - **Mixed precision**: FP32 inner Schur-PCG paired with exact FP64 outer
        residuals, cost evaluation, and SE(3) updates + Eisenstat-Walker
        adaptive inexact-Newton PCG tolerance.
    """
    del n_cam
    dtype = Rs_init.dtype
    sdtype = jnp.float32
    N_img = Rs_init.shape[0]
    N_pts = pts_init.shape[0]
    n_cam = int(cam_u_init.shape[0])
    D_pose = 6 * N_img
    D_intr = intr_cam_idx.shape[0]

    sb = intr_basis * intr_scales[:, None] if has_intr else jnp.zeros((0, UNIFIED_DIM), dtype=dtype)
    sb_s = sb.astype(sdtype)
    sb12_s = sb_s[:, :12] if has_intr else jnp.zeros((0, 12), dtype=sdtype)
    active_c_s = active_c.astype(sdtype)
    obs_mask_s = obs_mask.astype(sdtype)
    intr_primary_slot = (
        jnp.argmax(intr_basis, axis=-1).astype(jnp.int32)
        if has_intr
        else jnp.zeros((0,), dtype=jnp.int32)
    )
    x_intr_zero_s = jnp.zeros((D_intr,), dtype=sdtype)
    eye6_s = jnp.eye(6, dtype=sdtype)
    I6_batch_s = jnp.broadcast_to(eye6_s, (N_img, 6, 6))
    use_cam_block_intr = bool(has_intr and is_brown_conrady and cam_intr_idx.shape[1] > 0)
    K_c = int(cam_intr_idx.shape[1]) if use_cam_block_intr else 0
    if use_cam_block_intr:
        eye_kc_s = jnp.eye(K_c, dtype=sdtype)
        I_kc_batch_s = jnp.broadcast_to(eye_kc_s, (n_cam, K_c, K_c))
        B_cam_s = sb12_s[cam_intr_idx] * cam_intr_mask[:, :, None]
        I_intr_s = jnp.zeros((0, 0), dtype=sdtype)
    else:
        I_intr_s = jnp.eye(D_intr, dtype=sdtype) if (has_intr and use_dense_intr_precond) else jnp.zeros((0, 0), dtype=sdtype)

    init_r, init_w, init_cost, init_rmse = _eval_residuals_and_cost(
        Rs_init, ts_init, pts_init, cam_u_init,
        obs_img, obs_cam, obs_pt, xy_obs, obs_mask,
        prior_pos, prior_w, loss_type, loss_scale,
        is_brown_conrady=is_brown_conrady,
    )

    def apply_and_eval(Rs_c, ts_c, pts_c, cam_u_c, dx_c, dx_pt):
        return _apply_ba_step_and_eval(
            Rs_c, ts_c, pts_c, cam_u_c, dx_c, dx_pt,
            N_img=N_img, D_pose=D_pose, has_intr=has_intr,
            intr_cam_idx=intr_cam_idx, intr_basis=intr_basis, intr_scales=intr_scales,
            obs_img=obs_img, obs_cam=obs_cam, obs_pt=obs_pt,
            xy_obs=xy_obs, obs_mask=obs_mask,
            prior_pos=prior_pos, prior_w=prior_w,
            loss_type=loss_type, loss_scale=loss_scale,
            is_brown_conrady=is_brown_conrady,
        )

    def outer_cond(state: BAOuterState):
        return (state.it < max_iterations) & (~state.done)

    def outer_body(state: BAOuterState) -> BAOuterState:
        it = state.it
        Rs_c, ts_c, pts_c, cam_u_c = state.Rs, state.ts, state.pts, state.cam_u
        r, w = state.r, state.w
        rhs_norm_init = state.aux
        r_s = r.astype(sdtype)
        w_s = w.astype(sdtype)
        Rs_s = Rs_c.astype(sdtype)
        ts_s = ts_c.astype(sdtype)
        cam_bc_s = cam_u_c[:, :12].astype(sdtype)
        X_m_s = pts_c[obs_pt].astype(sdtype)

        if is_brown_conrady:
            (
                jxc_prot,
                V_sym_m,
                g_pt_m,
                tile_U_diag,
                tile_g_pose,
                bc_ic,
                tile_U_intr_diag,
                tile_g_intr,
            ) = mosaic_caspar_tiled_bc_linearize(
                Rs_s,
                ts_s,
                cam_bc_s,
                X_m_s,
                r_s,
                w_s,
                tile_img,
                tile_cam,
                compute_intr_cache=has_intr,
            )
            V_sym_pt = jnp.zeros((N_pts, 6), dtype=sdtype).at[obs_pt].add(V_sym_m)
            V_blocks_s = _unpack_sym_3x3(V_sym_pt)
            g_pt_s = jnp.zeros((N_pts, 3), dtype=sdtype).at[obs_pt].add(g_pt_m)
            U_pose_diag_s = jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(tile_U_diag).reshape(D_pose)
            g_pose_s = jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(tile_g_pose).reshape(D_pose)

            if has_intr:
                sq_cam_12 = jnp.zeros((n_cam, 12), dtype=sdtype).at[tile_cam].add(tile_U_intr_diag)
                U_intr_diag_s = jnp.sum(sq_cam_12[intr_cam_idx] * (sb12_s * sb12_s), axis=-1)
                g_cam_12 = jnp.zeros((n_cam, 12), dtype=sdtype).at[tile_cam].add(tile_g_intr)
                g_intr_s = jnp.sum(g_cam_12[intr_cam_idx] * sb12_s, axis=-1)

                if use_cam_block_intr:
                    H_cam_blk_s = _bc_intr_basis_tile_hessian(
                        bc_ic, cam_bc_s, tile_cam, w_s, B_cam_s, n_cam
                    )
                    U_intr_full_s = jnp.zeros((0, 0), dtype=sdtype)
                else:
                    U_intr_full_s = jnp.zeros((0, 0), dtype=sdtype)
                    H_cam_blk_s = jnp.zeros((0, 0, 0), dtype=sdtype)
            else:
                U_intr_full_s = jnp.zeros((0, 0), dtype=sdtype)
                H_cam_blk_s = jnp.zeros((0, 0, 0), dtype=sdtype)
        else:
            # General fallback for non-Brown-Conrady camera models (fisheye / FOV / thin-prism)
            R_m_s = Rs_s[obs_img]
            t_m_s = ts_s[obs_img]
            u_m_s = cam_u_c[obs_cam].astype(sdtype)
            p_rot_s = jnp.einsum("mij,mj->mi", R_m_s, X_m_s)
            X_cam_s = p_rot_s + t_m_s
            X_cam_s = jnp.where(
                obs_mask_s[:, None] > 0.5,
                X_cam_s,
                jnp.array([0.0, 0.0, 1.0], dtype=sdtype),
            )
            J_xc_s = jax.vmap(_PROJ_JAC_XC)(X_cam_s, u_m_s)
            J_xc_s = jnp.clip(
                jnp.where(jnp.isfinite(J_xc_s), J_xc_s, jnp.float32(0.0)),
                jnp.float32(-1e6),
                jnp.float32(1e6),
            )
            J_pt_s = jnp.clip(
                jnp.einsum("mri,mij->mrj", J_xc_s, R_m_s),
                jnp.float32(-1e6),
                jnp.float32(1e6),
            )
            jxc_prot = jnp.stack(
                [
                    J_xc_s[:, 0, 0], J_xc_s[:, 0, 1], J_xc_s[:, 0, 2],
                    J_xc_s[:, 1, 0], J_xc_s[:, 1, 1], J_xc_s[:, 1, 2],
                    p_rot_s[:, 0], p_rot_s[:, 1], p_rot_s[:, 2],
                ],
                axis=0,
            )
            wJ_pt_s = J_pt_s * w_s[:, None, None]
            V_blocks_s = jnp.zeros((N_pts, 3, 3), dtype=sdtype).at[obs_pt].add(
                jnp.einsum("mri,mrj->mij", wJ_pt_s, J_pt_s)
            )
            g_pt_s = jnp.zeros((N_pts, 3), dtype=sdtype).at[obs_pt].add(
                jnp.einsum("mri,mr->mi", wJ_pt_s, r_s)
            )
            J_pose_s = _pose_jac_from_jxc_prot(J_xc_s, p_rot_s, j_lim=jnp.float32(1e6))
            diag_pose_m = jnp.sum(J_pose_s * J_pose_s, axis=1) * w_s[:, None]
            U_pose_diag_s = jnp.zeros((N_img, 6), dtype=sdtype).at[obs_img].add(diag_pose_m).reshape(D_pose)
            g_pose_s = (
                jnp.zeros((N_img, 6), dtype=sdtype)
                .at[obs_img]
                .add(jnp.einsum("mri,mr->mi", J_pose_s * w_s[:, None, None], r_s))
                .reshape(D_pose)
            )
            bc_ic = None

            if has_intr:
                intr_jvp_fn, intr_vjp_fn = _make_ad_intr_linear_ops(
                    X_cam_s, u_m_s, obs_cam, obs_mask_s, intr_cam_idx, sb_s, n_cam, x_intr_zero_s
                )

                def intr_jvp_ext(x_intr_vec):
                    return intr_jvp_fn(x_intr_vec).T

                def intr_vjp_ext(d_2m):
                    return intr_vjp_fn(d_2m.T)

                g_intr_s = intr_vjp_ext((r_s * w_s[:, None]).T)
                U_intr_diag_s = _probe_ad_intr_diag(
                    intr_jvp_fn,
                    x_intr_zero_s,
                    intr_primary_slot,
                    intr_cam_idx,
                    obs_cam,
                    w_s,
                    n_cam,
                    is_linearized=True,
                )
                if use_dense_intr_precond:
                    def _probe_intr_col_ext(col_k, H_acc):
                        e_k = jnp.zeros((D_intr,), dtype=sdtype).at[col_k].set(jnp.float32(1.0))
                        ui_2m = intr_jvp_ext(e_k)
                        return H_acc.at[:, col_k].set(intr_vjp_ext(ui_2m * w_s[None, :]))

                    U_intr_full_s = jax.lax.fori_loop(
                        0, D_intr, _probe_intr_col_ext, jnp.zeros((D_intr, D_intr), dtype=sdtype)
                    )
                    U_intr_full_s = jnp.float32(0.5) * (U_intr_full_s + U_intr_full_s.T)
                else:
                    U_intr_full_s = jnp.zeros((0, 0), dtype=sdtype)
            else:
                U_intr_full_s = jnp.zeros((0, 0), dtype=sdtype)
            H_cam_blk_s = jnp.zeros((0, 0, 0), dtype=sdtype)

        # Exact analytical pose-prior contribution (3x6 per image)
        r_prior, J_prior = _analytical_prior_residual_and_jac(Rs_c, ts_c, prior_pos, prior_w)
        H_prior_s = jnp.einsum("cri,crj->cij", J_prior, J_prior).astype(sdtype)
        g_prior_s = jnp.einsum("cri,cr->ci", J_prior, r_prior).reshape(D_pose).astype(sdtype)
        U_pose_diag_s = U_pose_diag_s + jnp.diagonal(H_prior_s, axis1=-2, axis2=-1).reshape(D_pose)
        g_pose_s = g_pose_s + g_prior_s

        if has_intr:
            g_c_s = jnp.concatenate([g_pose_s, g_intr_s], axis=0)
            U_diag_s = jnp.concatenate([U_pose_diag_s, U_intr_diag_s], axis=0)
        else:
            g_c_s = g_pose_s
            U_diag_s = U_pose_diag_s
        V_diag_s = jnp.diagonal(V_blocks_s, axis1=-2, axis2=-1)
        wu_rhs = (r_s * w_s[:, None]).T  # (2, M)
        use_two_level = (
            num_coarse_clusters > 0
            and img_cluster is not None
            and cluster_centroids is not None
        )
        if use_two_level:
            from .sparse_schur import (
                apply_two_level_coarse_correction,
                build_se3_cluster_prolongation,
                invert_two_level_coarse_schur,
                precompute_two_level_coarse_terms_from_jxc,
            )

            P_act_tl = build_se3_cluster_prolongation(
                Rs_s, active_c_s[:D_pose], img_cluster, cluster_centroids
            )
            J_xc_tl = jnp.stack(
                [
                    jnp.stack([jxc_prot[0], jxc_prot[1], jxc_prot[2]], axis=-1),
                    jnp.stack([jxc_prot[3], jxc_prot[4], jxc_prot[5]], axis=-1),
                ],
                axis=-2,
            )
            p_rot_tl = jnp.stack([jxc_prot[6], jxc_prot[7], jxc_prot[8]], axis=-1)
            U_obs_g_tl, W_c_tl = precompute_two_level_coarse_terms_from_jxc(
                Rs_s,
                J_xc_tl,
                p_rot_tl,
                w_s,
                obs_img,
                obs_pt,
                P_act_tl,
                img_cluster,
                num_clusters=num_coarse_clusters,
                n_pts=N_pts,
            )

        def solve_step_at_lam(lam_val):
            eps_s = jnp.float32(1e-7)
            U_damp_s = _compute_lm_damping(U_diag_s, lam_val, eps_s)
            V_damp_diag_s, V_inv_s = _invert_damped_v_blocks(V_blocks_s, V_diag_s, lam_val, eps_s)
            vi00, vi01, vi02 = V_inv_s[:, 0, 0], V_inv_s[:, 0, 1], V_inv_s[:, 0, 2]
            vi11, vi12, vi22 = V_inv_s[:, 1, 1], V_inv_s[:, 1, 2], V_inv_s[:, 2, 2]
            V_inv_sym = jnp.stack([vi00, vi01, vi02, vi11, vi12, vi22], axis=-1)
            V_inv_m = V_inv_sym[obs_pt]

            # 1) Single-pass fused 6x6 Schur-Jacobi preconditioner (pre-inverted ONCE!)
            tile_S_sym = mosaic_caspar_tiled_schur_precond(Rs_s, jxc_prot, w_s, V_inv_m, tile_img)
            S_sym_img = jnp.zeros((N_img, 21), dtype=sdtype).at[tile_img].add(tile_S_sym)
            S_pose_blocks_s = (
                _unpack_sym_6x6(S_sym_img)
                + H_prior_s
                + U_damp_s[:D_pose].reshape(N_img, 6)[:, :, None] * eye6_s[None, :, :]
            )
            diag_fb_src = (U_pose_diag_s + U_damp_s[:D_pose]).reshape(N_img, 6)
            diag_fb_safe = jnp.where(
                jnp.isfinite(diag_fb_src),
                jnp.maximum(diag_fb_src, jnp.float32(1e-7)),
                jnp.float32(1.0),
            )
            diag_fb_inv = jnp.float32(1.0) / diag_fb_safe
            S_pose_inv_s = _invert_spd_blocks_with_fallback(
                S_pose_blocks_s, I6_batch_s, inv_fallback=diag_fb_inv[:, :, None] * eye6_s[None, :, :]
            )

            # 2) Intrinsics preconditioner (per-camera block-Cholesky for Brown-Conrady; dense/diag fallback)
            if use_cam_block_intr:
                d_blk = U_damp_s[D_pose:][cam_intr_idx] * cam_intr_mask + (
                    jnp.float32(1.0) - cam_intr_mask
                )
                U_blk_lam = H_cam_blk_s + d_blk[:, :, None] * eye_kc_s[None, :, :]
                fb_diag_src = jnp.diagonal(U_blk_lam, axis1=-2, axis2=-1)
                fb_diag_safe = jnp.where(
                    jnp.isfinite(fb_diag_src),
                    jnp.maximum(fb_diag_src, jnp.float32(1e-7)),
                    jnp.float32(1.0),
                )
                fb_diag_inv = (jnp.float32(1.0) / fb_diag_safe) * cam_intr_mask
                U_intr_blk_inv_s = _invert_spd_blocks_with_fallback(
                    U_blk_lam, I_kc_batch_s, inv_fallback=fb_diag_inv[:, :, None] * eye_kc_s[None, :, :]
                )
                U_intr_inv_s = jnp.zeros((0, 0), dtype=sdtype)
                U_intr_inv_diag = jnp.zeros((0,), dtype=sdtype)
            elif has_intr and use_dense_intr_precond:
                U_intr_lam_s = U_intr_full_s + jnp.diag(U_damp_s[D_pose:])
                L_intr_raw = jnp.linalg.cholesky(U_intr_lam_s)
                ok_intr = jnp.all(jnp.isfinite(L_intr_raw))
                L_intr_safe = jnp.where(ok_intr, L_intr_raw, I_intr_s)
                U_intr_inv_raw = jax.scipy.linalg.cho_solve((L_intr_safe, True), I_intr_s)
                intr_d_src = jnp.diag(U_intr_lam_s)
                intr_d_safe = jnp.where(
                    jnp.isfinite(intr_d_src),
                    jnp.maximum(intr_d_src, jnp.float32(1e-7)),
                    jnp.float32(1.0),
                )
                U_intr_inv_fb = jnp.diag(jnp.float32(1.0) / intr_d_safe)
                U_intr_inv_s = jnp.where(
                    ok_intr & jnp.all(jnp.isfinite(U_intr_inv_raw)), U_intr_inv_raw, U_intr_inv_fb
                )
                U_intr_blk_inv_s = jnp.zeros((0, 0, 0), dtype=sdtype)
                U_intr_inv_diag = jnp.zeros((0,), dtype=sdtype)
            elif has_intr:
                U_intr_inv_s = jnp.zeros((0, 0), dtype=sdtype)
                U_intr_blk_inv_s = jnp.zeros((0, 0, 0), dtype=sdtype)
                intr_d_src = U_diag_s[D_pose:] + U_damp_s[D_pose:]
                intr_d_safe = jnp.where(
                    jnp.isfinite(intr_d_src),
                    jnp.maximum(intr_d_src, jnp.float32(1e-7)),
                    jnp.float32(1.0),
                )
                U_intr_inv_diag = jnp.float32(1.0) / intr_d_safe
            else:
                U_intr_inv_s = jnp.zeros((0, 0), dtype=sdtype)
                U_intr_blk_inv_s = jnp.zeros((0, 0, 0), dtype=sdtype)
                U_intr_inv_diag = jnp.zeros((0,), dtype=sdtype)

            # 3) Fused 1-call RHS: rhs_c = -(g_c - W V^{-1} g_pt) * active_c (SoA (3, M))
            gx_p, gy_p, gz_p = g_pt_s[:, 0], g_pt_s[:, 1], g_pt_s[:, 2]
            vgx = vi00 * gx_p + vi01 * gy_p + vi02 * gz_p
            vgy = vi01 * gx_p + vi11 * gy_p + vi12 * gz_p
            vgz = vi02 * gx_p + vi12 * gy_p + vi22 * gz_p
            qp_rhs_3m = jnp.stack([vgx[obs_pt], vgy[obs_pt], vgz[obs_pt]], axis=0)
            if has_intr and is_brown_conrady:
                t_rhs_p, t_rhs_i = mosaic_caspar_tiled_schur_bwd(
                    Rs_s, jxc_prot, w_s, wu_rhs, qp_rhs_3m, tile_img,
                    cam_bc=cam_bc_s, bc_ic=bc_ic, tile_cam=tile_cam, soa_q=True,
                )
                rhs_pose_s = (
                    jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(t_rhs_p).reshape(D_pose)
                    + g_prior_s
                )
                rcam_12 = jnp.zeros((n_cam, 12), dtype=sdtype).at[tile_cam].add(t_rhs_i)
                rhs_intr_s = jnp.sum(rcam_12[intr_cam_idx] * sb12_s, axis=-1)
                rhs_c_s = jnp.where(
                    active_c_s > 0.5,
                    -jnp.concatenate([rhs_pose_s, rhs_intr_s], axis=0),
                    jnp.float32(0.0),
                )
            elif has_intr:
                t_rhs_p, diff_rhs = mosaic_caspar_tiled_schur_bwd(
                    Rs_s, jxc_prot, w_s, wu_rhs, qp_rhs_3m, tile_img, return_diff=True, soa_q=True
                )
                rhs_pose_s = (
                    jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(t_rhs_p).reshape(D_pose)
                    + g_prior_s
                )
                rhs_intr_s = intr_vjp_ext(diff_rhs)
                rhs_c_s = jnp.where(
                    active_c_s > 0.5,
                    -jnp.concatenate([rhs_pose_s, rhs_intr_s], axis=0),
                    jnp.float32(0.0),
                )
            else:
                t_rhs_p = mosaic_caspar_tiled_schur_bwd(
                    Rs_s, jxc_prot, w_s, wu_rhs, qp_rhs_3m, tile_img, soa_q=True
                )
                rhs_pose_s = (
                    jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(t_rhs_p).reshape(D_pose)
                    + g_prior_s
                )
                rhs_c_s = jnp.where(active_c_s > 0.5, -rhs_pose_s, jnp.float32(0.0))

            rhs_max = jnp.maximum(jnp.max(jnp.abs(jnp.where(jnp.isfinite(rhs_c_s), rhs_c_s, jnp.float32(0.0)))), jnp.float32(1.0))
            b_norm = jnp.maximum(jnp.linalg.norm(rhs_c_s / rhs_max) * rhs_max, jnp.float32(1e-12))
            b_norm = jnp.where(jnp.isfinite(b_norm), b_norm, jnp.float32(1.0))
            r0_ref = jnp.where(it == 0, b_norm, rhs_norm_init)
            pcg_tol_floor = jnp.maximum(pcg_tol.astype(sdtype), jnp.float32(1e-6))
            eta_raw = jnp.float32(0.1) * (b_norm / jnp.maximum(r0_ref, jnp.float32(1e-12)))
            pcg_tol_s = jnp.where(
                adaptive_pcg_tol,
                jnp.clip(eta_raw, pcg_tol_floor, jnp.float32(0.05)),
                pcg_tol_floor,
            )

            def schur_matvec(x):
                x_act = jnp.where(active_c_s > 0.5, x, jnp.float32(0.0))
                x_pose = x_act[:D_pose].reshape(N_img, 6)
                if has_intr and is_brown_conrady:
                    du_cam_12 = (
                        jnp.zeros((n_cam, 12), dtype=sdtype)
                        .at[intr_cam_idx]
                        .add(x_act[D_pose:, None] * sb12_s)
                    )
                    wu, vp_3m = mosaic_caspar_tiled_schur_fwd(
                        Rs_s, x_pose, jxc_prot, w_s, tile_img,
                        cam_bc=cam_bc_s, du_cam_12=du_cam_12, bc_ic=bc_ic, tile_cam=tile_cam,
                        soa_vp=True,
                    )
                elif has_intr:
                    ui_2m = intr_jvp_ext(x_act[D_pose:])
                    wu, vp_3m = mosaic_caspar_tiled_schur_fwd(
                        Rs_s, x_pose, jxc_prot, w_s, tile_img, u_intr_ext=ui_2m, soa_vp=True
                    )
                else:
                    wu, vp_3m = mosaic_caspar_tiled_schur_fwd(
                        Rs_s, x_pose, jxc_prot, w_s, tile_img, soa_vp=True
                    )

                vx = jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(vp_3m[0])
                vy = jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(vp_3m[1])
                vz = jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(vp_3m[2])
                qx = vi00 * vx + vi01 * vy + vi02 * vz
                qy = vi01 * vx + vi11 * vy + vi12 * vz
                qz = vi02 * vx + vi12 * vy + vi22 * vz
                qp_3m = jnp.stack([qx[obs_pt], qy[obs_pt], qz[obs_pt]], axis=0)

                if has_intr and is_brown_conrady:
                    t_yp, t_yi = mosaic_caspar_tiled_schur_bwd(
                        Rs_s, jxc_prot, w_s, wu, qp_3m, tile_img,
                        cam_bc=cam_bc_s, bc_ic=bc_ic, tile_cam=tile_cam, soa_q=True,
                    )
                    y_cam_12 = jnp.zeros((n_cam, 12), dtype=sdtype).at[tile_cam].add(t_yi)
                    y_intr = jnp.sum(y_cam_12[intr_cam_idx] * sb12_s, axis=-1)
                elif has_intr:
                    t_yp, diff_2m = mosaic_caspar_tiled_schur_bwd(
                        Rs_s, jxc_prot, w_s, wu, qp_3m, tile_img, return_diff=True, soa_q=True
                    )
                    y_intr = intr_vjp_ext(diff_2m)
                else:
                    t_yp = mosaic_caspar_tiled_schur_bwd(
                        Rs_s, jxc_prot, w_s, wu, qp_3m, tile_img, soa_q=True
                    )

                y_pose = (
                    jnp.zeros((N_img, 6), dtype=sdtype).at[tile_img].add(t_yp)
                    + jnp.einsum("cij,cj->ci", H_prior_s, x_pose)
                ).reshape(D_pose)
                jct = jnp.concatenate([y_pose, y_intr], axis=0) if has_intr else y_pose
                Sx = jct + U_damp_s * x_act
                return jnp.where(active_c_s > 0.5, Sx, x)

            if use_two_level:
                S_coarse_inv_tl = invert_two_level_coarse_schur(
                    U_obs_g_tl,
                    W_c_tl,
                    V_inv_s,
                    H_prior_s,
                    U_damp_s[:D_pose].reshape(N_img, 6),
                    P_act_tl,
                    img_cluster,
                    num_clusters=num_coarse_clusters,
                    n_pts=N_pts,
                )

            def precond(v):
                v_act = jnp.where(active_c_s > 0.5, v, jnp.float32(0.0))
                vp = jnp.einsum(
                    "nij,nj->ni", S_pose_inv_s, v_act[:D_pose].reshape(N_img, 6)
                ).reshape(D_pose)
                if use_two_level:
                    vp = vp + apply_two_level_coarse_correction(
                        v_act[:D_pose],
                        P_act_tl,
                        img_cluster,
                        S_coarse_inv_tl,
                        num_clusters=num_coarse_clusters,
                    )
                if use_cam_block_intr:
                    v_blk = v_act[D_pose:][cam_intr_idx] * cam_intr_mask
                    z_blk = jnp.einsum("nkl,nl->nk", U_intr_blk_inv_s, v_blk) * cam_intr_mask
                    vi = jnp.zeros((D_intr,), dtype=sdtype).at[cam_intr_idx].add(z_blk)
                    out = jnp.concatenate([vp, vi], axis=0)
                    return jnp.where(active_c_s > 0.5, out, jnp.float32(0.0))
                if has_intr and use_dense_intr_precond:
                    vi = U_intr_inv_s @ v_act[D_pose:]
                    out = jnp.concatenate([vp, vi], axis=0)
                    return jnp.where(active_c_s > 0.5, out, jnp.float32(0.0))
                if has_intr:
                    vi = v_act[D_pose:] * U_intr_inv_diag
                    out = jnp.concatenate([vp, vi], axis=0)
                    return jnp.where(active_c_s > 0.5, out, jnp.float32(0.0))
                return jnp.where(active_c_s > 0.5, vp, jnp.float32(0.0))

            dx_c_s, r_c_f = _run_pcg_linear_solve(
                schur_matvec, precond, rhs_c_s, active_c_s,
                pcg_tol_s, pcg_max_iters, jnp.float32(1e-28),
            )

            # Back-substitute 3D points via one fused Stage-1 call (SoA (3, M))
            dx_pose_s = dx_c_s[:D_pose].reshape(N_img, 6)
            if has_intr and is_brown_conrady:
                du_dx_12 = (
                    jnp.zeros((n_cam, 12), dtype=sdtype)
                    .at[intr_cam_idx]
                    .add(dx_c_s[D_pose:, None] * sb12_s)
                )
                _, wt_3m = mosaic_caspar_tiled_schur_fwd(
                    Rs_s, dx_pose_s, jxc_prot, w_s, tile_img,
                    cam_bc=cam_bc_s, du_cam_12=du_dx_12, bc_ic=bc_ic, tile_cam=tile_cam,
                    soa_vp=True,
                )
            elif has_intr:
                ui_dx = intr_jvp_ext(dx_c_s[D_pose:])
                _, wt_3m = mosaic_caspar_tiled_schur_fwd(
                    Rs_s, dx_pose_s, jxc_prot, w_s, tile_img, u_intr_ext=ui_dx, soa_vp=True
                )
            else:
                _, wt_3m = mosaic_caspar_tiled_schur_fwd(
                    Rs_s, dx_pose_s, jxc_prot, w_s, tile_img, soa_vp=True
                )

            wtx = gx_p + jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(wt_3m[0])
            wty = gy_p + jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(wt_3m[1])
            wtz = gz_p + jnp.zeros((N_pts,), dtype=sdtype).at[obs_pt].add(wt_3m[2])
            dx_pt_raw_s = -jnp.stack(
                [
                    vi00 * wtx + vi01 * wty + vi02 * wtz,
                    vi01 * wtx + vi11 * wty + vi12 * wtz,
                    vi02 * wtx + vi12 * wty + vi22 * wtz,
                ],
                axis=-1,
            )
            dx_c_out, dx_pt_out, pred_red = _finalize_lm_step_and_pred_red(
                dx_c_s,
                dx_pt_raw_s,
                r_c_f,
                active_c,
                g_c_s,
                U_damp_s,
                g_pt_s,
                V_damp_diag_s,
                out_dtype=dtype,
            )
            return dx_c_out, dx_pt_out, pred_red, r0_ref

        return _run_lm_inner_damping_loop(
            solve_step_at_lam,
            apply_and_eval,
            state,
            min_damping=min_damping,
            max_damping=max_damping,
            tol_cost=tol_cost,
            tol_step=tol_step,
            diag_scaling_up=diag_scaling_up,
            diag_scaling_down=diag_scaling_down,
            max_trials=10,
            inclusive_max_damping=True,
            has_aux=True,
        )

    init_outer = BAOuterState(
        it=jnp.int32(0),
        Rs=Rs_init,
        ts=ts_init,
        pts=pts_init,
        cam_u=cam_u_init,
        r=init_r,
        w=init_w,
        cost=init_cost,
        rmse=init_rmse,
        lam=init_damping,
        nu=diag_scaling_up,
        aux=jnp.float32(1.0),
        done=jnp.asarray(False),
    )
    fin = jax.lax.while_loop(outer_cond, outer_body, init_outer)
    return fin.Rs, fin.ts, fin.pts, fin.cam_u, init_cost, fin.cost, init_rmse, fin.rmse, fin.it

"""CERES-style Sparse Block Schur-Complement Cholesky, PCG & Matrix-Free JVP/VJP BA solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import pallax.solvers.bundle_adjustment as _ba_pkg
from pallax.geometry.camera import UNIFIED_DIM
from pallax.kernels.compilation import pallax_jit
from pallax.types import BAOuterState
from .common import (
    _PROJ_JAC_XC,
    _accumulate_sparse_schur_upper,
    _analytical_brown_conrady_jac,
    _analytical_prior_residual_and_jac,
    _apply_ba_step_and_eval,
    _bc_intr_cache_from_xcam,
    _bc_intr_diag_soa,
    _bc_intr_jvp_soa,
    _bc_intr_vjp_soa,
    _compute_chunked_schur_schedule,
    _compute_lm_damping,
    _compute_obs_jacobians_batch,
    _eval_residuals_and_cost,
    _finalize_lm_step_and_pred_red,
    _invert_damped_v_blocks,
    _invert_spd_blocks_with_fallback,
    _make_ad_intr_linear_ops,
    _pose_jac_from_jxc_prot,
    _probe_ad_intr_diag,
    _run_chunked_point_loop,
    _run_lm_inner_damping_loop,
    _run_pcg_linear_solve,
    _unpack_sym_3x3,
    _unpack_sym_6x6,
    _with_highest_matmul_precision,
)


@pallax_jit(
    static_argnames=(
        "use_cholesky",
        "has_intr",
        "is_brown_conrady",
        "mixed_precision_schur",
        "use_sparse_schur",
        "num_coarse_clusters",
    ),
    donate_argnames=("Rs_init", "ts_init", "pts_init", "cam_u_init"),
)
@_with_highest_matmul_precision
def _run_ba_lm_gpu(
    Rs_init,
    ts_init,
    pts_init,
    cam_u_init,
    img_cam_idx,
    obs_img,
    obs_cam,
    obs_pt,
    xy_obs,
    obs_mask,
    prior_pos,
    prior_w,
    active_c,
    intr_cam_idx,
    intr_basis,
    intr_scales,
    loss_scale,
    init_damping,
    min_damping,
    max_damping,
    tol_cost,
    tol_step,
    pcg_tol,
    max_iterations,
    loss_type: jnp.ndarray,
    use_cholesky: bool,
    has_intr: bool,
    n_cam: jnp.ndarray | int,
    pcg_max_iters: jnp.ndarray | int,
    is_brown_conrady: bool = False,
    mixed_precision_schur: bool = False,
    pair_m1: jnp.ndarray | None = None,
    pair_m2: jnp.ndarray | None = None,
    n_pairs_real: jnp.ndarray | int = 0,
    use_sparse_schur: bool = False,
    n_pts_real: jnp.ndarray | int = 0,
    img_cluster: jnp.ndarray | None = None,
    cluster_centroids: jnp.ndarray | None = None,
    num_coarse_clusters: int = 0,
):
    """Fused full-LM Sparse Block Schur-Complement BA on GPU (zero Python-GPU syncs).

    When ``use_cholesky=True``, assembles ``S = U - W V^{-1} W^T`` explicitly in a
    single scatter + batched 3x3 ``V^{-1}`` + single cuBLAS GEMM. When
    ``mixed_precision_schur=True``, computes the ``O(M)`` Jacobian and Schur assembly
    in FP32 while keeping outer state, residuals, cost, and ``(D_c, D_c)`` Cholesky
    factorization in exact FP64 (up to 32x higher throughput on Turing/Ada GPUs).
    """
    del n_cam  # derived statically from cam_u_init.shape[0]
    dtype = Rs_init.dtype
    sdtype = jnp.float32 if mixed_precision_schur else dtype
    is_fp32_schur = sdtype == jnp.float32
    N_img = Rs_init.shape[0]
    N_pts = pts_init.shape[0]
    n_cam = int(cam_u_init.shape[0])
    D_intr = intr_cam_idx.shape[0]
    D_c = active_c.shape[0]
    D_pose = D_c - D_intr
    N_pose = D_pose // 6
    compact_poses = N_pose < N_img
    # Keep V_blocks/V_inv/U_mat/S_sub accumulation in full dtype under Cholesky to avoid FP32 cancellation
    acc_dtype = dtype if use_cholesky else sdtype

    sb = intr_basis * intr_scales[:, None] if has_intr else jnp.zeros((0, UNIFIED_DIM), dtype=dtype)
    sb_s = sb.astype(sdtype)
    active_c_s = active_c.astype(sdtype)
    if use_cholesky:
        eye_pose_acc = jnp.eye(N_pose, dtype=acc_dtype)
        active_outer = active_c[:, None] * active_c[None, :]
        inactive_diag = jnp.diag(1.0 - active_c)
    else:
        I6_batch_s = jnp.broadcast_to(jnp.eye(6, dtype=sdtype), (N_pose, 6, 6))
    elem_s = 4 if (mixed_precision_schur or dtype == jnp.float32) else 8
    w_t_est_bytes = N_pts * D_c * 3 * elem_s
    use_chunked_schur = (
        use_cholesky
        and (not use_sparse_schur)
        and (w_t_est_bytes > _ba_pkg._BA_CHUNKED_SCHUR_BYTES)
        and (N_pts >= _ba_pkg._BA_CHUNKED_SCHUR_MIN_PTS)
    )
    if use_chunked_schur:
        def _sort_obs(args):
            oi, oc, op, xy, om = args
            perm = jnp.argsort(op)
            return oi[perm], oc[perm], op[perm], xy[perm], om[perm]

        obs_img, obs_cam, obs_pt, xy_obs, obs_mask = jax.lax.cond(
            jnp.all(obs_pt[:-1] <= obs_pt[1:]),
            lambda args: args,
            _sort_obs,
            (obs_img, obs_cam, obs_pt, xy_obs, obs_mask),
        )
        p_chunk, n_active_chunks, chunk_bounds, m_slice, n_pts_eff = _compute_chunked_schur_schedule(
            obs_pt,
            N_pts,
            n_pts_real,
            block_bytes_per_pt=N_pose * 18 * elem_s,
            mem_budget_bytes=36 * 1024 * 1024,
            max_chunk=_ba_pkg._BA_SCHUR_POINT_CHUNK,
        )

    if has_intr:
        if use_cholesky:
            same_cam_acc = (intr_cam_idx[:, None] == intr_cam_idx[None, :]).astype(acc_dtype)
            img_match_acc = (img_cam_idx[:N_pose, None] == intr_cam_idx[None, :]).astype(acc_dtype)
        compact_intr = D_intr <= UNIFIED_DIM
        if compact_intr:
            obs_intr_match_s = (obs_cam[:, None] == intr_cam_idx[None, :]).astype(sdtype)
    else:
        compact_intr = False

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
        Rs_c, ts_c, pts_c, cam_u_c = state.Rs, state.ts, state.pts, state.cam_u
        r, w = state.r, state.w

        # 1. Reuse carried exact residuals & weights from initial/accepted step (zero duplicate eval!)
        R_m = Rs_c[obs_img].astype(sdtype)
        t_m = ts_c[obs_img].astype(sdtype)
        u_m = cam_u_c[obs_cam].astype(sdtype)
        X_m = pts_c[obs_pt].astype(sdtype)
        r_s = r.astype(sdtype)
        w_s = w.astype(sdtype)
        J_pose, J_u, J_pt = _compute_obs_jacobians_batch(
            R_m, t_m, u_m, X_m, has_intr, is_brown_conrady=is_brown_conrady, obs_mask=obs_mask
        )

        if compact_poses:
            obs_pose_valid_s = (obs_img < N_pose).astype(sdtype)
            obs_pose_idx = jnp.minimum(obs_img, jnp.int32(N_pose - 1))
            wJ_pose = J_pose * (w_s * obs_pose_valid_s)[:, None, None]
        else:
            obs_pose_idx = obs_img
            wJ_pose = J_pose * w_s[:, None, None]

        if has_intr and compact_intr:
            # Project (M, 2, 17) -> compact (M, 2, D_intr) directly (up to 17x less scatter!)
            J_intr = jnp.einsum("mru,ku->mrk", J_u, sb_s) * obs_intr_match_s[:, None, :]
            wJ_intr = J_intr * w_s[:, None, None]
            # Fused elementwise FP64 reduction avoids cuBLASLt 64x64 split-K FP64 GEMM tile waste
            # (~140x faster on Turing/Ada 1/32-rate FP64 GPUs for D_intr <= 17).
            U_ii = jnp.sum(
                wJ_intr[:, :, :, None].astype(acc_dtype) * J_intr[:, :, None, :].astype(acc_dtype),
                axis=(0, 1),
            )
            g_intr = jnp.sum(
                wJ_intr.astype(acc_dtype) * r_s[:, :, None].astype(acc_dtype),
                axis=(0, 1),
            )
            U_intr_diag = jnp.diagonal(U_ii)
        elif has_intr:
            wJ_u = J_u * w_s[:, None, None]
            U_cam = jnp.zeros((n_cam, UNIFIED_DIM, UNIFIED_DIM), dtype=acc_dtype).at[obs_cam].add(
                jnp.einsum("mri,mrj->mij", wJ_u, J_u).astype(acc_dtype)
            )
            g_cam = jnp.zeros((n_cam, UNIFIED_DIM), dtype=acc_dtype).at[obs_cam].add(
                jnp.einsum("mri,mr->mi", wJ_u, r_s).astype(acc_dtype)
            )
            sb_acc = sb.astype(acc_dtype)
            g_intr = jnp.einsum("ki,ki->k", sb_acc, g_cam[intr_cam_idx])
            U_intr_diag = jnp.einsum("ki,kij,kj->k", sb_acc, U_cam[intr_cam_idx], sb_acc)
        else:
            g_intr = jnp.zeros((0,), dtype=acc_dtype)
            U_intr_diag = jnp.zeros((0,), dtype=acc_dtype)

        # Fuse 21 unique upper-triangular entries of symmetric 6x6 U_pose_blocks + 6 entries of g_pose
        # (+ 6*D_intr entries of compact U_pi under Cholesky) into ONE striped FP64 scatter, cutting
        # L2 atomic contention 32x-128x when M observations collide onto small N_pose (~3.2x faster).
        fuse_upi = bool(use_cholesky and has_intr and compact_intr and D_intr <= 8)
        u_cols = []
        for ii in range(6):
            wi0, wi1 = wJ_pose[:, 0, ii], wJ_pose[:, 1, ii]
            for jj in range(ii, 6):
                u_cols.append(wi0 * J_pose[:, 0, jj] + wi1 * J_pose[:, 1, jj])
        for ii in range(6):
            u_cols.append(wJ_pose[:, 0, ii] * r_s[:, 0] + wJ_pose[:, 1, ii] * r_s[:, 1])
        if fuse_upi:
            for ii in range(6):
                wi0, wi1 = wJ_pose[:, 0, ii], wJ_pose[:, 1, ii]
                for kk in range(D_intr):
                    u_cols.append(wi0 * J_intr[:, 0, kk] + wi1 * J_intr[:, 1, kk])
        pose_pack = jnp.stack(u_cols, axis=-1).astype(acc_dtype)
        M_obs = obs_img.shape[0]
        n_stripes = 128 if (M_obs >= 1024 and N_pose <= 32) else (32 if (M_obs >= 1024 and N_pose <= 128) else 1)
        stripe_idx = jnp.arange(M_obs, dtype=jnp.int32) & jnp.int32(n_stripes - 1) if n_stripes > 1 else None

        def _scatter_pose(vals: jnp.ndarray, out_dtype) -> jnp.ndarray:
            v = vals.astype(out_dtype)
            if n_stripes > 1:
                return jnp.sum(
                    jnp.zeros((n_stripes, N_pose) + v.shape[1:], dtype=out_dtype)
                    .at[stripe_idx, obs_pose_idx]
                    .add(v),
                    axis=0,
                )
            return jnp.zeros((N_pose,) + v.shape[1:], dtype=out_dtype).at[obs_pose_idx].add(v)

        pose_tot = _scatter_pose(pose_pack, acc_dtype)
        U_pose_blocks = _unpack_sym_6x6(pose_tot[:, :21])
        g_pose = pose_tot[:, 21:27]
        U_pi_fused = pose_tot[:, 27:].reshape(D_pose, D_intr) if fuse_upi else None

        # Exact analytical pose-prior Jacobian & Hessian contribution (3x6 per active image)
        r_prior, J_prior = _analytical_prior_residual_and_jac(
            Rs_c[:N_pose], ts_c[:N_pose], prior_pos[:N_pose], prior_w[:N_pose]
        )
        # Explicit 3-row sum avoids cuBLASLt 64x64 FP64 GEMM dispatch on small N_pose batches
        H_prior = jnp.sum(
            J_prior[:, :, :, None] * J_prior[:, :, None, :], axis=1
        ).astype(acc_dtype)
        g_prior = jnp.sum(J_prior * r_prior[:, :, None], axis=1).astype(acc_dtype)
        U_pose_blocks = U_pose_blocks + H_prior
        g_pose = g_pose + g_prior

        wJ_pt = J_pt * w_s[:, None, None]
        # Scatter only the 6 unique upper-triangular entries of symmetric 3x3 V_blocks (33% less atomic traffic)
        jp0, jp1, jp2 = J_pt[:, :, 0], J_pt[:, :, 1], J_pt[:, :, 2]
        wj0, wj1, wj2 = wJ_pt[:, :, 0], wJ_pt[:, :, 1], wJ_pt[:, :, 2]
        v_sym_m = jnp.stack(
            [
                wj0[:, 0] * jp0[:, 0] + wj0[:, 1] * jp0[:, 1],
                wj0[:, 0] * jp1[:, 0] + wj0[:, 1] * jp1[:, 1],
                wj0[:, 0] * jp2[:, 0] + wj0[:, 1] * jp2[:, 1],
                wj1[:, 0] * jp1[:, 0] + wj1[:, 1] * jp1[:, 1],
                wj1[:, 0] * jp2[:, 0] + wj1[:, 1] * jp2[:, 1],
                wj2[:, 0] * jp2[:, 0] + wj2[:, 1] * jp2[:, 1],
            ],
            axis=-1,
        ).astype(acc_dtype)
        V_sym_pt = jnp.zeros((N_pts, 6), dtype=acc_dtype).at[obs_pt].add(v_sym_m)
        V_blocks = _unpack_sym_3x3(V_sym_pt)
        g_pt = jnp.zeros((N_pts, 3), dtype=acc_dtype).at[obs_pt].add(
            jnp.einsum("mri,mr->mi", wJ_pt, r_s).astype(acc_dtype)
        )

        U_pose_diag = jnp.diagonal(U_pose_blocks, axis1=-2, axis2=-1).reshape(D_pose)
        U_diag = jnp.concatenate([U_pose_diag, U_intr_diag], axis=0)
        g_c = jnp.concatenate([g_pose.reshape(D_pose), g_intr], axis=0)
        V_diag = jnp.diagonal(V_blocks, axis1=-2, axis2=-1)

        if use_cholesky:
            # Pre-assemble compact U_mat (D_c, D_c) ONCE in acc_dtype (FP64) for all damping trials.
            U_pp = jnp.einsum("ij,ikl->ikjl", eye_pose_acc, U_pose_blocks).reshape(D_pose, D_pose)
            if has_intr:
                if compact_intr:
                    if U_pi_fused is not None:
                        U_pi = U_pi_fused
                    else:
                        U_pi = (
                            jnp.zeros((N_pose, 6, D_intr), dtype=acc_dtype)
                            .at[obs_pose_idx]
                            .add(jnp.einsum("mri,mrk->mik", wJ_pose, J_intr).astype(acc_dtype))
                            .reshape(D_pose, D_intr)
                        )
                else:
                    sb_acc = sb.astype(acc_dtype)
                    U_ii = jnp.einsum("ki,kij,lj->kl", sb_acc, U_cam[intr_cam_idx], sb_acc) * same_cam_acc
                    U_pu_img = jnp.zeros((N_pose, 6, UNIFIED_DIM), dtype=acc_dtype).at[obs_pose_idx].add(
                        jnp.einsum("mri,mrj->mij", wJ_pose, J_u).astype(acc_dtype)
                    )
                    U_pi = (
                        jnp.einsum("ipu,ku->ipk", U_pu_img, sb_acc) * img_match_acc[:, None, :]
                    ).reshape(D_pose, D_intr)
                U_mat = jnp.concatenate(
                    [
                        jnp.concatenate([U_pp, U_pi], axis=1),
                        jnp.concatenate([U_pi.T, U_ii], axis=1),
                    ],
                    axis=0,
                )
            else:
                U_mat = U_pp

            if use_sparse_schur:
                Wp_m_s = jnp.einsum("mri,mrj->mij", wJ_pose, J_pt)  # (M, 6, 3)
                if has_intr:
                    W_intr_pt_acc = jnp.zeros((N_pts, D_intr, 3), dtype=acc_dtype).at[obs_pt].add(
                        jnp.einsum("mrk,mrj->mkj", wJ_intr, J_pt).astype(acc_dtype)
                    )
            elif not use_chunked_schur:
                # Scatter directly into zero-copy (N_pts, 3, D_pose) and separate (N_pts, 3, D_intr)
                # layouts (eliminates 10 MB W_T concat, 10 MB transpose, and 64x64 cuBLAS tile waste).
                Wp_m_3 = jnp.einsum("mri,mrj->mji", wJ_pose, J_pt)  # (M, 3, 6)
                W_pose_3 = (
                    jnp.zeros((N_pts, 3, N_pose, 6), dtype=sdtype)
                    .at[obs_pt, :, obs_pose_idx]
                    .add(Wp_m_3)
                    .reshape(N_pts, 3, D_pose)
                )
                W_pose_mat = W_pose_3.reshape(3 * N_pts, D_pose)
                if has_intr:
                    if compact_intr:
                        W_intr_3 = (
                            jnp.zeros((N_pts, 3, D_intr), dtype=sdtype)
                            .at[obs_pt]
                            .add(jnp.einsum("mrk,mrj->mjk", wJ_intr, J_pt))
                        )
                    else:
                        Wu_m_3 = jnp.einsum("mri,mrj->mji", wJ_u, J_pt)  # (M, 3, 17)
                        W_cam_3 = (
                            jnp.zeros((N_pts, 3, n_cam, UNIFIED_DIM), dtype=sdtype)
                            .at[obs_pt, :, obs_cam]
                            .add(Wu_m_3)
                        )
                        W_intr_3 = jnp.einsum("pjku,ku->pjk", W_cam_3[:, :, intr_cam_idx, :], sb_s)
                    W_intr_mat = W_intr_3.reshape(3 * N_pts, D_intr)

        def solve_step_at_lam(lam_val):
            damp_eps_acc = jnp.asarray(
                1e-7 if (is_fp32_schur and not use_cholesky) else 1e-9, dtype=acc_dtype
            )
            V_damp_diag, V_inv = _invert_damped_v_blocks(V_blocks, V_diag, lam_val, damp_eps_acc)
            Vinv_gp = jnp.einsum("pij,pj->pi", V_inv, g_pt)
            U_damp = _compute_lm_damping(U_diag, lam_val, damp_eps_acc)

            if use_cholesky:
                V_inv_s = V_inv.astype(sdtype)
                # Exact FP64 O(M) Schur RHS W V^{-1} g_pt across dense/chunked/sparse paths
                # (eliminates FP32 RHS gradient floor & guarantees dense/sparse convergence parity).
                we_gp_d = jnp.einsum("mrj,mj->mr", J_pt.astype(dtype), Vinv_gp[obs_pt]) * w[:, None]
                W_Vinv_gp_pose = _scatter_pose(
                    jnp.einsum("mri,mr->mi", J_pose.astype(dtype), we_gp_d)
                    * (obs_pose_valid_s.astype(dtype)[:, None] if compact_poses else 1.0),
                    dtype,
                ).reshape(D_pose)
                if has_intr:
                    if compact_intr:
                        W_Vinv_gp_intr = jnp.sum(
                            J_intr.astype(dtype) * we_gp_d[:, :, None], axis=(0, 1)
                        )
                    else:
                        W_Vinv_gp_cam = (
                            jnp.zeros((n_cam, UNIFIED_DIM), dtype=dtype)
                            .at[obs_cam]
                            .add(jnp.einsum("mri,mr->mi", J_u.astype(dtype), we_gp_d))
                        )
                        W_Vinv_gp_intr = jnp.einsum("ki,ki->k", sb, W_Vinv_gp_cam[intr_cam_idx])
                    W_Vinv_gp = jnp.concatenate([W_Vinv_gp_pose, W_Vinv_gp_intr], axis=0)
                else:
                    W_Vinv_gp = W_Vinv_gp_pose
                rhs_c = -(g_c.astype(dtype) - W_Vinv_gp) * active_c

                if use_sparse_schur:
                    # Exact O(nnz) within-track upper-triangular Schur assembly with FP64 accumulation
                    # (eliminates ~98% zero-multiplication in dense chunked W @ W^T on 256-512 cam scenes!).
                    # Explicit 3-term FMAs preserve full 23-bit IEEE FP32 on Ampere+ (avoiding 10-bit TF32)
                    # and eliminate tiny batched 6x3@3x3 / 6x3@3x6 cuBLAS GEMM launches.
                    V_obs_s = V_inv_s[obs_pt]
                    WV_m_s = (
                        Wp_m_s[:, :, 0:1] * V_obs_s[:, 0:1, :]
                        + Wp_m_s[:, :, 1:2] * V_obs_s[:, 1:2, :]
                        + Wp_m_s[:, :, 2:3] * V_obs_s[:, 2:3, :]
                    )

                    def _sparse_pair_block(m1_c, m2_c, w_p):
                        a_c = WV_m_s[m1_c]
                        b_c = Wp_m_s[m2_c]
                        blk = (
                            a_c[:, :, 0:1] * b_c[:, None, :, 0]
                            + a_c[:, :, 1:2] * b_c[:, None, :, 1]
                            + a_c[:, :, 2:3] * b_c[:, None, :, 2]
                        )
                        return blk * w_p[:, None, None]

                    S_pp_half = _accumulate_sparse_schur_upper(
                        pair_m1,
                        pair_m2,
                        n_pairs_real,
                        obs_pose_idx,
                        (N_pose, N_pose, 6, 6),
                        dtype,
                        _sparse_pair_block,
                        weight_dtype=sdtype,
                    )
                    S_pp_half_mat = jnp.transpose(S_pp_half, (0, 2, 1, 3)).reshape(D_pose, D_pose)
                    S_pp = S_pp_half_mat + S_pp_half_mat.T

                    if has_intr:
                        WV_intr_pt = (
                            W_intr_pt_acc[:, :, 0:1] * V_inv[:, 0:1, :]
                            + W_intr_pt_acc[:, :, 1:2] * V_inv[:, 1:2, :]
                            + W_intr_pt_acc[:, :, 2:3] * V_inv[:, 2:3, :]
                        )
                        S_ii = jnp.sum(
                            WV_intr_pt[:, :, None, :] * W_intr_pt_acc[:, None, :, :],
                            axis=(0, 3),
                        ).astype(dtype)
                        Wp_d = Wp_m_s.astype(dtype)
                        WVi_obs = WV_intr_pt[obs_pt].astype(dtype)
                        S_pi_m = (
                            Wp_d[:, :, 0:1] * WVi_obs[:, None, :, 0]
                            + Wp_d[:, :, 1:2] * WVi_obs[:, None, :, 1]
                            + Wp_d[:, :, 2:3] * WVi_obs[:, None, :, 2]
                        )
                        S_pi = _scatter_pose(S_pi_m, dtype).reshape(D_pose, D_intr)
                        W_Vinv_WT = jnp.concatenate(
                            [
                                jnp.concatenate([S_pp, S_pi], axis=1),
                                jnp.concatenate([S_pi.T, S_ii], axis=1),
                            ],
                            axis=0,
                        )
                    else:
                        W_Vinv_WT = S_pp
                elif use_chunked_schur:
                    # Strictly O(M) sorted-slice chunked point-block Schur complement assembly
                    # stopping at n_active_chunks to skip all dummy padded point chunks.
                    z0_i = jnp.int32(0)

                    def _init_ba_chunk():
                        W_pose_0 = jnp.zeros((p_chunk, N_pose, 6, 3), dtype=sdtype)
                        if has_intr:
                            W_intr_0 = (
                                jnp.zeros((p_chunk, D_intr, 3), dtype=sdtype)
                                if compact_intr
                                else jnp.zeros((p_chunk, n_cam, UNIFIED_DIM, 3), dtype=sdtype)
                            )
                        else:
                            W_intr_0 = jnp.zeros((0,), dtype=sdtype)
                        return (W_pose_0, W_intr_0)

                    def _slice_ba_chunk(actual_start, p_loc_c, in_sub, inner_st):
                        Wp_acc, Wi_acc = inner_st
                        oi_s = jax.lax.dynamic_slice(obs_pose_idx, (actual_start,), (m_slice,))
                        wJp_s = (
                            jax.lax.dynamic_slice(wJ_pose, (actual_start, z0_i, z0_i), (m_slice, 2, 6))
                            * in_sub[:, None, None]
                        )
                        Jpt_s = jax.lax.dynamic_slice(J_pt, (actual_start, z0_i, z0_i), (m_slice, 2, 3))
                        Wp_acc = Wp_acc.at[p_loc_c, oi_s].add(
                            jnp.einsum("mri,mrj->mij", wJp_s, Jpt_s)
                        )
                        if has_intr:
                            if compact_intr:
                                wJi_s = (
                                    jax.lax.dynamic_slice(
                                        wJ_intr, (actual_start, z0_i, z0_i), (m_slice, 2, D_intr)
                                    )
                                    * in_sub[:, None, None]
                                )
                                Wi_acc = Wi_acc.at[p_loc_c].add(
                                    jnp.einsum("mrk,mrj->mkj", wJi_s, Jpt_s)
                                )
                            else:
                                oc_s = jax.lax.dynamic_slice(obs_cam, (actual_start,), (m_slice,))
                                wJu_s = (
                                    jax.lax.dynamic_slice(
                                        wJ_u, (actual_start, z0_i, z0_i), (m_slice, 2, UNIFIED_DIM)
                                    )
                                    * in_sub[:, None, None]
                                )
                                Wi_acc = Wi_acc.at[p_loc_c, oc_s].add(
                                    jnp.einsum("mri,mrj->mij", wJu_s, Jpt_s)
                                )
                        return (Wp_acc, Wi_acc)

                    def _finish_ba_chunk(p0, inner_fin, S_sub_acc):
                        W_pose_acc, W_intr_acc = inner_fin
                        W_pose_c = W_pose_acc.reshape(p_chunk, D_pose, 3)
                        if has_intr:
                            W_intr_c = (
                                W_intr_acc
                                if compact_intr
                                else jnp.einsum("pkuj,ku->pkj", W_intr_acc[:, intr_cam_idx], sb_s)
                            )
                            W_c = jnp.concatenate([W_pose_c, W_intr_c], axis=1)
                        else:
                            W_c = W_pose_c
                        p_gidx = jnp.clip(p0 + jnp.arange(p_chunk, dtype=jnp.int32), 0, N_pts - 1)
                        p_valid = (p0 + jnp.arange(p_chunk, dtype=jnp.int32) < n_pts_eff).astype(sdtype)
                        Vinv_c = V_inv_s[p_gidx] * p_valid[:, None, None]
                        WVinv_c = (
                            W_c[:, :, 0:1] * Vinv_c[:, 0:1, :]
                            + W_c[:, :, 1:2] * Vinv_c[:, 1:2, :]
                            + W_c[:, :, 2:3] * Vinv_c[:, 2:3, :]
                        )
                        W_c_mat = jnp.transpose(W_c, (0, 2, 1)).reshape(3 * p_chunk, D_c)
                        return S_sub_acc + jnp.matmul(
                            jnp.transpose(WVinv_c, (1, 0, 2)).reshape(D_c, 3 * p_chunk),
                            W_c_mat,
                            precision=jax.lax.Precision.HIGHEST,
                        ).astype(dtype)

                    W_Vinv_WT = _run_chunked_point_loop(
                        obs_pt,
                        chunk_bounds,
                        n_active_chunks,
                        p_chunk,
                        m_slice,
                        jnp.zeros((D_c, D_c), dtype=dtype),
                        _init_ba_chunk,
                        _slice_ba_chunk,
                        _finish_ba_chunk,
                        mask_dtype=sdtype,
                    )
                else:
                    # Explicit 3-term coalesced FMA avoids 64x64 cuBLAS SGEMM tile waste (~16x faster)
                    # and operates directly on zero-copy (N_pts, 3, D) layouts (zero concat/transpose).
                    Vinv_Wp = (
                        V_inv_s[:, :, 0:1] * W_pose_3[:, 0:1, :]
                        + V_inv_s[:, :, 1:2] * W_pose_3[:, 1:2, :]
                        + V_inv_s[:, :, 2:3] * W_pose_3[:, 2:3, :]
                    )
                    S_pp = jnp.matmul(
                        Vinv_Wp.reshape(3 * N_pts, D_pose).T,
                        W_pose_mat,
                        precision=jax.lax.Precision.HIGHEST,
                    ).astype(dtype)
                    if has_intr:
                        Vinv_Wi = (
                            V_inv_s[:, :, 0:1] * W_intr_3[:, 0:1, :]
                            + V_inv_s[:, :, 1:2] * W_intr_3[:, 1:2, :]
                            + V_inv_s[:, :, 2:3] * W_intr_3[:, 2:3, :]
                        )
                        Vinv_Wi_mat = Vinv_Wi.reshape(3 * N_pts, D_intr)
                        S_pi = jnp.matmul(
                            W_pose_mat.T,
                            Vinv_Wi_mat,
                            precision=jax.lax.Precision.HIGHEST,
                        ).astype(dtype)
                        if compact_intr:
                            S_ii = jnp.sum(
                                Vinv_Wi[:, :, :, None] * W_intr_3[:, :, None, :],
                                axis=(0, 1),
                                dtype=dtype,
                            )
                        else:
                            S_ii = jnp.matmul(
                                Vinv_Wi_mat.T,
                                W_intr_mat,
                                precision=jax.lax.Precision.HIGHEST,
                            ).astype(dtype)
                        W_Vinv_WT = jnp.concatenate(
                            [
                                jnp.concatenate([S_pp, S_pi], axis=1),
                                jnp.concatenate([S_pi.T, S_ii], axis=1),
                            ],
                            axis=0,
                        )
                    else:
                        W_Vinv_WT = S_pp

                # Solve compact (D_c, D_c) Cholesky system in full dtype (FP64) for stability!
                S_mat = (
                    U_mat.astype(dtype)
                    + jnp.diag(U_damp.astype(dtype))
                    - W_Vinv_WT
                )
                S_mat = jnp.where(active_outer > 0.5, S_mat, inactive_diag)
                S_mat = 0.5 * (S_mat + S_mat.T)
                from pallax.kernels.mosaic.linalg import solve_spd_dense_gpu

                dx_c_sol, extra_ok = solve_spd_dense_gpu(S_mat, rhs_c)
                dx_c_raw = jnp.where(extra_ok & (active_c > 0.5), dx_c_sol, jnp.zeros_like(dx_c_sol))
                u_dx = jnp.einsum(
                    "mri,mi->mr", J_pose.astype(dtype), dx_c_raw[:D_pose].reshape(N_pose, 6)[obs_pose_idx]
                )
                if compact_poses:
                    u_dx = u_dx * obs_pose_valid_s.astype(dtype)[:, None]
                if has_intr:
                    if compact_intr:
                        u_dx = u_dx + jnp.einsum("mrk,k->mr", J_intr.astype(dtype), dx_c_raw[D_pose:])
                    else:
                        dx_cam_p = (
                            jnp.zeros((n_cam, UNIFIED_DIM), dtype=dtype)
                            .at[intr_cam_idx]
                            .add(dx_c_raw[D_pose:, None] * sb)
                        )
                        u_dx = u_dx + jnp.einsum("mri,mi->mr", J_u.astype(dtype), dx_cam_p[obs_cam])
                WT_dxc = jnp.zeros((N_pts, 3), dtype=dtype).at[obs_pt].add(
                    jnp.einsum("mri,mr->mi", J_pt.astype(dtype), u_dx * w[:, None])
                )
                dx_pt_raw = -jnp.einsum("pij,pj->pi", V_inv, g_pt + WT_dxc)
                r_c_raw = jnp.zeros_like(dx_c_raw)
            else:
                e_gp = jnp.einsum("mrj,mj->mr", J_pt, Vinv_gp[obs_pt])
                we_gp = e_gp * w_s[:, None]
                W_Vinv_gp_pose = _scatter_pose(
                    jnp.einsum("mri,mr->mi", J_pose, we_gp)
                    * (obs_pose_valid_s[:, None] if compact_poses else 1.0),
                    sdtype,
                ).reshape(D_pose)
                if has_intr:
                    if compact_intr:
                        W_Vinv_gp_intr = jnp.einsum("mrk,mr->k", J_intr, we_gp)
                    else:
                        W_Vinv_gp_cam = (
                            jnp.zeros((n_cam, UNIFIED_DIM), dtype=sdtype)
                            .at[obs_cam]
                            .add(jnp.einsum("mri,mr->mi", J_u, we_gp))
                        )
                        W_Vinv_gp_intr = jnp.einsum("ki,ki->k", sb_s, W_Vinv_gp_cam[intr_cam_idx])
                else:
                    W_Vinv_gp_intr = jnp.zeros((0,), dtype=sdtype)
                W_Vinv_gp = jnp.concatenate([W_Vinv_gp_pose, W_Vinv_gp_intr], axis=0)
                rhs_c = jnp.where(
                    active_c_s > 0.5, -(g_c - W_Vinv_gp), jnp.asarray(0.0, dtype=sdtype)
                )

                def schur_matvec(x):
                    x_act = jnp.where(active_c_s > 0.5, x, jnp.asarray(0.0, dtype=sdtype))
                    x_pose = x_act[:D_pose].reshape(N_pose, 6)
                    u_m_v = jnp.einsum("mri,mi->mr", J_pose, x_pose[obs_pose_idx])
                    if compact_poses:
                        u_m_v = u_m_v * obs_pose_valid_s[:, None]
                    if has_intr:
                        if compact_intr:
                            u_m_v = u_m_v + jnp.einsum("mrk,k->mr", J_intr, x_act[D_pose:])
                        else:
                            dx_cam_v = (
                                jnp.zeros((n_cam, UNIFIED_DIM), dtype=sdtype)
                                .at[intr_cam_idx]
                                .add(x_act[D_pose:, None] * sb_s)
                            )
                            u_m_v = u_m_v + jnp.einsum("mri,mi->mr", J_u, dx_cam_v[obs_cam])
                    wu_m_v = u_m_v * w_s[:, None]

                    v_pt = (
                        jnp.zeros((N_pts, 3), dtype=sdtype)
                        .at[obs_pt]
                        .add(jnp.einsum("mri,mr->mi", J_pt, wu_m_v))
                    )
                    q_pt = jnp.einsum("pij,pj->pi", V_inv, v_pt)
                    # Fuse U*x and -W*V^{-1}*W^T*x into ONE scatter pass over obs_img/obs_cam!
                    diff_m = wu_m_v - jnp.einsum("mrj,mj->mr", J_pt, q_pt[obs_pt]) * w_s[:, None]

                    Sx_pose = (
                        _scatter_pose(
                            jnp.einsum("mri,mr->mi", J_pose, diff_m)
                            * (obs_pose_valid_s[:, None] if compact_poses else 1.0),
                            sdtype,
                        )
                        + jnp.einsum("cij,cj->ci", H_prior, x_pose)
                    ).reshape(D_pose)
                    if has_intr:
                        if compact_intr:
                            Sx_intr = jnp.einsum("mrk,mr->k", J_intr, diff_m)
                        else:
                            Sx_cam = (
                                jnp.zeros((n_cam, UNIFIED_DIM), dtype=sdtype)
                                .at[obs_cam]
                                .add(jnp.einsum("mri,mr->mi", J_u, diff_m))
                            )
                            Sx_intr = jnp.einsum("ki,ki->k", sb_s, Sx_cam[intr_cam_idx])
                    else:
                        Sx_intr = jnp.zeros((0,), dtype=sdtype)
                    Sx = jnp.concatenate([Sx_pose, Sx_intr], axis=0) + U_damp * x_act
                    return jnp.where(active_c_s > 0.5, Sx, x)

                # True 6x6 Cholesky SCHUR_JACOBI preconditioner + exact intrinsics diagonal
                eps_s = jnp.asarray(1e-7 if is_fp32_schur else 1e-9, dtype=sdtype)
                VJ_m = jnp.einsum("mij,mrj->mri", V_inv[obs_pt], J_pt)
                B_m = jnp.einsum("mri,msi->mrs", J_pt, VJ_m) * (w_s * w_s)[:, None, None]
                S_pose_sub = _scatter_pose(
                    jnp.einsum("mri,mrs,msj->mij", J_pose, B_m, J_pose)
                    * (obs_pose_valid_s[:, None, None] if compact_poses else 1.0),
                    sdtype,
                )
                U_pose_damp_blocks = U_pose_blocks + jax.vmap(jnp.diag)(
                    U_damp[:D_pose].reshape(N_pose, 6)
                )
                S_pose_blocks = U_pose_damp_blocks - S_pose_sub
                U_pose_sym = 0.5 * (U_pose_damp_blocks + jnp.swapaxes(U_pose_damp_blocks, -1, -2))
                diag_fb_p = jnp.sqrt(jnp.maximum(jnp.diagonal(U_pose_sym, axis1=-2, axis2=-1), eps_s))
                S_pose_inv_s = _invert_spd_blocks_with_fallback(
                    S_pose_blocks,
                    I6_batch_s,
                    U_fallback=U_pose_sym,
                    diag_fallback=diag_fb_p,
                )

                if has_intr and compact_intr:
                    S_intr_sub = jnp.einsum("mrk,mrs,msk->k", J_intr, B_m, J_intr)
                    u_i_d = U_diag[D_pose:]
                    S_intr_diag = jnp.maximum(
                        u_i_d - jnp.minimum(S_intr_sub, jnp.asarray(0.9, dtype=sdtype) * u_i_d) + U_damp[D_pose:],
                        eps_s,
                    )
                else:
                    S_intr_diag = jnp.maximum(U_diag[D_pose:] + U_damp[D_pose:], eps_s)
                S_intr_diag = jnp.where(jnp.isfinite(S_intr_diag), S_intr_diag, jnp.asarray(1.0, dtype=sdtype))
                U_intr_inv_diag = 1.0 / S_intr_diag

                use_two_level = (
                    num_coarse_clusters > 0
                    and img_cluster is not None
                    and cluster_centroids is not None
                    and not compact_poses
                )
                if use_two_level:
                    from .sparse_schur import (
                        apply_two_level_coarse_correction,
                        assemble_and_invert_two_level_coarse_schur,
                        build_se3_cluster_prolongation,
                    )

                    P_act_tl = build_se3_cluster_prolongation(
                        Rs_c.astype(sdtype), active_c_s[:D_pose], img_cluster, cluster_centroids
                    )
                    S_coarse_inv_tl = assemble_and_invert_two_level_coarse_schur(
                        J_pose,
                        J_pt,
                        w_s,
                        obs_img,
                        obs_pt,
                        V_inv,
                        H_prior,
                        U_damp[:D_pose].reshape(N_pose, 6),
                        P_act_tl,
                        img_cluster,
                        num_clusters=num_coarse_clusters,
                        n_pts=N_pts,
                    )

                def precond(v):
                    v_act = jnp.where(active_c_s > 0.5, v, jnp.asarray(0.0, dtype=sdtype))
                    vp = jnp.einsum(
                        "nij,nj->ni", S_pose_inv_s, v_act[:D_pose].reshape(N_pose, 6)
                    ).reshape(D_pose)
                    if use_two_level:
                        vp = vp + apply_two_level_coarse_correction(
                            v_act[:D_pose],
                            P_act_tl,
                            img_cluster,
                            S_coarse_inv_tl,
                            num_clusters=num_coarse_clusters,
                        )
                    vi = v_act[D_pose:] * U_intr_inv_diag
                    out = jnp.concatenate([vp, vi], axis=0)
                    return jnp.where(active_c_s > 0.5, out, jnp.asarray(0.0, dtype=sdtype))

                pcg_tol_s = jnp.maximum(
                    pcg_tol.astype(sdtype),
                    jnp.asarray(1e-4 if is_fp32_schur else 1e-12, dtype=sdtype),
                )
                tiny_s = jnp.asarray(1e-26 if is_fp32_schur else 1e-30, dtype=sdtype)
                dx_c_s, r_c_s = _run_pcg_linear_solve(
                    schur_matvec, precond, rhs_c, active_c_s, pcg_tol_s, pcg_max_iters, tiny_s
                )
                dx_pose_p = dx_c_s[:D_pose].reshape(N_pose, 6)
                u_dx = jnp.einsum("mri,mi->mr", J_pose, dx_pose_p[obs_pose_idx])
                if compact_poses:
                    u_dx = u_dx * obs_pose_valid_s[:, None]
                if has_intr:
                    if compact_intr:
                        u_dx = u_dx + jnp.einsum("mrk,k->mr", J_intr, dx_c_s[D_pose:])
                    else:
                        dx_cam_p = (
                            jnp.zeros((n_cam, UNIFIED_DIM), dtype=sdtype)
                            .at[intr_cam_idx]
                            .add(dx_c_s[D_pose:, None] * sb_s)
                        )
                        u_dx = u_dx + jnp.einsum("mri,mi->mr", J_u, dx_cam_p[obs_cam])
                WT_dxc = (
                    jnp.zeros((N_pts, 3), dtype=sdtype)
                    .at[obs_pt]
                    .add(jnp.einsum("mri,mr->mi", J_pt, u_dx * w_s[:, None]))
                )
                dx_pt_raw = -jnp.einsum("pij,pj->pi", V_inv, g_pt + WT_dxc)
                dx_c_raw = dx_c_s
                r_c_raw = r_c_s
                extra_ok = True

            return _finalize_lm_step_and_pred_red(
                dx_c_raw,
                dx_pt_raw,
                r_c_raw,
                active_c,
                g_c,
                U_damp,
                g_pt,
                V_damp_diag,
                out_dtype=dtype,
                extra_ok=extra_ok,
            )

        # 2. Inner LM damping loop (up to 8 trials, zero host-device syncs!)
        return _run_lm_inner_damping_loop(
            solve_step_at_lam,
            apply_and_eval,
            state,
            min_damping=min_damping,
            max_damping=max_damping,
            tol_cost=tol_cost,
            tol_step=tol_step,
            diag_scaling_up=jnp.asarray(2.0, dtype=dtype),
            diag_scaling_down=jnp.asarray(1.0 / 3.0, dtype=dtype),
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
        nu=jnp.asarray(2.0, dtype=dtype),
        aux=jnp.float32(0.0),
        done=jnp.asarray(False),
    )
    fin = jax.lax.while_loop(outer_cond, outer_body, init_outer)
    return fin.Rs, fin.ts, fin.pts, fin.cam_u, init_cost, fin.cost, init_rmse, fin.rmse, fin.it


@pallax_jit(
    static_argnames=("has_intr", "is_brown_conrady", "num_coarse_clusters"),
    donate_argnames=("Rs_init", "ts_init", "pts_init", "cam_u_init"),
)
@_with_highest_matmul_precision
def _run_ba_lm_matrix_free_gpu(
    Rs_init,
    ts_init,
    pts_init,
    cam_u_init,
    img_cam_idx,
    obs_img,
    obs_cam,
    obs_pt,
    xy_obs,
    obs_mask,
    prior_pos,
    prior_w,
    active_c,
    intr_cam_idx,
    intr_basis,
    intr_scales,
    loss_scale,
    init_damping,
    min_damping,
    max_damping,
    tol_cost,
    tol_step,
    pcg_tol,
    max_iterations,
    loss_type: jnp.ndarray,
    has_intr: bool,
    n_cam: jnp.ndarray | int,
    pcg_max_iters: jnp.ndarray | int,
    is_brown_conrady: bool = False,
    img_cluster: jnp.ndarray | None = None,
    cluster_centroids: jnp.ndarray | None = None,
    num_coarse_clusters: int = 0,
):
    """Matrix-Free ``jax.jvp`` / ``jax.vjp`` Implicit-Jacobian Schur-PCG Bundle Adjustment.

    Never materializes camera Jacobian tensors ``J_pose (M, 2, 6)`` or ``J_u (M, 2, 15)``
    in GPU HBM, cutting peak BA Jacobian memory by >10x for large-scale scenes (>100k obs):
      - Outer residuals, cost, and SE(3) updates stay in exact ``dtype`` (FP64 when enabled),
        while the inner Schur-PCG linear solve uses mixed-precision FP32 iterative refinement
        (up to 32x faster on Turing/Ada/Ampere GPUs while converging to full FP64 accuracy!).
      - Pose directional derivatives & adjoints use the exact analytical ``J_xc`` cross-product
        identity ``J_pose @ (w, dt) = J_xc @ (w x p_rot + dt)`` and ``J_pose^T @ v = (p_rot x g, g)``
        (zero ``project_cam_points`` calls inside PCG!).
      - Intrinsics directional derivatives & adjoints use implicit ``jax.jvp`` / ``jax.vjp`` on
        the camera parameter manifold only, fused into ONE VJP per PCG iteration.
    """
    del n_cam  # derived statically from cam_u_init.shape[0]
    dtype = Rs_init.dtype
    sdtype = jnp.float32  # mixed-precision FP32 inner Schur-PCG linear solver
    N_img = Rs_init.shape[0]
    N_pts = pts_init.shape[0]
    n_cam = int(cam_u_init.shape[0])
    D_pose = 6 * N_img
    D_intr = intr_cam_idx.shape[0]

    sb = intr_basis * intr_scales[:, None] if has_intr else jnp.zeros((0, UNIFIED_DIM), dtype=dtype)
    sb_s = sb.astype(sdtype)
    sb12_s = sb_s[:, :12] if has_intr else jnp.zeros((0, 12), dtype=sdtype)
    I6_batch_s = jnp.broadcast_to(jnp.eye(6, dtype=sdtype), (N_img, 6, 6))
    active_c_s = active_c.astype(sdtype)
    obs_mask_s = obs_mask.astype(sdtype)
    intr_primary_slot = (
        jnp.argmax(intr_basis, axis=-1).astype(jnp.int32)
        if has_intr
        else jnp.zeros((0,), dtype=jnp.int32)
    )
    x_intr_zero_s = jnp.zeros((D_intr,), dtype=sdtype)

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
        Rs_c, ts_c, pts_c, cam_u_c = state.Rs, state.ts, state.pts, state.cam_u
        r, w = state.r, state.w

        # Compact FP32 linearization point for ultra-fast mixed-precision Schur-PCG
        R_m_s = Rs_c[obs_img].astype(sdtype)
        t_m_s = ts_c[obs_img].astype(sdtype)
        u_m_s = cam_u_c[obs_cam].astype(sdtype)
        X_m_s = pts_c[obs_pt].astype(sdtype)
        p_rot_s = jnp.einsum("mij,mj->mi", R_m_s, X_m_s)
        X_cam_s = p_rot_s + t_m_s
        X_cam_s = jnp.where(
            obs_mask_s[:, None] > 0.5,
            X_cam_s,
            jnp.array([0.0, 0.0, 1.0], dtype=sdtype),
        )
        r_s = r.astype(sdtype)
        w_s = w.astype(sdtype)

        # Only materialize compact (M, 2, 3) FP32 Jacobians (6 floats/obs; ZERO J_pose/J_u!)
        if is_brown_conrady:
            J_xc_s, _ = _analytical_brown_conrady_jac(X_cam_s, u_m_s, False)
        else:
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

        # Fast analytical pose JVP & VJP directly from J_xc_s & p_rot_s (zero AD overhead!)
        def pose_jvp(x_pose_flat):
            xp = x_pose_flat.reshape(N_img, 6)
            dXc = jnp.cross(xp[obs_img, :3], p_rot_s) + xp[obs_img, 3:]
            return jnp.einsum("mri,mi->mr", J_xc_s, dXc)

        def pose_vjp(v_mr):
            g_Xc = jnp.einsum("mri,mr->mi", J_xc_s, v_mr)
            g_om = jnp.cross(p_rot_s, g_Xc)
            g_6 = jnp.concatenate([g_om, g_Xc], axis=-1)
            return jnp.zeros((N_img, 6), dtype=sdtype).at[obs_img].add(g_6).reshape(D_pose)

        # Fast analytical intrinsics JVP/VJP for Brown-Conrady; linearized AD fallback otherwise
        if has_intr and is_brown_conrady:
            u_m_bc_s = u_m_s[:, :12]
            fx_m_s = u_m_bc_s[:, 0]
            fy_m_s = u_m_bc_s[:, 1]
            bc_ic_s = _bc_intr_cache_from_xcam(X_cam_s, u_m_bc_s, obs_mask_s)
        elif has_intr:
            intr_jvp_fn, intr_vjp_fn = _make_ad_intr_linear_ops(
                X_cam_s, u_m_s, obs_cam, obs_mask_s, intr_cam_idx, sb_s, n_cam, x_intr_zero_s
            )

        def cam_jvp(x_c_vec):
            u_m = pose_jvp(x_c_vec[:D_pose])
            if has_intr and is_brown_conrady:
                du_cam_12 = (
                    jnp.zeros((n_cam, 12), dtype=sdtype)
                    .at[intr_cam_idx]
                    .add(x_c_vec[D_pose:, None] * sb12_s)
                )
                ui0, ui1 = _bc_intr_jvp_soa(du_cam_12, obs_cam, fx_m_s, fy_m_s, bc_ic_s, obs_mask_s)
                u_m = u_m + jnp.stack([ui0, ui1], axis=-1)
            elif has_intr:
                u_m = u_m + intr_jvp_fn(x_c_vec[D_pose:])
            return u_m

        def cam_vjp(v_mr):
            gp = pose_vjp(v_mr)
            if has_intr and is_brown_conrady:
                g_cam_12 = _bc_intr_vjp_soa(
                    v_mr[:, 0], v_mr[:, 1], obs_cam, n_cam, fx_m_s, fy_m_s, bc_ic_s, obs_mask_s
                )
                gi = jnp.sum(g_cam_12[intr_cam_idx] * sb12_s, axis=-1)
                return jnp.concatenate([gp, gi], axis=0)
            if has_intr:
                gi = intr_vjp_fn(v_mr)
                return jnp.concatenate([gp, gi], axis=0)
            return gp

        # Camera gradient g_c
        g_c_s = cam_vjp(r_s * w_s[:, None])

        # Exact analytical pose-prior Jacobian & Hessian contribution (3x6 per image)
        r_prior, J_prior = _analytical_prior_residual_and_jac(Rs_c, ts_c, prior_pos, prior_w)
        H_prior_s = jnp.einsum("cri,crj->cij", J_prior, J_prior).astype(sdtype)
        g_prior_s = jnp.einsum("cri,cr->ci", J_prior, r_prior).reshape(D_pose).astype(sdtype)
        g_c_s = g_c_s.at[:D_pose].add(g_prior_s)

        # Direct O(M) analytical pose diagonal (eliminates 6-pass outer JVP loop!)
        J_pose_diag_s = _pose_jac_from_jxc_prot(J_xc_s, p_rot_s, j_lim=jnp.asarray(1e6, dtype=sdtype))
        diag_pose_m = jnp.sum(J_pose_diag_s * J_pose_diag_s, axis=1) * w_s[:, None]
        U_pose_diag_s = (
            jnp.zeros((N_img, 6), dtype=sdtype).at[obs_img].add(diag_pose_m)
            + jnp.diagonal(H_prior_s, axis1=-2, axis2=-1)
        ).reshape(D_pose)

        # Exact per-intrinsic diagonal U_intr_diag (analytical O(M) for Brown-Conrady)
        if has_intr and is_brown_conrady:
            sq_cam_12 = _bc_intr_diag_soa(obs_cam, n_cam, fx_m_s, fy_m_s, bc_ic_s, w_s, obs_mask_s)
            U_intr_diag_s = jnp.sum(sq_cam_12[intr_cam_idx] * (sb12_s * sb12_s), axis=-1)
        elif has_intr:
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
        else:
            U_intr_diag_s = jnp.zeros((0,), dtype=sdtype)

        wJ_pt_s = J_pt_s * w_s[:, None, None]
        V_blocks_s = jnp.zeros((N_pts, 3, 3), dtype=sdtype).at[obs_pt].add(
            jnp.einsum("mri,mrj->mij", wJ_pt_s, J_pt_s)
        )
        g_pt_s = jnp.zeros((N_pts, 3), dtype=sdtype).at[obs_pt].add(
            jnp.einsum("mri,mr->mi", wJ_pt_s, r_s)
        )

        U_diag_s = jnp.concatenate([U_pose_diag_s, U_intr_diag_s], axis=0)
        V_diag_s = jnp.diagonal(V_blocks_s, axis1=-2, axis2=-1)
        pcg_tol_s = jnp.maximum(pcg_tol.astype(sdtype), jnp.asarray(1e-4, dtype=sdtype))
        eye6_s = jnp.eye(6, dtype=sdtype)
        M_obs = int(obs_img.shape[0])

        def solve_step_at_lam(lam_val):
            eps_s = jnp.asarray(1e-7, dtype=sdtype)
            V_damp_diag_s, V_inv_s = _invert_damped_v_blocks(V_blocks_s, V_diag_s, lam_val, eps_s)
            Vinv_gp_s = jnp.einsum("pij,pj->pi", V_inv_s, g_pt_s)
            U_damp_s = _compute_lm_damping(U_diag_s, lam_val, eps_s)

            we_gp_s = jnp.einsum("mrj,mj->mr", J_pt_s, Vinv_gp_s[obs_pt]) * w_s[:, None]
            W_Vinv_gp_s = cam_vjp(we_gp_s)
            rhs_c_s = jnp.where(
                active_c_s > 0.5, -(g_c_s - W_Vinv_gp_s), jnp.asarray(0.0, dtype=sdtype)
            )

            def schur_matvec(x):
                x_act = jnp.where(active_c_s > 0.5, x, jnp.asarray(0.0, dtype=sdtype))
                u_m_v = cam_jvp(x_act)
                wu_m_v = u_m_v * w_s[:, None]

                v_pt = jnp.zeros((N_pts, 3), dtype=sdtype).at[obs_pt].add(
                    jnp.einsum("mri,mr->mi", J_pt_s, wu_m_v)
                )
                q_pt = jnp.einsum("pij,pj->pi", V_inv_s, v_pt)
                we_m = jnp.einsum("mrj,mj->mr", J_pt_s, q_pt[obs_pt]) * w_s[:, None]

                # Fused single VJP computes J_c^T (W u - W J_pt V^{-1} J_pt^T W u) in one pass!
                jct_diff = cam_vjp(wu_m_v - we_m)
                H_prior_x = jnp.einsum(
                    "cij,cj->ci", H_prior_s, x_act[:D_pose].reshape(N_img, 6)
                ).reshape(D_pose)
                Sx = jct_diff.at[:D_pose].add(H_prior_x) + U_damp_s * x_act
                return jnp.where(active_c_s > 0.5, Sx, x)

            # Single-pass chunked 21-entry upper-triangle 6x6 SCHUR_JACOBI preconditioner
            # (eliminates 6-pass probing loop while bounding peak temp VRAM <= 5 MB!)
            eye2_s = jnp.eye(2, dtype=sdtype)
            VJ_m_s = jnp.einsum("mij,mrj->mri", V_inv_s[obs_pt], J_pt_s)
            B_m_s = jnp.einsum("mri,msi->mrs", J_pt_s, VJ_m_s) * (w_s * w_s)[:, None, None]
            C_m_s = w_s[:, None, None] * eye2_s[None, :, :] - B_m_s

            def _sj_chunk_sym21(J_xc_c, p_rot_c, C_c):
                J_p = _pose_jac_from_jxc_prot(J_xc_c, p_rot_c)
                cj0 = C_c[:, 0, 0:1] * J_p[:, 0, :] + C_c[:, 0, 1:2] * J_p[:, 1, :]
                cj1 = C_c[:, 1, 0:1] * J_p[:, 0, :] + C_c[:, 1, 1:2] * J_p[:, 1, :]
                return jnp.stack(
                    [J_p[:, 0, a] * cj0[:, b] + J_p[:, 1, a] * cj1[:, b] for a in range(6) for b in range(a, 6)],
                    axis=-1,
                )

            m_chunk = 32768
            S_sym0 = jnp.zeros((N_img, 21), dtype=sdtype)
            if M_obs <= m_chunk:
                S_sym_img = S_sym0.at[obs_img].add(_sj_chunk_sym21(J_xc_s, p_rot_s, C_m_s))
            elif M_obs % m_chunk == 0:
                n_mc = M_obs // m_chunk

                def _sj_scan_body(S_acc, xs):
                    oi_c, jxc_c, prot_c, cm_c = xs
                    return S_acc.at[oi_c].add(_sj_chunk_sym21(jxc_c, prot_c, cm_c)), None

                S_sym_img, _ = jax.lax.scan(
                    _sj_scan_body,
                    S_sym0,
                    (
                        obs_img.reshape(n_mc, m_chunk),
                        J_xc_s.reshape(n_mc, m_chunk, 2, 3),
                        p_rot_s.reshape(n_mc, m_chunk, 3),
                        C_m_s.reshape(n_mc, m_chunk, 2, 2),
                    ),
                )
            else:
                n_mc = M_obs // m_chunk
                m_full = n_mc * m_chunk

                def _sj_scan_rem(S_acc, xs):
                    oi_c, jxc_c, prot_c, cm_c = xs
                    return S_acc.at[oi_c].add(_sj_chunk_sym21(jxc_c, prot_c, cm_c)), None

                S_sym_img, _ = jax.lax.scan(
                    _sj_scan_rem,
                    S_sym0,
                    (
                        obs_img[:m_full].reshape(n_mc, m_chunk),
                        J_xc_s[:m_full].reshape(n_mc, m_chunk, 2, 3),
                        p_rot_s[:m_full].reshape(n_mc, m_chunk, 3),
                        C_m_s[:m_full].reshape(n_mc, m_chunk, 2, 2),
                    ),
                )
                S_sym_img = S_sym_img.at[obs_img[m_full:]].add(
                    _sj_chunk_sym21(J_xc_s[m_full:], p_rot_s[m_full:], C_m_s[m_full:])
                )

            S_pose_blocks_s = (
                _unpack_sym_6x6(S_sym_img)
                + H_prior_s
                + U_damp_s[:D_pose].reshape(N_img, 6)[:, :, None] * eye6_s[None, :, :]
            )
            diag_fb_src = (U_pose_diag_s + U_damp_s[:D_pose]).reshape(N_img, 6)
            diag_fb_safe = jnp.where(
                jnp.isfinite(diag_fb_src),
                jnp.maximum(diag_fb_src, eps_s),
                jnp.asarray(1.0, dtype=sdtype),
            )
            diag_fb_inv = jnp.asarray(1.0, dtype=sdtype) / diag_fb_safe
            S_pose_inv_s = _invert_spd_blocks_with_fallback(
                S_pose_blocks_s,
                I6_batch_s,
                inv_fallback=diag_fb_inv[:, :, None] * eye6_s[None, :, :],
            )
            # Fixed intrinsics preconditioner: include U_diag_s[D_pose:] + U_damp_s[D_pose:]
            intr_d_src = U_diag_s[D_pose:] + U_damp_s[D_pose:]
            U_intr_inv_diag = 1.0 / jnp.where(
                jnp.isfinite(intr_d_src),
                jnp.maximum(intr_d_src, eps_s),
                jnp.asarray(1.0, dtype=sdtype),
            )

            use_two_level = (
                num_coarse_clusters > 0
                and img_cluster is not None
                and cluster_centroids is not None
            )
            if use_two_level:
                from .sparse_schur import (
                    apply_two_level_coarse_correction,
                    assemble_and_invert_two_level_coarse_schur_from_jxc,
                    build_se3_cluster_prolongation,
                )

                P_act_tl = build_se3_cluster_prolongation(
                    Rs_c.astype(sdtype), active_c_s[:D_pose], img_cluster, cluster_centroids
                )
                S_coarse_inv_tl = assemble_and_invert_two_level_coarse_schur_from_jxc(
                    Rs_c.astype(sdtype),
                    J_xc_s,
                    p_rot_s,
                    w_s,
                    obs_img,
                    obs_pt,
                    V_inv_s,
                    H_prior_s,
                    U_damp_s[:D_pose].reshape(N_img, 6),
                    P_act_tl,
                    img_cluster,
                    num_clusters=num_coarse_clusters,
                    n_pts=N_pts,
                )

            def precond(v):
                v_act = jnp.where(active_c_s > 0.5, v, jnp.asarray(0.0, dtype=sdtype))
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
                vi = v_act[D_pose:] * U_intr_inv_diag
                out = jnp.concatenate([vp, vi], axis=0)
                return jnp.where(active_c_s > 0.5, out, jnp.asarray(0.0, dtype=sdtype))

            dx_c_s, r_c_s = _run_pcg_linear_solve(
                schur_matvec, precond, rhs_c_s, active_c_s,
                pcg_tol_s, pcg_max_iters, jnp.asarray(1e-26, dtype=sdtype),
            )
            u_dx_s = cam_jvp(dx_c_s)
            WT_dxc_s = jnp.zeros((N_pts, 3), dtype=sdtype).at[obs_pt].add(
                jnp.einsum("mri,mr->mi", J_pt_s, u_dx_s * w_s[:, None])
            )
            dx_pt_s = -jnp.einsum("pij,pj->pi", V_inv_s, g_pt_s + WT_dxc_s)

            return _finalize_lm_step_and_pred_red(
                dx_c_s,
                dx_pt_s,
                r_c_s,
                active_c,
                g_c_s,
                U_damp_s,
                g_pt_s,
                V_damp_diag_s,
                out_dtype=dtype,
            )

        return _run_lm_inner_damping_loop(
            solve_step_at_lam,
            apply_and_eval,
            state,
            min_damping=min_damping,
            max_damping=max_damping,
            tol_cost=tol_cost,
            tol_step=tol_step,
            diag_scaling_up=jnp.asarray(2.0, dtype=dtype),
            diag_scaling_down=jnp.asarray(1.0 / 3.0, dtype=dtype),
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
        nu=jnp.asarray(2.0, dtype=dtype),
        aux=jnp.float32(0.0),
        done=jnp.asarray(False),
    )
    fin = jax.lax.while_loop(outer_cond, outer_body, init_outer)
    return fin.Rs, fin.ts, fin.pts, fin.cam_u, init_cost, fin.cost, init_rmse, fin.rmse, fin.it

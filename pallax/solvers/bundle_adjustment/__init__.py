"""Pure JAX-CUDA Sparse Block Schur-Complement Levenberg-Marquardt Bundle Adjustment.

Supports the full COLMAP Bundle Adjustment suite natively on CUDA:
  1. Standard Local & Global BA across ALL 11 official COLMAP camera models
     (including fisheye, FULL_OPENCV, FOV, and THIN_PRISM_FISHEYE) with optional
     focal length, principal point, and distortion refinement.
  2. Pose-Prior BA (``pose_prior_bundle_adjuster``): adds weighted 3D GPS/prior
     camera-center residuals cleanly into the camera Hessian block.
  3. Multi-Camera Rig BA (``run_rig_bundle_adjustment`` / ``rig_bundle_adjuster``):
     jointly optimizes per-frame rig trajectories, shared rig-to-sensor extrinsics
     (R_s, t_s), and 3D scene points via the exact sparse Schur complement.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import (
    bucket_size,
    camera_bucket_size,
    coarse_bucket_size,
    dummy_spread,
    pad_array,
)
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.runtime import is_gpu_backend
from pallax.geometry.camera import FAMILY_SLOT, UNIFIED_DIM, Camera, project_cam_points
from pallax.geometry.se3 import se3_transform
from pallax.config import BAConfig
from pallax.types import SceneState, x64_context
from .caspar import _run_ba_lm_caspar_gpu
from .ceres import _run_ba_lm_gpu, _run_ba_lm_matrix_free_gpu
from .common import (
    _LOSS_TYPE_TO_ID as _LOSS_TYPE_TO_ID,
    _PROJ_JAC_XC_U as _PROJ_JAC_XC_U,
    BAResult,
    RigBAResult,
    _analytical_brown_conrady_jac as _analytical_brown_conrady_jac,
    _analytical_prior_residual_and_jac as _analytical_prior_residual_and_jac,
    _bc_intr_cache_from_xcam as _bc_intr_cache_from_xcam,
    _bc_intr_diag_soa as _bc_intr_diag_soa,
    _bc_intr_jvp_soa as _bc_intr_jvp_soa,
    _bc_intr_vjp_soa as _bc_intr_vjp_soa,
    _build_intrinsics_mapping,
    _compute_obs_jacobians_batch as _compute_obs_jacobians_batch,
    _project_brown_conrady_fast as _project_brown_conrady_fast,
    _unpack_sym_3x3 as _unpack_sym_3x3,
    _unpack_sym_6x6 as _unpack_sym_6x6,
)
from .rig import (
    _RIG_OBS_JAC as _RIG_OBS_JAC,
    _compute_rig_obs_jacobians_batch as _compute_rig_obs_jacobians_batch,
    run_rig_bundle_adjustment,
)

_BA_CHUNKED_SCHUR_BYTES = 64 * 1024 * 1024
_BA_CHUNKED_SCHUR_MIN_PTS = 8192
_BA_CHOLESKY_MAX_S_BYTES = 128 * 1024 * 1024
_BA_SCHUR_POINT_CHUNK = 2048
_BA_SPARSE_SCHUR_MAX_PAIRS = 24_000_000
_RIG_CHOLESKY_MAX_FRAMES = 64
_RIG_CHOLESKY_MAX_WT_BYTES = 128 * 1024 * 1024


@pallax_jit(static_argnames=("is_brown_conrady",))
def _eval_obs_reproj_errors_jit(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    pts3d: jnp.ndarray,
    cam_u: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_cam: jnp.ndarray,
    obs_pt: jnp.ndarray,
    obs_xy: jnp.ndarray,
    *,
    is_brown_conrady: bool,
) -> jnp.ndarray:
    """Compute per-observation Euclidean reprojection errors ``(M_b,)`` directly on device."""
    X_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = (
        _project_brown_conrady_fast(X_cam, cam_u[obs_cam])
        if is_brown_conrady
        else project_cam_points(X_cam, cam_u[obs_cam])
    )
    return jnp.linalg.norm(proj - obs_xy, axis=-1)


def _build_sparse_schur_pairs(
    obs_pt: np.ndarray,
    obs_img: np.ndarray,
    n_pose_real: int,
    max_pairs: int = _BA_SPARSE_SCHUR_MAX_PAIRS,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Build exact within-track upper-triangular observation pairs for O(nnz) Schur assembly."""
    if obs_pt.shape[0] == 0 or n_pose_real <= 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    act_idx = np.nonzero(obs_img < n_pose_real)[0].astype(np.int32)
    if act_idx.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)
    p_act = obs_pt[act_idx]
    is_new = np.empty(p_act.shape[0], dtype=bool)
    is_new[0] = True
    is_new[1:] = p_act[1:] != p_act[:-1]
    run_starts = np.nonzero(is_new)[0]
    run_lens = np.diff(np.append(run_starts, p_act.shape[0]))
    total_pairs = int(np.sum(run_lens * (run_lens + 1) // 2))
    if total_pairs > max_pairs:
        return None
    m1_parts: List[np.ndarray] = []
    m2_parts: List[np.ndarray] = []
    for k in np.unique(run_lens):
        k_i = int(k)
        st_k = run_starts[run_lens == k_i]
        a, b = np.triu_indices(k_i)
        m1_parts.append(act_idx[(st_k[:, None] + a[None, :]).ravel()])
        m2_parts.append(act_idx[(st_k[:, None] + b[None, :]).ravel()])
    return np.concatenate(m1_parts, axis=0), np.concatenate(m2_parts, axis=0)


def _run_bundle_adjustment_core(
    Rs_init: np.ndarray,
    ts_init: np.ndarray,
    pts3d_init: np.ndarray,
    cam_init_np: np.ndarray,
    intr_cam_idx_np: np.ndarray,
    intr_basis_np: np.ndarray,
    img_cam_indices: np.ndarray,
    obs_img_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    *,
    obs_mask_in: Optional[np.ndarray] = None,
    fixed_img_mask: np.ndarray | None = None,
    pose_prior_positions: Optional[np.ndarray] = None,
    pose_prior_weights: Optional[np.ndarray] = None,
    cfg: BAConfig,
    return_obs_errors: bool = False,
    return_device_arrays: bool = False,
):
    """Shared bucketed BA driver returning ``BAResult`` (and optionally device-resident outputs)."""
    dtype = jnp.float64 if (cfg.use_float64 and jax.config.jax_enable_x64) else jnp.float32
    np_dtype = np.float64 if (cfg.use_float64 and jax.config.jax_enable_x64) else np.float32

    N_img = Rs_init.shape[0]
    N_pts = pts3d_init.shape[0]
    N_cam = cam_init_np.shape[0]
    M = obs_xy.shape[0]

    backend = str(cfg.backend).strip().lower()
    if backend not in ("ceres", "caspar"):
        raise ValueError(f"Unsupported BA backend '{cfg.backend}'; expected 'ceres' or 'caspar'.")

    if N_img == 0 or N_cam == 0 or N_pts == 0 or M == 0:
        cam_u_empty = (
            np.asarray(cam_init_np, dtype=np_dtype).copy()
            if N_cam > 0
            else np.zeros((0, UNIFIED_DIM), dtype=np_dtype)
        )
        noop_res = BAResult(
            Rs=np.asarray(Rs_init, dtype=np_dtype).copy(),
            ts=np.asarray(ts_init, dtype=np_dtype).copy(),
            pts3d=np.asarray(pts3d_init, dtype=np_dtype).copy(),
            cam_unified=cam_u_empty,
            initial_cost=0.0,
            final_cost=0.0,
            initial_rmse=0.0,
            final_rmse=0.0,
            num_iterations=0,
            solver_mode="noop",
            obs_errors=np.zeros((0,), dtype=np.float64) if return_obs_errors else None,
        )
        if return_device_arrays:
            return noop_res, None
        return noop_res

    has_priors = pose_prior_positions is not None and pose_prior_weights is not None
    if has_priors:
        pose_prior_positions = np.asarray(pose_prior_positions, dtype=np_dtype).copy()
        pose_prior_weights = np.asarray(pose_prior_weights, dtype=np_dtype).copy()
        if pose_prior_weights.ndim == 1 and pose_prior_weights.shape[0] == N_img:
            pose_prior_weights = np.repeat(pose_prior_weights[:, None], 3, axis=1)
        valid_prior = (
            np.all(np.isfinite(pose_prior_positions), axis=-1)
            & np.all(np.isfinite(pose_prior_weights), axis=-1)
        )
        pose_prior_positions[~valid_prior] = 0.0
        pose_prior_weights[~valid_prior] = 0.0
        pose_prior_weights = np.maximum(pose_prior_weights, np_dtype(0.0))
    num_priors = int(np.sum(np.any(pose_prior_weights > 0, axis=-1))) if has_priors else 0

    if fixed_img_mask is None:
        fixed_mask_np = np.zeros(N_img, dtype=bool)
        # If >= 3 cameras have 3D pose priors, priors anchor the 7-DoF world gauge directly!
        if N_img > 0 and num_priors < 3:
            fixed_mask_np[0] = True
    else:
        fixed_mask_np = np.asarray(fixed_img_mask, dtype=bool)

    D_intr = intr_cam_idx_np.shape[0]
    has_intr = D_intr > 0

    on_gpu = is_gpu_backend()

    N_img_b = camera_bucket_size(N_img)
    # Decouple N_pts_b and M_b with coarse 4x buckets so dense-visibility scenes
    # (e.g., 6K pts x 360K obs) do not inflate N_pts_b by 16x-22x into dummy Schur chunks.
    N_pts_b = coarse_bucket_size(max(N_pts, 1), min_bucket=512, factor=4)
    M_b = coarse_bucket_size(max(M, 1), min_bucket=2048, factor=4)

    N_cam_b = coarse_bucket_size(N_cam, min_bucket=4, factor=4)

    use_caspar = backend == "caspar"
    linear_solver = str(cfg.linear_solver).strip().lower()
    pcg_prec = str(cfg.pcg_preconditioner).strip().lower()

    elem_bytes = 8 if dtype == jnp.float64 else 4
    D_intr_est = (
        coarse_bucket_size(max(D_intr, 1), min_bucket=4, factor=4)
        if (has_intr or on_gpu)
        else 0
    )
    N_var = int(np.sum(~fixed_mask_np))
    perm_img: Optional[np.ndarray] = None
    inv_perm_img: Optional[np.ndarray] = None
    compact_active = False
    use_sparse_direct = (
        (not use_caspar)
        and (linear_solver in ("sparse_direct", "cudss"))
        and (not has_intr)
    )
    if use_caspar:
        N_pose_b = N_img_b
        use_cholesky = False
        use_matrix_free = False
        solver_mode = "caspar"
        has_intr_exec = has_intr
    elif use_sparse_direct:
        N_pose_b = N_img_b
        use_cholesky = False
        use_matrix_free = False
        solver_mode = "sparse_direct"
        has_intr_exec = False
    else:
        cand_pose_b = camera_bucket_size(max(N_var, 1)) if (0 < N_var < N_img) else N_img_b
        compact_active = cand_pose_b < N_img_b
        N_pose_b_tent = cand_pose_b if compact_active else N_img_b
        S_bytes = (6 * N_pose_b_tent + D_intr_est) ** 2 * elem_bytes
        if linear_solver == "pcg":
            use_cholesky = False
        elif linear_solver == "cholesky":
            use_cholesky = S_bytes <= _BA_CHOLESKY_MAX_S_BYTES
        else:
            use_cholesky = (
                (not cfg.matrix_free_jvp)
                and (N_var <= cfg.dense_schur_max_cams)
                and (S_bytes <= _BA_CHOLESKY_MAX_S_BYTES)
            )
        use_matrix_free = (not use_cholesky) and (cfg.matrix_free_jvp or M >= cfg.matrix_free_min_obs)
        solver_mode = "cholesky" if use_cholesky else ("pcg_matrix_free" if use_matrix_free else "pcg")
        if compact_active and not use_matrix_free:
            perm_img = np.concatenate(
                [np.nonzero(~fixed_mask_np)[0], np.nonzero(fixed_mask_np)[0]]
            ).astype(np.int32)
            inv_perm_img = np.empty(N_img, dtype=np.int32)
            inv_perm_img[perm_img] = np.arange(N_img, dtype=np.int32)
            Rs_init = Rs_init[perm_img]
            ts_init = ts_init[perm_img]
            img_cam_indices = img_cam_indices[perm_img]
            fixed_mask_np = fixed_mask_np[perm_img]
            if has_priors:
                pose_prior_positions = pose_prior_positions[perm_img]
                pose_prior_weights = pose_prior_weights[perm_img]
            obs_img_idx = inv_perm_img[obs_img_idx]
            N_pose_b = N_pose_b_tent
        else:
            N_pose_b = N_img_b
        # On GPU, unify has_intr=True with masked-off inactive slots when D_intr==0 so
        # local_ba (fixed intrinsics) and global_ba (refined intrinsics) share ONE XLA executable!
        has_intr_exec = bool(has_intr or (on_gpu and not use_matrix_free))

    want_two_level = (
        (not use_cholesky)
        and (not use_sparse_direct)
        and (not compact_active or use_matrix_free or use_caspar)
        and ((pcg_prec == "two_level" and N_img >= 4) or (pcg_prec == "auto" and N_img >= 512))
    )
    if want_two_level:
        from .sparse_schur import compute_camera_clusters

        max_cl = 12 if N_pts_b <= 131072 else 6
        img_cluster_np, cluster_centroids_np, num_coarse_clusters = compute_camera_clusters(
            Rs_init, ts_init, N_img, N_img_b, max_clusters=max_cl
        )
    else:
        img_cluster_np = None
        cluster_centroids_np = None
        num_coarse_clusters = 0
    D_intr_b = coarse_bucket_size(max(D_intr, 1), min_bucket=4, factor=4) if has_intr_exec else 0
    mixed_precision_schur = bool(on_gpu and dtype == jnp.float64)
    elem_s_est = 4 if (mixed_precision_schur or dtype == jnp.float32) else 8
    D_c_est = 6 * N_pose_b + D_intr_b
    w_t_est_bytes = N_pts_b * D_c_est * 3 * elem_s_est
    want_sparse_schur = (
        (not use_caspar)
        and (not use_matrix_free)
        and use_cholesky
        and (w_t_est_bytes > _BA_CHUNKED_SCHUR_BYTES)
        and (N_pts_b >= _BA_CHUNKED_SCHUR_MIN_PTS)
        and ((not has_intr_exec) or (D_intr_b <= UNIFIED_DIM))
    )
    # Sort observations for CASPAR camera tiles and Cholesky Schur modes (ensuring exact
    # reduction-order parity across dense, chunked, and sparse Schur), while keeping PCG
    # scatters unsorted to avoid point-scatter warp contention.
    obs_sort_perm: Optional[np.ndarray] = None
    obs_mask_real = (
        np.asarray(obs_mask_in, dtype=np_dtype)
        if obs_mask_in is not None
        else np.ones(M, dtype=np_dtype)
    )
    if M > 1 and (use_caspar or use_cholesky):
        if use_caspar:
            sort_keys = (obs_img_idx.astype(np.int64) << 32) | obs_pt_idx.astype(np.int64)
        else:
            sort_keys = (obs_pt_idx.astype(np.int64) << 32) | obs_img_idx.astype(np.int64)
        if not bool(np.all(sort_keys[:-1] <= sort_keys[1:])):
            obs_sort_perm = np.argsort(sort_keys, kind="quicksort")
            obs_img_idx = obs_img_idx[obs_sort_perm]
            obs_pt_idx = obs_pt_idx[obs_sort_perm]
            obs_xy = obs_xy[obs_sort_perm]
            if obs_mask_in is not None:
                obs_mask_real = obs_mask_real[obs_sort_perm]

    active_pose_real = np.repeat(~fixed_mask_np, 6)
    if num_priors < 3 and int(np.sum(fixed_mask_np)) == 1 and N_img >= 2:
        fixed_i = int(np.nonzero(fixed_mask_np)[0][0])
        free_indices = np.nonzero(~fixed_mask_np)[0]
        anchor_j = int(free_indices[0])
        C_fix = -Rs_init[fixed_i].T @ ts_init[fixed_i]
        C_anc = -Rs_init[anchor_j].T @ ts_init[anchor_j]
        dom_axis = int(np.argmax(np.abs(Rs_init[anchor_j] @ (C_anc - C_fix))))
        active_pose_real[6 * anchor_j + 3 + dom_axis] = False

    n_pose_real = min(N_img, N_pose_b)
    active_pose_b = pad_array(active_pose_real[: 6 * n_pose_real], 6 * N_pose_b, fill_value=False)
    active_intr_b = (
        pad_array(np.ones(D_intr, dtype=bool), D_intr_b, fill_value=False)
        if has_intr_exec
        else np.zeros((0,), dtype=bool)
    )
    active_c_b = np.concatenate([active_pose_b, active_intr_b], axis=0)

    Rs_pad = np.broadcast_to(np.eye(3, dtype=np_dtype), (N_img_b, 3, 3)).copy()
    Rs_pad[:N_img] = Rs_init.astype(np_dtype)
    ts_pad = pad_array(ts_init.astype(np_dtype), N_img_b, fill_value=0.0)
    pts_pad = np.zeros((N_pts_b, 3), dtype=np_dtype)
    pts_pad[:, 2] = 1.0
    pts_pad[:N_pts] = pts3d_init.astype(np_dtype)
    cam_u_pad = np.repeat(cam_init_np[0:1].astype(np_dtype), N_cam_b, axis=0)
    cam_u_pad[:N_cam] = cam_init_np.astype(np_dtype)

    prior_pos_pad = np.zeros((N_img_b, 3), dtype=np_dtype)
    prior_w_pad = np.zeros((N_img_b, 3), dtype=np_dtype)
    if has_priors:
        prior_pos_pad[:N_img] = pose_prior_positions.astype(np_dtype)
        prior_w_pad[:N_img] = pose_prior_weights.astype(np_dtype)

    img_cam_pad = pad_array(img_cam_indices.astype(np.int32), N_img_b, fill_value=0)

    caspar_slots: Optional[np.ndarray] = None
    if use_caspar:
        counts = np.bincount(obs_img_idx.astype(np.int32), minlength=N_img) if M > 0 else np.zeros(N_img, dtype=np.int64)
        img_tiles = (counts + 127) // 128
        T_real = max(int(img_tiles.sum()), 1)
        M_need = max(M, T_real * 128)
        if M_need > M_b:
            min_mb = 262144 if on_gpu else 65536
            M_b = bucket_size(M_need, min_bucket=min_mb)
        T_b = M_b // 128
        # Spread dummy slots across UNUSED padding entities [N_real, N_b) (Z=1.0, R=I, t=0)
        # to eliminate both atomicAdd contention AND 0.0 * Inf = NaN overflow!
        obs_img_pad = dummy_spread(M_b, N_img, N_img_b)
        obs_cam_pad = dummy_spread(M_b, N_cam, N_cam_b)
        obs_pt_pad = dummy_spread(M_b, N_pts, N_pts_b)
        obs_xy_pad = np.zeros((M_b, 2), dtype=np_dtype)
        obs_mask_np = np.zeros(M_b, dtype=np_dtype)
        if M > 0:
            tile_starts = np.cumsum(img_tiles) - img_tiles
            img_obs_starts = np.cumsum(counts) - counts
            oi_i32 = obs_img_idx.astype(np.int32)
            caspar_slots = tile_starts[oi_i32] * 128 + (np.arange(M, dtype=np.int32) - img_obs_starts[oi_i32])
            obs_img_pad[caspar_slots] = oi_i32
            obs_cam_pad[caspar_slots] = img_cam_indices[oi_i32].astype(np.int32)
            obs_pt_pad[caspar_slots] = obs_pt_idx.astype(np.int32)
            obs_xy_pad[caspar_slots] = obs_xy.astype(np_dtype)
            obs_mask_np[caspar_slots] = obs_mask_real
        tile_img_pad = dummy_spread(T_b, N_img, N_img_b)
        tile_cam_pad = dummy_spread(T_b, N_cam, N_cam_b)
        if M > 0:
            tile_img_real = np.repeat(np.arange(N_img, dtype=np.int32), img_tiles)
            n_tr = tile_img_real.shape[0]
            tile_img_pad[:n_tr] = tile_img_real
            tile_cam_pad[:n_tr] = img_cam_indices[tile_img_real].astype(np.int32)
    else:
        n_pad = M_b - M
        obs_img_pad = np.concatenate([obs_img_idx.astype(np.int32), dummy_spread(n_pad, N_img, N_img_b)])
        obs_cam_pad = np.concatenate([img_cam_indices[obs_img_idx].astype(np.int32), dummy_spread(n_pad, N_cam, N_cam_b)])
        obs_pt_pad = np.concatenate(
            [obs_pt_idx.astype(np.int32), dummy_spread(n_pad, N_pts, N_pts_b, sorted_order=use_cholesky)]
        )
        obs_xy_pad = pad_array(obs_xy.astype(np_dtype), M_b, fill_value=0.0)
        obs_mask_np = np.zeros(M_b, dtype=np_dtype)
        obs_mask_np[:M] = obs_mask_real

    intr_scales_real = np.ones(D_intr, dtype=np_dtype)
    for k in range(D_intr):
        ci = int(intr_cam_idx_np[k])
        if np.any(intr_basis_np[k, :4] > 0.5):
            intr_scales_real[k] = max(100.0, float(cam_init_np[ci, 0]))
    if has_intr_exec:
        intr_cam_idx_b = pad_array(intr_cam_idx_np.astype(np.int32), D_intr_b, fill_value=0)
        intr_basis_b = pad_array(intr_basis_np.astype(np_dtype), D_intr_b, fill_value=0.0)
        intr_scales_b = pad_array(intr_scales_real, D_intr_b, fill_value=1.0)
    else:
        intr_cam_idx_b = np.zeros((0,), dtype=np.int32)
        intr_basis_b = np.zeros((0, UNIFIED_DIM), dtype=np_dtype)
        intr_scales_b = np.zeros((0,), dtype=np_dtype)

    active_c_pad = active_c_b.astype(np_dtype)
    is_brown_conrady = bool(
        all(int(round(float(cam_init_np[ci, FAMILY_SLOT]))) == 0 for ci in range(N_cam))
    )

    loss_id_np = np.int32(_LOSS_TYPE_TO_ID.get(cfg.loss_type, 1))
    max_iters_np = np.int32(cfg.max_iterations)

    if use_caspar:
        cam_lists = [[] for _ in range(N_cam_b)]
        if has_intr and is_brown_conrady:
            for k in range(D_intr):
                cam_lists[int(intr_cam_idx_np[k])].append(k)
            max_k = max((len(lst) for lst in cam_lists), default=0)
        else:
            max_k = 0
        if has_intr and is_brown_conrady and max_k <= 12:
            K_c = 4 if max_k <= 4 else (8 if max_k <= 8 else 12)
            cam_intr_idx_np = np.zeros((N_cam_b, K_c), dtype=np.int32)
            cam_intr_mask_np = np.zeros((N_cam_b, K_c), dtype=np.float32)
            for ci, lst in enumerate(cam_lists):
                for j, k in enumerate(lst):
                    cam_intr_idx_np[ci, j] = k
                    cam_intr_mask_np[ci, j] = 1.0
            use_dense_intr_precond = False
        else:
            cam_intr_idx_np = np.zeros((0, 0), dtype=np.int32)
            cam_intr_mask_np = np.zeros((0, 0), dtype=np.float32)
            use_dense_intr_precond = bool(has_intr and D_intr_b <= 16)
        (
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            tile_img_j,
            tile_cam_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
            cam_intr_idx_j,
            cam_intr_mask_j,
        ) = jax.device_put(
            (
                Rs_pad,
                ts_pad,
                pts_pad,
                cam_u_pad,
                img_cam_pad,
                obs_img_pad,
                obs_cam_pad,
                obs_pt_pad,
                tile_img_pad,
                tile_cam_pad,
                obs_xy_pad,
                obs_mask_np,
                prior_pos_pad,
                prior_w_pad,
                active_c_pad,
                intr_cam_idx_b,
                intr_basis_b,
                intr_scales_b,
                cam_intr_idx_np,
                cam_intr_mask_np,
            )
        )
        ba_out = _run_ba_lm_caspar_gpu(
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            tile_img_j,
            tile_cam_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
            cam_intr_idx_j,
            cam_intr_mask_j,
            np_dtype(cfg.loss_scale),
            np_dtype(cfg.caspar_diag_init),
            np_dtype(cfg.caspar_diag_min),
            np_dtype(cfg.caspar_diag_exit_value),
            np_dtype(cfg.caspar_diag_scaling_up),
            np_dtype(cfg.caspar_diag_scaling_down),
            np_dtype(cfg.tol_cost),
            np_dtype(cfg.tol_step),
            np_dtype(cfg.caspar_pcg_rel_error_exit),
            np.int32(cfg.caspar_solver_iter_max),
            loss_id_np,
            has_intr,
            np.int32(N_cam_b),
            np.int32(cfg.caspar_pcg_max_iters),
            is_brown_conrady,
            use_dense_intr_precond,
            np.bool_(cfg.caspar_adaptive_pcg_tol),
            jax.device_put(img_cluster_np) if want_two_level else None,
            jax.device_put(cluster_centroids_np) if want_two_level else None,
            num_coarse_clusters,
        )
    elif use_sparse_direct:
        from .sparse_schur import run_sparse_direct_ba_lm

        (
            Rs_sd,
            ts_sd,
            pts_sd,
            init_c_sd,
            fin_c_sd,
            init_r_sd,
            fin_r_sd,
            iters_sd,
            sd_backend_used,
        ) = run_sparse_direct_ba_lm(
            Rs_init,
            ts_init,
            pts3d_init,
            cam_init_np,
            img_cam_indices,
            obs_img_idx,
            obs_pt_idx,
            obs_xy,
            active_pose_real,
            obs_mask=obs_mask_real,
            pose_prior_positions=pose_prior_positions if has_priors else None,
            pose_prior_weights=pose_prior_weights if has_priors else None,
            loss_type=cfg.loss_type,
            loss_scale=cfg.loss_scale,
            init_damping=cfg.init_damping,
            min_damping=cfg.min_damping,
            max_damping=cfg.max_damping,
            tol_cost=cfg.tol_cost,
            tol_step=cfg.tol_step,
            max_iterations=cfg.max_iterations,
            backend="cudss" if linear_solver == "cudss" else "auto",
        )
        solver_mode = f"sparse_direct_{sd_backend_used}"
        obs_errors_sd: Optional[np.ndarray] = None
        if return_obs_errors:
            err_sd = _eval_obs_reproj_errors_jit(
                jnp.asarray(Rs_sd, dtype=jnp.float64),
                jnp.asarray(ts_sd, dtype=jnp.float64),
                jnp.asarray(pts_sd, dtype=jnp.float64),
                jnp.asarray(cam_init_np, dtype=jnp.float64),
                jnp.asarray(obs_img_idx, dtype=jnp.int32),
                jnp.asarray(img_cam_indices[obs_img_idx], dtype=jnp.int32),
                jnp.asarray(obs_pt_idx, dtype=jnp.int32),
                jnp.asarray(obs_xy, dtype=jnp.float64),
                is_brown_conrady=is_brown_conrady,
            )
            obs_errors_sd = np.asarray(jax.device_get(err_sd), dtype=np.float64)
        res_sd = BAResult(
            Rs=Rs_sd,
            ts=ts_sd,
            pts3d=pts_sd,
            cam_unified=cam_init_np.astype(np.float64, copy=False),
            initial_cost=init_c_sd,
            final_cost=fin_c_sd,
            initial_rmse=init_r_sd,
            final_rmse=fin_r_sd,
            num_iterations=iters_sd,
            solver_mode=solver_mode,
            obs_errors=obs_errors_sd,
        )
        if return_device_arrays:
            return res_sd, (
                jnp.asarray(Rs_sd, dtype=dtype),
                jnp.asarray(ts_sd, dtype=dtype),
                jnp.asarray(pts_sd, dtype=dtype),
                jnp.asarray(cam_init_np, dtype=dtype),
            )
        return res_sd
    elif use_matrix_free:
        (
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
        ) = jax.device_put(
            (
                Rs_pad,
                ts_pad,
                pts_pad,
                cam_u_pad,
                img_cam_pad,
                obs_img_pad,
                obs_cam_pad,
                obs_pt_pad,
                obs_xy_pad,
                obs_mask_np,
                prior_pos_pad,
                prior_w_pad,
                active_c_pad,
                intr_cam_idx_b,
                intr_basis_b,
                intr_scales_b,
            )
        )
        ba_out = _run_ba_lm_matrix_free_gpu(
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
            np_dtype(cfg.loss_scale),
            np_dtype(cfg.init_damping),
            np_dtype(cfg.min_damping),
            np_dtype(cfg.max_damping),
            np_dtype(cfg.tol_cost),
            np_dtype(cfg.tol_step),
            np_dtype(cfg.pcg_tol),
            max_iters_np,
            loss_id_np,
            has_intr,
            np.int32(N_cam_b),
            np.int32(cfg.pcg_max_iters),
            is_brown_conrady,
            jax.device_put(img_cluster_np) if want_two_level else None,
            jax.device_put(cluster_centroids_np) if want_two_level else None,
            num_coarse_clusters,
        )
    else:
        pairs = (
            _build_sparse_schur_pairs(obs_pt_idx, obs_img_idx, n_pose_real)
            if want_sparse_schur
            else None
        )
        use_sparse_schur = pairs is not None
        if use_sparse_schur:
            pm1_np, pm2_np = pairs
            n_pairs_real_val = int(pm1_np.shape[0])
            P_pairs_b = bucket_size(max(n_pairs_real_val, 1), min_bucket=65536)
            pair_m1_np = pad_array(pm1_np.astype(np.int32, copy=False), P_pairs_b, fill_value=0)
            pair_m2_np = pad_array(pm2_np.astype(np.int32, copy=False), P_pairs_b, fill_value=0)
        else:
            n_pairs_real_val = 0
            pair_m1_np = np.zeros((0,), dtype=np.int32)
            pair_m2_np = np.zeros((0,), dtype=np.int32)
        (
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
            pair_m1_j,
            pair_m2_j,
        ) = jax.device_put(
            (
                Rs_pad,
                ts_pad,
                pts_pad,
                cam_u_pad,
                img_cam_pad,
                obs_img_pad,
                obs_cam_pad,
                obs_pt_pad,
                obs_xy_pad,
                obs_mask_np,
                prior_pos_pad,
                prior_w_pad,
                active_c_pad,
                intr_cam_idx_b,
                intr_basis_b,
                intr_scales_b,
                pair_m1_np,
                pair_m2_np,
            )
        )
        ba_out = _run_ba_lm_gpu(
            Rs_j,
            ts_j,
            pts_j,
            cam_u_j,
            img_cam_j,
            obs_img_j,
            obs_cam_j,
            obs_pt_j,
            obs_xy_j,
            obs_mask_j,
            prior_pos_j,
            prior_w_j,
            active_c_j,
            intr_cam_idx_j,
            intr_basis_j,
            intr_scales_j,
            np_dtype(cfg.loss_scale),
            np_dtype(cfg.init_damping),
            np_dtype(cfg.min_damping),
            np_dtype(cfg.max_damping),
            np_dtype(cfg.tol_cost),
            np_dtype(cfg.tol_step),
            np_dtype(cfg.pcg_tol),
            max_iters_np,
            loss_id_np,
            use_cholesky,
            has_intr_exec,
            np.int32(N_cam_b),
            np.int32(cfg.pcg_max_iters),
            is_brown_conrady,
            mixed_precision_schur,
            pair_m1_j,
            pair_m2_j,
            np.int32(n_pairs_real_val),
            use_sparse_schur,
            np.int32(N_pts),
            jax.device_put(img_cluster_np) if want_two_level else None,
            jax.device_put(cluster_centroids_np) if want_two_level else None,
            num_coarse_clusters,
        )

    Rs_d, ts_d, pts_d, cam_u_d = ba_out[0], ba_out[1], ba_out[2], ba_out[3]
    err_d = (
        _eval_obs_reproj_errors_jit(
            Rs_d, ts_d, pts_d, cam_u_d, obs_img_j, obs_cam_j, obs_pt_j, obs_xy_j,
            is_brown_conrady=is_brown_conrady,
        )
        if return_obs_errors
        else None
    )

    if err_d is not None:
        (
            Rs_h,
            ts_h,
            pts_h,
            cam_u_h,
            init_cost_h,
            final_cost_h,
            init_rmse_h,
            final_rmse_h,
            iters_done_h,
            err_h,
        ) = jax.device_get((*ba_out, err_d))
        err_real = (
            np.asarray(err_h, dtype=np.float64)[caspar_slots]
            if caspar_slots is not None
            else np.asarray(err_h, dtype=np.float64)[:M]
        )
        if obs_sort_perm is not None:
            obs_errors_out = np.empty(M, dtype=np.float64)
            obs_errors_out[obs_sort_perm] = err_real
        else:
            obs_errors_out = err_real
    else:
        (
            Rs_h,
            ts_h,
            pts_h,
            cam_u_h,
            init_cost_h,
            final_cost_h,
            init_rmse_h,
            final_rmse_h,
            iters_done_h,
        ) = jax.device_get(ba_out)
        obs_errors_out = None

    Rs_out = np.asarray(Rs_h, dtype=np.float64)[:N_img]
    ts_out = np.asarray(ts_h, dtype=np.float64)[:N_img]
    if inv_perm_img is not None:
        Rs_out = Rs_out[inv_perm_img]
        ts_out = ts_out[inv_perm_img]

    res = BAResult(
        Rs=Rs_out,
        ts=ts_out,
        pts3d=np.asarray(pts_h, dtype=np.float64)[:N_pts],
        cam_unified=np.asarray(cam_u_h, dtype=np.float64)[:N_cam],
        initial_cost=float(init_cost_h),
        final_cost=float(final_cost_h),
        initial_rmse=float(init_rmse_h),
        final_rmse=float(final_rmse_h),
        num_iterations=int(iters_done_h),
        solver_mode=solver_mode,
        obs_errors=obs_errors_out,
    )
    if return_device_arrays:
        if inv_perm_img is not None:
            inv_perm_j = jax.device_put(inv_perm_img)
            Rs_dev = Rs_d[:N_img][inv_perm_j]
            ts_dev = ts_d[:N_img][inv_perm_j]
        else:
            Rs_dev = Rs_d[:N_img]
            ts_dev = ts_d[:N_img]
        return res, (Rs_dev, ts_dev, pts_d[:N_pts], cam_u_d[:N_cam])
    return res


def run_bundle_adjustment(
    Rs_init: np.ndarray,
    ts_init: np.ndarray,
    pts3d_init: np.ndarray,
    cameras: List[Camera],
    img_cam_indices: np.ndarray,
    obs_img_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    fixed_img_mask: np.ndarray | None = None,
    pose_prior_positions: Optional[np.ndarray] = None,
    pose_prior_weights: Optional[np.ndarray] = None,
    config: BAConfig | None = None,
    *,
    return_obs_errors: bool = False,
) -> BAResult:
    """Run Bucketed Sparse Block Schur-Complement LM BA (all 11 camera models + optional Pose Priors)."""
    cfg = config or BAConfig()
    with x64_context(cfg.use_float64):
        if len(cameras) > 0:
            intr_cam_idx_np, intr_basis_np, cam_init_np = _build_intrinsics_mapping(
                cameras,
                refine_focal_length=cfg.refine_focal_length,
                refine_principal_point=cfg.refine_principal_point,
                refine_extra_params=cfg.refine_extra_params,
            )
        else:
            intr_cam_idx_np = np.zeros((0,), dtype=np.int32)
            intr_basis_np = np.zeros((0, UNIFIED_DIM), dtype=np.float64)
            cam_init_np = np.zeros((0, UNIFIED_DIM), dtype=np.float64)
        return _run_bundle_adjustment_core(
            Rs_init,
            ts_init,
            pts3d_init,
            cam_init_np,
            intr_cam_idx_np,
            intr_basis_np,
            img_cam_indices,
            obs_img_idx,
            obs_pt_idx,
            obs_xy,
            fixed_img_mask=fixed_img_mask,
            pose_prior_positions=pose_prior_positions,
            pose_prior_weights=pose_prior_weights,
            cfg=cfg,
            return_obs_errors=return_obs_errors,
            return_device_arrays=False,
        )


def run_bundle_adjustment_scene(
    scene: SceneState,
    *,
    cameras: Optional[List[Camera]] = None,
    fixed_img_mask: Optional[np.ndarray | jax.Array] = None,
    pose_prior_positions: Optional[np.ndarray | jax.Array] = None,
    pose_prior_weights: Optional[np.ndarray | jax.Array] = None,
    config: Optional[BAConfig] = None,
    return_obs_errors: bool = False,
) -> Tuple[SceneState, BAResult]:
    """Run GPU Bundle Adjustment directly on a registered JAX :class:`SceneState` PyTree.

    When ``cameras`` is provided, refines camera intrinsics according to ``config``;
    when ``cameras`` is ``None``, holds camera intrinsics fixed and optimizes poses & 3D points.
    Returns ``(updated_scene_state, BAResult)`` with refined device-resident arrays on ``SceneState``.
    """
    cfg = config or BAConfig()
    with x64_context(cfg.use_float64):
        (
            Rs_h,
            ts_h,
            pts_h,
            cam_u_h,
            img_cam_h,
            obs_img_h,
            obs_pt_h,
            obs_xy_h,
            obs_mask_h,
        ) = jax.device_get(
            (
                scene.Rs,
                scene.ts,
                scene.points3d,
                scene.cam_unified,
                scene.img_cam_idx,
                scene.obs_img,
                scene.obs_pt,
                scene.obs_xy,
                scene.obs_mask,
            )
        )
        cam_u_np = np.asarray(cam_u_h, dtype=np.float64)
        if cameras is not None:
            if cam_u_np.shape != (len(cameras), UNIFIED_DIM):
                raise ValueError(
                    f"scene.cam_unified shape {cam_u_np.shape} does not match "
                    f"expected ({len(cameras)}, {UNIFIED_DIM}) for len(cameras)={len(cameras)}"
                )
            if len(cameras) > 0:
                intr_cam_idx_np, intr_basis_np, _ = _build_intrinsics_mapping(
                    cameras,
                    refine_focal_length=cfg.refine_focal_length,
                    refine_principal_point=cfg.refine_principal_point,
                    refine_extra_params=cfg.refine_extra_params,
                )
            else:
                intr_cam_idx_np = np.zeros((0,), dtype=np.int32)
                intr_basis_np = np.zeros((0, UNIFIED_DIM), dtype=np.float64)
        else:
            intr_cam_idx_np = np.zeros((0,), dtype=np.int32)
            intr_basis_np = np.zeros((0, UNIFIED_DIM), dtype=np.float64)
        cam_init_np = cam_u_np

        fixed_h = np.asarray(jax.device_get(fixed_img_mask), dtype=bool) if fixed_img_mask is not None else None
        p_pos_h = (
            np.asarray(jax.device_get(pose_prior_positions), dtype=np.float64)
            if pose_prior_positions is not None
            else None
        )
        p_w_h = (
            np.asarray(jax.device_get(pose_prior_weights), dtype=np.float64)
            if pose_prior_weights is not None
            else None
        )

        res, dev_arrays = _run_bundle_adjustment_core(
            np.asarray(Rs_h),
            np.asarray(ts_h),
            np.asarray(pts_h),
            cam_init_np,
            intr_cam_idx_np,
            intr_basis_np,
            np.asarray(img_cam_h, dtype=np.int32),
            np.asarray(obs_img_h, dtype=np.int32),
            np.asarray(obs_pt_h, dtype=np.int32),
            np.asarray(obs_xy_h),
            obs_mask_in=np.asarray(obs_mask_h),
            fixed_img_mask=fixed_h,
            pose_prior_positions=p_pos_h,
            pose_prior_weights=p_w_h,
            cfg=cfg,
            return_obs_errors=return_obs_errors,
            return_device_arrays=True,
        )
        if dev_arrays is None:
            return scene, res
        Rs_dev, ts_dev, pts_dev, cam_u_dev = dev_arrays
        updated = scene.replace(
            Rs=Rs_dev,
            ts=ts_dev,
            points3d=pts_dev,
            cam_unified=cam_u_dev,
        )
        return updated, res


__all__ = [
    "BAResult",
    "RigBAResult",
    "run_bundle_adjustment",
    "run_bundle_adjustment_scene",
    "run_rig_bundle_adjustment",
]

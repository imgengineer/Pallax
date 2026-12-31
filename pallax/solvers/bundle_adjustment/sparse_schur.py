"""Large-scale sparse Schur complement BA solvers & two-level SE(3) preconditioners.

Provides two complementary upgrades for large-scale Bundle Adjustment (hundreds to
thousands of cameras, corridors, and wide-loop scenes):

  1. **Two-Level SE(3) Rigid-Cluster Additive Schwarz Preconditioner**
     (pure JAX GPU, 100% JIT-compatible, mathematically guaranteed SPD):
     Builds a physical coarse space ``Z`` whose ``6`` basis vectors per camera
     cluster span exact 3D rigid-body SE(3) motions ``(omega_g, v_g)`` around
     each cluster's camera centroid. Forms the exact coarse Galerkin Schur
     complement ``S_coarse = Z^T S Z`` in one GPU pass (no repeated matvecs!),
     factors ``S_coarse`` once per LM damping trial, and applies the additive
     two-level preconditioner:

         ``M_2lvl^{-1} r = M_BJ^{-1} r + Z (Z^T S Z)^{-1} Z^T r``

     Because ``M_BJ^{-1}`` is SPD and ``Z S_coarse^{-1} Z^T`` is SPSD,
     ``M_2lvl^{-1}`` is strictly SPD for any camera graph topology while
     eliminating slow low-frequency corridor/loop drift modes in PCG.

  2. **Optional Sparse-Direct Schur Backend (NVIDIA ``cuDSS`` / ``nvmath`` +
     SciPy ``splu`` fallback)**:
     Assembles the reduced camera Schur complement ``S = U + lam*D - W V^{-1} W^T``
     directly in sparse CSR format (``O(E_covis)`` memory instead of ``O(N_cam^2)``)
     and solves ``S dx_c = rhs_c`` via ``nvmath.sparse.advanced.DirectSolver`` /
     ``nvidia.cudss`` when installed, or ``scipy.sparse.linalg.splu`` fallback.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic.linalg import solve_spd_dense_gpu


@lru_cache(maxsize=1)
def has_cudss() -> bool:
    """Return True if NVIDIA cuDSS bindings (``nvmath`` or ``nvidia.cudss``) are available."""
    try:
        if importlib.util.find_spec("nvmath") is not None and importlib.util.find_spec("nvmath.sparse.advanced") is not None:
            from nvmath.sparse.advanced import DirectSolver  # type: ignore  # noqa: F401

            return True
    except Exception:
        pass
    try:
        if importlib.util.find_spec("nvidia") is not None and importlib.util.find_spec("nvidia.cudss") is not None:
            import nvidia.cudss  # type: ignore  # noqa: F401

            return True
    except Exception:
        pass
    return False


def compute_camera_clusters(
    Rs_np: np.ndarray,
    ts_np: np.ndarray,
    n_real: int,
    n_padded: int,
    *,
    obs_img_idx: Optional[np.ndarray] = None,
    obs_pt_idx: Optional[np.ndarray] = None,
    num_clusters: Optional[int] = None,
    max_clusters: int = 12,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Partition ``n_real`` cameras into ``G`` spatially coherent clusters for SE(3) deflation.

    Uses camera centers ``C_i = -R_i^T t_i`` ordered along the principal spatial axis
    (PCA 1st eigenvector — ideal for corridors, street loops, and aerial strips) with
    greedy spatial splitting, returning ``(img_cluster_id[n_padded], cluster_centroids[G, 3], G)``.
    """
    del obs_img_idx, obs_pt_idx  # reserved for future graph-partitioning refinements
    if n_real <= 0:
        return np.zeros((n_padded,), dtype=np.int32), np.zeros((1, 3), dtype=np.float32), 1

    if num_clusters is None:
        g_raw = max(2, min(int(max_clusters), max(2, int(n_real) // 16)))
    else:
        g_raw = max(1, min(int(max_clusters), int(num_clusters), int(n_real)))
    G = int(min(g_raw, max(1, int(n_real))))

    # Camera centers C_i = -R_i^T t_i
    R_r = np.asarray(Rs_np, dtype=np.float64)[:n_real]
    t_r = np.asarray(ts_np, dtype=np.float64)[:n_real]
    centers = -np.einsum("nji,nj->ni", R_r, t_r)
    finite = np.all(np.isfinite(centers), axis=-1)
    if np.any(finite):
        med_c = np.median(centers[finite], axis=0)
        centers = np.where(finite[:, None], centers, med_c[None, :])
    else:
        centers = np.zeros((n_real, 3), dtype=np.float64)

    # Project onto dominant spatial axis (3x3 Gram matrix -> instant O(N) eigendecomposition)
    c_mean = centers.mean(axis=0, keepdims=True)
    c_rel = centers - c_mean
    cov = c_rel.T @ c_rel
    if float(np.trace(cov)) > 1e-18:
        _, evecs = np.linalg.eigh(cov)
        axis = evecs[:, -1]
        proj = c_rel @ axis
        order = np.argsort(proj, kind="stable")
    else:
        order = np.arange(n_real, dtype=np.int64)

    cluster_id = np.zeros((n_padded,), dtype=np.int32)
    centroids = np.zeros((G, 3), dtype=np.float32)
    for g in range(G):
        lo = (g * n_real) // G
        hi = ((g + 1) * n_real) // G
        if hi <= lo:
            continue
        idx_g = order[lo:hi]
        cluster_id[idx_g] = g
        centroids[g] = centers[idx_g].mean(axis=0).astype(np.float32)
    if n_padded > n_real:
        cluster_id[n_real:] = 0
    return cluster_id, centroids, G


def build_se3_cluster_prolongation(
    Rs_s: jnp.ndarray,
    active_pose_s: jnp.ndarray,
    img_cluster: jnp.ndarray,
    cluster_centroids: jnp.ndarray,
) -> jnp.ndarray:
    """Build per-camera active SE(3) coarse prolongation blocks ``P_act (N_img, 6, 6)``.

    Maps a cluster world-frame rigid twist ``[omega_g; v_g]`` around ``C_g`` to
    left-perturbation camera pose increments ``[d_omega_i; d_t_i]``:
      - ``d_omega_i = R_i @ omega_g``
      - ``d_t_i     = R_i @ (C_g x omega_g + v_g) = (R_i @ [C_g]_x) @ omega_g + R_i @ v_g``
    Masked row-wise by ``active_pose_s`` so fixed cameras/gauge DOFs remain strictly zero.
    """
    sdtype = Rs_s.dtype
    N_img = Rs_s.shape[0]
    C_g = cluster_centroids[img_cluster].astype(sdtype)  # (N_img, 3)
    cx, cy, cz = C_g[:, 0], C_g[:, 1], C_g[:, 2]
    z = jnp.zeros_like(cx)
    # Skew-symmetric [C_g]_x
    skew_C = jnp.stack(
        [
            jnp.stack([z, -cz, cy], axis=-1),
            jnp.stack([cz, z, -cx], axis=-1),
            jnp.stack([-cy, cx, z], axis=-1),
        ],
        axis=-2,
    )  # (N_img, 3, 3)
    R_skew_C = jnp.einsum("nij,njk->nik", Rs_s, skew_C)
    Z3 = jnp.zeros((N_img, 3, 3), dtype=sdtype)
    top = jnp.concatenate([Rs_s, Z3], axis=-1)       # (N_img, 3, 6)
    bot = jnp.concatenate([R_skew_C, Rs_s], axis=-1)  # (N_img, 3, 6)
    P_raw = jnp.concatenate([top, bot], axis=-2)      # (N_img, 6, 6)
    act = (active_pose_s.reshape(N_img, 6) > jnp.asarray(0.5, dtype=sdtype)).astype(sdtype)
    return P_raw * act[:, :, None]


def assemble_and_invert_two_level_coarse_schur(
    J_pose_s: jnp.ndarray,
    J_pt_s: jnp.ndarray,
    w_s: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    V_inv_s: jnp.ndarray,
    H_prior_s: jnp.ndarray,
    U_damp_pose_s: jnp.ndarray,
    P_act: jnp.ndarray,
    img_cluster: jnp.ndarray,
    *,
    num_clusters: int,
    n_pts: int,
) -> jnp.ndarray:
    """Assemble and invert the exact ``(6*G, 6*G)`` coarse Galerkin Schur matrix ``S_coarse = Z^T S Z``.

    Computed in a single GPU pass over observations (zero PCG matvec probes) with
    ``O(G * N_pts)`` compact memory and safe diagonal fallback for empty/fixed clusters.
    Returns ``S_coarse_inv (6*G, 6*G)`` in ``J_pose_s.dtype``.
    """
    sdtype = J_pose_s.dtype
    G = int(num_clusters)
    D_g = 6 * G
    obs_c = img_cluster[obs_img]  # (M,)
    P_m = P_act[obs_img]  # (M, 6, 6)

    # Coarse observation Jacobian: J_c (M, 2, 6) = J_pose (M, 2, 6) @ P_act (M, 6, 6)
    J_c = jnp.einsum("mri,mij->mrj", J_pose_s, P_m)
    wJ_c = J_c * w_s[:, None, None]

    # 1) Block-diagonal coarse U_coarse (G, 6, 6) = sum_{m in g} w_m J_c^T J_c + P^T (H_prior + U_damp) P
    U_obs_g = jnp.zeros((G, 6, 6), dtype=sdtype).at[obs_c].add(
        jnp.einsum("mri,mrj->mij", wJ_c, J_c)
    )
    H_pd_img = H_prior_s + U_damp_pose_s[:, :, None] * jnp.eye(6, dtype=sdtype)[None, :, :]
    H_pd_c = jnp.einsum("nji,njk,nkl->nil", P_act, H_pd_img, P_act)
    U_g = U_obs_g + jnp.zeros((G, 6, 6), dtype=sdtype).at[img_cluster].add(H_pd_c)

    # Assemble block-diagonal U_coarse into (6*G, 6*G)
    S_coarse = jax.scipy.linalg.block_diag(*[U_g[g] for g in range(G)])

    # 2) Coarse cross-term W_c (G, N_pts, 6, 3) -> W_c V^{-1} W_c^T via single GEMM!
    W_m = jnp.einsum("mri,mrj->mij", wJ_c, J_pt_s)  # (M, 6, 3)
    W_c = jnp.zeros((G, n_pts, 6, 3), dtype=sdtype).at[obs_c, obs_pt].add(W_m)
    W_c_Vinv = jnp.einsum("gpij,pjk->gpik", W_c, V_inv_s)  # (G, N_pts, 6, 3)
    # Reshape to (6*G, 3*N_pts) and perform one cuBLAS GEMM
    A_mat = jnp.transpose(W_c, (0, 2, 1, 3)).reshape(D_g, 3 * n_pts)
    B_mat = jnp.transpose(W_c_Vinv, (0, 2, 1, 3)).reshape(D_g, 3 * n_pts)
    W_Vinv_WT = jnp.matmul(A_mat, B_mat.T, precision=jax.lax.Precision.HIGHEST)

    S_mat = S_coarse - W_Vinv_WT
    S_mat = jnp.asarray(0.5, dtype=sdtype) * (S_mat + S_mat.T)

    # Regularize inactive/zero coarse rows so Cholesky is always well-conditioned,
    # then zero out inactive columns in the inverse so inactive modes contribute 0.
    diag_s = jnp.diag(S_mat)
    scale_s = jnp.maximum(
        jnp.max(jnp.where(jnp.isfinite(diag_s), diag_s, jnp.asarray(0.0, dtype=sdtype))),
        jnp.asarray(1.0, dtype=sdtype),
    )
    active_g = jnp.isfinite(diag_s) & (diag_s > jnp.asarray(1e-10, dtype=sdtype) * scale_s)
    S_reg = jnp.where(active_g[:, None] & active_g[None, :], S_mat, jnp.asarray(0.0, dtype=sdtype))
    S_reg = S_reg + jnp.diag(
        jnp.where(
            active_g,
            jnp.asarray(1e-6, dtype=sdtype) * jnp.maximum(diag_s, jnp.asarray(1e-6, dtype=sdtype)),
            jnp.asarray(1.0, dtype=sdtype),
        )
    )

    # Factor in FP64 for maximal coarse-grid accuracy (small (6*G, 6*G) <= 72x72 system)
    S64 = S_reg.astype(jnp.float64)
    L64 = jnp.linalg.cholesky(S64)
    ok = jnp.all(jnp.isfinite(L64))
    L_safe = jnp.where(ok, L64, jnp.eye(D_g, dtype=jnp.float64))
    inv64 = jax.scipy.linalg.cho_solve((L_safe, True), jnp.eye(D_g, dtype=jnp.float64))

    ok_inv = ok & jnp.all(jnp.isfinite(inv64))
    inv_s = jnp.where(ok_inv, inv64.astype(sdtype), jnp.zeros((D_g, D_g), dtype=sdtype))
    act_mask = active_g.astype(sdtype)
    return inv_s * (act_mask[:, None] * act_mask[None, :])


def precompute_two_level_coarse_terms_from_jxc(
    Rs_s: jnp.ndarray,
    J_xc_s: jnp.ndarray,
    p_rot_s: jnp.ndarray,
    w_s: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    P_act: jnp.ndarray,
    img_cluster: jnp.ndarray,
    *,
    num_clusters: int,
    n_pts: int,
    m_chunk: int = 32768,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Precompute lambda-independent ``(U_obs_g, W_c)`` ONCE per outer LM iteration."""
    from .common import _pose_jac_from_jxc_prot

    sdtype = J_xc_s.dtype
    G = int(num_clusters)
    M_obs = int(obs_img.shape[0])

    def _accum_chunk(carry, sl_data):
        U_acc, W_acc = carry
        oi_c, op_c, jxc_c, prot_c, w_c = sl_data
        oc_c = img_cluster[oi_c]
        J_pose_c = _pose_jac_from_jxc_prot(jxc_c, prot_c, j_lim=jnp.asarray(1e6, dtype=sdtype))
        J_pt_c = jnp.clip(
            jnp.einsum("mri,mij->mrj", jxc_c, Rs_s[oi_c]),
            jnp.asarray(-1e6, dtype=sdtype),
            jnp.asarray(1e6, dtype=sdtype),
        )
        J_c = jnp.einsum("mri,mij->mrj", J_pose_c, P_act[oi_c])
        wJ_c = J_c * w_c[:, None, None]
        U_acc = U_acc.at[oc_c].add(jnp.einsum("mri,mrj->mij", wJ_c, J_c))
        W_acc = W_acc.at[oc_c, op_c].add(jnp.einsum("mri,mrj->mij", wJ_c, J_pt_c))
        return (U_acc, W_acc), None

    U0 = jnp.zeros((G, 6, 6), dtype=sdtype)
    W0 = jnp.zeros((G, n_pts, 6, 3), dtype=sdtype)
    if M_obs <= m_chunk:
        (U_obs_g, W_c), _ = _accum_chunk((U0, W0), (obs_img, obs_pt, J_xc_s, p_rot_s, w_s))
    else:
        n_mc = M_obs // m_chunk
        m_full = n_mc * m_chunk
        (U_obs_g, W_c), _ = jax.lax.scan(
            _accum_chunk,
            (U0, W0),
            (
                obs_img[:m_full].reshape(n_mc, m_chunk),
                obs_pt[:m_full].reshape(n_mc, m_chunk),
                J_xc_s[:m_full].reshape(n_mc, m_chunk, 2, 3),
                p_rot_s[:m_full].reshape(n_mc, m_chunk, 3),
                w_s[:m_full].reshape(n_mc, m_chunk),
            ),
        )
        if m_full < M_obs:
            (U_obs_g, W_c), _ = _accum_chunk(
                (U_obs_g, W_c),
                (obs_img[m_full:], obs_pt[m_full:], J_xc_s[m_full:], p_rot_s[m_full:], w_s[m_full:]),
            )
    return U_obs_g, W_c


def invert_two_level_coarse_schur(
    U_obs_g: jnp.ndarray,
    W_c: jnp.ndarray,
    V_inv_s: jnp.ndarray,
    H_prior_s: jnp.ndarray,
    U_damp_pose_s: jnp.ndarray,
    P_act: jnp.ndarray,
    img_cluster: jnp.ndarray,
    *,
    num_clusters: int,
    n_pts: int,
) -> jnp.ndarray:
    """Cheap per-damping-trial ``(6*G, 6*G)`` coarse Schur GEMM + FP64 Cholesky inverse."""
    sdtype = U_obs_g.dtype
    G = int(num_clusters)
    D_g = 6 * G
    H_pd_img = H_prior_s + U_damp_pose_s[:, :, None] * jnp.eye(6, dtype=sdtype)[None, :, :]
    H_pd_c = jnp.einsum("nji,njk,nkl->nil", P_act, H_pd_img, P_act)
    U_g = U_obs_g + jnp.zeros((G, 6, 6), dtype=sdtype).at[img_cluster].add(H_pd_c)
    S_coarse = jax.scipy.linalg.block_diag(*[U_g[g] for g in range(G)])

    W_c_Vinv = jnp.einsum("gpij,pjk->gpik", W_c, V_inv_s)
    A_mat = jnp.transpose(W_c, (0, 2, 1, 3)).reshape(D_g, 3 * n_pts)
    B_mat = jnp.transpose(W_c_Vinv, (0, 2, 1, 3)).reshape(D_g, 3 * n_pts)
    S_mat = S_coarse - jnp.matmul(A_mat, B_mat.T, precision=jax.lax.Precision.HIGHEST)
    S_mat = jnp.asarray(0.5, dtype=sdtype) * (S_mat + S_mat.T)

    diag_s = jnp.diag(S_mat)
    scale_s = jnp.maximum(
        jnp.max(jnp.where(jnp.isfinite(diag_s), diag_s, jnp.asarray(0.0, dtype=sdtype))),
        jnp.asarray(1.0, dtype=sdtype),
    )
    active_g = jnp.isfinite(diag_s) & (diag_s > jnp.asarray(1e-10, dtype=sdtype) * scale_s)
    S_reg = jnp.where(active_g[:, None] & active_g[None, :], S_mat, jnp.asarray(0.0, dtype=sdtype))
    S_reg = S_reg + jnp.diag(
        jnp.where(
            active_g,
            jnp.asarray(1e-6, dtype=sdtype) * jnp.maximum(diag_s, jnp.asarray(1e-6, dtype=sdtype)),
            jnp.asarray(1.0, dtype=sdtype),
        )
    )
    S64 = S_reg.astype(jnp.float64)
    L64 = jnp.linalg.cholesky(S64)
    ok = jnp.all(jnp.isfinite(L64))
    L_safe = jnp.where(ok, L64, jnp.eye(D_g, dtype=jnp.float64))
    inv64 = jax.scipy.linalg.cho_solve((L_safe, True), jnp.eye(D_g, dtype=jnp.float64))
    ok_inv = ok & jnp.all(jnp.isfinite(inv64))
    inv_s = jnp.where(ok_inv, inv64.astype(sdtype), jnp.zeros((D_g, D_g), dtype=sdtype))
    act_mask = active_g.astype(sdtype)
    return inv_s * (act_mask[:, None] * act_mask[None, :])


def assemble_and_invert_two_level_coarse_schur_from_jxc(
    Rs_s: jnp.ndarray,
    J_xc_s: jnp.ndarray,
    p_rot_s: jnp.ndarray,
    w_s: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    V_inv_s: jnp.ndarray,
    H_prior_s: jnp.ndarray,
    U_damp_pose_s: jnp.ndarray,
    P_act: jnp.ndarray,
    img_cluster: jnp.ndarray,
    *,
    num_clusters: int,
    n_pts: int,
    m_chunk: int = 32768,
) -> jnp.ndarray:
    """Memory-bounded chunked two-level coarse Schur assembly directly from ``(J_xc, p_rot)``."""
    U_obs_g, W_c = precompute_two_level_coarse_terms_from_jxc(
        Rs_s, J_xc_s, p_rot_s, w_s, obs_img, obs_pt, P_act, img_cluster,
        num_clusters=num_clusters, n_pts=n_pts, m_chunk=m_chunk,
    )
    return invert_two_level_coarse_schur(
        U_obs_g, W_c, V_inv_s, H_prior_s, U_damp_pose_s, P_act, img_cluster,
        num_clusters=num_clusters, n_pts=n_pts,
    )


def apply_two_level_coarse_correction(
    v_pose_flat: jnp.ndarray,
    P_act: jnp.ndarray,
    img_cluster: jnp.ndarray,
    S_coarse_inv: jnp.ndarray,
    *,
    num_clusters: int,
) -> jnp.ndarray:
    """Compute ``Z @ S_coarse^{-1} @ Z^T @ v_pose`` in ``O(N_img + G^2)`` ops."""
    sdtype = v_pose_flat.dtype
    N_img = P_act.shape[0]
    G = int(num_clusters)
    v_img = v_pose_flat.reshape(N_img, 6)
    # r_g = Z^T v = sum_{i in g} P_i^T v_i
    pt_v = jnp.einsum("nji,nj->ni", P_act, v_img)
    r_g = jnp.zeros((G, 6), dtype=sdtype).at[img_cluster].add(pt_v).reshape(6 * G)
    # y_g = S_coarse^{-1} r_g
    y_g = (S_coarse_inv @ r_g).reshape(G, 6)
    # z_coarse = Z y_g = P_i y_{g(i)}
    z_img = jnp.einsum("nij,nj->ni", P_act, y_g[img_cluster])
    return z_img.reshape(6 * N_img)


# ---------------------------------------------------------------------------
# Optional Sparse-Direct Schur Backend (cuDSS / nvmath + SciPy splu fallback)
# ---------------------------------------------------------------------------


def assemble_sparse_schur_csr(
    U_pose_blocks: np.ndarray,
    U_damp: np.ndarray,
    J_pose: np.ndarray,
    J_pt: np.ndarray,
    V_inv: np.ndarray,
    w: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
    active_c: np.ndarray,
    *,
    H_prior: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Assemble the exact sparse reduced camera Schur complement ``S`` in CSR format.

    Only nonzero co-visible ``(img_a, img_b)`` 6x6 blocks are stored, avoiding
    ``O(N_cam^2)`` dense allocation on large sparse pose graphs (corridors/cities).
    Returns ``(indptr, indices, data, dim)`` in float64 / int32.
    """
    from scipy import sparse

    N_img = int(U_pose_blocks.shape[0])
    D = 6 * N_img
    U_blk = np.asarray(U_pose_blocks, dtype=np.float64).copy()
    if H_prior is not None:
        U_blk += np.asarray(H_prior, dtype=np.float64)
    U_damp_p = np.asarray(U_damp, dtype=np.float64)[:D].reshape(N_img, 6)
    for k in range(6):
        U_blk[:, k, k] += U_damp_p[:, k]

    # Sort observations by point so each track forms a contiguous slice
    obs_pt_np = np.asarray(obs_pt, dtype=np.int32)
    obs_img_np = np.asarray(obs_img, dtype=np.int32)
    J_pose_np = np.asarray(J_pose, dtype=np.float64)
    J_pt_np = np.asarray(J_pt, dtype=np.float64)
    V_inv_np = np.asarray(V_inv, dtype=np.float64)
    w_np = np.asarray(w, dtype=np.float64)

    valid_obs = (w_np > 0.0) & (obs_img_np >= 0) & (obs_img_np < N_img)
    order = np.argsort(obs_pt_np[valid_obs], kind="mergesort")
    v_idx = np.nonzero(valid_obs)[0][order]
    pt_sorted = obs_pt_np[v_idx]
    img_sorted = obs_img_np[v_idx]
    Jp_sorted = J_pose_np[v_idx]
    Jpt_sorted = J_pt_np[v_idx]
    w_sorted = w_np[v_idx]

    # W_m = w_m * J_pose_m^T @ J_pt_m  -> (M_v, 6, 3)
    W_m = np.einsum("mri,mrj,m->mij", Jp_sorted, Jpt_sorted, w_sorted)
    V_m = V_inv_np[pt_sorted]
    WV_m = np.einsum("mij,mjk->mik", W_m, V_m)

    # Accumulate unique 6x6 blocks over co-visible camera pairs per point
    block_map: dict[Tuple[int, int], np.ndarray] = {
        (i, i): U_blk[i] for i in range(N_img)
    }
    if pt_sorted.size > 0:
        splits = np.flatnonzero(np.diff(pt_sorted)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [pt_sorted.size]))
        for s, e in zip(starts, ends):
            k_len = int(e - s)
            imgs_p = img_sorted[s:e]
            W_p = W_m[s:e]    # (k, 6, 3)
            WV_p = WV_m[s:e]  # (k, 6, 3)
            # Pairwise Schur subtraction: (k, k, 6, 6)
            sub_kk = np.einsum("aik,bjk->abij", WV_p, W_p)
            for a in range(k_len):
                ia = int(imgs_p[a])
                for b in range(k_len):
                    ib = int(imgs_p[b])
                    key = (ia, ib)
                    prev = block_map.get(key)
                    if prev is None:
                        block_map[key] = -sub_kk[a, b]
                    else:
                        prev -= sub_kk[a, b]

    # Convert block dictionary into scalar COO -> CSR, enforcing active_c mask
    act = np.asarray(active_c, dtype=np.float64)[:D] > 0.5
    n_blk = len(block_map)
    rows = np.empty((n_blk, 6, 6), dtype=np.int32)
    cols = np.empty((n_blk, 6, 6), dtype=np.int32)
    vals = np.empty((n_blk, 6, 6), dtype=np.float64)
    local_r = np.arange(6, dtype=np.int32)[:, None]
    local_c = np.arange(6, dtype=np.int32)[None, :]
    for idx_b, ((ia, ib), blk) in enumerate(block_map.items()):
        ra = 6 * ia + local_r
        cb = 6 * ib + local_c
        rows[idx_b] = ra
        cols[idx_b] = cb
        m_blk = act[6 * ia : 6 * ia + 6, None] & act[None, 6 * ib : 6 * ib + 6]
        b_out = np.where(m_blk, blk, 0.0)
        if ia == ib:
            for d in range(6):
                if not act[6 * ia + d]:
                    b_out[d, d] = 1.0
        vals[idx_b] = b_out

    S_csr = sparse.coo_matrix(
        (vals.ravel(), (rows.ravel(), cols.ravel())), shape=(D, D), dtype=np.float64
    ).tocsr()
    S_csr = 0.5 * (S_csr + S_csr.T)
    S_csr.sort_indices()
    return (
        S_csr.indptr.astype(np.int32, copy=False),
        S_csr.indices.astype(np.int32, copy=False),
        S_csr.data.astype(np.float64, copy=False),
        D,
    )


def solve_sparse_schur_direct(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    rhs: np.ndarray,
    *,
    backend: str = "auto",
) -> Tuple[np.ndarray, bool, str]:
    """Solve sparse SPD Schur system ``S x = rhs`` via NVIDIA cuDSS (if installed) or SciPy ``splu``.

    Returns ``(x_sol, ok, solver_used)`` where ``solver_used`` is ``"cudss"`` or ``"scipy_splu"``.
    """
    b = np.asarray(rhs, dtype=np.float64)
    dim = int(b.shape[0])
    if dim == 0:
        return np.zeros((0,), dtype=np.float64), True, "empty"

    req = str(backend).strip().lower()
    if req in ("auto", "cudss") and has_cudss():
        try:
            from scipy import sparse
            from nvmath.sparse.advanced import DirectSolver  # type: ignore

            S_csr = sparse.csr_matrix(
                (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
                shape=(dim, dim),
            )
            with DirectSolver(S_csr, b) as solver:
                solver.plan()
                solver.factorize()
                x = np.asarray(solver.solve(), dtype=np.float64)
            if np.all(np.isfinite(x)):
                return x, True, "cudss"
        except Exception:
            if req == "cudss":
                pass  # fall through cleanly to SciPy sparse direct

    try:
        from scipy import sparse
        from scipy.sparse.linalg import splu

        S_csc = sparse.csr_matrix(
            (np.asarray(data, dtype=np.float64), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(dim, dim),
        ).tocsc()
        lu = splu(S_csc)
        x = np.asarray(lu.solve(b), dtype=np.float64)
        ok = bool(np.all(np.isfinite(x)))
        return (x if ok else np.zeros_like(b)), ok, "scipy_splu"
    except Exception:
        return np.zeros_like(b), False, "failed"


def run_sparse_direct_ba_lm(
    Rs_init: np.ndarray,
    ts_init: np.ndarray,
    pts3d_init: np.ndarray,
    cam_unified_init: np.ndarray,
    img_cam_indices: np.ndarray,
    obs_img_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    active_pose: np.ndarray,
    *,
    obs_mask: Optional[np.ndarray] = None,
    pose_prior_positions: Optional[np.ndarray] = None,
    pose_prior_weights: Optional[np.ndarray] = None,
    loss_type: str = "huber",
    loss_scale: float = 2.0,
    init_damping: float = 1e-3,
    min_damping: float = 1e-7,
    max_damping: float = 1e7,
    tol_cost: float = 1e-6,
    tol_step: float = 1e-6,
    max_iterations: int = 30,
    backend: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float, int, str]:
    """Host-coordinated sparse-direct Schur LM BA (NVIDIA cuDSS if installed, else SciPy ``splu``).

    Evaluates exact FP64 residuals, analytical Brown-Conrady / general camera Jacobians,
    and 3x3 point blocks in JAX, then solves the sparse reduced camera system ``S dx_c = rhs_c``
    via sparse direct factorization (``O(E_covis)`` storage, exact single-step solve per trial).
    """
    from .common import (
        _LOSS_TYPE_TO_ID,
        _PROJ_JAC_XC,
        _analytical_brown_conrady_jac,
        _analytical_prior_residual_and_jac,
        _apply_ba_step_and_eval,
        _compute_lm_damping,
        _eval_residuals_and_cost,
        _invert_damped_v_blocks,
        _pose_jac_from_jxc_prot,
    )
    from pallax.geometry.camera import FAMILY_SLOT

    Rs = jnp.asarray(Rs_init, dtype=jnp.float64)
    ts = jnp.asarray(ts_init, dtype=jnp.float64)
    pts = jnp.asarray(pts3d_init, dtype=jnp.float64)
    cam_u = jnp.asarray(cam_unified_init, dtype=jnp.float64)
    N_img = int(Rs.shape[0])
    N_pts = int(pts.shape[0])
    D_pose = 6 * N_img

    obs_img_j = jnp.asarray(obs_img_idx, dtype=jnp.int32)
    obs_cam_j = jnp.asarray(img_cam_indices[obs_img_idx], dtype=jnp.int32)
    obs_pt_j = jnp.asarray(obs_pt_idx, dtype=jnp.int32)
    xy_j = jnp.asarray(obs_xy, dtype=jnp.float64)
    mask_j = (
        jnp.asarray(obs_mask, dtype=jnp.float64)
        if obs_mask is not None
        else jnp.ones((obs_img_idx.shape[0],), dtype=jnp.float64)
    )
    prior_pos_j = (
        jnp.asarray(pose_prior_positions, dtype=jnp.float64)
        if pose_prior_positions is not None
        else jnp.zeros((N_img, 3), dtype=jnp.float64)
    )
    prior_w_j = (
        jnp.asarray(pose_prior_weights, dtype=jnp.float64)
        if pose_prior_weights is not None
        else jnp.zeros((N_img, 3), dtype=jnp.float64)
    )
    act_raw = np.asarray(active_pose, dtype=np.float64)
    if act_raw.ndim == 1 and act_raw.size == N_img:
        act_np = np.repeat(act_raw, 6)
    else:
        act_np = act_raw.reshape(D_pose)
    act_j = jnp.asarray(act_np, dtype=jnp.float64)
    loss_id = jnp.int32(_LOSS_TYPE_TO_ID.get(str(loss_type).strip().lower(), 1))
    loss_scale_j = jnp.float64(loss_scale)
    is_bc = bool(all(int(round(float(cam_unified_init[ci, FAMILY_SLOT]))) == 0 for ci in range(cam_unified_init.shape[0])))

    empty_i = jnp.zeros((0,), dtype=jnp.int32)
    empty_b = jnp.zeros((0, cam_u.shape[1]), dtype=jnp.float64)
    empty_s = jnp.zeros((0,), dtype=jnp.float64)

    r, w, cost_j, rmse_j = _eval_residuals_and_cost(
        Rs, ts, pts, cam_u, obs_img_j, obs_cam_j, obs_pt_j, xy_j, mask_j,
        prior_pos_j, prior_w_j, loss_id, loss_scale_j, is_brown_conrady=is_bc,
    )
    init_cost = float(cost_j)
    init_rmse = float(rmse_j)
    cur_cost = init_cost
    cur_rmse = init_rmse
    lam = float(init_damping)
    nu = 2.0
    iters_done = 0
    solver_used = "cudss" if (backend in ("auto", "cudss") and has_cudss()) else "scipy_splu"

    for it in range(int(max_iterations)):
        R_m = Rs[obs_img_j]
        t_m = ts[obs_img_j]
        u_m = cam_u[obs_cam_j]
        X_m = pts[obs_pt_j]
        p_rot = jnp.einsum("mij,mj->mi", R_m, X_m)
        X_cam = jnp.where(mask_j[:, None] > 0.5, p_rot + t_m, jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64))
        if is_bc:
            J_xc, _ = _analytical_brown_conrady_jac(X_cam, u_m, False)
        else:
            J_xc = jax.vmap(_PROJ_JAC_XC)(X_cam, u_m)
        J_xc = jnp.clip(jnp.where(jnp.isfinite(J_xc), J_xc, 0.0), -1e6, 1e6)
        J_pt = jnp.clip(jnp.einsum("mri,mij->mrj", J_xc, R_m), -1e6, 1e6)
        J_pose = _pose_jac_from_jxc_prot(J_xc, p_rot, j_lim=jnp.float64(1e6))

        wJ_pt = J_pt * w[:, None, None]
        V_blocks = jnp.zeros((N_pts, 3, 3), dtype=jnp.float64).at[obs_pt_j].add(
            jnp.einsum("mri,mrj->mij", wJ_pt, J_pt)
        )
        g_pt = jnp.zeros((N_pts, 3), dtype=jnp.float64).at[obs_pt_j].add(
            jnp.einsum("mri,mr->mi", wJ_pt, r)
        )
        wJ_pose = J_pose * w[:, None, None]
        U_pose_blocks = jnp.zeros((N_img, 6, 6), dtype=jnp.float64).at[obs_img_j].add(
            jnp.einsum("mri,mrj->mij", wJ_pose, J_pose)
        )
        g_pose = jnp.zeros((N_img, 6), dtype=jnp.float64).at[obs_img_j].add(
            jnp.einsum("mri,mr->mi", wJ_pose, r)
        ).reshape(D_pose)
        r_prior, J_prior = _analytical_prior_residual_and_jac(Rs, ts, prior_pos_j, prior_w_j)
        H_prior = jnp.einsum("cri,crj->cij", J_prior, J_prior)
        g_pose = g_pose + jnp.einsum("cri,cr->ci", J_prior, r_prior).reshape(D_pose)
        U_diag = (jnp.diagonal(U_pose_blocks + H_prior, axis1=-2, axis2=-1)).reshape(D_pose)
        V_diag = jnp.diagonal(V_blocks, axis1=-2, axis2=-1)

        # Fetch compact arrays once per outer iteration
        U_blk_np, H_pr_np, Jp_np, Jpt_np, w_np = jax.device_get(
            (U_pose_blocks, H_prior, J_pose, J_pt, w)
        )
        accepted = False
        converged = False
        for _trial in range(8):
            lam_j = jnp.float64(lam)
            U_damp = _compute_lm_damping(U_diag, lam_j, jnp.float64(1e-9))
            V_damp_diag, V_inv = _invert_damped_v_blocks(V_blocks, V_diag, lam_j, jnp.float64(1e-9))
            Vinv_gp = jnp.einsum("pij,pj->pi", V_inv, g_pt)
            we_gp = jnp.einsum("mrj,mj->mr", J_pt, Vinv_gp[obs_pt_j]) * w[:, None]
            W_Vinv_gp = jnp.zeros((N_img, 6), dtype=jnp.float64).at[obs_img_j].add(
                jnp.einsum("mri,mr->mi", J_pose, we_gp)
            ).reshape(D_pose)
            rhs_j = jnp.where(act_j > 0.5, -(g_pose - W_Vinv_gp), 0.0)
            U_damp_np, V_inv_np, rhs_np = jax.device_get((U_damp, V_inv, rhs_j))

            indptr, indices, data, _dim = assemble_sparse_schur_csr(
                U_blk_np, U_damp_np, Jp_np, Jpt_np, V_inv_np, w_np,
                obs_img_idx, obs_pt_idx, act_np, H_prior=H_pr_np,
            )
            dx_c_np, ok_sol, solver_used = solve_sparse_schur_direct(
                indptr, indices, data, rhs_np, backend=backend
            )
            if not ok_sol:
                lam = min(float(max_damping), lam * nu)
                nu = min(1e12, nu * 2.0)
                if lam >= float(max_damping):
                    break
                continue
            dx_c_np = np.where(act_np > 0.5, dx_c_np, 0.0)
            dx_c_j = jnp.asarray(dx_c_np, dtype=jnp.float64)
            u_dx = jnp.einsum("mri,mi->mr", J_pose, dx_c_j.reshape(N_img, 6)[obs_img_j])
            WT_dxc = jnp.zeros((N_pts, 3), dtype=jnp.float64).at[obs_pt_j].add(
                jnp.einsum("mri,mr->mi", J_pt, u_dx * w[:, None])
            )
            dx_pt_j = -jnp.einsum("pij,pj->pi", V_inv, g_pt + WT_dxc)

            pred_red = float(
                0.5 * (
                    jnp.sum(dx_c_j * (U_damp * dx_c_j - g_pose))
                    + jnp.sum(dx_pt_j * (V_damp_diag * dx_pt_j - g_pt))
                )
            )
            Rs_n, ts_n, pts_n, _cu_n, r_n, w_n, c_n_j, rmse_n_j = _apply_ba_step_and_eval(
                Rs, ts, pts, cam_u, dx_c_j, dx_pt_j,
                N_img=N_img, D_pose=D_pose, has_intr=False,
                intr_cam_idx=empty_i, intr_basis=empty_b, intr_scales=empty_s,
                obs_img=obs_img_j, obs_cam=obs_cam_j, obs_pt=obs_pt_j,
                xy_obs=xy_j, obs_mask=mask_j,
                prior_pos=prior_pos_j, prior_w=prior_w_j,
                loss_type=loss_id, loss_scale=loss_scale_j,
                is_brown_conrady=is_bc,
            )
            c_try = float(c_n_j)
            actual_red = cur_cost - c_try
            if np.isfinite(c_try) and actual_red > 0.0:
                rho = actual_red / max(pred_red, 1e-12)
                lam = max(float(min_damping), min(float(max_damping), lam * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)))
                nu = 2.0
                step_norm = float(jnp.linalg.norm(dx_c_j) + jnp.linalg.norm(dx_pt_j))
                rel_red = actual_red / max(cur_cost, 1e-12)
                Rs, ts, pts, r, w = Rs_n, ts_n, pts_n, r_n, w_n
                cur_cost = c_try
                cur_rmse = float(rmse_n_j)
                accepted = True
                iters_done = it + 1
                if rel_red < float(tol_cost) or step_norm < float(tol_step):
                    converged = True
                break
            lam = min(float(max_damping), lam * nu)
            nu = min(1e12, nu * 2.0)
            if lam >= float(max_damping):
                break
        if (not accepted) or converged:
            break

    Rs_h, ts_h, pts_h = jax.device_get((Rs, ts, pts))
    return (
        np.asarray(Rs_h, dtype=np.float64),
        np.asarray(ts_h, dtype=np.float64),
        np.asarray(pts_h, dtype=np.float64),
        init_cost,
        cur_cost,
        init_rmse,
        cur_rmse,
        iters_done,
        solver_used,
    )


__all__ = [
    "apply_two_level_coarse_correction",
    "assemble_and_invert_two_level_coarse_schur",
    "assemble_and_invert_two_level_coarse_schur_from_jxc",
    "assemble_sparse_schur_csr",
    "build_se3_cluster_prolongation",
    "compute_camera_clusters",
    "has_cudss",
    "run_sparse_direct_ba_lm",
    "solve_sparse_schur_direct",
    "solve_spd_dense_gpu",
]

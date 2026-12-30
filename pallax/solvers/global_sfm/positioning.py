"""Pose-prior coordinate alignment, Sim(3) alignment, and global positioning solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size, camera_bucket_size, dummy_spread, pad_array
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.runtime import is_gpu_backend
from pallax.config import GlobalSfMConfig as GlobalSfMConfig
from pallax.data.exif import wgs84_to_enu
from pallax.solvers.bundle_adjustment.common import (
    _accumulate_sparse_schur_upper,
    _compute_chunked_schur_schedule,
    _compute_lm_damping,
    _invert_damped_v_blocks,
    _invert_spd_blocks_with_fallback,
    _run_chunked_point_loop,
    _run_pcg_linear_solve,
    _unpack_sym_3x3,
)
from pallax.types import x64_context
from .rotation_averaging import _rot_align_vectors


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _LegacyPosBataState:
    """Internal BATA carry for legacy camera-only position averaging."""

    C: jax.Array
    s: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _LegacyPosLMState:
    """Internal angular Cauchy-LM carry for legacy camera-only position averaging."""

    it: jax.Array
    C: jax.Array
    lam: jax.Array
    cost: jax.Array
    done: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _JointPosCarry:
    """Internal Joint Positioning LM carry preserving cost & ray residuals across steps."""

    it: jax.Array
    C: jax.Array
    X: jax.Array
    scales: jax.Array
    cost: jax.Array
    ell_o: jax.Array
    v_hat_o: jax.Array
    r2_o: jax.Array
    ell_e: jax.Array
    v_hat_e: jax.Array
    r2_e: jax.Array
    lam: jax.Array
    small_cnt: jax.Array
    stalled: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _JointPosInnerCarry:
    """Internal inner damping trial carry for scale-free Joint Positioning LM."""

    trial: jax.Array
    C: jax.Array
    X: jax.Array
    scales: jax.Array
    cost: jax.Array
    ell_o: jax.Array
    v_hat_o: jax.Array
    r2_o: jax.Array
    ell_e: jax.Array
    v_hat_e: jax.Array
    r2_e: jax.Array
    lam: jax.Array
    small_cnt: jax.Array
    accepted: jax.Array


def convert_pose_priors_to_cartesian(
    raw_priors: Dict[int, Tuple[np.ndarray, int]],
) -> Dict[int, np.ndarray]:
    """Convert ``{image_id: (position_3d, coord_system)}`` into local Cartesian meters.

    ``coord_system == 0`` denotes WGS84 ``[lat_deg, lon_deg, alt_m]`` (converted via
    ``wgs84_to_enu`` using the first WGS84 sample as ENU origin); ``coord_system == 1``
    denotes Cartesian coordinates already in meters.
    """
    if not raw_priors:
        return {}
    out: Dict[int, np.ndarray] = {}
    wgs_ids: List[int] = []
    wgs_vals: List[np.ndarray] = []
    for iid in sorted(raw_priors.keys()):
        pos, csys = raw_priors[iid]
        pos_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pos_arr)):
            continue
        if int(csys) == 0:
            wgs_ids.append(iid)
            wgs_vals.append(pos_arr)
        else:
            out[iid] = pos_arr
    if wgs_ids:
        enu = wgs84_to_enu(np.stack(wgs_vals, axis=0))
        for iid, xyz in zip(wgs_ids, enu):
            out[iid] = xyz
    return out


def _align_sim3_robust(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute robust Sim(3) ``(scale, R, t)`` mapping ``src (K, 3) -> dst (K, 3)``.

    Handles general 3D point clouds (weighted IRLS Umeyama SVD), collinear / 2-point
    trajectories, non-finite inputs, and outlier correspondences cleanly.
    """
    src_in = np.asarray(src, dtype=np.float64)
    dst_in = np.asarray(dst, dtype=np.float64)
    if src_in.ndim != 2 or dst_in.ndim != 2 or src_in.shape[0] != dst_in.shape[0]:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    valid = np.all(np.isfinite(src_in), axis=-1) & np.all(np.isfinite(dst_in), axis=-1)
    if weights is not None:
        w_in = np.asarray(weights, dtype=np.float64).reshape(-1)
        valid &= np.isfinite(w_in) & (w_in >= 0.0)
    else:
        w_in = None
    src = src_in[valid]
    dst = dst_in[valid]
    K = src.shape[0]
    if K == 0:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if w_in is None:
        w_base = np.full(K, 1.0 / K, dtype=np.float64)
    else:
        w_f = np.maximum(w_in[valid], 0.0)
        ws = float(np.sum(w_f))
        w_base = (w_f / ws) if ws > 1e-12 else np.full(K, 1.0 / K, dtype=np.float64)

    def _fit_weighted(w_cur: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, bool]:
        ws_c = float(np.sum(w_cur))
        w_n = (w_cur / ws_c) if ws_c > 1e-12 else np.full(K, 1.0 / K, dtype=np.float64)
        mu_s = np.sum(src * w_n[:, None], axis=0)
        mu_d = np.sum(dst * w_n[:, None], axis=0)
        if K == 1:
            return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s, True

        sc = src - mu_s[None, :]
        dc = dst - mu_d[None, :]
        var_s = float(np.sum(w_n * np.sum(sc * sc, axis=-1)))
        var_d = float(np.sum(w_n * np.sum(dc * dc, axis=-1)))
        if var_s < 1e-12 or var_d < 1e-12:
            return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s, True

        _, sv_s, vt_s = np.linalg.svd(sc * np.sqrt(w_n)[:, None], full_matrices=False)
        _, sv_d, vt_d = np.linalg.svd(dc * np.sqrt(w_n)[:, None], full_matrices=False)
        is_collinear = (K < 3) or (sv_s[1] < 1e-3 * sv_s[0]) or (sv_d[1] < 1e-3 * sv_d[0])
        if is_collinear:
            dir_s = vt_s[0]
            dir_d = vt_d[0]
            if float(np.sum(w_n * (sc @ dir_s) * (dc @ dir_d))) < 0.0:
                dir_d = -dir_d
            R = _rot_align_vectors(dir_s, dir_d)
            scale = float(np.sqrt(var_d / var_s))
            return scale, R, mu_d - scale * (R @ mu_s), True

        cov = (dc * w_n[:, None]).T @ sc
        U, D, Vt = np.linalg.svd(cov)
        S = np.eye(3, dtype=np.float64)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S[2, 2] = -1.0
        R = U @ S @ Vt
        scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
        if not np.isfinite(scale) or scale <= 1e-6:
            return float(np.sqrt(var_d / var_s)), R, mu_d - float(np.sqrt(var_d / var_s)) * (R @ mu_s), False
        return scale, R, mu_d - scale * (R @ mu_s), True

    scale, R, t, ok_fit = _fit_weighted(w_base)
    if K >= 4:
        # Deterministic Cauchy IRLS with 3-point consensus check to suppress gross GPS/prior outliers
        best_s, best_R, best_t = scale, R, t
        pred0 = (scale * (R @ src.T)).T + t[None, :]
        errs0 = np.linalg.norm(pred0 - dst, axis=-1)
        best_med = float(np.median(errs0))
        if best_med > 1e-6:
            rng = np.random.default_rng(0)
            n_trials = min(48, K * (K - 1) * (K - 2) // 6)
            for _ in range(n_trials):
                idx = rng.choice(K, size=3, replace=False)
                w3 = np.zeros(K, dtype=np.float64)
                w3[idx] = w_base[idx]
                s_c, R_c, t_c, ok_c = _fit_weighted(w3)
                if not ok_c or not (np.isfinite(s_c) and s_c > 1e-6):
                    continue
                pred_c = (s_c * (R_c @ src.T)).T + t_c[None, :]
                med_c = float(np.median(np.linalg.norm(pred_c - dst, axis=-1)))
                if med_c < best_med:
                    best_med = med_c
                    best_s, best_R, best_t = s_c, R_c, t_c
        scale, R, t = best_s, best_R, best_t
        for _ in range(5):
            pred = (scale * (R @ src.T)).T + t[None, :]
            errs = np.linalg.norm(pred - dst, axis=-1)
            med_e = float(np.median(errs))
            if med_e < 1e-9:
                break
            sigma = max(1.4826 * med_e, 1e-6)
            w_irls = w_base / (1.0 + (errs / sigma) ** 2)
            s_n, R_n, t_n, ok_n = _fit_weighted(w_irls)
            if ok_n and np.isfinite(s_n) and s_n > 1e-6:
                scale, R, t = s_n, R_n, t_n
    if not ok_fit and K >= 3 and (not np.isfinite(scale) or scale <= 1e-6):
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    return scale, R, t


# ---------------------------------------------------------------------------
# Legacy Camera-Only Global Position Averaging (BATA + Angular Cauchy-LM)
# ---------------------------------------------------------------------------


def _pos_edge_dir_res(Ci, Cj, d_e):
    diff = Cj - Ci
    norm = jnp.sqrt(jnp.sum(diff * diff) + 1e-12)
    return diff / norm - d_e


@pallax_jit
def _solve_global_positions_jit(
    ei: jnp.ndarray,
    ej: jnp.ndarray,
    d_dir: jnp.ndarray,
    wb: jnp.ndarray,
    edge_mask: jnp.ndarray,
    node_active: jnp.ndarray,
    active_flat: jnp.ndarray,
    huber_scale: jnp.ndarray,
    bata_iters: jnp.ndarray,
) -> jnp.ndarray:
    """Module-level bucketed GPU BATA + analytical Angular Cauchy-LM position averaging."""
    N_b = node_active.shape[0]
    E_b = ei.shape[0]
    D_pos = 3 * N_b
    n_valid_e = jnp.maximum(jnp.sum(edge_mask), 1.0)
    s2 = huber_scale * huber_scale
    idx_n = jnp.arange(N_b, dtype=jnp.int32)
    eye3 = jnp.eye(3, dtype=jnp.float64)
    node_mask = node_active > 0.5
    node_outer_mask = node_mask[:, None] & node_mask[None, :]
    node_inact_diag = jnp.diag(jnp.where(node_mask, 0.0, 1.0)) + 1e-9 * jnp.eye(N_b, dtype=jnp.float64)
    active_mask = active_flat > 0.5
    active_outer_mask = active_mask[:, None] & active_mask[None, :]
    active_inact_diag = jnp.diag(jnp.where(active_mask, 0.0, 1.0))

    def solve_C_given_s_w(s, w):
        L = jnp.zeros((N_b, N_b), dtype=jnp.float64)
        L = L.at[ei, ei].add(w)
        L = L.at[ej, ej].add(w)
        L = L.at[ei, ej].add(-w)
        L = L.at[ej, ei].add(-w)

        sd = s[:, None] * d_dir
        rhs = jnp.zeros((N_b, 3), dtype=jnp.float64)
        rhs = rhs.at[ej].add(w[:, None] * sd)
        rhs = rhs.at[ei].add(-w[:, None] * sd)

        L = jnp.where(node_outer_mask, L, 0.0) + node_inact_diag
        L = 0.5 * (L + L.T)
        rhs = jnp.where(node_mask[:, None], rhs, 0.0)
        L_chol = jnp.linalg.cholesky(L)
        chol_ok = jnp.all(jnp.isfinite(L_chol))
        sol = jax.scipy.linalg.cho_solve((L_chol, True), rhs)
        return jnp.where(chol_ok & jnp.all(jnp.isfinite(sol)), sol, jnp.zeros_like(rhs))

    s0 = jnp.ones((E_b,), dtype=jnp.float64) * edge_mask
    C0 = solve_C_given_s_w(s0, wb)

    def body_fn(_it, state: _LegacyPosBataState) -> _LegacyPosBataState:
        C = state.C
        diff = C[ej] - C[ei]
        s_new = jnp.maximum(0.05, jnp.sum(diff * d_dir, axis=-1)) * edge_mask
        mean_s = jnp.maximum(jnp.sum(s_new) / n_valid_e, 1e-8)
        s_new = s_new / mean_s

        res = diff - s_new[:, None] * d_dir
        r2 = jnp.sum(res * res, axis=-1)
        w_irls = wb / (1.0 + r2 / s2)

        C_new = solve_C_given_s_w(s_new, w_irls)
        d_c = C_new[ej] - C_new[ei]
        mean_b = jnp.maximum(jnp.sum(jnp.linalg.norm(d_c, axis=-1) * edge_mask) / n_valid_e, 1e-8)
        C_scaled = C_new / mean_b
        ok_bata = jnp.all(jnp.isfinite(C_scaled))
        return _LegacyPosBataState(
            C=jnp.where(ok_bata, C_scaled, C),
            s=jnp.where(ok_bata, s_new, state.s),
        )

    bata_fin = jax.lax.fori_loop(0, bata_iters, body_fn, _LegacyPosBataState(C=C0, s=s0))
    C_bata = bata_fin.C

    def eval_ang_cost(C_cur):
        v = C_cur[ej] - C_cur[ei]
        ell = jnp.sqrt(jnp.sum(v * v, axis=-1) + 1e-12)
        v_hat = v / ell[:, None]
        r = v_hat - d_dir
        r2 = jnp.sum(r * r, axis=-1)
        return jnp.sum(0.5 * s2 * jnp.log1p(r2 / s2) * wb), ell, v_hat, r2

    c_init, _, _, _ = eval_ang_cost(C_bata)

    def lm_ang_step(state: _LegacyPosLMState) -> _LegacyPosLMState:
        C_cur, lam = state.C, state.lam
        c0, ell, v_hat, r2 = eval_ang_cost(C_cur)
        # Exact analytical Jacobian J = (I - v_hat v_hat^T) / ell (zero jacfwd overhead!)
        w = wb / (1.0 + r2 / s2)
        inv_l = jnp.where(edge_mask > 0.5, 1.0 / jnp.maximum(ell, 1e-4), 0.0)
        proj = eye3[None, :, :] - v_hat[:, :, None] * v_hat[:, None, :]
        A_e = proj * (w * inv_l * inv_l)[:, None, None]
        vd = jnp.sum(v_hat * d_dir, axis=-1, keepdims=True)
        g_e = -(w * inv_l)[:, None] * (d_dir - vd * v_hat)

        H_diag = jnp.zeros((N_b, 3, 3), dtype=jnp.float64).at[ei].add(A_e).at[ej].add(A_e)
        H_off = jnp.zeros((N_b, N_b, 3, 3), dtype=jnp.float64).at[ei, ej].add(-A_e)
        H = H_off + jnp.transpose(H_off, (1, 0, 3, 2))
        H = H.at[idx_n, idx_n].add(H_diag)
        g = jnp.zeros((N_b, 3), dtype=jnp.float64).at[ej].add(g_e).at[ei].add(-g_e)

        H_mat = jnp.transpose(H, (0, 2, 1, 3)).reshape(D_pos, D_pos)
        g_vec = jnp.where(active_mask, g.reshape(D_pos), 0.0)
        diag_raw = jnp.diag(H_mat)
        diag = jnp.maximum(jnp.where(jnp.isfinite(diag_raw), diag_raw, 1.0), 1e-6)
        H_d = (
            jnp.where(active_outer_mask, H_mat, active_inact_diag)
            + jnp.diag(jnp.where(active_mask, lam * diag, 0.0))
        )
        H_d = 0.5 * (H_d + H_d.T)
        L_chol = jnp.linalg.cholesky(H_d)
        chol_ok = jnp.all(jnp.isfinite(L_chol))
        dc_raw = -jax.scipy.linalg.cho_solve((L_chol, True), g_vec)
        dc = jnp.where(active_mask, dc_raw, 0.0)
        dc_ok = chol_ok & jnp.all(jnp.isfinite(dc))
        C_try = C_cur + jnp.where(dc_ok, dc, jnp.zeros_like(dc)).reshape(N_b, 3)
        mean_b = jnp.maximum(
            jnp.sum(jnp.linalg.norm(C_try[ej] - C_try[ei], axis=-1) * edge_mask) / n_valid_e, 1e-8
        )
        C_try = C_try / mean_b
        c1, _, _, _ = eval_ang_cost(C_try)
        accept = dc_ok & jnp.isfinite(c1) & (c1 < c0)
        rel_impr = (c0 - c1) / jnp.maximum(c0, 1e-12)
        next_lam = jnp.where(accept, jnp.maximum(lam * 0.3, 1e-7), jnp.minimum(lam * 5.0, 1e6))
        done = (accept & (rel_impr < 1e-7)) | ((~accept) & (lam >= 1e6))
        return _LegacyPosLMState(
            it=state.it + jnp.int32(1),
            C=jnp.where(accept, C_try, C_cur),
            lam=next_lam,
            cost=jnp.where(accept, c1, c0),
            done=done,
        )

    lm_fin = jax.lax.while_loop(
        lambda st: (st.it < jnp.int32(20)) & (~st.done),
        lm_ang_step,
        _LegacyPosLMState(
            it=jnp.int32(0),
            C=C_bata,
            lam=jnp.asarray(1e-2, dtype=jnp.float64),
            cost=c_init,
            done=jnp.bool_(False),
        ),
    )
    return lm_fin.C


def solve_global_positions_gpu(
    num_nodes: int,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    Rs_global: np.ndarray,
    t_ij: np.ndarray,
    edge_weights: Optional[np.ndarray] = None,
    num_iters: int = 80,
    huber_scale: float = 0.15,
) -> np.ndarray:
    """Solve Global Camera Centers ``C (N, 3)`` via camera-only BATA in JAX."""
    if num_nodes == 0:
        return np.zeros((0, 3), dtype=np.float64)
    E_raw = int(edge_i.shape[0])
    if E_raw == 0:
        return np.zeros((num_nodes, 3), dtype=np.float64)

    t_arr = np.asarray(t_ij, dtype=np.float64)
    t_norms = np.linalg.norm(t_arr, axis=-1)
    w_raw = (
        np.asarray(edge_weights, dtype=np.float64)
        if edge_weights is not None
        else np.ones(E_raw, dtype=np.float64)
    )
    valid_e = (
        np.all(np.isfinite(t_arr), axis=-1)
        & np.isfinite(w_raw)
        & (w_raw > 0.0)
        & (t_norms > 1e-8)
    )
    if not np.any(valid_e):
        return np.zeros((num_nodes, 3), dtype=np.float64)

    ei_v = np.asarray(edge_i, dtype=np.int32)[valid_e]
    ej_v = np.asarray(edge_j, dtype=np.int32)[valid_e]
    t_v = t_arr[valid_e]
    w_v = w_raw[valid_e]
    E = int(ei_v.shape[0])

    t_unit = t_v / np.linalg.norm(t_v, axis=-1, keepdims=True)
    d_ij_np = -np.einsum("eji,ej->ei", Rs_global[ej_v], t_unit)
    w_base_np = w_v / max(float(np.mean(w_v)), 1e-9)

    N_b = camera_bucket_size(num_nodes)
    E_b = bucket_size(max(E, 1), min_bucket=64)

    n_pad_e = E_b - E
    e_dummy = dummy_spread(n_pad_e, num_nodes, N_b)
    ei_pad = np.concatenate([ei_v, e_dummy])
    ej_pad = np.concatenate([ej_v, e_dummy])
    d_pad = np.zeros((E_b, 3), dtype=np.float64)
    d_pad[:, 0] = 1.0
    d_pad[:E] = d_ij_np
    w_pad = np.zeros(E_b, dtype=np.float64)
    w_pad[:E] = w_base_np
    edge_mask = np.zeros(E_b, dtype=np.float64)
    edge_mask[:E] = 1.0
    node_active = np.zeros(N_b, dtype=np.float64)
    node_active[1:num_nodes] = 1.0
    active_c = np.zeros((N_b, 3), dtype=np.float64)
    active_c[1:num_nodes] = 1.0

    with x64_context(True):
        (
            ei_j,
            ej_j,
            d_j,
            w_j,
            edge_mask_j,
            node_active_j,
            active_flat_j,
        ) = jax.device_put(
            (
                np.asarray(ei_pad, dtype=np.int32),
                np.asarray(ej_pad, dtype=np.int32),
                np.asarray(d_pad, dtype=np.float64),
                np.asarray(w_pad, dtype=np.float64),
                np.asarray(edge_mask, dtype=np.float64),
                np.asarray(node_active, dtype=np.float64),
                np.asarray(active_c.reshape(-1), dtype=np.float64),
            )
        )
        C_out = _solve_global_positions_jit(
            ei_j,
            ej_j,
            d_j,
            w_j,
            edge_mask_j,
            node_active_j,
            active_flat_j,
            np.float64(huber_scale),
            np.int32(min(25, num_iters)),
        )
        return np.asarray(jax.device_get(C_out), dtype=np.float64)[:num_nodes]


# ---------------------------------------------------------------------------
# Paper-Exact GLOMAP Joint Camera + 3D Point Global Positioning on GPU
# ---------------------------------------------------------------------------


_JOINT_POS_STATIC_ARGNAMES = (
    "mixed_precision",
    "use_pcg",
    "use_chunked_schur",
    "use_sparse_schur",
    "optimize_scales",
    "run_bata",
)


def _solve_global_positioning_joint_impl(
    obs_img: jnp.ndarray,        # (M_b,) int32
    obs_pt: jnp.ndarray,         # (M_b,) int32
    d_obs: jnp.ndarray,          # (M_b, 3) float64 unit viewing rays
    w_obs: jnp.ndarray,          # (M_b,) float64 base weights (0 for pad)
    obs_mask: jnp.ndarray,       # (M_b,) float64
    ei: jnp.ndarray,             # (E_b,) int32
    ej: jnp.ndarray,             # (E_b,) int32
    d_edge: jnp.ndarray,         # (E_b, 3) float64 unit camera-camera dirs
    w_edge: jnp.ndarray,         # (E_b,) float64 base weights (0 for pad)
    edge_mask: jnp.ndarray,      # (E_b,) float64
    prior_pos: jnp.ndarray,      # (N_b, 3) float64
    prior_w: jnp.ndarray,        # (N_b, 3) float64 angular-unit prior weights
    has_scale_prior: jnp.ndarray,  # bool scalar (num_priors >= 2)
    C_warm: jnp.ndarray,         # (N_b, 3) float64
    X_warm: jnp.ndarray,         # (P_b, 3) float64
    use_warm: jnp.ndarray,       # bool scalar
    node_active: jnp.ndarray,    # (N_b,) float64
    pt_active: jnp.ndarray,      # (P_b,) float64
    bata_s2: jnp.ndarray,        # float64 scalar
    ang_s2: jnp.ndarray,         # float64 scalar
    bata_iters: jnp.ndarray,     # int32 scalar
    lm_iters: jnp.ndarray,       # int32 scalar
    scale_anchor_idx: jnp.ndarray,  # int32 scalar
    optimize_scales: bool,
    run_lm: jnp.ndarray | bool = True,
    mixed_precision: bool = False,
    use_pcg: bool = False,
    use_chunked_schur: bool = False,
    pair_m1: Optional[jnp.ndarray] = None,
    pair_m2: Optional[jnp.ndarray] = None,
    n_pairs_real: jnp.ndarray | int = 0,
    use_sparse_schur: bool = False,
    run_bata: Optional[bool] = None,
    n_pts_real: jnp.ndarray | int = 0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Module-level bucketed GPU Joint Camera + 3D Point Global Positioning (GLOMAP ECCV 2024).

    The default path eliminates one positive inverse depth per observation before
    forming the point/camera Schur system. The optional angular solver uses:
    Stage A: Exact Schur-Complement Joint BATA eliminating all ``P_b`` 3D points analytically.
             Uses batched SPD Cholesky when ``use_pcg=False`` and matrix-free O(M+E) Jacobi PCG
             when ``use_pcg=True`` (zero ``W_inc`` / ``L_obs`` dense allocation).
    Stage B: Scale-Invariant Joint Angular Cauchy-LM with closed-form ``(I - v v^T)/||v||``
             Jacobians. Uses block Schur-complement Cholesky when ``use_pcg=False`` and
             matrix-free O(M+E) 3x3 Schur-Jacobi PCG when ``use_pcg=True`` (zero ``W_T`` / ``U_blocks``).
    """
    do_bata = (not optimize_scales) if run_bata is None else bool(run_bata)
    N_b = node_active.shape[0]
    P_b = pt_active.shape[0]
    M_b = obs_img.shape[0]
    E_b = ei.shape[0]
    D_c = 3 * N_b
    sdtype = jnp.float32 if mixed_precision else jnp.float64
    n_valid_obs = jnp.maximum(jnp.sum(obs_mask), 1.0)
    node_mask = node_active > 0.5
    active_c = jnp.repeat(node_active, 3)
    active_c_mask = active_c > 0.5
    if not use_pcg:
        node_outer_mask = node_mask[:, None] & node_mask[None, :]
        node_inact_diag = jnp.diag(jnp.where(node_mask, 0.0, 1.0)) + 1e-9 * jnp.eye(N_b, dtype=jnp.float64)
        active_c_outer_mask = active_c_mask[:, None] & active_c_mask[None, :]
        inact_c_diag = jnp.diag(jnp.where(active_c_mask, 0.0, 1.0))
    eye3_s = jnp.eye(3, dtype=sdtype)
    eye3_64 = jnp.eye(3, dtype=jnp.float64)
    idx_n = jnp.arange(N_b, dtype=jnp.int32)
    # Adaptive striped camera scatter eliminates FP64/FP32 atomic contention when
    # M_b observations all collide on small N_b (e.g. N_b <= 128 on A100/T4).
    n_cam_stripes = (128 if N_b <= 32 else (32 if N_b <= 128 else 1)) if M_b >= 1024 else 1
    cam_stripe_idx = jnp.arange(M_b, dtype=jnp.int32) & (n_cam_stripes - 1)

    def _scatter_cam_add(vals: jnp.ndarray, dtype) -> jnp.ndarray:
        if n_cam_stripes > 1:
            return (
                jnp.zeros((n_cam_stripes, N_b, vals.shape[-1]), dtype=dtype)
                .at[cam_stripe_idx, obs_img]
                .add(vals)
                .sum(axis=0)
            )
        return jnp.zeros((N_b, vals.shape[-1]), dtype=dtype).at[obs_img].add(vals)

    d_obs_s = d_obs.astype(sdtype)
    p_valid_mask = jnp.all(jnp.isfinite(prior_pos), axis=-1) & jnp.all(jnp.isfinite(prior_w), axis=-1)
    prior_pos_safe = jnp.where(p_valid_mask[:, None], prior_pos, 0.0)
    prior_w_safe = jnp.where(p_valid_mask[:, None], jnp.maximum(prior_w, 0.0), 0.0)
    if use_chunked_schur and (not use_pcg) and (not use_sparse_schur):
        elem_s = 4 if mixed_precision else 8
        p_chunk_gp, n_active_chunks_gp, chunk_bounds_gp, m_slice_gp, n_pts_eff = (
            _compute_chunked_schur_schedule(
                obs_pt,
                P_b,
                n_pts_real,
                block_bytes_per_pt=N_b * 9 * elem_s,
                mem_budget_bytes=28 * 1024 * 1024,
                max_chunk=2048,
            )
        )

    # ------------------------------------------------------------------
    # Stage A: Exact Schur-Eliminated Joint BATA (traced only when do_bata=True)
    # ------------------------------------------------------------------
    if not do_bata:
        C_bata, X_bata = C_warm, X_warm
        scale_origin = jnp.zeros(3, dtype=jnp.float64)
    else:
        def solve_CX_bata(s_o, w_o, s_e, w_e, prior_scale, C_guess=None):
            pw_eff = prior_w_safe * prior_scale
            pw2 = pw_eff * pw_eff  # (N_b, 3)

            if use_pcg:
                # Matrix-free O(M + E) Jacobi PCG in FP64 (zero W_inc (P_b, N_b) / L_obs (N_b, N_b)!)
                a_pt = jnp.zeros((P_b,), dtype=jnp.float64).at[obs_pt].add(w_o)
                inv_a = jnp.where(a_pt > 1e-12, 1.0 / jnp.maximum(a_pt, 1e-12), 0.0)
                w_sd_o = (w_o * s_o)[:, None] * d_obs
                b_pt = jnp.zeros((P_b, 3), dtype=jnp.float64).at[obs_pt].add(w_sd_o)
                r_bar = b_pt * inv_a[:, None]
                rhs_obs = jnp.zeros((N_b, 3), dtype=jnp.float64).at[obs_img].add(
                    w_o[:, None] * r_bar[obs_pt] - w_sd_o
                )
                w_sd_e = (w_e * s_e)[:, None] * d_edge
                rhs_cc = (
                    jnp.zeros((N_b, 3), dtype=jnp.float64).at[ej].add(w_sd_e).at[ei].add(-w_sd_e)
                )
                rhs_3 = jnp.where(node_mask[:, None], rhs_obs + rhs_cc + pw2 * prior_pos_safe, 0.0)

                diag_obs = jnp.zeros((N_b,), dtype=jnp.float64).at[obs_img].add(
                    w_o * (1.0 - w_o * inv_a[obs_pt])
                )
                diag_cc = jnp.zeros((N_b,), dtype=jnp.float64).at[ei].add(w_e).at[ej].add(w_e)
                diag_3 = jnp.maximum((diag_obs + diag_cc)[:, None] + pw2 + 1e-9, 1e-9)
                inv_diag = jnp.where(node_mask[:, None], 1.0 / diag_3, 0.0)

                def L_mv(c):
                    ca = jnp.where(node_mask[:, None], c, 0.0)
                    c_bar = (
                        jnp.zeros((P_b, 3), dtype=jnp.float64).at[obs_pt].add(w_o[:, None] * ca[obs_img])
                        * inv_a[:, None]
                    )
                    l_o = jnp.zeros((N_b, 3), dtype=jnp.float64).at[obs_img].add(
                        w_o[:, None] * (ca[obs_img] - c_bar[obs_pt])
                    )
                    de = ca[ej] - ca[ei]
                    wde = w_e[:, None] * de
                    l_c = jnp.zeros((N_b, 3), dtype=jnp.float64).at[ej].add(wde).at[ei].add(-wde)
                    out = l_o + l_c + (pw2 + 1e-9) * ca
                    return jnp.where(node_mask[:, None], out, c)

                c0 = (
                    None
                    if C_guess is None
                    else jnp.where(node_mask[:, None], C_guess, 0.0)
                )
                C_new, _ = _run_pcg_linear_solve(
                    L_mv,
                    lambda v: v * inv_diag,
                    rhs_3,
                    node_mask[:, None],
                    jnp.float64(1e-6),
                    jnp.int32(80),
                    jnp.float64(1e-30),
                    x0=c0,
                )
                X_new = (
                    jnp.zeros((P_b, 3), dtype=jnp.float64).at[obs_pt].add(w_o[:, None] * C_new[obs_img])
                    * inv_a[:, None]
                    + r_bar
                ) * pt_active[:, None]
                return C_new, X_new

            w_o_s = w_o.astype(sdtype)
            s_o_s = s_o.astype(sdtype)
            w_sd_o = (w_o_s * s_o_s)[:, None] * d_obs_s
            a_pt = jnp.zeros((P_b,), dtype=sdtype).at[obs_pt].add(w_o_s)
            inv_a = jnp.where(a_pt > 1e-12, 1.0 / jnp.maximum(a_pt, 1e-12), 0.0)
            b_pt = jnp.zeros((P_b, 3), dtype=sdtype).at[obs_pt].add(w_sd_o)
            r_bar = b_pt * inv_a[:, None]
            cam_bata = _scatter_cam_add(
                jnp.concatenate([w_o_s[:, None], w_o_s[:, None] * r_bar[obs_pt] - w_sd_o], axis=-1),
                sdtype,
            )
            d_cam = cam_bata[:, 0]
            rhs_obs = cam_bata[:, 1:].astype(jnp.float64)

            if use_sparse_schur:
                # Exact O(nnz) within-track sparse Schur accumulation for Stage A BATA
                wv_m = w_o_s * inv_a[obs_pt]
                L_half = _accumulate_sparse_schur_upper(
                    pair_m1,
                    pair_m2,
                    n_pairs_real,
                    obs_img,
                    (N_b, N_b),
                    jnp.float64,
                    lambda m1_c, m2_c, w_p: wv_m[m1_c] * w_o_s[m2_c] * w_p,
                    weight_dtype=sdtype,
                )
                L_obs = jnp.diag(d_cam.astype(jnp.float64)) - (L_half + L_half.T)
            elif use_chunked_schur:
                def _init_bata_chunk():
                    return jnp.zeros((p_chunk_gp, N_b), dtype=sdtype)

                def _slice_bata_chunk(actual_start, p_loc_c, in_sub, W_acc):
                    oi_s = jax.lax.dynamic_slice(obs_img, (actual_start,), (m_slice_gp,))
                    wo_s = jax.lax.dynamic_slice(w_o_s, (actual_start,), (m_slice_gp,))
                    return W_acc.at[p_loc_c, oi_s].add(wo_s * in_sub)

                def _finish_bata_chunk(p0, W_blk, L_sub_acc):
                    p_gidx = jnp.clip(p0 + jnp.arange(p_chunk_gp, dtype=jnp.int32), 0, P_b - 1)
                    p_valid = (p0 + jnp.arange(p_chunk_gp, dtype=jnp.int32) < n_pts_eff).astype(sdtype)
                    inv_a_c = inv_a[p_gidx] * p_valid
                    return L_sub_acc + (W_blk.T @ (W_blk * inv_a_c[:, None])).astype(jnp.float64)

                L_sub = _run_chunked_point_loop(
                    obs_pt,
                    chunk_bounds_gp,
                    n_active_chunks_gp,
                    p_chunk_gp,
                    m_slice_gp,
                    jnp.zeros((N_b, N_b), dtype=jnp.float64),
                    _init_bata_chunk,
                    _slice_bata_chunk,
                    _finish_bata_chunk,
                    mask_dtype=sdtype,
                )
                L_obs = jnp.diag(d_cam.astype(jnp.float64)) - L_sub
            else:
                W_inc = jnp.zeros((P_b, N_b), dtype=sdtype).at[obs_pt, obs_img].add(w_o_s)
                W_scaled = W_inc * inv_a[:, None]
                L_obs = (jnp.diag(d_cam) - W_inc.T @ W_scaled).astype(jnp.float64)

            # Balanced camera-to-camera edges (tiny E_b -> keep FP64)
            L_cc = jnp.zeros((N_b, N_b), dtype=jnp.float64)
            L_cc = L_cc.at[ei, ei].add(w_e)
            L_cc = L_cc.at[ej, ej].add(w_e)
            L_cc = L_cc.at[ei, ej].add(-w_e)
            L_cc = L_cc.at[ej, ei].add(-w_e)
            w_sd_e = (w_e * s_e)[:, None] * d_edge
            rhs_cc = jnp.zeros((N_b, 3), dtype=jnp.float64)
            rhs_cc = rhs_cc.at[ej].add(w_sd_e)
            rhs_cc = rhs_cc.at[ei].add(-w_sd_e)

            L_base = L_obs + L_cc
            rhs_base = rhs_obs + rhs_cc

            L_3 = L_base[None, :, :] + jax.vmap(jnp.diag)(pw2.T)
            L_3 = jnp.where(node_outer_mask[None, :, :], L_3, 0.0) + node_inact_diag[None, :, :]
            L_3 = 0.5 * (L_3 + jnp.swapaxes(L_3, -1, -2))
            rhs_3 = jnp.where(node_mask[None, :], rhs_base.T + (pw2 * prior_pos_safe).T, 0.0)
            L_chol_3 = jnp.linalg.cholesky(L_3)
            chol_ok = jnp.all(jnp.isfinite(L_chol_3))
            # Gate degree-scaled regularization Cholesky behind lax.cond (skips 2nd Cholesky 99.9% of iters!)
            eye_nb = jnp.eye(N_b, dtype=jnp.float64)[None, :, :]
            diag_scale = jnp.maximum(jnp.max(jnp.abs(d_cam.astype(jnp.float64))), 1.0)

            def _retry_reg_chol(_):
                L_3_reg = L_3 + (1e-5 * diag_scale) * eye_nb
                L_chol_reg = jnp.linalg.cholesky(L_3_reg)
                reg_ok = jnp.all(jnp.isfinite(L_chol_reg))
                return jnp.where(reg_ok, L_chol_reg, jnp.broadcast_to(eye_nb, L_3.shape)), reg_ok

            L_chol_safe, solve_ok = jax.lax.cond(
                chol_ok,
                lambda _: (L_chol_3, jnp.bool_(True)),
                _retry_reg_chol,
                None,
            )
            C_solved = jax.vmap(lambda Lc, r: jax.scipy.linalg.cho_solve((Lc, True), r))(
                L_chol_safe, rhs_3
            ).T
            c_fallback = C_guess if C_guess is not None else jnp.zeros((N_b, 3), dtype=jnp.float64)
            C_new = jnp.where(solve_ok & jnp.all(jnp.isfinite(C_solved)), C_solved, c_fallback)
            X_new = (
                (
                    jnp.zeros((P_b, 3), dtype=sdtype).at[obs_pt].add(w_o_s[:, None] * C_new.astype(sdtype)[obs_img])
                    * inv_a[:, None]
                    + r_bar
                ).astype(jnp.float64)
                * pt_active[:, None]
            )
            return C_new, X_new

        # Prior centroid & span for metric cold-start initialization and 1-prior scaling anchor
        p_has = (jnp.sum(prior_w_safe, axis=-1) > 0.0).astype(jnp.float64)
        p_cnt = jnp.maximum(jnp.sum(p_has), 1.0)
        p_mean = jnp.sum(jnp.where(p_has[:, None] > 0.5, prior_pos_safe, 0.0), axis=0) / p_cnt
        p_rms = jnp.sqrt(
            jnp.sum(jnp.where(p_has > 0.5, jnp.sum((prior_pos_safe - p_mean[None, :]) ** 2, axis=-1), 0.0)) / p_cnt + 1e-12
        )
        init_scale = jnp.where(has_scale_prior, jnp.maximum(p_rms, 1.0), 1.0)
        scale_origin = jnp.where(jnp.sum(p_has) > 0.5, p_mean, jnp.zeros(3, dtype=jnp.float64))

        # Cold start vs warm start
        s_o_cold = init_scale * jnp.ones((M_b,), dtype=jnp.float64) * obs_mask
        s_e_cold = 0.25 * init_scale * jnp.ones((E_b,), dtype=jnp.float64) * edge_mask
        C_cold, X_cold = solve_CX_bata(s_o_cold, w_obs, s_e_cold, w_edge, init_scale)
        d_cold = jnp.linalg.norm(X_cold[obs_pt] - C_cold[obs_img], axis=-1)
        mean_d_cold = jnp.maximum(jnp.sum(d_cold * obs_mask) / n_valid_obs, 1e-8)
        C_cold = jnp.where(has_scale_prior, C_cold, scale_origin[None, :] + (C_cold - scale_origin[None, :]) / mean_d_cold)
        X_cold = jnp.where(has_scale_prior, X_cold, (scale_origin[None, :] + (X_cold - scale_origin[None, :]) / mean_d_cold) * pt_active[:, None])

        C0 = jnp.where(use_warm, C_warm, C_cold)
        X0 = jnp.where(use_warm, X_warm, X_cold)

        def bata_body(_it, state):
            C_cur, X_cur = state
            diff_o = X_cur[obs_pt] - C_cur[obs_img]
            s_o_raw = jnp.sum(diff_o * d_obs, axis=-1)
            diff_e = C_cur[ej] - C_cur[ei]
            s_e_raw = jnp.sum(diff_e * d_edge, axis=-1)

            s_o_pos_free = jnp.maximum(0.05, s_o_raw) * obs_mask
            mean_s_free = jnp.maximum(jnp.sum(s_o_pos_free) / n_valid_obs, 1e-8)
            s_o_pos_met = jnp.maximum(1e-3, s_o_raw) * obs_mask
            mean_s_met = jnp.maximum(jnp.sum(s_o_pos_met) / n_valid_obs, 1e-6)

            scene_scale = jnp.where(has_scale_prior, mean_s_met, 1.0)
            s_o_new = jnp.where(has_scale_prior, s_o_pos_met, s_o_pos_free / mean_s_free)
            s_e_new = jnp.where(
                has_scale_prior,
                jnp.maximum(1e-3, s_e_raw) * edge_mask,
                jnp.maximum(1e-3, s_e_raw / mean_s_free) * edge_mask,
            )

            # Normalized residuals for scale-invariant Cauchy IRLS weights
            denom_o = jnp.where(has_scale_prior, scene_scale, mean_s_free)
            res_o = (diff_o / denom_o) - (s_o_new / scene_scale)[:, None] * d_obs
            r2_o = jnp.sum(res_o * res_o, axis=-1)
            w_o_irls = w_obs / (1.0 + r2_o / bata_s2)

            res_e = (diff_e / denom_o) - (s_e_new / scene_scale)[:, None] * d_edge
            r2_e = jnp.sum(res_e * res_e, axis=-1)
            w_e_irls = w_edge / (1.0 + r2_e / bata_s2)

            C_new, X_new = solve_CX_bata(s_o_new, w_o_irls, s_e_new, w_e_irls, scene_scale, C_guess=C_cur)
            d_new = jnp.linalg.norm(X_new[obs_pt] - C_new[obs_img], axis=-1)
            mean_d = jnp.maximum(jnp.sum(d_new * obs_mask) / n_valid_obs, 1e-8)
            C_out = jnp.where(has_scale_prior, C_new, scale_origin[None, :] + (C_new - scale_origin[None, :]) / mean_d)
            X_out = jnp.where(has_scale_prior, X_new, (scale_origin[None, :] + (X_new - scale_origin[None, :]) / mean_d) * pt_active[:, None])
            step_ok = jnp.all(jnp.isfinite(C_out)) & jnp.all(jnp.isfinite(X_out))
            return (jnp.where(step_ok, C_out, C_cur), jnp.where(step_ok, X_out, X_cur))

        C_bata, X_bata = jax.lax.fori_loop(0, bata_iters, bata_body, (C0, X0))

    eff_lm_iters = jnp.where(jnp.asarray(run_lm, dtype=jnp.bool_), lm_iters, jnp.int32(0))

    # ------------------------------------------------------------------
    # Joint positioning with observation scales or normalized angular residuals.
    # ------------------------------------------------------------------
    pw2_ang = prior_w_safe * prior_w_safe  # (N_b, 3)
    acc_dtype = jnp.float64 if not use_pcg else sdtype
    eye3_acc = eye3_64 if not use_pcg else eye3_s
    eps_a = jnp.asarray(1e-7 if (use_pcg and mixed_precision) else 1e-9, dtype=acc_dtype)
    I3_batch_s = jnp.broadcast_to(eye3_s, (N_b, 3, 3)) if use_pcg else jnp.zeros((0, 0, 0), dtype=sdtype)

    def eval_cost(C_c, X_c, scales):
        v_o = X_c[obs_pt] - C_c[obs_img]
        ell_o = jnp.sqrt(jnp.sum(v_o * v_o, axis=-1) + 1e-12)
        v_hat_o = v_o * scales[:, None] if optimize_scales else v_o / ell_o[:, None]
        r_o = v_hat_o - d_obs
        r2_o = jnp.sum(r_o * r_o, axis=-1)
        if optimize_scales:
            rho = jnp.where(r2_o <= ang_s2, r2_o, 2.0 * jnp.sqrt(ang_s2 * jnp.maximum(r2_o, ang_s2)) - ang_s2)
        else:
            rho = ang_s2 * jnp.log1p(r2_o / ang_s2)
        c_obs = 0.5 * jnp.sum(rho * w_obs)

        v_e = C_c[ej] - C_c[ei]
        ell_e = jnp.sqrt(jnp.sum(v_e * v_e, axis=-1) + 1e-12)
        v_hat_e = v_e / ell_e[:, None]
        r_e = v_hat_e - d_edge
        r2_e = jnp.sum(r_e * r_e, axis=-1)
        c_edge = jnp.sum(0.5 * ang_s2 * jnp.log1p(r2_e / ang_s2) * w_edge)

        dp = jnp.where(p_valid_mask[:, None], C_c - prior_pos_safe, 0.0)
        c_prior = 0.5 * jnp.sum(pw2_ang * dp * dp)
        return c_obs + c_edge + c_prior, (ell_o, v_hat_o, r2_o, ell_e, v_hat_e, r2_e)

    def _build_camera_system(C_c, ell_e, v_hat_e, r2_e, A_o, A_o_sym, g_o):
        w_e = w_edge / (1.0 + r2_e / ang_s2)
        inv_l_e = jnp.where(edge_mask > 0.5, 1.0 / jnp.maximum(ell_e, 1e-4), 0.0)
        vh_e_a = v_hat_e.astype(acc_dtype)
        proj_e = eye3_acc[None, :, :] - vh_e_a[:, :, None] * vh_e_a[:, None, :]
        A_e = proj_e * (w_e * inv_l_e * inv_l_e).astype(acc_dtype)[:, None, None]
        vd_e = jnp.sum(v_hat_e * d_edge, axis=-1, keepdims=True)
        g_e = (-(w_e * inv_l_e)[:, None] * (d_edge - vd_e * v_hat_e)).astype(acc_dtype)

        # Fuse symmetric A_o (6) + -g_o (3) = 9 channels into ONE adaptive striped scatter
        cam_obs = _scatter_cam_add(jnp.concatenate([A_o_sym, -g_o], axis=-1), acc_dtype)
        U_diag_blk = _unpack_sym_3x3(cam_obs[:, :6])
        g_C = cam_obs[:, 6:].at[ej].add(g_e).at[ei].add(-g_e)
        g_C = g_C + (pw2_ang * jnp.where(p_valid_mask[:, None], C_c - prior_pos_safe, 0.0)).astype(acc_dtype)

        if use_pcg:
            U_diag_blk = U_diag_blk.at[ei].add(A_e).at[ej].add(A_e)
            U_diag_blk = U_diag_blk + pw2_ang.astype(sdtype)[:, :, None] * eye3_s[None, :, :]
            U_diag = jnp.diagonal(U_diag_blk, axis1=-2, axis2=-1)
            return A_e, g_C, U_diag_blk, U_diag, None, None
        U_diag_blk = U_diag_blk.at[ei].add(A_e).at[ej].add(A_e)
        U_diag_blk = U_diag_blk + pw2_ang[:, :, None] * eye3_64[None, :, :]
        U_off = jnp.zeros((N_b, N_b, 3, 3), dtype=jnp.float64).at[ei, ej].add(-A_e)
        U_blocks = U_off + jnp.transpose(U_off, (1, 0, 3, 2))
        U_blocks = U_blocks.at[idx_n, idx_n].add(U_diag_blk)
        U_mat = jnp.transpose(U_blocks, (0, 2, 1, 3)).reshape(D_c, D_c)
        U_diag = jnp.diag(U_mat)
        if (not use_sparse_schur) and (not use_chunked_schur):
            A_o_s = A_o.astype(sdtype)
            W_T = (
                jnp.zeros((P_b, N_b, 3, 3), dtype=sdtype)
                .at[obs_pt, obs_img]
                .add(-A_o_s)
                .reshape(P_b, D_c, 3)
            )
            W_T_mat = jnp.transpose(W_T, (0, 2, 1)).reshape(3 * P_b, D_c)
        else:
            W_T = None
            W_T_mat = None
        return A_e, g_C, U_mat, U_diag, W_T, W_T_mat

    def _solve_linear_step(lam_val, A_o, A_e, V_blocks, V_diag, g_X, g_C, U_obj, U_diag, W_T, W_T_mat):
        _, V_inv = _invert_damped_v_blocks(V_blocks, V_diag, lam_val, eps_a)
        Vinv_gX = jnp.einsum("pij,pj->pi", V_inv, g_X)

        if use_pcg:
            U_diag_blk = U_obj
            U_damp_3 = _compute_lm_damping(U_diag, lam_val, eps_a)
            U_damp_blk = U_diag_blk + U_damp_3[:, :, None] * eye3_s[None, :, :]

            AV = jnp.matmul(A_o, V_inv[obs_pt])
            S_sub = jnp.zeros((N_b, 3, 3), dtype=sdtype).at[obs_img].add(jnp.matmul(AV, A_o))
            U_sym = jnp.asarray(0.5, dtype=sdtype) * (U_damp_blk + jnp.swapaxes(U_damp_blk, -1, -2))
            diag_fb_src = jnp.diagonal(U_sym, axis1=-2, axis2=-1)
            diag_fb = jnp.sqrt(
                jnp.where(
                    jnp.isfinite(diag_fb_src),
                    jnp.maximum(diag_fb_src, eps_a),
                    jnp.asarray(1.0, dtype=sdtype),
                )
            )
            P_inv_3 = _invert_spd_blocks_with_fallback(
                U_damp_blk - S_sub,
                I3_batch_s,
                U_fallback=U_sym,
                diag_fallback=diag_fb,
            )

            W_Vinv_gX = jnp.zeros((N_b, 3), dtype=sdtype).at[obs_img].add(
                -jnp.einsum("mij,mj->mi", A_o, Vinv_gX[obs_pt])
            )
            rhs_c_3 = jnp.where(node_mask[:, None], -(g_C - W_Vinv_gX), jnp.asarray(0.0, dtype=sdtype))

            def schur_mv(x):
                xa = jnp.where(node_mask[:, None], x, jnp.asarray(0.0, dtype=sdtype))
                Ao_x = jnp.einsum("mij,mj->mi", A_o, xa[obs_img])
                v_pt = jnp.zeros((P_b, 3), dtype=sdtype).at[obs_pt].add(-Ao_x)
                q_pt = jnp.einsum("pij,pj->pi", V_inv, v_pt)
                Sx_o = jnp.zeros((N_b, 3), dtype=sdtype).at[obs_img].add(
                    jnp.einsum("mij,mj->mi", A_o, xa[obs_img] + q_pt[obs_pt])
                )
                de = xa[ej] - xa[ei]
                Ae_de = jnp.einsum("eij,ej->ei", A_e, de)
                Sx_cc = jnp.zeros((N_b, 3), dtype=sdtype).at[ej].add(Ae_de).at[ei].add(-Ae_de)
                Sx = Sx_o + Sx_cc + (pw2_ang.astype(sdtype) + U_damp_3) * xa
                return jnp.where(node_mask[:, None], Sx, x)

            def precond_3(v):
                va = jnp.where(node_mask[:, None], v, jnp.asarray(0.0, dtype=sdtype))
                z = jnp.einsum("nij,nj->ni", P_inv_3, va)
                return jnp.where(node_mask[:, None], z, jnp.asarray(0.0, dtype=sdtype))

            pcg_tol_s = jnp.asarray(1e-4 if mixed_precision else 1e-6, dtype=sdtype)
            tiny_s = jnp.asarray(1e-26 if mixed_precision else 1e-30, dtype=sdtype)
            dC_3_s, _ = _run_pcg_linear_solve(
                schur_mv,
                precond_3,
                rhs_c_3,
                node_mask[:, None],
                pcg_tol_s,
                jnp.int32(200),
                tiny_s,
            )
            WT_dC = jnp.zeros((P_b, 3), dtype=sdtype).at[obs_pt].add(
                -jnp.einsum("mij,mj->mi", A_o, dC_3_s[obs_img])
            )
            dC_vec = jnp.where(active_c_mask, dC_3_s.reshape(D_c).astype(jnp.float64), 0.0)
            dX = (-jnp.einsum("pij,pj->pi", V_inv, g_X + WT_dC)).astype(jnp.float64) * pt_active[:, None]
            return dC_vec, dX

        U_mat = U_obj
        g_C_vec = g_C.reshape(D_c)
        U_damp = _compute_lm_damping(U_diag, lam_val, jnp.asarray(1e-9, dtype=jnp.float64))

        A_o_s = A_o.astype(sdtype)
        V_inv_s = V_inv.astype(sdtype)
        Vinv_gX_s = Vinv_gX.astype(sdtype)

        if use_sparse_schur:
            AV_m_s = jnp.matmul(A_o_s, V_inv_s[obs_pt])
            W_Vinv_gX = (
                jnp.zeros((N_b, 3), dtype=jnp.float64)
                .at[obs_img]
                .add(-jnp.einsum("mij,mj->mi", A_o_s, Vinv_gX_s[obs_pt]).astype(jnp.float64))
                .reshape(D_c)
            )
            S_half = _accumulate_sparse_schur_upper(
                pair_m1,
                pair_m2,
                n_pairs_real,
                obs_img,
                (N_b, N_b, 3, 3),
                jnp.float64,
                lambda m1_c, m2_c, w_p: jnp.matmul(AV_m_s[m1_c], A_o_s[m2_c]) * w_p[:, None, None],
                weight_dtype=sdtype,
            )
            S_half_mat = jnp.transpose(S_half, (0, 2, 1, 3)).reshape(D_c, D_c)
            W_Vinv_WT = S_half_mat + S_half_mat.T
            rhs_c = jnp.where(active_c_mask, -(g_C_vec - W_Vinv_gX), 0.0)
        elif use_chunked_schur:
            z0_i = jnp.int32(0)

            def _init_gp_chunk():
                return jnp.zeros((p_chunk_gp, N_b, 3, 3), dtype=sdtype)

            def _slice_gp_chunk(actual_start, p_loc_c, in_sub, W_acc):
                oi_s = jax.lax.dynamic_slice(obs_img, (actual_start,), (m_slice_gp,))
                Ao_s = (
                    jax.lax.dynamic_slice(A_o_s, (actual_start, z0_i, z0_i), (m_slice_gp, 3, 3))
                    * (-in_sub)[:, None, None]
                )
                return W_acc.at[p_loc_c, oi_s].add(Ao_s)

            def _finish_gp_chunk(p0, W_blk, outer_acc):
                S_sub_acc, rhs_sub_acc = outer_acc
                W_c = W_blk.reshape(p_chunk_gp, D_c, 3)
                p_gidx = jnp.clip(p0 + jnp.arange(p_chunk_gp, dtype=jnp.int32), 0, P_b - 1)
                p_valid = (p0 + jnp.arange(p_chunk_gp, dtype=jnp.int32) < n_pts_eff).astype(sdtype)
                Vinv_c = V_inv_s[p_gidx] * p_valid[:, None, None]
                Vinv_gX_c = Vinv_gX_s[p_gidx] * p_valid[:, None]
                rhs_next = rhs_sub_acc + jnp.einsum("pck,pk->c", W_c, Vinv_gX_c).astype(jnp.float64)
                WVinv_c = jnp.einsum("pci,pij->pcj", W_c, Vinv_c)
                W_c_mat = jnp.transpose(W_c, (0, 2, 1)).reshape(3 * p_chunk_gp, D_c)
                S_next = S_sub_acc + (
                    jnp.transpose(WVinv_c, (1, 0, 2)).reshape(D_c, 3 * p_chunk_gp) @ W_c_mat
                ).astype(jnp.float64)
                return (S_next, rhs_next)

            W_Vinv_WT, W_Vinv_gX = _run_chunked_point_loop(
                obs_pt,
                chunk_bounds_gp,
                n_active_chunks_gp,
                p_chunk_gp,
                m_slice_gp,
                (
                    jnp.zeros((D_c, D_c), dtype=jnp.float64),
                    jnp.zeros((D_c,), dtype=jnp.float64),
                ),
                _init_gp_chunk,
                _slice_gp_chunk,
                _finish_gp_chunk,
                mask_dtype=sdtype,
            )
            rhs_c = jnp.where(active_c_mask, -(g_C_vec - W_Vinv_gX), 0.0)
        else:
            W_Vinv_gX = jnp.einsum("pck,pk->c", W_T, Vinv_gX_s).astype(jnp.float64)
            rhs_c = jnp.where(active_c_mask, -(g_C_vec - W_Vinv_gX), 0.0)
            WVinv = jnp.einsum("pci,pij->pcj", W_T, V_inv_s)
            W_Vinv_WT = (
                jnp.transpose(WVinv, (1, 0, 2)).reshape(D_c, 3 * P_b) @ W_T_mat
            ).astype(jnp.float64)

        S_mat = U_mat + jnp.diag(U_damp) - W_Vinv_WT
        S_mat = jnp.where(active_c_outer_mask, S_mat, inact_c_diag)
        S_mat = 0.5 * (S_mat + S_mat.T)
        L_chol = jnp.linalg.cholesky(S_mat)
        dC_raw = jnp.where(
            active_c_mask, jax.scipy.linalg.cho_solve((L_chol, True), rhs_c), 0.0
        )
        dC_finite = jnp.all(jnp.isfinite(L_chol)) & jnp.all(jnp.isfinite(dC_raw))
        dC_vec = jnp.where(dC_finite, dC_raw, jnp.zeros_like(dC_raw))
        dC_3 = dC_vec.reshape(N_b, 3)
        WT_dC = jnp.zeros((P_b, 3), dtype=jnp.float64).at[obs_pt].add(
            -jnp.einsum("mij,mj->mi", A_o, dC_3[obs_img])
        )
        dX_raw = (-jnp.einsum("pij,pj->pi", V_inv, g_X + WT_dC)) * pt_active[:, None]
        dX = jnp.where(dC_finite, dX_raw, jnp.zeros_like(dX_raw))
        return dC_vec, dX

    def lm_step(state: _JointPosCarry) -> _JointPosCarry:
        it, C_c, X_c, scales, cost0 = state.it, state.C, state.X, state.scales, state.cost
        ell_o, v_hat_o, r2_o = state.ell_o, state.v_hat_o, state.r2_o
        ell_e, v_hat_e, r2_e = state.ell_e, state.v_hat_e, state.r2_e
        lam, small_cnt = state.lam, state.small_cnt

        if optimize_scales:
            # Eliminate ds from r = s (X - C) - d. Anchoring one scale fixes the free scene scale.
            w_o = w_obs * jnp.sqrt(ang_s2 / jnp.maximum(r2_o, ang_s2))
            v = X_c[obs_pt] - C_c[obs_img]
            inv_h = 1.0 / ((1.0 + lam) * ell_o**2)
            inv_h = inv_h.at[scale_anchor_idx].set(
                jnp.where(has_scale_prior, inv_h[scale_anchor_idx], 0.0)
            )
            v_a = v.astype(acc_dtype)
            v_invh_a = (v * inv_h[:, None]).astype(acc_dtype)
            s2w = (w_o * scales**2).astype(acc_dtype)
            A_o_sym = jnp.stack(
                [
                    (1.0 - v_invh_a[:, 0] * v_a[:, 0]) * s2w,
                    (-v_invh_a[:, 0] * v_a[:, 1]) * s2w,
                    (-v_invh_a[:, 0] * v_a[:, 2]) * s2w,
                    (1.0 - v_invh_a[:, 1] * v_a[:, 1]) * s2w,
                    (-v_invh_a[:, 1] * v_a[:, 2]) * s2w,
                    (1.0 - v_invh_a[:, 2] * v_a[:, 2]) * s2w,
                ],
                axis=-1,
            )
            A_o = _unpack_sym_3x3(A_o_sym)
            r_o_a = (v_hat_o - d_obs).astype(acc_dtype)
            g_o = (
                (r_o_a - v_invh_a * jnp.sum(v_a * r_o_a, axis=-1, keepdims=True))
                * (w_o * scales).astype(acc_dtype)[:, None]
            )
            V_sym = jnp.zeros((P_b, 6), dtype=acc_dtype).at[obs_pt].add(A_o_sym)
            V_blocks = _unpack_sym_3x3(V_sym)
            g_X = jnp.zeros((P_b, 3), dtype=acc_dtype).at[obs_pt].add(g_o)
            V_diag = jnp.stack([V_sym[:, 0], V_sym[:, 3], V_sym[:, 5]], axis=-1)
            A_e, g_C, U_obj, U_diag, W_T, W_T_mat = _build_camera_system(
                C_c, ell_e, v_hat_e, r2_e, A_o, A_o_sym, g_o
            )
            dC_vec, dX = _solve_linear_step(
                lam, A_o, A_e, V_blocks, V_diag, g_X, g_C, U_obj, U_diag, W_T, W_T_mat
            )
            C_try = C_c + dC_vec.reshape(N_b, 3)
            X_try = (X_c + dX) * pt_active[:, None]
            residual = scales[:, None] * (X_try[obs_pt] - C_try[obs_img]) - d_obs
            s_try = jnp.maximum(1e-5, scales - inv_h * jnp.sum(v * residual, axis=1))
            cost1, aux1 = eval_cost(C_try, X_try, s_try)
            ell_o1, v_hat_o1, r2_o1, ell_e1, v_hat_e1, r2_e1 = aux1
            ok = jnp.isfinite(cost1) & (cost1 < cost0) & jnp.all(jnp.isfinite(dC_vec)) & jnp.all(jnp.isfinite(dX))
            rel_impr = (cost0 - cost1) / jnp.maximum(cost0, 1e-12)
            step_rms = jnp.sqrt(jnp.sum(dC_vec * dC_vec) / jnp.maximum(jnp.sum(active_c), 1.0))
            small_step = ok & (rel_impr < 1e-6) & (step_rms < 1e-4)
            next_small_cnt = jnp.where(
                ok,
                jnp.where(small_step, small_cnt + jnp.int32(1), jnp.int32(0)),
                small_cnt,
            )
            next_lam = jnp.where(ok, jnp.maximum(lam * 0.3, 1e-7), jnp.minimum(lam * 5.0, 1e6))
            next_stalled = (~ok) & (lam >= 1e6)
            return _JointPosCarry(
                it=it + jnp.int32(1),
                C=jnp.where(ok, C_try, C_c),
                X=jnp.where(ok, X_try, X_c),
                scales=jnp.where(ok, s_try, scales),
                cost=jnp.where(ok, cost1, cost0),
                ell_o=jnp.where(ok, ell_o1, ell_o),
                v_hat_o=jnp.where(ok, v_hat_o1, v_hat_o),
                r2_o=jnp.where(ok, r2_o1, r2_o),
                ell_e=jnp.where(ok, ell_e1, ell_e),
                v_hat_e=jnp.where(ok, v_hat_e1, v_hat_e),
                r2_e=jnp.where(ok, r2_e1, r2_e),
                lam=next_lam,
                small_cnt=next_small_cnt,
                stalled=next_stalled,
            )

        # Angular Cauchy-LM: linearize ONCE per outer iteration and reuse across rejected damping trials!
        w_o = w_obs / (1.0 + r2_o / ang_s2)
        inv_l_o = jnp.where(obs_mask > 0.5, 1.0 / jnp.maximum(ell_o, 1e-4), 0.0)
        vh_o_a = v_hat_o.astype(acc_dtype)
        w_il2 = (w_o * inv_l_o * inv_l_o).astype(acc_dtype)
        A_o_sym = jnp.stack(
            [
                (1.0 - vh_o_a[:, 0] * vh_o_a[:, 0]) * w_il2,
                (-vh_o_a[:, 0] * vh_o_a[:, 1]) * w_il2,
                (-vh_o_a[:, 0] * vh_o_a[:, 2]) * w_il2,
                (1.0 - vh_o_a[:, 1] * vh_o_a[:, 1]) * w_il2,
                (-vh_o_a[:, 1] * vh_o_a[:, 2]) * w_il2,
                (1.0 - vh_o_a[:, 2] * vh_o_a[:, 2]) * w_il2,
            ],
            axis=-1,
        )
        A_o = _unpack_sym_3x3(A_o_sym)
        vd_o = jnp.sum(v_hat_o * d_obs, axis=-1, keepdims=True)
        g_o = (-(w_o * inv_l_o)[:, None] * (d_obs - vd_o * v_hat_o)).astype(acc_dtype)

        V_sym = jnp.zeros((P_b, 6), dtype=acc_dtype).at[obs_pt].add(A_o_sym)
        V_blocks = _unpack_sym_3x3(V_sym)
        g_X = jnp.zeros((P_b, 3), dtype=acc_dtype).at[obs_pt].add(g_o)
        V_diag = jnp.stack([V_sym[:, 0], V_sym[:, 3], V_sym[:, 5]], axis=-1)
        A_e, g_C, U_obj, U_diag, W_T, W_T_mat = _build_camera_system(
            C_c, ell_e, v_hat_e, r2_e, A_o, A_o_sym, g_o
        )

        def _inner_cond(ist: _JointPosInnerCarry):
            return (ist.trial < 6) & (~ist.accepted) & ((ist.trial == 0) | (ist.lam < 1e6))

        def _inner_body(ist: _JointPosInnerCarry) -> _JointPosInnerCarry:
            lam_t = ist.lam
            dC_vec, dX = _solve_linear_step(
                lam_t, A_o, A_e, V_blocks, V_diag, g_X, g_C, U_obj, U_diag, W_T, W_T_mat
            )
            C_try = C_c + dC_vec.reshape(N_b, 3)
            X_try = (X_c + dX) * pt_active[:, None]
            d_try = jnp.linalg.norm(X_try[obs_pt] - C_try[obs_img], axis=-1)
            mean_d_try = jnp.maximum(jnp.sum(d_try * obs_mask) / n_valid_obs, 1e-8)
            C_try = jnp.where(has_scale_prior, C_try, scale_origin[None, :] + (C_try - scale_origin[None, :]) / mean_d_try)
            X_try = jnp.where(has_scale_prior, X_try, (scale_origin[None, :] + (X_try - scale_origin[None, :]) / mean_d_try) * pt_active[:, None])

            cost1, aux1 = eval_cost(C_try, X_try, scales)
            ell_o1, v_hat_o1, r2_o1, ell_e1, v_hat_e1, r2_e1 = aux1
            ok = jnp.isfinite(cost1) & (cost1 < cost0) & jnp.all(jnp.isfinite(dC_vec)) & jnp.all(jnp.isfinite(dX))
            rel_impr = (cost0 - cost1) / jnp.maximum(cost0, 1e-12)
            step_rms = jnp.sqrt(jnp.sum(dC_vec * dC_vec) / jnp.maximum(jnp.sum(active_c), 1.0))
            small_step = ok & (rel_impr < 1e-6) & (step_rms < 1e-4)
            next_small_cnt = jnp.where(
                ok,
                jnp.where(small_step, small_cnt + jnp.int32(1), jnp.int32(0)),
                ist.small_cnt,
            )
            next_lam = jnp.where(ok, jnp.maximum(lam_t * 0.3, 1e-7), jnp.minimum(lam_t * 5.0, 1e6))
            return _JointPosInnerCarry(
                trial=ist.trial + jnp.int32(1),
                C=jnp.where(ok, C_try, ist.C),
                X=jnp.where(ok, X_try, ist.X),
                scales=scales,
                cost=jnp.where(ok, cost1, ist.cost),
                ell_o=jnp.where(ok, ell_o1, ist.ell_o),
                v_hat_o=jnp.where(ok, v_hat_o1, ist.v_hat_o),
                r2_o=jnp.where(ok, r2_o1, ist.r2_o),
                ell_e=jnp.where(ok, ell_e1, ist.ell_e),
                v_hat_e=jnp.where(ok, v_hat_e1, ist.v_hat_e),
                r2_e=jnp.where(ok, r2_e1, ist.r2_e),
                lam=next_lam,
                small_cnt=next_small_cnt,
                accepted=ok,
            )

        fin_in = jax.lax.while_loop(
            _inner_cond,
            _inner_body,
            _JointPosInnerCarry(
                trial=jnp.int32(0),
                C=C_c,
                X=X_c,
                scales=scales,
                cost=cost0,
                ell_o=ell_o,
                v_hat_o=v_hat_o,
                r2_o=r2_o,
                ell_e=ell_e,
                v_hat_e=v_hat_e,
                r2_e=r2_e,
                lam=lam,
                small_cnt=small_cnt,
                accepted=jnp.bool_(False),
            ),
        )
        return _JointPosCarry(
            it=it + jnp.int32(1),
            C=fin_in.C,
            X=fin_in.X,
            scales=fin_in.scales,
            cost=fin_in.cost,
            ell_o=fin_in.ell_o,
            v_hat_o=fin_in.v_hat_o,
            r2_o=fin_in.r2_o,
            ell_e=fin_in.ell_e,
            v_hat_e=fin_in.v_hat_e,
            r2_e=fin_in.r2_e,
            lam=fin_in.lam,
            small_cnt=fin_in.small_cnt,
            stalled=(~fin_in.accepted) & (fin_in.lam >= 1e6),
        )

    scales = jnp.ones_like(w_obs)
    if optimize_scales:
        v0 = X_bata[obs_pt] - C_bata[obs_img]
        init_from_warm = use_warm | jnp.bool_(do_bata)
        scales = jnp.where(
            init_from_warm & (obs_mask > 0.5),
            1.0 / jnp.maximum(jnp.linalg.norm(v0, axis=1), 1e-5),
            scales,
        )
    cost_init, (ell_o0, v_hat_o0, r2_o0, ell_e0, v_hat_e0, r2_e0) = eval_cost(C_bata, X_bata, scales)
    fin_state = jax.lax.while_loop(
        lambda st: (st.it < eff_lm_iters) & (st.small_cnt < jnp.int32(2)) & (~st.stalled),
        lm_step,
        _JointPosCarry(
            it=jnp.int32(0),
            C=C_bata,
            X=X_bata,
            scales=scales,
            cost=cost_init,
            ell_o=ell_o0,
            v_hat_o=v_hat_o0,
            r2_o=r2_o0,
            ell_e=ell_e0,
            v_hat_e=v_hat_e0,
            r2_e=r2_e0,
            lam=jnp.asarray(1e-2, dtype=jnp.float64),
            small_cnt=jnp.int32(0),
            stalled=jnp.bool_(False),
        ),
    )
    return fin_state.C, fin_state.X


_solve_global_positioning_joint_jit = pallax_jit(
    _solve_global_positioning_joint_impl,
    static_argnames=_JOINT_POS_STATIC_ARGNAMES,
)

_solve_global_positioning_joint_donate_jit = pallax_jit(
    _solve_global_positioning_joint_impl,
    static_argnames=_JOINT_POS_STATIC_ARGNAMES,
    donate_argnames=("C_warm", "X_warm"),
)


def solve_global_positioning_joint_gpu(
    num_nodes: int,
    Rs_global: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
    obs_uv: np.ndarray,
    num_points: int,
    edge_i: Optional[np.ndarray] = None,
    edge_j: Optional[np.ndarray] = None,
    t_ij: Optional[np.ndarray] = None,
    edge_weights: Optional[np.ndarray] = None,
    cc_weight_ratio: float = 0.0,
    pose_prior_positions: Optional[np.ndarray] = None,
    pose_prior_weights: Optional[np.ndarray] = None,
    C_init: Optional[np.ndarray] = None,
    X_init: Optional[np.ndarray] = None,
    bata_iters: int = 0,
    lm_iters: int = 100,
    cauchy_scale: float = 0.05,
    bata_huber_scale: float = 0.15,
    mixed_precision: Optional[bool] = None,
    use_pcg: Optional[bool] = None,
    use_sparse_schur: Optional[bool] = None,
    random_seed: int = -1,
    loss_function_scale: float = 0.1,
    observation_weights: Optional[np.ndarray] = None,
    optimize_scales: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve GLOMAP (ECCV 2024) Joint Camera + 3D Point Global Positioning on GPU.

    Optimizes camera centers ``C (N, 3)`` and 3D points ``X (P, 3)`` jointly from
    normalized camera-to-point bearing rays, optional balanced camera-to-camera edges,
    and optional 3D pose priors. Handles collinear camera trajectories seamlessly.

    Returns ``(Cs (N, 3), Xs (P, 3))``.
    """
    if num_nodes == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((int(num_points), 3), dtype=np.float64)

    P = int(num_points)
    M_raw = int(obs_img.shape[0])
    if M_raw > 0:
        uv_arr = np.asarray(obs_uv, dtype=np.float64)
        obs_ok = np.all(np.isfinite(uv_arr), axis=-1)
        if observation_weights is not None:
            ow_arr = np.asarray(observation_weights, dtype=np.float64)
            obs_ok &= np.isfinite(ow_arr) & (ow_arr >= 0.0)
        else:
            ow_arr = None
        if not np.all(obs_ok):
            obs_img = obs_img[obs_ok]
            obs_pt = obs_pt[obs_ok]
            obs_uv = uv_arr[obs_ok]
            if ow_arr is not None:
                observation_weights = ow_arr[obs_ok]
    M = int(obs_img.shape[0])
    E = int(edge_i.shape[0]) if edge_i is not None else 0

    # World-space unit viewing rays d_{ij} = R_i^T @ normalize([u, v, 1])
    if M > 0:
        uv1 = np.concatenate([obs_uv.astype(np.float64), np.ones((M, 1), dtype=np.float64)], axis=-1)
        uv1 /= np.maximum(np.linalg.norm(uv1, axis=-1, keepdims=True), 1e-12)
        d_obs_np = np.einsum("mji,mj->mi", Rs_global[obs_img], uv1)
        d_obs_np /= np.maximum(np.linalg.norm(d_obs_np, axis=-1, keepdims=True), 1e-12)
    else:
        d_obs_np = np.zeros((0, 3), dtype=np.float64)

    # Balanced camera-to-camera world directions d_{ab} = -R_b^T @ normalize(t_ab)
    if E > 0 and edge_i is not None and edge_j is not None and t_ij is not None and cc_weight_ratio > 0.0:
        t_arr = np.asarray(t_ij, dtype=np.float64)
        t_norms = np.linalg.norm(t_arr, axis=-1)
        w_e_in = (
            np.asarray(edge_weights, dtype=np.float64)
            if edge_weights is not None
            else np.ones(E, dtype=np.float64)
        )
        valid_e = (
            np.all(np.isfinite(t_arr), axis=-1)
            & np.isfinite(w_e_in)
            & (w_e_in > 0.0)
            & (t_norms > 1e-8)
        )
        if np.any(valid_e):
            edge_i = np.asarray(edge_i, dtype=np.int32)[valid_e]
            edge_j = np.asarray(edge_j, dtype=np.int32)[valid_e]
            t_v = t_arr[valid_e]
            w_e_raw = w_e_in[valid_e]
            E = int(edge_i.shape[0])
            t_unit = t_v / np.linalg.norm(t_v, axis=-1, keepdims=True)
            d_edge_np = -np.einsum("eji,ej->ei", Rs_global[edge_j], t_unit)
            d_edge_np /= np.maximum(np.linalg.norm(d_edge_np, axis=-1, keepdims=True), 1e-12)
            w_e_sum = max(float(np.sum(w_e_raw)), 1e-9)
            target_cc_sum = cc_weight_ratio * max(float(M), float(E))
            w_edge_np = w_e_raw * (target_cc_sum / w_e_sum)
        else:
            E = 0
            d_edge_np = np.zeros((0, 3), dtype=np.float64)
            w_edge_np = np.zeros((0,), dtype=np.float64)
    else:
        E = 0
        d_edge_np = np.zeros((0, 3), dtype=np.float64)
        w_edge_np = np.zeros((0,), dtype=np.float64)

    # Pose prior parsing (sanitize non-finite positions/weights)
    prior_pos_np = np.zeros((num_nodes, 3), dtype=np.float64)
    prior_w_np = np.zeros((num_nodes, 3), dtype=np.float64)
    if pose_prior_positions is not None and pose_prior_weights is not None:
        pp_raw = np.asarray(pose_prior_positions, dtype=np.float64).reshape(num_nodes, 3)
        pw_in = np.asarray(pose_prior_weights, dtype=np.float64)
        pw_raw = (
            np.repeat(pw_in[:, None], 3, axis=1)
            if pw_in.ndim == 1
            else pw_in.reshape(num_nodes, 3)
        )
        p_ok = np.all(np.isfinite(pp_raw), axis=-1) & np.all(np.isfinite(pw_raw), axis=-1)
        prior_pos_np[p_ok] = pp_raw[p_ok]
        prior_w_np[p_ok] = np.maximum(pw_raw[p_ok], 0.0)
    num_priors = int(np.sum(np.any(prior_w_np > 0.0, axis=-1)))
    has_scale_prior = num_priors >= 2

    # Bucketed shapes with 384 tier so 257..384 cameras avoid 512-cam overhead
    N_b = camera_bucket_size(num_nodes)
    P_b = bucket_size(max(P, 1), min_bucket=1024)
    M_b = bucket_size(max(M, 1), min_bucket=4096)
    E_b = bucket_size(max(E, 1), min_bucket=64)

    # Sort observations by (obs_pt, obs_img) so chunked Schur assembly runs in strictly O(M)
    scale_anchor_idx = 0
    n_pad_m = M_b - M
    if M > 0:
        oi_s = obs_img.astype(np.int32)
        op_s = obs_pt.astype(np.int32)
        w_s = (
            np.ones(M, dtype=np.float64)
            if observation_weights is None
            else np.asarray(observation_weights, dtype=np.float64)
        )
        if M > 1 and not bool(
            np.all((op_s[:-1] < op_s[1:]) | ((op_s[:-1] == op_s[1:]) & (oi_s[:-1] <= oi_s[1:])))
        ):
            perm = np.lexsort((oi_s, op_s))
            oi_s = oi_s[perm]
            op_s = op_s[perm]
            d_obs_np = d_obs_np[perm]
            w_s = w_s[perm]
        # Anchor the free 1-DoF scale gauge on an observation from the longest, highest-weight track
        if P > 0:
            trk_counts = np.bincount(op_s, minlength=P)
            trk_weights = np.bincount(op_s, weights=w_s, minlength=P)
            best_pt = int(np.argmax(trk_counts.astype(np.float64) * 1e6 + trk_weights))
            scale_anchor_idx = int(np.searchsorted(op_s, best_pt, side="left"))
        obs_img_pad = np.concatenate([oi_s, dummy_spread(n_pad_m, num_nodes, N_b)])
        obs_pt_pad = np.concatenate([op_s, dummy_spread(n_pad_m, P, P_b, sorted_order=True)])
    else:
        obs_img_pad = dummy_spread(M_b, num_nodes, N_b)
        obs_pt_pad = dummy_spread(M_b, P, P_b, sorted_order=True)
        w_s = np.zeros(0, dtype=np.float64)
    d_obs_pad = np.zeros((M_b, 3), dtype=np.float64)
    d_obs_pad[:, 2] = 1.0
    if M > 0:
        d_obs_pad[:M] = d_obs_np
    w_obs_pad = np.zeros(M_b, dtype=np.float64)
    obs_mask_pad = np.zeros(M_b, dtype=np.float64)
    if M > 0:
        w_obs_pad[:M] = w_s
        obs_mask_pad[:M] = 1.0

    n_pad_e = E_b - E
    e_dummy = dummy_spread(n_pad_e, num_nodes, N_b)
    ei_pad = np.concatenate([edge_i.astype(np.int32), e_dummy]) if E > 0 else e_dummy
    ej_pad = np.concatenate([edge_j.astype(np.int32), e_dummy]) if E > 0 else e_dummy
    d_edge_pad = np.zeros((E_b, 3), dtype=np.float64)
    d_edge_pad[:, 0] = 1.0
    if E > 0:
        d_edge_pad[:E] = d_edge_np
    w_edge_pad = np.zeros(E_b, dtype=np.float64)
    edge_mask_pad = np.zeros(E_b, dtype=np.float64)
    if E > 0:
        w_edge_pad[:E] = w_edge_np
        edge_mask_pad[:E] = 1.0

    prior_pos_pad = np.zeros((N_b, 3), dtype=np.float64)
    prior_w_pad = np.zeros((N_b, 3), dtype=np.float64)
    prior_pos_pad[:num_nodes] = prior_pos_np
    prior_w_pad[:num_nodes] = prior_w_np

    optimize_scales_eff = (bata_iters == 0) if optimize_scales is None else bool(optimize_scales)
    run_bata_exec = (bata_iters > 0) or (not optimize_scales_eff)
    if (C_init is None) != (X_init is None):
        raise ValueError("Camera and point initial positions must be supplied together")
    use_warm = C_init is not None
    if optimize_scales_eff and (not run_bata_exec) and C_init is None:
        rng = np.random.default_rng(random_seed if random_seed >= 0 else None)
        C_init = rng.uniform(-1.0, 1.0, (num_nodes, 3))
        if num_priors == 0 and num_nodes > 0:
            C_init[0] = 0.0
        X_init = rng.uniform(-1.0, 1.0, (P, 3))
    C_warm_pad = np.zeros((N_b, 3), dtype=np.float64)
    X_warm_pad = np.zeros((P_b, 3), dtype=np.float64)
    if C_init is not None:
        C_warm_pad[:num_nodes] = np.asarray(C_init, dtype=np.float64)
        X_warm_pad[:P] = np.asarray(X_init, dtype=np.float64)

    node_active = np.zeros(N_b, dtype=np.float64)
    if num_priors >= 1:
        node_active[:num_nodes] = 1.0
    else:
        node_active[1:num_nodes] = 1.0

    pt_active = np.zeros(P_b, dtype=np.float64)
    if P > 0:
        pt_active[:P] = 1.0

    use_mixed = is_gpu_backend() if mixed_precision is None else bool(mixed_precision)

    # Use exact FP64 Cholesky up to 512 cameras; prefer O(nnz) sparse track-pair Schur
    # over dense chunked W @ W^T whenever W_T would exceed 32 MB, falling back to chunked
    # only if pair count exceeds the cap, and matrix-free Schur-Jacobi PCG above 512 cameras.
    schur_bytes = 4 if use_mixed else 8
    w_t_bytes = P_b * (3 * N_b) * 3 * schur_bytes
    use_pcg_exec = (N_b > 512) if use_pcg is None else bool(use_pcg)
    want_sparse = (
        (not use_pcg_exec)
        and (M > 0)
        and (
            bool(use_sparse_schur)
            if use_sparse_schur is not None
            else (w_t_bytes > 32 * 1024 * 1024 and P_b >= 2048)
        )
    )
    use_sparse_exec = False
    pair_m1_np: Optional[np.ndarray] = None
    pair_m2_np: Optional[np.ndarray] = None
    n_pairs_real = 0
    if want_sparse:
        from pallax.solvers.bundle_adjustment import _build_sparse_schur_pairs

        sp_pairs = _build_sparse_schur_pairs(op_s, oi_s, num_nodes)
        if sp_pairs is not None:
            pm1_np, pm2_np = sp_pairs
            n_pairs_real = int(pm1_np.shape[0])
            P_pairs_b = bucket_size(max(n_pairs_real, 1), min_bucket=16384)
            pair_m1_np = pad_array(pm1_np.astype(np.int32, copy=False), P_pairs_b, fill_value=0)
            pair_m2_np = pad_array(pm2_np.astype(np.int32, copy=False), P_pairs_b, fill_value=0)
            use_sparse_exec = True

    use_chunked_exec = (
        (not use_pcg_exec)
        and (not use_sparse_exec)
        and (w_t_bytes > 64 * 1024 * 1024)
        and (P_b >= 4096)
    )
    run_lm = lm_iters > 0

    host_payload = (
        np.asarray(obs_img_pad, dtype=np.int32),
        np.asarray(obs_pt_pad, dtype=np.int32),
        np.asarray(d_obs_pad, dtype=np.float64),
        np.asarray(w_obs_pad, dtype=np.float64),
        np.asarray(obs_mask_pad, dtype=np.float64),
        np.asarray(ei_pad, dtype=np.int32),
        np.asarray(ej_pad, dtype=np.int32),
        np.asarray(d_edge_pad, dtype=np.float64),
        np.asarray(w_edge_pad, dtype=np.float64),
        np.asarray(edge_mask_pad, dtype=np.float64),
        np.asarray(prior_pos_pad, dtype=np.float64),
        np.asarray(prior_w_pad, dtype=np.float64),
        np.asarray(C_warm_pad, dtype=np.float64),
        np.asarray(X_warm_pad, dtype=np.float64),
        np.asarray(node_active, dtype=np.float64),
        np.asarray(pt_active, dtype=np.float64),
        pair_m1_np,
        pair_m2_np,
    )
    with x64_context(True):
        (
            obs_img_j,
            obs_pt_j,
            d_obs_j,
            w_obs_j,
            obs_mask_j,
            ei_j,
            ej_j,
            d_edge_j,
            w_edge_j,
            edge_mask_j,
            prior_pos_j,
            prior_w_j,
            C_warm_j,
            X_warm_j,
            node_active_j,
            pt_active_j,
            pair_m1_jax,
            pair_m2_jax,
        ) = jax.device_put(host_payload)
        C_out, X_out = _solve_global_positioning_joint_donate_jit(
            obs_img_j,
            obs_pt_j,
            d_obs_j,
            w_obs_j,
            obs_mask_j,
            ei_j,
            ej_j,
            d_edge_j,
            w_edge_j,
            edge_mask_j,
            prior_pos_j,
            prior_w_j,
            np.bool_(has_scale_prior),
            C_warm_j,
            X_warm_j,
            np.bool_(use_warm),
            node_active_j,
            pt_active_j,
            np.float64(bata_huber_scale * bata_huber_scale),
            np.float64((loss_function_scale if optimize_scales_eff else cauchy_scale) ** 2),
            np.int32(bata_iters),
            np.int32(lm_iters),
            np.int32(scale_anchor_idx),
            optimize_scales=optimize_scales_eff,
            run_lm=np.bool_(run_lm),
            mixed_precision=use_mixed,
            use_pcg=use_pcg_exec,
            use_chunked_schur=use_chunked_exec,
            pair_m1=pair_m1_jax,
            pair_m2=pair_m2_jax,
            n_pairs_real=np.int32(n_pairs_real),
            use_sparse_schur=use_sparse_exec,
            run_bata=run_bata_exec,
            n_pts_real=np.int32(P),
        )
        C_h, X_h = jax.device_get((C_out, X_out))
    return (
        np.asarray(C_h, dtype=np.float64)[:num_nodes],
        np.asarray(X_h, dtype=np.float64)[:P],
    )

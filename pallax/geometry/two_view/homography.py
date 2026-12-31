"""FP64 Hartley-normalized DLT homography estimation, refinement, and Malis-Vargas decomposition."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size
from pallax.kernels.compilation import pallax_jit

def _hartley_normalize_2d_np(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for (N, 2) FP64 points."""
    mu = np.mean(pts, axis=0)
    centered = pts - mu[None, :]
    mean_dist = float(np.mean(np.linalg.norm(centered, axis=-1)))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array(
        [[scale, 0.0, -scale * mu[0]], [0.0, scale, -scale * mu[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    pts_n = centered * scale
    return pts_n, T


def _homography_dlt_np(pts1: np.ndarray, pts2: np.ndarray) -> Optional[np.ndarray]:
    """Compute Hartley-normalized DLT homography mapping ``pts1 -> pts2``."""
    if pts1.shape[0] < 4:
        return None
    p1_n, T1 = _hartley_normalize_2d_np(pts1)
    p2_n, T2 = _hartley_normalize_2d_np(pts2)
    x1, y1 = p1_n[:, 0], p1_n[:, 1]
    x2, y2 = p2_n[:, 0], p2_n[:, 1]
    n = pts1.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    A[0::2, 0] = -x1
    A[0::2, 1] = -y1
    A[0::2, 2] = -1.0
    A[0::2, 6] = x2 * x1
    A[0::2, 7] = x2 * y1
    A[0::2, 8] = x2
    A[1::2, 3] = -x1
    A[1::2, 4] = -y1
    A[1::2, 5] = -1.0
    A[1::2, 6] = y2 * x1
    A[1::2, 7] = y2 * y1
    A[1::2, 8] = y2
    try:
        _, _, vt = np.linalg.svd(A, full_matrices=False)
        H_n = vt[-1].reshape(3, 3)
        H = np.linalg.inv(T2) @ H_n @ T1
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-12:
        return None
    return H / max(float(np.linalg.norm(H)), 1e-12)


def _symmetric_transfer_errors_np(
    H: np.ndarray, pts1: np.ndarray, pts2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(res_xy4, sym_err)`` for ``H: pts1 -> pts2`` in FP64."""
    n = pts1.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    p1_h = np.hstack([pts1, ones])
    p2_h = np.hstack([pts2, ones])
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        big = np.full(n, 1e6, dtype=np.float64)
        return np.full((n, 4), 1e6, dtype=np.float64), big

    q2 = (H @ p1_h.T).T
    q1 = (H_inv @ p2_h.T).T
    z2 = q2[:, 2:3]
    z1 = q1[:, 2:3]
    valid = (np.abs(z2[:, 0]) > 1e-9) & (np.abs(z1[:, 0]) > 1e-9)
    z2_s = np.where(np.abs(z2) > 1e-9, z2, 1.0)
    z1_s = np.where(np.abs(z1) > 1e-9, z1, 1.0)
    e_fwd = q2[:, :2] / z2_s - pts2
    e_bwd = q1[:, :2] / z1_s - pts1
    e_fwd = np.where(valid[:, None], e_fwd, 1e4)
    e_bwd = np.where(valid[:, None], e_bwd, 1e4)
    res4 = np.hstack([e_fwd, e_bwd])
    sym = np.sqrt(0.5 * np.sum(res4 * res4, axis=-1))
    sym = np.where(np.isfinite(sym), sym, 1e6)
    return res4, sym


def refine_homography_fp64(
    H_init: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    max_err_px: float = 4.0,
) -> np.ndarray:
    """FP64 DLT + robust 8-DoF symmetric-transfer polish of a homography matrix."""
    H0 = np.asarray(H_init, dtype=np.float64)
    p1 = np.asarray(pts1, dtype=np.float64)
    p2 = np.asarray(pts2, dtype=np.float64)
    if (
        p1.shape[0] < 6
        or H0.shape != (3, 3)
        or not np.all(np.isfinite(H0))
        or abs(float(np.linalg.det(H0))) < 1e-12
    ):
        return H0
    H0 = H0 / max(float(np.linalg.norm(H0)), 1e-12)
    _, sym0 = _symmetric_transfer_errors_np(H0, p1, p2)
    in_mask = sym0 <= float(max_err_px)
    if int(np.sum(in_mask)) < 6:
        return H0
    p1_in = p1[in_mask]
    p2_in = p2[in_mask]

    best_H = H0
    best_cost = float(np.sum(np.minimum(sym0[in_mask], max_err_px) ** 2))
    H_dlt = _homography_dlt_np(p1_in, p2_in)
    if H_dlt is not None:
        _, sym_d = _symmetric_transfer_errors_np(H_dlt, p1_in, p2_in)
        cost_d = float(np.sum(np.minimum(sym_d, max_err_px) ** 2))
        if cost_d < best_cost:
            best_H = H_dlt
            best_cost = cost_d

    _, sym_base = _symmetric_transfer_errors_np(best_H, p1_in, p2_in)
    med_base = float(np.median(sym_base))

    # Fix largest-magnitude entry to 1.0 to avoid H[2,2] == 0 degeneracy
    flat = best_H.reshape(-1)
    idx_max = int(np.argmax(np.abs(flat)))
    flat = flat / flat[idx_max]
    free_idx = np.array([k for k in range(9) if k != idx_max], dtype=np.int32)
    x0 = flat[free_idx].copy()

    def _unpack(x: np.ndarray) -> np.ndarray:
        h = np.ones(9, dtype=np.float64)
        h[free_idx] = x
        return h.reshape(3, 3)

    p1_opt = p1_in
    p2_opt = p2_in
    if p1_in.shape[0] > 256:
        step = max(1, p1_in.shape[0] // 256)
        p1_opt = p1_in[::step][:256]
        p2_opt = p2_in[::step][:256]

    # Exact analytical-Jacobian 8-DoF FP64 Soft-L1 Levenberg-Marquardt (BLAS @)
    n_opt = p1_opt.shape[0]
    ones_o = np.ones((n_opt, 1), dtype=np.float64)
    p1_ho = np.hstack([p1_opt, ones_o])
    p2_ho = np.hstack([p2_opt, ones_o])
    f_scale_sq = 1.5 * 1.5

    def _eval_res_cost(H_mat: np.ndarray):
        try:
            G_m = np.linalg.inv(H_mat)
        except np.linalg.LinAlgError:
            big = np.full((n_opt, 4), 1e4, dtype=np.float64)
            return big, big * big, 1e18
        q2_m = p1_ho @ H_mat.T
        q1_m = p2_ho @ G_m.T
        z2_m = q2_m[:, 2]
        z1_m = q1_m[:, 2]
        val_m = (np.abs(z2_m) > 1e-9) & (np.abs(z1_m) > 1e-9)
        iz2 = np.where(val_m, 1.0 / np.where(val_m, z2_m, 1.0), 0.0)
        iz1 = np.where(val_m, 1.0 / np.where(val_m, z1_m, 1.0), 0.0)
        res4 = np.empty((n_opt, 4), dtype=np.float64)
        res4[:, 0] = np.where(val_m, q2_m[:, 0] * iz2 - p2_opt[:, 0], 1e4)
        res4[:, 1] = np.where(val_m, q2_m[:, 1] * iz2 - p2_opt[:, 1], 1e4)
        res4[:, 2] = np.where(val_m, q1_m[:, 0] * iz1 - p1_opt[:, 0], 1e4)
        res4[:, 3] = np.where(val_m, q1_m[:, 1] * iz1 - p1_opt[:, 1], 1e4)
        r2 = res4 * res4
        cost = float(np.sum(2.0 * f_scale_sq * (np.sqrt(1.0 + r2 / f_scale_sq) - 1.0)))
        return res4, r2, cost

    x_cur = x0.copy()
    H_cur = _unpack(x_cur)
    res_cur, r2_cur, cost_cur = _eval_res_cost(H_cur)
    lam = 1e-3
    J_full = np.zeros((n_opt, 4, 9), dtype=np.float64)
    for _it in range(15):
        try:
            G = np.linalg.inv(H_cur)
        except np.linalg.LinAlgError:
            break
        q2 = p1_ho @ H_cur.T
        q1 = p2_ho @ G.T
        z2 = q2[:, 2]
        z1 = q1[:, 2]
        valid = (np.abs(z2) > 1e-9) & (np.abs(z1) > 1e-9)
        if not np.any(valid):
            break
        inv_z2 = np.where(valid, 1.0 / np.where(valid, z2, 1.0), 0.0)
        inv_z1 = np.where(valid, 1.0 / np.where(valid, z1, 1.0), 0.0)
        x2h = q2[:, 0] * inv_z2
        y2h = q2[:, 1] * inv_z2
        x1h = q1[:, 0] * inv_z1
        y1h = q1[:, 1] * inv_z1

        J_full.fill(0.0)
        p1_z2 = p1_ho * inv_z2[:, None]
        J_full[:, 0, 0:3] = p1_z2
        J_full[:, 0, 6:9] = -x2h[:, None] * p1_z2
        J_full[:, 1, 3:6] = p1_z2
        J_full[:, 1, 6:9] = -y2h[:, None] * p1_z2

        ax = (-G[0, :][None, :] + x1h[:, None] * G[2, :][None, :]) * inv_z1[:, None]
        ay = (-G[1, :][None, :] + y1h[:, None] * G[2, :][None, :]) * inv_z1[:, None]
        J_full[:, 2, :] = (ax[:, :, None] * q1[:, None, :]).reshape(n_opt, 9)
        J_full[:, 3, :] = (ay[:, :, None] * q1[:, None, :]).reshape(n_opt, 9)

        J_free = J_full[:, :, free_idx]  # (n_opt, 4, 8)
        w_irls = np.where(valid[:, None], 1.0 / np.sqrt(1.0 + r2_cur / f_scale_sq), 0.0)
        J_2d = J_free.reshape(-1, 8)
        wJ_2d = (J_free * w_irls[:, :, None]).reshape(-1, 8)
        JTJ = wJ_2d.T @ J_2d
        JTr = wJ_2d.T @ res_cur.reshape(-1)

        accepted = False
        diag_h = np.maximum(np.diag(JTJ), 1e-9)
        for _tr in range(4):
            A_lm = JTJ + np.diag(lam * diag_h)
            try:
                dx = -np.linalg.solve(A_lm, JTr)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e8)
                continue
            if not np.all(np.isfinite(dx)):
                lam = min(lam * 10.0, 1e8)
                continue
            x_try = x_cur + dx
            H_try = _unpack(x_try)
            if abs(float(np.linalg.det(H_try))) <= 1e-12:
                lam = min(lam * 10.0, 1e8)
                continue
            res_try, r2_try, cost_try = _eval_res_cost(H_try)
            if cost_try < cost_cur:
                x_cur, H_cur, res_cur, r2_cur, cost_cur = x_try, H_try, res_try, r2_try, cost_try
                lam = max(lam * 0.3, 1e-7)
                accepted = True
                if float(np.linalg.norm(dx)) < 1e-9:
                    break
                break
            lam = min(lam * 5.0, 1e8)
        if not accepted or float(np.linalg.norm(dx)) < 1e-9:
            break

    if np.all(np.isfinite(H_cur)) and abs(float(np.linalg.det(H_cur))) > 1e-12:
        H_pol = H_cur / max(float(np.linalg.norm(H_cur)), 1e-12)
        _, sym_pol = _symmetric_transfer_errors_np(H_pol, p1_in, p2_in)
        if float(np.median(sym_pol)) <= med_base + 1e-9:
            return H_pol
    return best_H


def _refine_one_homography_jax(
    H_init: jnp.ndarray,
    p1: jnp.ndarray,
    p2: jnp.ndarray,
    vm: jnp.ndarray,
    max_err_px: jnp.ndarray,
) -> jnp.ndarray:
    """Exact FP64 Hartley DLT + analytical 8-DoF Soft-L1 Homography LM for one pair."""
    from pallax.geometry.se3 import normalize_points_2d, safe_norm, safe_normalize, solve_spd_small
    from pallax.types import HomographyLMState, HomographyTrialState

    dtype = H_init.dtype
    N = p1.shape[0]
    vm_f = vm.astype(dtype)
    H0 = safe_normalize(H_init, axis=(-2, -1), eps=1e-12)
    ones = jnp.ones((N, 1), dtype=dtype)
    p1_h = jnp.concatenate([p1, ones], axis=-1)
    p2_h = jnp.concatenate([p2, ones], axis=-1)
    f_scale_sq = jnp.asarray(2.25, dtype=dtype)
    eye3 = jnp.eye(3, dtype=dtype)
    eye9 = jnp.eye(9, dtype=dtype)

    def _eval_h(H_mat):
        det_h = jnp.linalg.det(H_mat)
        ok_h = jnp.all(jnp.isfinite(H_mat)) & (jnp.abs(det_h) > 1e-12)
        H_safe = jnp.where(ok_h, H_mat, eye3)
        G_m = jnp.linalg.inv(H_safe)
        q2 = p1_h @ H_safe.T
        q1 = p2_h @ G_m.T
        z2 = q2[:, 2]
        z1 = q1[:, 2]
        in_m = vm_f > 0.5
        val = (jnp.abs(z2) > 1e-9) & (jnp.abs(z1) > 1e-9) & in_m
        iz2 = jnp.where(val, 1.0 / jnp.where(val, z2, 1.0), 0.0)
        iz1 = jnp.where(val, 1.0 / jnp.where(val, z1, 1.0), 0.0)
        pen = jnp.where(in_m, jnp.asarray(1e4, dtype=dtype), jnp.asarray(0.0, dtype=dtype))
        r0 = jnp.where(val, q2[:, 0] * iz2 - p2[:, 0], pen)
        r1 = jnp.where(val, q2[:, 1] * iz2 - p2[:, 1], pen)
        r2 = jnp.where(val, q1[:, 0] * iz1 - p1[:, 0], pen)
        r3 = jnp.where(val, q1[:, 1] * iz1 - p1[:, 1], pen)
        res4 = jnp.stack([r0, r1, r2, r3], axis=-1)
        sq4 = res4 * res4
        soft_cost = jnp.sum(
            jnp.where(
                in_m[:, None],
                2.0 * f_scale_sq * (jnp.sqrt(1.0 + sq4 / f_scale_sq) - 1.0),
                jnp.asarray(0.0, dtype=dtype),
            )
        )
        sym_sq = 0.5 * jnp.sum(sq4, axis=-1)
        max_err_sq = max_err_px * max_err_px
        clipped_sym = jnp.where(jnp.isfinite(sym_sq) & (sym_sq < max_err_sq), sym_sq, max_err_sq)
        trunc_cost = jnp.sum(jnp.where(in_m, clipped_sym, jnp.asarray(0.0, dtype=dtype)))
        soft_cost = jnp.where(ok_h & jnp.isfinite(soft_cost), soft_cost, jnp.asarray(1e18, dtype=dtype))
        trunc_cost = jnp.where(ok_h & jnp.isfinite(trunc_cost), trunc_cost, jnp.asarray(1e18, dtype=dtype))
        return res4, sq4, soft_cost, trunc_cost

    # Hartley-normalized DLT via 9x9 eigh(A^T A)
    n1_raw, T1 = normalize_points_2d(p1, weights=vm_f)
    n2_raw, T2 = normalize_points_2d(p2, weights=vm_f)
    x1n, y1n = n1_raw[:, 0] * vm_f, n1_raw[:, 1] * vm_f
    x2n, y2n = n2_raw[:, 0] * vm_f, n2_raw[:, 1] * vm_f
    z0 = jnp.zeros((N,), dtype=dtype)
    m1 = -vm_f
    row0 = jnp.stack([-x1n, -y1n, m1, z0, z0, z0, x2n * x1n, x2n * y1n, x2n * vm_f], axis=-1)
    row1 = jnp.stack([z0, z0, z0, -x1n, -y1n, m1, y2n * x1n, y2n * y1n, y2n * vm_f], axis=-1)
    ATA = row0.T @ row0 + row1.T @ row1
    ATA = 0.5 * (ATA + ATA.T)
    ata_ok = jnp.all(jnp.isfinite(ATA))
    _, vecs = jnp.linalg.eigh(jnp.where(ata_ok, ATA, eye9))
    H_n = vecs[:, 0].reshape(3, 3)
    s2 = T2[0, 0]
    inv_s2 = jnp.asarray(1.0, dtype=dtype) / jnp.where(jnp.abs(s2) > 1e-12, s2, jnp.asarray(1.0, dtype=dtype))
    z_s = jnp.zeros_like(inv_s2)
    o_s = jnp.ones_like(inv_s2)
    T2_inv = jnp.array(
        [[inv_s2, z_s, -T2[0, 2] * inv_s2], [z_s, inv_s2, -T2[1, 2] * inv_s2], [z_s, z_s, o_s]],
        dtype=dtype,
    )
    H_dlt = safe_normalize(T2_inv @ H_n @ T1, axis=(-2, -1), eps=1e-12)

    _, _, _, tc0 = _eval_h(H0)
    _, _, _, tc_dlt = _eval_h(H_dlt)
    dlt_ok = (
        ata_ok
        & jnp.all(jnp.isfinite(H_dlt))
        & (jnp.abs(jnp.linalg.det(H_dlt)) > 1e-12)
        & (tc_dlt < tc0)
    )
    best_H = jnp.where(dlt_ok, H_dlt, H0)

    # Fix largest-magnitude entry to 1.0 (exact 8-DoF parameterization in 9x9 masked form)
    flat_b = best_H.reshape(9)
    idx_max = jnp.argmax(jnp.abs(flat_b))
    denom_fix = jnp.where(jnp.abs(flat_b[idx_max]) > 1e-12, flat_b[idx_max], jnp.asarray(1.0, dtype=dtype))
    H_start = best_H / denom_fix
    active_9 = (jnp.arange(9, dtype=jnp.int32) != idx_max).astype(dtype)
    act_outer = active_9[:, None] * active_9[None, :]
    inact_diag = jnp.diag(1.0 - active_9)

    res0, sq0, cost0, _ = _eval_h(H_start)

    def _lm_iter(_it, state: HomographyLMState) -> HomographyLMState:
        def _do_step(st: HomographyLMState) -> HomographyLMState:
            det_c = jnp.linalg.det(st.H)
            ok_c = jnp.isfinite(det_c) & (jnp.abs(det_c) > 1e-12)
            G = jnp.linalg.inv(jnp.where(ok_c, st.H, eye3))
            q2 = p1_h @ st.H.T
            q1 = p2_h @ G.T
            z2 = q2[:, 2]
            z1 = q1[:, 2]
            valid = (jnp.abs(z2) > 1e-9) & (jnp.abs(z1) > 1e-9) & (vm_f > 0.5) & ok_c
            iz2 = jnp.where(valid, 1.0 / jnp.where(valid, z2, 1.0), 0.0)
            iz1 = jnp.where(valid, 1.0 / jnp.where(valid, z1, 1.0), 0.0)
            x2h = q2[:, 0] * iz2
            y2h = q2[:, 1] * iz2
            x1h = q1[:, 0] * iz1
            y1h = q1[:, 1] * iz1

            p1_z2 = p1_h * iz2[:, None]
            z3 = jnp.zeros((N, 3), dtype=dtype)
            j0 = jnp.concatenate([p1_z2, z3, -x2h[:, None] * p1_z2], axis=-1)
            j1 = jnp.concatenate([z3, p1_z2, -y2h[:, None] * p1_z2], axis=-1)
            ax = (-G[0, :][None, :] + x1h[:, None] * G[2, :][None, :]) * iz1[:, None]
            ay = (-G[1, :][None, :] + y1h[:, None] * G[2, :][None, :]) * iz1[:, None]
            j2 = (ax[:, :, None] * q1[:, None, :]).reshape(N, 9)
            j3 = (ay[:, :, None] * q1[:, None, :]).reshape(N, 9)
            J_full = jnp.stack([j0, j1, j2, j3], axis=1)  # (N, 4, 9)
            J_full = jnp.clip(jnp.where(jnp.isfinite(J_full), J_full, jnp.asarray(0.0, dtype=dtype)), -1e6, 1e6)

            w_irls = jnp.where(valid[:, None], 1.0 / jnp.sqrt(1.0 + st.sq / f_scale_sq), 0.0)
            wJ = J_full * w_irls[:, :, None]
            JTJ = jnp.einsum("nki,nkj->ij", wJ, J_full)
            JTr = jnp.einsum("nki,nk->i", wJ, jnp.clip(jnp.where(jnp.isfinite(st.res), st.res, 0.0), -1e6, 1e6))
            h_fin = jnp.all(jnp.isfinite(JTJ)) & jnp.all(jnp.isfinite(JTr))
            JTJ_s = jnp.where(h_fin, JTJ, eye9)
            JTr_s = jnp.where(h_fin, JTr, jnp.zeros((9,), dtype=dtype))
            diag_h = jnp.maximum(jnp.diag(JTJ_s), jnp.asarray(1e-9, dtype=dtype))

            def _try_body(_tr, tst: HomographyTrialState) -> HomographyTrialState:
                def _eval_try(inner: HomographyTrialState) -> HomographyTrialState:
                    A_lm = JTJ_s * act_outer + jnp.diag(inner.lam * diag_h * active_9) + inact_diag + 1e-12 * eye9
                    dx = -solve_spd_small(A_lm, JTr_s * active_9) * active_9
                    H_cand = inner.H + dx.reshape(3, 3)
                    r_cand, s_cand, c_cand, _ = _eval_h(H_cand)
                    ok_step = (
                        h_fin
                        & jnp.all(jnp.isfinite(dx))
                        & (c_cand < inner.cost)
                        & (jnp.abs(jnp.linalg.det(H_cand)) > 1e-12)
                    )
                    small = ok_step & (safe_norm(dx, axis=-1) < 1e-9)
                    return HomographyTrialState(
                        H=jnp.where(ok_step, H_cand, inner.H),
                        res=jnp.where(ok_step, r_cand, inner.res),
                        sq=jnp.where(ok_step, s_cand, inner.sq),
                        cost=jnp.where(ok_step, c_cand, inner.cost),
                        lam=jnp.where(
                            ok_step, jnp.maximum(inner.lam * 0.3, 1e-7), jnp.minimum(inner.lam * 5.0, 1e8)
                        ),
                        accepted=ok_step,
                        step_small=small,
                    )

                return jax.lax.cond(tst.accepted, lambda x: x, _eval_try, tst)

            fin_t = jax.lax.fori_loop(
                0,
                4,
                _try_body,
                HomographyTrialState(
                    H=st.H,
                    res=st.res,
                    sq=st.sq,
                    cost=st.cost,
                    lam=st.lam,
                    accepted=jnp.bool_(False),
                    step_small=jnp.bool_(False),
                ),
            )
            return HomographyLMState(
                H=fin_t.H,
                res=fin_t.res,
                sq=fin_t.sq,
                cost=fin_t.cost,
                lam=fin_t.lam,
                done=(~fin_t.accepted) | fin_t.step_small,
            )

        return jax.lax.cond(state.done, lambda x: x, _do_step, state)

    fin_lm = jax.lax.fori_loop(
        0,
        15,
        _lm_iter,
        HomographyLMState(
            H=H_start,
            res=res0,
            sq=sq0,
            cost=cost0,
            lam=jnp.asarray(1e-3, dtype=dtype),
            done=jnp.bool_(False),
        ),
    )
    ok_fin = (
        jnp.all(jnp.isfinite(fin_lm.H))
        & (jnp.abs(jnp.linalg.det(fin_lm.H)) > 1e-12)
        & (fin_lm.cost <= cost0 + 1e-9)
    )
    H_pol = safe_normalize(fin_lm.H, axis=(-2, -1), eps=1e-12)
    return jnp.where(ok_fin, H_pol, best_H)


@pallax_jit
def _batch_refine_homography_lm_gpu(
    H_inits: jnp.ndarray,
    p1_b: jnp.ndarray,
    p2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    max_err_px: jnp.ndarray,
) -> jnp.ndarray:
    """Bucketed ``jax.vmap`` FP64 Hartley DLT + 8-DoF analytical Soft-L1 Homography LM."""
    return jax.vmap(
        lambda H0, p1, p2, vm: _refine_one_homography_jax(H0, p1, p2, vm, max_err_px)
    )(H_inits, p1_b, p2_b, vm_b)


def batch_refine_homography_gpu(
    H_inits: Sequence[np.ndarray],
    px1_list: Sequence[np.ndarray],
    px2_list: Sequence[np.ndarray],
    max_err_px: float = 4.0,
) -> List[np.ndarray]:
    """Refine a batch of planar/panoramic homographies on GPU in ONE ``jax.vmap`` call."""
    K = len(H_inits)
    if K == 0:
        return []
    # Small CPU batches skip JIT overhead and use fast BLAS CPU refinement directly
    on_gpu = False
    try:
        on_gpu = jax.devices()[0].platform == "gpu"
    except Exception:
        on_gpu = False
    if K <= 4 or (K < 8 and not on_gpu):
        return [
            refine_homography_fp64(H0, p1, p2, max_err_px=max_err_px)
            for H0, p1, p2 in zip(H_inits, px1_list, px2_list)
        ]

    N_opt = 256
    out: List[np.ndarray] = [np.asarray(H, dtype=np.float64) for H in H_inits]
    active_idx: List[int] = []
    H_act: List[np.ndarray] = []
    p1_act: List[np.ndarray] = []
    p2_act: List[np.ndarray] = []
    vm_act: List[np.ndarray] = []

    for k in range(K):
        H0 = np.asarray(H_inits[k], dtype=np.float64)
        p1 = np.asarray(px1_list[k], dtype=np.float64)
        p2 = np.asarray(px2_list[k], dtype=np.float64)
        if (
            p1.shape[0] < 6
            or H0.shape != (3, 3)
            or not np.all(np.isfinite(H0))
            or abs(float(np.linalg.det(H0))) < 1e-12
        ):
            continue
        H0n = H0 / max(float(np.linalg.norm(H0)), 1e-12)
        _, sym0 = _symmetric_transfer_errors_np(H0n, p1, p2)
        in_mask = sym0 <= float(max_err_px)
        n_in = int(np.sum(in_mask))
        if n_in < 6:
            continue
        p1_in = p1[in_mask]
        p2_in = p2[in_mask]
        if n_in > N_opt:
            step = max(1, n_in // N_opt)
            p1_in = p1_in[::step][:N_opt]
            p2_in = p2_in[::step][:N_opt]
        m = p1_in.shape[0]
        p1_pad = np.zeros((N_opt, 2), dtype=np.float64)
        p2_pad = np.zeros((N_opt, 2), dtype=np.float64)
        vm_pad = np.zeros((N_opt,), dtype=bool)
        p1_pad[:m] = p1_in
        p2_pad[:m] = p2_in
        vm_pad[:m] = True
        active_idx.append(k)
        H_act.append(H0n)
        p1_act.append(p1_pad)
        p2_act.append(p2_pad)
        vm_act.append(vm_pad)

    n_act = len(active_idx)
    if n_act == 0:
        return out

    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    max_chunk = 512
    for start in range(0, n_act, max_chunk):
        end = min(start + max_chunk, n_act)
        k_sub = end - start
        P_b = max_chunk if k_sub == max_chunk else bucket_size(k_sub, min_bucket=16)
        H_arr = np.broadcast_to(np.eye(3, dtype=np.float64), (P_b, 3, 3)).copy()
        p1_arr = np.zeros((P_b, N_opt, 2), dtype=np.float64)
        p2_arr = np.zeros((P_b, N_opt, 2), dtype=np.float64)
        vm_arr = np.zeros((P_b, N_opt), dtype=bool)
        H_arr[:k_sub] = np.stack(H_act[start:end], axis=0)
        p1_arr[:k_sub] = np.stack(p1_act[start:end], axis=0)
        p2_arr[:k_sub] = np.stack(p2_act[start:end], axis=0)
        vm_arr[:k_sub] = np.stack(vm_act[start:end], axis=0)
        if k_sub < P_b:
            H_arr[k_sub:] = H_arr[k_sub - 1]
            p1_arr[k_sub:] = p1_arr[k_sub - 1]
            p2_arr[k_sub:] = p2_arr[k_sub - 1]
            vm_arr[k_sub:] = vm_arr[k_sub - 1]
        H_res = np.asarray(
            _batch_refine_homography_lm_gpu(
                jnp.asarray(H_arr, dtype=dtype),
                jnp.asarray(p1_arr, dtype=dtype),
                jnp.asarray(p2_arr, dtype=dtype),
                jnp.asarray(vm_arr, dtype=bool),
                jnp.asarray(float(max_err_px), dtype=dtype),
            ),
            dtype=np.float64,
        )[:k_sub]
        for loc in range(k_sub):
            out[active_idx[start + loc]] = H_res[loc]
    return out


def decompose_homography_matrix(
    H: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    uv1: Optional[np.ndarray] = None,
    uv2: Optional[np.ndarray] = None,
    is_panoramic: bool = False,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact Malis-Vargas (2007) / Faugeras SVD decomposition of ``H: x1 -> x2``.

    Returns up to 2 cheirality-consistent ``(R, t_unit, normal)`` tuples in SO(3) x S^2 x S^2
    (or 1 pure-rotation tuple ``(R, 0, [0, 0, 1])`` when panoramic or ``d1 - d3 < 1e-5``).
    Returns ``[]`` if ``H`` is invalid, degenerate, or inconsistent with ``(uv1, uv2)``.
    """
    H_f = np.asarray(H, dtype=np.float64)
    K1_f = np.asarray(K1, dtype=np.float64)
    K2_f = np.asarray(K2, dtype=np.float64)
    if (
        H_f.shape != (3, 3)
        or not (np.all(np.isfinite(H_f)) and np.all(np.isfinite(K1_f)) and np.all(np.isfinite(K2_f)))
    ):
        return []
    try:
        H_norm = np.linalg.inv(K2_f) @ H_f @ K1_f
    except np.linalg.LinAlgError:
        return []
    det_h = float(np.linalg.det(H_norm))
    if not math.isfinite(det_h) or abs(det_h) < 1e-12:
        return []
    if det_h < 0.0:
        H_norm = -H_norm

    u1_h: Optional[np.ndarray] = None
    if uv1 is not None and uv2 is not None and len(uv1) > 0:
        u1_a = np.asarray(uv1, dtype=np.float64)
        u2_a = np.asarray(uv2, dtype=np.float64)
        ones = np.ones((u1_a.shape[0], 1), dtype=np.float64)
        u1_h = np.hstack([u1_a, ones])
        u2_h = np.hstack([u2_a, ones])
        p2 = (H_norm @ u1_h.T).T
        dots = np.sum(u2_h * p2, axis=-1)
        med_dot = float(np.median(dots))
        if not math.isfinite(med_dot) or abs(med_dot) < 1e-12:
            return []
        # Sign consistency: H_norm maps u1 to positive depth along u2
        if med_dot < 0.0:
            H_norm = -H_norm
        if float(np.linalg.det(H_norm)) <= 0.0:
            return []
        _, sym_ray = _symmetric_transfer_errors_np(H_norm, u1_a, u2_a)
        if float(np.median(sym_ray)) > 0.05:
            return []

    try:
        U, S, Vt = np.linalg.svd(H_norm)
    except np.linalg.LinAlgError:
        return []
    if S[1] < 1e-12:
        return []
    d1 = float(S[0] / S[1])
    d3 = float(S[2] / S[1])
    # Since det(H_norm) > 0, det(U) * det(Vt) > 0; negate both if negative to enter SO(3)
    if float(np.linalg.det(U)) < 0.0:
        U = -U
        Vt = -Vt

    if (is_panoramic and (d1 - d3) < 0.05) or (d1 - d3) < 1e-5:
        R = U @ Vt
        if float(np.linalg.det(R)) < 0.0 or float(np.linalg.norm(R.T @ R - np.eye(3))) > 1e-6:
            Ur, _, Vtr = np.linalg.svd(R)
            R = Ur @ Vtr
            if float(np.linalg.det(R)) < 0.0:
                Ur[:, -1] *= -1.0
                R = Ur @ Vtr
        if not np.all(np.isfinite(R)):
            return []
        return [(R, np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64))]

    denom = max(d1 * d1 - d3 * d3, 1e-15)
    x1 = math.sqrt(max(0.0, (d1 * d1 - 1.0) / denom))
    x3 = math.sqrt(max(0.0, (1.0 - d3 * d3) / denom))
    c = (1.0 + d1 * d3) / (d1 + d3)

    candidates: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for e1, e3 in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        s = e1 * e3 * (d1 - d3) * x1 * x3
        R_p = np.array(
            [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
            dtype=np.float64,
        )
        t_p = (d1 - d3) * np.array([e1 * x1, 0.0, -e3 * x3], dtype=np.float64)
        n_p = np.array([e1 * x1, 0.0, e3 * x3], dtype=np.float64)
        R = U @ R_p @ Vt
        t = U @ t_p
        n = Vt.T @ n_p
        if (
            not (np.all(np.isfinite(R)) and np.all(np.isfinite(t)) and np.all(np.isfinite(n)))
            or float(np.linalg.det(R)) <= 0.0
        ):
            continue
        if u1_h is not None:
            if float(np.mean((u1_h @ n) > 0.0)) < 0.70:
                continue
        tn = float(np.linalg.norm(t))
        t_unit = (t / tn) if tn > 1e-12 else np.zeros(3, dtype=np.float64)
        # Deduplicate within 1e-4 rad in R and 1e-4 in t_unit
        dup = False
        for R_prev, t_prev, _ in candidates:
            tr = float(np.clip(0.5 * (np.trace(R @ R_prev.T) - 1.0), -1.0, 1.0))
            if math.acos(tr) < 1e-4 and float(np.linalg.norm(t_unit - t_prev)) < 1e-4:
                dup = True
                break
        if not dup:
            candidates.append((R, t_unit, n))
    return candidates


def _score_pose_epipolar_cheirality(
    R: np.ndarray,
    t: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    uv1: np.ndarray,
    uv2: np.ndarray,
    px1: np.ndarray,
    px2: np.ndarray,
    max_epipolar_error: float,
) -> Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Count cheirality-consistent Sampson inliers, median error, mask, and median tri angle."""
    n_pts = px1.shape[0]
    empty_mask = np.zeros(n_pts, dtype=bool)
    tn = float(np.linalg.norm(t))
    if tn < 1e-9 or n_pts == 0:
        return 0, 1e9, np.zeros((3, 3), dtype=np.float64), np.zeros((3, 3), dtype=np.float64), empty_mask, 0.0
    t_u = t / tn
    tx = np.array(
        [[0.0, -t_u[2], t_u[1]], [t_u[2], 0.0, -t_u[0]], [-t_u[1], t_u[0], 0.0]],
        dtype=np.float64,
    )
    E = tx @ R
    try:
        F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    except np.linalg.LinAlgError:
        return 0, 1e9, E, np.zeros((3, 3), dtype=np.float64), empty_mask, 0.0
    ones = np.ones((n_pts, 1), dtype=np.float64)
    p1_h = np.hstack([px1, ones])
    p2_h = np.hstack([px2, ones])
    Fx1 = (F @ p1_h.T).T
    Ftx2 = (F.T @ p2_h.T).T
    num = np.sum(p2_h * Fx1, axis=-1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-18
    samp = np.sqrt(num / den)

    # Fast linear cheirality test via midpoint-depth sign of skew rays:
    # z1 * (R r1) + t = z2 * r2  =>  z1 * (r1_rot x r2) = r2 x t,  z2 * (r1_rot x r2) = r1_rot x t
    r1 = np.hstack([uv1, ones])
    r2 = np.hstack([uv2, ones])
    r1_rot = (R @ r1.T).T
    c_vec = np.cross(r1_rot, r2)
    r2_cross_t = np.cross(r2, t_u[None, :])
    r1_cross_t = np.cross(r1_rot, t_u[None, :])
    c_sq = np.sum(c_vec * c_vec, axis=-1)
    z1 = np.sum(r2_cross_t * c_vec, axis=-1) / np.maximum(c_sq, 1e-18)
    z2 = np.sum(r1_cross_t * c_vec, axis=-1) / np.maximum(c_sq, 1e-18)
    # Parallel rays pass cheirality check via epipolar threshold only
    ok_ch = (c_sq < 1e-8) | ((z1 > 0.0) & (z2 > 0.0))
    inl = ok_ch & (samp <= float(max_epipolar_error))
    n_in = int(np.sum(inl))
    if n_in == 0:
        return 0, 1e9, E, F, inl, 0.0
    med_e = float(np.median(samp[inl]))
    r1_u = r1_rot[inl] / np.maximum(np.linalg.norm(r1_rot[inl], axis=-1, keepdims=True), 1e-12)
    r2_u = r2[inl] / np.maximum(np.linalg.norm(r2[inl], axis=-1, keepdims=True), 1e-12)
    med_tri_deg = float(np.median(np.degrees(np.arccos(np.clip(np.sum(r1_u * r2_u, axis=-1), -1.0, 1.0)))))
    return n_in, med_e, E, F, inl, med_tri_deg


def _refine_and_recover_planar_pose(
    config_type: str,
    H_init: np.ndarray,
    R_E: np.ndarray,
    t_E: np.ndarray,
    E_ref: np.ndarray,
    F_ref: np.ndarray,
    K1: np.ndarray,
    K2: np.ndarray,
    uv1_all: np.ndarray,
    uv2_all: np.ndarray,
    max_epipolar_error: float,
    max_homography_error: float,
    inlier_mask: Optional[np.ndarray] = None,
    med_tri_deg: float = 0.0,
    H_refined: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], float]:
    """Refine ``H`` in FP64 and recover exact pose on PLANAR / PANORAMIC / PLANAR_OR_PANORAMIC pairs."""
    H_out = np.asarray(H_init, dtype=np.float64)
    R_out = np.asarray(R_E, dtype=np.float64)
    t_out = np.asarray(t_E, dtype=np.float64)
    E_out = np.asarray(E_ref, dtype=np.float64)
    F_out = np.asarray(F_ref, dtype=np.float64)
    mask_out = None if inlier_mask is None else np.asarray(inlier_mask, dtype=bool)
    tri_out = float(med_tri_deg)

    if config_type not in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC") or uv1_all.shape[0] < 8:
        return H_out, R_out, t_out, E_out, F_out, mask_out, tri_out

    K1_f = np.asarray(K1, dtype=np.float64)
    K2_f = np.asarray(K2, dtype=np.float64)
    uv1_f = np.asarray(uv1_all, dtype=np.float64)
    uv2_f = np.asarray(uv2_all, dtype=np.float64)
    px1_all = np.column_stack([uv1_f[:, 0] * K1_f[0, 0] + K1_f[0, 2], uv1_f[:, 1] * K1_f[1, 1] + K1_f[1, 2]])
    px2_all = np.column_stack([uv2_f[:, 0] * K2_f[0, 0] + K2_f[0, 2], uv2_f[:, 1] * K2_f[1, 1] + K2_f[1, 2]])

    if H_refined is not None:
        H_out = np.asarray(H_refined, dtype=np.float64)
    else:
        H_out = refine_homography_fp64(H_out, px1_all, px2_all, max_err_px=max_homography_error)
    _, sym_h = _symmetric_transfer_errors_np(H_out, px1_all, px2_all)
    h_in_mask = sym_h <= float(max_homography_error)
    if int(np.sum(h_in_mask)) >= 6:
        uv1_h, uv2_h = uv1_f[h_in_mask], uv2_f[h_in_mask]
    elif mask_out is not None and mask_out.shape[0] == uv1_f.shape[0] and int(np.sum(mask_out)) >= 6:
        uv1_h, uv2_h = uv1_f[mask_out], uv2_f[mask_out]
    else:
        uv1_h, uv2_h = uv1_f, uv2_f

    # Use H_norm singular-value spread to guard against planar pairs misclassified as PANORAMIC
    is_pano = config_type == "PANORAMIC"
    if is_pano:
        try:
            Hn = np.linalg.inv(K2_f) @ H_out @ K1_f
            sv = np.linalg.svd(Hn, compute_uv=False)
            if sv[1] > 1e-12 and (float(sv[0] / sv[1]) - float(sv[2] / sv[1])) >= 0.05:
                is_pano = False
        except np.linalg.LinAlgError:
            pass
    h_cands = decompose_homography_matrix(H_out, K1_f, K2_f, uv1_h, uv2_h, is_panoramic=is_pano)
    if not h_cands:
        return H_out, R_out, t_out, E_out, F_out, mask_out, tri_out

    if is_pano:
        return H_out, h_cands[0][0], np.zeros(3, dtype=np.float64), E_out, F_out, mask_out, tri_out

    e_score = _score_pose_epipolar_cheirality(
        R_out, t_out, K1_f, K2_f, uv1_f, uv2_f, px1_all, px2_all, max_epipolar_error
    )
    best_cand = None
    best_key = (-1, -1e9, -1.0)
    for R_k, t_k, n_k in h_cands:
        if float(np.linalg.norm(t_k)) < 1e-9:
            continue
        n_in, med_e, E_k, F_k, inl_k, tri_k = _score_pose_epipolar_cheirality(
            R_k, t_k, K1_f, K2_f, uv1_f, uv2_f, px1_all, px2_all, max_epipolar_error
        )
        key = (n_in, -med_e, abs(float(n_k[2])))
        if key > best_key:
            best_key = key
            best_cand = (n_in, med_e, R_k, t_k, E_k, F_k, inl_k, tri_k)

    if best_cand is not None:
        h_nin, h_med, R_h, t_h, E_h, F_h, h_inl, h_tri = best_cand
        e_nin, e_med, _, _, _, _ = e_score
        # Prefer well-conditioned H pose when it beats or matches E on planar scenes
        if (h_nin > e_nin) or (
            h_nin >= int(0.98 * e_nin)
            and h_nin > 0
            and h_med <= max(e_med * 1.25, e_med + 0.1)
        ):
            R_out, t_out, E_out, F_out = R_h, t_h, E_h, F_h
            if mask_out is None or h_nin > int(np.sum(mask_out)):
                mask_out = h_inl
            if h_tri > 0.0:
                tri_out = h_tri
    return H_out, R_out, t_out, E_out, F_out, mask_out, tri_out

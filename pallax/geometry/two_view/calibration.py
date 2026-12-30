"""Camera focal helpers, Kruppa uncalibrated focal calibration, and watermark detection."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from pallax.geometry.camera import Camera

_TWO_FOCAL_MODELS = frozenset(
    {
        "PINHOLE",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FULL_OPENCV",
        "FOV",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
    }
)


def _camera_principal_point(cam: Camera) -> Tuple[float, float]:
    if cam.model in _TWO_FOCAL_MODELS:
        return float(cam.params[2]), float(cam.params[3])
    return float(cam.params[1]), float(cam.params[2])


def _set_camera_focal(cam: Camera, focal: float) -> None:
    f_val = float(focal)
    cam.params[0] = f_val
    if cam.model in _TWO_FOCAL_MODELS:
        cam.params[1] = f_val


def _get_camera_focal(cam: Camera) -> float:
    if cam.model in _TWO_FOCAL_MODELS:
        return 0.5 * (float(cam.params[0]) + float(cam.params[1]))
    return float(cam.params[0])


def _solve_cross_camera_component(
    cameras: dict,
    comp: list[int],
    comp_edges: list,
    verbose: bool = False,
) -> dict:
    """Solve one connected component of uncalibrated cameras via 2x2 smooth Kruppa TRF."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    def _default_alpha(cid: int) -> float:
        cam = cameras[cid]
        d = max(float(cam.width), float(cam.height), 1.0)
        f_def = _get_camera_focal(cam)
        if not (np.isfinite(f_def) and f_def > 1.0):
            return 1.2
        return float(np.clip(f_def / d, 0.30, 2.50))

    comp_set = set(comp)
    all_cids = sorted(comp_set | {e[0] for e in comp_edges} | {e[1] for e in comp_edges})
    cid_to_idx = {c: idx for idx, c in enumerate(all_cids)}
    opt_indices = np.array([cid_to_idx[c] for c in comp], dtype=np.int32)
    base_alphas = np.array([_default_alpha(c) for c in all_cids], dtype=np.float64)

    e_c1 = np.array([cid_to_idx[e[0]] for e in comp_edges], dtype=np.int32)
    e_c2 = np.array([cid_to_idx[e[1]] for e in comp_edges], dtype=np.int32)
    w_arr = np.array([e[2] for e in comp_edges], dtype=np.float64)
    sqrt_w = np.sqrt(w_arr)
    n_inl_arr = np.array([e[3] for e in comp_edges], dtype=np.int32)
    aa = np.array([e[4] for e in comp_edges], dtype=np.float64)
    ab = np.array([e[5] for e in comp_edges], dtype=np.float64)
    bb = np.array([e[6] for e in comp_edges], dtype=np.float64)
    u1_xy = np.array([e[7] for e in comp_edges], dtype=np.float64)
    u1_z = np.array([e[8] for e in comp_edges], dtype=np.float64)
    u12_xy = np.array([e[9] for e in comp_edges], dtype=np.float64)
    u12_z = np.array([e[10] for e in comp_edges], dtype=np.float64)
    u2_xy = np.array([e[11] for e in comp_edges], dtype=np.float64)
    u2_z = np.array([e[12] for e in comp_edges], dtype=np.float64)
    v1_xy = np.array([e[13] for e in comp_edges], dtype=np.float64)
    v1_z = np.array([e[14] for e in comp_edges], dtype=np.float64)
    v12_xy = np.array([e[15] for e in comp_edges], dtype=np.float64)
    v12_z = np.array([e[16] for e in comp_edges], dtype=np.float64)
    v2_xy = np.array([e[17] for e in comp_edges], dtype=np.float64)
    v2_z = np.array([e[18] for e in comp_edges], dtype=np.float64)

    cauchy_c = 0.01
    s2 = float(np.sqrt(2.0))
    lo_log, hi_log = float(np.log(0.30)), float(np.log(2.50))

    def _sv_gap_from_alphas(alphas_full: np.ndarray) -> np.ndarray:
        ai2 = alphas_full[e_c1] ** 2
        aj2 = alphas_full[e_c2] ** 2
        a11 = aa * (aj2 * u1_xy + u1_z)
        a12 = ab * (aj2 * u12_xy + u12_z)
        a22 = bb * (aj2 * u2_xy + u2_z)
        b11 = ai2 * v1_xy + v1_z
        b12 = ai2 * v12_xy + v12_z
        b22 = ai2 * v2_xy + v2_z
        tr = a11 * b11 + 2.0 * a12 * b12 + a22 * b22
        det = np.maximum((a11 * a22 - a12 * a12) * (b11 * b22 - b12 * b12), 0.0)
        two_sd = 2.0 * np.sqrt(det)
        return np.sqrt(np.maximum(tr - two_sd, 0.0) / np.maximum(tr + two_sd, 1e-18))

    # Stage 1: Global 1D sweep over shared normalized focal alpha_0 to find global basin
    alpha_grid = np.geomspace(0.30, 2.50, 64)
    best_a0 = float(np.median(base_alphas[opt_indices]))
    best_obj = float("inf")
    w_sum_comp = float(np.sum(w_arr))
    for a0 in alpha_grid:
        trial = base_alphas.copy()
        trial[opt_indices] = float(a0)
        r = _sv_gap_from_alphas(trial)
        loss = (cauchy_c * cauchy_c) * np.log1p((r / cauchy_c) ** 2)
        obj = float((loss @ w_arr) / w_sum_comp)
        if obj < best_obj:
            best_obj = obj
            best_a0 = float(a0)

    log_a0 = float(np.log(np.clip(best_a0, 0.30, 2.50)))
    prior_w = 0.02

    # Stage 2: Joint per-camera smooth 2x2 Kruppa TRF Cauchy optimization
    def _res_fn(log_x: np.ndarray) -> np.ndarray:
        alphas_full = base_alphas.copy()
        alphas_full[opt_indices] = np.exp(log_x)
        ai2 = alphas_full[e_c1] ** 2
        aj2 = alphas_full[e_c2] ** 2
        a11 = aa * (aj2 * u1_xy + u1_z)
        a12 = ab * (aj2 * u12_xy + u12_z)
        a22 = bb * (aj2 * u2_xy + u2_z)
        b11 = ai2 * v1_xy + v1_z
        b12 = ai2 * v12_xy + v12_z
        b22 = ai2 * v2_xy + v2_z
        va = np.stack([a11, s2 * a12, a22], axis=-1)
        vb = np.stack([b22, -s2 * b12, b11], axis=-1)
        va = va / np.maximum(np.linalg.norm(va, axis=-1, keepdims=True), 1e-18)
        vb = vb / np.maximum(np.linalg.norm(vb, axis=-1, keepdims=True), 1e-18)
        edge_res = (sqrt_w[:, None] * (va - vb)).reshape(-1)
        prior_res = prior_w * (log_x - log_a0)
        return np.concatenate([edge_res, prior_res])

    # Build sparse Jacobian pattern (each edge depends on at most 2 uncalibrated cameras)
    n_edges = len(comp_edges)
    n_opt = len(comp)
    idx_to_opt = {int(c_idx): loc for loc, c_idx in enumerate(opt_indices)}
    jac_sp = lil_matrix((3 * n_edges + n_opt, n_opt), dtype=np.int8)
    for e_i in range(n_edges):
        o1 = idx_to_opt.get(int(e_c1[e_i]))
        o2 = idx_to_opt.get(int(e_c2[e_i]))
        r0 = 3 * e_i
        if o1 is not None:
            jac_sp[r0 : r0 + 3, o1] = 1
        if o2 is not None:
            jac_sp[r0 : r0 + 3, o2] = 1
    for loc in range(n_opt):
        jac_sp[3 * n_edges + loc, loc] = 1

    sol = least_squares(
        _res_fn,
        np.full(n_opt, log_a0, dtype=np.float64),
        method="trf",
        jac_sparsity=jac_sp,
        bounds=(lo_log, hi_log),
        loss="cauchy",
        f_scale=0.05,
        ftol=1e-6,
        xtol=1e-6,
        max_nfev=max(400, 30 * n_opt),
    )
    alphas_opt = base_alphas.copy()
    alphas_opt[opt_indices] = np.exp(sol.x)
    alphas_shared = base_alphas.copy()
    alphas_shared[opt_indices] = best_a0

    # Stage 3: Per-camera Kruppa validation gate (with fallback to shared component basin)
    r_est_all = _sv_gap_from_alphas(alphas_opt)
    r_shr_all = _sv_gap_from_alphas(alphas_shared)
    r_def_all = _sv_gap_from_alphas(base_alphas)
    loss_est_all = (cauchy_c * cauchy_c) * np.log1p((r_est_all / cauchy_c) ** 2)
    loss_shr_all = (cauchy_c * cauchy_c) * np.log1p((r_shr_all / cauchy_c) ** 2)
    loss_def_all = (cauchy_c * cauchy_c) * np.log1p((r_def_all / cauchy_c) ** 2)

    calibrated: dict = {}
    for loc_k, cid in enumerate(comp):
        c_idx = int(opt_indices[loc_k])
        inc = (e_c1 == c_idx) | (e_c2 == c_idx)
        m_inc = int(np.sum(inc))
        if m_inc == 0:
            continue
        w_inc = w_arr[inc]
        w_inc_sum = float(np.sum(w_inc))
        obj_est = float((loss_est_all[inc] @ w_inc) / w_inc_sum)
        obj_shr = float((loss_shr_all[inc] @ w_inc) / w_inc_sum)
        obj_def = float((loss_def_all[inc] @ w_inc) / w_inc_sum)
        med_r_est = float(np.median(r_est_all[inc]))
        med_r_shr = float(np.median(r_shr_all[inc]))
        max_inl = int(np.max(n_inl_arr[inc]))
        cam = cameras[cid]
        d = max(float(cam.width), float(cam.height), 1.0)
        f_default = _get_camera_focal(cam)
        f_min, f_max = 0.30 * d, 2.50 * d

        f_est = float(alphas_opt[c_idx] * d)
        f_shr = float(best_a0 * d)
        chosen_f = None
        chosen_r = med_r_est
        if (
            (m_inc >= 2 or (m_inc == 1 and max_inl >= 40 and med_r_est < 0.05))
            and np.isfinite(f_est)
            and (f_min <= f_est <= f_max)
            and med_r_est < 0.12
            and obj_est < 0.90 * obj_def
        ):
            chosen_f = f_est
        elif (
            (m_inc >= 2 or (m_inc == 1 and max_inl >= 40 and med_r_shr < 0.05))
            and np.isfinite(f_shr)
            and (f_min <= f_shr <= f_max)
            and med_r_shr < 0.12
            and obj_shr < 0.90 * obj_def
        ):
            chosen_f = f_shr
            chosen_r = med_r_shr

        if chosen_f is not None:
            _set_camera_focal(cam, chosen_f)
            calibrated[cid] = chosen_f
            if verbose:
                print(
                    f"[SelfCal] Camera {cid} ({cam.model}): f {f_default:.1f} -> {chosen_f:.1f} px "
                    f"(cross_pairs={m_inc}, med_kruppa_res={chosen_r:.4f})"
                )
    return calibrated


def _precompute_kruppa_edge(cameras: dict, cid1: int, cid2: int, F: np.ndarray, n_inl: int):
    """Precompute normalized-coordinate SVD factors for one cross-camera Fundamental matrix."""
    cam1, cam2 = cameras[cid1], cameras[cid2]
    d1 = max(float(cam1.width), float(cam1.height), 1.0)
    d2 = max(float(cam2.width), float(cam2.height), 1.0)
    cx1, cy1 = _camera_principal_point(cam1)
    cx2, cy2 = _camera_principal_point(cam2)
    T1 = np.array([[d1, 0.0, cx1], [0.0, d1, cy1], [0.0, 0.0, 1.0]], dtype=np.float64)
    T2 = np.array([[d2, 0.0, cx2], [0.0, d2, cy2], [0.0, 0.0, 1.0]], dtype=np.float64)
    Fn = T2.T @ F @ T1
    nrm = float(np.linalg.norm(Fn))
    if not np.isfinite(nrm) or nrm < 1e-12:
        return None
    Fn = Fn / nrm
    U, sv, Vt = np.linalg.svd(Fn)
    if sv[0] < 1e-12 or sv[1] < 1e-12:
        return None
    u1, u2 = U[:, 0], U[:, 1]
    v1, v2 = Vt[0, :], Vt[1, :]
    a, b = float(sv[0]), float(sv[1])
    return (
        cid1,
        cid2,
        min(float(n_inl), 200.0),
        int(n_inl),
        a * a,
        a * b,
        b * b,
        float(u1[0] * u1[0] + u1[1] * u1[1]),
        float(u1[2] * u1[2]),
        float(u1[0] * u2[0] + u1[1] * u2[1]),
        float(u1[2] * u2[2]),
        float(u2[0] * u2[0] + u2[1] * u2[1]),
        float(u2[2] * u2[2]),
        float(v1[0] * v1[0] + v1[1] * v1[1]),
        float(v1[2] * v1[2]),
        float(v1[0] * v2[0] + v1[1] * v2[1]),
        float(v1[2] * v2[2]),
        float(v2[0] * v2[0] + v2[1] * v2[1]),
        float(v2[2] * v2[2]),
    )


def _eval_kruppa_sv_gap_single(edge: tuple, alpha1: float, alpha2: float) -> float:
    """Exact 2x2 Gram singular-value gap ``(s1 - s2) / (s1 + s2)`` for one precomputed edge."""
    ai2 = alpha1 * alpha1
    aj2 = alpha2 * alpha2
    a11 = edge[4] * (aj2 * edge[7] + edge[8])
    a12 = edge[5] * (aj2 * edge[9] + edge[10])
    a22 = edge[6] * (aj2 * edge[11] + edge[12])
    b11 = ai2 * edge[13] + edge[14]
    b12 = ai2 * edge[15] + edge[16]
    b22 = ai2 * edge[17] + edge[18]
    tr = a11 * b11 + 2.0 * a12 * b12 + a22 * b22
    det = max((a11 * a22 - a12 * a12) * (b11 * b22 - b12 * b12), 0.0)
    two_sd = 2.0 * float(np.sqrt(det))
    return float(np.sqrt(max(tr - two_sd, 0.0) / max(tr + two_sd, 1e-18)))


def _propagate_focal_to_planar_cameras(
    cameras: dict,
    all_verified_adj: dict[int, set[int]],
    cross_edge_data: list,
    calibrated: dict,
    verbose: bool = False,
) -> dict:
    """Propagate tight-cluster focal ratio to uncalibrated planar/weakly-constrained cameras.

    Only propagates within a connected component of the full verified view graph (including
    PLANAR/PANORAMIC edges) when calibrated cameras of matching model and aspect ratio
    tightly agree (relative MAD < 6%, IQR < 12%). Any candidate with non-planar F edges
    must also show strict Kruppa Cauchy-loss improvement, preventing false overrides on
    genuine multi-lens collections.
    """
    if len(calibrated) < 2 or not all_verified_adj:
        return {}

    rem_cids = {
        cid
        for cid, cam in cameras.items()
        if not cam.prior_focal_length and cid not in calibrated and cid in all_verified_adj
    }
    if not rem_cids:
        return {}

    # Index precomputed non-planar edges incident to remaining uncalibrated cameras
    inc_nonplanar: dict[int, list] = {}
    for edge in cross_edge_data:
        c1, c2 = edge[0], edge[1]
        if c1 in rem_cids:
            inc_nonplanar.setdefault(c1, []).append(edge)
        if c2 in rem_cids:
            inc_nonplanar.setdefault(c2, []).append(edge)

    # Connected components of the full verified view graph (including planar/panoramic edges)
    visited: set[int] = set()
    propagated: dict = {}
    cauchy_c = 0.01

    for start_cid in sorted(all_verified_adj.keys()):
        if start_cid in visited:
            continue
        comp: set[int] = set()
        stack = [start_cid]
        visited.add(start_cid)
        while stack:
            u = stack.pop()
            comp.add(u)
            for nb in all_verified_adj.get(u, ()):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)

        comp_rem = sorted(comp & rem_cids)
        if not comp_rem:
            continue
        comp_cal = sorted(comp & set(calibrated.keys()))
        if len(comp_cal) < 2:
            continue

        for cid in comp_rem:
            cam = cameras[cid]
            d_c = max(float(cam.width), float(cam.height), 1.0)
            ar_c = float(cam.width) / max(float(cam.height), 1.0)
            compat_alphas = []
            for c_cal in comp_cal:
                cam_k = cameras[c_cal]
                if cam_k.model != cam.model:
                    continue
                ar_k = float(cam_k.width) / max(float(cam_k.height), 1.0)
                if abs(ar_k - ar_c) / max(ar_k, ar_c, 1e-6) > 0.05:
                    continue
                d_k = max(float(cam_k.width), float(cam_k.height), 1.0)
                compat_alphas.append(_get_camera_focal(cam_k) / d_k)

            if len(compat_alphas) < 2:
                continue
            alphas_arr = np.asarray(compat_alphas, dtype=np.float64)
            alpha_med = float(np.median(alphas_arr))
            if not (0.30 <= alpha_med <= 2.50):
                continue
            mad_rel = float(np.median(np.abs(alphas_arr - alpha_med))) / max(alpha_med, 1e-6)
            iqr_rel = float(np.percentile(alphas_arr, 75) - np.percentile(alphas_arr, 25)) / max(alpha_med, 1e-6)
            if mad_rel >= 0.06 or iqr_rel >= 0.12:
                continue

            f_def = _get_camera_focal(cam)
            alpha_def = (f_def / d_c) if (np.isfinite(f_def) and f_def > 1.0) else 1.2
            if abs(alpha_med - alpha_def) / max(alpha_def, 1e-6) <= 0.10:
                continue

            # Geometric Kruppa guard when candidate has non-planar F edges
            cand_edges = inc_nonplanar.get(cid, [])
            if cand_edges:
                obj_prop = 0.0
                obj_def = 0.0
                w_sum = 0.0
                for edge in cand_edges:
                    c1, c2, w_e = edge[0], edge[1], edge[2]
                    other = c2 if c1 == cid else c1
                    cam_o = cameras[other]
                    d_o = max(float(cam_o.width), float(cam_o.height), 1.0)
                    if other in calibrated or cam_o.prior_focal_length:
                        a_o = _get_camera_focal(cam_o) / d_o
                    else:
                        a_o = alpha_med
                    r_p = _eval_kruppa_sv_gap_single(edge, alpha_med, a_o) if c1 == cid else _eval_kruppa_sv_gap_single(edge, a_o, alpha_med)
                    r_d = _eval_kruppa_sv_gap_single(edge, alpha_def, a_o) if c1 == cid else _eval_kruppa_sv_gap_single(edge, a_o, alpha_def)
                    obj_prop += w_e * (cauchy_c * cauchy_c) * float(np.log1p((r_p / cauchy_c) ** 2))
                    obj_def += w_e * (cauchy_c * cauchy_c) * float(np.log1p((r_d / cauchy_c) ** 2))
                    w_sum += w_e
                if w_sum > 0.0 and not (obj_prop < 0.95 * obj_def):
                    continue

            f_prop = float(alpha_med * d_c)
            _set_camera_focal(cam, f_prop)
            propagated[cid] = f_prop
            if verbose:
                mode_tag = "planar" if not cand_edges else f"weak_nonplanar({len(cand_edges)})"
                print(
                    f"[SelfCal] Camera {cid} ({cam.model}): f {f_def:.1f} -> {f_prop:.1f} px "
                    f"(propagated/{mode_tag}, cluster={len(compat_alphas)}, mad={mad_rel*100:.2f}%)"
                )
    return propagated


def _calibrate_cross_camera_kruppa(
    cameras: dict,
    cross_entries: list,
    already_calibrated: set,
    verbose: bool = False,
) -> tuple[dict, list]:
    """Jointly self-calibrate uncalibrated multi-camera view graphs via smooth 2x2 Kruppa LM."""
    if not cross_entries:
        return {}, []

    fixed_cids = {
        cid
        for cid, cam in cameras.items()
        if cam.prior_focal_length or cid in already_calibrated
    }
    edge_data = []
    adj: dict[int, set[int]] = {}
    for cid1, cid2, F, n_inl in cross_entries:
        if cid1 in fixed_cids and cid2 in fixed_cids:
            continue
        rec = _precompute_kruppa_edge(cameras, cid1, cid2, F, n_inl)
        if rec is None:
            continue
        edge_data.append(rec)
        if cid1 not in fixed_cids:
            adj.setdefault(cid1, set())
        if cid2 not in fixed_cids:
            adj.setdefault(cid2, set())
        if cid1 not in fixed_cids and cid2 not in fixed_cids:
            adj[cid1].add(cid2)
            adj[cid2].add(cid1)

    if not edge_data or not adj:
        return {}, edge_data

    visited: set[int] = set()
    calibrated: dict = {}
    for cid in sorted(adj.keys()):
        if cid in visited:
            continue
        comp = []
        stack = [cid]
        visited.add(cid)
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in adj[u]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comp = sorted(comp)
        comp_set = set(comp)
        comp_edges = [e for e in edge_data if (e[0] in comp_set or e[1] in comp_set)]
        if comp_edges:
            calibrated.update(_solve_cross_camera_component(cameras, comp, comp_edges, verbose=verbose))
    return calibrated, edge_data


def calibrate_focal_lengths_from_fundamental(
    cameras: dict,
    image_metas: dict,
    pair_F_inliers: dict,
    max_homography_ratio: float = 0.80,
    verbose: bool = False,
) -> dict:
    """Self-calibrate uncalibrated cameras from verified Fundamental matrices (Fetzer/Kruppa).

    Minimizes the robust Cauchy singular-value equality residual
    ``r(f) = (s1 - s2) / (s1 + s2)`` of ``E(f_i, f_j) = K_j F_c K_i``
    over both same-camera and cross-camera non-planar verified pairs, matching
    COLMAP/GLOMAP's view-graph focal-length calibration prior to global/incremental SfM.

    Updates ``cameras[cid].params`` in place (keeping ``prior_focal_length = False``
    so subsequent Bundle Adjustment continues refining ``f``).
    """
    by_cam: dict = {}
    cross_entries: list = []
    all_verified_adj: dict[int, set[int]] = {}
    for (i, j), info in pair_F_inliers.items():
        if i not in image_metas or j not in image_metas:
            continue
        cid1 = image_metas[i].camera_id
        cid2 = image_metas[j].camera_id
        if cid1 not in cameras or cid2 not in cameras:
            continue
        if cameras[cid1].prior_focal_length and cameras[cid2].prior_focal_length:
            continue
        if isinstance(info, dict):
            F = np.asarray(info["F"], dtype=np.float64)
            n_inl = int(info["num_inliers"])
            h_ratio = float(info.get("h_ratio", 0.0))
        else:
            F, n_inl = info
            F = np.asarray(F, dtype=np.float64)
            n_inl = int(n_inl)
            h_ratio = 0.0
        if n_inl < 20:
            continue
        if cid1 != cid2:
            all_verified_adj.setdefault(cid1, set()).add(cid2)
            all_verified_adj.setdefault(cid2, set()).add(cid1)
        if h_ratio > max_homography_ratio:
            continue
        if F.shape != (3, 3) or not np.all(np.isfinite(F)):
            continue
        sv_f = np.linalg.svd(F, compute_uv=False)
        if sv_f[0] < 1e-12 or (sv_f[2] / sv_f[0]) > 1e-2:
            continue
        if cid1 == cid2:
            by_cam.setdefault(cid1, []).append((F, n_inl))
        else:
            cross_entries.append((cid1, cid2, F, n_inl))

    calibrated: dict = {}
    for cid, entries in by_cam.items():
        cam = cameras[cid]
        d = max(float(cam.width), float(cam.height), 1.0)
        f_default = _get_camera_focal(cam)
        if not (np.isfinite(f_default) and f_default > 1.0):
            f_default = 1.2 * d
        cx, cy = _camera_principal_point(cam)
        T = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        Fcs = []
        ws = []
        for F, n_inl in entries:
            Fc = T.T @ F @ T
            nrm = float(np.linalg.norm(Fc))
            if not np.isfinite(nrm) or nrm < 1e-12:
                continue
            Fcs.append(Fc / nrm)
            ws.append(min(float(n_inl), 200.0))

        if not Fcs:
            continue
        m_pairs = len(Fcs)
        max_inl = max(n for _, n in entries)
        Fc_arr = np.stack(Fcs, axis=0)  # (M, 3, 3)
        w_arr = np.asarray(ws, dtype=np.float64)  # (M,)
        w_sum = float(np.sum(w_arr))
        cauchy_c = 0.01
        log_f0 = float(np.log(max(f_default, 1e-3)))

        # Precompute rank-2 SVD factors ONCE (M SVDs instead of 130*M SVDs across grid + golden search!)
        U_fc, S_fc, Vt_fc = np.linalg.svd(Fc_arr)
        u1, u2 = U_fc[:, :, 0], U_fc[:, :, 1]
        v1, v2 = Vt_fc[:, 0, :], Vt_fc[:, 1, :]
        aa = (S_fc[:, 0] ** 2)[None, :]
        ab = (S_fc[:, 0] * S_fc[:, 1])[None, :]
        bb = (S_fc[:, 1] ** 2)[None, :]
        u1_xy = (u1[:, 0] ** 2 + u1[:, 1] ** 2)[None, :]
        u1_z = (u1[:, 2] ** 2)[None, :]
        u12_xy = (u1[:, 0] * u2[:, 0] + u1[:, 1] * u2[:, 1])[None, :]
        u12_z = (u1[:, 2] * u2[:, 2])[None, :]
        u2_xy = (u2[:, 0] ** 2 + u2[:, 1] ** 2)[None, :]
        u2_z = (u2[:, 2] ** 2)[None, :]
        v1_xy = (v1[:, 0] ** 2 + v1[:, 1] ** 2)[None, :]
        v1_z = (v1[:, 2] ** 2)[None, :]
        v12_xy = (v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1])[None, :]
        v12_z = (v1[:, 2] * v2[:, 2])[None, :]
        v2_xy = (v2[:, 0] ** 2 + v2[:, 1] ** 2)[None, :]
        v2_z = (v2[:, 2] ** 2)[None, :]

        gram_factors = (
            aa, ab, bb, u1_xy, u1_z, u12_xy, u12_z, u2_xy, u2_z,
            v1_xy, v1_z, v12_xy, v12_z, v2_xy, v2_z,
        )

        def _eval_residuals(
            f_vals: np.ndarray,
            _gf: Tuple[np.ndarray, ...] = gram_factors,
            _w: np.ndarray = w_arr,
            _ws: float = w_sum,
            _cc: float = cauchy_c,
            _lf0: float = log_f0,
        ) -> Tuple[np.ndarray, np.ndarray]:
            # Exact closed-form 2x2 Gram eigenvalues of E(f) = diag(f, f, 1) @ Fc @ diag(f, f, 1)
            (
                _aa, _ab, _bb, _u1_xy, _u1_z, _u12_xy, _u12_z, _u2_xy, _u2_z,
                _v1_xy, _v1_z, _v12_xy, _v12_z, _v2_xy, _v2_z,
            ) = _gf
            f2 = (f_vals * f_vals)[:, None]  # (G, 1)
            a11 = _aa * (f2 * _u1_xy + _u1_z)
            a12 = _ab * (f2 * _u12_xy + _u12_z)
            a22 = _bb * (f2 * _u2_xy + _u2_z)
            b11 = f2 * _v1_xy + _v1_z
            b12 = f2 * _v12_xy + _v12_z
            b22 = f2 * _v2_xy + _v2_z
            tr = a11 * b11 + 2.0 * a12 * b12 + a22 * b22
            det = np.maximum((a11 * a22 - a12 * a12) * (b11 * b22 - b12 * b12), 0.0)
            two_sd = 2.0 * np.sqrt(det)
            r = np.sqrt(np.maximum(tr - two_sd, 0.0) / np.maximum(tr + two_sd, 1e-18))
            loss = (_cc * _cc) * np.log1p((r / _cc) ** 2)
            obj = (loss @ _w) / _ws + 1e-10 * (np.log(f_vals) - _lf0) ** 2
            return obj, r

        f_min, f_max = 0.30 * d, 2.50 * d
        f_grid = d * np.geomspace(0.30, 2.50, 80)
        objs, _ = _eval_residuals(f_grid)
        best_i = int(np.argmin(objs))

        # 25-iter golden-section polish inside the best bracket
        lo = float(np.log(f_grid[max(0, best_i - 1)]))
        hi = float(np.log(f_grid[min(len(f_grid) - 1, best_i + 1)]))
        inv_phi = (5.0 ** 0.5 - 1.0) * 0.5
        for _ in range(25):
            x1 = hi - inv_phi * (hi - lo)
            x2 = lo + inv_phi * (hi - lo)
            o_pair, _ = _eval_residuals(np.array([np.exp(x1), np.exp(x2)], dtype=np.float64))
            if o_pair[0] < o_pair[1]:
                hi = x2
            else:
                lo = x1
        f_est = float(np.exp(0.5 * (lo + hi)))
        obj_pair, r_pair = _eval_residuals(np.array([f_est, f_default], dtype=np.float64))
        obj_est, obj_def = float(obj_pair[0]), float(obj_pair[1])
        med_r_est = float(np.median(r_pair[0]))

        enough_obs = m_pairs >= 2 or (m_pairs == 1 and max_inl >= 40 and med_r_est < 0.05)
        if (
            enough_obs
            and np.isfinite(f_est)
            and (f_min <= f_est <= f_max)
            and med_r_est < 0.12
            and obj_est < 0.90 * obj_def
        ):
            _set_camera_focal(cam, f_est)
            calibrated[cid] = f_est
            if verbose:
                print(
                    f"[SelfCal] Camera {cid} ({cam.model}): f {f_default:.1f} -> {f_est:.1f} px "
                    f"(pairs={m_pairs}, med_kruppa_res={med_r_est:.4f})"
                )

    cross_edge_data: list = []
    if cross_entries:
        cross_cal, cross_edge_data = _calibrate_cross_camera_kruppa(
            cameras,
            cross_entries,
            already_calibrated=set(calibrated.keys()),
            verbose=verbose,
        )
        calibrated.update(cross_cal)

    if all_verified_adj and len(calibrated) >= 2:
        prop_cal = _propagate_focal_to_planar_cameras(
            cameras,
            all_verified_adj,
            cross_edge_data,
            calibrated,
            verbose=verbose,
        )
        calibrated.update(prop_cal)
    return calibrated


def detect_watermark(
    pts1: np.ndarray, pts2: np.ndarray, cam1: Camera, cam2: Camera, border_frac: float = 0.10
) -> bool:
    """Detect COLMAP-style static image-border watermark correspondences."""
    if pts1.shape[0] < 15:
        return False
    # Identical (or nearly identical) pixel coordinates concentrated along image borders
    diag = np.hypot(cam1.width, cam1.height)
    diff = np.linalg.norm(pts1 - pts2, axis=-1)
    near_zero_motion = diff < max(1.5, 0.002 * diag)
    if np.mean(near_zero_motion) < 0.70:
        return False
    bx, by = border_frac * cam1.width, border_frac * cam1.height
    in_border = (
        (pts1[:, 0] < bx)
        | (pts1[:, 0] > cam1.width - bx)
        | (pts1[:, 1] < by)
        | (pts1[:, 1] > cam1.height - by)
    )
    return bool(np.mean(in_border[near_zero_motion]) > 0.80)

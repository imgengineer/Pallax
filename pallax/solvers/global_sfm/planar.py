"""Planar and panoramic homography edge disambiguation for Global SfM."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

import pallax.solvers.global_sfm as _gsfm_pkg
from pallax.geometry.two_view import TwoViewGeometry, decompose_homography_matrix

from .solvers import (
    _compute_triplet_stats,
    _connected_components,
    _get_dir_R,
    _rot_err_deg_np,
)


class _PlanarEdgesMixin:
    """Mixin providing Tier-2 PLANAR/PANORAMIC homography edge disambiguation for ``GlobalSfMMapper``."""

    def _integrate_planar_edges(
        self,
        filtered_primary: Dict[Tuple[int, int], TwoViewGeometry],
        stats_primary: Optional[Dict[Tuple[int, int], Tuple[int, int, float]]] = None,
    ) -> Tuple[
        Dict[Tuple[int, int], TwoViewGeometry],
        Dict[Tuple[int, int], TwoViewGeometry],
        Dict[Tuple[int, int], float],
        Dict[Tuple[int, int], float],
        int,
    ]:
        """Disambiguate PLANAR/PANORAMIC edges via 3-cycle consistency and assign confidence weights."""
        tier2_raw = {
            (i, j): tvg
            for (i, j), tvg in self.two_view_geoms.items()
            if tvg.config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
            and tvg.num_inliers >= self.cfg.min_pair_inliers
            and (i, j) not in filtered_primary
        }
        rot_w: Dict[Tuple[int, int], float] = {}
        pos_w: Dict[Tuple[int, int], float] = {}
        stats_p = (
            stats_primary
            if stats_primary is not None
            else _compute_triplet_stats(
                {e: tvg.R for e, tvg in filtered_primary.items()},
                max_triplet_err_deg=self.cfg.max_triplet_rot_err_deg,
            )
        )
        self._tier1_rot_cache = {}
        if not tier2_raw:
            for e, tvg in filtered_primary.items():
                ng, nt, _med = stats_p[e]
                c_mod = (0.25 + 0.75 * (float(ng) / float(nt))) if nt >= 2 else 1.0
                w_e = float(tvg.num_inliers) * c_mod
                rot_w[e] = w_e
                pos_w[e] = w_e
            return dict(filtered_primary), dict(filtered_primary), rot_w, pos_w, 0

        # Solve Tier-1 calibrated global rotations FIRST so intra-component Tier-2 homography
        # candidates are disambiguated against global consensus (eliminating coherent 60-deg
        # dual-planar reflection cascades across narrow room/wall bridges).
        tier1_comp_id: Dict[int, int] = {}
        tier1_global_R: Dict[int, np.ndarray] = {}
        if not self.cfg.skip_rotation_averaging:
            t1_comps = _connected_components(filtered_primary)
            g_world_np = np.array(self.cfg.gravity_world, dtype=np.float64)
            for c_idx, c_ids in enumerate(t1_comps):
                if len(c_ids) < 3:
                    continue
                c_set = set(c_ids)
                id2k = {iid: k for k, iid in enumerate(c_ids)}
                ei_l, ej_l, R_l, w_l = [], [], [], []
                for (u, v), tvg in sorted(filtered_primary.items()):
                    if u in c_set and v in c_set and tvg.R is not None and np.all(np.isfinite(tvg.R)):
                        ng, nt, _med = stats_p[(u, v)]
                        c_mod = (0.25 + 0.75 * (float(ng) / float(nt))) if nt >= 2 else 1.0
                        ei_l.append(id2k[u])
                        ej_l.append(id2k[v])
                        R_l.append(tvg.R)
                        w_l.append(float(tvg.num_inliers) * c_mod)
                if not ei_l:
                    continue
                n_c = len(c_ids)
                g_dirs_c: Optional[np.ndarray] = None
                g_w_c: Optional[np.ndarray] = None
                if any(iid in self.gravity_dirs for iid in c_ids):
                    g_dirs_c = np.zeros((n_c, 3), dtype=np.float64)
                    g_w_c = np.zeros(n_c, dtype=np.float64)
                    for k, iid in enumerate(c_ids):
                        if iid in self.gravity_dirs:
                            g_dirs_c[k] = self.gravity_dirs[iid]
                            g_w_c[k] = self.gravity_weights.get(iid, self.cfg.gravity_weight)
                Rs_c = _gsfm_pkg.solve_global_rotations_gpu(
                    n_c,
                    np.asarray(ei_l, dtype=np.int32),
                    np.asarray(ej_l, dtype=np.int32),
                    np.stack(R_l, axis=0),
                    edge_weights=np.asarray(w_l, dtype=np.float64),
                    num_iters=self.cfg.rot_avg_iters,
                    huber_deg=self.cfg.rot_avg_huber_deg,
                    gravity_dirs=g_dirs_c,
                    gravity_weights=g_w_c,
                    gravity_world=g_world_np,
                    gravity_huber_deg=self.cfg.gravity_huber_deg,
                    fine_huber_deg=self.cfg.rot_avg_fine_huber_deg,
                    fine_iters=self.cfg.rot_avg_fine_iters,
                )
                comp_rot_map: Dict[int, np.ndarray] = {}
                for k, iid in enumerate(c_ids):
                    tier1_comp_id[iid] = c_idx
                    tier1_global_R[iid] = Rs_c[k]
                    comp_rot_map[iid] = Rs_c[k]
                self._tier1_rot_cache[tuple(c_ids)] = comp_rot_map

        # Precompute intrinsics & unprojected rays in ONE bucketed GPU batch (zero XLA recompiles!)
        t2_imgs = sorted({iid for e in tier2_raw for iid in e})
        K_map, uv_cache = self._unproject_image_subset(t2_imgs, self.cameras)

        # Build pose candidate list for each Tier-2 edge (up to 256 subsampled inliers)
        edge_cands: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
        for (i, j), tvg in sorted(tier2_raw.items()):
            c1 = self.image_metas[i].camera_id
            c2 = self.image_metas[j].camera_id
            m = tvg.inlier_matches
            if m.shape[0] > 0:
                step = max(1, m.shape[0] // 256)
                m_sub = m[::step][:256]
                uv1_s = uv_cache[i][m_sub[:, 0]]
                uv2_s = uv_cache[j][m_sub[:, 1]]
            else:
                uv1_s = None
                uv2_s = None
            is_pano = tvg.config_type == "PANORAMIC"
            h_dec = decompose_homography_matrix(
                tvg.H, K_map[c1], K_map[c2], uv1_s, uv2_s, is_panoramic=is_pano
            )
            cands: List[Tuple[np.ndarray, np.ndarray]] = [
                (R_c, np.zeros(3, dtype=np.float64) if is_pano else t_c)
                for R_c, t_c, _n_c in h_dec
            ]
            # For PLANAR / PANORAMIC, trust exact H decomposition when valid (avoid degenerate-E pollution);
            # keep E-based (R, t) for PLANAR_OR_PANORAMIC (h_ratio <= 0.5) or as fallback when H is invalid.
            if (
                (tvg.config_type == "PLANAR_OR_PANORAMIC" or not cands)
                and tvg.R is not None
                and np.all(np.isfinite(tvg.R))
                and (is_pano or (tvg.t is not None and np.all(np.isfinite(tvg.t))))
            ):
                if all(_rot_err_deg_np(tvg.R, R_c) > 1.0 for R_c, _ in cands):
                    t_fb = np.zeros(3, dtype=np.float64) if is_pano else tvg.t.copy()
                    cands.append((tvg.R.copy(), t_fb))
            if cands:
                edge_cands[(i, j)] = cands

        max_err_p = float(self.cfg.planar_max_triplet_err_deg)
        min_cons_p = float(self.cfg.planar_min_triplet_consistency)
        max_global_gate = max(12.0, 2.0 * max_err_p)
        trusted_R: Dict[Tuple[int, int], np.ndarray] = {
            e: tvg.R for e, tvg in filtered_primary.items()
        }
        accepted_t2: Dict[Tuple[int, int], TwoViewGeometry] = {}

        def _make_clone(tvg: TwoViewGeometry, R_use: np.ndarray, t_use: np.ndarray) -> TwoViewGeometry:
            return TwoViewGeometry(
                config_type=tvg.config_type,
                E=tvg.E,
                F=tvg.F,
                H=tvg.H,
                R=R_use.copy(),
                t=t_use.copy(),
                inlier_matches=tvg.inlier_matches,
                inlier_mask=tvg.inlier_mask,
                num_inliers=tvg.num_inliers,
                homography_inliers=tvg.homography_inliers,
                median_tri_angle_deg=tvg.median_tri_angle_deg,
            )

        def _run_round1(primary_only: bool = False) -> int:
            ref_R = {e: tvg.R for e, tvg in filtered_primary.items()} if primary_only else trusted_R
            adj_t: Dict[int, Set[int]] = defaultdict(set)
            for u, v in ref_R:
                adj_t[u].add(v)
                adj_t[v].add(u)
            newly_added: List[Tuple[Tuple[int, int], np.ndarray, np.ndarray]] = []
            for e, cands in sorted(edge_cands.items()):
                if e in accepted_t2:
                    continue
                i, j = e
                same_t1_comp = (
                    i in tier1_comp_id
                    and j in tier1_comp_id
                    and tier1_comp_id[i] == tier1_comp_id[j]
                )
                if same_t1_comp:
                    R_pred = tier1_global_R[j] @ tier1_global_R[i].T
                    cands = [
                        c for c in cands if _rot_err_deg_np(c[0], R_pred) <= max_global_gate
                    ]
                    if not cands:
                        continue
                common = adj_t[i] & adj_t[j]
                if not common:
                    continue
                scores: List[Tuple[int, float, float, int]] = []
                for c_idx, (R_c, _t_c) in enumerate(cands):
                    errs = [
                        _rot_err_deg_np(
                            _get_dir_R(ref_R, k, i) @ _get_dir_R(ref_R, j, k) @ R_c,
                            np.eye(3, dtype=np.float64),
                        )
                        for k in common
                    ]
                    n_good = sum(1 for a in errs if a <= max_err_p)
                    cons = float(n_good) / float(len(errs))
                    med_e = float(np.median(errs))
                    scores.append((n_good, -med_e, cons, c_idx))
                scores.sort(reverse=True)
                best_ng, neg_med, best_cons, best_ci = scores[0]
                best_R, best_t = cands[best_ci]
                # Unambiguity guard against rival candidate > max_err_p apart
                ambiguous = False
                for ng_o, neg_med_o, _cons_o, ci_o in scores[1:]:
                    if _rot_err_deg_np(cands[ci_o][0], best_R) > max_err_p:
                        if ng_o >= max(1, best_ng - 1) and (-neg_med_o) < max_err_p:
                            ambiguous = True
                            break
                if ambiguous:
                    continue
                if (best_ng >= 1 and best_cons >= min_cons_p) or (
                    best_ng >= 2 and best_cons >= 0.25
                ):
                    newly_added.append((e, best_R, best_t))
            for e, R_b, t_b in newly_added:
                accepted_t2[e] = _make_clone(tier2_raw[e], R_b, t_b)
                trusted_R[e] = R_b
            return len(newly_added)

        def _attach_planar_only_nodes() -> int:
            trusted_nodes: Set[int] = {n for e in trusted_R for n in e}
            by_ext: Dict[int, List[Tuple[Tuple[int, int], int]]] = defaultdict(list)
            for e in edge_cands:
                if e in accepted_t2:
                    continue
                i, j = e
                i_in = i in trusted_nodes
                j_in = j in trusted_nodes
                if i_in and not j_in:
                    by_ext[j].append((e, i))
                elif j_in and not i_in:
                    by_ext[i].append((e, j))

            newly_added: List[Tuple[Tuple[int, int], np.ndarray, np.ndarray]] = []
            for u, incident in sorted(by_ext.items()):
                if len(incident) < 2:
                    continue
                # Store candidate rotations in direction u -> nb
                inc_dir_cands: List[List[np.ndarray]] = []
                for e, _nb in incident:
                    if e[0] == u:
                        inc_dir_cands.append([R_c for R_c, _ in edge_cands[e]])
                    else:
                        inc_dir_cands.append([R_c.T for R_c, _ in edge_cands[e]])

                good_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
                err_list: Dict[Tuple[int, int], List[float]] = defaultdict(list)
                for p1 in range(len(incident)):
                    _e1, a = incident[p1]
                    for p2 in range(p1 + 1, len(incident)):
                        _e2, b = incident[p2]
                        ek_ab = (a, b) if a < b else (b, a)
                        if ek_ab not in trusted_R:
                            continue
                        R_ab = _get_dir_R(trusted_R, a, b)
                        for c1, R_ua in enumerate(inc_dir_cands[p1]):
                            for c2, R_ub in enumerate(inc_dir_cands[p2]):
                                ang = _rot_err_deg_np(
                                    R_ub.T @ R_ab @ R_ua, np.eye(3, dtype=np.float64)
                                )
                                err_list[(p1, c1)].append(ang)
                                err_list[(p2, c2)].append(ang)
                                if ang <= max_err_p:
                                    good_cnt[(p1, c1)] += 1
                                    good_cnt[(p2, c2)] += 1

                for p_idx, (e, _nb) in enumerate(incident):
                    c_scores: List[Tuple[int, float, int]] = []
                    for c_idx in range(len(edge_cands[e])):
                        ng = good_cnt.get((p_idx, c_idx), 0)
                        el = err_list.get((p_idx, c_idx), [])
                        # Median over only consistent errors if any, else all errors
                        el_g = [x for x in el if x <= max_err_p]
                        med_e = float(np.median(el_g if el_g else el)) if el else 180.0
                        c_scores.append((ng, -med_e, c_idx))
                    c_scores.sort(reverse=True)
                    best_ng, neg_med, best_ci = c_scores[0]
                    single_clean_ok = len(incident) == 2 and best_ng == 1 and (-neg_med) < 2.0
                    if best_ng < 2 and not single_clean_ok:
                        continue
                    best_R, best_t = edge_cands[e][best_ci]
                    ambiguous = False
                    for ng_o, neg_med_o, ci_o in c_scores[1:]:
                        if _rot_err_deg_np(edge_cands[e][ci_o][0], best_R) > max_err_p:
                            if single_clean_ok and ng_o >= 1 and (-neg_med_o) < max_err_p:
                                ambiguous = True
                                break
                            if ng_o >= best_ng and (-neg_med_o) <= 2.0 * (-neg_med):
                                ambiguous = True
                                break
                            if ng_o == best_ng and (-neg_med) >= 2.5:
                                ambiguous = True
                                break
                    if not ambiguous:
                        newly_added.append((e, best_R, best_t))
            for e, R_b, t_b in newly_added:
                if e not in accepted_t2:
                    accepted_t2[e] = _make_clone(tier2_raw[e], R_b, t_b)
                    trusted_R[e] = R_b
            return len(newly_added)

        # Round 1 (Tier-1 triangles only) -> Round 2 (globally-gated Tier-2 propagation)
        # -> iterative planar-only node attach -> final pass
        _run_round1(primary_only=True)
        _run_round1(primary_only=False)
        for _ in range(3):
            if _attach_planar_only_nodes() == 0:
                break
            _run_round1(primary_only=False)

        # Unified triplet consistency audit over filtered_primary ∪ accepted_t2
        combined: Dict[Tuple[int, int], TwoViewGeometry] = dict(filtered_primary)
        combined.update(accepted_t2)
        pruned_t1 = 0
        if not accepted_t2:
            final_stats = stats_p
        else:
            edge_ths = {
                e: (
                    float(self.cfg.max_triplet_rot_err_deg)
                    if e in filtered_primary
                    else max_err_p
                )
                for e in combined
            }
            stats_u = _compute_triplet_stats(
                {e: tvg.R for e, tvg in combined.items()},
                max_triplet_err_deg=self.cfg.max_triplet_rot_err_deg,
                edge_thresholds_deg=edge_ths,
            )

            # Drop weak Tier-2 edges failing unified consistency
            dropped_t2 = False
            for e in list(accepted_t2.keys()):
                ng, nt, _med = stats_u[e]
                cons = float(ng) / float(nt) if nt > 0 else 0.0
                if ng < 1 or cons < min_cons_p:
                    del accepted_t2[e]
                    del combined[e]
                    dropped_t2 = True

            # Poisoned weak-bridge pruning: only drop Tier-1 edge if largest CC size does not shrink
            if accepted_t2:
                if dropped_t2:
                    stats_u = _compute_triplet_stats(
                        {e: tvg.R for e, tvg in combined.items()},
                        max_triplet_err_deg=self.cfg.max_triplet_rot_err_deg,
                        edge_thresholds_deg={k: edge_ths[k] for k in combined},
                    )
                base_max_cc = max(len(c) for c in _connected_components(combined)) if combined else 0
                bad_t1 = []
                for e in filtered_primary:
                    ng_p, nt_p, _med_p = stats_p.get(e, (0, 0, 180.0))
                    if ng_p >= 2 and nt_p >= 2 and (float(ng_p) / float(nt_p)) >= 0.5:
                        # Never let Tier-2 homography edges prune a Tier-1 edge already
                        # strongly supported by calibrated Tier-1 triangles.
                        continue
                    ng, nt, _med = stats_u.get(e, (0, 0, 180.0))
                    if nt >= 2:
                        cons = float(ng) / float(nt)
                        if cons < self.cfg.min_triplet_consistency:
                            bad_t1.append((cons, ng, e))
                bad_t1.sort(key=lambda x: (x[0], x[1]))
                for _cons, _ng, e in bad_t1:
                    trial = {k: v for k, v in combined.items() if k != e}
                    if not trial:
                        continue
                    if max(len(c) for c in _connected_components(trial)) >= base_max_cc:
                        del combined[e]
                        pruned_t1 += 1

            # Recompute final stats only when the edge set actually changed since stats_u
            if not accepted_t2 and pruned_t1 == 0:
                final_stats = stats_p
            elif pruned_t1 > 0:
                final_stats = _compute_triplet_stats(
                    {e: tvg.R for e, tvg in combined.items()},
                    max_triplet_err_deg=self.cfg.max_triplet_rot_err_deg,
                    edge_thresholds_deg={k: edge_ths[k] for k in combined},
                )
            else:
                final_stats = stats_u
        for e, tvg in combined.items():
            ng, nt, med_e = final_stats[e]
            cons_e = float(ng) / float(nt) if nt > 0 else 1.0
            if e in filtered_primary:
                cons_mod = (0.25 + 0.75 * cons_e) if nt >= 2 else 1.0
                w_e = float(tvg.num_inliers) * cons_mod
                rot_w[e] = w_e
                pos_w[e] = w_e
            else:
                if tvg.config_type == "PLANAR":
                    base = float(self.cfg.planar_rot_weight_scale)
                elif tvg.config_type == "PANORAMIC":
                    base = float(self.cfg.panoramic_rot_weight_scale)
                else:
                    base = 0.25
                ang_sharp = math.exp(-((med_e / 3.0) ** 2))
                supp = 0.5 + 0.5 * min(1.0, float(ng) / 3.0)
                conf = base * cons_e * ang_sharp * supp
                rot_w[e] = max(float(tvg.num_inliers) * conf, 1e-3)
                if tvg.config_type == "PLANAR" and float(np.linalg.norm(tvg.t)) > 0.5:
                    pos_w[e] = float(tvg.num_inliers) * min(conf, float(self.cfg.planar_pos_weight_scale))
                else:
                    pos_w[e] = 0.0

        kept_primary = {e: tvg for e, tvg in combined.items() if e in filtered_primary}
        return combined, kept_primary, rot_w, pos_w, pruned_t1

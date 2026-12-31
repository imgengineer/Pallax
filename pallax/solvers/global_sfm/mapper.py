"""GlobalSfMMapper orchestrator and multi-component global reconstruction."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple, Union

import jax
import numpy as np

import pallax.solvers.global_sfm as _gsfm_pkg
from pallax.kernels.buckets import bucket_size, camera_bucket_size
from pallax.kernels.compilation import pallax_jit
from pallax.solvers._common import (
    _dedup_2d3d_votes,
    _eval_filter_obs_metrics_gpu,
    _extract_track_rgb_colors,
    _run_validated_ba,
)
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import (
    Camera,
    unproject_keypoints_chunked,
)
from pallax.config import PnPConfig
from pallax.features.sift import ImageFeatures, ImageMeta
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np
from pallax.geometry.pnp import estimate_absolute_pose
from pallax.solvers.rig import (
    RigSpec,
    estimate_rig_metric_scale,
    group_rig_frames,
    run_rig_bundle_adjustment_on_reconstruction,
)
from pallax.kernels.runtime import batch_project_observations
from pallax.geometry.triangulation import triangulate_multiview_dlt
from pallax.geometry.two_view import (
    TwoViewGeometry,
    _get_camera_focal,
    calibrate_focal_lengths_from_fundamental,
    decompose_homography_matrix,
    recover_relative_poses,
)
from .planar import _PlanarEdgesMixin
from .solvers import (
    GlobalSfMConfig,
    _align_sim3_robust,
    _compute_triplet_stats,
    _connected_components,
    _rot_err_deg_np,
    solve_global_positions_gpu,
)
from .tracks import (
    _TrackCSR,
    _build_consistent_tracks,
    _csr_to_tracks,
    _empty_track_csr,
    _extend_tracks_conflict_free,
    _select_positioning_tracks,
    _tracks_to_csr,
)


@pallax_jit
def _batched_multiview_triangulate(Rs_v, ts_v, uvs_v, mask_v):
    return jax.vmap(triangulate_multiview_dlt)(Rs_v, ts_v, uvs_v, mask_v)


@pallax_jit
def _batched_multiview_triangulate_indexed(Rs_all, ts_all, img_idx, uvs_v, mask_v):
    """Gather camera poses on-device per track observation (cuts triangulation H2D >4.3x)."""
    return jax.vmap(triangulate_multiview_dlt)(Rs_all[img_idx], ts_all[img_idx], uvs_v, mask_v)


class GlobalSfMMapper(_PlanarEdgesMixin):
    """COLMAP 4.x / Paper-Exact GLOMAP Global SfM Mapper in pure JAX CUDA."""

    def __init__(
        self,
        cameras: Dict[int, Camera],
        image_metas: Dict[int, ImageMeta],
        features: Dict[int, ImageFeatures],
        two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
        config: GlobalSfMConfig | None = None,
        pose_priors: Optional[Dict[int, np.ndarray]] = None,
        pose_prior_weights: Optional[Dict[int, Union[float, np.ndarray]]] = None,
        gravity_dirs: Optional[Dict[int, np.ndarray]] = None,
        gravity_weights: Optional[Dict[int, float]] = None,
        rig_specs: Optional[List[RigSpec]] = None,
        refine_rig_extrinsics: bool = True,
    ) -> None:
        self.cfg = config or GlobalSfMConfig()
        self.cameras: Dict[int, Camera] = {
            cid: Camera(c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length)
            for cid, c in cameras.items()
        }
        self.image_metas = image_metas
        self.features = features
        # Canonicalize all pair keys to (min(i, j), max(i, j)), inverting transforms when i > j
        canon_tvgs: Dict[Tuple[int, int], TwoViewGeometry] = {}
        for (i_raw, j_raw), tvg in two_view_geoms.items():
            i_k, j_k = int(i_raw), int(j_raw)
            if i_k == j_k:
                continue
            if i_k < j_k:
                key = (i_k, j_k)
                cand = tvg
            else:
                key = (j_k, i_k)
                R_inv = tvg.R.T.copy() if tvg.R is not None else None
                t_inv = (
                    -(tvg.R.T @ tvg.t)
                    if (tvg.R is not None and tvg.t is not None)
                    else None
                )
                H_inv = None
                if tvg.H is not None and np.all(np.isfinite(tvg.H)):
                    try:
                        if abs(float(np.linalg.det(tvg.H))) > 1e-15:
                            H_inv = np.linalg.inv(tvg.H)
                    except np.linalg.LinAlgError:
                        H_inv = None
                in_m = (
                    tvg.inlier_matches[:, ::-1].copy()
                    if tvg.inlier_matches.ndim == 2 and tvg.inlier_matches.shape[1] == 2
                    else tvg.inlier_matches
                )
                cand = TwoViewGeometry(
                    config_type=tvg.config_type,
                    E=tvg.E.T.copy() if tvg.E is not None else None,
                    F=tvg.F.T.copy() if tvg.F is not None else None,
                    H=H_inv,
                    R=R_inv,
                    t=t_inv,
                    inlier_matches=in_m,
                    inlier_mask=tvg.inlier_mask,
                    num_inliers=tvg.num_inliers,
                    homography_inliers=tvg.homography_inliers,
                    median_tri_angle_deg=tvg.median_tri_angle_deg,
                )
            prev = canon_tvgs.get(key)
            if prev is None or cand.num_inliers > prev.num_inliers:
                canon_tvgs[key] = cand
        self.two_view_geoms = recover_relative_poses(cameras, image_metas, features, canon_tvgs)
        self.rig_specs: List[RigSpec] = list(rig_specs) if rig_specs else []
        self.refine_rig_extrinsics: bool = bool(refine_rig_extrinsics)
        self.pose_priors: Dict[int, np.ndarray] = {}
        if pose_priors:
            for k, v in pose_priors.items():
                arr = np.asarray(v, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(arr)):
                    self.pose_priors[int(k)] = arr
        self.pose_prior_weights: Dict[int, np.ndarray] = {}
        if pose_prior_weights:
            for k, v in pose_prior_weights.items():
                arr = np.asarray(v, dtype=np.float64)
                w3 = np.full(3, float(arr), dtype=np.float64) if arr.ndim == 0 else arr.reshape(3)
                if np.all(np.isfinite(w3)):
                    self.pose_prior_weights[int(k)] = np.maximum(w3, 0.0)
        self.gravity_dirs: Dict[int, np.ndarray] = {}
        if gravity_dirs:
            for k, v in gravity_dirs.items():
                arr = np.asarray(v, dtype=np.float64).reshape(3)
                n_g = float(np.linalg.norm(arr))
                if np.all(np.isfinite(arr)) and n_g > 1e-8:
                    self.gravity_dirs[int(k)] = arr / n_g
        self.gravity_weights: Dict[int, float] = {}
        if gravity_weights:
            for k, v in gravity_weights.items():
                fv = float(v)
                if np.isfinite(fv) and fv >= 0.0:
                    self.gravity_weights[int(k)] = fv
        self._edge_rot_weights: Dict[Tuple[int, int], float] = {}
        self._edge_pos_weights: Dict[Tuple[int, int], float] = {}
        self._primary_edges: Dict[Tuple[int, int], TwoViewGeometry] = {}
        self._accepted_planar_edges: Dict[Tuple[int, int], TwoViewGeometry] = {}
        self._last_pruned_tier1: int = 0
        self._tier1_rot_cache: Dict[Tuple[int, ...], Dict[int, np.ndarray]] = {}

    def _prepare_view_graph(
        self,
    ) -> Tuple[Dict[Tuple[int, int], TwoViewGeometry], Dict[Tuple[int, int], TwoViewGeometry], List[List[int]]]:
        def _has_valid_rot(tvg: TwoViewGeometry) -> bool:
            if tvg.R is None:
                return False
            R_arr = np.asarray(tvg.R)
            return R_arr.shape == (3, 3) and bool(np.all(np.isfinite(R_arr)))

        _INVALID_CONFIGS = ("UNDEFINED", "DEGENERATE", "WATERMARK", "MULTIPLE")
        cal_edges = {
            (i, j): tvg
            for (i, j), tvg in self.two_view_geoms.items()
            if tvg.config_type in ("CALIBRATED", "UNCALIBRATED")
            and tvg.num_inliers >= self.cfg.min_pair_inliers
            and _has_valid_rot(tvg)
        }
        if not cal_edges:
            cal_edges = {
                (i, j): tvg
                for (i, j), tvg in self.two_view_geoms.items()
                if tvg.config_type not in _INVALID_CONFIGS
                and tvg.num_inliers >= self.cfg.min_pair_inliers
                and _has_valid_rot(tvg)
            }
        if not cal_edges:
            raise RuntimeError("GlobalSfM: no valid two-view edges available.")

        stats_cal = _compute_triplet_stats(
            {e: tvg.R for e, tvg in cal_edges.items()},
            max_triplet_err_deg=self.cfg.max_triplet_rot_err_deg,
        )
        filtered_primary = {
            e: tvg
            for e, tvg in cal_edges.items()
            if stats_cal[e][1] < 2
            or (float(stats_cal[e][0]) / float(stats_cal[e][1])) >= self.cfg.min_triplet_consistency
        }
        if not filtered_primary:
            filtered_primary = dict(cal_edges)
        stats_primary_reuse = stats_cal if len(filtered_primary) == len(cal_edges) else None

        if self.cfg.use_planar_rotations:
            filtered_edges, kept_primary, rot_w, pos_w, pruned_t1 = self._integrate_planar_edges(
                filtered_primary, stats_primary=stats_primary_reuse
            )
            self._edge_rot_weights = rot_w
            self._edge_pos_weights = pos_w
            self._primary_edges = kept_primary
            self._accepted_planar_edges = {
                e: tvg for e, tvg in filtered_edges.items() if e not in kept_primary
            }
            self._last_pruned_tier1 = pruned_t1
        else:
            filtered_edges = filtered_primary
            self._edge_rot_weights = {e: float(tvg.num_inliers) for e, tvg in filtered_edges.items()}
            self._edge_pos_weights = {e: float(tvg.num_inliers) for e, tvg in filtered_edges.items()}
            self._primary_edges = dict(filtered_edges)
            self._accepted_planar_edges = {}
            self._last_pruned_tier1 = 0

        # Native GLOMAP multi-camera rig constraints: inject known intra-frame rigid
        # relative poses (R_ba, t_ba) directly into the view graph so even zero-overlap
        # multi-camera rig sensors connect in one unified global component!
        if self.rig_specs:
            info_map = {iid: (m.name, m.camera_id) for iid, m in self.image_metas.items()}
            _img_to_rig, frames = group_rig_frames(info_map, self.rig_specs)
            for (r_idx, _fkey), smap in sorted(frames.items()):
                rig = self.rig_specs[r_idx]
                s_items = sorted(smap.items())
                for a_pos in range(len(s_items)):
                    sa, iida = s_items[a_pos]
                    spec_a = rig.cameras[sa]
                    if not spec_a.has_extrinsics:
                        continue
                    for b_pos in range(a_pos + 1, len(s_items)):
                        sb, iidb = s_items[b_pos]
                        spec_b = rig.cameras[sb]
                        if not spec_b.has_extrinsics:
                            continue
                        # Canonical pair ordering (u < v)
                        if iida < iidb:
                            u_id, v_id = iida, iidb
                            Ra, ta, Rb, tb = spec_a.rel_R, spec_a.rel_t, spec_b.rel_R, spec_b.rel_t
                        else:
                            u_id, v_id = iidb, iida
                            Ra, ta, Rb, tb = spec_b.rel_R, spec_b.rel_t, spec_a.rel_R, spec_a.rel_t
                        R_vu = Rb @ Ra.T
                        t_vu = tb - R_vu @ ta
                        tn = float(np.linalg.norm(t_vu))
                        t_unit = (t_vu / tn) if tn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        existing = filtered_edges.get((u_id, v_id)) or self.two_view_geoms.get((u_id, v_id))
                        in_m = (
                            existing.inlier_matches
                            if existing is not None
                            else np.zeros((0, 2), dtype=np.int32)
                        )
                        rig_w = max(500, int(existing.num_inliers) if existing is not None else 500)
                        rig_tvg = TwoViewGeometry(
                            config_type="CALIBRATED",
                            E=existing.E if existing is not None else np.eye(3),
                            F=existing.F if existing is not None else np.eye(3),
                            H=existing.H if existing is not None else np.eye(3),
                            R=R_vu,
                            t=t_unit,
                            inlier_matches=in_m,
                            inlier_mask=np.ones((in_m.shape[0],), dtype=bool),
                            num_inliers=rig_w,
                            homography_inliers=0,
                            median_tri_angle_deg=15.0,
                        )
                        filtered_edges.pop((v_id, u_id), None)
                        self._primary_edges.pop((v_id, u_id), None)
                        self._edge_rot_weights.pop((v_id, u_id), None)
                        self._edge_pos_weights.pop((v_id, u_id), None)
                        filtered_edges[(u_id, v_id)] = rig_tvg
                        self._primary_edges[(u_id, v_id)] = rig_tvg
                        self._edge_rot_weights[(u_id, v_id)] = float(rig_w)
                        self._edge_pos_weights[(u_id, v_id)] = float(rig_w)

        comps = _connected_components(filtered_edges)
        return cal_edges, filtered_edges, comps

    def _self_calibrate_component_edges(
        self,
        comp_ids: List[int],
        comp_set: Set[int],
        filtered_edges: Dict[Tuple[int, int], TwoViewGeometry],
        local_cameras: Dict[int, Camera],
        verbose: bool,
    ) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
        """Self-calibrate uncalibrated cameras from F and re-decompose affected edges."""
        uncal_cids = {
            self.image_metas[iid].camera_id
            for iid in comp_ids
            if not local_cameras[self.image_metas[iid].camera_id].prior_focal_length
        }
        re_decomposed_edges: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        if not uncal_cids:
            return re_decomposed_edges
        f_before = {cid: _get_camera_focal(local_cameras[cid]) for cid in uncal_cids}
        pair_f = {
            (i, j): {
                "F": tvg.F,
                "num_inliers": tvg.num_inliers,
                "h_ratio": tvg.homography_inliers / float(max(tvg.num_inliers, 1)),
            }
            for (i, j), tvg in filtered_edges.items()
            if i in comp_set and j in comp_set and tvg.F is not None
        }
        cal_upd = calibrate_focal_lengths_from_fundamental(
            local_cameras, self.image_metas, pair_f, verbose=verbose
        )
        changed_cids = {
            cid
            for cid, f_new in cal_upd.items()
            if abs(f_new - f_before[cid]) / max(f_before[cid], 1e-6) > 0.05
        }
        if not changed_cids:
            return re_decomposed_edges
        ess_to_redecomp: Dict[Tuple[int, int], TwoViewGeometry] = {}
        planar_to_redecomp: Dict[Tuple[int, int], TwoViewGeometry] = {}
        for (i, j), tvg in filtered_edges.items():
            if i not in comp_set or j not in comp_set:
                continue
            c1 = self.image_metas[i].camera_id
            c2 = self.image_metas[j].camera_id
            if (c1 not in changed_cids and c2 not in changed_cids) or tvg.inlier_matches.shape[0] < 8:
                continue
            if tvg.config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC"):
                if tvg.H is not None:
                    planar_to_redecomp[(i, j)] = tvg
            elif tvg.F is not None:
                ess_to_redecomp[(i, j)] = replace(tvg, R=None, t=None, E=None)

        if ess_to_redecomp:
            recovered = recover_relative_poses(
                local_cameras, self.image_metas, self.features, ess_to_redecomp
            )
            for edge, g_rec in recovered.items():
                if (
                    g_rec.R is not None
                    and g_rec.t is not None
                    and bool(np.all(np.isfinite(g_rec.R)) and np.all(np.isfinite(g_rec.t)))
                ):
                    re_decomposed_edges[edge] = (
                        np.asarray(g_rec.R, dtype=np.float64),
                        np.asarray(g_rec.t, dtype=np.float64),
                    )

        if planar_to_redecomp:
            p_imgs = sorted({iid for e in planar_to_redecomp for iid in e})
            K_map, uv_cache = self._unproject_image_subset(p_imgs, local_cameras)

            for (i, j), tvg in planar_to_redecomp.items():
                c1 = self.image_metas[i].camera_id
                c2 = self.image_metas[j].camera_id
                m = tvg.inlier_matches
                is_pano = tvg.config_type == "PANORAMIC"
                h_cands = decompose_homography_matrix(
                    tvg.H,
                    K_map[c1],
                    K_map[c2],
                    uv_cache[i][m[:, 0]],
                    uv_cache[j][m[:, 1]],
                    is_panoramic=is_pano,
                )
                if h_cands:
                    if tvg.R is not None and bool(np.all(np.isfinite(tvg.R))):
                        best_hc = min(h_cands, key=lambda c: _rot_err_deg_np(c[0], tvg.R))
                        if _rot_err_deg_np(best_hc[0], tvg.R) < 15.0:
                            re_decomposed_edges[(i, j)] = (
                                best_hc[0],
                                np.zeros(3, dtype=np.float64) if is_pano else best_hc[1],
                            )
                    else:
                        re_decomposed_edges[(i, j)] = (
                            h_cands[0][0],
                            np.zeros(3, dtype=np.float64) if is_pano else h_cands[0][1],
                        )
        return re_decomposed_edges

    def _unproject_image_subset(
        self,
        img_ids: List[int],
        cameras: Dict[int, Camera],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Unproject keypoints for a subset of images and return ``(K_map, uv_cache)``."""
        cam_u_np = {cid: np.asarray(c.to_unified(), dtype=np.float64) for cid, c in cameras.items()}
        K_map = {
            cid: np.array([[u[0], 0.0, u[2]], [0.0, u[1], u[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
            for cid, u in cam_u_np.items()
        }
        p_cids = sorted({self.image_metas[iid].camera_id for iid in img_ids})
        cid_to_idx_p = {cid: k for k, cid in enumerate(p_cids)}
        cam_u_arr_p = (
            np.stack([cam_u_np[cid] for cid in p_cids], axis=0)
            if p_cids
            else np.zeros((0, 17), dtype=np.float64)
        )
        kp_parts_p: List[np.ndarray] = []
        cidx_parts_p: List[np.ndarray] = []
        n_kps: List[int] = []
        for iid in img_ids:
            kpts = self.features[iid].keypoints[:, :2].astype(np.float64, copy=False)
            n_kp = int(kpts.shape[0])
            n_kps.append(n_kp)
            if n_kp > 0:
                kp_parts_p.append(kpts)
                cidx_parts_p.append(
                    np.full(n_kp, cid_to_idx_p[self.image_metas[iid].camera_id], dtype=np.int32)
                )
        if kp_parts_p:
            uv_flat_p = unproject_keypoints_chunked(
                np.concatenate(kp_parts_p, axis=0),
                np.concatenate(cidx_parts_p, axis=0),
                cam_u_arr_p,
                np_dtype=np.float64,
            )
        else:
            uv_flat_p = np.zeros((0, 2), dtype=np.float64)
        uv_cache: Dict[int, np.ndarray] = {}
        off_p = 0
        for idx, iid in enumerate(img_ids):
            n_kp = n_kps[idx]
            uv_cache[iid] = uv_flat_p[off_p : off_p + n_kp]
            off_p += n_kp
        return K_map, uv_cache

    @staticmethod
    def _unproject_component_images(
        kp_counts: np.ndarray,
        all_kpts_xy: np.ndarray,
        cam_u_arr: np.ndarray,
        img_cam_indices: np.ndarray,
    ) -> np.ndarray:
        """Unproject all component keypoints into normalized rays in VRAM-bounded 1D GPU chunks."""
        if all_kpts_xy.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64)
        cam_idx_flat = np.repeat(img_cam_indices.astype(np.int32, copy=False), kp_counts)
        return unproject_keypoints_chunked(
            all_kpts_xy,
            cam_idx_flat,
            cam_u_arr,
            np_dtype=np.float64,
        )

    def _solve_component_positions(
        self,
        N: int,
        Rs: np.ndarray,
        tracks: List[Dict[int, int]],
        comp_ids: List[int],
        id_to_idx: Dict[int, int],
        all_uvs: np.ndarray,
        kp_offsets: np.ndarray,
        pos_edge_i: Optional[np.ndarray],
        pos_edge_j: Optional[np.ndarray],
        pos_t_ij: Optional[np.ndarray],
        pos_w_edges: Optional[np.ndarray],
        prior_pos_comp: np.ndarray,
        prior_w_ba_comp: np.ndarray,
        prior_indices: List[int],
        mean_focal: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve global camera positions (joint camera+point or legacy BATA) with pose-prior alignment."""
        num_priors = len(prior_indices)
        if self.cfg.skip_global_positioning:
            if num_priors != N:
                raise ValueError("Skipping global positioning requires position priors for every image")
            Cs = prior_pos_comp.copy()
            # Align the rotation graph's free world orientation to the supplied baselines.
            if pos_edge_i is None:
                raise ValueError("Aligning position priors requires translational edges")
            delta = Cs[pos_edge_j] - Cs[pos_edge_i]
            delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
            directions = -np.einsum("eji,ej->ei", Rs[pos_edge_j], pos_t_ij)
            U, _, Vt = np.linalg.svd((delta * pos_w_edges[:, None]).T @ directions)
            U[:, -1] *= np.linalg.det(U @ Vt)
            Rs = Rs @ (U @ Vt).T
        elif self.cfg.use_joint_positioning:
            pos_tracks = _select_positioning_tracks(
                [tr for tr in tracks if len(tr) >= self.cfg.min_positioning_views],
                comp_ids, self.cfg.max_positioning_tracks,
            )
            if not pos_tracks:
                raise RuntimeError("GlobalSfM: no tracks with enough views for positioning")
            pos_csr = _tracks_to_csr(pos_tracks, id_to_idx)
            p_oi_arr = pos_csr.obs_img
            p_op_arr = np.repeat(
                np.arange(pos_csr.num_tracks, dtype=np.int32), np.diff(pos_csr.starts)
            )
            p_uv_arr = all_uvs[kp_offsets[p_oi_arr] + pos_csr.obs_kidx]

            prior_weights = np.array([
                1.0 if self.cameras[self.image_metas[i].camera_id].prior_focal_length else 0.5
                for i in comp_ids
            ])
            # A rigid baseline can be the only connection between cameras without overlapping views.
            solve_options = {
                "edge_i": pos_edge_i,
                "edge_j": pos_edge_j,
                "t_ij": pos_t_ij,
                "edge_weights": pos_w_edges,
                "cc_weight_ratio": self.cfg.joint_pos_cc_weight or (0.25 if self.rig_specs else 0.0),
                "observation_weights": prior_weights[p_oi_arr],
                "random_seed": self.cfg.random_seed,
                "loss_function_scale": self.cfg.gp_loss_function_scale,
                "bata_iters": self.cfg.joint_pos_bata_iters,
                "lm_iters": self.cfg.joint_pos_lm_iters,
                "cauchy_scale": self.cfg.joint_pos_cauchy_scale,
                "bata_huber_scale": self.cfg.pos_avg_huber_scale,
            }
            if self.rig_specs and not self.cfg.joint_pos_bata_iters and pos_edge_i is not None:
                # Disjoint sensor tracks have independent gauges. Tie them with the known
                # rig directions via Stage-A BATA and immediately refine scales in ONE GPU call.
                solve_options = solve_options | {"bata_iters": 50, "optimize_scales": True}
            Cs, Xs_pos = _gsfm_pkg.solve_global_positioning_joint_gpu(
                N, Rs, p_oi_arr, p_op_arr, p_uv_arr, pos_csr.num_tracks, **solve_options,
            )

            # Align gauge-free global frame to metric pose-prior frame & refine with priors
            if num_priors >= 2:
                p_idx_arr = np.array(prior_indices, dtype=np.int32)
                p_w_scalar = np.mean(prior_w_ba_comp[p_idx_arr], axis=-1)
                s_al, R_al, t_al = _align_sim3_robust(
                    Cs[p_idx_arr], prior_pos_comp[p_idx_arr], weights=p_w_scalar
                )
                Rs = np.einsum("nij,kj->nik", Rs, R_al)  # R_i <- R_i @ R_al^T
                Cs = (s_al * (R_al @ Cs.T)).T + t_al[None, :]
                Xs_pos = (s_al * (R_al @ Xs_pos.T)).T + t_al[None, :]
                prior_w_ang = prior_w_ba_comp / mean_focal
                prior_solve_opts = solve_options | {"bata_iters": self.cfg.joint_pos_bata_iters}
                Cs, Xs_pos = _gsfm_pkg.solve_global_positioning_joint_gpu(
                    N, Rs, p_oi_arr, p_op_arr, p_uv_arr, pos_csr.num_tracks,
                    pose_prior_positions=prior_pos_comp,
                    pose_prior_weights=prior_w_ang,
                    C_init=Cs,
                    X_init=Xs_pos,
                    **prior_solve_opts,
                )
            elif num_priors == 1:
                p0 = prior_indices[0]
                Cs = Cs + (prior_pos_comp[p0] - Cs[p0])[None, :]
        else:
            if pos_edge_i is None or pos_edge_j is None or pos_t_ij is None or pos_w_edges is None:
                raise RuntimeError("GlobalSfM: no translational edges available for legacy BATA.")
            Cs = solve_global_positions_gpu(
                N,
                pos_edge_i,
                pos_edge_j,
                Rs,
                pos_t_ij,
                edge_weights=pos_w_edges,
                num_iters=self.cfg.pos_avg_iters,
                huber_scale=self.cfg.pos_avg_huber_scale,
            )
            if num_priors >= 2:
                p_idx_arr = np.array(prior_indices, dtype=np.int32)
                p_w_scalar = np.mean(prior_w_ba_comp[p_idx_arr], axis=-1)
                s_al, R_al, t_al = _align_sim3_robust(
                    Cs[p_idx_arr], prior_pos_comp[p_idx_arr], weights=p_w_scalar
                )
                Rs = np.einsum("nij,kj->nik", Rs, R_al)
                Cs = (s_al * (R_al @ Cs.T)).T + t_al[None, :]
            elif num_priors == 1:
                p0 = prior_indices[0]
                Cs = Cs + (prior_pos_comp[p0] - Cs[p0])[None, :]

        if not num_priors:
            # Remove the arbitrary translation and scale before triangulation and BA.
            centers = np.sort(Cs, axis=0)
            trim = int(0.1 * N)
            inner = centers[trim:N - trim]
            extent = np.linalg.norm(inner[-1] - inner[0])
            if not np.isfinite(extent) or extent < 1e-12:
                raise RuntimeError("GlobalSfM: degenerate camera centers")
            Cs = (Cs - inner.mean(axis=0)) * (10.0 / extent)
        ts = -np.einsum("nij,nj->ni", Rs, Cs)  # t_i = -R_i @ C_i
        return Rs, Cs, ts

    @staticmethod
    def _triangulate_tracks_csr(
        Rs_cur: np.ndarray,
        ts_cur: np.ndarray,
        all_uvs_cur: np.ndarray,
        csr: _TrackCSR,
        kp_offsets: np.ndarray,
        *,
        max_len: int = 16,
        tri_chunk: int = 32768,
    ) -> np.ndarray:
        """Chunked GPU multi-view DLT triangulation over CSR tracks (pose-indexed, double-buffered)."""
        t_num = csr.num_tracks
        if t_num == 0:
            return np.zeros((0, 3), dtype=np.float64)

        N_cam = int(Rs_cur.shape[0])
        N_b = camera_bucket_size(max(N_cam, 1))
        Rs_pad = np.broadcast_to(np.eye(3, dtype=np.float64), (N_b, 3, 3)).copy()
        Rs_pad[:N_cam] = Rs_cur
        ts_pad = np.zeros((N_b, 3), dtype=np.float64)
        ts_pad[:N_cam] = ts_cur
        Rs_j, ts_j = jax.device_put((Rs_pad, ts_pad))

        out_pts = np.empty((t_num, 3), dtype=np.float64)
        pending = None
        for s0 in range(0, t_num, tri_chunk):
            s1 = min(s0 + tri_chunk, t_num)
            t_c = s1 - s0
            T_bc = tri_chunk if t_c == tri_chunk else bucket_size(t_c, min_bucket=1024)
            img_idx_v = np.zeros((T_bc, max_len), dtype=np.int32)
            uvs_v = np.zeros((T_bc, max_len, 2), dtype=np.float64)
            mask_v = np.zeros((T_bc, max_len), dtype=np.float64)

            o0 = int(csr.starts[s0])
            o1 = int(csr.starts[s1])
            if o1 > o0:
                lens = np.diff(csr.starts[s0 : s1 + 1])
                local_t = np.repeat(np.arange(t_c, dtype=np.int32), lens)
                slot = np.arange(o1 - o0, dtype=np.int64) - np.repeat(
                    csr.starts[s0:s1] - o0, lens
                )
                keep = slot < max_len
                lt = local_t[keep]
                sl = slot[keep]
                oi = csr.obs_img[o0:o1][keep]
                ok = csr.obs_kidx[o0:o1][keep]
                img_idx_v[lt, sl] = oi
                uvs_v[lt, sl] = all_uvs_cur[kp_offsets[oi] + ok]
                mask_v[lt, sl] = 1.0

            img_idx_j, uvs_j, mask_j = jax.device_put((img_idx_v, uvs_v, mask_v))
            cur_fut = _batched_multiview_triangulate_indexed(Rs_j, ts_j, img_idx_j, uvs_j, mask_j)
            if pending is not None:
                p_fut, ps0, ps1, pt_c = pending
                out_pts[ps0:ps1] = np.asarray(jax.device_get(p_fut), dtype=np.float64)[:pt_c]
            pending = (cur_fut, s0, s1, t_c)
        if pending is not None:
            p_fut, ps0, ps1, pt_c = pending
            out_pts[ps0:ps1] = np.asarray(jax.device_get(p_fut), dtype=np.float64)[:pt_c]
        return out_pts

    def _filter_tracks_csr(
        self,
        Rs_cur: np.ndarray,
        ts_cur: np.ndarray,
        pts_cur: np.ndarray,
        csr: _TrackCSR,
        max_err: float,
        all_kpts_xy: np.ndarray,
        kp_offsets: np.ndarray,
        cam_u_arr: np.ndarray,
        img_cam_indices: np.ndarray,
    ) -> Tuple[np.ndarray, _TrackCSR]:
        """Vectorized cheirality, reprojection error, and triangulation-angle track filter."""
        T_num_c = csr.num_tracks
        if T_num_c == 0 or pts_cur.shape[0] == 0 or csr.num_obs == 0:
            return np.zeros((0, 3), dtype=np.float64), _empty_track_csr()
        Cs_cur = -np.einsum("nji,nj->ni", Rs_cur, ts_cur)
        cam_span = float(np.max(np.linalg.norm(Cs_cur - np.mean(Cs_cur, axis=0, keepdims=True), axis=-1)))
        max_z = max(1e3, 200.0 * max(cam_span, 1.0))
        img_cu = cam_u_arr[img_cam_indices]
        min_ang = float(np.radians(self.cfg.tri_min_angle_deg))
        cos_min_ang = float(np.cos(min_ang))

        obs_i_arr = csr.obs_img
        obs_p_arr = np.repeat(np.arange(T_num_c, dtype=np.int32), np.diff(csr.starts))
        obs_kidx_arr = csr.obs_kidx
        obs_xy_arr = all_kpts_xy[kp_offsets[obs_i_arr] + obs_kidx_arr]

        bad_obs, definitely_bad, borderline = _eval_filter_obs_metrics_gpu(
            Rs_cur,
            ts_cur,
            img_cu,
            pts_cur,
            obs_i_arr,
            obs_p_arr,
            obs_xy_arr,
            float(max_err * max_err),
            cos_min_ang,
            max_z=max_z,
            drop_bad_ray_obs=True,
        )
        obs_ok = ~bad_obs
        if not np.any(obs_ok):
            return np.zeros((0, 3), dtype=np.float64), _empty_track_csr()

        ok_p = obs_p_arr[obs_ok]
        ok_i = obs_i_arr[obs_ok]
        ok_kidx = obs_kidx_arr[obs_ok]
        cnt = np.bincount(ok_p, minlength=T_num_c)

        pass_mask = (~definitely_bad) & (~borderline)
        borderline_idx = np.nonzero(borderline)[0]
        if borderline_idx.size > 0:
            starts = np.zeros(T_num_c + 1, dtype=np.int64)
            starts[1:] = np.cumsum(cnt)
            for p_idx in borderline_idx:
                s0, s1 = int(starts[p_idx]), int(starts[p_idx + 1])
                rmat = pts_cur[p_idx][None, :] - Cs_cur[ok_i[s0:s1]]
                rn = np.linalg.norm(rmat, axis=-1, keepdims=True)
                rmat = rmat / np.maximum(rn, 1e-12)
                if float(np.min(rmat @ rmat.T)) <= cos_min_ang:
                    pass_mask[p_idx] = True

        kept_idx = np.nonzero(pass_mask)[0]
        if kept_idx.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64), _empty_track_csr()
        keep_obs = pass_mask[ok_p]
        kept_starts = np.zeros(kept_idx.shape[0] + 1, dtype=np.int64)
        kept_starts[1:] = np.cumsum(cnt[kept_idx])
        return pts_cur[kept_idx], _TrackCSR(kept_starts, ok_i[keep_obs], ok_kidx[keep_obs])

    @staticmethod
    def _pack_and_run_ba(
        Rs_c: np.ndarray,
        ts_c: np.ndarray,
        pts_c: np.ndarray,
        csr_c: _TrackCSR,
        ba_cfg,
        cam_list: List[Camera],
        img_cam_indices: np.ndarray,
        all_kpts_xy: np.ndarray,
        kp_offsets: np.ndarray,
        cam_u_arr: np.ndarray,
        ba_prior_pos: Optional[np.ndarray],
        ba_prior_w: Optional[np.ndarray],
    ):
        """Pack CSR tracks into flat arrays, execute GPU BA, and sync refined cameras."""
        o_i = csr_c.obs_img
        o_p = (
            np.repeat(np.arange(csr_c.num_tracks, dtype=np.int32), np.diff(csr_c.starts))
            if csr_c.num_tracks > 0
            else np.zeros((0,), dtype=np.int32)
        )
        o_xy = all_kpts_xy[kp_offsets[o_i] + csr_c.obs_kidx]
        res, finite_ok, refined_params = _run_validated_ba(
            Rs_c,
            ts_c,
            pts_c,
            cam_list,
            img_cam_indices,
            o_i,
            o_p,
            o_xy,
            ba_cfg,
            pose_prior_positions=ba_prior_pos,
            pose_prior_weights=ba_prior_w,
            ba_fn=run_bundle_adjustment,
        )
        if not finite_ok:
            return replace(res, Rs=Rs_c.copy(), ts=ts_c.copy(), pts3d=pts_c.copy())
        if refined_params is not None:
            for ci, cam in enumerate(cam_list):
                cam.params = refined_params[ci]
            cam_u_arr[:] = np.stack([c.to_unified() for c in cam_list], axis=0)
        return res

    def _relocalize_weak_cameras(
        self,
        Rs_cur: np.ndarray,
        ts_cur: np.ndarray,
        pts_cur: np.ndarray,
        csr_cur: _TrackCSR,
        comp_ids: List[int],
        comp_set: Set[int],
        id_to_idx: Dict[int, int],
        all_comp_edges: Dict[Tuple[int, int], TwoViewGeometry],
        all_kpts_xy: np.ndarray,
        kp_counts: np.ndarray,
        kp_offsets: np.ndarray,
        cam_list: List[Camera],
        cam_u_arr: np.ndarray,
        img_cam_indices: np.ndarray,
        verbose: bool,
    ) -> Tuple[np.ndarray, np.ndarray, _TrackCSR, int]:
        """PnP re-localize any poorly anchored or high-residual camera against global 3D points."""
        N = len(comp_ids)
        if N < 4 or pts_cur.shape[0] < 12 or csr_cur.num_tracks == 0 or csr_cur.num_obs == 0:
            return Rs_cur, ts_cur, csr_cur, 0

        obs_i_arr = csr_cur.obs_img
        obs_p_arr = np.repeat(np.arange(csr_cur.num_tracks, dtype=np.int32), np.diff(csr_cur.starts))
        obs_k_arr = csr_cur.obs_kidx
        obs_xy_arr = all_kpts_xy[kp_offsets[obs_i_arr] + obs_k_arr]
        img_cu = cam_u_arr[img_cam_indices]
        proj_c, z_c = batch_project_observations(
            Rs_cur, ts_cur, img_cu, pts_cur, obs_i_arr, obs_p_arr
        )
        errs_c = np.linalg.norm(proj_c - obs_xy_arr, axis=-1)
        good_c = (z_c > 1e-4) & np.isfinite(errs_c)

        rot_adj: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
        for (ei, ej), tvg in all_comp_edges.items():
            if (
                ei in comp_set
                and ej in comp_set
                and tvg.config_type == "CALIBRATED"
                and tvg.R is not None
                and np.all(np.isfinite(tvg.R))
            ):
                ii, jj = id_to_idx[ei], id_to_idx[ej]
                # R_j ~ R_rel @ R_i  =>  R_i_pred = R_rel^T @ R_j, R_j_pred = R_rel @ R_i
                rot_adj[ii].append((jj, tvg.R.T))
                rot_adj[jj].append((ii, tvg.R))

        def _med_nb_rot_err(cam_idx: int, R_cand: np.ndarray, Rs_ref: np.ndarray) -> float:
            nbs = rot_adj.get(cam_idx)
            if not nbs or len(nbs) < 3:
                return 0.0
            r_errs = [
                _rot_err_deg_np(R_cand, R_dir @ Rs_ref[nb_idx]) for nb_idx, R_dir in nbs
            ]
            return float(np.median(r_errs))

        good_obs_i = obs_i_arr[good_c]
        good_errs = errs_c[good_c]
        cam_counts = np.bincount(good_obs_i, minlength=N)
        err_order = np.argsort(good_obs_i, kind="stable")
        sorted_good_errs = good_errs[err_order]
        cam_err_starts = np.zeros(N + 1, dtype=np.int64)
        cam_err_starts[1:] = np.cumsum(cam_counts)

        med_obs = float(np.median(cam_counts)) if N > 0 else 0.0
        min_obs_th = min(50, max(20, int(0.25 * med_obs)))
        flagged: List[int] = []
        cam_rot_err0: Dict[int, float] = {}
        for idx in range(N):
            c_err = sorted_good_errs[cam_err_starts[idx] : cam_err_starts[idx + 1]]
            med_err = float(np.median(c_err)) if c_err.size else 999.0
            rot_err0 = _med_nb_rot_err(idx, Rs_cur[idx], Rs_cur)
            if int(cam_counts[idx]) < min_obs_th or med_err > 2.0 or rot_err0 > 12.0:
                flagged.append(idx)
                cam_rot_err0[idx] = rot_err0

        if not flagged:
            return Rs_cur, ts_cur, csr_cur, 0

        tracks_cur = _csr_to_tracks(csr_cur, comp_ids)
        kp_to_pi: Dict[int, np.ndarray] = {
            iid: np.full((int(kp_counts[idx]),), -1, dtype=np.int32)
            for idx, iid in enumerate(comp_ids)
        }
        kp_to_pi_flat = np.full((all_kpts_xy.shape[0],), -1, dtype=np.int32)
        kp_to_pi_flat[kp_offsets[obs_i_arr] + obs_k_arr] = obs_p_arr
        for idx, iid in enumerate(comp_ids):
            s0 = int(kp_offsets[idx])
            n_kp = int(kp_counts[idx])
            if n_kp > 0:
                kp_to_pi[iid][:] = kp_to_pi_flat[s0 : s0 + n_kp]

        edge_by_img: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
        for (ei, ej), tvg in all_comp_edges.items():
            if ei in comp_set and ej in comp_set:
                edge_by_img[ei].append((ej, tvg.inlier_matches))
                edge_by_img[ej].append((ei, tvg.inlier_matches[:, ::-1]))

        Rs_out = Rs_cur.copy()
        ts_out = ts_cur.copy()
        pnp_cfg = PnPConfig(max_reproj_error=6.0, min_num_inliers=12)
        reloc_cnt = 0

        for idx in flagged:
            iid = comp_ids[idx]
            ku_parts: List[np.ndarray] = []
            p_parts: List[np.ndarray] = []
            for nb_id, matches in edge_by_img.get(iid, []):
                if nb_id == iid or matches.shape[0] == 0:
                    continue
                nb_map = kp_to_pi[nb_id]
                p_nb = nb_map[matches[:, 1]]
                valid_m = p_nb >= 0
                if np.any(valid_m):
                    ku_parts.append(matches[valid_m, 0])
                    p_parts.append(p_nb[valid_m])
            if not ku_parts:
                continue
            k_arr, p_arr_i64 = _dedup_2d3d_votes(
                np.concatenate(ku_parts, axis=0),
                np.concatenate(p_parts, axis=0),
            )
            if k_arr.shape[0] < 12:
                continue
            p_arr = p_arr_i64.astype(np.int32, copy=False)
            pts2d = self.features[iid].keypoints[k_arr, :2].astype(np.float64)
            pts3d_sub = pts_cur[p_arr]
            cam = cam_list[img_cam_indices[idx]]
            pnp_res = estimate_absolute_pose(pts2d, pts3d_sub, cam, config=pnp_cfg, seed_offset=313 + idx)
            if pnp_res is None:
                continue

            n_sub = int(k_arr.shape[0])
            idx_p_2 = np.concatenate([np.arange(n_sub, dtype=np.int32), np.arange(n_sub, dtype=np.int32)])
            img_2 = np.concatenate([np.zeros(n_sub, dtype=np.int32), np.ones(n_sub, dtype=np.int32)])
            cu_2 = np.repeat(cam_u_arr[img_cam_indices[idx] : img_cam_indices[idx] + 1], 2, axis=0)
            pr_both, z_both = batch_project_observations(
                np.stack([Rs_out[idx], pnp_res.R], axis=0),
                np.stack([ts_out[idx], pnp_res.t], axis=0),
                cu_2,
                pts3d_sub,
                img_2,
                idx_p_2,
            )
            pr_cur, pr_new = pr_both[:n_sub], pr_both[n_sub:]
            z_cur_p, z_new_p = z_both[:n_sub], z_both[n_sub:]
            e_cur = np.linalg.norm(pr_cur - pts2d, axis=-1)
            e_new = np.linalg.norm(pr_new - pts2d, axis=-1)
            in_cur = (z_cur_p > 1e-4) & (e_cur <= 4.0)
            in_new = (z_new_p > 1e-4) & (e_new <= 4.0)
            n_cur = int(np.sum(in_cur))
            n_new = int(np.sum(in_new))
            med_cur = float(np.median(e_cur[in_cur])) if n_cur > 0 else 999.0
            med_new = float(np.median(e_new[in_new])) if n_new > 0 else 999.0
            meaningful_more = (
                n_new >= n_cur + max(5, int(0.15 * n_cur))
                and n_new >= 12
                and med_new <= max(2.0, med_cur * 1.5)
            )
            meaningful_cleaner = (
                n_new >= max(12, n_cur)
                and med_cur > 1.5
                and med_new < med_cur - 0.25
            )
            rot_err_cur = cam_rot_err0.get(idx, 0.0)
            rot_err_new = _med_nb_rot_err(idx, pnp_res.R, Rs_out) if rot_err_cur > 12.0 else 0.0
            fixes_bad_rot = (
                rot_err_cur > 12.0
                and rot_err_new < 5.0
                and n_new >= 12
                and med_new <= 2.5
            )
            if meaningful_more or meaningful_cleaner or fixes_bad_rot:
                Rs_out[idx] = pnp_res.R
                ts_out[idx] = pnp_res.t
                good_p_for_iid = {
                    int(p_arr[m]): int(k_arr[m])
                    for m in np.nonzero(in_new)[0].tolist()
                }
                kp_map_iid = kp_to_pi[iid]
                touched_pts: Set[int] = set()
                for old_k in np.nonzero(kp_map_iid >= 0)[0].tolist():
                    p_i = int(kp_map_iid[old_k])
                    if good_p_for_iid.get(p_i) != old_k:
                        tracks_cur[p_i].pop(iid, None)
                        kp_map_iid[old_k] = -1
                        touched_pts.add(p_i)
                for p_i, new_k in good_p_for_iid.items():
                    tracks_cur[p_i][iid] = new_k
                    kp_map_iid[new_k] = p_i
                for p_i in touched_pts:
                    if len(tracks_cur[p_i]) < 2:
                        for rem_iid, rem_k in list(tracks_cur[p_i].items()):
                            kp_to_pi[rem_iid][rem_k] = -1
                        tracks_cur[p_i].clear()
                reloc_cnt += 1
                if verbose:
                    print(
                        f"[GlobalSfM] Re-localized weak camera {iid}: "
                        f"inliers {n_cur}->{n_new}, med_err {med_cur:.2f}->{med_new:.2f}px"
                    )
        csr_out = _tracks_to_csr(tracks_cur, id_to_idx) if reloc_cnt > 0 else csr_cur
        return Rs_out, ts_out, csr_out, reloc_cnt

    def _export_component_reconstruction(
        self,
        comp_ids: List[int],
        comp_ids_arr: np.ndarray,
        Rs: np.ndarray,
        ts: np.ndarray,
        pts_f: np.ndarray,
        csr_f: _TrackCSR,
        local_cameras: Dict[int, Camera],
        cam_to_idx: Dict[int, int],
        cam_u_arr: np.ndarray,
        img_cam_indices: np.ndarray,
        all_kpts_xy: np.ndarray,
        kp_parts: List[np.ndarray],
        kp_counts: np.ndarray,
        kp_offsets: np.ndarray,
        num_priors: int,
        verbose: bool,
    ) -> Reconstruction:
        """Filter unanchored cameras, compute final errors & RGB colors, and enforce optional Rig BA."""
        N = len(comp_ids)
        keep_comp_mask = np.ones(N, dtype=bool)
        if N > 3 and csr_f.num_tracks > 0:
            obs_per_img = np.bincount(csr_f.obs_img, minlength=N)
            keep_comp_mask = obs_per_img >= 6
            if int(np.sum(keep_comp_mask)) < 3:
                keep_comp_mask[:] = True

        rec = Reconstruction(
            cameras={
                cid: Camera(c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length)
                for cid, c in local_cameras.items()
                if cid in cam_to_idx
            }
        )
        if csr_f.num_tracks > 0 and (
            not np.all(keep_comp_mask) or bool(np.any(np.diff(csr_f.starts) < 2))
        ):
            t_num_prev = csr_f.num_tracks
            obs_p_prev = np.repeat(
                np.arange(t_num_prev, dtype=np.int32), np.diff(csr_f.starts)
            )
            obs_keep_cam = keep_comp_mask[csr_f.obs_img]
            cnt_cam = np.bincount(obs_p_prev[obs_keep_cam], minlength=t_num_prev)
            keep_tr_mask = cnt_cam >= 2
            keep_tr_idx = np.nonzero(keep_tr_mask)[0]
            if keep_tr_idx.shape[0] > 0:
                obs_final_keep = obs_keep_cam & keep_tr_mask[obs_p_prev]
                new_starts = np.zeros(keep_tr_idx.shape[0] + 1, dtype=np.int64)
                new_starts[1:] = np.cumsum(cnt_cam[keep_tr_idx])
                csr_f = _TrackCSR(
                    new_starts,
                    csr_f.obs_img[obs_final_keep],
                    csr_f.obs_kidx[obs_final_keep],
                )
                pts_f = pts_f[keep_tr_idx]
            else:
                csr_f = _empty_track_csr()
                pts_f = np.zeros((0, 3), dtype=np.float64)

        n_pts_f = csr_f.num_tracks
        f_oi = csr_f.obs_img
        f_ok = csr_f.obs_kidx
        f_op = (
            np.repeat(np.arange(n_pts_f, dtype=np.int32), np.diff(csr_f.starts))
            if n_pts_f > 0
            else np.zeros((0,), dtype=np.int32)
        )
        img_cu_final = cam_u_arr[img_cam_indices]
        if f_oi.shape[0] > 0:
            f_xy = all_kpts_xy[kp_offsets[f_oi] + f_ok]
            f_proj, _ = batch_project_observations(
                Rs, ts, img_cu_final, pts_f, f_oi, f_op
            )
            f_errs = np.linalg.norm(f_proj - f_xy, axis=-1)
            track_lens = np.diff(csr_f.starts)
            mean_errs = (
                np.bincount(f_op, weights=f_errs, minlength=n_pts_f)
                / np.maximum(track_lens, 1)
            )
        else:
            mean_errs = np.zeros((n_pts_f,), dtype=np.float64)

        kp_to_pt_flat = np.full((all_kpts_xy.shape[0],), -1, dtype=np.int64)
        if f_oi.shape[0] > 0:
            kp_to_pt_flat[kp_offsets[f_oi] + f_ok] = f_op.astype(np.int64) + 1

        rgbs_final = _extract_track_rgb_colors(
            f_oi, f_op, f_ok, comp_ids, n_pts_f, self.image_metas, rec.cameras, kp_parts
        )

        all_obs_iids = comp_ids_arr[f_oi]
        pts_f_own = pts_f.copy()
        f_ok_own = np.array(f_ok, dtype=np.int32, copy=True)
        starts_list = csr_f.starts.tolist()
        errs_list = mean_errs.tolist()
        rec.points3D = {
            pid: Point3D(
                point3D_id=pid,
                xyz=xyz_row,
                rgb=rgb_row,
                error=err,
                image_ids=all_obs_iids[s0:s1],
                point2D_idxs=f_ok_own[s0:s1],
            )
            for pid, xyz_row, rgb_row, err, s0, s1 in zip(
                range(1, n_pts_f + 1),
                pts_f_own,
                rgbs_final,
                errs_list,
                starts_list,
                starts_list[1:],
            )
        }

        qvecs_all = rotmat_to_qvec_np(Rs) if N > 0 else np.zeros((0, 4), dtype=np.float64)
        for idx, iid in enumerate(comp_ids):
            if not keep_comp_mask[idx]:
                continue
            meta = self.image_metas[iid]
            k_s0 = int(kp_offsets[idx])
            k_n = int(kp_counts[idx])
            rec.images[iid] = RegisteredImage(
                image_id=iid,
                name=meta.name,
                camera_id=meta.camera_id,
                qvec=qvecs_all[idx].copy(),
                tvec=ts[idx].copy(),
                xys=kp_parts[idx].copy(),
                point3D_ids=kp_to_pt_flat[k_s0 : k_s0 + k_n].copy(),
            )

        if self.rig_specs and len(rec.images) >= 4:
            if num_priors < 2:
                info_rec = {iid: (im.name, im.camera_id) for iid, im in rec.images.items()}
                _ir, r_frames = group_rig_frames(info_rec, self.rig_specs)
                centers_rec = {iid: im.camera_center() for iid, im in rec.images.items()}
                s_metric = estimate_rig_metric_scale(centers_rec, r_frames, self.rig_specs)
                if s_metric is not None:
                    for im in rec.images.values():
                        im.tvec = im.tvec * s_metric
                    for pt in rec.points3D.values():
                        pt.xyz = pt.xyz * s_metric

            if self.cfg.ba_num_iterations > 0:
                rec, self.rig_specs = run_rig_bundle_adjustment_on_reconstruction(
                    rec,
                    self.rig_specs,
                    refine_extrinsics=self.refine_rig_extrinsics,
                    config=self.cfg.ba_round2,
                )

        if verbose:
            s = rec.summary()
            print(
                f"[GlobalSfM] Done: {s['num_registered_images']}/{len(self.image_metas)} images, "
                f"{s['num_points3D']} pts3D, mean_track={s['mean_track_length']:.2f}, "
                f"mean_reproj={s['mean_reprojection_error_px']:.3f}px"
            )
        return rec

    def _reconstruct_component(
        self,
        comp_ids: List[int],
        filtered_edges: Dict[Tuple[int, int], TwoViewGeometry],
        total_cal_edges: int,
        verbose: bool = True,
    ) -> Reconstruction:
        comp_set = set(comp_ids)
        id_to_idx = {iid: k for k, iid in enumerate(comp_ids)}
        N = len(comp_ids)

        local_cameras: Dict[int, Camera] = {
            cid: Camera(c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length)
            for cid, c in self.cameras.items()
        }
        re_decomposed_edges = self._self_calibrate_component_edges(
            comp_ids, comp_set, filtered_edges, local_cameras, verbose
        )

        edge_i_l, edge_j_l, R_ij_l, t_ij_l, w_rot_l, w_pos_l = [], [], [], [], [], []
        n_planar_comp = 0
        n_pano_comp = 0
        for (i, j), tvg in sorted(filtered_edges.items()):
            if i in comp_set and j in comp_set:
                edge_i_l.append(id_to_idx[i])
                edge_j_l.append(id_to_idx[j])
                R_use, t_use = re_decomposed_edges.get((i, j), (tvg.R, tvg.t))
                R_ij_l.append(R_use)
                t_ij_l.append(t_use)
                w_rot_l.append(float(self._edge_rot_weights.get((i, j), float(tvg.num_inliers))))
                w_pos_default = (
                    0.0
                    if tvg.config_type in ("PANORAMIC", "PLANAR_OR_PANORAMIC")
                    else float(tvg.num_inliers)
                )
                w_pos_l.append(float(self._edge_pos_weights.get((i, j), w_pos_default)))
                if tvg.config_type == "PLANAR":
                    n_planar_comp += 1
                elif tvg.config_type in ("PANORAMIC", "PLANAR_OR_PANORAMIC"):
                    n_pano_comp += 1

        edge_i = np.array(edge_i_l, dtype=np.int32)
        edge_j = np.array(edge_j_l, dtype=np.int32)
        R_ij = np.stack(R_ij_l, axis=0)
        t_ij = np.stack(t_ij_l, axis=0)
        w_rot_edges = np.array(w_rot_l, dtype=np.float64)
        w_pos_edges_all = np.array(w_pos_l, dtype=np.float64)

        g_dirs_comp: Optional[np.ndarray] = None
        g_w_comp: Optional[np.ndarray] = None
        n_grav = sum(1 for iid in comp_ids if iid in self.gravity_dirs)
        if n_grav > 0:
            g_dirs_comp = np.zeros((N, 3), dtype=np.float64)
            g_w_comp = np.zeros(N, dtype=np.float64)
            for idx, iid in enumerate(comp_ids):
                if iid in self.gravity_dirs:
                    g_dirs_comp[idx] = self.gravity_dirs[iid]
                    g_w_comp[idx] = self.gravity_weights.get(iid, self.cfg.gravity_weight)

        prior_pos_comp = np.zeros((N, 3), dtype=np.float64)
        prior_w_ba_comp = np.zeros((N, 3), dtype=np.float64)
        prior_indices: List[int] = []
        for idx, iid in enumerate(comp_ids):
            if iid in self.pose_priors:
                prior_pos_comp[idx] = self.pose_priors[iid]
                pw = self.pose_prior_weights.get(
                    iid, np.full(3, self.cfg.pose_prior_weight, dtype=np.float64)
                )
                prior_w_ba_comp[idx] = pw
                if np.any(pw > 0.0):
                    prior_indices.append(idx)
        num_priors = len(prior_indices)

        if verbose:
            extras = []
            if n_grav > 0:
                extras.append(f"gravity={n_grav}")
            if num_priors > 0:
                extras.append(f"pose_priors={num_priors}")
            if n_planar_comp > 0:
                extras.append(f"planar={n_planar_comp}")
            if n_pano_comp > 0:
                extras.append(f"pano={n_pano_comp}")
            if self._last_pruned_tier1 > 0:
                extras.append(f"pruned_t1={self._last_pruned_tier1}")
            extras.append("joint_pos" if self.cfg.use_joint_positioning else "bata_pos")
            print(
                f"[GlobalSfM] View graph: {N} images, {len(edge_i)} verified edges "
                f"(from {total_cal_edges}) [{', '.join(extras)}]"
            )

        # 2. Gravity-aligned two-stage coarse-to-fine SO(3) rotation averaging
        # Reuse cached Tier-1 global rotations directly when the component graph is 100% identical
        cached_t1 = (
            self._tier1_rot_cache.get(tuple(comp_ids))
            if (
                not self.cfg.skip_rotation_averaging
                and not re_decomposed_edges
                and not self.rig_specs
                and n_planar_comp == 0
                and n_pano_comp == 0
                and self._last_pruned_tier1 == 0
            )
            else None
        )
        if cached_t1 is not None and len(cached_t1) == N:
            Rs = np.stack([cached_t1[iid] for iid in comp_ids], axis=0)
        else:
            Rs = _gsfm_pkg.solve_global_rotations_gpu(
                N,
                edge_i,
                edge_j,
                R_ij,
                edge_weights=w_rot_edges,
                num_iters=0 if self.cfg.skip_rotation_averaging else self.cfg.rot_avg_iters,
                huber_deg=self.cfg.rot_avg_huber_deg,
                gravity_dirs=g_dirs_comp,
                gravity_weights=g_w_comp,
                gravity_world=np.array(self.cfg.gravity_world, dtype=np.float64),
                gravity_huber_deg=self.cfg.gravity_huber_deg,
                fine_huber_deg=self.cfg.rot_avg_fine_huber_deg,
                fine_iters=0 if self.cfg.skip_rotation_averaging else self.cfg.rot_avg_fine_iters,
            )

        rejected = set()
        if self.cfg.max_rotation_error_deg > 0:
            predicted = Rs[edge_j] @ Rs[edge_i].transpose(0, 2, 1)
            cos_err = (np.sum(predicted * R_ij, axis=(1, 2)) - 1.0) * 0.5
            bad = np.degrees(np.arccos(np.clip(cos_err, -1, 1))) > self.cfg.max_rotation_error_deg
            rejected = {(comp_ids[i], comp_ids[j]) for i, j in zip(edge_i[bad], edge_j[bad])}
            filtered_edges = {e: g for e, g in filtered_edges.items() if e not in rejected}
            w_pos_edges_all[bad] = 0
        pos_mask = w_pos_edges_all > 0
        pos_edge_i = edge_i[pos_mask] if np.any(pos_mask) else None
        pos_edge_j = edge_j[pos_mask] if np.any(pos_mask) else None
        pos_t_ij = t_ij[pos_mask] if np.any(pos_mask) else None
        pos_w_edges = w_pos_edges_all[pos_mask] if np.any(pos_mask) else None

        # 3. Build conflict-free multi-view tracks across ALL rotation-consistent edges
        # (including PLANAR and PANORAMIC bridges so tracks span across panoramic hinges).
        primary_comp = (
            {e: tvg for e, tvg in self._primary_edges.items() if e in filtered_edges}
            if self._primary_edges
            else filtered_edges
        )
        accepted_tier2_comp = {
            e: tvg
            for e, tvg in filtered_edges.items()
            if e not in primary_comp
            and tvg.config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
        }
        tracks = _build_consistent_tracks(comp_set, primary_comp)
        if accepted_tier2_comp:
            tracks = _extend_tracks_conflict_free(tracks, comp_set, accepted_tier2_comp)
        if not tracks:
            tracks = _build_consistent_tracks(comp_set, filtered_edges)
        if not tracks:
            raise RuntimeError("GlobalSfM: failed to construct multi-view tracks.")

        # Recompute connected components over actual positioning constraints (tracks + pos edges)
        # so cameras disconnected by rotation-error rejection do not drift freely in positioning.
        parent_cc = list(range(N))

        def _find_cc(x: int) -> int:
            while parent_cc[x] != x:
                parent_cc[x] = parent_cc[parent_cc[x]]
                x = parent_cc[x]
            return x

        def _union_cc(a: int, b: int) -> None:
            ra, rb = _find_cc(a), _find_cc(b)
            if ra != rb:
                parent_cc[ra] = rb

        has_constraint = np.zeros(N, dtype=bool)
        for tr in tracks:
            tr_locals = [id_to_idx[iid] for iid in tr.keys() if iid in id_to_idx]
            if len(tr_locals) >= 2:
                first_l = tr_locals[0]
                has_constraint[first_l] = True
                for nxt_l in tr_locals[1:]:
                    has_constraint[nxt_l] = True
                    _union_cc(first_l, nxt_l)
        if pos_edge_i is not None and pos_edge_j is not None:
            for a_l, b_l in zip(pos_edge_i.tolist(), pos_edge_j.tolist()):
                has_constraint[a_l] = True
                has_constraint[b_l] = True
                _union_cc(a_l, b_l)

        cc_groups: Dict[int, List[int]] = defaultdict(list)
        for k in range(N):
            if has_constraint[k]:
                cc_groups[_find_cc(k)].append(k)
        if not cc_groups:
            raise RuntimeError("GlobalSfM: no constrained cameras remain after edge filtering.")
        keep_local = sorted(max(cc_groups.values(), key=len))
        if len(keep_local) < 2:
            raise RuntimeError("GlobalSfM: fewer than 2 constrained cameras remain after edge filtering.")
        if len(keep_local) < N:
            keep_arr = np.asarray(keep_local, dtype=np.int32)
            old_to_new = np.full(N, -1, dtype=np.int32)
            old_to_new[keep_arr] = np.arange(keep_arr.shape[0], dtype=np.int32)
            comp_ids = [comp_ids[k] for k in keep_local]
            comp_set = set(comp_ids)
            id_to_idx = {iid: k for k, iid in enumerate(comp_ids)}
            N = len(comp_ids)
            Rs = Rs[keep_arr]
            prior_pos_comp = prior_pos_comp[keep_arr]
            prior_w_ba_comp = prior_w_ba_comp[keep_arr]
            prior_indices = [
                int(old_to_new[k]) for k in prior_indices if int(old_to_new[k]) >= 0
            ]
            num_priors = len(prior_indices)
            if pos_edge_i is not None and pos_edge_j is not None and pos_t_ij is not None and pos_w_edges is not None:
                ni = old_to_new[pos_edge_i]
                nj = old_to_new[pos_edge_j]
                keep_pe = (ni >= 0) & (nj >= 0)
                if np.any(keep_pe):
                    pos_edge_i = ni[keep_pe]
                    pos_edge_j = nj[keep_pe]
                    pos_t_ij = pos_t_ij[keep_pe]
                    pos_w_edges = pos_w_edges[keep_pe]
                else:
                    pos_edge_i = pos_edge_j = pos_t_ij = pos_w_edges = None
            tracks = [
                {iid: kp for iid, kp in tr.items() if iid in comp_set}
                for tr in tracks
            ]
            tracks = [tr for tr in tracks if len(tr) >= 2]
            if not tracks:
                raise RuntimeError("GlobalSfM: no multi-view tracks in largest constrained component.")

        cam_ids = sorted({self.image_metas[iid].camera_id for iid in comp_ids})
        cam_to_idx = {cid: k for k, cid in enumerate(cam_ids)}
        cam_list = [local_cameras[cid] for cid in cam_ids]
        img_cam_indices = np.array(
            [cam_to_idx[self.image_metas[iid].camera_id] for iid in comp_ids], dtype=np.int32
        )
        cam_u_arr = np.stack([c.to_unified() for c in cam_list], axis=0)
        mean_focal = max(float(np.mean(cam_u_arr[:, 0])), 100.0)

        comp_ids_arr = np.asarray(comp_ids, dtype=np.int32)
        kp_parts = [self.features[iid].keypoints[:, :2].astype(np.float64) for iid in comp_ids]
        kp_counts = np.asarray([kp.shape[0] for kp in kp_parts], dtype=np.int64)
        kp_offsets = np.zeros(N, dtype=np.int64)
        if N > 1:
            kp_offsets[1:] = np.cumsum(kp_counts[:-1])
        all_kpts_xy = np.concatenate(kp_parts, axis=0) if kp_parts else np.zeros((0, 2), dtype=np.float64)
        all_uvs = self._unproject_component_images(
            kp_counts, all_kpts_xy, cam_u_arr, img_cam_indices
        )

        # 4. Global positioning (Joint Camera+Point OR legacy BATA)
        Rs, _Cs, ts = self._solve_component_positions(
            N, Rs, tracks, comp_ids, id_to_idx, all_uvs, kp_offsets,
            pos_edge_i, pos_edge_j, pos_t_ij, pos_w_edges,
            prior_pos_comp, prior_w_ba_comp, prior_indices, mean_focal,
        )

        # 5. Track expansion, initial GPU triangulation & filtering
        _VALID_TRACK_CONFIGS = (
            "CALIBRATED", "UNCALIBRATED", "PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC",
        )
        all_comp_edges = {
            (i, j): tvg
            for (i, j), tvg in self.two_view_geoms.items()
            if i in comp_set and j in comp_set and (i, j) not in rejected
            and tvg.config_type in _VALID_TRACK_CONFIGS and tvg.inlier_matches.shape[0] > 0
        }
        extra_comp_edges = {k: v for k, v in all_comp_edges.items() if k not in filtered_edges}
        all_comp_tracks = (
            _extend_tracks_conflict_free(tracks, comp_set, extra_comp_edges) if extra_comp_edges else tracks
        )
        tracks_csr = _tracks_to_csr(tracks, id_to_idx)
        all_comp_tracks_csr = _tracks_to_csr(all_comp_tracks, id_to_idx) if extra_comp_edges else tracks_csr
        pts3d_all = self._triangulate_tracks_csr(Rs, ts, all_uvs, tracks_csr, kp_offsets)

        pts_f, csr_f = self._filter_tracks_csr(
            Rs, ts, pts3d_all, tracks_csr, max(25.0, self.cfg.tri_max_reproj_error * 4.0),
            all_kpts_xy, kp_offsets, cam_u_arr, img_cam_indices,
        )
        if csr_f.num_tracks < 12:
            pts_f, csr_f = self._filter_tracks_csr(
                Rs, ts, pts3d_all, tracks_csr, 100.0, all_kpts_xy, kp_offsets, cam_u_arr, img_cam_indices
            )
        if csr_f.num_tracks < 4:
            raise RuntimeError(f"GlobalSfM: insufficient triangulated tracks ({csr_f.num_tracks}).")
        if verbose:
            print(f"[GlobalSfM] Triangulated {csr_f.num_tracks}/{tracks_csr.num_tracks} initial global tracks")

        # 6. Two-stage Global BA + weak-camera PnP relocalization + track completion
        ba_prior_pos = prior_pos_comp if num_priors >= 1 else None
        ba_prior_w = prior_w_ba_comp if num_priors >= 1 else None
        retri_pre_err = max(self.cfg.tri_max_reproj_error, self.cfg.filter_max_reproj_error * 2.0)
        uvs_cur = all_uvs
        uvs_cam_u = cam_u_arr.copy()
        for step in range(self.cfg.ba_num_iterations):
            if csr_f.num_tracks < 4:
                break
            ba_cfg = self.cfg.ba_round1 if step == 0 else self.cfg.ba_round2
            res = self._pack_and_run_ba(
                Rs, ts, pts_f, csr_f, ba_cfg,
                cam_list, img_cam_indices, all_kpts_xy, kp_offsets, cam_u_arr, ba_prior_pos, ba_prior_w,
            )
            Rs, ts = res.Rs, res.ts
            pts_f, csr_f = self._filter_tracks_csr(
                Rs, ts, res.pts3d, csr_f,
                self.cfg.tri_max_reproj_error if step == 0 else self.cfg.filter_max_reproj_error,
                all_kpts_xy, kp_offsets, cam_u_arr, img_cam_indices,
            )
            if step >= 2 or step + 1 == self.cfg.ba_num_iterations or csr_f.num_tracks < 4:
                continue
            Rs, ts, csr_f, n_reloc = self._relocalize_weak_cameras(
                Rs, ts, pts_f, csr_f, comp_ids, comp_set, id_to_idx, all_comp_edges,
                all_kpts_xy, kp_counts, kp_offsets, cam_list, cam_u_arr, img_cam_indices, verbose,
            )
            complete_tracks = step == 0 and (
                bool(extra_comp_edges)
                or csr_f.num_obs < all_comp_tracks_csr.num_obs
                or csr_f.num_tracks < all_comp_tracks_csr.num_tracks
            )
            if not self.cfg.retriangulate_after_ba or not (complete_tracks or n_reloc):
                continue
            if not np.array_equal(cam_u_arr, uvs_cam_u):
                uvs_cur = self._unproject_component_images(
                    kp_counts, all_kpts_xy, cam_u_arr, img_cam_indices
                )
                uvs_cam_u = cam_u_arr.copy()
            pts_retri = self._triangulate_tracks_csr(Rs, ts, uvs_cur, all_comp_tracks_csr, kp_offsets)
            pts_cand, csr_cand = self._filter_tracks_csr(
                Rs, ts, pts_retri, all_comp_tracks_csr, retri_pre_err,
                all_kpts_xy, kp_offsets, cam_u_arr, img_cam_indices,
            )
            improved_tracks = (
                csr_cand.num_obs > csr_f.num_obs
                or (csr_cand.num_obs == csr_f.num_obs and csr_cand.num_tracks < csr_f.num_tracks)
                or csr_cand.num_tracks > csr_f.num_tracks
            )
            if (improved_tracks or n_reloc) and csr_cand.num_tracks >= max(4, int(0.8 * csr_f.num_tracks)):
                pts_f, csr_f = pts_cand, csr_cand

        return self._export_component_reconstruction(
            comp_ids, comp_ids_arr, Rs, ts, pts_f, csr_f,
            local_cameras, cam_to_idx, cam_u_arr, img_cam_indices,
            all_kpts_xy, kp_parts, kp_counts, kp_offsets, num_priors, verbose,
        )

    def reconstruct(self, verbose: bool = True) -> Reconstruction:
        """Reconstruct the largest connected component via paper-exact GLOMAP on GPU."""
        cal_edges, filtered_edges, comps = self._prepare_view_graph()
        return self._reconstruct_component(comps[0], filtered_edges, len(cal_edges), verbose=verbose)

    def reconstruct_all(
        self,
        min_model_size: Optional[int] = None,
        max_num_models: Optional[int] = None,
        verbose: bool = True,
    ) -> List[Reconstruction]:
        """Reconstruct ALL valid disconnected view-graph components (GLOMAP multi-cluster)."""
        min_sz = self.cfg.min_model_size if min_model_size is None else int(min_model_size)
        max_m = self.cfg.max_num_models if max_num_models is None else int(max_num_models)
        cal_edges, filtered_edges, comps = self._prepare_view_graph()

        models: List[Reconstruction] = []
        for comp_idx, comp_ids in enumerate(comps):
            if len(models) >= max_m:
                break
            if len(comp_ids) < min_sz:
                continue
            if verbose and len(comps) > 1:
                print(
                    f"[GlobalSfM Multi-Model] Reconstructing component {comp_idx} "
                    f"({len(comp_ids)} images)..."
                )
            try:
                rec = self._reconstruct_component(
                    comp_ids, filtered_edges, len(cal_edges), verbose=verbose
                )
            except RuntimeError as exc:
                if verbose:
                    print(f"[GlobalSfM Multi-Model] Skipping component {comp_idx}: {exc}")
                continue
            if len(rec.images) >= min_sz:
                models.append(rec)

        models.sort(key=lambda r: len(r.images), reverse=True)
        return models


def reconstruct_multiple_global_models(
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    config: GlobalSfMConfig | None = None,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
    pose_prior_weights: Optional[Dict[int, Union[float, np.ndarray]]] = None,
    gravity_dirs: Optional[Dict[int, np.ndarray]] = None,
    gravity_weights: Optional[Dict[int, float]] = None,
    rig_specs: Optional[List[RigSpec]] = None,
    refine_rig_extrinsics: bool = True,
    min_model_size: Optional[int] = None,
    max_num_models: Optional[int] = None,
    verbose: bool = True,
) -> List[Reconstruction]:
    """Convenience entry point matching ``sfm.reconstruct_multiple_models`` for Global SfM."""
    mapper = GlobalSfMMapper(
        cameras,
        image_metas,
        features,
        two_view_geoms,
        config=config,
        pose_priors=pose_priors,
        pose_prior_weights=pose_prior_weights,
        gravity_dirs=gravity_dirs,
        gravity_weights=gravity_weights,
        rig_specs=rig_specs,
        refine_rig_extrinsics=refine_rig_extrinsics,
    )
    return mapper.reconstruct_all(
        min_model_size=min_model_size,
        max_num_models=max_num_models,
        verbose=verbose,
    )

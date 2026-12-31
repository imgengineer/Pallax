"""Incremental Structure-from-Motion (SfM) Mapper driver and BA/registration logic."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import islice
import sys
from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np

from pallax.solvers._common import (
    _align_centers_sim3,
    _dedup_2d3d_votes,
    _extract_track_rgb_colors,
    _run_validated_ba,
)
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import Camera
from pallax.config import SfMConfig, TwoViewConfig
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
from pallax.solvers.sfm.scene_graph import SceneGraph, _ContiguousPointDict
from pallax.solvers.sfm.tracks import _TrackOperationsMixin
from pallax.geometry.two_view import TwoViewGeometry, estimate_two_view_geometry


class IncrementalSfMMapper(_TrackOperationsMixin):
    """COLMAP-style Incremental SfM mapper powered by JAX-CUDA geometry & BA kernels."""

    def __init__(
        self,
        cameras: Dict[int, Camera],
        image_metas: Dict[int, ImageMeta],
        features: Dict[int, ImageFeatures],
        two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
        config: SfMConfig | None = None,
        pose_priors: Optional[Dict[int, np.ndarray]] = None,
        pose_prior_weights: Optional[Dict[int, Union[float, np.ndarray]]] = None,
        pose_prior_weight: float = 5.0,
        rig_specs: Optional[List[RigSpec]] = None,
        refine_rig_extrinsics: bool = True,
    ) -> None:
        self.cfg = config or SfMConfig()
        if min(self.cfg.init_num_trials, self.cfg.init_max_reg_trials, self.cfg.init_min_num_inliers) < 1:
            raise ValueError("Initialization trials and minimum inliers must be positive")
        if not (
            0 <= self.cfg.init_max_forward_motion <= 1
            and self.cfg.init_max_error > 0
            and self.cfg.init_min_tri_angle_deg >= 0
        ):
            raise ValueError("Invalid initialization motion, error or angle threshold")
        # Sync PnP thresholds with SfMConfig (COLMAP uses abs_pose_max_error for PnP)
        pnp_min = min(int(self.cfg.pnp.min_num_inliers), int(self.cfg.abs_pose_min_num_inliers))
        self._seed = self.cfg.random_seed
        if self._seed < 0:
            self._seed = int(np.random.default_rng().integers(2**31))
        self._pnp_cfg = replace(
            self.cfg.pnp,
            max_reproj_error=float(self.cfg.abs_pose_max_error),
            min_num_inliers=pnp_min,
            seed=self.cfg.random_seed if self.cfg.random_seed >= 0 else self.cfg.pnp.seed,
        )
        self._pnp_cfg_relaxed = replace(
            self._pnp_cfg,
            min_num_inliers=min(15, int(self.cfg.abs_pose_min_num_inliers)),
        )
        # Deep-copy cameras (preserving prior_focal_length) so BA refinement doesn't mutate caller originals
        self.cameras: Dict[int, Camera] = {
            cid: Camera(
                c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length
            )
            for cid, c in cameras.items()
        }
        self._last_valid_cam_params: Dict[int, np.ndarray] = {
            cid: c.params.copy() for cid, c in self.cameras.items()
        }
        self.image_metas = image_metas
        self.features = features
        # Keep per-image views into contiguous flat coordinate & track-index buffers
        total_kpts = sum(len(f.keypoints) for f in features.values())
        self._all_xy = np.empty((total_kpts, 2), np.float64)
        self._all_kp_to_pt3d = np.full((total_kpts,), -1, dtype=np.int64)
        self._all_kp_img_slot = np.empty((total_kpts,), dtype=np.int32)
        self._all_kp_local_idx = np.empty((total_kpts,), dtype=np.int32)
        self._img_to_slot: Dict[int, int] = {}
        self._kp_offsets: Dict[int, int] = {}
        self._kpts_f64: Dict[int, np.ndarray] = {}
        self.kp_to_pt3d: Dict[int, np.ndarray] = {}
        start = 0
        for slot, (iid, feat) in enumerate(features.items()):
            n_kp = len(feat.keypoints)
            end = start + n_kp
            self._img_to_slot[iid] = slot
            self._kp_offsets[iid] = start
            self._all_xy[start:end] = feat.keypoints[:, :2]
            self._kpts_f64[iid] = self._all_xy[start:end]
            self.kp_to_pt3d[iid] = self._all_kp_to_pt3d[start:end]
            self._all_kp_img_slot[start:end] = slot
            self._all_kp_local_idx[start:end] = np.arange(n_kp, dtype=np.int32)
            start = end
        self.graph = SceneGraph({
            pair: g
            for pair, g in two_view_geoms.items()
            if g.num_inliers >= self.cfg.min_num_matches
            and g.config_type not in ("UNDEFINED", "DEGENERATE", "WATERMARK", "MULTIPLE")
        })
        self._edge_flat_cache: Dict[
            Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        # Precompute calibrated/planar/panoramic neighbor R_rel^T tables for O(1) vectorized rot checks
        self._rot_nb_ids: Dict[int, List[int]] = {}
        self._rot_nb_RrelT: Dict[int, np.ndarray] = {}
        _valid_rot_types = ("CALIBRATED", "PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
        for iid, nbs in self.graph.neighbors.items():
            nb_list: List[int] = []
            r_list: List[np.ndarray] = []
            for nb in nbs:
                if nb == iid:
                    continue
                g, flipped = self.graph.get_pair(iid, nb)
                if (
                    g is None
                    or g.R is None
                    or g.config_type not in _valid_rot_types
                    or not np.all(np.isfinite(g.R))
                ):
                    continue
                nb_list.append(nb)
                r_list.append(np.asarray(g.R if flipped else g.R.T, dtype=np.float64))
            if nb_list:
                self._rot_nb_ids[iid] = nb_list
                self._rot_nb_RrelT[iid] = np.stack(r_list, axis=0)
        self._seed_geometries: dict[tuple[int, int], TwoViewGeometry | None] = {}

        # Optional 3D Cartesian/ENU pose priors (COLMAP pose_prior_mapper)
        self.pose_priors: Dict[int, np.ndarray] = {}
        if pose_priors:
            for k, v in pose_priors.items():
                arr = np.asarray(v, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(arr)):
                    self.pose_priors[int(k)] = arr
        self.pose_prior_weight: float = float(pose_prior_weight) if np.isfinite(pose_prior_weight) else 5.0
        self.pose_prior_weights: Dict[int, np.ndarray] = {}
        if pose_prior_weights:
            for k, v in pose_prior_weights.items():
                arr = np.asarray(v, dtype=np.float64)
                w3 = np.full(3, float(arr), dtype=np.float64) if arr.ndim == 0 else arr.reshape(3)
                if np.all(np.isfinite(w3)):
                    self.pose_prior_weights[int(k)] = np.maximum(w3, 0.0)
        self._prior_aligned: bool = False

        # Optional multi-camera rig constraints (COLMAP rig SfM)
        self.rig_specs: List[RigSpec] = list(rig_specs) if rig_specs else []
        self.refine_rig_extrinsics: bool = bool(refine_rig_extrinsics)
        if self.rig_specs:
            info_map = {iid: (m.name, m.camera_id) for iid, m in image_metas.items()}
            self._img_to_rig, self._rig_frames = group_rig_frames(info_map, self.rig_specs)
        else:
            self._img_to_rig, self._rig_frames = {}, {}

        # Dynamic reconstruction state
        self.poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # img_id -> (R, t)
        self.pts3d_xyz: _ContiguousPointDict = _ContiguousPointDict(initial_cap=8192)
        self.pts3d_tracks: Dict[int, Dict[int, int]] = {}  # pt_id -> {img_id: kp_idx}
        self._pts3d_track_len = np.zeros((8192,), dtype=np.int32)
        self._pid_to_pos_buf = np.full((8192,), -1, dtype=np.int32)
        self._next_pt_id: int = 1
        self._init_pair: Optional[Tuple[int, int]] = None
        self._last_local_imgs: Set[int] = set()

        # O(1)/vectorized incremental visibility & 4x4 spatial grid index for unregistered images.
        self._kp_grid_cell: Dict[int, np.ndarray] = {}
        for iid, feat in features.items():
            meta = image_metas.get(iid)
            if meta is not None and meta.camera_id in self.cameras and feat.keypoints.shape[0] > 0:
                cam = self.cameras[meta.camera_id]
                xy = feat.keypoints[:, :2]
                gx = np.clip((xy[:, 0] / max(cam.width, 1) * 4).astype(np.int32), 0, 3)
                gy = np.clip((xy[:, 1] / max(cam.height, 1) * 4).astype(np.int32), 0, 3)
                self._kp_grid_cell[iid] = (gy * 4 + gx).astype(np.uint8)
            else:
                self._kp_grid_cell[iid] = np.zeros((feat.keypoints.shape[0],), dtype=np.uint8)
        self._unreg_kp_vis_cnt: Dict[int, np.ndarray] = {
            iid: np.zeros(
                (features[iid].keypoints.shape[0] if iid in features else 0,),
                dtype=np.int32,
            )
            for iid in image_metas
        }
        self._unreg_num_vis_kpts: Dict[int, int] = dict.fromkeys(image_metas, 0)
        self._unreg_grid_counts: Dict[int, np.ndarray] = {
            iid: np.zeros((16,), dtype=np.int32) for iid in image_metas
        }

    # ------------------------------------------------------------------
    # Incremental Visibility Index Helpers (O(deg) / batch-vectorized -> O(N) NBV)
    # ------------------------------------------------------------------

    def _mark_image_registered(self, img_id: int) -> None:
        self._unreg_kp_vis_cnt.pop(img_id, None)
        self._unreg_num_vis_kpts.pop(img_id, None)
        self._unreg_grid_counts.pop(img_id, None)

    def _on_obs_added(self, iid: int, kidx: int) -> None:
        unreg_vis = self._unreg_kp_vis_cnt
        if not unreg_vis or iid not in self.poses:
            return
        nb_list = self.graph.corrs[iid].get(kidx)
        if not nb_list:
            return
        unreg_num = self._unreg_num_vis_kpts
        unreg_grid = self._unreg_grid_counts
        kp_grid = self._kp_grid_cell
        for nb_img, nb_kp in nb_list:
            cnt_arr = unreg_vis.get(nb_img)
            if cnt_arr is None:
                continue
            prev = int(cnt_arr[nb_kp])
            cnt_arr[nb_kp] = prev + 1
            if prev == 0:
                unreg_num[nb_img] += 1
                unreg_grid[nb_img][int(kp_grid[nb_img][nb_kp])] += 1

    def _on_obs_removed(self, iid: int, kidx: int) -> None:
        unreg_vis = self._unreg_kp_vis_cnt
        if not unreg_vis:
            return
        nb_list = self.graph.corrs[iid].get(kidx)
        if not nb_list:
            return
        unreg_num = self._unreg_num_vis_kpts
        unreg_grid = self._unreg_grid_counts
        kp_grid = self._kp_grid_cell
        for nb_img, nb_kp in nb_list:
            cnt_arr = unreg_vis.get(nb_img)
            if cnt_arr is None:
                continue
            prev = int(cnt_arr[nb_kp])
            if prev <= 0:
                continue
            if prev == 1:
                cnt_arr[nb_kp] = 0
                unreg_num[nb_img] -= 1
                unreg_grid[nb_img][int(kp_grid[nb_img][nb_kp])] -= 1
            else:
                cnt_arr[nb_kp] = prev - 1

    def _on_obs_added_batch(
        self, obs_by_img: Dict[int, Union[List[int], np.ndarray]]
    ) -> None:
        """Vectorized visibility update skipping already-registered neighbors at image level."""
        unreg_vis = self._unreg_kp_vis_cnt
        if not unreg_vis or not obs_by_img:
            return
        poses = self.poses
        neighbors = self.graph.neighbors
        unreg_num = self._unreg_num_vis_kpts
        unreg_grid = self._unreg_grid_counts
        kp_grid = self._kp_grid_cell
        kp_to_pt3d = self.kp_to_pt3d
        for iid, kidxs in obs_by_img.items():
            if iid not in poses or len(kidxs) == 0:
                continue
            unreg_nbs = [nb for nb in neighbors[iid] if nb in unreg_vis]
            if not unreg_nbs:
                continue
            added_mask = np.zeros((kp_to_pt3d[iid].shape[0],), dtype=bool)
            added_mask[kidxs] = True
            for nb in unreg_nbs:
                entry = self._get_edge_flat(iid, nb)
                if entry is None:
                    continue
                nb_kps = entry[1][added_mask[entry[0]]]
                if nb_kps.size == 0:
                    continue
                cnt = unreg_vis[nb]
                inc = np.bincount(nb_kps, minlength=cnt.shape[0])
                newly_mask = (cnt == 0) & (inc > 0)
                cnt += inc
                n_new = int(np.count_nonzero(newly_mask))
                if n_new:
                    unreg_num[nb] += n_new
                    unreg_grid[nb] += np.bincount(kp_grid[nb][newly_mask], minlength=16)

    def _on_obs_removed_batch(
        self, obs_by_img: Dict[int, Union[List[int], np.ndarray]]
    ) -> None:
        """Vectorized visibility decrement for batch observation/point removals."""
        unreg_vis = self._unreg_kp_vis_cnt
        if not unreg_vis or not obs_by_img:
            return
        neighbors = self.graph.neighbors
        unreg_num = self._unreg_num_vis_kpts
        unreg_grid = self._unreg_grid_counts
        kp_grid = self._kp_grid_cell
        kp_to_pt3d = self.kp_to_pt3d
        for iid, kidxs in obs_by_img.items():
            if len(kidxs) == 0:
                continue
            unreg_nbs = [nb for nb in neighbors[iid] if nb in unreg_vis]
            if not unreg_nbs:
                continue
            rem_mask = np.zeros((kp_to_pt3d[iid].shape[0],), dtype=bool)
            rem_mask[kidxs] = True
            for nb in unreg_nbs:
                entry = self._get_edge_flat(iid, nb)
                if entry is None:
                    continue
                nb_kps = entry[1][rem_mask[entry[0]]]
                if nb_kps.size == 0:
                    continue
                cnt = unreg_vis[nb]
                dec = np.bincount(nb_kps, minlength=cnt.shape[0])
                had_pos = (cnt > 0) & (dec > 0)
                if not np.any(had_pos):
                    continue
                cnt -= np.minimum(cnt, dec)
                became_zero = had_pos & (cnt == 0)
                n_z = int(np.count_nonzero(became_zero))
                if n_z:
                    unreg_num[nb] -= n_z
                    unreg_grid[nb] -= np.bincount(kp_grid[nb][became_zero], minlength=16)

    def _rebuild_visibility_index(self) -> None:
        self._unreg_kp_vis_cnt = {
            iid: np.zeros(
                (self.features[iid].keypoints.shape[0] if iid in self.features else 0,),
                dtype=np.int32,
            )
            for iid in self.image_metas
            if iid not in self.poses
        }
        self._unreg_num_vis_kpts = {
            iid: 0 for iid in self.image_metas if iid not in self.poses
        }
        self._unreg_grid_counts = {
            iid: np.zeros((16,), dtype=np.int32)
            for iid in self.image_metas
            if iid not in self.poses
        }
        if not self._unreg_kp_vis_cnt:
            return
        obs_by_img: Dict[int, np.ndarray] = {}
        tlen = self._pts3d_track_len
        tlen_cap = tlen.shape[0]
        for iid in self.poses:
            kp2p = self.kp_to_pt3d.get(iid)
            if kp2p is None:
                continue
            assigned = np.nonzero(kp2p >= 0)[0]
            if assigned.size == 0:
                continue
            pids = kp2p[assigned]
            valid = (pids < tlen_cap) & (tlen[np.minimum(pids, max(tlen_cap - 1, 0))] > 0)
            if not np.all(valid):
                assigned = assigned[valid]
            if assigned.size > 0:
                obs_by_img[iid] = assigned
        self._on_obs_added_batch(obs_by_img)

    # ------------------------------------------------------------------
    # Point & Track Management Helpers
    # ------------------------------------------------------------------

    def _ensure_track_len_cap(self, pid: int) -> None:
        if pid >= self._pts3d_track_len.shape[0]:
            new_cap = self._pts3d_track_len.shape[0]
            while new_cap <= pid:
                new_cap *= 2
            new_arr = np.zeros((new_cap,), dtype=np.int32)
            new_arr[: self._pts3d_track_len.shape[0]] = self._pts3d_track_len
            self._pts3d_track_len = new_arr

    def _sync_track_lens_from_dicts(self) -> None:
        if not self.pts3d_tracks:
            self._pts3d_track_len[:] = 0
            return
        max_pid = max(self.pts3d_tracks.keys())
        self._ensure_track_len_cap(max_pid)
        self._pts3d_track_len[:] = 0
        for pid, tr in self.pts3d_tracks.items():
            if pid >= 0:
                self._pts3d_track_len[pid] = len(tr)

    def _add_point3d(
        self, xyz: np.ndarray, obs: List[Tuple[int, int]], *, update_vis: bool = True
    ) -> int:
        pid = self._next_pt_id
        self._next_pt_id += 1
        self._ensure_track_len_cap(pid)
        self.pts3d_xyz[pid] = np.asarray(xyz, dtype=np.float64).copy()
        track: Dict[int, int] = {}
        kp_to_pt3d = self.kp_to_pt3d
        for iid, kidx in obs:
            if kp_to_pt3d[iid][kidx] == -1 and iid not in track:
                track[iid] = kidx
                kp_to_pt3d[iid][kidx] = pid
                if update_vis:
                    self._on_obs_added(iid, kidx)
        self.pts3d_tracks[pid] = track
        self._pts3d_track_len[pid] = len(track)
        return pid

    def _add_points3d_batch(
        self,
        pts_xyz: np.ndarray,
        i1_pos_arr: np.ndarray,
        k1_arr: np.ndarray,
        i2_pos_arr: np.ndarray,
        k2_arr: np.ndarray,
        img_ids: List[int],
    ) -> int:
        """Batch-insert newly triangulated 2-view 3D points via a single contiguous buffer update."""
        n_cand = int(pts_xyz.shape[0])
        if n_cand == 0:
            return 0
        offsets = np.fromiter(
            (self._kp_offsets[i] for i in img_ids), dtype=np.intp, count=len(img_ids)
        )
        g1_all = offsets[i1_pos_arr] + k1_arr
        g2_all = offsets[i2_pos_arr] + k2_arr
        all_kp2p = self._all_kp_to_pt3d
        free_mask = (all_kp2p[g1_all] == -1) & (all_kp2p[g2_all] == -1)
        if not np.any(free_mask):
            return 0
        cand_rows = np.nonzero(free_mask)[0]
        g1_f = g1_all[cand_rows]
        g2_f = g2_all[cand_rows]
        i1_f = i1_pos_arr[cand_rows]
        i2_f = i2_pos_arr[cand_rows]
        k1_f = k1_arr[cand_rows]
        k2_f = k2_arr[cand_rows]

        seen: Set[int] = set()
        seen_add = seen.add
        acc_rows: List[int] = []
        acc_g1: List[int] = []
        acc_g2: List[int] = []
        acc_im1: List[int] = []
        acc_im2: List[int] = []
        acc_k1: List[int] = []
        acc_k2: List[int] = []
        for r_idx, g1, g2, i1_p, i2_p, k1, k2 in zip(
            cand_rows.tolist(),
            g1_f.tolist(),
            g2_f.tolist(),
            i1_f.tolist(),
            i2_f.tolist(),
            k1_f.tolist(),
            k2_f.tolist(),
        ):
            if g1 not in seen and g2 not in seen and g1 != g2:
                seen_add(g1)
                seen_add(g2)
                acc_rows.append(r_idx)
                acc_g1.append(g1)
                acc_g2.append(g2)
                acc_im1.append(img_ids[i1_p])
                acc_im2.append(img_ids[i2_p])
                acc_k1.append(k1)
                acc_k2.append(k2)
        n_acc = len(acc_rows)
        if n_acc == 0:
            return 0
        next_pid = self._next_pt_id
        end_pid = next_pid + n_acc
        self._next_pt_id = end_pid
        pids_arr = np.arange(next_pid, end_pid, dtype=np.int64)
        all_kp2p[np.asarray(acc_g1, dtype=np.intp)] = pids_arr
        all_kp2p[np.asarray(acc_g2, dtype=np.intp)] = pids_arr
        self.pts3d_tracks.update(
            (pid, {im1: k1, im2: k2})
            for pid, im1, im2, k1, k2 in zip(
                range(next_pid, end_pid), acc_im1, acc_im2, acc_k1, acc_k2
            )
        )
        self._ensure_track_len_cap(end_pid - 1)
        self._pts3d_track_len[next_pid:end_pid] = 2
        self.pts3d_xyz.batch_update(pids_arr, pts_xyz[np.asarray(acc_rows, dtype=np.intp)])
        if self._unreg_kp_vis_cnt:
            added_by_img: Dict[int, List[int]] = defaultdict(list)
            for im1, im2, k1, k2 in zip(acc_im1, acc_im2, acc_k1, acc_k2):
                added_by_img[im1].append(k1)
                added_by_img[im2].append(k2)
            self._on_obs_added_batch(added_by_img)
        return n_acc

    def _add_observation(
        self, pid: int, iid: int, kidx: int, *, update_vis: bool = True
    ) -> bool:
        track = self.pts3d_tracks.get(pid)
        if track is None:
            return False
        if self.kp_to_pt3d[iid][kidx] != -1:
            return False
        if iid in track:
            return False
        track[iid] = kidx
        self._pts3d_track_len[pid] = len(track)
        self.kp_to_pt3d[iid][kidx] = pid
        if update_vis:
            self._on_obs_added(iid, kidx)
        return True

    def _delete_observation(
        self,
        pid: int,
        iid: int,
        *,
        removed_out: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        track = self.pts3d_tracks.get(pid)
        if track is None or iid not in track:
            return
        kidx = track.pop(iid)
        self._pts3d_track_len[pid] = len(track)
        if self.kp_to_pt3d[iid][kidx] == pid:
            self.kp_to_pt3d[iid][kidx] = -1
            if removed_out is not None:
                removed_out[iid].append(kidx)
            else:
                self._on_obs_removed(iid, kidx)
        if len(track) < 2:
            self._delete_point3d(pid, removed_out=removed_out)

    def _delete_point3d(
        self,
        pid: int,
        *,
        removed_out: Optional[Dict[int, List[int]]] = None,
    ) -> None:
        track = self.pts3d_tracks.pop(pid, None)
        self.pts3d_xyz.pop(pid, None)
        if 0 <= pid < self._pts3d_track_len.shape[0]:
            self._pts3d_track_len[pid] = 0
        if track is not None:
            kp_to_pt3d = self.kp_to_pt3d
            for iid, kidx in track.items():
                if kp_to_pt3d[iid][kidx] == pid:
                    kp_to_pt3d[iid][kidx] = -1
                    if removed_out is not None:
                        removed_out[iid].append(kidx)
                    else:
                        self._on_obs_removed(iid, kidx)

    def _merge_points3d(self, pid_keep: int, pid_drop: int) -> None:
        if pid_keep == pid_drop or pid_keep not in self.pts3d_tracks or pid_drop not in self.pts3d_tracks:
            return
        t_keep = self.pts3d_tracks[pid_keep]
        t_drop = self.pts3d_tracks[pid_drop]
        # Avoid conflicting image observations
        if not t_keep.keys().isdisjoint(t_drop):
            return
        w1, w2 = float(len(t_keep)), float(len(t_drop))
        self.pts3d_xyz[pid_keep] = (w1 * self.pts3d_xyz[pid_keep] + w2 * self.pts3d_xyz[pid_drop]) / (w1 + w2)
        kp_to_pt3d = self.kp_to_pt3d
        for iid, kidx in t_drop.items():
            t_keep[iid] = kidx
            kp_to_pt3d[iid][kidx] = pid_keep
        self._pts3d_track_len[pid_keep] = len(t_keep)
        if 0 <= pid_drop < self._pts3d_track_len.shape[0]:
            self._pts3d_track_len[pid_drop] = 0
        self.pts3d_tracks.pop(pid_drop, None)
        self.pts3d_xyz.pop(pid_drop, None)

    # ------------------------------------------------------------------
    # Initial Pair Selection & Two-View Initialization
    # ------------------------------------------------------------------

    def _reset_reconstruction_state(self) -> None:
        """Reset all poses, 3D points, tracks, camera intrinsics, and visibility state."""
        self.poses.clear()
        self.pts3d_xyz.clear()
        self.pts3d_tracks.clear()
        self._pts3d_track_len[:] = 0
        self._all_kp_to_pt3d[:] = -1
        self._init_pair = None
        self._next_pt_id = 1
        for cid, params in self._last_valid_cam_params.items():
            if cid in self.cameras:
                self.cameras[cid].params = params.copy()
        self._rebuild_visibility_index()

    def _estimate_seed(self, i: int, j: int) -> TwoViewGeometry | None:
        if (i, j) not in self._seed_geometries:
            matches = self.graph.get_pair_matches(i, j)
            if not len(matches):
                return None
            x1, x2 = self.features[i].keypoints, self.features[j].keypoints
            if np.any(matches < 0) or np.any(matches[:, 0] >= len(x1)) or np.any(matches[:, 1] >= len(x2)):
                raise ValueError(f"Invalid keypoint index for pair {(i, j)}")
            # Resolve via package namespace so monkeypatching pallax.solvers.sfm.estimate_two_view_geometry works
            sfm_pkg = sys.modules.get("pallax.solvers.sfm")
            est_fn = getattr(sfm_pkg, "estimate_two_view_geometry", estimate_two_view_geometry)
            # Reuse verified batch geometry under default seed options to avoid redundant
            # single-pair GPU RANSAC XLA cold compiles when poses & tri angles are already computed.
            existing, flipped = self.graph.get_pair(i, j)
            if (
                est_fn is estimate_two_view_geometry
                and existing is not None
                and existing.config_type in ("CALIBRATED", "UNCALIBRATED", "PLANAR", "PLANAR_OR_PANORAMIC", "PANORAMIC")
                and existing.R is not None
                and existing.t is not None
                and existing.median_tri_angle_deg is not None
                and np.isfinite(existing.R).all()
                and np.isfinite(existing.t).all()
                and np.isfinite(existing.median_tri_angle_deg)
                and self.cfg.init_max_error == 4.0
                and self.cfg.random_seed == -1
                and self.cfg.init_image_id1 == -1
                and self.cfg.init_image_id2 == -1
            ):
                if float(np.linalg.norm(existing.t)) <= 0.5:
                    self._seed_geometries[i, j] = None
                else:
                    R_use = existing.R.T.copy() if flipped else existing.R.copy()
                    t_use = (-existing.R.T @ existing.t).copy() if flipped else existing.t.copy()
                    self._seed_geometries[i, j] = TwoViewGeometry(
                        config_type=existing.config_type,
                        E=existing.E.T.copy() if (flipped and existing.E is not None) else existing.E,
                        F=existing.F.T.copy() if (flipped and existing.F is not None) else existing.F,
                        H=existing.H,
                        R=R_use,
                        t=t_use,
                        inlier_matches=matches.copy(),
                        inlier_mask=np.ones((len(matches),), dtype=bool),
                        num_inliers=int(len(matches)),
                        homography_inliers=existing.homography_inliers,
                        median_tri_angle_deg=float(existing.median_tri_angle_deg),
                    )
            else:
                opts = TwoViewConfig(
                    max_epipolar_error=self.cfg.init_max_error,
                    max_homography_error=self.cfg.init_max_error,
                    min_num_inliers=min(15, self.cfg.init_min_num_inliers),
                    seed=self._seed,
                )
                self._seed_geometries[i, j] = est_fn(
                    x1,
                    x2,
                    matches,
                    self.cameras[self.image_metas[i].camera_id],
                    self.cameras[self.image_metas[j].camera_id],
                    config=opts,
                    detect_watermarks=False,
                )
        return self._seed_geometries[i, j]

    def _seed_thresholds(self):
        count, angle = self.cfg.init_min_num_inliers, self.cfg.init_min_tri_angle_deg
        yield count, angle
        for _ in range(2):
            count = max(1, count // 2)
            yield count, angle
            angle /= 2
            yield count, angle

    def _seed_pair_triplet_consistent(self, i: int, j: int, R_ij: np.ndarray) -> bool:
        """Check that a candidate seed pair's rotation agrees with common calibrated neighbors."""
        common = self.graph.neighbors.get(i, set()) & self.graph.neighbors.get(j, set())
        if len(common) < 2:
            return True
        errs: List[float] = []
        for k in sorted(common):
            if k == i or k == j:
                continue
            g_ik, fl_ik = self.graph.get_pair(i, k)
            g_jk, fl_jk = self.graph.get_pair(j, k)
            if (
                g_ik is None
                or g_jk is None
                or g_ik.R is None
                or g_jk.R is None
                or g_ik.config_type != "CALIBRATED"
                or g_jk.config_type != "CALIBRATED"
                or not (np.all(np.isfinite(g_ik.R)) and np.all(np.isfinite(g_jk.R)))
            ):
                continue
            R_ik = g_ik.R.T if fl_ik else g_ik.R
            R_jk = g_jk.R.T if fl_jk else g_jk.R
            R_loop = R_ik.T @ R_jk @ R_ij
            cos_a = float(np.clip(0.5 * (np.trace(R_loop) - 1.0), -1.0, 1.0))
            errs.append(float(np.degrees(np.arccos(cos_a))))
            if len(errs) >= 12:
                break
        if len(errs) < 2:
            return True
        n_good = sum(1 for a in errs if a <= 15.0)
        return (n_good >= 1 and (float(n_good) / float(len(errs))) >= 0.25) or float(np.median(errs)) <= 15.0

    def _initial_pairs(self, *, retry_at_lower_angle: bool = False):
        """Visit images with focal priors first, then prefer the most correspondences."""
        graph = self.graph
        first, second = self.cfg.init_image_id1, self.cfg.init_image_id2
        if first == -1:
            first, second = second, first

        def rank(i, count):
            cam = self.cameras[self.image_metas[i].camera_id]
            return not cam.prior_focal_length, -count, i

        order = (
            [first]
            if first != -1
            else sorted(graph.neighbors, key=lambda i: rank(i, graph.num_correspondences(i)))
        )
        pairs = []
        seen = set()
        for i in order:
            neighbors = graph.neighbors.get(i, ())
            if second != -1:
                neighbors = [second] if second in neighbors else []
            for j in sorted(neighbors, key=lambda j: rank(j, graph.get_pair(i, j)[0].num_inliers)):
                if j not in seen:
                    pairs.append((i, j))
            seen.add(i)

        tried = {}
        for min_inliers, min_angle in self._seed_thresholds():
            registrations = defaultdict(int)
            for i, j in pairs:
                if (i, j) in tried and (not retry_at_lower_angle or tried[i, j] <= min_angle):
                    continue
                if registrations[i] >= self.cfg.init_max_reg_trials:
                    continue
                if graph.get_pair(i, j)[0].num_inliers < min_inliers:
                    continue
                g = self._estimate_seed(i, j)
                if g is None or g.num_inliers < min_inliers or not g.median_tri_angle_deg > min_angle:
                    continue
                if not abs(g.t[2]) < self.cfg.init_max_forward_motion:
                    continue
                if (
                    first == -1
                    and second == -1
                    and g.R is not None
                    and np.all(np.isfinite(g.R))
                    and not self._seed_pair_triplet_consistent(i, j, g.R)
                ):
                    continue
                registrations[i] += 1
                registrations[j] += 1
                tried[i, j] = min_angle
                yield (i, j), min_angle

    def select_initial_pair_candidates(self, max_trials: Optional[int] = None) -> List[Tuple[int, int]]:
        limit = self.cfg.init_num_trials if max_trials is None else max_trials
        return [pair for pair, _ in islice(self._initial_pairs(), max(0, limit))]

    def select_initial_pair(self) -> Optional[Tuple[int, int]]:
        return next((pair for pair, _ in self._initial_pairs()), None)

    def initialize_two_view(self, img1: int, img2: int, *, min_angle: float | None = None) -> bool:
        """Triangulate at the current seed angle, then adjust and normalize the initial model."""
        tvg = self._estimate_seed(img1, img2)
        if tvg is None or not abs(tvg.t[2]) < self.cfg.init_max_forward_motion:
            return False
        if min_angle is None:
            min_angle = next(
                (a for n, a in self._seed_thresholds() if tvg.num_inliers >= n and tvg.median_tri_angle_deg > a),
                None,
            )
            if min_angle is None:
                return False
        self.poses[img1] = (np.eye(3), np.zeros(3))
        self.poses[img2] = (tvg.R.copy(), tvg.t.copy())
        self._mark_image_registered(img1)
        self._mark_image_registered(img2)
        self._init_pair = (img1, img2)

        if not self._triangulate_pairs_batch([(img1, img2)], min_angle=min_angle):
            self._reset_reconstruction_state()
            return False
        saved_params = self._last_valid_cam_params.copy()
        self.run_global_ba()
        centers = np.array([-R.T @ t for R, t in self.poses.values()])
        baseline = np.linalg.norm(centers[0] - centers[1])
        if baseline > 1e-12 and not self.rig_specs:
            scale, origin = 10.0 / baseline, centers.mean(axis=0)
            for iid, (R, t) in self.poses.items():
                self.poses[iid] = R, scale * (t + R @ origin)
            if self.pts3d_xyz:
                pids_arr = np.fromiter(self.pts3d_xyz.keys(), dtype=np.int64, count=len(self.pts3d_xyz))
                self.pts3d_xyz.batch_update(pids_arr, scale * (self.pts3d_xyz.gather(pids_arr) - origin[None, :]))
        self._filter_observations()
        if len(self.pts3d_xyz) < self.cfg.abs_pose_min_num_inliers:
            self._last_valid_cam_params = saved_params
            self._reset_reconstruction_state()
            return False
        return True

    # ------------------------------------------------------------------
    # Next-Best-View Selection & Registration
    # ------------------------------------------------------------------

    def _gather_2d3d_correspondences(self, img_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Collect deduplicated 2D-3D correspondences for an unregistered image.

        Returns ``(kp_idxs, pt3d_ids, pts2d_px, pts3d_xyz)``.
        """
        poses = self.poses
        kp_to_pt3d = self.kp_to_pt3d
        track_len = self._pts3d_track_len
        tlen_cap = track_len.shape[0]

        ku_parts: List[np.ndarray] = []
        pid_parts: List[np.ndarray] = []
        for nb_img in self.graph.neighbors.get(img_id, ()):
            if nb_img not in poses:
                continue
            matches = self.graph.get_pair_matches(img_id, nb_img)
            if matches.shape[0] == 0:
                continue
            pids = kp_to_pt3d[nb_img][matches[:, 1]]
            valid = (pids >= 0) & (pids < tlen_cap)
            if np.any(valid):
                pids_v = pids[valid]
                alive = track_len[pids_v] > 0
                if np.any(alive):
                    ku_parts.append(matches[valid, 0][alive].astype(np.int32, copy=False))
                    pid_parts.append(pids_v[alive])

        if not ku_parts:
            return (
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
            )

        kp_arr, pid_arr = _dedup_2d3d_votes(
            np.concatenate(ku_parts, axis=0),
            np.concatenate(pid_parts, axis=0),
        )
        pts2d = self._kpts_f64[img_id][kp_arr]
        pts3d = self.pts3d_xyz.gather(pid_arr).copy()
        return kp_arr, pid_arr, pts2d, pts3d

    def _find_next_images(self, min_vis_override: Optional[int] = None) -> List[Tuple[int, float]]:
        """Rank unregistered images in O(N) via incremental visibility & 4x4 grid counts."""
        min_vis = int(self.cfg.abs_pose_min_num_inliers if min_vis_override is None else min_vis_override)
        candidates: List[Tuple[int, float]] = []
        for iid in sorted(self._unreg_num_vis_kpts.keys()):
            n_vis = self._unreg_num_vis_kpts[iid]
            if n_vis < min_vis:
                continue
            grid = self._unreg_grid_counts[iid]
            n_cells = 16 - grid.count(0) if isinstance(grid, list) else int(np.count_nonzero(grid))
            score = float(n_vis) + 15.0 * float(n_cells)
            candidates.append((iid, score))
        candidates.sort(key=lambda x: -x[1])
        return candidates

    def _median_neighbor_rot_err_deg(self, img_id: int, R_cand: np.ndarray) -> Optional[float]:
        """Median rotation disagreement (deg) of ``R_cand`` vs already-registered calibrated neighbors."""
        nb_ids = self._rot_nb_ids.get(img_id)
        if not nb_ids:
            return None
        poses = self.poses
        hit_idx = [k for k, nb in enumerate(nb_ids) if nb in poses]
        if len(hit_idx) < 3:
            return None
        R_nbs = np.stack([poses[nb_ids[k]][0] for k in hit_idx], axis=0)
        R_pred = self._rot_nb_RrelT[img_id][hit_idx] @ R_nbs
        traces = np.einsum("ij,nij->n", R_cand, R_pred)
        cos_a = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
        return float(np.median(np.degrees(np.arccos(cos_a))))

    def register_next_image(self, img_id: int, step_idx: int, relaxed: bool = False) -> bool:
        """Register an image via GPU Lambda-Twist P3P-RANSAC + LM refinement."""
        min_inl = (
            min(15, int(self.cfg.abs_pose_min_num_inliers))
            if relaxed
            else int(self.cfg.abs_pose_min_num_inliers)
        )
        min_ratio = 0.15 if relaxed else float(self.cfg.abs_pose_min_inlier_ratio)
        kp_arr, pid_arr, pts2d, pts3d = self._gather_2d3d_correspondences(img_id)
        if kp_arr.shape[0] < min_inl:
            return False

        cam = self.cameras[self.image_metas[img_id].camera_id]
        pnp_cfg = self._pnp_cfg_relaxed if relaxed else self._pnp_cfg
        pnp_res = estimate_absolute_pose(
            pts2d, pts3d, cam, config=pnp_cfg, seed_offset=step_idx * 97 + img_id
        )
        if (
            pnp_res is None
            or pnp_res.num_inliers < min_inl
            or (pnp_res.num_inliers / float(max(kp_arr.shape[0], 1))) < min_ratio
        ):
            return False

        # View-graph rotation sanity guard against spurious wide-threshold P3P local minima:
        # if >=3 registered neighbors unanimously disagree by >25 deg and inlier ratio is low,
        # retry once with a tight 4px threshold before rejecting this registration attempt.
        inlier_ratio = pnp_res.num_inliers / float(max(kp_arr.shape[0], 1))
        med_rot_err = self._median_neighbor_rot_err_deg(img_id, pnp_res.R)
        if med_rot_err is not None and med_rot_err > 25.0 and inlier_ratio < 0.60:
            tight_cfg = replace(pnp_cfg, max_reproj_error=min(4.0, float(pnp_cfg.max_reproj_error)))
            pnp_retry = estimate_absolute_pose(
                pts2d, pts3d, cam, config=tight_cfg, seed_offset=step_idx * 193 + img_id + 17
            )
            if pnp_retry is not None and pnp_retry.num_inliers >= min_inl:
                retry_err = self._median_neighbor_rot_err_deg(img_id, pnp_retry.R)
                if retry_err is None or retry_err <= 25.0:
                    pnp_res = pnp_retry
                    med_rot_err = retry_err
            if med_rot_err is not None and med_rot_err > 25.0:
                return False

        self.poses[img_id] = (pnp_res.R, pnp_res.t)
        self._mark_image_registered(img_id)

        # Attach inlier observations to existing 3D tracks
        inlier_idx = np.nonzero(pnp_res.inlier_mask)[0]
        added_kps: List[int] = []
        for pid, kidx in zip(pid_arr[inlier_idx].tolist(), kp_arr[inlier_idx].tolist()):
            if self._add_observation(pid, img_id, kidx, update_vis=False):
                added_kps.append(kidx)
        if added_kps:
            self._on_obs_added_batch({img_id: added_kps})
        return True

    # ------------------------------------------------------------------
    # Local & Global GPU Bundle Adjustment
    # ------------------------------------------------------------------

    def _run_ba_subset(
        self,
        variable_img_ids: List[int],
        fixed_ids: Set[int],
        ba_cfg,
    ) -> Set[int]:
        """Pack a subset of images & observed 3D points and run GPU Schur-Complement BA."""
        var_set = set(variable_img_ids)
        # Collect 3D points observed by variable images in O(K_local) via contiguous arrays
        if len(var_set) < len(self.poses):
            kp_chunks = [self.kp_to_pt3d[iid] for iid in variable_img_ids if iid in self.kp_to_pt3d]
            if not kp_chunks:
                return set()
            flat_local = np.concatenate(kp_chunks, axis=0)
            cand_pids = np.unique(flat_local[flat_local >= 0])
            if cand_pids.size == 0:
                return set()
            pt_ids_arr = cand_pids[self._pts3d_track_len[cand_pids] >= 2]
        else:
            all_pids = np.fromiter(self.pts3d_tracks.keys(), dtype=np.int64, count=len(self.pts3d_tracks))
            if all_pids.size == 0:
                return set()
            all_pids.sort()
            pt_ids_arr = all_pids[self._pts3d_track_len[all_pids] >= 2]

        if pt_ids_arr.size == 0:
            return set()
        active_pt_ids = set(pt_ids_arr.tolist())

        # Pack observations & discover boundary cameras in one C-speed pass over _all_kp_to_pt3d
        reg_ids = sorted(self.poses.keys())
        reg_to_idx = {iid: idx for idx, iid in enumerate(reg_ids)}
        obs_reg_arr, obs_pt_arr, obs_kp_arr = self._pack_track_observations_fast(reg_to_idx, pt_ids_arr)
        if len(obs_reg_arr) < 10:
            return active_pt_ids

        # Restrict camera list strictly to variable + fixed + observing boundary cameras
        used_mask = np.zeros(len(reg_ids), dtype=bool)
        used_mask[obs_reg_arr] = True
        for iid in var_set | fixed_ids:
            r_idx = reg_to_idx.get(iid)
            if r_idx is not None:
                used_mask[r_idx] = True
        if bool(np.all(used_mask)):
            img_ids = reg_ids
            obs_img_arr = obs_reg_arr
        else:
            keep_reg_idx = np.nonzero(used_mask)[0]
            img_ids = [reg_ids[int(i)] for i in keep_reg_idx]
            remap = np.full(len(reg_ids), -1, dtype=np.int32)
            remap[keep_reg_idx] = np.arange(keep_reg_idx.shape[0], dtype=np.int32)
            obs_img_arr = remap[obs_reg_arr]

        # Pack cameras used by these images
        cam_ids = sorted({self.image_metas[iid].camera_id for iid in img_ids})
        cam_to_idx = {cid: idx for idx, cid in enumerate(cam_ids)}
        cam_list = [self.cameras[cid] for cid in cam_ids]
        img_cam_indices = np.array(
            [cam_to_idx[self.image_metas[iid].camera_id] for iid in img_ids], dtype=np.int32
        )

        Rs = np.stack([self.poses[iid][0] for iid in img_ids], axis=0)
        ts = np.stack([self.poses[iid][1] for iid in img_ids], axis=0)
        pts3d = self.pts3d_xyz.gather(pt_ids_arr).copy()

        # Pack optional pose priors once the model is aligned to the metric prior world frame
        prior_pos_np: Optional[np.ndarray] = None
        prior_w_np: Optional[np.ndarray] = None
        num_priors_in_sub = 0
        if self._prior_aligned and self.pose_priors:
            p_pos = np.zeros((len(img_ids), 3), dtype=np.float64)
            p_w = np.zeros((len(img_ids), 3), dtype=np.float64)
            for idx, iid in enumerate(img_ids):
                if iid in self.pose_priors:
                    p_pos[idx] = self.pose_priors[iid]
                    p_w[idx] = self.pose_prior_weights.get(
                        iid, np.full(3, self.pose_prior_weight, dtype=np.float64)
                    )
                    if np.any(p_w[idx] > 0.0):
                        num_priors_in_sub += 1
            if num_priors_in_sub >= 1:
                prior_pos_np = p_pos
                prior_w_np = p_w

        fixed_mask = np.array(
            [(iid in fixed_ids) or (iid not in var_set) for iid in img_ids], dtype=bool
        )
        # When >= 3 images in a Global/full BA have pose priors, priors anchor the 7-DoF world gauge!
        if num_priors_in_sub >= 3 and len(var_set) == len(img_ids):
            fixed_mask[:] = False
        elif not np.any(fixed_mask) and num_priors_in_sub < 3:
            fixed_mask[0] = True

        obs_xy_arr = self._gather_obs_xy_by_img(img_ids, obs_img_arr, obs_kp_arr)

        res, finite_ok, cand_cam_params = _run_validated_ba(
            Rs,
            ts,
            pts3d,
            cam_list,
            img_cam_indices,
            obs_img_arr,
            obs_pt_arr,
            obs_xy_arr,
            ba_cfg,
            fixed_img_mask=fixed_mask,
            pose_prior_positions=prior_pos_np,
            pose_prior_weights=prior_w_np,
            base_cam_params=[self._last_valid_cam_params[cid] for cid in cam_ids],
            min_focal_length_ratio=float(self.cfg.min_focal_length_ratio),
            max_focal_length_ratio=float(self.cfg.max_focal_length_ratio),
            max_extra_param=float(self.cfg.max_extra_param),
            ba_fn=run_bundle_adjustment,
        )
        if not finite_ok:
            return active_pt_ids

        # Write refined state back
        for idx, iid in enumerate(img_ids):
            if not fixed_mask[idx]:
                self.poses[iid] = (res.Rs[idx].copy(), res.ts[idx].copy())
        self.pts3d_xyz.batch_update(pt_ids_arr, res.pts3d)
        if cand_cam_params is not None:
            for c_idx, cid in enumerate(cam_ids):
                self.cameras[cid].params = cand_cam_params[c_idx]
                self._last_valid_cam_params[cid] = cand_cam_params[c_idx].copy()
        return active_pt_ids

    def run_local_ba(self, center_img_id: int) -> Set[int]:
        """Optimize the most covisible local neighborhood around ``center_img_id``."""
        shared_counts: Dict[int, int] = defaultdict(int)
        kp_pids = self.kp_to_pt3d[center_img_id]
        pts3d_tracks = self.pts3d_tracks
        poses = self.poses
        for pid in kp_pids[kp_pids >= 0].tolist():
            tr = pts3d_tracks.get(pid)
            if tr is not None:
                for nb in tr.keys():
                    if nb != center_img_id and nb in poses:
                        shared_counts[nb] += 1

        neighbors_ranked = sorted(shared_counts.keys(), key=lambda x: -shared_counts[x])
        local_imgs = [center_img_id] + neighbors_ranked[: max(1, self.cfg.local_ba_num_images - 1)]

        fixed_ids: Set[int] = set()
        if self._init_pair is not None:
            if self._init_pair[0] in self.poses:
                fixed_ids.add(self._init_pair[0])
            # Keep second seed camera fixed while all registered cameras fit in the local
            # window (no fixed boundary cameras exist yet to anchor global scale).
            if len(self.poses) <= max(3, int(self.cfg.local_ba_num_images)) and self._init_pair[1] in self.poses:
                fixed_ids.add(self._init_pair[1])

        ba_cfg = self.cfg.local_ba
        if len(self.poses) < 3:
            ba_cfg = replace(ba_cfg, refine_focal_length=False, refine_extra_params=False)
        self._last_local_imgs = set(local_imgs)
        return self._run_ba_subset(local_imgs, fixed_ids=fixed_ids, ba_cfg=ba_cfg)

    def _maybe_align_to_pose_priors(self, force: bool = False) -> bool:
        """Align current incremental reconstruction to metric Cartesian/ENU pose priors via robust Sim(3)."""
        if not self.pose_priors or (self._prior_aligned and not force):
            return self._prior_aligned
        src_list: List[np.ndarray] = []
        dst_list: List[np.ndarray] = []
        for iid in sorted(self.poses.keys()):
            if iid not in self.pose_priors:
                continue
            R_i, t_i = self.poses[iid]
            c_i = -R_i.T @ t_i
            p_i = self.pose_priors[iid]
            if np.all(np.isfinite(c_i)) and np.all(np.isfinite(p_i)):
                src_list.append(c_i)
                dst_list.append(p_i)
        if len(src_list) < 3:
            return False
        ok, s_al, R_al, t_al = _align_centers_sim3(
            np.stack(src_list, axis=0), np.stack(dst_list, axis=0)
        )
        if not ok:
            return False
        # Transform all camera poses & 3D points into metric pose-prior frame:
        #   R' = R @ R_al^T, C' = s * R_al @ C + t_al, t' = -R' @ C', X' = s * R_al @ X + t_al
        for iid in list(self.poses.keys()):
            R_old, t_old = self.poses[iid]
            C_old = -R_old.T @ t_old
            R_new = R_old @ R_al.T
            C_new = s_al * (R_al @ C_old) + t_al
            self.poses[iid] = (R_new, -R_new @ C_new)
        if self.pts3d_xyz:
            pids_arr = np.fromiter(self.pts3d_xyz.keys(), dtype=np.int64, count=len(self.pts3d_xyz))
            pts_old = self.pts3d_xyz.gather(pids_arr)
            self.pts3d_xyz.batch_update(pids_arr, s_al * (pts_old @ R_al.T) + t_al[None, :])
        self._prior_aligned = True
        return True

    def _estimate_rig_scale(self, r_idx: int) -> float:
        """Estimate reconstruction-units per metric-unit ratio from already-registered multi-sensor rig frames."""
        sub_frames = {k: v for k, v in self._rig_frames.items() if k[0] == r_idx and len(v) >= 2}
        if not sub_frames:
            return 1.0
        centers_reg = {iid: -(R.T @ t) for iid, (R, t) in self.poses.items()}
        s_metric = estimate_rig_metric_scale(centers_reg, sub_frames, self.rig_specs)
        return (1.0 / s_metric) if s_metric is not None else 1.0

    def _register_rig_siblings(self, registered_iid: int, verbose: bool = False) -> List[int]:
        """Propagate rigid rig-frame pose to unregistered sibling sensors captured at the same timestamp."""
        if not self.rig_specs or registered_iid not in self._img_to_rig:
            return []
        r_idx, s_idx, frame_key = self._img_to_rig[registered_iid]
        rig = self.rig_specs[r_idx]
        spec_src = rig.cameras[s_idx]
        if not spec_src.has_extrinsics:
            return []
        rig_scale = 1.0 if self._prior_aligned else self._estimate_rig_scale(r_idx)
        R_src, t_src = self.poses[registered_iid]
        # X_src = rel_R @ (R_f @ X_w + t_f) + rig_scale * rel_t
        R_f = spec_src.rel_R.T @ R_src
        t_f = spec_src.rel_R.T @ (t_src - rig_scale * spec_src.rel_t)

        added_siblings: List[int] = []
        smap = self._rig_frames.get((r_idx, frame_key), {})
        for sib_s_idx, sib_iid in sorted(smap.items()):
            if sib_iid in self.poses or sib_iid not in self.image_metas:
                continue
            spec_sib = rig.cameras[sib_s_idx]
            if not spec_sib.has_extrinsics:
                continue
            R_sib = spec_sib.rel_R @ R_f
            t_sib = spec_sib.rel_R @ t_f + rig_scale * spec_sib.rel_t
            if not (np.all(np.isfinite(R_sib)) and np.all(np.isfinite(t_sib))):
                continue

            # Verify candidate sibling pose against existing 3D tracks BEFORE committing!
            cam = self.cameras[self.image_metas[sib_iid].camera_id]
            cand_kps, cand_pids, pts2d_c, pts3d_c = self._gather_2d3d_correspondences(sib_iid)
            inlier_pairs: List[Tuple[int, int]] = []
            n_cand = int(cand_kps.shape[0])
            if n_cand > 0:
                proj, zs = batch_project_observations(
                    np.asarray(R_sib, dtype=np.float64)[None, :, :],
                    np.asarray(t_sib, dtype=np.float64)[None, :],
                    cam.to_unified()[None, :],
                    pts3d_c,
                    np.zeros(n_cand, dtype=np.int32),
                    np.arange(n_cand, dtype=np.int32),
                )
                errs = np.linalg.norm(proj - pts2d_c, axis=-1)
                inl_mask = (zs > 1e-4) & np.isfinite(errs) & (errs <= self.cfg.abs_pose_max_error * 1.5)
                if np.any(inl_mask):
                    inlier_pairs = list(zip(cand_kps[inl_mask].tolist(), cand_pids[inl_mask].tolist()))
                # Reject grossly inconsistent propagated pose (e.g. wrong scale) when overlap exists
                if n_cand >= 10 and len(inlier_pairs) < max(4, int(0.15 * n_cand)):
                    continue

            self.poses[sib_iid] = (R_sib, t_sib)
            self._mark_image_registered(sib_iid)
            if inlier_pairs:
                added_kps: List[int] = []
                for kp_idx, pid in inlier_pairs:
                    if self._add_observation(pid, sib_iid, kp_idx, update_vis=False):
                        added_kps.append(kp_idx)
                if added_kps:
                    self._on_obs_added_batch({sib_iid: added_kps})
            n_tri = self.triangulate_image(sib_iid)
            added_siblings.append(sib_iid)
            if verbose:
                print(
                    f"[SfM Rig] Propagated sibling image {sib_iid} (rig={rig.rig_id}, frame='{frame_key}', +{n_tri} pts)"
                )
        return added_siblings

    def _normalize_reconstruction(self, extent: float = 10.0) -> None:
        """COLMAP-style robust centroid & scale normalization (prevents scale drift across loops)."""
        if self._prior_aligned or self.rig_specs or len(self.poses) < 2:
            return
        centers = np.stack([-R.T @ t for R, t in self.poses.values()], axis=0)
        if not np.all(np.isfinite(centers)):
            return
        pids_arr: Optional[np.ndarray] = None
        pts_all: Optional[np.ndarray] = None
        if len(self.pts3d_xyz) >= 10:
            pids_arr = np.fromiter(self.pts3d_xyz.keys(), dtype=np.int64, count=len(self.pts3d_xyz))
            pts_all = self.pts3d_xyz.gather(pids_arr)
            pts = pts_all[np.all(np.isfinite(pts_all), axis=-1)]
        else:
            pts = centers
        if pts.shape[0] < 2:
            pts = centers
        lo = np.percentile(pts, 10.0, axis=0)
        hi = np.percentile(pts, 90.0, axis=0)
        cur_extent = float(np.linalg.norm(hi - lo))
        if not np.isfinite(cur_extent) or cur_extent < 1e-6:
            cur_extent = float(np.linalg.norm(np.max(centers, axis=0) - np.min(centers, axis=0)))
        if not np.isfinite(cur_extent) or cur_extent < 1e-6:
            return
        origin = 0.5 * (lo + hi)
        scale = float(extent) / cur_extent
        # Skip tiny no-op rescalings to avoid unnecessary floating-point churn
        if 0.5 <= scale <= 2.0 and float(np.linalg.norm(origin)) < float(extent):
            return
        for iid, (R, t) in list(self.poses.items()):
            self.poses[iid] = (R, scale * (t + R @ origin))
        if self.pts3d_xyz:
            if pids_arr is None:
                pids_arr = np.fromiter(self.pts3d_xyz.keys(), dtype=np.int64, count=len(self.pts3d_xyz))
                pts_all = self.pts3d_xyz.gather(pids_arr)
            self.pts3d_xyz.batch_update(pids_arr, scale * (pts_all - origin[None, :]))

    def run_global_ba(self) -> None:
        """Run full Global GPU Bundle Adjustment over all registered images & points."""
        reg_ids = sorted(self.poses.keys())
        if len(reg_ids) < 2:
            return
        if self.pose_priors and not self._prior_aligned:
            self._maybe_align_to_pose_priors()
        anchor = self._init_pair[0] if (self._init_pair and self._init_pair[0] in self.poses) else reg_ids[0]
        fixed_arg: Set[int] = (
            set()
            if (self._prior_aligned and len([i for i in reg_ids if i in self.pose_priors]) >= 3)
            else {anchor}
        )
        ba_cfg = self.cfg.global_ba
        if len(reg_ids) < 3:
            ba_cfg = replace(ba_cfg, refine_focal_length=False, refine_extra_params=False)
        self._run_ba_subset(reg_ids, fixed_ids=fixed_arg, ba_cfg=ba_cfg)
        self._normalize_reconstruction()

    # ------------------------------------------------------------------
    # Image Filtering & Final Reconstruction Export
    # ------------------------------------------------------------------

    def _deregister_image(self, img_id: int) -> None:
        """Remove a poorly anchored or exploded image and its observations cleanly."""
        if img_id not in self.poses:
            return
        kp_pids = self.kp_to_pt3d[img_id]
        for pid in np.unique(kp_pids[kp_pids >= 0]).tolist():
            self._delete_observation(int(pid), img_id)
        self.kp_to_pt3d[img_id][:] = -1
        del self.poses[img_id]

    def _filter_bad_images(
        self,
        deregistered_once: Optional[Set[int]] = None,
        min_observations: int = 10,
        max_center_radius_mult: float = 15.0,
    ) -> int:
        """COLMAP-style FilterImages: drop cameras with too few observations or wildly exploded centers."""
        if len(self.poses) < 8:
            return 0
        if self._init_pair is None:
            protected: Set[int] = set()
        elif len(self.poses) >= 12:
            # Once the map is established, only the gauge anchor needs protection so a
            # corrupted second seed camera can still be deregistered and cleanly relocalized.
            protected = {self._init_pair[0]}
        else:
            protected = set(self._init_pair)
        img_ids = sorted(self.poses.keys())
        centers = np.stack([-self.poses[i][0].T @ self.poses[i][1] for i in img_ids], axis=0)
        valid_c = np.all(np.isfinite(centers), axis=-1)
        if np.any(valid_c):
            med_c = np.median(centers[valid_c], axis=0)
            dists = np.where(
                valid_c, np.linalg.norm(centers - med_c[None, :], axis=-1), np.inf
            )
            med_rad = float(np.median(dists[valid_c]))
        else:
            dists = np.full(len(img_ids), np.inf, dtype=np.float64)
            med_rad = 0.0
        obs_counts = np.array(
            [int(np.count_nonzero(self.kp_to_pt3d[i] >= 0)) for i in img_ids], dtype=np.int32
        )
        med_obs = float(np.median(obs_counts)) if obs_counts.size else 0.0
        weak_obs_th = min(30, max(15, int(0.05 * med_obs)))
        bad_imgs: List[int] = []
        for idx, iid in enumerate(img_ids):
            if iid in protected:
                continue
            if deregistered_once is not None and iid in deregistered_once:
                continue
            n_obs = int(obs_counts[idx])
            exploded = (not bool(valid_c[idx])) or (not np.isfinite(dists[idx])) or (
                med_rad > 1e-6 and dists[idx] > max_center_radius_mult * med_rad
            )
            med_r_err = (
                self._median_neighbor_rot_err_deg(iid, self.poses[iid][0])
                if bool(valid_c[idx])
                else None
            )
            rot_bad = med_r_err is not None and (
                med_r_err > 40.0 or (n_obs < weak_obs_th and med_r_err > 20.0)
            )
            if n_obs < min_observations or exploded or rot_bad:
                bad_imgs.append(iid)
        if not bad_imgs:
            return 0
        self._unreg_kp_vis_cnt.clear()
        for iid in bad_imgs:
            self._deregister_image(iid)
            if deregistered_once is not None:
                deregistered_once.add(iid)
        self._rebuild_visibility_index()
        return len(bad_imgs)

    def build_reconstruction(self) -> Reconstruction:
        """Package current SfM state into a COLMAP-compatible Reconstruction."""
        rec = Reconstruction(
            cameras={
                cid: Camera(c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length)
                for cid, c in self.cameras.items()
            }
        )

        # Select >=2-view tracks first so image.point3D_ids stays in exact bijection with rec.points3D
        img_ids = sorted(self.poses.keys())
        img_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}
        valid_pids = [pid for pid in sorted(self.pts3d_xyz.keys()) if len(self.pts3d_tracks[pid]) >= 2]
        valid_pids_arr = np.asarray(valid_pids, dtype=np.int64)
        Rs_all = (
            np.stack([self.poses[iid][0] for iid in img_ids], axis=0)
            if img_ids
            else np.zeros((0, 3, 3), dtype=np.float64)
        )
        ts_all = (
            np.stack([self.poses[iid][1] for iid in img_ids], axis=0)
            if img_ids
            else np.zeros((0, 3), dtype=np.float64)
        )
        qvecs_all = (
            rotmat_to_qvec_np(Rs_all)
            if img_ids
            else np.zeros((0, 4), dtype=np.float64)
        )
        if valid_pids_arr.size > 0:
            max_valid_pid = int(valid_pids_arr[-1])
            valid_lut = np.zeros(max_valid_pid + 1, dtype=bool)
            valid_lut[valid_pids_arr] = True
        else:
            max_valid_pid = -1
            valid_lut = np.zeros(0, dtype=bool)

        # Build RegisteredImage records
        for idx, iid in enumerate(img_ids):
            meta = self.image_metas[iid]
            xys = self._kpts_f64[iid].copy()
            pids_raw = self.kp_to_pt3d[iid]
            if max_valid_pid >= 0:
                in_rng = (pids_raw >= 0) & (pids_raw <= max_valid_pid)
                safe_p = np.where(in_rng, pids_raw, 0)
                pids = np.where(in_rng & valid_lut[safe_p], pids_raw, -1).astype(np.int64)
            else:
                pids = np.full_like(pids_raw, -1, dtype=np.int64)
            rec.images[iid] = RegisteredImage(
                image_id=iid,
                name=meta.name,
                camera_id=meta.camera_id,
                qvec=qvecs_all[idx].copy(),
                tvec=ts_all[idx].copy(),
                xys=xys,
                point3D_ids=pids,
            )

        # Batch-compute exact per-point mean reprojection errors in ONE single GPU kernel call!
        if valid_pids and img_ids:
            cu_all = np.stack(
                [self.cameras[self.image_metas[iid].camera_id].to_unified() for iid in img_ids],
                axis=0,
            )
            pts_all = self.pts3d_xyz.gather(valid_pids_arr)
            obs_i, obs_p, obs_k = self._pack_track_observations_fast(img_to_idx, valid_pids_arr)
            obs_xy = self._gather_obs_xy_by_img(img_ids, obs_i, obs_k)
            proj_all, _ = batch_project_observations(Rs_all, ts_all, cu_all, pts_all, obs_i, obs_p)
            errors = np.linalg.norm(proj_all - obs_xy, axis=-1)
            n_vp = len(valid_pids)
            trk_counts = np.bincount(obs_p, minlength=n_vp)
            mean_errors = np.bincount(obs_p, weights=errors, minlength=n_vp) / np.maximum(
                trk_counts, 1
            )

            rgbs_final = _extract_track_rgb_colors(
                obs_i,
                obs_p,
                obs_k,
                img_ids,
                n_vp,
                self.image_metas,
                self.cameras,
                [self._kpts_f64[iid] for iid in img_ids],
            )

            pts_all_copy = pts_all.copy()
            errs_list = mean_errors.tolist()
            # Fast path: reuse already-packed observations sorted by (obs_p, obs_i) -> zero per-point np.array/sorted
            tlen_cap = self._pts3d_track_len.shape[0]
            can_slice_packed = (
                obs_p.size > 0
                and int(valid_pids_arr[-1]) < tlen_cap
                and bool(np.all(trk_counts == self._pts3d_track_len[valid_pids_arr]))
            )
            if can_slice_packed:
                order_pi = np.argsort(
                    obs_p.astype(np.int64) * np.int64(len(img_ids)) + obs_i.astype(np.int64)
                )
                img_ids_arr = np.asarray(img_ids, dtype=np.int32)
                all_iids = img_ids_arr[obs_i[order_pi]]
                all_kps = np.array(obs_k[order_pi], dtype=np.int32, copy=True)
                starts = np.empty(n_vp + 1, dtype=np.intp)
                starts[0] = 0
                np.cumsum(trk_counts, out=starts[1:])
                starts_list = starts.tolist()
                rec.points3D = {
                    pid: Point3D(
                        point3D_id=pid,
                        xyz=xyz_row,
                        rgb=rgb_row,
                        error=err,
                        image_ids=all_iids[s0:s1],
                        point2D_idxs=all_kps[s0:s1],
                    )
                    for pid, xyz_row, rgb_row, err, s0, s1 in zip(
                        valid_pids,
                        pts_all_copy,
                        rgbs_final,
                        errs_list,
                        starts_list,
                        starts_list[1:],
                    )
                }
            else:
                for p_idx, pid in enumerate(valid_pids):
                    track = self.pts3d_tracks[pid]
                    items = sorted(track.items())
                    rec.points3D[pid] = Point3D(
                        point3D_id=pid,
                        xyz=pts_all_copy[p_idx],
                        rgb=rgbs_final[p_idx],
                        error=errs_list[p_idx],
                        image_ids=np.array([iid for iid, _ in items], dtype=np.int32),
                        point2D_idxs=np.array([kidx for _, kidx in items], dtype=np.int32),
                    )
        return rec

    # ------------------------------------------------------------------
    # Full Incremental Mapping Driver
    # ------------------------------------------------------------------

    def reconstruct(self, verbose: bool = True) -> Reconstruction:
        """Execute full incremental Structure-from-Motion reconstruction."""
        for pair, angle in islice(self._initial_pairs(retry_at_lower_angle=True), self.cfg.init_num_trials):
            if self.initialize_two_view(*pair, min_angle=angle):
                init_pair = pair
                break
            if verbose:
                print(f"[SfM] Initial pair {pair} failed; trying next candidate...")
        else:
            raise RuntimeError("Failed to initialize a valid image pair for SfM.")
        self._seed_geometries.clear()

        if verbose:
            print(f"[SfM] Initialized pair {init_pair}: {len(self.pts3d_xyz)} 3D points")

        # Propagate rig siblings for the initial pair (if multi-camera rig is configured)
        if self.rig_specs:
            self._register_rig_siblings(init_pair[0], verbose=verbose)
            self._register_rig_siblings(init_pair[1], verbose=verbose)
        if self.pose_priors:
            self._maybe_align_to_pose_priors()

        last_global_ba_imgs = len(self.poses)
        last_global_ba_pts = len(self.pts3d_xyz)
        last_retri_imgs = len(self.poses)
        deregistered_once: Set[int] = set()
        step = 0

        while len(self.poses) < len(self.image_metas):
            registered_any = False
            for relaxed_mode in (False, True):
                min_vis = min(15, int(self.cfg.abs_pose_min_num_inliers)) if relaxed_mode else None
                candidates = self._find_next_images(min_vis_override=min_vis)
                if not candidates:
                    continue
                batch_cap = (
                    max(1, int(getattr(self.cfg, "batch_reg_max_images", 1)))
                    if (not relaxed_mode and len(self.poses) >= 6)
                    else 1
                )
                strong_vis_min = max(60, 3 * int(self.cfg.abs_pose_min_num_inliers))
                batch_reg_ids: List[int] = []
                for cand_id, _score in candidates:
                    if batch_reg_ids:
                        if len(batch_reg_ids) >= batch_cap:
                            break
                        n_vis_c = self._unreg_num_vis_kpts.get(cand_id, 0)
                        grid_c = self._unreg_grid_counts.get(cand_id)
                        n_cells_c = (
                            (16 - grid_c.count(0))
                            if isinstance(grid_c, list)
                            else (int(np.count_nonzero(grid_c)) if grid_c is not None else 0)
                        )
                        if n_vis_c < strong_vis_min or n_cells_c < 10:
                            break
                    step += 1
                    if self.register_next_image(cand_id, step_idx=step, relaxed=relaxed_mode):
                        batch_reg_ids.append(cand_id)
                        if len(batch_reg_ids) >= batch_cap:
                            break
                if batch_reg_ids:
                    n_new = self.triangulate_images_batch(batch_reg_ids)
                    for reg_id in batch_reg_ids:
                        if self.rig_specs:
                            self._register_rig_siblings(reg_id, verbose=verbose)
                    if self.pose_priors and not self._prior_aligned:
                        self._maybe_align_to_pose_priors()
                    # Pre-evaluate Global BA trigger so we skip redundant Local BA when
                    # Global BA runs immediately on the same small/early camera set.
                    n_imgs = len(self.poses)
                    n_pts = len(self.pts3d_xyz)
                    img_growth_hit = n_imgs >= int(np.ceil(last_global_ba_imgs * self.cfg.global_ba_ratio))
                    pts_ratio = (
                        self.cfg.global_ba_points_ratio
                        if n_imgs <= 12
                        else max(self.cfg.global_ba_points_ratio, 1.25)
                    )
                    trigger_global_ba = (
                        n_imgs - last_global_ba_imgs >= self.cfg.global_ba_freq_images
                        or img_growth_hit
                        or n_pts >= int(np.ceil(last_global_ba_pts * pts_ratio))
                    )
                    if not (trigger_global_ba and n_imgs <= max(12, int(self.cfg.local_ba_num_images))):
                        local_max_ref = 1 if trigger_global_ba else max(1, int(self.cfg.local_ba_max_refinements))
                        local_pts: Set[int] = set()
                        for _lref in range(local_max_ref):
                            local_pts = self.run_local_ba(batch_reg_ids[-1])
                            n_rem = self._filter_observations(target_pt_ids=local_pts)
                            n_comp, n_mrg = self.complete_and_merge_tracks(
                                max_rounds=1, target_img_ids=self._last_local_imgs | set(batch_reg_ids)
                            )
                            n_changed = n_rem + n_comp + n_mrg
                            n_local_obs = max(
                                sum(len(self.pts3d_tracks[p]) for p in local_pts if p in self.pts3d_tracks),
                                1,
                            )
                            if n_changed < 5 or (n_changed / float(n_local_obs)) < 0.005:
                                break
                        n_imgs = len(self.poses)
                        n_pts = len(self.pts3d_xyz)
                        trigger_global_ba = (
                            n_imgs - last_global_ba_imgs >= self.cfg.global_ba_freq_images
                            or img_growth_hit
                            or n_pts >= int(np.ceil(last_global_ba_pts * pts_ratio))
                        )
                    if verbose:
                        reg_label = str(batch_reg_ids[0]) if len(batch_reg_ids) == 1 else str(batch_reg_ids)
                        print(
                            f"[SfM] Registered image {reg_label} ({len(self.poses)}/{len(self.image_metas)}), "
                            f"+{n_new} pts -> total {len(self.pts3d_xyz)} 3D pts"
                        )
                    registered_any = True

                    if trigger_global_ba:
                        self.run_global_ba()
                        self._filter_observations()
                        self._filter_bad_images(deregistered_once=deregistered_once)
                        self.complete_and_merge_tracks(max_rounds=2)
                        if (n_imgs - last_retri_imgs) >= max(3, int(0.15 * last_retri_imgs)):
                            self.retriangulate_all(run_completion=False)
                            last_retri_imgs = len(self.poses)
                        last_global_ba_imgs = len(self.poses)
                        last_global_ba_pts = len(self.pts3d_xyz)
                if registered_any:
                    break

            if not registered_any:
                break

        # COLMAP-style iterative global BA refinement (complete_max_transitivity = 4)
        if self.pose_priors and not self._prior_aligned:
            self._maybe_align_to_pose_priors()
        g_max_ref = max(1, int(self.cfg.global_ba_max_refinements))
        for _gref in range(g_max_ref):
            n_comp, n_mrg = self.complete_and_merge_tracks(max_rounds=2)
            n_retri = self.retriangulate_all(run_completion=False)
            n_comp2, n_mrg2 = (
                self.complete_and_merge_tracks(max_rounds=2) if n_retri > 0 else (0, 0)
            )
            self.run_global_ba()
            n_rem = self._filter_observations()
            self._filter_bad_images(deregistered_once=deregistered_once)
            n_obs_tot = max(sum(len(tr) for tr in self.pts3d_tracks.values()), 1)
            n_changed = n_rem + n_comp + n_mrg + n_comp2 + n_mrg2 + n_retri
            if n_changed / float(n_obs_tot) < 0.005:
                break

        rec = self.build_reconstruction()
        if self.rig_specs and len(rec.images) >= 4:
            rec, self.rig_specs = run_rig_bundle_adjustment_on_reconstruction(
                rec,
                self.rig_specs,
                refine_extrinsics=self.refine_rig_extrinsics,
                config=self.cfg.global_ba,
            )
        if verbose:
            s = rec.summary()
            print(
                f"[SfM] Done: {s['num_registered_images']}/{len(self.image_metas)} images, "
                f"{s['num_points3D']} pts3D, mean_track={s['mean_track_length']:.2f}, "
                f"mean_reproj={s['mean_reprojection_error_px']:.3f}px"
            )
        return rec

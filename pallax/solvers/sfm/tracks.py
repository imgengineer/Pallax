"""Track packing, GPU triangulation, track completion/merging, and outlier filtering."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pallax.geometry.triangulation import triangulate_and_filter_multi_pair_bucketed
from pallax.solvers._common import (
    _check_reproj_inliers_gpu,
    _eval_filter_obs_metrics_gpu,
)


@dataclass
class _CompletionMergeBatch:
    """Columnar accumulator for batched track-completion and track-merge candidates."""

    c_pid: List[np.ndarray] = field(default_factory=list)
    c_im: List[np.ndarray] = field(default_factory=list)
    c_kp: List[np.ndarray] = field(default_factory=list)
    m_p1: List[np.ndarray] = field(default_factory=list)
    m_p2: List[np.ndarray] = field(default_factory=list)
    m_im1: List[np.ndarray] = field(default_factory=list)
    m_k1: List[np.ndarray] = field(default_factory=list)
    m_im2: List[np.ndarray] = field(default_factory=list)
    m_k2: List[np.ndarray] = field(default_factory=list)

    def append_flat(
        self,
        pos1_all: np.ndarray,
        pos2_all: np.ndarray,
        p1_all: np.ndarray,
        p2_all: np.ndarray,
        k1_all: np.ndarray,
        k2_all: np.ndarray,
    ) -> None:
        """Append flattened multi-pair completion and merge candidates in one vectorized pass."""
        m_1to2 = (p1_all >= 0) & (p2_all == -1)
        if np.any(m_1to2):
            self.c_pid.append(p1_all[m_1to2])
            self.c_im.append(pos2_all[m_1to2])
            self.c_kp.append(k2_all[m_1to2])
        m_2to1 = (p2_all >= 0) & (p1_all == -1)
        if np.any(m_2to1):
            self.c_pid.append(p2_all[m_2to1])
            self.c_im.append(pos1_all[m_2to1])
            self.c_kp.append(k1_all[m_2to1])
        m_merge = (p1_all >= 0) & (p2_all >= 0) & (p1_all != p2_all)
        if np.any(m_merge):
            self.m_p1.append(p1_all[m_merge])
            self.m_p2.append(p2_all[m_merge])
            self.m_im1.append(pos1_all[m_merge])
            self.m_k1.append(k1_all[m_merge])
            self.m_im2.append(pos2_all[m_merge])
            self.m_k2.append(k2_all[m_merge])


class _TrackOperationsMixin:
    """Mixin implementing batched triangulation, track completion/merging, and filtering."""

    def _get_edge_flat(
        self, img1: int, img2: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return cached ``(k1_i32, k2_i32, g1_i32, g2_i32)`` flat match indices for ``(img1, img2)``."""
        cache = getattr(self, "_edge_flat_cache", None)
        if cache is None:
            cache = {}
            self._edge_flat_cache = cache
        key = (img1, img2)
        hit = cache.get(key)
        if hit is not None:
            return hit
        matches = self.graph.get_pair_matches(img1, img2)
        if matches.shape[0] == 0:
            return None
        k1 = np.ascontiguousarray(matches[:, 0], dtype=np.int32)
        k2 = np.ascontiguousarray(matches[:, 1], dtype=np.int32)
        g1 = k1.astype(np.intp) + int(self._kp_offsets[img1])
        g2 = k2.astype(np.intp) + int(self._kp_offsets[img2])
        entry = (k1, k2, g1, g2)
        cache[key] = entry
        return entry

    def _gather_obs_xy_by_img(
        self, img_ids: List[int], obs_img_arr: np.ndarray, obs_kp_arr: np.ndarray
    ) -> np.ndarray:
        """Gather in observation order with one indexed read across all images."""
        if obs_kp_arr.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        offsets = np.fromiter(
            (self._kp_offsets[i] for i in img_ids), dtype=np.intp, count=len(img_ids)
        )
        sizes = np.fromiter(
            (len(self._kpts_f64[i]) for i in img_ids), dtype=np.int32, count=len(img_ids)
        )
        min_kp = int(obs_kp_arr.min())
        if min_kp < 0:
            raise IndexError("Observation keypoint index outside its image")
        if int(obs_kp_arr.max()) >= int(sizes.min()) and np.any(obs_kp_arr >= sizes[obs_img_arr]):
            raise IndexError("Observation keypoint index outside its image")
        return self._all_xy[offsets[obs_img_arr] + obs_kp_arr]

    def _pack_track_observations(
        self, img_to_idx: Dict[int, int], pt_ids: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map tracks to local image, point and keypoint indices in track order."""
        obs_i, obs_p, obs_k = [], [], []
        for pos, pid in enumerate(pt_ids):
            for iid, kidx in self.pts3d_tracks[pid].items():
                image = img_to_idx.get(iid)
                if image is not None:
                    obs_i.append(image)
                    obs_p.append(pos)
                    obs_k.append(kidx)
        return np.asarray(obs_i, np.int32), np.asarray(obs_p, np.int32), np.asarray(obs_k, np.int32)

    def _pack_track_observations_fast(
        self, img_to_idx: Dict[int, int], pt_ids_arr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized observation packing via flat ``_all_kp_to_pt3d`` (order-independent)."""
        n_pts = int(pt_ids_arr.shape[0])
        if n_pts == 0:
            z = np.zeros((0,), dtype=np.int32)
            return z, z, z
        if n_pts < 256 or (
            len(img_to_idx) * 2 >= len(self._img_to_slot)
            and n_pts * 2 < len(self.pts3d_tracks)
            and n_pts * 8 < self._all_kp_to_pt3d.shape[0]
        ):
            return self._pack_track_observations(img_to_idx, pt_ids_arr.tolist())
        max_pid = int(np.max(pt_ids_arr))
        if max_pid >= self._pid_to_pos_buf.shape[0]:
            new_cap = max(self._pid_to_pos_buf.shape[0] * 2, max_pid + 1)
            self._pid_to_pos_buf = np.full((new_cap,), -1, dtype=np.int32)
        pid_map = self._pid_to_pos_buf
        pid_map[pt_ids_arr] = np.arange(n_pts, dtype=np.int32)
        try:
            # When querying a subset of images (early SfM / Local BA), scan only those
            # images' keypoint slices instead of the entire dataset's flat buffer.
            if len(img_to_idx) * 2 < len(self._img_to_slot):
                img_parts: List[np.ndarray] = []
                pos_parts: List[np.ndarray] = []
                kp_parts: List[np.ndarray] = []
                kp_to_pt3d = self.kp_to_pt3d
                for iid, idx in img_to_idx.items():
                    kp2p = kp_to_pt3d.get(iid)
                    if kp2p is None:
                        continue
                    k_nz = np.nonzero(kp2p >= 0)[0]
                    if k_nz.shape[0] == 0:
                        continue
                    pids_nz = kp2p[k_nz]
                    in_cap = pids_nz <= max_pid
                    if not np.all(in_cap):
                        k_nz = k_nz[in_cap]
                        pids_nz = pids_nz[in_cap]
                    pos_nz = pid_map[pids_nz]
                    hit = pos_nz >= 0
                    if np.any(hit):
                        pos_h = pos_nz[hit]
                        img_parts.append(np.full(pos_h.shape[0], idx, dtype=np.int32))
                        pos_parts.append(pos_h)
                        kp_parts.append(k_nz[hit].astype(np.int32, copy=False))
                if not img_parts:
                    z = np.zeros((0,), dtype=np.int32)
                    return z, z, z
                return (
                    np.concatenate(img_parts, axis=0),
                    np.concatenate(pos_parts, axis=0),
                    np.concatenate(kp_parts, axis=0),
                )

            nz = np.nonzero(self._all_kp_to_pt3d >= 0)[0]
            if nz.shape[0] == 0:
                z = np.zeros((0,), dtype=np.int32)
                return z, z, z
            pids_nz = self._all_kp_to_pt3d[nz]
            in_cap = pids_nz <= max_pid
            if not np.all(in_cap):
                nz = nz[in_cap]
                pids_nz = pids_nz[in_cap]
            pos_nz = pid_map[pids_nz]
            hit = pos_nz >= 0
            if not np.any(hit):
                z = np.zeros((0,), dtype=np.int32)
                return z, z, z
            nz_h = nz[hit]
            pos_h = pos_nz[hit]
            slot_to_idx = np.full((len(self._img_to_slot),), -1, dtype=np.int32)
            for iid, idx in img_to_idx.items():
                sl = self._img_to_slot.get(iid)
                if sl is not None:
                    slot_to_idx[sl] = idx
            img_h = slot_to_idx[self._all_kp_img_slot[nz_h]]
            valid_img = img_h >= 0
            if not np.all(valid_img):
                nz_h = nz_h[valid_img]
                pos_h = pos_h[valid_img]
                img_h = img_h[valid_img]
            return (
                img_h.astype(np.int32, copy=False),
                pos_h.astype(np.int32, copy=False),
                self._all_kp_local_idx[nz_h],
            )
        finally:
            pid_map[pt_ids_arr] = -1

    def _apply_completion_and_merge_batch(
        self,
        img_ids: List[int],
        Rs_b: np.ndarray,
        ts_b: np.ndarray,
        cu_b: np.ndarray,
        batch: _CompletionMergeBatch,
    ) -> Tuple[int, int]:
        """Project and apply batched track-completion and track-merge candidates in one GPU launch."""
        if not batch.c_pid and not batch.m_p1:
            return 0, 0

        c_pids = np.concatenate(batch.c_pid, axis=0) if batch.c_pid else np.zeros((0,), dtype=np.int64)
        m_p1 = np.concatenate(batch.m_p1, axis=0) if batch.m_p1 else np.zeros((0,), dtype=np.int64)
        n_c = int(c_pids.shape[0])
        n_m = int(m_p1.shape[0])
        if n_c == 0 and n_m == 0:
            return 0, 0

        pts_parts: List[np.ndarray] = []
        oi_parts: List[np.ndarray] = []
        op_parts: List[np.ndarray] = []
        xy_parts: List[np.ndarray] = []
        p_off = 0
        if n_c:
            oi_c = np.concatenate(batch.c_im, axis=0)
            ok_c = np.concatenate(batch.c_kp, axis=0)
            # Deduplicate exact duplicate (pid, img, kp) completion proposals while preserving
            # first-occurrence order (eliminates 5x-20x redundant GPU projections in dense view graphs).
            if n_c > 1:
                if (
                    int(np.max(c_pids)) < (1 << 24)
                    and int(np.max(oi_c)) < (1 << 20)
                    and int(np.max(ok_c)) < (1 << 20)
                ):
                    keys = (
                        (c_pids.astype(np.int64) << 40)
                        | (oi_c.astype(np.int64) << 20)
                        | ok_c.astype(np.int64)
                    )
                    _, uniq_idx = np.unique(keys, return_index=True)
                else:
                    stacked = np.column_stack(
                        (c_pids, oi_c.astype(np.int64), ok_c.astype(np.int64))
                    )
                    _, uniq_idx = np.unique(stacked, axis=0, return_index=True)
                if uniq_idx.shape[0] < n_c:
                    uniq_idx.sort()
                    c_pids = c_pids[uniq_idx]
                    oi_c = oi_c[uniq_idx]
                    ok_c = ok_c[uniq_idx]
                    n_c = int(c_pids.shape[0])
            uniq_c_pids, inv_c_pids = np.unique(c_pids, return_inverse=True)
            pts_parts.append(self.pts3d_xyz.gather(uniq_c_pids))
            oi_parts.append(oi_c)
            op_parts.append(inv_c_pids.astype(np.int32) + p_off)
            xy_parts.append(self._gather_obs_xy_by_img(img_ids, oi_c, ok_c))
            p_off += int(uniq_c_pids.shape[0])
        if n_m:
            m_p2 = np.concatenate(batch.m_p2, axis=0)
            oi_m1 = np.concatenate(batch.m_im1, axis=0)
            ok_m1 = np.concatenate(batch.m_k1, axis=0)
            oi_m2 = np.concatenate(batch.m_im2, axis=0)
            ok_m2 = np.concatenate(batch.m_k2, axis=0)
            w1 = self._pts3d_track_len[m_p1].astype(np.float64)
            w2 = self._pts3d_track_len[m_p2].astype(np.float64)
            pts_m = (
                w1[:, None] * self.pts3d_xyz.gather(m_p1)
                + w2[:, None] * self.pts3d_xyz.gather(m_p2)
            ) / np.maximum(w1 + w2, 1.0)[:, None]
            pts_parts.append(pts_m)
            oi_parts.append(oi_m1)
            op_parts.append(np.arange(p_off, p_off + n_m, dtype=np.int32))
            xy_parts.append(self._gather_obs_xy_by_img(img_ids, oi_m1, ok_m1))
            oi_parts.append(oi_m2)
            op_parts.append(np.arange(p_off, p_off + n_m, dtype=np.int32))
            xy_parts.append(self._gather_obs_xy_by_img(img_ids, oi_m2, ok_m2))

        max_err_sq = float(self.cfg.tri_max_reproj_error) ** 2
        ok_all = _check_reproj_inliers_gpu(
            Rs_b,
            ts_b,
            cu_b,
            np.concatenate(pts_parts, axis=0),
            np.concatenate(oi_parts, axis=0),
            np.concatenate(op_parts, axis=0),
            np.concatenate(xy_parts, axis=0),
            max_err_sq,
        )

        n_completed = 0
        n_merged = 0
        cursor = 0
        if n_c:
            ok_mask_c = ok_all[cursor : cursor + n_c]
            if np.any(ok_mask_c):
                c_pids_ok = c_pids[ok_mask_c]
                oi_ok = oi_c[ok_mask_c]
                ok_ok = ok_c[ok_mask_c]
                offsets = np.fromiter(
                    (self._kp_offsets[i] for i in img_ids), dtype=np.intp, count=len(img_ids)
                )
                g_ok = offsets[oi_ok] + ok_ok
                all_kp2p = self._all_kp_to_pt3d
                free_c = all_kp2p[g_ok] == -1
                if np.any(free_c):
                    c_pids_f = c_pids_ok[free_c]
                    oi_f = oi_ok[free_c]
                    ok_f = ok_ok[free_c]
                    g_f = g_ok[free_c]
                    pts3d_tracks = self.pts3d_tracks
                    tlen = self._pts3d_track_len
                    need_vis = bool(self._unreg_kp_vis_cnt)
                    added_by_img: Dict[int, List[int]] = defaultdict(list)
                    seen_g: Set[int] = set()
                    seen_add = seen_g.add
                    acc_g: List[int] = []
                    acc_pids: List[int] = []
                    for pid, im_pos, kp, g_idx in zip(
                        c_pids_f.tolist(), oi_f.tolist(), ok_f.tolist(), g_f.tolist()
                    ):
                        if g_idx in seen_g:
                            continue
                        track = pts3d_tracks.get(pid)
                        if track is None:
                            continue
                        im = img_ids[im_pos]
                        if im in track:
                            continue
                        seen_add(g_idx)
                        track[im] = kp
                        tlen[pid] = len(track)
                        acc_g.append(g_idx)
                        acc_pids.append(pid)
                        if need_vis:
                            added_by_img[im].append(kp)
                    if acc_g:
                        all_kp2p[np.asarray(acc_g, dtype=np.intp)] = np.asarray(
                            acc_pids, dtype=np.int64
                        )
                        n_completed = len(acc_g)
                        if added_by_img:
                            self._on_obs_added_batch(added_by_img)
            cursor += n_c

        if n_m:
            ok_m = ok_all[cursor : cursor + n_m] & ok_all[cursor + n_m : cursor + 2 * n_m]
            if np.any(ok_m):
                pts3d_xyz = self.pts3d_xyz
                for p1, p2 in zip(m_p1[ok_m].tolist(), m_p2[ok_m].tolist()):
                    if p1 in pts3d_xyz and p2 in pts3d_xyz:
                        before = len(pts3d_xyz)
                        self._merge_points3d(p1, p2)
                        if len(pts3d_xyz) < before:
                            n_merged += 1

        return n_completed, n_merged

    def _triangulate_pairs_batch(
        self,
        pairs: List[Tuple[int, int]],
        run_completion: bool = True,
        *,
        min_angle: float | None = None,
        completion_seed_ids: Optional[Set[int]] = None,
        completion_rounds: int = 2,
    ) -> int:
        """Triangulate & optionally complete/merge tracks across many pairs in ONE GPU dispatch per phase."""
        active_pairs: List[Tuple[int, int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
        used_imgs: Set[int] = set()
        for img1, img2 in pairs:
            if img1 not in self.poses or img2 not in self.poses:
                continue
            entry = self._get_edge_flat(img1, img2)
            if entry is None:
                continue
            active_pairs.append((img1, img2, entry))
            used_imgs.add(img1)
            used_imgs.add(img2)

        if not active_pairs:
            return 0

        img_ids = sorted(used_imgs)
        img_to_pos = {iid: pos for pos, iid in enumerate(img_ids)}
        Rs_b = np.stack([self.poses[iid][0] for iid in img_ids], axis=0)
        ts_b = np.stack([self.poses[iid][1] for iid in img_ids], axis=0)
        cu_b = np.stack(
            [self.cameras[self.image_metas[iid].camera_id].to_unified() for iid in img_ids],
            axis=0,
        )

        # Phase 1: Single flat vectorized pass for triangulation & track completion/merging
        k1_parts = [e[0] for _, _, e in active_pairs]
        k2_parts = [e[1] for _, _, e in active_pairs]
        g1_parts = [e[2] for _, _, e in active_pairs]
        g2_parts = [e[3] for _, _, e in active_pairs]
        lens_arr = np.fromiter((e[0].shape[0] for _, _, e in active_pairs), dtype=np.int32, count=len(active_pairs))
        pos1_flat = np.repeat(
            np.fromiter((img_to_pos[i1] for i1, _, _ in active_pairs), dtype=np.int32, count=len(active_pairs)),
            lens_arr,
        )
        pos2_flat = np.repeat(
            np.fromiter((img_to_pos[i2] for _, i2, _ in active_pairs), dtype=np.int32, count=len(active_pairs)),
            lens_arr,
        )
        k1_flat = np.concatenate(k1_parts, axis=0)
        k2_flat = np.concatenate(k2_parts, axis=0)
        g1_flat = np.concatenate(g1_parts, axis=0)
        g2_flat = np.concatenate(g2_parts, axis=0)

        p1_all = self._all_kp_to_pt3d[g1_flat]
        p2_all = self._all_kp_to_pt3d[g2_flat]

        both_unassigned = (p1_all == -1) & (p2_all == -1)
        has_tri = bool(np.any(both_unassigned))
        if has_tri:
            tri_i1 = pos1_flat[both_unassigned]
            tri_i2 = pos2_flat[both_unassigned]
            tri_k1 = k1_flat[both_unassigned]
            tri_k2 = k2_flat[both_unassigned]
            tri_p1 = self._all_xy[g1_flat[both_unassigned]]
            tri_p2 = self._all_xy[g2_flat[both_unassigned]]

        if run_completion:
            cm_batch = _CompletionMergeBatch()
            cm_batch.append_flat(pos1_flat, pos2_flat, p1_all, p2_all, k1_flat, k2_flat)
            self._apply_completion_and_merge_batch(img_ids, Rs_b, ts_b, cu_b, cm_batch)

        if not has_tri:
            return 0

        # Phase 2: Single batched multi-pair GPU triangulation launch across all pairs
        pts3d_np, valid_np, _err, _ang = triangulate_and_filter_multi_pair_bucketed(
            Rs_b,
            ts_b,
            cu_b,
            tri_i1,
            tri_i2,
            tri_p1,
            tri_p2,
            max_reproj_error=float(self.cfg.tri_max_reproj_error),
            min_tri_angle_deg=self.cfg.tri_min_angle_deg if min_angle is None else min_angle,
        )
        created = 0
        valid_idx = np.nonzero(valid_np)[0]
        if valid_idx.size > 0:
            created = self._add_points3d_batch(
                pts3d_np[valid_idx],
                tri_i1[valid_idx],
                tri_k1[valid_idx],
                tri_i2[valid_idx],
                tri_k2[valid_idx],
                img_ids,
            )
        # Coalesce newly triangulated 2-view points into multi-view tracks across active views
        if created > 0 and run_completion:
            seeds = used_imgs if completion_seed_ids is None else completion_seed_ids
            self.complete_and_merge_tracks(max_rounds=completion_rounds, target_img_ids=seeds)
        return created

    def _weighted_merge_point(self, p1: int, p2: int) -> np.ndarray:
        """Track-length-weighted 3D merge position matching _merge_points3d and COLMAP."""
        w1 = float(len(self.pts3d_tracks[p1]))
        w2 = float(len(self.pts3d_tracks[p2]))
        return (w1 * self.pts3d_xyz[p1] + w2 * self.pts3d_xyz[p2]) / max(w1 + w2, 1.0)

    def triangulate_image(self, img_id: int) -> int:
        """Triangulate new 3D points between ``img_id`` and all registered covisible neighbors."""
        pairs = [(img_id, nb) for nb in sorted(self.graph.neighbors[img_id]) if nb in self.poses]
        return self._triangulate_pairs_batch(
            pairs, run_completion=True, completion_seed_ids={img_id}, completion_rounds=1
        )

    def triangulate_images_batch(self, img_ids: List[int]) -> int:
        """Triangulate new 3D points for a batch of newly registered images in one GPU launch."""
        if len(img_ids) == 1:
            return self.triangulate_image(img_ids[0])
        seen: Set[Tuple[int, int]] = set()
        pairs: List[Tuple[int, int]] = []
        for img_id in img_ids:
            for nb in sorted(self.graph.neighbors[img_id]):
                if nb not in self.poses or nb == img_id:
                    continue
                key = (img_id, nb) if img_id < nb else (nb, img_id)
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
        return self._triangulate_pairs_batch(
            pairs, run_completion=True, completion_seed_ids=set(img_ids), completion_rounds=1
        )

    def complete_and_merge_tracks(
        self,
        max_rounds: int = 2,
        target_img_ids: Optional[Set[int]] = None,
    ) -> Tuple[int, int]:
        """COLMAP-style iterative track completion & duplicate track merging (1 GPU launch per round).

        When ``target_img_ids`` is given, restricts pair scanning & GPU projection strictly
        to registered edges touching those local images (O(local_edges) instead of O(N^2)).
        """
        total_completed = 0
        total_merged = 0
        reg_set = set(self.poses.keys())
        if len(reg_set) < 2:
            return 0, 0

        if target_img_ids is not None:
            seed_ids = sorted(iid for iid in target_img_ids if iid in reg_set)
            if not seed_ids:
                return 0, 0
            local_pairs: List[Tuple[int, int]] = []
            seen_pairs: Set[Tuple[int, int]] = set()
            pair_imgs_set: Set[int] = set()
            for img1 in seed_ids:
                for img2 in self.graph.neighbors[img1]:
                    if img2 not in reg_set or img2 == img1:
                        continue
                    key = (img1, img2) if img1 < img2 else (img2, img1)
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    local_pairs.append(key)
                    pair_imgs_set.add(key[0])
                    pair_imgs_set.add(key[1])
            if not local_pairs:
                return 0, 0
            local_pairs.sort()
            active_img_ids = sorted(pair_imgs_set)
        else:
            active_img_ids = sorted(reg_set)
            local_pairs = [
                (img1, img2)
                for img1 in active_img_ids
                for img2 in sorted(self.graph.neighbors[img1])
                if img2 > img1 and img2 in reg_set
            ]
            if not local_pairs:
                return 0, 0

        img_to_pos = {iid: pos for pos, iid in enumerate(active_img_ids)}
        Rs_reg = np.stack([self.poses[iid][0] for iid in active_img_ids], axis=0)
        ts_reg = np.stack([self.poses[iid][1] for iid in active_img_ids], axis=0)
        cu_reg = np.stack(
            [self.cameras[self.image_metas[iid].camera_id].to_unified() for iid in active_img_ids],
            axis=0,
        )

        # Flatten pair match indices once across rounds so every round runs in 2 contiguous gathers
        k1_parts: List[np.ndarray] = []
        k2_parts: List[np.ndarray] = []
        g1_parts: List[np.ndarray] = []
        g2_parts: List[np.ndarray] = []
        p1_ids: List[int] = []
        p2_ids: List[int] = []
        p_lens: List[int] = []
        for img1, img2 in local_pairs:
            entry = self._get_edge_flat(img1, img2)
            if entry is None:
                continue
            k1_e, k2_e, g1_e, g2_e = entry
            k1_parts.append(k1_e)
            k2_parts.append(k2_e)
            g1_parts.append(g1_e)
            g2_parts.append(g2_e)
            p1_ids.append(img_to_pos[img1])
            p2_ids.append(img_to_pos[img2])
            p_lens.append(int(k1_e.shape[0]))
        if not k1_parts:
            return 0, 0

        lens_arr = np.asarray(p_lens, dtype=np.int32)
        pos1_flat = np.repeat(np.asarray(p1_ids, dtype=np.int32), lens_arr)
        pos2_flat = np.repeat(np.asarray(p2_ids, dtype=np.int32), lens_arr)
        k1_flat = np.concatenate(k1_parts, axis=0)
        k2_flat = np.concatenate(k2_parts, axis=0)
        g1_flat = np.concatenate(g1_parts, axis=0)
        g2_flat = np.concatenate(g2_parts, axis=0)
        all_kp2p = self._all_kp_to_pt3d

        for _rd in range(max(1, int(max_rounds))):
            cm_batch = _CompletionMergeBatch()
            cm_batch.append_flat(
                pos1_flat,
                pos2_flat,
                all_kp2p[g1_flat],
                all_kp2p[g2_flat],
                k1_flat,
                k2_flat,
            )

            rd_completed, rd_merged = self._apply_completion_and_merge_batch(
                active_img_ids, Rs_reg, ts_reg, cu_reg, cm_batch
            )
            total_completed += rd_completed
            total_merged += rd_merged
            if rd_completed == 0 and rd_merged == 0:
                break
        return total_completed, total_merged

    def retriangulate_all(self, run_completion: bool = True) -> int:
        """Complete tracks & triangulate missed matches across all registered image pairs."""
        reg_ids = sorted(self.poses.keys())
        reg_set = set(reg_ids)
        pairs = [
            (i, j)
            for i in reg_ids
            for j in sorted(self.graph.neighbors[i])
            if j > i and j in reg_set
        ]
        return self._triangulate_pairs_batch(pairs, run_completion=run_completion)

    def _filter_observations(self, target_pt_ids: Optional[Set[int]] = None) -> int:
        """Filter out high-reprojection-error observations, negative depths, & small parallax.

        When ``target_pt_ids`` is given, scopes evaluation strictly to those 3D points and
        their observing cameras (O(local_obs) after Local BA instead of O(global_obs)).
        """
        if not self.pts3d_xyz:
            return 0

        if target_pt_ids is not None:
            pt_ids = sorted(pid for pid in target_pt_ids if pid in self.pts3d_xyz)
            if not pt_ids:
                return 0
            pt_ids_arr = np.asarray(pt_ids, dtype=np.int64)
        else:
            pt_ids_arr = np.fromiter(self.pts3d_tracks.keys(), dtype=np.int64, count=len(self.pts3d_tracks))
            if pt_ids_arr.size == 0:
                return 0
            pt_ids_arr.sort()
            pt_ids = pt_ids_arr.tolist()

        img_ids = sorted(self.poses.keys())
        if not img_ids:
            return 0

        img_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}
        obs_i_arr, obs_p_arr, obs_kp_arr = self._pack_track_observations_fast(img_to_idx, pt_ids_arr)
        if not len(obs_i_arr):
            return 0

        if target_pt_ids is not None and len(img_ids) > 1:
            used_i = np.unique(obs_i_arr)
            if used_i.shape[0] < len(img_ids):
                img_ids = [img_ids[int(i)] for i in used_i]
                remap_i = np.full(len(img_to_idx), -1, dtype=np.int32)
                remap_i[used_i] = np.arange(used_i.shape[0], dtype=np.int32)
                obs_i_arr = remap_i[obs_i_arr]
                img_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}

        Rs_np = np.stack([self.poses[iid][0] for iid in img_ids], axis=0)
        ts_np = np.stack([self.poses[iid][1] for iid in img_ids], axis=0)

        img_cam_u_np = np.stack(
            [self.cameras[self.image_metas[iid].camera_id].to_unified() for iid in img_ids],
            axis=0,
        )

        pts_np = self.pts3d_xyz.gather(pt_ids_arr)
        obs_xy_arr = self._gather_obs_xy_by_img(img_ids, obs_i_arr, obs_kp_arr)
        max_err_sq = float(self.cfg.filter_max_reproj_error) ** 2
        min_ang_rad = float(np.radians(self.cfg.filter_min_tri_angle_deg))
        cos_thresh = float(np.cos(min_ang_rad))
        bad_obs, definitely_bad, borderline = _eval_filter_obs_metrics_gpu(
            Rs_np,
            ts_np,
            img_cam_u_np,
            pts_np,
            obs_i_arr,
            obs_p_arr,
            obs_xy_arr,
            max_err_sq,
            cos_thresh,
            drop_bad_ray_obs=False,
        )

        removed = 0
        removed_by_img: Dict[int, List[int]] = defaultdict(list)
        bad_idx = np.nonzero(bad_obs)[0]
        if bad_idx.size > 0:
            for p_pos, i_pos in zip(obs_p_arr[bad_idx].tolist(), obs_i_arr[bad_idx].tolist()):
                self._delete_observation(
                    pt_ids[p_pos], img_ids[i_pos], removed_out=removed_by_img
                )
                removed += 1

        # Delete guaranteed-bad points that still exist
        for p_idx in np.nonzero(definitely_bad)[0].tolist():
            pid = pt_ids[p_idx]
            if pid in self.pts3d_tracks:
                self._delete_point3d(pid, removed_out=removed_by_img)
                removed += 1

        # Exact pairwise check ONLY on the tiny borderline subset
        borderline_idx = np.nonzero(borderline)[0]
        if borderline_idx.size > 0:
            Cs = -np.einsum("nji,nj->ni", Rs_np, ts_np)
            for p_idx in borderline_idx.tolist():
                pid = pt_ids[p_idx]
                track = self.pts3d_tracks.get(pid)
                if track is None or len(track) < 2:
                    if pid in self.pts3d_tracks:
                        self._delete_point3d(pid, removed_out=removed_by_img)
                        removed += 1
                    continue
                xyz = self.pts3d_xyz[pid]
                r_sub = np.stack([xyz - Cs[img_to_idx[iid]] for iid in track.keys()], axis=0)
                r_sub = r_sub / np.linalg.norm(r_sub, axis=-1, keepdims=True)
                min_dot = float(np.min(r_sub @ r_sub.T))
                if float(np.arccos(np.clip(min_dot, -1.0, 1.0))) < min_ang_rad:
                    self._delete_point3d(pid, removed_out=removed_by_img)
                    removed += 1

        if removed_by_img:
            self._on_obs_removed_batch(removed_by_img)
        return removed

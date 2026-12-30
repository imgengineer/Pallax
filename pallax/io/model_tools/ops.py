"""Vectorized & GPU-accelerated sparse model editing, filtering, clustering, and analysis."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import (
    FAMILY_SLOT,
    Camera,
    check_camera_intrinsics_valid,
    project_cam_points,
    project_cam_points_brown_conrady,
)
from pallax.geometry.se3 import qvec_to_rotmat_np, se3_transform
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage
from pallax.io.model_tools.sim3 import (
    apply_sim3_to_reconstruction,
    estimate_sim3_ransac,
    umeyama_sim3,
)
from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array
from pallax.kernels.runtime import batch_project_observations, is_gpu_backend
from pallax.types import x64_context


# ---------------------------------------------------------------------------
# Reusable Flattened CSR Track Table for Fast Subsetting / Cropping / Splitting
# ---------------------------------------------------------------------------


class _TrackTable:
    """Flattened CSR view of a ``Reconstruction``'s 3D tracks for O(M) C-vectorized subsetting."""

    def __init__(self, rec: Reconstruction) -> None:
        self.rec = rec
        self.pt_ids = tuple(rec.points3D.keys())
        self.pt_objs = [rec.points3D[pid] for pid in self.pt_ids]
        n_pts = len(self.pt_ids)
        if n_pts > 0:
            self.pt_xyz = np.stack([p.xyz for p in self.pt_objs], axis=0).astype(np.float64, copy=False)
            lens = np.fromiter(
                (min(len(p.image_ids), len(p.point2D_idxs)) for p in self.pt_objs),
                dtype=np.int64,
                count=n_pts,
            )
            total = int(lens.sum())
            if total > 0:
                self.all_iids = np.concatenate(
                    [np.asarray(p.image_ids[:tl], dtype=np.int64) for p, tl in zip(self.pt_objs, lens.tolist()) if tl > 0]
                )
                self.all_kidxs = np.concatenate(
                    [np.asarray(p.point2D_idxs[:tl], dtype=np.int64) for p, tl in zip(self.pt_objs, lens.tolist()) if tl > 0]
                )
                self.all_pt_idx = np.repeat(np.arange(n_pts, dtype=np.int32), lens)
            else:
                self.all_iids = np.zeros((0,), dtype=np.int64)
                self.all_kidxs = np.zeros((0,), dtype=np.int64)
                self.all_pt_idx = np.zeros((0,), dtype=np.int32)
        else:
            self.pt_xyz = np.zeros((0, 3), dtype=np.float64)
            self.all_iids = np.zeros((0,), dtype=np.int64)
            self.all_kidxs = np.zeros((0,), dtype=np.int64)
            self.all_pt_idx = np.zeros((0,), dtype=np.int32)

    def subset(
        self,
        keep_ids: set[int],
        *,
        keep_pt_mask: Optional[np.ndarray] = None,
    ) -> Reconstruction:
        """Build a sub-reconstruction keeping ``keep_ids`` images and tracks with >=2 kept observations."""
        out = Reconstruction(cameras=deepcopy(self.rec.cameras))
        sorted_keep = sorted(iid for iid in keep_ids if iid in self.rec.images)
        n_keep = len(sorted_keep)
        if n_keep == 0:
            return out

        kp_lens = np.empty(n_keep, dtype=np.int64)
        for k, iid in enumerate(sorted_keep):
            img = self.rec.images[iid]
            kp_lens[k] = img.point3D_ids.shape[0]
            out.images[iid] = RegisteredImage(
                image_id=img.image_id,
                name=img.name,
                camera_id=img.camera_id,
                qvec=img.qvec.copy(),
                tvec=img.tvec.copy(),
                xys=img.xys.copy(),
                point3D_ids=np.full_like(img.point3D_ids, -1),
            )

        n_pts = len(self.pt_ids)
        if n_pts == 0 or self.all_iids.size == 0:
            return out

        keep_arr = np.asarray(sorted_keep, dtype=np.int64)
        pos = np.searchsorted(keep_arr, self.all_iids)
        in_range = pos < n_keep
        pos_safe = np.where(in_range, pos, 0)
        obs_ok = (
            in_range
            & (keep_arr[pos_safe] == self.all_iids)
            & (self.all_kidxs >= 0)
            & (self.all_kidxs < kp_lens[pos_safe])
        )
        if keep_pt_mask is not None:
            obs_ok &= keep_pt_mask[self.all_pt_idx]

        kept_pt_col = self.all_pt_idx[obs_ok]
        if kept_pt_col.size == 0:
            return out

        cnt = np.bincount(kept_pt_col, minlength=n_pts)
        pt_keep = cnt >= 2
        if not bool(np.any(pt_keep)):
            return out

        final_mask = obs_ok & pt_keep[self.all_pt_idx]
        f_iids = self.all_iids[final_mask].astype(np.int32, copy=False)
        f_kidxs = self.all_kidxs[final_mask].astype(np.int32, copy=False)
        kept_pts = np.nonzero(pt_keep)[0]
        kept_counts = cnt[kept_pts]

        ends = np.cumsum(kept_counts)
        starts = np.empty_like(ends)
        starts[0] = 0
        if ends.size > 1:
            starts[1:] = ends[:-1]

        out_imgs = out.images
        pt_ids = self.pt_ids
        pt_objs = self.pt_objs
        for pi_raw, s0, s1 in zip(kept_pts.tolist(), starts.tolist(), ends.tolist()):
            pid = pt_ids[pi_raw]
            pt = pt_objs[pi_raw]
            ni = f_iids[s0:s1].copy()
            nk = f_kidxs[s0:s1].copy()
            out.points3D[pid] = Point3D(
                point3D_id=pid,
                xyz=pt.xyz.copy(),
                rgb=pt.rgb.copy(),
                error=pt.error,
                image_ids=ni,
                point2D_idxs=nk,
            )
            for iid_i, k_i in zip(ni.tolist(), nk.tolist()):
                out_imgs[iid_i].point3D_ids[k_i] = pid
        return out


def _subset_reconstruction_by_images(rec: Reconstruction, keep_ids: set[int]) -> Reconstruction:
    """Extract a sub-reconstruction containing ``keep_ids`` images and tracks with >=2 kept views."""
    return _TrackTable(rec).subset(keep_ids)


# ---------------------------------------------------------------------------
# Model Merging, Cropping, Comparison, Analysis
# ---------------------------------------------------------------------------


def merge_reconstructions(
    rec1: Reconstruction,
    rec2: Reconstruction,
    max_align_error: float = 0.5,
) -> Reconstruction:
    """COLMAP ``model_merger``: align ``rec2`` into ``rec1`` via Sim(3) RANSAC on shared images & merge."""
    by_name1 = {img.name: img for img in rec1.images.values()}
    by_name2 = {img.name: img for img in rec2.images.values()}
    common = sorted(set(by_name1.keys()) & set(by_name2.keys()))
    if len(common) < 3:
        raise ValueError(f"model_merger requires >= 3 shared registered images, found {len(common)}")

    c1 = rec1.camera_centers([by_name1[n].image_id for n in common])
    c2 = rec2.camera_centers([by_name2[n].image_id for n in common])
    s, R_al, t_al, inliers = estimate_sim3_ransac(c2, c1, max_error=max_align_error)
    if int(np.sum(inliers)) < 3 or not (
        np.isfinite(s) and s > 1e-6 and np.all(np.isfinite(R_al)) and np.all(np.isfinite(t_al))
    ):
        raise ValueError(
            f"model_merger failed Sim(3) alignment verification "
            f"(inliers={int(np.sum(inliers))}/{len(common)}, scale={s:.3g})"
        )
    rec2_aligned = apply_sim3_to_reconstruction(rec2, s, R_al, t_al)

    merged = deepcopy(rec1)
    next_cam_id = max(merged.cameras.keys(), default=0) + 1
    next_img_id = max(merged.images.keys(), default=0) + 1
    next_pt_id = max(merged.points3D.keys(), default=0) + 1

    cam_remap: Dict[int, int] = {}
    img_remap: Dict[int, int] = {}

    # Deduplicate cameras from rec2 that match an existing camera in rec1
    for old_cid, cam in sorted(rec2_aligned.cameras.items()):
        matched_cid: Optional[int] = None
        for existing_cid, existing_cam in sorted(merged.cameras.items()):
            if (
                existing_cam.model == cam.model
                and existing_cam.width == cam.width
                and existing_cam.height == cam.height
                and existing_cam.params.shape == cam.params.shape
                and np.allclose(existing_cam.params, cam.params, rtol=1e-4, atol=1e-3)
            ):
                matched_cid = existing_cid
                break
        if matched_cid is not None:
            cam_remap[old_cid] = matched_cid
        else:
            new_cid = next_cam_id
            next_cam_id += 1
            merged.cameras[new_cid] = Camera(
                new_cid, cam.model, cam.width, cam.height, cam.params.copy(), cam.prior_focal_length
            )
            cam_remap[old_cid] = new_cid

    for old_iid, img in sorted(rec2_aligned.images.items()):
        if img.name in by_name1:
            img_remap[old_iid] = by_name1[img.name].image_id
            continue
        new_iid = next_img_id
        next_img_id += 1
        img_remap[old_iid] = new_iid
        merged.images[new_iid] = RegisteredImage(
            image_id=new_iid,
            name=img.name,
            camera_id=cam_remap[img.camera_id],
            qvec=img.qvec.copy(),
            tvec=img.tvec.copy(),
            xys=img.xys.copy(),
            point3D_ids=np.full_like(img.point3D_ids, -1),
        )

    for pt in rec2_aligned.points3D.values():
        new_pid = next_pt_id
        next_pt_id += 1
        new_iids = []
        new_kidxs = []
        for old_iid, kidx in zip(pt.image_ids, pt.point2D_idxs):
            mapped_iid = img_remap.get(int(old_iid))
            if mapped_iid is None:
                continue
            tgt_img = merged.images[mapped_iid]
            k_i = int(kidx)
            if 0 <= k_i < tgt_img.point3D_ids.shape[0] and tgt_img.point3D_ids[k_i] == -1:
                new_iids.append(mapped_iid)
                new_kidxs.append(k_i)
        if len(new_iids) >= 2:
            for mapped_iid, kidx_i in zip(new_iids, new_kidxs):
                merged.images[mapped_iid].point3D_ids[kidx_i] = new_pid
            merged.points3D[new_pid] = Point3D(
                point3D_id=new_pid,
                xyz=pt.xyz.copy(),
                rgb=pt.rgb.copy(),
                error=pt.error,
                image_ids=np.array(new_iids, dtype=np.int32),
                point2D_idxs=np.array(new_kidxs, dtype=np.int32),
            )
    return merged


def crop_reconstruction(
    rec: Reconstruction,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> Reconstruction:
    """COLMAP ``model_cropper``: retain 3D points and images inside ``[bbox_min, bbox_max]``."""
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    if not rec.images:
        return Reconstruction(cameras=deepcopy(rec.cameras))

    img_ids = list(rec.images.keys())
    centers = rec.camera_centers(img_ids)
    keep_img_mask = np.all((centers >= bmin[None, :]) & (centers <= bmax[None, :]), axis=-1)
    kept_img_ids = {img_ids[k] for k in np.nonzero(keep_img_mask)[0].tolist()}

    table = _TrackTable(rec)
    keep_pt_mask = (
        np.all((table.pt_xyz >= bmin[None, :]) & (table.pt_xyz <= bmax[None, :]), axis=-1)
        if table.pt_xyz.shape[0] > 0
        else None
    )
    return table.subset(kept_img_ids, keep_pt_mask=keep_pt_mask)


def compare_reconstructions(rec_est: Reconstruction, rec_ref: Reconstruction) -> Dict[str, float | int]:
    """COLMAP ``model_comparer``: align ``rec_est`` to ``rec_ref`` via Sim(3) & report pose errors (pure NumPy)."""
    by_est = {img.name: img for img in rec_est.images.values()}
    by_ref = {img.name: img for img in rec_ref.images.values()}
    common = sorted(set(by_est.keys()) & set(by_ref.keys()))
    if len(common) < 3:
        raise ValueError(f"model_comparer requires >= 3 common images, found {len(common)}")

    R_est = qvec_to_rotmat_np(np.stack([by_est[n].qvec for n in common], axis=0))
    t_est = np.stack([by_est[n].tvec for n in common], axis=0).astype(np.float64, copy=False)
    R_ref = qvec_to_rotmat_np(np.stack([by_ref[n].qvec for n in common], axis=0))
    t_ref = np.stack([by_ref[n].tvec for n in common], axis=0).astype(np.float64, copy=False)

    c_est = -np.einsum("nji,nj->ni", R_est, t_est)
    c_ref = -np.einsum("nji,nj->ni", R_ref, t_ref)
    s, R_al, t_al = umeyama_sim3(c_est, c_ref)
    c_aligned = s * (c_est @ R_al.T) + t_al[None, :]
    pos_errs = np.linalg.norm(c_aligned - c_ref, axis=-1)

    R_est_al = np.matmul(R_est, R_al.T)
    traces = np.einsum("nij,nij->n", R_est_al, R_ref)
    rot_errs = np.degrees(np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0)))

    return {
        "num_common_images": len(common),
        "scale": float(s),
        "ate_rmse": float(np.sqrt(np.mean(pos_errs ** 2))),
        "ate_median": float(np.median(pos_errs)),
        "ate_max": float(np.max(pos_errs)),
        "rot_err_mean_deg": float(np.mean(rot_errs)),
        "rot_err_median_deg": float(np.median(rot_errs)),
        "rot_err_max_deg": float(np.max(rot_errs)),
    }


def analyze_reconstruction(rec: Reconstruction) -> Dict[str, object]:
    """COLMAP ``model_analyzer``: comprehensive geometric & track summary."""
    base = dict(rec.summary())
    if rec.points3D:
        pts = list(rec.points3D.values())
        errs = np.fromiter((p.error for p in pts), dtype=np.float64, count=len(pts))
        tlens = np.fromiter((len(p.image_ids) for p in pts), dtype=np.float64, count=len(pts))
        xyz, _ = rec.points3d_arrays()
        base.update(
            {
                "median_reprojection_error_px": float(np.median(errs)),
                "p95_reprojection_error_px": float(np.percentile(errs, 95)),
                "median_track_length": float(np.median(tlens)),
                "max_track_length": int(np.max(tlens)),
                "bbox_min": xyz.min(axis=0).tolist(),
                "bbox_max": xyz.max(axis=0).tolist(),
            }
        )
    return base


# ---------------------------------------------------------------------------
# Vectorized / GPU Covisibility Clustering & Splitting
# ---------------------------------------------------------------------------


@jax.jit
def _covisibility_matmul_chunk_gpu(a_chunk: jax.Array) -> jax.Array:
    """Compute exact chunk covisibility ``A @ A.T`` on GPU in float32."""
    return jnp.matmul(a_chunk, a_chunk.T)


def cluster_reconstruction(
    rec: Reconstruction,
    min_covisibility_count: int = 100,
    min_edge_weight_threshold: float = 0.15,
    min_num_reg_frames: int = 3,
) -> List[Reconstruction]:
    """COLMAP ``model_clusterer``: split a sparse model by covisibility graph components."""
    if not rec.images:
        return []

    img_ids = sorted(rec.images.keys())
    n_img = len(img_ids)
    img_ids_arr = np.asarray(img_ids, dtype=np.int64)
    table = _TrackTable(rec)
    n_pts = len(table.pt_ids)

    adj: Dict[int, List[int]] = {iid: [] for iid in img_ids}
    min_cov = int(min_covisibility_count)
    min_w = float(min_edge_weight_threshold)

    if n_pts > 0 and table.all_iids.size > 0:
        pos = np.searchsorted(img_ids_arr, table.all_iids)
        in_range = pos < n_img
        pos_safe = np.where(in_range, pos, 0)
        valid = in_range & (img_ids_arr[pos_safe] == table.all_iids)
        v_pt = table.all_pt_idx[valid].astype(np.int64, copy=False)
        v_im = pos_safe[valid].astype(np.int64, copy=False)

        if v_pt.size > 0:
            # Exact per-point deduplication matching sorted(set(pt.image_ids))
            uniq_keys = np.unique(v_pt * n_img + v_im)
            u_pt = uniq_keys // n_img
            u_im = uniq_keys % n_img
            obs_count = np.bincount(u_im, minlength=n_img)

            if n_img <= 8192:
                # Chunked binary incidence matmul: A_c @ A_c.T (exact integer counts up to 2^24 per chunk)
                chunk_pts = 4096
                use_gpu = is_gpu_backend() and n_pts >= 512 and n_img >= 16
                if use_gpu:
                    cov_gpu = jnp.zeros((n_img, n_img), dtype=jnp.float32)
                    for p0 in range(0, n_pts, chunk_pts):
                        p1 = min(n_pts, p0 + chunk_pts)
                        s0 = int(np.searchsorted(u_pt, p0, side="left"))
                        s1 = int(np.searchsorted(u_pt, p1, side="left"))
                        if s0 >= s1:
                            continue
                        A_c = np.zeros((n_img, p1 - p0), dtype=np.float32)
                        A_c[u_im[s0:s1], u_pt[s0:s1] - p0] = 1.0
                        cov_gpu = cov_gpu + _covisibility_matmul_chunk_gpu(jax.device_put(A_c))
                    cov_mat = np.rint(np.asarray(jax.device_get(cov_gpu), dtype=np.float64)).astype(np.int64)
                else:
                    cov_mat = np.zeros((n_img, n_img), dtype=np.int64)
                    for p0 in range(0, n_pts, chunk_pts):
                        p1 = min(n_pts, p0 + chunk_pts)
                        s0 = int(np.searchsorted(u_pt, p0, side="left"))
                        s1 = int(np.searchsorted(u_pt, p1, side="left"))
                        if s0 >= s1:
                            continue
                        A_c = np.zeros((n_img, p1 - p0), dtype=np.float32)
                        A_c[u_im[s0:s1], u_pt[s0:s1] - p0] = 1.0
                        cov_mat += np.rint(A_c @ A_c.T).astype(np.int64)

                denom = np.maximum(np.minimum(obs_count[:, None], obs_count[None, :]), 1)
                edge_ok = (cov_mat >= min_cov) & ((cov_mat.astype(np.float64) / denom.astype(np.float64)) >= min_w)
                ia_idx, ib_idx = np.nonzero(np.triu(edge_ok, k=1))
                for a, b in zip(ia_idx.tolist(), ib_idx.tolist()):
                    ia_id, ib_id = img_ids[a], img_ids[b]
                    adj[ia_id].append(ib_id)
                    adj[ib_id].append(ia_id)
            else:
                # Sparse fallback for >8192 images to avoid O(N_img^2) RAM
                cov_dict: Dict[Tuple[int, int], int] = {}
                starts = np.nonzero(np.r_[True, u_pt[1:] != u_pt[:-1]])[0]
                ends = np.r_[starts[1:], u_pt.size]
                for s0, s1 in zip(starts.tolist(), ends.tolist()):
                    im_slice = u_im[s0:s1].tolist()
                    n_u = len(im_slice)
                    for a in range(n_u):
                        ia = im_slice[a]
                        for b in range(a + 1, n_u):
                            key = (ia, im_slice[b])
                            cov_dict[key] = cov_dict.get(key, 0) + 1
                for (a, b), count in cov_dict.items():
                    if count < min_cov:
                        continue
                    denom_i = max(int(min(obs_count[a], obs_count[b])), 1)
                    if float(count) / float(denom_i) >= min_w:
                        ia_id, ib_id = img_ids[a], img_ids[b]
                        adj[ia_id].append(ib_id)
                        adj[ib_id].append(ia_id)

    visited: set[int] = set()
    components: List[set[int]] = []
    for iid in img_ids:
        if iid in visited:
            continue
        comp: set[int] = set()
        stack = [iid]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.add(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    stack.append(nb)
        if len(comp) >= int(min_num_reg_frames):
            components.append(comp)

    components.sort(key=len, reverse=True)
    return [table.subset(comp) for comp in components]


def split_reconstruction(
    rec: Reconstruction,
    split_type: str = "tiles",
    split_params: Tuple[int, ...] = (2, 1, 1),
    overlap_ratio: float = 0.1,
    min_reg_images: int = 2,
) -> List[Reconstruction]:
    """COLMAP ``model_splitter``: partition a sparse reconstruction into overlapping sub-models.

    Parameters
    ----------
    split_type : ``"tiles"`` (3D grid ``(nx, ny, nz)``) or ``"parts"`` (``(num_parts,)`` along PCA axis).
    """
    st = str(split_type).strip().lower()
    if st not in ("tiles", "parts"):
        raise ValueError(f"Unknown split_type '{split_type}'. Expected 'tiles' or 'parts'")
    params_tuple = tuple(int(v) for v in split_params)
    if not params_tuple:
        raise ValueError("split_params cannot be empty")
    if any(v < 1 for v in params_tuple):
        raise ValueError(f"split_params entries must be >= 1, got {params_tuple!r}")
    if not rec.images:
        return []

    img_ids = sorted(rec.images.keys())
    centers = rec.camera_centers(img_ids)
    table = _TrackTable(rec)

    sub_models: List[Reconstruction] = []
    if st == "parts":
        n_parts = params_tuple[0]
        centered = centers - centers.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt[0]
        order = np.argsort(proj)
        chunk = max(1, int(np.ceil(len(img_ids) / float(n_parts))))
        pad_n = max(1, int(round(chunk * overlap_ratio))) if overlap_ratio > 0 else 0
        for p in range(n_parts):
            s0 = max(0, p * chunk - pad_n)
            s1 = min(len(img_ids), (p + 1) * chunk + pad_n)
            keep = {img_ids[int(k)] for k in order[s0:s1]}
            if len(keep) >= min_reg_images:
                sub_models.append(table.subset(keep))
    else:
        nx = params_tuple[0]
        ny = params_tuple[1] if len(params_tuple) >= 2 else 1
        nz = params_tuple[2] if len(params_tuple) >= 3 else 1
        bmin = centers.min(axis=0) - 1e-6
        bmax = centers.max(axis=0) + 1e-6
        span = np.maximum(bmax - bmin, 1e-6)
        dims = np.array([nx, ny, nz], dtype=np.float64)
        step = span / dims
        ov = step * max(float(overlap_ratio), 0.0)
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    idx_v = np.array([ix, iy, iz], dtype=np.float64)
                    lo = bmin + idx_v * step - ov
                    hi = bmin + (idx_v + 1.0) * step + ov
                    in_tile = np.all((centers >= lo[None, :]) & (centers <= hi[None, :]), axis=-1)
                    keep = {img_ids[k] for k in np.nonzero(in_tile)[0].tolist()}
                    if len(keep) >= min_reg_images:
                        sub_models.append(table.subset(keep))
    return sub_models


def delete_images_from_reconstruction(
    rec: Reconstruction,
    image_names: Optional[List[str]] = None,
    image_ids: Optional[List[int]] = None,
) -> Reconstruction:
    """COLMAP ``image_deleter``: remove images by name/ID and prune orphaned 3D tracks."""
    del_names = set(image_names or [])
    del_ids = {int(i) for i in (image_ids or [])}
    kept_ids = {
        iid
        for iid, img in rec.images.items()
        if iid not in del_ids and img.name not in del_names and Path(img.name).name not in del_names
    }
    return _subset_reconstruction_by_images(rec, kept_ids)


def filter_reconstruction_images(
    rec: Reconstruction,
    min_focal_length_ratio: float = 0.1,
    max_focal_length_ratio: float = 10.0,
    max_extra_param: float = 1.0,
    min_num_observations: int = 10,
) -> Reconstruction:
    """COLMAP ``image_filterer``: prune images with bogus intrinsics or too few 3D observations."""
    bad_ids: List[int] = []
    for iid, img in rec.images.items():
        cam = rec.cameras.get(img.camera_id)
        n_obs = int(np.count_nonzero(img.point3D_ids >= 0))
        if (
            cam is None
            or not check_camera_intrinsics_valid(
                cam,
                min_focal_length_ratio=min_focal_length_ratio,
                max_focal_length_ratio=max_focal_length_ratio,
                max_extra_param=max_extra_param,
            )
            or n_obs < min_num_observations
        ):
            bad_ids.append(iid)
    return delete_images_from_reconstruction(rec, image_ids=bad_ids)


# ---------------------------------------------------------------------------
# Fused GPU Point Filtering (Reprojection + Exact Spherical-Inequality Parallax)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("is_bc_only",))
def _filter_points_metrics_gpu(
    Rs: jax.Array,
    ts: jax.Array,
    Cs: jax.Array,
    img_cam_u: jax.Array,
    pts3d: jax.Array,
    pts_finite: jax.Array,
    obs_img: jax.Array,
    obs_pt: jax.Array,
    obs_xy: jax.Array,
    obs_valid_in: jax.Array,
    max_reproj_err: jax.Array,
    cos_min_ang: jax.Array,
    cos_half_min_ang: jax.Array,
    *,
    is_bc_only: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused GPU projection + error aggregation + exact O(M) spherical-inequality parallax screen."""
    dtype = pts3d.dtype
    b_p = pts3d.shape[0]
    b_m = obs_img.shape[0]

    pts_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = (
        project_cam_points_brown_conrady(pts_cam, img_cam_u[obs_img])
        if is_bc_only
        else project_cam_points(pts_cam, img_cam_u[obs_img])
    )
    zs = pts_cam[:, 2]
    diff = proj - obs_xy
    errs = jnp.sqrt(jnp.sum(diff * diff, axis=-1))

    obs_ok = (
        obs_valid_in
        & pts_finite[obs_pt]
        & jnp.isfinite(errs)
        & (zs > jnp.asarray(1e-4, dtype=dtype))
        & (errs <= max_reproj_err)
    )
    safe_err = jnp.where(obs_ok, errs, jnp.asarray(0.0, dtype=dtype))
    err_sum = jax.ops.segment_sum(safe_err, obs_pt, num_segments=b_p)
    err_cnt = jax.ops.segment_sum(obs_ok.astype(jnp.int32), obs_pt, num_segments=b_p)

    # Unit viewing rays from camera center to 3D point
    ray = pts3d[obs_pt] - Cs[obs_img]
    rn_sq = jnp.sum(ray * ray, axis=-1)
    ray_ok = obs_ok & jnp.isfinite(rn_sq) & (rn_sq > jnp.asarray(1e-16, dtype=dtype))
    rn_safe = jnp.sqrt(jnp.where(ray_ok, rn_sq, jnp.asarray(1.0, dtype=dtype)))
    u_ray = jnp.where(ray_ok[:, None], ray / rn_safe[:, None], jnp.asarray(0.0, dtype=dtype))
    ray_cnt = jax.ops.segment_sum(ray_ok.astype(jnp.int32), obs_pt, num_segments=b_p)

    # Exact O(M) sufficient-pass test: compare all track rays against the first valid ray u_0
    idx_arr = jnp.arange(b_m, dtype=jnp.int32)
    first_idx = jax.ops.segment_min(jnp.where(ray_ok, idx_arr, jnp.int32(b_m)), obs_pt, num_segments=b_p)
    has_ref = first_idx < jnp.int32(b_m)
    ref_ray = u_ray[jnp.minimum(first_idx, jnp.int32(b_m - 1))]
    dot_ref = jnp.sum(u_ray * ref_ray[obs_pt], axis=-1)
    min_dot_ref = jax.ops.segment_min(
        jnp.where(ray_ok, dot_ref, jnp.asarray(2.0, dtype=dtype)), obs_pt, num_segments=b_p
    )
    pass_fast = has_ref & (min_dot_ref <= cos_min_ang - jnp.asarray(1e-9, dtype=dtype))

    # Exact O(M) sufficient-fail test: if every ray is within theta_min/2 of the mean ray, max pairwise < theta_min
    sum_ray = jax.ops.segment_sum(u_ray, obs_pt, num_segments=b_p)
    m_sq = jnp.sum(sum_ray * sum_ray, axis=-1)
    m_ok = m_sq > jnp.asarray(1e-16, dtype=dtype)
    m_unit = jnp.where(
        m_ok[:, None],
        sum_ray / jnp.sqrt(jnp.where(m_ok, m_sq, jnp.asarray(1.0, dtype=dtype)))[:, None],
        jnp.asarray(0.0, dtype=dtype),
    )
    dot_mean = jnp.sum(u_ray * m_unit[obs_pt], axis=-1)
    min_dot_mean = jax.ops.segment_min(
        jnp.where(ray_ok, dot_mean, jnp.asarray(2.0, dtype=dtype)), obs_pt, num_segments=b_p
    )
    fail_fast = m_ok & (min_dot_mean > cos_half_min_ang + jnp.asarray(1e-9, dtype=dtype))

    return obs_ok, ray_ok, err_sum, err_cnt, ray_cnt, pass_fast, fail_fast


def filter_reconstruction_points(
    rec: Reconstruction,
    min_track_len: int = 2,
    max_reproj_error: float = 4.0,
    min_tri_angle_deg: float = 1.5,
) -> Reconstruction:
    """COLMAP ``point_filtering``: filter 3D points on GPU by track length, reprojection error & parallax."""
    out = Reconstruction(cameras=deepcopy(rec.cameras))
    for iid, img in rec.images.items():
        out.images[iid] = RegisteredImage(
            image_id=img.image_id,
            name=img.name,
            camera_id=img.camera_id,
            qvec=img.qvec.copy(),
            tvec=img.tvec.copy(),
            xys=img.xys.copy(),
            point3D_ids=np.full_like(img.point3D_ids, -1),
        )
    if not rec.images or not rec.points3D:
        return out

    img_ids = sorted(rec.images.keys())
    n_img = len(img_ids)
    img_objs = [rec.images[iid] for iid in img_ids]
    qvecs = np.stack([im.qvec for im in img_objs], axis=0)
    Rs = qvec_to_rotmat_np(qvecs)
    ts = np.stack([im.tvec for im in img_objs], axis=0).astype(np.float64, copy=False)
    Cs = -np.einsum("nji,nj->ni", Rs, ts)
    cam_u = np.stack([rec.cameras[im.camera_id].to_unified() for im in img_objs], axis=0).astype(np.float64, copy=False)

    pt_ids = sorted(rec.points3D.keys())
    n_pts = len(pt_ids)
    pt_objs = [rec.points3D[pid] for pid in pt_ids]
    pts = np.stack([p.xyz for p in pt_objs], axis=0).astype(np.float64, copy=False)
    pts_finite = np.all(np.isfinite(pts), axis=-1)

    # Vectorized observation packing (zero Python nested loop over observations)
    track_lens = np.fromiter(
        (min(len(p.image_ids), len(p.point2D_idxs)) for p in pt_objs),
        dtype=np.int64,
        count=n_pts,
    )
    if int(track_lens.sum()) == 0:
        return out

    raw_iids = np.concatenate(
        [np.asarray(p.image_ids[:tl], dtype=np.int64) for p, tl in zip(pt_objs, track_lens.tolist()) if tl > 0]
    )
    raw_kidxs = np.concatenate(
        [np.asarray(p.point2D_idxs[:tl], dtype=np.int64) for p, tl in zip(pt_objs, track_lens.tolist()) if tl > 0]
    )
    raw_pt = np.repeat(np.arange(n_pts, dtype=np.int32), track_lens)

    img_ids_arr = np.asarray(img_ids, dtype=np.int64)
    pos = np.searchsorted(img_ids_arr, raw_iids)
    in_range = pos < n_img
    pos_safe = np.where(in_range, pos, 0)
    valid_img = in_range & (img_ids_arr[pos_safe] == raw_iids)

    kp_counts = np.fromiter((int(im.xys.shape[0]) for im in img_objs), dtype=np.int64, count=n_img)
    kp_offsets = np.empty(n_img, dtype=np.int64)
    kp_offsets[0] = 0
    if n_img > 1:
        np.cumsum(kp_counts[:-1], out=kp_offsets[1:])

    valid_kp = valid_img & (raw_kidxs >= 0) & (raw_kidxs < kp_counts[pos_safe])
    obs_img = pos_safe[valid_kp].astype(np.int32, copy=False)
    obs_pt = raw_pt[valid_kp]
    obs_kidx = raw_kidxs[valid_kp].astype(np.int32, copy=False)
    M = int(obs_img.shape[0])
    if M == 0:
        return out

    all_xys = np.concatenate(
        [np.asarray(im.xys, dtype=np.float64).reshape(-1, 2) for im in img_objs if im.xys.shape[0] > 0],
        axis=0,
    )
    obs_xy = np.ascontiguousarray(all_xys[kp_offsets[obs_img] + obs_kidx], dtype=np.float64)

    min_len_eff = max(2, int(min_track_len))
    min_ang_rad = float(np.radians(min_tri_angle_deg))
    cos_min = float(np.cos(min_ang_rad))
    cos_half = float(np.cos(0.5 * min_ang_rad))
    is_bc_only = bool(np.all(np.abs(cam_u[:, FAMILY_SLOT]) < 0.5))

    if M > 4096 or not is_bc_only:
        b_i = bucket_size(n_img, min_bucket=16)
        b_p = coarse_bucket_size(n_pts, min_bucket=4096, factor=4)
        b_m = coarse_bucket_size(M, min_bucket=4096, factor=4)

        Rs_p = np.broadcast_to(np.eye(3, dtype=np.float64), (b_i, 3, 3)).copy()
        Rs_p[:n_img] = Rs
        ts_p = pad_array(ts, b_i, fill_value=0.0)
        Cs_p = pad_array(Cs, b_i, fill_value=0.0)
        cu_p = np.repeat(cam_u[0:1], b_i, axis=0)
        cu_p[:n_img] = cam_u
        pts_p = np.zeros((b_p, 3), dtype=np.float64)
        pts_p[:, 2] = 1.0
        pts_p[:n_pts] = np.where(pts_finite[:, None], pts, 0.0)
        pf_p = np.zeros((b_p,), dtype=bool)
        pf_p[:n_pts] = pts_finite
        oi_p = pad_array(obs_img, b_m, fill_value=0)
        op_p = pad_array(obs_pt, b_m, fill_value=0)
        xy_p = pad_array(obs_xy, b_m, fill_value=0.0)
        ov_p = np.zeros((b_m,), dtype=bool)
        ov_p[:M] = True

        with x64_context(True):
            args_d = jax.device_put((Rs_p, ts_p, Cs_p, cu_p, pts_p, pf_p, oi_p, op_p, xy_p, ov_p))
            res_d = _filter_points_metrics_gpu(
                *args_d,
                jnp.float64(max_reproj_error),
                jnp.float64(cos_min),
                jnp.float64(cos_half),
                is_bc_only=is_bc_only,
            )
            obs_ok_h, ray_ok_h, err_sum_h, err_cnt_h, ray_cnt_h, pass_h, fail_h = jax.device_get(res_d)

        obs_ok = np.asarray(obs_ok_h, dtype=bool)[:M]
        ray_ok = np.asarray(ray_ok_h, dtype=bool)[:M]
        err_sum = np.asarray(err_sum_h, dtype=np.float64)[:n_pts]
        err_cnt = np.asarray(err_cnt_h, dtype=np.int32)[:n_pts]
        ray_cnt = np.asarray(ray_cnt_h, dtype=np.int32)[:n_pts]
        pass_fast = np.asarray(pass_h, dtype=bool)[:n_pts]
        fail_fast = np.asarray(fail_h, dtype=bool)[:n_pts]
    else:
        proj, zs = batch_project_observations(Rs, ts, cam_u, pts, obs_img, obs_pt)
        errs = np.linalg.norm(proj - obs_xy, axis=-1)
        obs_ok = pts_finite[obs_pt] & np.isfinite(errs) & (zs > 1e-4) & (errs <= max_reproj_error)
        err_sum = np.bincount(obs_pt[obs_ok], weights=errs[obs_ok], minlength=n_pts)
        err_cnt = np.bincount(obs_pt[obs_ok], minlength=n_pts)

        rays = pts[obs_pt] - Cs[obs_img]
        rn_sq = np.sum(rays * rays, axis=-1)
        ray_ok = obs_ok & np.isfinite(rn_sq) & (rn_sq > 1e-16)
        ray_cnt = np.bincount(obs_pt[ray_ok], minlength=n_pts)
        pass_fast = np.zeros(n_pts, dtype=bool)
        fail_fast = np.zeros(n_pts, dtype=bool)
        if bool(np.any(ray_ok)):
            r_idx = np.nonzero(ray_ok)[0]
            r_pt = obs_pt[r_idx]
            u_r = rays[r_idx] / np.sqrt(rn_sq[r_idx])[:, None]
            # First valid ray per point (r_pt is sorted ascending)
            is_first = np.r_[True, r_pt[1:] != r_pt[:-1]]
            first_pos = np.nonzero(is_first)[0]
            ref_rays = np.zeros((n_pts, 3), dtype=np.float64)
            ref_rays[r_pt[first_pos]] = u_r[first_pos]
            dot_ref = np.sum(u_r * ref_rays[r_pt], axis=-1)
            min_dot_ref = np.full(n_pts, 2.0, dtype=np.float64)
            np.minimum.at(min_dot_ref, r_pt, dot_ref)
            pass_fast = min_dot_ref <= (cos_min - 1e-9)

            sum_r = np.zeros((n_pts, 3), dtype=np.float64)
            np.add.at(sum_r, r_pt, u_r)
            m_sq = np.sum(sum_r * sum_r, axis=-1)
            m_ok = m_sq > 1e-16
            m_unit = np.zeros((n_pts, 3), dtype=np.float64)
            m_unit[m_ok] = sum_r[m_ok] / np.sqrt(m_sq[m_ok])[:, None]
            dot_mean = np.sum(u_r * m_unit[r_pt], axis=-1)
            min_dot_mean = np.full(n_pts, 2.0, dtype=np.float64)
            np.minimum.at(min_dot_mean, r_pt, dot_mean)
            fail_fast = m_ok & (min_dot_mean > (cos_half + 1e-9))

    # Candidate points meeting track length & ray count
    cand = (err_cnt >= min_len_eff) & (ray_cnt >= 2)
    pt_keep = cand & pass_fast
    borderline = cand & (~pass_fast) & (~fail_fast)

    # Exact pairwise check ONLY for the tiny borderline fraction
    if bool(np.any(borderline)):
        b_mask = ray_ok & borderline[obs_pt]
        b_obs_pt = obs_pt[b_mask]
        b_rays = pts[b_obs_pt] - Cs[obs_img[b_mask]]
        b_rays = b_rays / np.linalg.norm(b_rays, axis=-1, keepdims=True)
        # b_obs_pt is already sorted ascending
        starts = np.nonzero(np.r_[True, b_obs_pt[1:] != b_obs_pt[:-1]])[0]
        ends = np.r_[starts[1:], b_obs_pt.size]
        b_pids = b_obs_pt[starts]
        b_lens = ends - starts
        # Group small tracks by exact length for batched einsum Gram matrices
        for k_len in np.unique(b_lens).tolist():
            grp = np.nonzero(b_lens == k_len)[0]
            if k_len <= 32 and grp.size >= 2:
                idx2d = starts[grp, None] + np.arange(k_len, dtype=np.int64)[None, :]
                rmat_b = b_rays[idx2d]  # (G, k_len, 3)
                dots = np.einsum("gki,gli->gkl", rmat_b, rmat_b)
                min_dots = np.min(dots, axis=(1, 2))
                max_angs = np.arccos(np.clip(min_dots, -1.0, 1.0))
                pt_keep[b_pids[grp]] = max_angs >= min_ang_rad
            else:
                for g_i in grp.tolist():
                    rmat = b_rays[starts[g_i] : ends[g_i]]
                    max_ang = float(np.arccos(np.clip(float(np.min(rmat @ rmat.T)), -1.0, 1.0)))
                    if max_ang >= min_ang_rad:
                        pt_keep[b_pids[g_i]] = True

    if not bool(np.any(pt_keep)):
        return out

    final_obs = obs_ok & pt_keep[obs_pt]
    f_iids = img_ids_arr[obs_img[final_obs]].astype(np.int32, copy=False)
    f_kidxs = obs_kidx[final_obs]
    kept_pts = np.nonzero(pt_keep)[0]
    kept_cnts = err_cnt[kept_pts]
    kept_mean_err = err_sum[kept_pts] / np.maximum(kept_cnts, 1)

    ends = np.cumsum(kept_cnts)
    starts = np.empty_like(ends)
    starts[0] = 0
    if ends.size > 1:
        starts[1:] = ends[:-1]

    out_imgs = out.images
    for loc_idx, (pi_raw, s0, s1) in enumerate(zip(kept_pts.tolist(), starts.tolist(), ends.tolist())):
        pid = pt_ids[pi_raw]
        pt = pt_objs[pi_raw]
        ni = f_iids[s0:s1].copy()
        nk = f_kidxs[s0:s1].copy()
        out.points3D[pid] = Point3D(
            point3D_id=pid,
            xyz=pt.xyz.copy(),
            rgb=pt.rgb.copy(),
            error=float(kept_mean_err[loc_idx]),
            image_ids=ni,
            point2D_idxs=nk,
        )
        for iid_i, k_i in zip(ni.tolist(), nk.tolist()):
            out_imgs[iid_i].point3D_ids[k_i] = pid
    return out


# ---------------------------------------------------------------------------
# Vectorized 3D Point Color Extraction
# ---------------------------------------------------------------------------


def extract_colors_for_reconstruction(
    rec: Reconstruction,
    image_dir: str | Path,
) -> Reconstruction:
    """COLMAP ``color_extractor``: re-sample averaged RGB colors for all 3D points from source images."""
    from PIL import Image

    out = deepcopy(rec)
    if not out.points3D or not out.images:
        return out

    img_root = Path(image_dir)
    pt_ids = sorted(out.points3D.keys())
    n_pts = len(pt_ids)
    pt_ids_arr = np.asarray(pt_ids, dtype=np.int64)
    accum = np.zeros((n_pts, 3), dtype=np.float64)
    counts = np.zeros((n_pts,), dtype=np.int64)

    for _iid, img in out.images.items():
        p = img_root / img.name
        if not p.is_file():
            continue
        try:
            with Image.open(p) as im:
                if im.mode.startswith("I;16") or im.mode == "I":
                    raw_i = np.asarray(im, dtype=np.float64)
                    scale_i = (
                        255.0 / 65535.0
                        if im.mode.startswith("I;16") or float(raw_i.max(initial=0.0)) > 255.5
                        else 1.0
                    )
                    g_u8 = np.clip(np.round(raw_i * scale_i), 0.0, 255.0)
                    rgb = np.repeat(g_u8[:, :, None], 3, axis=-1) if g_u8.ndim == 2 else g_u8[..., :3]
                else:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float64)
        except Exception:
            continue
        if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0 or rgb.shape[2] < 3:
            continue
        h, w = rgb.shape[:2]
        cam = out.cameras.get(img.camera_id)
        cw = cam.width if cam is not None and cam.width > 0 else w
        ch = cam.height if cam is not None and cam.height > 0 else h
        sx = w / float(max(cw, 1))
        sy = h / float(max(ch, 1))
        n_lim = min(int(img.xys.shape[0]), int(img.point3D_ids.shape[0]))
        if n_lim == 0:
            continue
        pids_slice = np.asarray(img.point3D_ids[:n_lim], dtype=np.int64)
        xys_slice = np.asarray(img.xys[:n_lim], dtype=np.float64)
        valid_k = (pids_slice >= 0) & np.all(np.isfinite(xys_slice), axis=-1)
        if not bool(np.any(valid_k)):
            continue
        cand_pids = pids_slice[valid_k]
        cand_xys = xys_slice[valid_k]
        pos = np.searchsorted(pt_ids_arr, cand_pids)
        in_range = pos < n_pts
        pos_safe = np.where(in_range, pos, 0)
        matched = in_range & (pt_ids_arr[pos_safe] == cand_pids)
        if not bool(np.any(matched)):
            continue
        pt_idx = pos_safe[matched]
        xy_m = cand_xys[matched]
        xi = np.clip(np.rint(xy_m[:, 0] * sx).astype(np.int64), 0, w - 1)
        yi = np.clip(np.rint(xy_m[:, 1] * sy).astype(np.int64), 0, h - 1)
        sampled = rgb[yi, xi, :3]
        np.add.at(accum, pt_idx, sampled)
        counts += np.bincount(pt_idx, minlength=n_pts)

    nonzero = np.nonzero(counts > 0)[0]
    if nonzero.size > 0:
        avg_rgb = np.clip(np.round(accum[nonzero] / counts[nonzero, None]), 0, 255).astype(np.uint8)
        for k_pos, pi in enumerate(nonzero.tolist()):
            out.points3D[pt_ids[pi]].rgb = avg_rgb[k_pos].copy()
    return out

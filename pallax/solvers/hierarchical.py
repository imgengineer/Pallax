"""Large-Scale Divide-and-Conquer Hierarchical SfM (COLMAP ``hierarchical_mapper``).

Scales SfM cleanly to very large photo collections by:
  1. Partitioning the verified view graph into a balanced binary hierarchy of overlapping
     scene clusters via recursive Spectral Normalized-Cut bipartition (Fiedler vector of
     the normalized graph Laplacian ``L_sym = I - D^{-1/2} W D^{-1/2}``) + boundary overlap
     expansion along strongest cut edges so sibling clusters share ``>= 3`` covisible images.
  2. Independently reconstructing each leaf cluster using either GPU Incremental SfM
     (``mapper``) or GPU Paper-Exact GLOMAP (``global_mapper``).
  3. Merging sibling reconstructions bottom-up via Sim(3) RANSAC alignment & track fusion
     (``merge_reconstructions``), followed by optional GPU Sparse Schur-Complement Global BA
     (with optional metric 3D pose priors).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.solvers._common import _align_centers_sim3, _run_validated_ba
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import Camera
from pallax.config import BAConfig, HierarchicalSfMConfig as HierarchicalSfMConfig
from pallax.features.sift import ImageFeatures, ImageMeta
from pallax.solvers.global_sfm import GlobalSfMMapper
from pallax.solvers.global_sfm.rotation_averaging import _connected_components
from pallax.io.colmap import Reconstruction, rotmat_to_qvec_np
from pallax.io.model_tools import (
    apply_sim3_to_reconstruction,
    merge_reconstructions,
)
from pallax.kernels.runtime import is_gpu_backend
from pallax.solvers.sfm import IncrementalSfMMapper
from pallax.geometry.two_view import TwoViewGeometry
from pallax.types import pack_reconstruction_arrays, x64_context

_INVALID_HIER_CONFIGS = ("UNDEFINED", "DEGENERATE", "WATERMARK", "MULTIPLE")


@dataclass
class ClusterNode:
    """Binary cluster tree node used by ``hierarchical_mapper``."""

    image_ids: List[int]
    children: List["ClusterNode"] = field(default_factory=list)


def _connected_components_weighted(
    image_ids: List[int],
    edges: Dict[Tuple[int, int], TwoViewGeometry],
) -> List[List[int]]:
    id_set = set(image_ids)
    valid_edges = {
        (i, j): tvg
        for (i, j), tvg in edges.items()
        if (
            i in id_set
            and j in id_set
            and tvg.num_inliers > 0
            and tvg.config_type not in _INVALID_HIER_CONFIGS
        )
    }
    return _connected_components(valid_edges)


def _spectral_bipartition(
    nodes: List[int],
    edges: Dict[Tuple[int, int], TwoViewGeometry],
    overlap: int,
) -> Tuple[List[int], List[int]]:
    """Normalized-Cut spectral bipartition + boundary overlap augmentation along strongest cut edges."""
    n = len(nodes)
    id_to_idx = {iid: k for k, iid in enumerate(nodes)}
    W = np.zeros((n, n), dtype=np.float64)
    for (i, j), tvg in edges.items():
        if (
            i in id_to_idx
            and j in id_to_idx
            and tvg.num_inliers > 0
            and tvg.config_type not in _INVALID_HIER_CONFIGS
        ):
            a, b = id_to_idx[i], id_to_idx[j]
            w = float(max(tvg.num_inliers, 1))
            W[a, b] = w
            W[b, a] = w

    deg = np.sum(W, axis=1)
    inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n, dtype=np.float64) - (W * inv_sqrt_d[:, None] * inv_sqrt_d[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    if n >= 256 and is_gpu_backend():
        with x64_context(True):
            _, evecs_j = jnp.linalg.eigh(jax.device_put(L_sym))
            evecs = np.asarray(jax.device_get(evecs_j), dtype=np.float64)
    else:
        _, evecs = np.linalg.eigh(L_sym)
    fiedler = evecs[:, 1] if n >= 2 else np.zeros(n, dtype=np.float64)

    order = np.argsort(fiedler)
    mid = n // 2
    left_set = {nodes[int(k)] for k in order[:mid]}
    right_set = {nodes[int(k)] for k in order[mid:]}

    # Expand both sides across the cut by up to `overlap` highest-weight boundary images
    min_side = min(len(left_set), len(right_set))
    eff_overlap = min(max(overlap, 3), max(3 if min_side >= 4 else 1, min_side - 1))
    cut_edges = []
    for (i, j), tvg in edges.items():
        if tvg.num_inliers <= 0 or tvg.config_type in _INVALID_HIER_CONFIGS:
            continue
        if (i in left_set and j in right_set) or (j in left_set and i in right_set):
            cut_edges.append((float(tvg.num_inliers), i, j))
    cut_edges.sort(key=lambda x: -x[0])

    left_ext = set(left_set)
    right_ext = set(right_set)
    for _w, u, v in cut_edges:
        if len(left_ext & right_ext) >= eff_overlap:
            break
        if u in left_set and v in right_set:
            if len(left_ext) <= len(right_ext):
                left_ext.add(v)
            else:
                right_ext.add(u)
            if len(left_ext & right_ext) < eff_overlap:
                right_ext.add(u)
                left_ext.add(v)
        elif v in left_set and u in right_set:
            if len(left_ext) <= len(right_ext):
                left_ext.add(u)
            else:
                right_ext.add(v)
            if len(left_ext & right_ext) < eff_overlap:
                right_ext.add(v)
                left_ext.add(u)

    return sorted(left_ext), sorted(right_ext)


def cluster_view_graph(
    image_ids: List[int],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    leaf_max_num_images: int = 500,
    image_overlap: int = 50,
    min_model_size: int = 3,
    max_depth: int = 12,
) -> List[ClusterNode]:
    """Build a forest of overlapping binary cluster trees (one tree per connected component)."""
    comps = _connected_components_weighted(image_ids, two_view_geoms)

    def build_node(nodes: List[int], depth: int) -> ClusterNode:
        if len(nodes) <= leaf_max_num_images or depth >= max_depth or len(nodes) < max(2 * min_model_size, 6):
            return ClusterNode(image_ids=nodes, children=[])
        left, right = _spectral_bipartition(nodes, two_view_geoms, overlap=image_overlap)
        # Guard against non-shrinking split (e.g. overlap >= cluster size)
        if len(left) >= len(nodes) or len(right) >= len(nodes) or len(left) < min_model_size or len(right) < min_model_size:
            return ClusterNode(image_ids=nodes, children=[])
        return ClusterNode(
            image_ids=nodes,
            children=[build_node(left, depth + 1), build_node(right, depth + 1)],
        )

    return [build_node(c, 0) for c in comps if len(c) >= min_model_size]


def _refine_reconstruction_ba(
    rec: Reconstruction,
    ba_cfg: BAConfig,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
    pose_prior_weight: float = 5.0,
    pose_priors_by_name: Optional[Dict[str, np.ndarray]] = None,
) -> Reconstruction:
    """Run GPU Global BA directly on a merged ``Reconstruction``."""
    img_ids = sorted(rec.images.keys())
    pt_ids = sorted(rec.points3D.keys())
    if len(img_ids) < 2 or len(pt_ids) < 10:
        return rec

    # Resolve pose priors by image name first (image_ids are renumbered during merge_reconstructions!)
    resolved_priors: Dict[int, np.ndarray] = {}
    if pose_priors_by_name:
        for iid in img_ids:
            p = pose_priors_by_name.get(rec.images[iid].name)
            if p is not None:
                arr = np.asarray(p, dtype=np.float64).reshape(3)
                if np.all(np.isfinite(arr)):
                    resolved_priors[iid] = arr
    elif pose_priors:
        for iid in img_ids:
            if iid in pose_priors:
                arr = np.asarray(pose_priors[iid], dtype=np.float64).reshape(3)
                if np.all(np.isfinite(arr)):
                    resolved_priors[iid] = arr

    # Ensure merged reconstruction is aligned to the metric pose-prior frame before prior BA
    if len(resolved_priors) >= 3:
        pr_iids = sorted(resolved_priors.keys())
        src_c = np.stack([rec.images[i].camera_center() for i in pr_iids], axis=0)
        dst_c = np.stack([resolved_priors[i] for i in pr_iids], axis=0)
        aligned_ok, s_al, R_al, t_al = _align_centers_sim3(src_c, dst_c)
        if aligned_ok:
            cur_err = float(np.median(np.linalg.norm(src_c - dst_c, axis=-1)))
            pred_c = (s_al * (R_al @ src_c.T)).T + t_al[None, :]
            new_err = float(np.median(np.linalg.norm(pred_c - dst_c, axis=-1)))
            if new_err < cur_err * 0.8 or abs(s_al - 1.0) > 0.1:
                rec = apply_sim3_to_reconstruction(rec, s_al, R_al, t_al)
        else:
            resolved_priors = {}

    (
        Rs,
        ts,
        pts,
        _cam_u,
        img_cam_i,
        o_i_arr,
        _obs_cam,
        o_p_arr,
        o_xy_arr,
        packed_img_ids,
        packed_pt_ids,
        packed_cam_ids,
    ) = pack_reconstruction_arrays(rec)
    if o_i_arr.shape[0] < 10:
        return rec

    cam_list = [rec.cameras[cid] for cid in packed_cam_ids]
    p_pos = None
    p_w = None
    if len(resolved_priors) >= 3:
        pos_arr = np.zeros((len(packed_img_ids), 3), dtype=np.float64)
        w_arr = np.zeros((len(packed_img_ids), 3), dtype=np.float64)
        for idx, iid in enumerate(packed_img_ids):
            if iid in resolved_priors:
                pos_arr[idx] = resolved_priors[iid]
                w_arr[idx] = pose_prior_weight
        p_pos, p_w = pos_arr, w_arr

    res, finite_ok, cand_params = _run_validated_ba(
        Rs,
        ts,
        pts,
        cam_list,
        img_cam_i,
        o_i_arr,
        o_p_arr,
        o_xy_arr,
        ba_cfg,
        pose_prior_positions=p_pos,
        pose_prior_weights=p_w,
        ba_fn=run_bundle_adjustment,
    )
    if not finite_ok:
        return rec

    qvecs_all = rotmat_to_qvec_np(res.Rs)
    for k, iid in enumerate(packed_img_ids):
        rec.images[iid].qvec = qvecs_all[k].copy()
        rec.images[iid].tvec = res.ts[k].copy()
    for k, pid in enumerate(packed_pt_ids):
        rec.points3D[pid].xyz = res.pts3d[k].copy()
    if cand_params is not None:
        for ci, cid in enumerate(packed_cam_ids):
            rec.cameras[cid].params = cand_params[ci]
    return rec


def run_hierarchical_sfm(
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    config: Optional[HierarchicalSfMConfig] = None,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
    verbose: bool = True,
) -> List[Reconstruction]:
    """Execute COLMAP ``hierarchical_mapper`` divide-and-conquer SfM on GPU."""
    cfg = config or HierarchicalSfMConfig()
    trees = cluster_view_graph(
        sorted(image_metas.keys()),
        two_view_geoms,
        leaf_max_num_images=cfg.leaf_max_num_images,
        image_overlap=cfg.image_overlap,
        min_model_size=cfg.min_model_size,
    )
    if not trees:
        raise RuntimeError("HierarchicalSfM: no valid view-graph clusters found.")

    clean_priors: Dict[int, np.ndarray] = {}
    priors_by_name: Dict[str, np.ndarray] = {}
    if pose_priors:
        for iid, pos in pose_priors.items():
            arr = np.asarray(pos, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(arr)):
                iid_int = int(iid)
                clean_priors[iid_int] = arr
                if iid_int in image_metas:
                    priors_by_name[image_metas[iid_int].name] = arr

    leaf_counter = [0]

    def reconstruct_node(node: ClusterNode, depth: int) -> List[Reconstruction]:
        if not node.children:
            leaf_counter[0] += 1
            sub_set = set(node.image_ids)
            sub_metas = {iid: image_metas[iid] for iid in node.image_ids}
            sub_feats = {iid: features[iid] for iid in node.image_ids}
            sub_tvgs = {
                (i, j): tvg
                for (i, j), tvg in two_view_geoms.items()
                if i in sub_set and j in sub_set
            }
            sub_priors = (
                {iid: clean_priors[iid] for iid in node.image_ids if iid in clean_priors}
                if clean_priors
                else None
            )
            if verbose:
                print(
                    f"[HierarchicalSfM] Leaf #{leaf_counter[0]} (depth={depth}, "
                    f"{len(node.image_ids)} imgs, mapper={cfg.leaf_mapper_type})"
                )
            try:
                if cfg.leaf_mapper_type == "global":
                    rec = GlobalSfMMapper(
                        cameras,
                        sub_metas,
                        sub_feats,
                        sub_tvgs,
                        config=cfg.global_config,
                        pose_priors=sub_priors or None,
                    ).reconstruct(verbose=verbose)
                else:
                    rec = IncrementalSfMMapper(
                        cameras,
                        sub_metas,
                        sub_feats,
                        sub_tvgs,
                        config=cfg.sfm_config,
                        pose_priors=sub_priors or None,
                        pose_prior_weight=cfg.pose_prior_weight,
                    ).reconstruct(verbose=verbose)
                return [rec] if len(rec.images) >= cfg.min_model_size else []
            except RuntimeError as exc:
                if verbose:
                    print(f"[HierarchicalSfM] Leaf #{leaf_counter[0]} skipped: {exc}")
                return []

        # Bottom-up recursive reconstruction & merging of sibling clusters
        pool: List[Reconstruction] = []
        for ch in node.children:
            pool.extend(reconstruct_node(ch, depth + 1))

        # Iteratively merge any pair of models sharing >= 3 images
        merged_any = True
        while merged_any and len(pool) >= 2:
            merged_any = False
            pool.sort(key=lambda r: len(r.images), reverse=True)
            for a in range(len(pool)):
                names_a = {img.name for img in pool[a].images.values()}
                for b in range(a + 1, len(pool)):
                    names_b = {img.name for img in pool[b].images.values()}
                    if len(names_a & names_b) >= 3:
                        try:
                            m_rec = merge_reconstructions(
                                pool[a],
                                pool[b],
                                max_align_error=cfg.merge_max_reproj_error,
                            )
                            if verbose:
                                print(
                                    f"[HierarchicalSfM] Merged cluster ({len(pool[a].images)} + "
                                    f"{len(pool[b].images)} imgs -> {len(m_rec.images)} imgs, "
                                    f"{len(m_rec.points3D)} pts)"
                                )
                            pool[a] = m_rec
                            pool.pop(b)
                            merged_any = True
                            break
                        except ValueError:
                            continue
                if merged_any:
                    break
        return pool

    all_models: List[Reconstruction] = []
    for root in trees:
        all_models.extend(reconstruct_node(root, 0))

    if cfg.refine_merged_ba:
        all_models = [
            _refine_reconstruction_ba(
                rec,
                cfg.merge_ba_config,
                pose_priors=clean_priors or None,
                pose_prior_weight=cfg.pose_prior_weight,
                pose_priors_by_name=priors_by_name or None,
            )
            for rec in all_models
        ]

    all_models.sort(key=lambda r: len(r.images), reverse=True)
    return all_models

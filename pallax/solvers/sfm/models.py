"""Multi-model SfM mapping, fixed-pose triangulation, and incremental image registration."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from pallax.geometry.camera import Camera
from pallax.config import BAConfig, SfMConfig
from pallax.features.sift import ImageFeatures, ImageMeta
from pallax.io.colmap import Reconstruction
from pallax.solvers.rig import RigSpec
from pallax.solvers.sfm.mapper import IncrementalSfMMapper
from pallax.geometry.two_view import TwoViewGeometry


def reconstruct_multiple_models(
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    config: SfMConfig | None = None,
    max_num_models: int = 50,
    min_model_size: int = 10,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
    pose_prior_weights: Optional[Dict[int, Union[float, np.ndarray]]] = None,
    pose_prior_weight: float = 5.0,
    rig_specs: Optional[List[RigSpec]] = None,
    refine_rig_extrinsics: bool = True,
    verbose: bool = True,
) -> List[Reconstruction]:
    """COLMAP multi-model ``mapper`` / ``pose_prior_mapper``: extract all sub-models ``sparse/0, 1, ...``."""
    remaining_ids = set(image_metas.keys())
    models: List[Reconstruction] = []

    for model_idx in range(max_num_models):
        if len(remaining_ids) < (max(2, min_model_size) if models else 2):
            break
        sub_tvgs = {
            (i, j): tvg
            for (i, j), tvg in two_view_geoms.items()
            if i in remaining_ids and j in remaining_ids
        }
        if not sub_tvgs:
            break
        sub_metas = {iid: image_metas[iid] for iid in remaining_ids}
        sub_feats = {iid: features[iid] for iid in remaining_ids}
        sub_priors = (
            {iid: pose_priors[iid] for iid in remaining_ids if iid in pose_priors}
            if pose_priors
            else None
        )
        sub_prior_w = (
            {iid: pose_prior_weights[iid] for iid in remaining_ids if iid in pose_prior_weights}
            if pose_prior_weights
            else None
        )
        mapper = IncrementalSfMMapper(
            cameras,
            sub_metas,
            sub_feats,
            sub_tvgs,
            config=config,
            pose_priors=sub_priors or None,
            pose_prior_weights=sub_prior_w or None,
            pose_prior_weight=pose_prior_weight,
            rig_specs=rig_specs,
            refine_rig_extrinsics=refine_rig_extrinsics,
        )
        try:
            rec = mapper.reconstruct(verbose=verbose)
        except RuntimeError as exc:
            if verbose:
                print(f"[SfM] {exc}")
            break
        if not rec.images or (models and len(rec.images) < min_model_size):
            break
        models.append(rec)
        remaining_ids -= set(rec.images.keys())
        if verbose and remaining_ids:
            print(
                f"[SfM Multi-Model] Finished model {model_idx} ({len(rec.images)} imgs), "
                f"{len(remaining_ids)} remaining"
            )

    models.sort(key=lambda r: len(r.images), reverse=True)
    return models


def triangulate_points_from_poses(
    rec_with_poses: Reconstruction,
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    image_metas: Optional[Dict[int, ImageMeta]] = None,
    config: SfMConfig | None = None,
    refine_ba: bool = True,
) -> Reconstruction:
    """COLMAP ``point_triangulator``: triangulate 3D points from known fixed camera poses."""
    cfg = config or SfMConfig()
    metas = image_metas or {
        iid: ImageMeta(iid, img.name, img.camera_id) for iid, img in rec_with_poses.images.items()
    }
    mapper = IncrementalSfMMapper(
        cameras=rec_with_poses.cameras,
        image_metas=metas,
        features={iid: features[iid] for iid in rec_with_poses.images},
        two_view_geoms={
            (i, j): tvg
            for (i, j), tvg in two_view_geoms.items()
            if i in rec_with_poses.images and j in rec_with_poses.images
        },
        config=cfg,
    )
    for iid, img in rec_with_poses.images.items():
        mapper.poses[iid] = (img.R(), img.tvec.copy())
        mapper._mark_image_registered(iid)

    mapper.retriangulate_all()
    mapper._filter_observations()
    if refine_ba and len(mapper.pts3d_xyz) >= 10:
        # Optimize 3D points with all known camera poses held strictly fixed!
        fixed_all = set(mapper.poses.keys())
        ba_pts_only = BAConfig(
            max_iterations=20,
            refine_focal_length=False,
            refine_extra_params=False,
            backend=cfg.global_ba.backend,
        )
        mapper._run_ba_subset(sorted(mapper.poses.keys()), fixed_ids=fixed_all, ba_cfg=ba_pts_only)
        mapper._filter_observations()
    return mapper.build_reconstruction()


def register_images_into_model(
    existing_rec: Reconstruction,
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    config: SfMConfig | None = None,
    triangulate_new: bool = True,
    refine_ba: bool = False,
) -> Reconstruction:
    """COLMAP ``image_registrator``: localize & add new unregistered images into an existing model."""
    cfg = config or SfMConfig()
    all_cams = dict(cameras)
    all_cams.update(existing_rec.cameras)
    mapper = IncrementalSfMMapper(all_cams, image_metas, features, two_view_geoms, config=cfg)

    # Seed mapper state from existing reconstruction with strict image<->point3D bijection
    valid_seeded_imgs: set[int] = set()
    for iid, img in existing_rec.images.items():
        mapper.poses[iid] = (img.R(), img.tvec.copy())
        if iid in mapper.kp_to_pt3d and img.point3D_ids.shape[0] == mapper.kp_to_pt3d[iid].shape[0]:
            mapper.kp_to_pt3d[iid][:] = -1
            valid_seeded_imgs.add(iid)
    max_pid = 0
    for pid, pt in existing_rec.points3D.items():
        if not np.all(np.isfinite(pt.xyz)):
            continue
        clean_track: Dict[int, int] = {}
        for iid_raw, kidx_raw in zip(pt.image_ids, pt.point2D_idxs):
            iid = int(iid_raw)
            kidx = int(kidx_raw)
            if (
                iid in valid_seeded_imgs
                and 0 <= kidx < mapper.kp_to_pt3d[iid].shape[0]
                and mapper.kp_to_pt3d[iid][kidx] == -1
            ):
                clean_track[iid] = kidx
        if len(clean_track) < 2:
            continue
        mapper.pts3d_xyz[pid] = pt.xyz.copy()
        mapper.pts3d_tracks[pid] = clean_track
        for iid, kidx in clean_track.items():
            mapper.kp_to_pt3d[iid][kidx] = pid
        max_pid = max(max_pid, pid)
    mapper._next_pt_id = max_pid + 1
    mapper._sync_track_lens_from_dicts()
    mapper._rebuild_visibility_index()

    fixed_existing = set(existing_rec.images.keys())
    step = 0
    while len(mapper.poses) < len(image_metas):
        cands = mapper._find_next_images()
        if not cands:
            break
        any_reg = False
        for cand_id, _sc in cands:
            step += 1
            if mapper.register_next_image(cand_id, step_idx=step):
                if triangulate_new:
                    mapper.triangulate_image(cand_id)
                any_reg = True
                break
        if not any_reg:
            break

    if refine_ba and len(mapper.poses) > len(fixed_existing):
        new_imgs = sorted(set(mapper.poses.keys()) - fixed_existing)
        mapper._run_ba_subset(new_imgs, fixed_ids=fixed_existing, ba_cfg=cfg.local_ba)
        mapper._filter_observations()
    return mapper.build_reconstruction()

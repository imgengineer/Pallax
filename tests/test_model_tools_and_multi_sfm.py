"""Tests for multi-model SfM, point_triangulator, image_registrator, and all COLMAP model_* tools."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import SfMConfig, TwoViewConfig
from pallax.features import ImageFeatures
from pallax.geometry import rodrigues_to_rotmat, se3_transform
from pallax.io.colmap import Reconstruction, RegisteredImage, read_reconstruction, rotmat_to_qvec_np, write_reconstruction
from pallax.io.model_tools import (
    align_model_orientation,
    align_model_sim3_ransac,
    analyze_reconstruction,
    apply_sim3_to_reconstruction,
    compare_reconstructions,
    convert_reconstruction,
    crop_reconstruction,
    merge_reconstructions,
)
from pallax.solvers.sfm import (
    ImageMeta,
    reconstruct_multiple_models,
    register_images_into_model,
    triangulate_points_from_poses,
)
from pallax.geometry.two_view import estimate_two_view_geometry

jax.config.update("jax_enable_x64", True)


def _build_scene(num_imgs: int = 8, num_pts: int = 200, seed: int = 42, id_offset: int = 0):
    rng = np.random.default_rng(seed)
    cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([760.0, 400.0, 300.0]))
    u = jnp.array(cam.to_unified())
    Rs, ts, Cs = [], [], []
    for i in range(num_imgs):
        ang = -0.55 + 1.1 * (i / max(num_imgs - 1, 1))
        C = np.array([5.5 * np.sin(ang), 0.25 * np.sin(2 * ang), -5.5 * np.cos(ang)])
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs.append(R)
        ts.append(-R @ C)
        Cs.append(C)
    pts = rng.uniform([-1.8, -1.2, -1.2], [1.8, 1.2, 1.2], size=(num_pts, 3))
    feats, metas, gt_idx = {}, {}, {}
    for i in range(num_imgs):
        iid = id_offset + i + 1
        proj = np.array(project_cam_points(se3_transform(jnp.array(Rs[i]), jnp.array(ts[i]), jnp.array(pts)), u), copy=True)
        vis = np.nonzero((proj[:, 0] > 10) & (proj[:, 0] < 790) & (proj[:, 1] > 10) & (proj[:, 1] < 590))[0]
        kpts = np.column_stack([proj[vis], np.ones(vis.shape[0]) * 2.0, np.zeros(vis.shape[0])]).astype(np.float32)
        feats[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
        metas[iid] = ImageMeta(iid, f"s{id_offset}_{i + 1:02d}.jpg", 1)
        gt_idx[iid] = {int(p): k for k, p in enumerate(vis)}
    tvgs = {}
    iids = sorted(feats.keys())
    for a in range(len(iids)):
        for b in range(a + 1, len(iids)):
            i, j = iids[a], iids[b]
            shared = sorted(set(gt_idx[i]) & set(gt_idx[j]))
            if len(shared) < 25:
                continue
            m = np.array([[gt_idx[i][p], gt_idx[j][p]] for p in shared], dtype=np.int32)
            tvg = estimate_two_view_geometry(
                feats[i].keypoints, feats[j].keypoints, m, cam, cam,
                config=TwoViewConfig(num_ransac_iters=512), seed_offset=i * 17 + j
            )
            if tvg is not None:
                tvgs[(i, j)] = tvg
    return cam, Rs, ts, Cs, pts, feats, metas, tvgs


def test_point_triangulator_image_registrator_and_model_tools():
    cam, Rs, ts, Cs, _pts, feats, metas, tvgs = _build_scene(num_imgs=8, num_pts=180, seed=5)

    # 1. point_triangulator from known poses of images 1..5
    known_rec = Reconstruction(cameras={1: cam})
    for i in range(5):
        iid = i + 1
        known_rec.images[iid] = RegisteredImage(
            iid, metas[iid].name, 1, rotmat_to_qvec_np(Rs[i]), ts[i].copy(),
            feats[iid].keypoints[:, :2].astype(np.float64),
            np.full(feats[iid].keypoints.shape[0], -1, dtype=np.int64),
        )
    tri_rec = triangulate_points_from_poses(known_rec, feats, tvgs, metas, refine_ba=True)
    assert len(tri_rec.points3D) >= 150
    assert tri_rec.mean_reprojection_error() < 0.05

    # 2. image_registrator localizes images 6..8 into tri_rec
    reg_rec = register_images_into_model(
        tri_rec, {1: cam}, metas, feats, tvgs, triangulate_new=True, refine_ba=True
    )
    assert len(reg_rec.images) == 8
    assert reg_rec.mean_reprojection_error() < 0.1

    # 3. model_aligner: warp model by arbitrary Sim(3), recover exact alignment from camera centers
    R_warp = np.asarray(rodrigues_to_rotmat(jnp.array([0.4, -0.6, 0.25])))
    t_warp = np.array([12.0, -7.5, 4.2])
    warped = apply_sim3_to_reconstruction(reg_rec, 2.75, R_warp, t_warp)
    ref_pos = {metas[i + 1].name: Cs[i] for i in range(8)}
    aligned, stats = align_model_sim3_ransac(warped, ref_pos, max_error=0.1)
    assert stats["num_inliers"] == 8 and stats["rmse_inliers"] < 1e-3

    # 4. model_comparer & model_analyzer
    comp = compare_reconstructions(warped, reg_rec)
    assert comp["ate_rmse"] < 1e-4 and comp["rot_err_max_deg"] < 1e-3
    ana = analyze_reconstruction(aligned)
    assert ana["num_registered_images"] == 8 and "bbox_min" in ana

    # 5. model_orientation_aligner
    oriented = align_model_orientation(warped)
    mean_y = np.mean([img.R()[1, :] for img in oriented.images.values()], axis=0)
    assert mean_y[1] > 0.95  # world +Y aligned with average camera down

    # 6. model_merger: merge overlapping sub-models (1..5) and (3..8) warped differently!
    rec_a = crop_reconstruction(reg_rec, np.array([-100, -100, -100]), np.array([100, 100, 100]))
    for drop_id in (6, 7, 8):
        rec_a.images.pop(drop_id)
    rec_b = apply_sim3_to_reconstruction(reg_rec, 0.45, R_warp, t_warp)
    for drop_id in (1, 2):
        rec_b.images.pop(drop_id)
    merged = merge_reconstructions(rec_a, rec_b, max_align_error=0.2)
    assert len(merged.images) == 8
    m_comp = compare_reconstructions(merged, reg_rec)
    assert m_comp["ate_rmse"] < 1e-3

    # 7. model_cropper & model_converter (BIN -> TXT -> PLY)
    cropped = crop_reconstruction(reg_rec, np.array([-3.0, -3.0, -10.0]), np.array([3.0, 3.0, 3.0]))
    assert len(cropped.images) > 0 and len(cropped.points3D) > 0
    with tempfile.TemporaryDirectory() as tmp:
        d_bin, d_txt, p_ply = Path(tmp) / "bin", Path(tmp) / "txt", Path(tmp) / "out.ply"
        write_reconstruction(reg_rec, d_bin, binary=True, text=False)
        convert_reconstruction(d_bin, d_txt, out_type="TXT")
        convert_reconstruction(d_txt, p_ply, out_type="PLY")
        assert (d_txt / "cameras.txt").exists() and p_ply.exists()
        assert len(read_reconstruction(d_txt, binary=False).images) == 8


def test_multi_model_incremental_sfm():
    # Two completely disconnected 4-view components -> should output 2 separate sub-models!
    cam1, _, _, _, _, f1, m1, t1 = _build_scene(num_imgs=4, num_pts=120, seed=10, id_offset=0)
    _c2, _, _, _, _, f2, m2, t2 = _build_scene(num_imgs=4, num_pts=120, seed=20, id_offset=10)
    feats = {**f1, **f2}
    metas = {**m1, **m2}
    tvgs = {**t1, **t2}
    models = reconstruct_multiple_models(
        {1: cam1}, metas, feats, tvgs, config=SfMConfig(camera_model="SIMPLE_PINHOLE"), min_model_size=3, verbose=True
    )
    assert len(models) == 2
    assert sorted(len(m.images) for m in models) == [4, 4]

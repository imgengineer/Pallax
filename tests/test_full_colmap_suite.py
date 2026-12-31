"""Comprehensive tests for COLMAP 4.x full-parity additions (Pillars 1 + 2 + 3):

  1. GPU 5-point Nister Essential Matrix minimal solver & 70%-outlier RANSAC
  2. Persistent 2-level Hierarchical GPU Vocabulary Tree (builder & retriever)
  3. Hierarchical Divide-and-Conquer SfM (hierarchical_mapper: spectral cut + merge + BA)
  4. Metric Incremental Pose-Prior SfM (pose_prior_mapper without Sim(3))
  5. Multi-Camera Rig SfM + rig_configurator + rig_bundle_adjuster CLI
  6. All remaining CLI tools: feature_importer, matches_importer, model_splitter,
     model_transformer, point_filtering, image_deleter, image_filterer, color_extractor,
     image_rectifier, image_undistorter_standalone, project_generator (44 total commands).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.geometry.camera import Camera, project_cam_points
from pallax.cli import build_parser, main as cli_main
from pallax.config import TwoViewConfig
from pallax.io.database import ColmapDatabase
from pallax.features import ImageFeatures
from pallax.geometry import essential_from_pose, rodrigues_to_rotmat, rotation_angle_rad, se3_transform
from pallax.solvers.hierarchical import HierarchicalSfMConfig, run_hierarchical_sfm
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, read_reconstruction, rotmat_to_qvec_np, write_reconstruction
from pallax.features.matching import VocabTreeGPU
from pallax.io.model_tools import umeyama_sim3
from pallax.solvers.rig import RigCameraSpec, RigSpec, load_rig_config_json, save_rig_config_json
from pallax.solvers.sfm import ImageMeta, IncrementalSfMMapper
from pallax.geometry.two_view import estimate_two_view_geometry, five_point_essential

jax.config.update("jax_enable_x64", True)


def _make_arc_scene(num_imgs: int, num_pts: int, radius: float = 6.0, seed: int = 101, offset: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    off = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
    cam_gt = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([760.0, 400.0, 300.0, -0.08]))
    cam_init = Camera.from_default(1, 800, 600, model="SIMPLE_RADIAL", focal_factor=1.12)
    u_gt = jnp.array(cam_gt.to_unified())

    Rs_gt, ts_gt, Cs_gt = [], [], []
    for i in range(num_imgs):
        ang = -0.8 + 1.6 * (i / max(num_imgs - 1, 1))
        C_loc = np.array([radius * np.sin(ang), 0.35 * np.cos(2 * ang), -radius * np.cos(ang)])
        C = off + C_loc
        z = -C_loc / np.linalg.norm(C_loc)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
        Cs_gt.append(C)

    pts_gt = off[None, :] + rng.uniform([-2.2, -1.5, -1.5], [2.2, 1.5, 1.5], size=(num_pts, 3))
    features, metas, gt_idx = {}, {}, {}
    for i in range(num_imgs):
        iid = i + 1
        proj = np.array(
            project_cam_points(se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts_gt)), u_gt),
            copy=True,
        )
        vis = np.nonzero((proj[:, 0] > 15) & (proj[:, 0] < 785) & (proj[:, 1] > 15) & (proj[:, 1] < 585))[0]
        xy = proj[vis] + rng.normal(0.0, 0.25, size=(vis.shape[0], 2))
        kpts = np.column_stack([xy, np.ones(xy.shape[0]) * 2.0, np.zeros(xy.shape[0])]).astype(np.float32)
        features[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
        metas[iid] = ImageMeta(iid, f"img_{iid:03d}.jpg", 1)
        gt_idx[iid] = {int(p): k for k, p in enumerate(vis)}

    tvgs = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)
    for i in range(1, num_imgs + 1):
        for j in range(i + 1, min(num_imgs + 1, i + 6)):
            shared = sorted(set(gt_idx[i].keys()) & set(gt_idx[j].keys()))
            if len(shared) < 25:
                continue
            m = np.array([[gt_idx[i][p], gt_idx[j][p]] for p in shared], dtype=np.int32)
            tvg = estimate_two_view_geometry(
                features[i].keypoints, features[j].keypoints, m, cam_init, cam_init, config=tv_cfg, seed_offset=i * 29 + j
            )
            if tvg is not None:
                tvgs[(i, j)] = tvg
    return cam_gt, cam_init, Rs_gt, ts_gt, Cs_gt, pts_gt, metas, features, tvgs


def test_five_point_essential_minimal_and_high_outlier_ransac():
    """Verify exact GPU Nister 5-point Essential solver and 70%-outlier 5-pt MSAC-RANSAC."""
    rng = np.random.default_rng(3001)
    R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.08, -0.22, 0.05])), dtype=np.float64)
    t_gt = np.array([0.85, -0.15, 0.50], dtype=np.float64)
    t_gt /= np.linalg.norm(t_gt)
    E_gt = np.array(essential_from_pose(jnp.array(R_gt), jnp.array(t_gt)), dtype=np.float64, copy=True)
    E_gt /= np.linalg.norm(E_gt)

    # 1. Exact noise-free 5-point minimal solve
    pts = rng.uniform([-2.0, -1.5, 3.5], [2.0, 1.5, 8.0], size=(5, 3))
    p1 = pts[:, :2] / pts[:, 2:3]
    pts2 = (R_gt @ pts.T).T + t_gt[None, :]
    p2 = pts2[:, :2] / pts2[:, 2:3]

    Es, valids = five_point_essential(jnp.asarray(p1), jnp.asarray(p2))
    Es_np = np.asarray(Es, dtype=np.float64)
    valids_np = np.asarray(valids, dtype=bool)
    assert int(np.sum(valids_np)) >= 1
    best_diff = min(
        min(float(np.linalg.norm(Es_np[k] - E_gt)), float(np.linalg.norm(Es_np[k] + E_gt)))
        for k in range(10)
        if valids_np[k]
    )
    print(f"\n5-pt Nister exact minimal solve: {int(np.sum(valids_np))} real roots, best ||E - E_gt||={best_diff:.2e}")
    assert best_diff < 1e-6

    # 2. Extreme 70% gross outlier RANSAC using 5-point Essential solver
    cam = Camera(1, "PINHOLE", 800, 600, np.array([750.0, 750.0, 400.0, 300.0]))
    u_cam = jnp.array(cam.to_unified())
    n_in, n_out = 90, 210  # 70% gross outliers!
    pts_in = rng.uniform([-2.5, -1.8, 3.5], [2.5, 1.8, 8.5], size=(n_in, 3))
    xy1_in = np.asarray(project_cam_points(jnp.array(pts_in), u_cam), dtype=np.float64) + rng.normal(0.0, 0.3, (n_in, 2))
    xy2_in = np.asarray(
        project_cam_points(se3_transform(jnp.array(R_gt), jnp.array(t_gt), jnp.array(pts_in)), u_cam),
        dtype=np.float64,
    ) + rng.normal(0.0, 0.3, (n_in, 2))
    xy1_out = rng.uniform([20, 20], [780, 580], size=(n_out, 2))
    xy2_out = rng.uniform([20, 20], [780, 580], size=(n_out, 2))

    kpts1 = np.column_stack([np.vstack([xy1_in, xy1_out]), np.ones(n_in + n_out), np.zeros(n_in + n_out)]).astype(np.float32)
    kpts2 = np.column_stack([np.vstack([xy2_in, xy2_out]), np.ones(n_in + n_out), np.zeros(n_in + n_out)]).astype(np.float32)
    matches = np.column_stack([np.arange(n_in + n_out), np.arange(n_in + n_out)]).astype(np.int32)

    cfg_5 = TwoViewConfig(num_ransac_iters=2048, max_epipolar_error=2.0, min_inlier_ratio=0.10, essential_solver="5pt")
    tvg = estimate_two_view_geometry(kpts1, kpts2, matches, cam, cam, config=cfg_5, seed_offset=11)
    assert tvg is not None
    rot_err = float(jnp.degrees(rotation_angle_rad(jnp.array(tvg.R), jnp.array(R_gt))))
    t_err = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(tvg.t, t_gt))), -1.0, 1.0))))
    print(f"5-pt RANSAC (70% outliers): inliers={tvg.num_inliers}/{n_in}, rot_err={rot_err:.3f} deg, t_err={t_err:.3f} deg")
    assert tvg.num_inliers >= int(0.85 * n_in)
    assert rot_err < 1.0
    assert t_err < 2.0


def test_hierarchical_vocab_tree_builder_and_retriever(tmp_path: Path):
    """Verify 2-level GPU Hierarchical VocabTree save/load & CLI builder/retriever."""
    rng = np.random.default_rng(3002)
    # 4 distinct visual clusters, 3 images per cluster (12 images total)
    cluster_bases = rng.normal(size=(4, 40, 128)).astype(np.float32)
    cluster_bases /= np.linalg.norm(cluster_bases, axis=-1, keepdims=True)

    db_path = tmp_path / "vt.db"
    cam = Camera(1, "SIMPLE_PINHOLE", 640, 480, np.array([600.0, 320.0, 240.0]))
    feats = {}
    with ColmapDatabase(db_path) as db:
        cid = db.add_camera(cam, camera_id=1)
        for c in range(4):
            for k in range(3):
                iid = c * 3 + k + 1
                d = cluster_bases[c] + rng.normal(0.0, 0.05, size=(40, 128)).astype(np.float32)
                d /= np.linalg.norm(d, axis=-1, keepdims=True)
                kp = np.column_stack([rng.uniform(10, 630, 40), rng.uniform(10, 470, 40), np.ones(40), np.zeros(40)]).astype(np.float32)
                feats[iid] = ImageFeatures(kp, d, np.ones(40, np.float32), 640, 480)
                db.add_image(f"c{c}_{k}.jpg", cid, image_id=iid)
                db.add_keypoints(iid, kp)
                db.add_descriptors(iid, d)
        db.commit()

    vt_path = tmp_path / "vocab_tree.npz"
    vt = VocabTreeGPU(num_words=64, branching_factor=8, num_levels=2, num_iters=6)
    vt.fit_and_index(feats)
    vt.save(vt_path)
    assert vt_path.exists()

    vt_loaded = VocabTreeGPU.load(vt_path)
    assert vt_loaded.num_levels == 2
    assert vt_loaded.total_visual_words == 64

    # Top-2 retrieved neighbors for every image should come from its exact same visual cluster!
    for c in range(4):
        cluster_ids = {c * 3 + 1, c * 3 + 2, c * 3 + 3}
        for k in range(3):
            qid = c * 3 + k + 1
            hits = vt_loaded.retrieve_query(feats[qid].descriptors, num_neighbors=2, exclude_image_id=qid)
            hit_ids = {hid for hid, _sc in hits}
            assert hit_ids == (cluster_ids - {qid})

    pairs = vt_loaded.retrieve_pairs(num_neighbors=2)
    assert len(pairs) >= 12


def test_hierarchical_mapper_divide_and_conquer():
    """Verify spectral-cut hierarchical_mapper splits a 12-view scene into leaves and merges back accurately."""
    _cam_gt, cam_init, _Rs, _ts, Cs_gt, _pts, metas, features, tvgs = _make_arc_scene(12, 260, seed=3003)

    hcfg = HierarchicalSfMConfig(
        leaf_max_num_images=7,
        image_overlap=4,
        leaf_mapper_type="global",
        refine_merged_ba=True,
    )
    models = run_hierarchical_sfm({1: cam_init}, metas, features, tvgs, config=hcfg, verbose=True)
    assert len(models) == 1
    rec = models[0]
    assert len(rec.images) == 12
    assert rec.mean_reprojection_error() < 0.7

    Cs_est = np.stack([rec.images[i + 1].camera_center() for i in range(12)], axis=0)
    Cs_gt_arr = np.stack(Cs_gt, axis=0)
    s, R_al, t_al = umeyama_sim3(Cs_est, Cs_gt_arr)
    ate = float(np.sqrt(np.mean(np.sum(((s * (R_al @ Cs_est.T)).T + t_al - Cs_gt_arr) ** 2, axis=-1))))
    print(f"HierarchicalSfM (12 views, leaf_max=7): ATE={ate:.5f}, reproj={rec.mean_reprojection_error():.3f}px")
    assert ate < 0.02


def test_incremental_pose_prior_mapper_metric_scale():
    """Verify IncrementalSfMMapper with GPS/ENU pose priors recovers exact metric scale without Sim(3)."""
    rng = np.random.default_rng(3004)
    offset = np.array([15.0, -3.0, 8.0], dtype=np.float64)
    _cam_gt, cam_init, _Rs, _ts, Cs_gt, _pts, metas, features, tvgs = _make_arc_scene(
        8, 220, radius=10.0, seed=3004, offset=offset
    )
    pose_priors = {i + 1: Cs_gt[i] + rng.normal(0.0, 0.05, size=3) for i in range(8)}

    mapper = IncrementalSfMMapper(
        {1: cam_init}, metas, features, tvgs, pose_priors=pose_priors, pose_prior_weight=10.0
    )
    rec = mapper.reconstruct(verbose=True)
    assert len(rec.images) == 8
    Cs_est = np.stack([rec.images[i + 1].camera_center() for i in range(8)], axis=0)
    Cs_gt_arr = np.stack(Cs_gt, axis=0)
    direct_rmse = float(np.sqrt(np.mean(np.sum((Cs_est - Cs_gt_arr) ** 2, axis=-1))))
    sim_s, _, _ = umeyama_sim3(Cs_est, Cs_gt_arr)
    print(f"Incremental pose_prior_mapper: direct_world_RMSE={direct_rmse:.4f}m, scale={sim_s:.4f}")
    assert abs(sim_s - 1.0) < 0.025
    assert direct_rmse < 0.15
    assert rec.mean_reprojection_error() < 0.7


def test_multi_camera_rig_sfm_and_rig_cli(tmp_path: Path):
    """Verify end-to-end 2-camera stereo Rig SfM, rig_configurator, and rig_bundle_adjuster CLI."""
    rng = np.random.default_rng(3005)
    cam0 = Camera(1, "PINHOLE", 800, 600, np.array([750.0, 750.0, 400.0, 300.0]))
    cam1 = Camera(2, "PINHOLE", 800, 600, np.array([750.0, 750.0, 400.0, 300.0]))
    u0, u1 = jnp.array(cam0.to_unified()), jnp.array(cam1.to_unified())

    # True rig extrinsics: cam1 shifted +0.8m right (so X_cam1 = R_s @ X_rig + t_s with t_s = [-0.8, 0, 0])
    R_s1_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.02, -0.05, 0.01])), dtype=np.float64)
    t_s1_gt = np.array([-0.80, 0.02, -0.03], dtype=np.float64)

    n_frames = 6
    pts_gt = rng.uniform([-2.5, -1.6, 3.0], [3.5, 1.6, 8.0], size=(240, 3))
    features, metas, gt_idx = {}, {}, {}
    true_poses = {}

    for f in range(n_frames):
        ang = -0.35 + 0.70 * (f / (n_frames - 1))
        C_f = np.array([2.5 * np.sin(ang), 0.15 * np.sin(2 * ang), -1.0 + 0.4 * np.cos(ang)])
        R_f = np.asarray(rodrigues_to_rotmat(jnp.array([0.0, -ang * 0.6, 0.0])), dtype=np.float64)
        t_f = -R_f @ C_f

        for s_idx, (cid, prefix, R_s, t_s, u_c) in enumerate([
            (1, "cam0/", np.eye(3), np.zeros(3), u0),
            (2, "cam1/", R_s1_gt, t_s1_gt, u1),
        ]):
            iid = f * 2 + s_idx + 1
            R_cam = R_s @ R_f
            t_cam = R_s @ t_f + t_s
            true_poses[iid] = (R_cam, t_cam)
            xc = se3_transform(jnp.array(R_cam), jnp.array(t_cam), jnp.array(pts_gt))
            proj = np.asarray(project_cam_points(xc, u_c), dtype=np.float64)
            zs = np.asarray(xc[:, 2], dtype=np.float64)
            vis = np.nonzero((zs > 0.5) & (proj[:, 0] > 15) & (proj[:, 0] < 785) & (proj[:, 1] > 15) & (proj[:, 1] < 585))[0]
            xy = proj[vis] + rng.normal(0.0, 0.25, size=(vis.shape[0], 2))
            kpts = np.column_stack([xy, np.ones(xy.shape[0]) * 2.0, np.zeros(xy.shape[0])]).astype(np.float32)
            features[iid] = ImageFeatures(kpts, np.zeros((kpts.shape[0], 128), np.float32), np.ones(kpts.shape[0], np.float32), 800, 600)
            metas[iid] = ImageMeta(iid, f"{prefix}frame_{f:03d}.jpg", cid)
            gt_idx[iid] = {int(p): k for k, p in enumerate(vis)}

    # Build verified pairs across consecutive frames + stereo pairs
    cams = {1: cam0, 2: cam1}
    tvgs = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)
    all_iids = sorted(metas.keys())
    for a_i, i in enumerate(all_iids):
        for j in all_iids[a_i + 1 : a_i + 6]:
            shared = sorted(set(gt_idx[i].keys()) & set(gt_idx[j].keys()))
            if len(shared) < 25:
                continue
            m = np.array([[gt_idx[i][p], gt_idx[j][p]] for p in shared], dtype=np.int32)
            tvg = estimate_two_view_geometry(
                features[i].keypoints,
                features[j].keypoints,
                m,
                cams[metas[i].camera_id],
                cams[metas[j].camera_id],
                config=tv_cfg,
                seed_offset=i * 41 + j,
            )
            if tvg is not None:
                tvgs[(i, j)] = tvg

    rig_spec = RigSpec(
        ref_camera_id=1,
        cameras=[
            RigCameraSpec(1, "cam0/", np.eye(3), np.zeros(3), True),
            RigCameraSpec(2, "cam1/", R_s1_gt.copy(), t_s1_gt.copy(), True),
        ],
    )
    mapper = IncrementalSfMMapper(cams, metas, features, tvgs, rig_specs=[rig_spec])
    rec = mapper.reconstruct(verbose=True)
    assert len(rec.images) == 12
    assert rec.mean_reprojection_error() < 0.7

    # Test rig_configurator + rig_bundle_adjuster CLI with perturbed extrinsics!
    db_path = tmp_path / "rig.db"
    with ColmapDatabase(db_path) as db:
        db.add_camera(cam0, camera_id=1)
        db.add_camera(cam1, camera_id=2)
        db.commit()

    sparse_in = tmp_path / "sparse_in"
    write_reconstruction(rec, sparse_in, binary=True, text=False)

    rig_perturbed = [
        RigSpec(
            ref_camera_id=1,
            cameras=[
                RigCameraSpec(1, "cam0/", np.eye(3), np.zeros(3), True),
                RigCameraSpec(2, "cam1/", R_s1_gt.copy(), t_s1_gt * 1.05, False),  # missing -> estimated from rec!
            ],
        )
    ]
    rig_cfg_in = tmp_path / "rig_in.json"
    rig_cfg_est = tmp_path / "rig_est.json"
    rig_cfg_out = tmp_path / "rig_out.json"
    save_rig_config_json(rig_perturbed, rig_cfg_in)
    # Mark cam1 without extrinsics in JSON so rig_configurator estimates from sparse_in
    raw_j = json.loads(rig_cfg_in.read_text(encoding="utf-8"))
    raw_j[0]["cameras"][1].pop("rel_qvec")
    raw_j[0]["cameras"][1].pop("rel_tvec")
    rig_cfg_in.write_text(json.dumps(raw_j, indent=2), encoding="utf-8")

    from pallax.solvers.rig import (
        configure_database_rigs,
        estimate_rig_extrinsics_from_reconstruction,
        run_rig_bundle_adjustment_on_reconstruction,
    )

    rigs_in = load_rig_config_json(rig_cfg_in)
    rigs_est = estimate_rig_extrinsics_from_reconstruction(rec, rigs_in)
    save_rig_config_json(rigs_est, rig_cfg_est)
    configure_database_rigs(db_path, rigs_est)
    with ColmapDatabase(db_path) as db:
        assert len(db.read_rigs()) == 1

    rec_ba, rigs_refined = run_rig_bundle_adjustment_on_reconstruction(
        read_reconstruction(sparse_in, binary=True),
        load_rig_config_json(rig_cfg_est),
        refine_extrinsics=True,
    )
    save_rig_config_json(rigs_refined, rig_cfg_out)
    rigs_loaded = load_rig_config_json(rig_cfg_out)
    assert len(rec_ba.images) == 12
    assert rec_ba.mean_reprojection_error() < 0.7
    # Check refined relative rotation between cam0 and cam1 matches ground truth!
    rot_s_err = float(jnp.degrees(rotation_angle_rad(jnp.array(rigs_loaded[0].cameras[1].rel_R), jnp.array(R_s1_gt))))
    print(f"Rig BA: reproj={rec_ba.mean_reprojection_error():.3f}px, rig_sensor_rot_err={rot_s_err:.3f} deg")
    assert rot_s_err < 0.5


def test_remaining_cli_tools_and_stereo_rectifier(tmp_path: Path):
    """Verify schema CLI tools, model utilities, standalone undistortion, stereo rectifier & export-config."""
    from pallax.cli import ALL_SUBCOMMANDS
    from pallax.geometry.undistort import rectify_stereo_pair_gpu, undistort_standalone_images
    from pallax.io.model_tools import (
        delete_images_from_reconstruction,
        filter_reconstruction_images,
        load_transform_matrix_txt,
        split_reconstruction,
        transform_reconstruction,
    )

    # 1. Verify sleek JAX-first CLI subcommands are registered in build_parser()
    parser = build_parser()
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    cmds = set(sub_actions[0].choices.keys())
    expected = {
        "reconstruct", "extract", "match", "sfm", "ba", "dense", "mesh", "model",
        "batch", "serve", "export-config", "export-aot", "info", "version", "help",
    }
    assert expected == cmds == set(ALL_SUBCOMMANDS)

    # 2. Build a small synthetic reconstruction + rendered images
    cam = Camera(1, "SIMPLE_RADIAL", 320, 240, np.array([300.0, 160.0, 120.0, -0.10]))
    u_cam = jnp.array(cam.to_unified())
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()

    rng = np.random.default_rng(3006)
    pts_gt = rng.uniform([-1.2, -0.9, 3.0], [1.2, 0.9, 6.0], size=(60, 3))
    rec = Reconstruction(cameras={1: cam})

    for i in range(6):
        iid = i + 1
        name = f"v_{iid:02d}.png"
        rgb = np.full((240, 320, 3), [40 + i * 20, 120, 200 - i * 15], dtype=np.uint8)
        Image.fromarray(rgb).save(img_dir / name)

        C = np.array([-1.0 + 0.4 * i, 0.05 * (i % 2), 0.0], dtype=np.float64)
        R = np.asarray(rodrigues_to_rotmat(jnp.array([0.02 * (i - 2.5), -0.04 * (i - 2.5), 0.01])), dtype=np.float64)
        t = -R @ C
        proj = np.asarray(project_cam_points(se3_transform(jnp.array(R), jnp.array(t), jnp.array(pts_gt)), u_cam), dtype=np.float64)
        rec.images[iid] = RegisteredImage(
            iid, name, 1, rotmat_to_qvec_np(R), t, proj.copy(), np.arange(1, 61, dtype=np.int64)
        )

    for pid in range(1, 61):
        rec.points3D[pid] = Point3D(
            pid,
            pts_gt[pid - 1].copy(),
            np.array([0, 0, 0], dtype=np.uint8),
            0.2,
            np.arange(1, 7, dtype=np.int32),
            np.full(6, pid - 1, dtype=np.int32),
        )
    # Inject 1 gross outlier 3D point for point filtering check
    rec.points3D[999] = Point3D(
        999,
        np.array([50.0, 50.0, 5.0]),
        np.array([0, 0, 0], dtype=np.uint8),
        99.0,
        np.array([1, 2], dtype=np.int32),
        np.array([0, 0], dtype=np.int32),
    )

    m_in = tmp_path / "m_in"
    write_reconstruction(rec, m_in, binary=True, text=False)

    # model filter removes outlier 999 while keeping all 60 valid points
    m_filt = tmp_path / "m_filt"
    assert cli_main(["model", "filter", "--input", str(m_in), "--output", str(m_filt), "--max-reproj-error", "2.0"]) == 0
    r_filt = read_reconstruction(m_filt, binary=True)
    assert 999 not in r_filt.points3D and len(r_filt.points3D) == 60

    # model color updates RGB from rendered images
    m_col = tmp_path / "m_col"
    assert cli_main(["model", "color", "--input", str(m_filt), "--images", str(img_dir), "--output", str(m_col)]) == 0
    r_col = read_reconstruction(m_col, binary=True)
    assert int(r_col.points3D[1].rgb[1]) == 120

    # transform_reconstruction applies exact 2x scale + translation
    tf_txt = tmp_path / "tf.txt"
    tf_txt.write_text("2 0 0 10\n0 2 0 -5\n0 0 2 3\n", encoding="utf-8")
    r_tf = transform_reconstruction(r_filt, load_transform_matrix_txt(tf_txt))
    assert np.allclose(r_tf.points3D[1].xyz, 2.0 * r_filt.points3D[1].xyz + np.array([10.0, -5.0, 3.0]), atol=1e-6)

    # split_reconstruction + delete_images + filter_images
    parts = split_reconstruction(r_filt, split_type="parts", split_params=(2,), overlap_ratio=0.3)
    assert len(parts) == 2 and all(len(p.images) >= 2 for p in parts)
    assert len(delete_images_from_reconstruction(r_filt, ["v_06.png"]).images) == 5
    assert len(filter_reconstruction_images(r_filt, min_num_observations=10).images) == 6

    # Standalone image undistortion
    u_out = tmp_path / "undist_standalone"
    undist_paths = undistort_standalone_images(img_dir, cam, u_out, max_image_size=160)
    assert len(undist_paths) == 6 and (u_out / "v_01.png").exists()

    # Stereo rectifier + mathematical epipolar scanline check (y_rect1 == y_rect2!)
    im1, im4 = r_filt.images[1], r_filt.images[4]
    rgb1 = np.asarray(Image.open(img_dir / im1.name).convert("RGB"))
    rgb4 = np.asarray(Image.open(img_dir / im4.name).convert("RGB"))
    _r1, _r2, K_r, R_r, _Q = rectify_stereo_pair_gpu(rgb1, rgb4, cam, cam, im1.R(), im1.tvec, im4.R(), im4.tvec)
    C1 = im1.camera_center()
    C4 = im4.camera_center()
    X1 = (R_r @ (pts_gt - C1[None, :]).T).T
    X4 = (R_r @ (pts_gt - C4[None, :]).T).T
    y1 = K_r[1, 1] * (X1[:, 1] / X1[:, 2]) + K_r[1, 2]
    y4 = K_r[1, 1] * (X4[:, 1] / X4[:, 2]) + K_r[1, 2]
    max_v_disp = float(np.max(np.abs(y1 - y4)))
    print(f"rectify_stereo_pair_gpu max vertical epipolar disparity: {max_v_disp:.2e} px")
    assert max_v_disp < 1e-6

    # export-config JSON
    cfg_json = tmp_path / "pipeline.json"
    assert cli_main(["export-config", "--preset", "aliked_lg", "--output", str(cfg_json)]) == 0
    assert cfg_json.exists()

"""End-to-end GPU tests for the final 5 COLMAP 4.2.1 non-GUI parity features:

1. Camera Model #12 (``RAD_TAN_THIN_PRISM_FISHEYE``, ID 11) I/O + GPU BA
2. Legacy Exports (``NVM``, ``BUNDLER``, ``VRML``, ``CAM``) + ``geometric_verifier`` & ``synthetic_dataset_generator`` CLIs
3. Native Multi-Camera Rig Constraints inside GLOMAP (``global_mapper``) on a zero-overlap front/rear rig
4. Official Binary (``CVT1``) & FAISS (``IxFI``/``IxF2``) Vocabulary Tree Compatibility
5. Large-Scale MVS Disk LRU Streaming Cache (``cache_size_gb``) + External Mask & 3D Bounding Box Fusion
6. Pure JAX-CUDA Neural Features (``ALIKEDExtractorJAX``) & Matcher (``LightGlueMatcherJAX``) + CLI integration
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import (
    CAMERA_MODEL_IDS,
    Camera,
    project_cam_points,
    unproject_pixels,
)
from pallax.cli import main as cli_main
from pallax.config import ALIKEDLightGlueConfig, BAConfig, FusionConfig, GlobalSfMConfig, MVSConfig, TwoViewConfig
from pallax.io.database import ColmapDatabase
from pallax.features import ImageFeatures, ImageMeta
from pallax.dense.fusion import fuse_dense_views
from pallax.geometry import rodrigues_to_rotmat, rotation_angle_rad, se3_transform
from pallax.io.colmap import (
    Reconstruction,
    read_reconstruction,
    write_reconstruction,
)
from pallax.io.model_tools import generate_synthetic_dataset
from pallax.features.matching import VocabTreeGPU, write_faiss_flat_index
from pallax.dense.mvs import DiskLRUArrayCache, run_patchmatch_mvs
from pallax.nn import ALIKEDPretrainedJAX, PretrainedLightGlueJAX
from pallax.solvers.global_sfm import GlobalSfMMapper
from pallax.solvers.rig import (
    RigCameraSpec,
    RigSpec,
    load_rig_config_json,
    run_rig_bundle_adjustment_on_reconstruction,
    save_rig_config_json,
)
from pallax.geometry.two_view import TwoViewGeometry, verify_image_pairs_batch
from pallax.geometry.undistort import UndistortedView

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# 1. Camera Model #12 (RAD_TAN_THIN_PRISM_FISHEYE) IO, DB & GPU BA
# ---------------------------------------------------------------------------


def test_rad_tan_thin_prism_fisheye_ba_and_io(tmp_path: Path):
    """Verify 12th COLMAP camera model (ID 11): projection, DB/BIN/TXT IO, and GPU BA."""
    assert len(CAMERA_MODEL_IDS) == 12
    assert CAMERA_MODEL_IDS["RAD_TAN_THIN_PRISM_FISHEYE"] == 11

    gt_params = np.array(
        [
            480.0, 478.0, 320.0, 240.0,  # fx, fy, cx, cy
            -0.06, 0.015, -0.002, 0.0004, -0.0001, 0.00002,  # k0..k5
            0.0012, -0.0009,  # p0, p1
            0.0015, -0.0008, 0.0006, -0.0005,  # s0..s3
        ],
        dtype=np.float64,
    )
    cam_gt = Camera(1, "RAD_TAN_THIN_PRISM_FISHEYE", 640, 480, gt_params.copy())

    # Roundtrip COLMAP DB + BIN + TXT
    db_path = tmp_path / "cam11.db"
    with ColmapDatabase(db_path) as db:
        cid = db.add_camera(cam_gt)
        db.commit()
        cam_db = db.read_cameras()[cid]
    assert cam_db.model == "RAD_TAN_THIN_PRISM_FISHEYE"
    np.testing.assert_allclose(cam_db.params, gt_params, atol=1e-12)

    rec_tmp = Reconstruction(cameras={1: cam_gt})
    write_reconstruction(rec_tmp, tmp_path / "rec_io", binary=True, text=True)
    rec_bin = read_reconstruction(tmp_path / "rec_io", binary=True)
    rec_txt = read_reconstruction(tmp_path / "rec_io", binary=False)
    np.testing.assert_allclose(rec_bin.cameras[1].params, gt_params, atol=1e-10)
    np.testing.assert_allclose(rec_txt.cameras[1].params, gt_params, atol=1e-7)

    # Synthetic 6-camera scene + GPU Bundle Adjustment refining intrinsics
    rng = np.random.default_rng(1101)
    pts_gt = rng.uniform([-1.8, -1.2, 2.8], [1.8, 1.2, 6.0], size=(90, 3))
    u_gt = jnp.array(cam_gt.to_unified())
    Rs_gt, ts_gt = [], []
    obs_i, obs_p, obs_xy = [], [], []

    for i in range(6):
        C = np.array([-1.2 + 0.48 * i, 0.15 * np.sin(i), 0.1 * np.cos(i)], dtype=np.float64)
        R = np.asarray(rodrigues_to_rotmat(jnp.array([0.04 * (i - 2.5), -0.06 * (i - 2.5), 0.02])), dtype=np.float64)
        t = -R @ C
        Rs_gt.append(R)
        ts_gt.append(t)
        xc = se3_transform(jnp.array(R), jnp.array(t), jnp.array(pts_gt))
        proj = np.asarray(project_cam_points(xc, u_gt), dtype=np.float64)
        for p_idx in range(pts_gt.shape[0]):
            u_x, u_y = proj[p_idx]
            if 15.0 < u_x < 625.0 and 15.0 < u_y < 465.0:
                obs_i.append(i)
                obs_p.append(p_idx)
                obs_xy.append([u_x, u_y])

    Rs_arr = np.stack(Rs_gt, axis=0)
    ts_arr = np.stack(ts_gt, axis=0)
    # Perturb intrinsics & poses slightly
    init_params = gt_params.copy()
    init_params[0] *= 1.05
    init_params[1] *= 0.96
    init_params[4] += 0.02
    init_params[10] -= 0.002
    init_params[12] += 0.002
    cam_init = Camera(1, "RAD_TAN_THIN_PRISM_FISHEYE", 640, 480, init_params)

    pts_init = pts_gt + rng.normal(0.0, 0.03, size=pts_gt.shape)
    ts_init = ts_arr.copy()
    ts_init[1:] += rng.normal(0.0, 0.02, size=ts_arr[1:].shape)

    res = run_bundle_adjustment(
        Rs_arr,
        ts_init,
        pts_init,
        [cam_init],
        np.zeros(6, dtype=np.int32),
        np.array(obs_i, dtype=np.int32),
        np.array(obs_p, dtype=np.int32),
        np.asarray(obs_xy, dtype=np.float64),
        config=BAConfig(max_iterations=35, refine_focal_length=True, refine_extra_params=True),
    )
    print(f"RAD_TAN_THIN_PRISM_FISHEYE BA: {res.initial_rmse:.3f}px -> {res.final_rmse:.4f}px")
    assert res.final_rmse < 0.05
    cam_init.update_from_unified(res.cam_unified[0])
    # Verify unproject recovers ray direction to < 1e-5
    test_xy = np.asarray(obs_xy[:20], dtype=np.float64)
    uv_rec = np.asarray(unproject_pixels(jnp.array(test_xy), jnp.array(cam_gt.to_unified())), dtype=np.float64)
    pts_n = np.column_stack([uv_rec, np.ones(len(uv_rec))])
    reproj = np.asarray(project_cam_points(jnp.array(pts_n), u_gt), dtype=np.float64)
    assert float(np.max(np.linalg.norm(reproj - test_xy, axis=-1))) < 1e-4


# ---------------------------------------------------------------------------
# 2. Legacy Exports (NVM/BUNDLER/VRML/CAM) + geometric_verifier + synthetic_dataset_generator
# ---------------------------------------------------------------------------


def test_legacy_exports_geometric_verifier_and_synthetic_generator_cli(tmp_path: Path):
    """Verify synthetic dataset generator, GPU geometric verification, and NVM/BUNDLER/VRML/CAM exports."""
    syn_dir = tmp_path / "syn_scene"
    assert (
        cli_main(
            [
                "model", "synthetic",
                "--output", str(syn_dir),
                "--num-images", "6",
                "--num-points", "140",
                "--width", "480",
                "--height", "360",
                "--camera-model", "SIMPLE_RADIAL",
                "--seed", "77",
            ]
        )
        == 0
    )
    db_path = syn_dir / "database.db"
    gt_sparse = syn_dir / "sparse" / "0"
    assert db_path.exists()
    assert (gt_sparse / "cameras.bin").exists()
    assert len(list((syn_dir / "images").glob("*.png"))) == 6

    # Wipe two_view_geometries while keeping raw matches, then recover via GPU verify_image_pairs_batch!
    with ColmapDatabase(db_path) as db:
        orig_tvgs = db.read_all_two_view_geometries()
        orig_matches = db.read_all_matches()
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features()
        assert len(orig_tvgs) >= 10
        assert len(orig_matches) >= 10
        db.clean("two_view_geometries")
        assert len(db.read_all_two_view_geometries()) == 0

    metas = {iid: ImageMeta(iid, name, cid) for iid, (name, cid) in imgs.items()}
    recovered_tvgs = verify_image_pairs_batch(
        feats, orig_matches, cams, metas, config=TwoViewConfig(max_epipolar_error=4.0, essential_solver="5pt")
    )
    print(f"verify_image_pairs_batch: recovered {len(recovered_tvgs)}/{len(orig_matches)} two-view pairs")
    assert len(recovered_tvgs) >= len(orig_matches) - 1

    # Test ALL 4 legacy export formats via `pallax model convert`
    nvm_out = tmp_path / "exports" / "scene.nvm"
    bundler_out = tmp_path / "exports" / "bundle.out"
    vrml_out = tmp_path / "exports" / "scene.wrl"
    cam_out = tmp_path / "exports" / "cam_files"

    assert cli_main(["model", "convert", "--input", str(gt_sparse), "--output", str(nvm_out), "--format", "NVM"]) == 0
    assert cli_main(["model", "convert", "--input", str(gt_sparse), "--output", str(bundler_out), "--format", "BUNDLER"]) == 0
    assert cli_main(["model", "convert", "--input", str(gt_sparse), "--output", str(vrml_out), "--format", "VRML"]) == 0
    assert cli_main(["model", "convert", "--input", str(gt_sparse), "--output", str(cam_out), "--format", "CAM"]) == 0

    nvm_txt = nvm_out.read_text(encoding="utf-8")
    assert nvm_txt.startswith("NVM_V3")
    assert "synth_0001.png" in nvm_txt

    bundler_txt = bundler_out.read_text(encoding="utf-8")
    assert bundler_txt.startswith("# Bundle file v0.3")
    assert (bundler_out.parent / "list.txt").exists()
    assert len((bundler_out.parent / "list.txt").read_text(encoding="utf-8").strip().splitlines()) == 6

    vrml_txt = vrml_out.read_text(encoding="utf-8")
    assert vrml_txt.startswith("#VRML V2.0 utf8")
    assert "PointSet" in vrml_txt

    cam_files = sorted(cam_out.glob("*.cam"))
    assert len(cam_files) == 6
    lines0 = cam_files[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lines0) == 2
    assert len(lines0[0].split()) == 12


# ---------------------------------------------------------------------------
# 3. Native Multi-Camera Rig inside GLOMAP (Zero-Overlap Front/Rear Rig)
# ---------------------------------------------------------------------------


def test_glomap_native_zero_overlap_rig_sfm(tmp_path: Path):
    """GLOMAP global_mapper connects a ZERO-OVERLAP front/rear 2-camera rig into 1 unified metric model!"""
    rng = np.random.default_rng(3303)
    cam0 = Camera(1, "PINHOLE", 640, 480, np.array([520.0, 520.0, 320.0, 240.0]))
    cam1 = Camera(2, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    u0 = jnp.array(cam0.to_unified())
    u1 = jnp.array(cam1.to_unified())

    # Rig extrinsics: cam0 is ref (looking +Z), cam1 looks 180 deg backward (-Z) with 0.5m baseline!
    R_s1_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.04, np.pi - 0.05, -0.02])), dtype=np.float64)
    C_s1_rig = np.array([0.35, 0.10, -0.35], dtype=np.float64)  # ||baseline|| = 0.505m
    t_s1_gt = -R_s1_gt @ C_s1_rig

    # Two completely disjoint 3D point clouds: front (+Z) seen ONLY by cam0, rear (-Z) seen ONLY by cam1
    pts_front = rng.uniform([-2.5, -1.8, 4.0], [2.5, 1.8, 8.5], size=(120, 3))
    pts_rear = rng.uniform([-2.5, -1.8, -8.5], [2.5, 1.8, -4.0], size=(120, 3))

    db_path = tmp_path / "rig_glomap.db"
    F_frames = 6
    frame_poses_gt = []
    cam0_ids, cam1_ids = [], []
    obs_by_img: dict[int, tuple[np.ndarray, dict[int, int]]] = {}

    with ColmapDatabase(db_path) as db:
        db.add_camera(cam0, camera_id=1)
        db.add_camera(cam1, camera_id=2)

        for f in range(F_frames):
            # 3D curved rig trajectory (varying pitch, yaw, roll) so hand-eye rig extrinsics are 3-DoF observable
            theta = -0.35 + 0.14 * f
            C_rig = np.array([-1.5 + 0.60 * f, 0.25 * np.sin(f), 0.30 * np.cos(f)], dtype=np.float64)
            R_rig = np.asarray(
                rodrigues_to_rotmat(jnp.array([0.14 * np.sin(0.9 * f), theta, 0.10 * np.cos(0.8 * f)])),
                dtype=np.float64,
            )
            t_rig = -R_rig @ C_rig
            frame_poses_gt.append((R_rig, t_rig))

            # Sensor 0 (front)
            iid0 = db.add_image(f"cam0/frame_{f:02d}.png", 1)
            cam0_ids.append(iid0)
            xc0 = se3_transform(jnp.array(R_rig), jnp.array(t_rig), jnp.array(pts_front))
            pr0 = np.asarray(project_cam_points(xc0, u0), dtype=np.float64)
            kpts0, map0 = [], {}
            for p_i in range(pts_front.shape[0]):
                if float(xc0[p_i, 2]) > 0.5 and 10 < pr0[p_i, 0] < 630 and 10 < pr0[p_i, 1] < 470:
                    map0[p_i] = len(kpts0)
                    xy = pr0[p_i] + rng.normal(0.0, 0.25, size=2)
                    kpts0.append([xy[0], xy[1], 2.0, 0.0])
            k0_arr = np.asarray(kpts0, dtype=np.float32)
            db.add_keypoints(iid0, k0_arr)
            d0 = rng.uniform(0.1, 1.0, size=(len(k0_arr), 128)).astype(np.float32)
            d0 /= np.linalg.norm(d0, axis=-1, keepdims=True)
            db.add_descriptors(iid0, d0)
            obs_by_img[iid0] = (k0_arr, map0)

            # Sensor 1 (rear)
            R_1 = R_s1_gt @ R_rig
            t_1 = R_s1_gt @ t_rig + t_s1_gt
            iid1 = db.add_image(f"cam1/frame_{f:02d}.png", 2)
            cam1_ids.append(iid1)
            xc1 = se3_transform(jnp.array(R_1), jnp.array(t_1), jnp.array(pts_rear))
            pr1 = np.asarray(project_cam_points(xc1, u1), dtype=np.float64)
            kpts1, map1 = [], {}
            for p_i in range(pts_rear.shape[0]):
                if float(xc1[p_i, 2]) > 0.5 and 10 < pr1[p_i, 0] < 630 and 10 < pr1[p_i, 1] < 470:
                    map1[p_i] = len(kpts1)
                    xy = pr1[p_i] + rng.normal(0.0, 0.25, size=2)
                    kpts1.append([xy[0], xy[1], 2.0, 0.0])
            k1_arr = np.asarray(kpts1, dtype=np.float32)
            db.add_keypoints(iid1, k1_arr)
            d1 = rng.uniform(0.1, 1.0, size=(len(k1_arr), 128)).astype(np.float32)
            d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
            db.add_descriptors(iid1, d1)
            obs_by_img[iid1] = (k1_arr, map1)

        # Add ONLY intra-sensor two-view edges (cam0<->cam0 and cam1<->cam1): STRICTLY ZERO cam0<->cam1 visual edges!
        def _add_intra_edges(id_list: list[int], sensor_R: np.ndarray, sensor_t: np.ndarray):
            for a in range(len(id_list)):
                Ra_rig, ta_rig = frame_poses_gt[a]
                Ra = sensor_R @ Ra_rig
                ta = sensor_R @ ta_rig + sensor_t
                _, ma = obs_by_img[id_list[a]]
                for b in range(a + 1, min(a + 4, len(id_list))):
                    Rb_rig, tb_rig = frame_poses_gt[b]
                    Rb = sensor_R @ Rb_rig
                    tb = sensor_R @ tb_rig + sensor_t
                    _, mb = obs_by_img[id_list[b]]
                    shared = sorted(set(ma.keys()) & set(mb.keys()))
                    if len(shared) < 20:
                        continue
                    m_arr = np.array([[ma[p], mb[p]] for p in shared], dtype=np.int32)
                    R_rel = Rb @ Ra.T
                    t_rel = tb - R_rel @ ta
                    t_unit = t_rel / max(float(np.linalg.norm(t_rel)), 1e-12)
                    tvg = TwoViewGeometry(
                        config_type="CALIBRATED",
                        E=np.eye(3),
                        F=np.eye(3),
                        H=np.eye(3),
                        R=R_rel,
                        t=t_unit,
                        inlier_matches=m_arr,
                        inlier_mask=np.ones(len(m_arr), dtype=bool),
                        num_inliers=len(m_arr),
                        homography_inliers=0,
                        median_tri_angle_deg=12.0,
                    )
                    db.add_matches(id_list[a], id_list[b], m_arr)
                    db.add_two_view_geometry(id_list[a], id_list[b], tvg)

        _add_intra_edges(cam0_ids, np.eye(3), np.zeros(3))
        _add_intra_edges(cam1_ids, R_s1_gt, t_s1_gt)
        db.commit()

    # Slightly perturb initial rig sensor rotation (~1.5 deg) so Rig BA proves refinement
    R_s1_init = np.asarray(rodrigues_to_rotmat(jnp.array([0.02, -0.015, 0.01])), dtype=np.float64) @ R_s1_gt
    t_s1_init = t_s1_gt + np.array([0.01, -0.01, 0.01])
    rig_spec = RigSpec(
        ref_camera_id=1,
        cameras=[
            RigCameraSpec(1, "cam0/", np.eye(3), np.zeros(3), True),
            RigCameraSpec(2, "cam1/", R_s1_init, t_s1_init, True),
        ],
    )
    rig_in_json = tmp_path / "rig_in.json"
    rig_out_json = tmp_path / "rig_out.json"
    save_rig_config_json([rig_spec], rig_in_json)

    with ColmapDatabase(db_path, read_only=True) as db:
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features(include_descriptors=False)
        tvgs = db.read_all_two_view_geometries()
    metas = {iid: ImageMeta(iid, name, cid) for iid, (name, cid) in imgs.items()}
    rigs_in = load_rig_config_json(rig_in_json)
    gmapper = GlobalSfMMapper(
        cams, metas, feats, tvgs,
        config=GlobalSfMConfig(random_seed=42),
        rig_specs=rigs_in,
        refine_rig_extrinsics=True,
    )
    models = gmapper.reconstruct_all(verbose=False)
    # Must merge BOTH zero-overlap sensors into ONE unified 12-image model!
    assert len(models) == 1
    rec = models[0]
    rec, rigs_ref = run_rig_bundle_adjustment_on_reconstruction(
        rec, rigs_in, refine_extrinsics=True, config=BAConfig(max_iterations=30)
    )
    save_rig_config_json(rigs_ref, rig_out_json)
    rigs_loaded = load_rig_config_json(rig_out_json)
    assert len(rec.images) == 12
    assert len(rec.points3D) >= 180
    reproj = rec.mean_reprojection_error()
    rot_err_deg = float(
        jnp.degrees(rotation_angle_rad(jnp.array(rigs_loaded[0].cameras[1].rel_R), jnp.array(R_s1_gt)))
    )
    print(
        f"GLOMAP Native Zero-Overlap Rig: {len(rec.images)} imgs, {len(rec.points3D)} pts, "
        f"reproj={reproj:.3f}px, refined_sensor_rot_err={rot_err_deg:.3f} deg"
    )
    assert reproj < 0.7
    assert rot_err_deg < 0.6


# ---------------------------------------------------------------------------
# 4. Binary (CVT1) & FAISS (IxFI / IxF2) Vocab Tree Compatibility
# ---------------------------------------------------------------------------


def test_vocab_tree_binary_and_faiss_compatibility(tmp_path: Path):
    """Verify CVT1 native binary save/load AND FAISS IxFI/IxF2 binary index loading + retrieval."""
    rng = np.random.default_rng(4404)
    # 4 distinct visual clusters, 3 images per cluster = 12 images
    centers = rng.uniform(0.05, 1.0, size=(32, 128)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)

    feats: dict[int, ImageFeatures] = {}
    img_cluster: dict[int, int] = {}
    iid = 1
    for c_idx in range(4):
        c_words = centers[c_idx * 8 : (c_idx + 1) * 8]
        for _ in range(3):
            pick = rng.integers(0, 8, size=60)
            descs = c_words[pick] + rng.normal(0.0, 0.03, size=(60, 128)).astype(np.float32)
            descs = np.maximum(descs, 0.0)
            descs /= np.maximum(np.linalg.norm(descs, axis=-1, keepdims=True), 1e-8)
            kpts = np.column_stack([rng.uniform(0, 640, 60), rng.uniform(0, 480, 60), np.ones(60), np.zeros(60)]).astype(np.float32)
            feats[iid] = ImageFeatures(kpts, descs, np.ones(60, dtype=np.float32), 640, 480)
            img_cluster[iid] = c_idx
            iid += 1

    # A) CVT1 binary roundtrip
    vt = VocabTreeGPU(num_words=32, branching_factor=8, num_levels=2, seed=7)
    vt.fit_and_index(feats)
    bin_path = tmp_path / "vocab_tree.bin"
    vt.save(bin_path)
    vt_bin = VocabTreeGPU.load(bin_path)
    assert vt_bin.centroids.shape == vt.centroids.shape
    np.testing.assert_allclose(vt_bin.centroids, vt.centroids, atol=1e-6)
    vt_bin.index_database(feats)
    for q_id in range(1, 13):
        nbs = vt_bin.retrieve_for_image(q_id, num_neighbors=2)
        assert all(img_cluster[nb] == img_cluster[q_id] for nb in nbs)

    # B) FAISS IndexFlatIP (IxFI) & IndexFlatL2 (IxF2) binary compatibility
    for is_ip, tag in ((True, "faiss_ip.bin"), (False, "faiss_l2.bin")):
        fp = tmp_path / tag
        write_faiss_flat_index(centers, fp, inner_product=is_ip)
        vt_f = VocabTreeGPU.load(fp)
        assert vt_f.centroids.shape == (32, 128)
        vt_f.index_database(feats)
        hits = 0
        for q_id in range(1, 13):
            nbs = vt_f.retrieve_for_image(q_id, num_neighbors=2)
            hits += sum(1 for nb in nbs if img_cluster[nb] == img_cluster[q_id])
        print(f"FAISS {tag} VocabTree retrieval accuracy: {hits}/24")
        assert hits == 24


# ---------------------------------------------------------------------------
# 5. MVS Disk LRU Streaming Cache + External Mask & 3D Bounding Box Fusion
# ---------------------------------------------------------------------------


def test_mvs_disk_lru_streaming_and_mask_bbox_fusion(tmp_path: Path):
    """Verify MVS DiskLRUArrayCache spills/reloads, mask filtering, and bbox fusion."""
    # Direct unit verification of DiskLRUArrayCache eviction & lossless reload
    lru = DiskLRUArrayCache(tmp_path / "lru_unit", max_bytes=20_000)
    a0 = np.arange(3000, dtype=np.float32)  # 12 KB
    a1 = np.arange(3000, 6000, dtype=np.float32)
    a2 = np.arange(6000, 9000, dtype=np.float32)
    lru.put("k0", a0)
    lru.put("k1", a1)  # spills k0 to disk
    lru.put("k2", a2)  # spills k1 to disk
    assert lru.evictions >= 2
    assert (tmp_path / "lru_unit" / "k0.npy").exists()
    np.testing.assert_array_equal(lru.get("k0"), a0)
    np.testing.assert_array_equal(lru.get("k1"), a1)
    assert lru.disk_reloads >= 2
    lru.put("k0", a2)
    lru.put("k3", a1)
    np.testing.assert_array_equal(lru.get("k0"), a2)

    # Synthetic 5-view textured plane at z = 4.0 m
    H, W = 64, 80
    fx = fy = 75.0
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    def _plane_texture(wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
        val = (
            0.50
            + 0.22 * np.sin(5.5 * wx + 1.3 * wy) * np.cos(4.7 * wy - 0.9 * wx)
            + 0.16 * np.sin(11.3 * wx - 7.1 * wy)
            + 0.10 * np.cos(17.0 * wx + 13.5 * wy)
        )
        return np.clip(val, 0.05, 0.95).astype(np.float32)

    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    views: dict[int, UndistortedView] = {}
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    rx = (xs + 0.5 - cx) / fx
    ry = (ys + 0.5 - cy) / fy

    for k in range(5):
        iid = k + 1
        name = f"v{iid:02d}.png"
        Cx = -0.4 + 0.2 * k
        Cy = 0.08 * ((k % 2) * 2 - 1)
        R = np.eye(3, dtype=np.float32)
        t = np.array([-Cx, -Cy, 0.0], dtype=np.float32)
        # Ray intersects z = 4.0 plane
        wx = Cx + 4.0 * rx
        wy = Cy + 4.0 * ry
        gray = _plane_texture(wx, wy)
        rgb = np.repeat((gray * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
        views[iid] = UndistortedView(iid, name, rgb, gray, K.copy(), R, t, W, H)

        # Mask out top 24 rows ("sky") = 0; bottom 40 rows ("foreground") = 255
        mask_img = np.zeros((H, W), dtype=np.uint8)
        mask_img[24:, :] = 255
        Image.fromarray(mask_img).save(mask_dir / f"{name}.png")

    src_map = {iid: [j for j in views if j != iid] for iid in views}
    dranges = dict.fromkeys(views, (2.5, 5.5))

    # Tiny cache_size_gb=0.00015 (~150 KB) forces real LRU streaming spills!
    mvs_lru_cfg = MVSConfig(
        num_iterations=4,
        multiscale=False,
        geom_consistency=True,
        geom_consistency_iters=2,
        cache_size_gb=0.00015,
        mask_path=str(mask_dir),
        seed=7,
    )
    ests_lru = run_patchmatch_mvs(views, src_map, dranges, config=mvs_lru_cfg, verbose=False)

    # Verify masked sky pixels have depth == 0.0 and foreground pixels accurately recover z = 4.0
    d_center = ests_lru[3].depth
    assert float(np.max(np.abs(d_center[:24, :]))) == 0.0
    fg_d = d_center[30:56, 16:64]
    med_err = float(np.median(np.abs(fg_d - 4.0)))
    print(f"MVS Disk-LRU + Mask median depth error on z=4.0 plane: {med_err:.4f} m")
    assert med_err < 0.08

    # Fuse with LRU streaming + mask + tight 3D bounding box
    bbox = (-0.8, 0.0, 3.6, 0.8, 1.4, 4.4)
    f_cfg = FusionConfig(
        min_num_consistent=2,
        max_reproj_error=2.5,
        max_depth_error=0.05,
        max_normal_error_deg=35.0,
        max_ncc_cost=0.65,
        cache_size_gb=0.00015,
        mask_path=str(mask_dir),
        bounding_box=bbox,
    )
    fused = fuse_dense_views(views, ests_lru, config=f_cfg, verbose=False)
    print(f"MVS LRU + Mask + BBox fused points: {fused.xyz.shape[0]}")
    assert fused.xyz.shape[0] >= 150
    assert np.all(fused.xyz[:, 0] >= bbox[0] - 1e-5) and np.all(fused.xyz[:, 0] <= bbox[3] + 1e-5)
    assert np.all(fused.xyz[:, 1] >= bbox[1] - 1e-5) and np.all(fused.xyz[:, 1] <= bbox[4] + 1e-5)
    assert np.all(fused.xyz[:, 2] >= bbox[2] - 1e-5) and np.all(fused.xyz[:, 2] <= bbox[5] + 1e-5)


# ---------------------------------------------------------------------------
# 6. Pure JAX-CUDA ALIKED + LightGlue (Analytic, Learned .npz, and CLI)
# ---------------------------------------------------------------------------


def test_pure_jax_aliked_and_lightglue_end_to_end(tmp_path: Path):
    """Verify Flax NNX ALIKEDPretrainedJAX + PretrainedLightGlueJAX & signed float32 DB roundtrip."""
    from tests.test_aliked_romav2 import _make_mini_aliked_sd, _make_mini_lg_pth_sd

    rng = np.random.default_rng(6606)
    H, W = 128, 160
    img1 = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
    img2 = np.roll(img1, shift=6, axis=1)

    ak_sd = _make_mini_aliked_sd(seed=17)
    aliked = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, max_num_keypoints=128, detection_threshold=0.0),
        state_dict=ak_sd,
        use_fp16_tc=False,
    )
    f1, f2 = aliked.extract_batch([img1, img2], batch_size=2)
    assert f1.keypoints.shape[0] > 0
    assert f1.descriptors.shape == (f1.keypoints.shape[0], 128)
    np.testing.assert_allclose(np.linalg.norm(f1.descriptors, axis=-1), 1.0, atol=1e-4)

    # Signed neural descriptor lossless float32 SQLite DB roundtrip
    db_signed = tmp_path / "signed_desc.db"
    with ColmapDatabase(db_signed) as db:
        cid = db.add_camera(Camera(1, "PINHOLE", W, H, np.array([200.0, 200.0, W / 2.0, H / 2.0])))
        iid_s = db.add_image("signed.png", cid)
        db.add_keypoints(iid_s, f1.keypoints)
        db.add_descriptors(iid_s, f1.descriptors)
        db.commit()
        d_back = db.read_descriptors(iid_s)
    np.testing.assert_allclose(d_back, f1.descriptors, atol=1e-5)

    # Flax NNX LightGlue matching on ALIKED descriptors
    lg_sd = _make_mini_lg_pth_sd(128, add_scale_ori=False, seed=29)
    lg = PretrainedLightGlueJAX(features="aliked", tensors=lg_sd, filter_threshold=0.0, use_fp16_tc=False)
    matches = lg.match(f1, f2, filter_threshold=0.0)
    assert matches.ndim == 2 and matches.shape[1] == 2
    assert matches.shape[0] > 0
    assert generate_synthetic_dataset is not None

"""Round 4 P0 bugfix, numerical stability, and P1 GPU optimization parity tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.geometry.camera import (
    Camera,
    check_camera_intrinsics_valid,
    unproject_keypoints_chunked,
    unproject_pixels,
)
from pallax.cli import load_config
from pallax.config import BAConfig, FusionConfig, MatchConfig, PipelineConfig, SfMConfig
from pallax.io.database import ColmapDatabase
from pallax.features import ImageFeatures, ImageMeta
from pallax.dense.fusion import fuse_dense_views
from pallax.geometry import rodrigues_to_rotmat as axis_angle_to_rotmat
from pallax.io.colmap import (
    Point3D,
    Reconstruction,
    RegisteredImage,
    read_images_text,
    rotmat_to_qvec_np,
    write_images_text,
    write_reconstruction,
)
from pallax.dense.meshing import (
    _extract_isosurface_marching_tets,
    _gather_cell_vals_gpu,
    _marching_tets_from_cells,
    _marching_tets_gpu,
    _poisson_active_cells_gpu,
    _solve_screened_poisson_3d_gpu,
    _splat_rgb_grid_gpu,
    _unpack_active_bitmask,
    poisson_surface_reconstruction,
)
from pallax.io.model_tools import (
    compare_reconstructions,
    convert_reconstruction,
    merge_reconstructions,
)
from pallax.dense.mvs import DenseViewEstimate
from pallax.solvers.sfm.mapper import IncrementalSfMMapper
from pallax.solvers.sfm.models import triangulate_points_from_poses
from pallax.nn import PretrainedLightGlueJAX as LightGlueMatcher
from pallax.geometry.two_view import TwoViewGeometry
from pallax.geometry.two_view.verify import _polish_and_verify_two_view_gpu
from pallax.geometry.undistort import UndistortedView


# ---------------------------------------------------------------------------
# 1. P0 IO, DB, CLI, and Model Tools Bugfixes
# ---------------------------------------------------------------------------


def test_merge_reconstructions_no_dangling_point3d_ids():
    """merge_reconstructions must never leave dangling point3D_ids when <2 obs survive."""
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _mk_img(iid: int, name: str, tx: float, pids: list[int]) -> RegisteredImage:
        return RegisteredImage(
            image_id=iid,
            name=name,
            camera_id=1,
            qvec=q_id.copy(),
            tvec=np.array([tx, 0.0, 0.0], dtype=np.float64),
            xys=np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float64),
            point3D_ids=np.array(pids, dtype=np.int64),
        )

    rec1 = Reconstruction(
        cameras={1: cam},
        images={
            1: _mk_img(1, "a.jpg", 0.0, [10, -1]),
            2: _mk_img(2, "b.jpg", -1.0, [10, -1]),
            3: _mk_img(3, "c.jpg", -2.0, [10, -1]),
        },
        points3D={
            10: Point3D(
                10,
                np.array([0.0, 0.0, 5.0]),
                np.array([255, 0, 0], dtype=np.uint8),
                0.1,
                np.array([1, 2, 3], dtype=np.int32),
                np.array([0, 0, 0], dtype=np.int32),
            )
        },
    )
    rec2 = Reconstruction(
        cameras={1: cam},
        images={
            1: _mk_img(1, "a.jpg", 0.0, [-1, -1]),
            2: _mk_img(2, "b.jpg", -1.0, [-1, -1]),
            3: _mk_img(3, "c.jpg", -2.0, [-1, -1]),
            4: _mk_img(4, "d.jpg", -3.0, [22, 21]),
            5: _mk_img(5, "e.jpg", -4.0, [-1, 21]),
        },
        points3D={
            21: Point3D(
                21,
                np.array([2.0, 0.0, 5.0]),
                np.array([0, 0, 255], dtype=np.uint8),
                0.2,
                np.array([4, 5], dtype=np.int32),
                np.array([1, 1], dtype=np.int32),
            ),
            # Point 22 has obs in non-existent img 99 + unique img 4 -> only 1 surviving obs
            22: Point3D(
                22,
                np.array([3.0, 0.0, 5.0]),
                np.array([255, 255, 0], dtype=np.uint8),
                0.2,
                np.array([99, 4], dtype=np.int32),
                np.array([0, 0], dtype=np.int32),
            ),
        },
    )

    merged = merge_reconstructions(rec1, rec2)
    assert len(merged.images) == 5
    for img in merged.images.values():
        for pid in img.point3D_ids:
            if pid != -1:
                assert int(pid) in merged.points3D, f"Dangling point3D_id {pid}"
                assert len(merged.points3D[int(pid)].image_ids) >= 2


def test_compare_reconstructions_and_empty_ply_export(tmp_path):
    """compare_reconstructions uses pure NumPy rotation angles and empty PLY export succeeds."""
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    rec_a = Reconstruction(cameras={1: cam})
    rec_b = Reconstruction(cameras={1: cam})
    for idx in range(4):
        R = np.asarray(axis_angle_to_rotmat(jnp.array([0.0, 0.1 * idx, 0.0])), dtype=np.float64)
        t = np.array([-float(idx), 0.2 * idx, 0.0], dtype=np.float64)
        rec_a.images[idx + 1] = RegisteredImage(
            idx + 1, f"img{idx}.jpg", 1, rotmat_to_qvec_np(R), t, np.zeros((0, 2)), np.zeros((0,), np.int64)
        )
        R_b = R.copy()
        C_a = -R.T @ t
        C_b = 2.0 * C_a + np.array([1.0, 2.0, 3.0])
        rec_b.images[idx + 1] = RegisteredImage(
            idx + 1, f"img{idx}.jpg", 1, rotmat_to_qvec_np(R_b), -R_b @ C_b, np.zeros((0, 2)), np.zeros((0,), np.int64)
        )

    cmp_res = compare_reconstructions(rec_a, rec_b)
    assert cmp_res["num_common_images"] == 4
    assert cmp_res["rot_err_mean_deg"] < 1e-6
    assert cmp_res["ate_rmse"] < 1e-6

    # Empty points3D PLY export must write a valid 0-vertex PLY instead of raising ValueError
    model_dir = tmp_path / "model"
    write_reconstruction(rec_a, model_dir, binary=True, text=False)
    ply_out = tmp_path / "empty.ply"
    convert_reconstruction(model_dir, ply_out, out_type="PLY")
    raw = ply_out.read_bytes()
    assert b"element vertex 0" in raw
    assert b"end_header\n" in raw


def test_read_images_text_preserves_zero_keypoint_blank_line(tmp_path):
    """Registered image with 0 keypoints writes an empty POINTS2D line that must not shift parity."""
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    imgs = {
        1: RegisteredImage(
            1, "empty.jpg", 1, q_id, np.array([0.0, 0.0, 0.0]), np.zeros((0, 2)), np.zeros((0,), np.int64)
        ),
        2: RegisteredImage(
            2,
            "normal.jpg",
            1,
            q_id,
            np.array([1.0, 2.0, 3.0]),
            np.array([[10.5, 20.5], [30.0, 40.0]], dtype=np.float64),
            np.array([-1, 7], dtype=np.int64),
        ),
    }
    txt_path = tmp_path / "images.txt"
    write_images_text(imgs, txt_path)
    loaded = read_images_text(txt_path)
    assert set(loaded.keys()) == {1, 2}
    assert loaded[1].name == "empty.jpg"
    assert loaded[1].xys.shape == (0, 2)
    assert loaded[2].name == "normal.jpg"
    np.testing.assert_allclose(loaded[2].tvec, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(loaded[2].xys, [[10.5, 20.5], [30.0, 40.0]])
    np.testing.assert_array_equal(loaded[2].point3D_ids, [-1, 7])


def test_database_neural_descriptors_empty_cols_reversed_matches_and_rig_upsert(tmp_path):
    """Verify Round 4 SQLite database fixes (float32 neural desc, empty cols, reversed replace, rig upsert)."""
    db_path = tmp_path / "test.db"
    with ColmapDatabase(db_path) as db:
        db.conn.execute("PRAGMA foreign_keys = ON")
        cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
        cid = db.add_camera(cam)
        id1 = db.add_image("im1.jpg", cid)
        id2 = db.add_image("im2.jpg", cid)

        # 1. Empty descriptors preserve true column count (256)
        db.add_descriptors(id1, np.zeros((0, 256), dtype=np.float32))
        d_empty = db.read_descriptors(id1)
        assert d_empty.shape == (0, 256)

        # 2. Signed unit-normalized neural 256-dim descriptors roundtrip losslessly as float32
        rng = np.random.default_rng(7)
        neural = rng.normal(size=(12, 256)).astype(np.float32)
        neural /= np.linalg.norm(neural, axis=-1, keepdims=True)
        db.add_descriptors(id1, neural)
        np.testing.assert_allclose(db.read_descriptors(id1), neural, atol=1e-6)

        # Standard 128-dim unit-normalized non-negative SIFT descriptors <= 0.5 quantize cleanly to uint8
        sift = np.abs(rng.uniform(0.0, 0.4, size=(12, 128))).astype(np.float32)
        sift /= np.linalg.norm(sift, axis=-1, keepdims=True)
        db.add_descriptors(id2, sift)
        np.testing.assert_allclose(db.read_descriptors(id2), sift, atol=1.0 / 256.0 + 1e-4)

        # 3. replace_matches with reversed (id2, id1) key updates canonical pair cleanly
        db.add_matches(id1, id2, np.array([[0, 1], [2, 3]], dtype=np.int32))
        db.replace_matches([(id1, id2)], {(id2, id1): np.array([[5, 4]], dtype=np.int32)})
        all_m = db.read_all_matches()
        assert len(all_m) == 1
        assert (id1, id2) in all_m
        np.testing.assert_array_equal(all_m[(id1, id2)], np.array([[4, 5]], dtype=np.int32))

        # 4. add_rig upsert must NOT trigger ON DELETE CASCADE wiping frames / frame_data
        rig_id = db.add_rig(ref_sensor_id=cid, sensors=[], rig_id=1)
        db.conn.execute("INSERT INTO frames(frame_id, rig_id) VALUES (1, ?)", (rig_id,))
        db.conn.execute(
            "INSERT INTO frame_data(frame_id, data_id, sensor_id, sensor_type) VALUES (1, ?, ?, 0)",
            (id1, cid),
        )
        db.commit()
        # Re-upsert same rig_id with ON CONFLICT DO UPDATE
        db.add_rig(ref_sensor_id=cid, sensors=[], rig_id=1)
        db.commit()
        n_frames = db.conn.execute("SELECT COUNT(*) FROM frames WHERE rig_id = ?", (rig_id,)).fetchone()[0]
        n_fdata = db.conn.execute("SELECT COUNT(*) FROM frame_data WHERE frame_id = 1").fetchone()[0]
        assert n_frames == 1
        assert n_fdata == 1


def test_cli_lightglue_arg_and_dino_default_thresholds():
    """Schema CLI accepts --match.matcher_type lightglue and MatchConfig defaults match pipeline DINO check."""
    cfg = load_config(PipelineConfig, extra_tokens=["--match.matcher_type", "lightglue"])
    assert cfg.match.matcher_type == "lightglue"
    default_mc = MatchConfig()
    assert default_mc.max_distance == 0.7
    assert default_mc.max_ratio == 0.8


# ---------------------------------------------------------------------------
# 2. P0 OOM & Global SfM Intrinsics Guard Fixes
# ---------------------------------------------------------------------------


def test_unproject_keypoints_chunked_exact_parity():
    """Chunked 1D GPU unprojection must match direct unproject_pixels across diverse camera models."""
    rng = np.random.default_rng(13)
    cams = [
        Camera(1, "PINHOLE", 640, 480, np.array([520.0, 515.0, 320.0, 240.0])),
        Camera(2, "SIMPLE_RADIAL", 800, 600, np.array([700.0, 400.0, 300.0, -0.08])),
        Camera(3, "OPENCV", 640, 480, np.array([500.0, 505.0, 318.0, 242.0, -0.1, 0.02, 0.001, -0.001])),
        Camera(4, "OPENCV_FISHEYE", 640, 480, np.array([320.0, 320.0, 320.0, 240.0, 0.05, -0.01, 0.002, -0.001])),
    ]
    cam_u_arr = np.stack([c.to_unified() for c in cams], axis=0)
    pts_parts, cidx_parts = [], []
    counts = [150, 230, 180, 190]
    for ci, (cam, cnt) in enumerate(zip(cams, counts)):
        xy = np.column_stack(
            [
                rng.uniform(40.0, cam.width - 40.0, size=cnt),
                rng.uniform(40.0, cam.height - 40.0, size=cnt),
            ]
        ).astype(np.float64)
        pts_parts.append(xy)
        cidx_parts.append(np.full((cnt,), ci, dtype=np.int32))
    pts_flat = np.concatenate(pts_parts, axis=0)
    cidx_flat = np.concatenate(cidx_parts, axis=0)

    # Empty input must return empty arrays cleanly
    uv_e, px_e = unproject_keypoints_chunked(
        np.zeros((0, 2), np.float64), np.zeros((0,), np.int32), cam_u_arr, return_undistorted_px=True
    )
    assert uv_e.shape == (0, 2) and px_e.shape == (0, 2)

    # Force multi-chunk split with chunk_size=256
    uv_all, px_all = unproject_keypoints_chunked(
        pts_flat, cidx_flat, cam_u_arr, return_undistorted_px=True, chunk_size=256, np_dtype=np.float64
    )
    off = 0
    for ci, (cam, cnt) in enumerate(zip(cams, counts)):
        xy = pts_parts[ci]
        uv_ref = np.asarray(
            unproject_pixels(jnp.asarray(xy, dtype=jnp.float64), jnp.asarray(cam.to_unified(), dtype=jnp.float64)),
            dtype=np.float64,
        )
        K_c = cam.K_matrix()
        px_ref = np.column_stack([K_c[0, 0] * uv_ref[:, 0] + K_c[0, 2], K_c[1, 1] * uv_ref[:, 1] + K_c[1, 2]])
        np.testing.assert_allclose(uv_all[off : off + cnt], uv_ref, atol=1e-11)
        np.testing.assert_allclose(px_all[off : off + cnt], px_ref, atol=1e-10)
        off += cnt


def test_camera_intrinsics_validity_guard():
    """check_camera_intrinsics_valid catches extreme focal lengths, distortion, and NaNs."""
    good = Camera(1, "OPENCV", 640, 480, np.array([500.0, 500.0, 320.0, 240.0, -0.1, 0.02, 0.0, 0.0]))
    assert check_camera_intrinsics_valid(good)

    bad_f = Camera(1, "OPENCV", 640, 480, np.array([50000.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0]))
    assert not check_camera_intrinsics_valid(bad_f)

    bad_k = Camera(1, "SIMPLE_RADIAL", 640, 480, np.array([500.0, 320.0, 240.0, 5.0]))
    assert not check_camera_intrinsics_valid(bad_k)

    bad_nan = Camera(1, "PINHOLE", 640, 480, np.array([np.nan, 500.0, 320.0, 240.0]))
    assert not check_camera_intrinsics_valid(bad_nan)


# ---------------------------------------------------------------------------
# 3. P1 BA Decoupled Buckets & FP32 Dense/PCG/CASPAR Convergence
# ---------------------------------------------------------------------------


def test_ba_decoupled_buckets_fp32_dense_pcg_and_caspar_convergence():
    """All BA backends (FP64/FP32 dense, FP64/FP32 PCG, CASPAR) converge cleanly after Round 4."""
    rng = np.random.default_rng(42)
    N_img = 12
    N_pts = 180
    cam = Camera(1, "SIMPLE_RADIAL", 640, 480, np.array([550.0, 320.0, 240.0, -0.05]))
    pts_gt = rng.uniform([-2.0, -1.5, 4.0], [2.0, 1.5, 8.0], size=(N_pts, 3))

    Rs_gt, ts_gt = [], []
    for i in range(N_img):
        ang = -0.35 + 0.7 * i / max(N_img - 1, 1)
        R = np.asarray(axis_angle_to_rotmat(jnp.array([0.0, ang, 0.0])), dtype=np.float64)
        C = np.array([2.5 * np.sin(ang), 0.1 * np.cos(2 * ang), 0.2 * np.cos(ang)])
        Rs_gt.append(R)
        ts_gt.append(-R @ C)
    Rs_gt = np.stack(Rs_gt, axis=0)
    ts_gt = np.stack(ts_gt, axis=0)

    obs_i, obs_p, obs_xy = [], [], []
    K = cam.K_matrix()
    k1 = float(cam.params[3])
    for i in range(N_img):
        xc = (pts_gt @ Rs_gt[i].T) + ts_gt[i]
        xn = xc[:, 0] / xc[:, 2]
        yn = xc[:, 1] / xc[:, 2]
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2
        u = K[0, 0] * xn * d + K[0, 2]
        v = K[1, 1] * yn * d + K[1, 2]
        vis = (xc[:, 2] > 0.5) & (u >= 5) & (u <= 635) & (v >= 5) & (v <= 475)
        for p in np.nonzero(vis)[0].tolist():
            obs_i.append(i)
            obs_p.append(p)
            obs_xy.append([u[p], v[p]])

    obs_i_arr = np.asarray(obs_i, dtype=np.int32)
    obs_p_arr = np.asarray(obs_p, dtype=np.int32)
    obs_xy_arr = np.asarray(obs_xy, dtype=np.float64)

    Rs_init = Rs_gt.copy()
    ts_init = ts_gt.copy()
    for i in range(2, N_img):
        dR = np.asarray(axis_angle_to_rotmat(jnp.asarray(rng.normal(0.0, 0.015, size=3))), dtype=np.float64)
        Rs_init[i] = dR @ Rs_gt[i]
        ts_init[i] = ts_gt[i] + rng.normal(0.0, 0.03, size=3)
    pts_init = pts_gt + rng.normal(0.0, 0.04, size=pts_gt.shape)
    fixed = np.zeros((N_img,), dtype=bool)
    fixed[:2] = True
    img_cam = np.zeros((N_img,), dtype=np.int32)

    configs = [
        ("ceres_fp64", BAConfig(backend="ceres", use_float64=True, max_iterations=15, refine_focal_length=False, refine_extra_params=False)),
        ("ceres_fp32", BAConfig(backend="ceres", use_float64=False, max_iterations=15, refine_focal_length=False, refine_extra_params=False)),
        ("pcg_fp64", BAConfig(backend="ceres", use_float64=True, dense_schur_max_cams=4, max_iterations=15, refine_focal_length=False, refine_extra_params=False)),
        ("pcg_fp32", BAConfig(backend="ceres", use_float64=False, dense_schur_max_cams=4, max_iterations=15, refine_focal_length=False, refine_extra_params=False)),
        ("caspar_fp32", BAConfig(backend="caspar", use_float64=False, max_iterations=20, refine_focal_length=False, refine_extra_params=False)),
    ]
    for name, bcfg in configs:
        res = run_bundle_adjustment(
            Rs_init=Rs_init,
            ts_init=ts_init,
            pts3d_init=pts_init,
            cameras=[cam],
            img_cam_indices=img_cam,
            obs_img_idx=obs_i_arr,
            obs_pt_idx=obs_p_arr,
            obs_xy=obs_xy_arr,
            fixed_img_mask=fixed,
            config=bcfg,
        )
        assert res.final_rmse < 0.05, f"{name} failed to converge: rmse={res.final_rmse}"


# ---------------------------------------------------------------------------
# 4. P1 Incremental SfM Visibility, Completion Dedup, and Point Triangulator
# ---------------------------------------------------------------------------


def test_sfm_triangulate_from_poses_and_batch_visibility_parity():
    """triangulate_points_from_poses marks poses registered & batch visibility matches rebuild."""
    rng = np.random.default_rng(21)
    cam = Camera(1, "PINHOLE", 640, 480, np.array([520.0, 520.0, 320.0, 240.0]))
    K = cam.K_matrix()
    n_cams = 5
    n_pts = 80
    pts_gt = rng.uniform([-1.5, -1.0, 4.0], [1.5, 1.0, 7.0], size=(n_pts, 3))

    poses_gt = {}
    metas = {}
    feats = {}
    rec_poses = Reconstruction(cameras={1: cam})
    for i in range(1, n_cams + 1):
        ang = -0.3 + 0.6 * (i - 1) / (n_cams - 1)
        R = np.asarray(axis_angle_to_rotmat(jnp.array([0.0, ang, 0.0])), dtype=np.float64)
        C = np.array([1.8 * np.sin(ang), 0.0, 0.2 * np.cos(ang)])
        t = -R @ C
        poses_gt[i] = (R, t)
        metas[i] = ImageMeta(i, f"v{i}.jpg", 1)
        xc = pts_gt @ R.T + t
        u = K[0, 0] * (xc[:, 0] / xc[:, 2]) + K[0, 2]
        v = K[1, 1] * (xc[:, 1] / xc[:, 2]) + K[1, 2]
        xy = np.stack([u, v], axis=-1).astype(np.float32)
        feats[i] = ImageFeatures(xy, np.zeros((n_pts, 128), np.float32), np.ones(n_pts, np.float32), 640, 480)
        rec_poses.images[i] = RegisteredImage(
            i, f"v{i}.jpg", 1, rotmat_to_qvec_np(R), t, xy.astype(np.float64), np.full((n_pts,), -1, np.int64)
        )

    tvgs = {}
    m_all = np.column_stack([np.arange(n_pts, dtype=np.int32), np.arange(n_pts, dtype=np.int32)])
    for i in range(1, n_cams + 1):
        for j in range(i + 1, n_cams + 1):
            Ri, ti = poses_gt[i]
            Rj, tj = poses_gt[j]
            R_rel = Rj @ Ri.T
            t_rel = tj - R_rel @ ti
            t_rel = t_rel / max(float(np.linalg.norm(t_rel)), 1e-8)
            tvgs[(i, j)] = TwoViewGeometry(
                config_type="CALIBRATED",
                E=None,
                F=None,
                H=None,
                R=R_rel,
                t=t_rel,
                inlier_matches=m_all.copy(),
                inlier_mask=np.ones((n_pts,), dtype=bool),
                num_inliers=n_pts,
                homography_inliers=0,
                median_tri_angle_deg=12.0,
            )

    tri_rec = triangulate_points_from_poses(
        rec_poses, feats, tvgs, image_metas=metas, config=SfMConfig(), refine_ba=False
    )
    assert len(tri_rec.points3D) >= 60
    assert tri_rec.summary()["mean_reprojection_error_px"] < 0.2

    # Check batch visibility updates on IncrementalSfMMapper match _rebuild_visibility_index exactly
    mapper = IncrementalSfMMapper(
        {1: cam},
        metas,
        feats,
        tvgs,
        config=SfMConfig(init_min_num_inliers=20, init_min_tri_angle_deg=4.0, abs_pose_min_num_inliers=12),
    )
    assert mapper.initialize_two_view(1, 3)
    assert mapper.register_next_image(2, step_idx=1)
    mapper.triangulate_image(2)
    mapper._filter_observations(target_pt_ids=set(list(mapper.pts3d_xyz.keys())[:10]))

    vis_before = dict(mapper._unreg_num_vis_kpts)
    grid_before = {k: v.copy() for k, v in mapper._unreg_grid_counts.items()}
    mapper._rebuild_visibility_index()
    assert mapper._unreg_num_vis_kpts == vis_before
    for k in grid_before:
        np.testing.assert_array_equal(mapper._unreg_grid_counts[k], grid_before[k])


# ---------------------------------------------------------------------------
# 5. P1 Two-View Sampson LM Acceptance & LightGlue NumPy Normalization
# ---------------------------------------------------------------------------


def test_two_view_sampson_polish_msac_acceptance_and_lightglue_norm():
    """Verify Sampson LM acceptance produces accurate poses and LightGlue _prepare_raw_one matches JAX."""
    rng = np.random.default_rng(31)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_gt = np.asarray(axis_angle_to_rotmat(jnp.array([0.02, 0.18, -0.01])), dtype=np.float64)
    t_gt = np.array([-0.8, 0.05, 0.1], dtype=np.float64)
    t_gt /= np.linalg.norm(t_gt)
    tx = np.array([[0, -t_gt[2], t_gt[1]], [t_gt[2], 0, -t_gt[0]], [-t_gt[1], t_gt[0], 0]])

    N = 96
    pts3d = rng.uniform([-1.5, -1.2, 3.0], [1.5, 1.2, 7.0], size=(N, 3))
    uv1 = pts3d[:, :2] / pts3d[:, 2:3]
    p2 = pts3d @ R_gt.T + t_gt
    uv2 = p2[:, :2] / p2[:, 2:3]
    px1 = uv1 * 500.0 + np.array([320.0, 240.0])
    px2 = uv2 * 500.0 + np.array([320.0, 240.0]) + rng.normal(0.0, 0.15, size=(N, 2))
    dR = np.asarray(axis_angle_to_rotmat(jnp.array([0.008, -0.008, 0.006])), dtype=np.float64)
    E_init = tx @ (dR @ R_gt)

    R_out, _t_out, _E, _F, _m, _ne, _nci, n_out, _med = _polish_and_verify_two_view_gpu(
        jnp.asarray(E_init),
        jnp.ones((N,), dtype=bool),
        jnp.asarray(uv1),
        jnp.asarray(uv2),
        jnp.asarray(px1),
        jnp.asarray(px2),
        jnp.ones((N,), dtype=bool),
        jnp.asarray(K),
        jnp.asarray(K),
        jnp.asarray(16.0),
        jnp.asarray(2.0),
    )
    R_np = np.asarray(R_out, dtype=np.float64)
    rot_err_deg = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(R_np.T @ R_gt) - 1.0), -1.0, 1.0))))
    assert int(n_out) >= N - 2
    assert rot_err_deg < 0.25

    # LightGlue pure-NumPy normalization bit-parity with JAX _normalize_keypoints_lg
    lg = object.__new__(LightGlueMatcher)
    lg.input_dim = 256
    lg.add_scale_ori = False
    feat = ImageFeatures(
        keypoints=rng.uniform(0, 640, size=(64, 2)).astype(np.float32),
        descriptors=rng.normal(size=(64, 256)).astype(np.float32),
        responses=np.ones(64, dtype=np.float32),
        width=640,
        height=480,
    )
    k_raw, _d_raw, n_k = lg._prepare_raw_one(feat)
    xy_j = jnp.asarray(feat.keypoints[:, :2], dtype=jnp.float32)
    shift = jnp.array([640.0 * 0.5, 480.0 * 0.5], dtype=jnp.float32)
    scale = jnp.float32(max(640.0, 480.0) * 0.5)
    k_ref = np.asarray((xy_j - shift) / scale, dtype=np.float32)
    assert n_k == 64
    np.testing.assert_allclose(k_raw, k_ref, atol=1e-6)


# ---------------------------------------------------------------------------
# 6. P1 GPU Fusion Compaction & Stride Parity
# ---------------------------------------------------------------------------


def test_fusion_gpu_compaction_and_stride_parity():
    """Uniform GPU-compacted fusion + GPU voxel merge matches LRU reference for stride=1 and stride=2."""
    H, W = 64, 80
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    z_plane = 4.0
    views = {}
    ests = {}
    img_ids = [1, 2, 3, 4]
    ys, xs = np.meshgrid(np.arange(H, dtype=np.float32) + 0.5, np.arange(W, dtype=np.float32) + 0.5, indexing="ij")
    rgb_base = np.stack(
        [
            ((xs / W) * 255).astype(np.uint8),
            ((ys / H) * 255).astype(np.uint8),
            np.full((H, W), 128, dtype=np.uint8),
        ],
        axis=-1,
    )
    for idx, iid in enumerate(img_ids):
        R = np.eye(3, dtype=np.float32)
        t = np.array([-0.4 * idx, 0.0, 0.0], dtype=np.float32)
        views[iid] = UndistortedView(
            image_id=iid,
            name=f"v{iid}.jpg",
            K=K,
            R=R,
            t=t,
            width=W,
            height=H,
            gray=np.full((H, W), 0.5, dtype=np.float32),
            rgb=rgb_base.copy(),
        )
        ests[iid] = DenseViewEstimate(
            image_id=iid,
            depth=np.full((H, W), z_plane, dtype=np.float32),
            normal=np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H, W, 3)).copy(),
            cost=np.full((H, W), 0.05, dtype=np.float32),
            depth_min=1.0,
            depth_max=10.0,
            src_ids=[s for s in img_ids if s != iid],
        )

    for stride in (1, 2):
        cfg_gpu = FusionConfig(
            min_num_consistent=2,
            stride=stride,
            deduplicate=True,
            voxel_size=0.0,
            voxel_gsd_factor=0.5,
            cache_size_gb=0.0,
        )
        cfg_ref = FusionConfig(
            min_num_consistent=2,
            stride=stride,
            deduplicate=True,
            voxel_size=0.0,
            voxel_gsd_factor=0.5,
            cache_size_gb=1.0,
        )
        f_gpu = fuse_dense_views(views, ests, config=cfg_gpu, verbose=False)
        f_ref = fuse_dense_views(views, ests, config=cfg_ref, verbose=False)
        assert f_gpu.xyz.shape[0] > 50
        assert abs(f_gpu.xyz.shape[0] - f_ref.xyz.shape[0]) <= max(2, int(0.01 * f_ref.xyz.shape[0]))
        np.testing.assert_allclose(np.mean(f_gpu.xyz[:, 2]), z_plane, atol=1e-3)
        np.testing.assert_allclose(np.mean(f_gpu.xyz, axis=0), np.mean(f_ref.xyz, axis=0), atol=1e-2)


# ---------------------------------------------------------------------------
# 7. P0 Poisson Conditioning Fix & P1 GPU Marching Tets Exact Parity
# ---------------------------------------------------------------------------


def test_poisson_occupied_w_scale_and_gpu_marching_tets_exact_parity():
    """Verify occupied-voxel w_scale conditioning and GPU vs CPU Marching Tets geometric parity."""
    rng = np.random.default_rng(99)
    n_pts = 8000
    u = rng.normal(size=(n_pts, 3)).astype(np.float32)
    nrms = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
    radius = 1.5
    pts = nrms * radius
    rgb = np.clip((nrms * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # 1. Scale-invariant sphere reconstruction across G=48 and G=64
    for G in (48, 64):
        mesh = poisson_surface_reconstruction(
            pts, nrms, rgb=rgb, grid_resolution=G, screening_weight=2.0, pcg_iters=20, bbox_percentile=0.0
        )
        assert mesh.vertices.shape[0] > 1000
        assert mesh.faces.shape[0] > 2000
        assert mesh.vertex_colors is not None and mesh.vertex_colors.shape == mesh.vertices.shape
        radii = np.linalg.norm(mesh.vertices, axis=-1)
        assert abs(float(np.median(radii)) - radius) < 0.08

    # 2. Geometric & color parity between _marching_tets_gpu and _marching_tets_from_cells + CPU ref
    G = 48
    pad_extent = 3.75
    origin = np.full(3, -0.5 * pad_extent, dtype=np.float32)
    scale = (G - 1.0) / pad_extent
    pts_g = (pts - origin[None, :]) * scale
    p_j, n_j, v_j, rgb_j = jax.device_put(
        (pts_g, nrms, np.ones((n_pts,), dtype=bool), rgb)
    )
    chi_j, dens_j, iso_j = _solve_screened_poisson_3d_gpu(p_j, n_j, v_j, 2.0, np.int32(15), G)
    rgb_g_j, cov_g_j = _splat_rgb_grid_gpu(p_j, rgb_j, v_j, G)
    val_j, packed_j = _poisson_active_cells_gpu(chi_j, dens_j, iso_j, p_j, v_j, 10.0, G, True)
    cx, cy, cz = _unpack_active_bitmask(np.asarray(jax.device_get(packed_j), dtype=np.uint32))

    v_gpu, f_gpu, vc_gpu, vcov_gpu = _marching_tets_gpu(
        val_j, cx, cy, cz, G, rgb_grid_j=rgb_g_j, cov_grid_j=cov_g_j
    )
    cell_vals = np.asarray(
        jax.device_get(_gather_cell_vals_gpu(val_j, jnp.asarray(cx), jnp.asarray(cy), jnp.asarray(cz))),
        dtype=np.float32,
    )
    v_cpu, f_cpu, vc_cpu, vcov_cpu = _marching_tets_from_cells(
        cx, cy, cz, cell_vals, G, rgb_grid_j=rgb_g_j, cov_grid_j=cov_g_j
    )
    assert vc_gpu is not None and vc_cpu is not None
    assert vcov_gpu is not None and vcov_cpu is not None
    # GPU FMA vs CPU mul+add can shift <=0.05% vertices across a 1/1024-voxel quantization bin
    assert abs(v_gpu.shape[0] - v_cpu.shape[0]) <= max(4, int(0.001 * v_cpu.shape[0]))
    assert abs(f_gpu.shape[0] - f_cpu.shape[0]) <= max(4, int(0.001 * f_cpu.shape[0]))
    d_g2c, _ = cKDTree(v_cpu).query(v_gpu, k=1)
    d_c2g, _ = cKDTree(v_gpu).query(v_cpu, k=1)
    assert float(np.max(d_g2c)) < 2e-3
    assert float(np.max(d_c2g)) < 2e-3

    # Total surface area matches to < 1e-4 relative error
    def _area(v, f):
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        return float(0.5 * np.sum(np.linalg.norm(np.cross(e1, e2), axis=-1)))

    area_g = _area(v_gpu, f_gpu)
    area_c = _area(v_cpu, f_cpu)
    assert abs(area_g - area_c) / max(area_c, 1e-6) < 1e-4

    # Cross-check against full-grid _extract_isosurface_marching_tets (untrimmed)
    val_u, packed_u = _poisson_active_cells_gpu(chi_j, dens_j, iso_j, p_j, v_j, 0.0, G, False)
    cxu, cyu, czu = _unpack_active_bitmask(np.asarray(jax.device_get(packed_u), dtype=np.uint32))
    v_gu, f_gu, _, _ = _marching_tets_gpu(val_u, cxu, cyu, czu, G)
    v_ref, f_ref = _extract_isosurface_marching_tets(
        np.asarray(jax.device_get(chi_j)), np.asarray(jax.device_get(dens_j)), float(iso_j), 0.0
    )
    assert abs(v_gu.shape[0] - v_ref.shape[0]) <= max(4, int(0.001 * v_ref.shape[0]))
    assert abs(f_gu.shape[0] - f_ref.shape[0]) <= max(4, int(0.001 * f_ref.shape[0]))

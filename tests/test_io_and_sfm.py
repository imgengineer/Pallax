"""Tests for COLMAP binary/text I/O and end-to-end Incremental SfM Mapper on T4."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import SfMConfig, TwoViewConfig
from pallax.features import ImageFeatures
from pallax.geometry import se3_transform
from pallax.io.colmap import read_reconstruction, write_reconstruction
from pallax.solvers.sfm import ImageMeta, IncrementalSfMMapper
from pallax.geometry.two_view import estimate_two_view_geometry

jax.config.update("jax_enable_x64", True)


def _align_sim3_umeyama(src: np.ndarray, dst: np.ndarray):
    """Find Sim(3) (s, R, t) minimizing ||s * R @ src_i + t - dst_i||."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(sc * sc, axis=-1)))
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def test_incremental_sfm_10_views_and_colmap_io():
    rng = np.random.default_rng(2026)
    num_imgs = 10
    num_pts = 350

    # Ground-truth distorted SIMPLE_RADIAL camera
    cam_gt = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([760.0, 400.0, 300.0, -0.10]))
    # SfM starts with a rough default focal guess (960 instead of 760, k1=0.0)!
    cam_init = Camera.from_default(1, 800, 600, model="SIMPLE_RADIAL", focal_factor=1.2)

    # Generate 10 views orbiting a rich 3D point cloud
    Rs_gt, ts_gt, Cs_gt = [], [], []
    radius = 6.5
    for i in range(num_imgs):
        ang = -0.75 + 1.5 * (i / (num_imgs - 1))
        C = np.array([radius * np.sin(ang), 0.35 * np.cos(2.0 * ang), -radius * np.cos(ang)])
        z_dir = -C / np.linalg.norm(C)
        up = np.array([0.0, -1.0, 0.0])
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        t = -R @ C
        Rs_gt.append(R)
        ts_gt.append(t)
        Cs_gt.append(C)

    pts3d_gt = rng.uniform([-2.0, -1.4, -1.6], [2.0, 1.4, 1.6], size=(num_pts, 3))
    u_gt = jnp.array(cam_gt.to_unified())

    # Simulate per-image detected keypoints + 10% spurious keypoints + 0.3px noise
    features = {}
    metas = {}
    gt_track_index = {}  # img_id -> {gt_pt_idx: kp_idx}
    for i in range(num_imgs):
        iid = i + 1
        pts_cam = se3_transform(jnp.array(Rs_gt[i]), jnp.array(ts_gt[i]), jnp.array(pts3d_gt))
        proj = np.array(project_cam_points(pts_cam, u_gt), copy=True)
        vis = (
            (np.asarray(pts_cam[:, 2]) > 0.5)
            & (proj[:, 0] > 15.0)
            & (proj[:, 0] < 785.0)
            & (proj[:, 1] > 15.0)
            & (proj[:, 1] < 585.0)
        )
        vis_idx = np.nonzero(vis)[0]
        # Randomly drop 15% per view to simulate realistic incomplete visibility
        keep = rng.random(vis_idx.shape[0]) > 0.15
        vis_idx = vis_idx[keep]

        xy = proj[vis_idx] + rng.normal(0.0, 0.3, size=(vis_idx.shape[0], 2))
        n_extra = 25
        extra_xy = np.column_stack([rng.uniform(20, 780, n_extra), rng.uniform(20, 580, n_extra)])
        all_xy = np.vstack([xy, extra_xy])
        kpts = np.column_stack([all_xy, np.ones(all_xy.shape[0]) * 2.0, np.zeros(all_xy.shape[0])]).astype(np.float32)

        features[iid] = ImageFeatures(
            keypoints=kpts,
            descriptors=np.zeros((kpts.shape[0], 128), dtype=np.float32),
            responses=np.ones((kpts.shape[0],), dtype=np.float32),
            width=800,
            height=600,
        )
        metas[iid] = ImageMeta(image_id=iid, name=f"img_{iid:04d}.jpg", camera_id=1)
        gt_track_index[iid] = {int(gt_p): k for k, gt_p in enumerate(vis_idx)}

    # Build pairwise matches (with 15% outlier matches) & run GPU two-view verification
    tvg_dict = {}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0)
    for i in range(1, num_imgs + 1):
        for j in range(i + 1, num_imgs + 1):
            shared = sorted(set(gt_track_index[i].keys()) & set(gt_track_index[j].keys()))
            if len(shared) < 25:
                continue
            in_matches = np.array(
                [[gt_track_index[i][p], gt_track_index[j][p]] for p in shared], dtype=np.int32
            )
            n_out = max(4, int(0.15 * len(shared)))
            out_matches = np.column_stack(
                [
                    rng.integers(0, features[i].keypoints.shape[0], size=n_out),
                    rng.integers(0, features[j].keypoints.shape[0], size=n_out),
                ]
            ).astype(np.int32)
            all_m = np.vstack([in_matches, out_matches])
            tvg = estimate_two_view_geometry(
                features[i].keypoints,
                features[j].keypoints,
                all_m,
                cam_init,
                cam_init,
                config=tv_cfg,
                seed_offset=i * 31 + j,
            )
            if tvg is not None:
                tvg_dict[(i, j)] = tvg

    sfm_cfg = SfMConfig(camera_model="SIMPLE_RADIAL", shared_camera=True)
    mapper = IncrementalSfMMapper(
        cameras={1: cam_init},
        image_metas=metas,
        features=features,
        two_view_geoms=tvg_dict,
        config=sfm_cfg,
    )
    rec = mapper.reconstruct(verbose=True)

    assert len(rec.images) == num_imgs, f"Expected all {num_imgs} views registered, got {len(rec.images)}"
    assert len(rec.points3D) >= int(0.85 * num_pts)
    assert rec.mean_reprojection_error() < 0.7

    # Check Sim(3) camera center accuracy & recovered focal length / distortion
    Cs_est = np.stack([rec.images[i + 1].camera_center() for i in range(num_imgs)], axis=0)
    Cs_gt_arr = np.stack(Cs_gt, axis=0)
    s, R_al, t_al = _align_sim3_umeyama(Cs_est, Cs_gt_arr)
    Cs_aligned = (s * (R_al @ Cs_est.T)).T + t_al
    ate = float(np.sqrt(np.mean(np.sum((Cs_aligned - Cs_gt_arr) ** 2, axis=-1))))

    cam_rec = rec.cameras[1]
    print(
        f"\n10-view SfM: ATE={ate:.5f} (scene radius={radius}), "
        f"reproj={rec.mean_reprojection_error():.3f}px, "
        f"f={cam_rec.params[0]:.2f} (gt 760), k1={cam_rec.params[3]:.4f} (gt -0.1000)"
    )
    assert ate < 0.02
    assert abs(cam_rec.params[0] - 760.0) < 8.0
    assert abs(cam_rec.params[3] - (-0.10)) < 0.015

    # Verify COLMAP binary AND text I/O lossless round-trip
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "sparse_0"
        write_reconstruction(rec, out_dir, binary=True, text=True)
        assert (out_dir / "points3D.ply").exists()

        rec_bin = read_reconstruction(out_dir, binary=True)
        rec_txt = read_reconstruction(out_dir, binary=False)
        for rec_rd in (rec_bin, rec_txt):
            assert len(rec_rd.cameras) == len(rec.cameras)
            assert len(rec_rd.images) == len(rec.images)
            assert len(rec_rd.points3D) == len(rec.points3D)
            np.testing.assert_allclose(rec_rd.cameras[1].params, rec.cameras[1].params, atol=1e-5)
            np.testing.assert_allclose(rec_rd.images[1].qvec, rec.images[1].qvec, atol=1e-6)
            np.testing.assert_allclose(rec_rd.images[1].tvec, rec.images[1].tvec, atol=1e-6)


def test_incremental_sfm_filter_bad_images_deregisters_exploded_camera():
    """_filter_bad_images drops wildly exploded / unanchored cameras and rebuilds visibility."""
    cam = Camera(1, "SIMPLE_PINHOLE", 800, 600, np.array([700.0, 400.0, 300.0]), prior_focal_length=True)
    metas = {i: ImageMeta(i, f"img_{i:02d}.jpg", 1) for i in range(1, 10)}
    feats = {
        i: ImageFeatures(
            keypoints=np.zeros((20, 4), dtype=np.float32),
            descriptors=np.zeros((20, 128), dtype=np.float32),
            responses=np.ones((20,), dtype=np.float32),
            width=800,
            height=600,
        )
        for i in range(1, 10)
    }
    mapper = IncrementalSfMMapper({1: cam}, metas, feats, {})
    mapper._init_pair = (1, 2)
    for i in range(1, 10):
        c = np.array([float(i - 5), 0.0, 0.0], dtype=np.float64)
        if i == 8:
            c = np.array([500.0, 0.0, 0.0], dtype=np.float64)  # exploded outlier
        mapper.poses[i] = (np.eye(3), -c)
        mapper._mark_image_registered(i)
    for k in range(15):
        obs = [(i, k) for i in range(1, 10) if i != 9]  # img 9 has 0 obs; img 8 exploded
        mapper._add_point3d(np.array([0.0, 0.0, 5.0]), obs)

    dereg = set()
    n_drop = mapper._filter_bad_images(deregistered_once=dereg)
    assert n_drop == 2
    assert dereg == {8, 9}
    assert 8 not in mapper.poses and 9 not in mapper.poses
    assert 1 in mapper.poses and 2 in mapper.poses
    # Second call respects deregistered_once and keeps healthy cameras intact
    assert mapper._filter_bad_images(deregistered_once=dereg) == 0

    # Also verify rotation-inconsistent weak-observation camera is deregistered
    from pallax.geometry.two_view import TwoViewGeometry

    R_bad = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    tvgs = {}
    for nb in (1, 2, 3, 4):
        tvgs[(nb, 7)] = TwoViewGeometry(
            config_type="CALIBRATED",
            E=np.eye(3), F=np.eye(3), H=np.eye(3),
            R=np.eye(3), t=np.array([1.0, 0.0, 0.0]),
            inlier_matches=np.zeros((0, 2), dtype=np.int32),
            inlier_mask=np.zeros((0,), dtype=bool),
            num_inliers=50, homography_inliers=0, median_tri_angle_deg=10.0,
        )
    mapper2 = IncrementalSfMMapper({1: cam}, metas, feats, tvgs)
    mapper2._init_pair = (1, 2)
    for i in range(1, 10):
        c = np.array([float(i - 5), 0.0, 0.0], dtype=np.float64)
        R_i = R_bad if i == 7 else np.eye(3)
        mapper2.poses[i] = (R_i, -R_i @ c)
        mapper2._mark_image_registered(i)
    for k in range(18):
        obs = [(i, k) for i in range(1, 10) if not (i == 7 and k >= 12)]
        mapper2._add_point3d(np.array([0.0, 0.0, 5.0]), obs)
    assert mapper2._filter_bad_images(deregistered_once=set()) == 1
    assert 7 not in mapper2.poses


def test_incremental_sfm_seed_triplet_guard_and_rot_deregister():
    """Corrupted seed pair fails triplet guard; bad second seed camera deregisters once map matures."""
    from pallax.features import ImageFeatures
    from pallax.solvers.sfm import ImageMeta, IncrementalSfMMapper
    from pallax.geometry.two_view import TwoViewGeometry

    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]), prior_focal_length=True)
    n_imgs = 14
    kpts = np.zeros((40, 4), dtype=np.float32)
    desc = np.zeros((40, 128), dtype=np.float32)
    scores = np.ones((40,), dtype=np.float32)
    metas = {i: ImageMeta(i, f"img_{i:02d}.jpg", 1) for i in range(1, n_imgs + 1)}
    feats = {i: ImageFeatures(kpts.copy(), desc.copy(), scores.copy(), 640, 480) for i in range(1, n_imgs + 1)}

    def _tvg(R_rel: np.ndarray) -> TwoViewGeometry:
        return TwoViewGeometry(
            config_type="CALIBRATED",
            E=np.eye(3), F=np.eye(3), H=np.eye(3),
            R=R_rel, t=np.array([1.0, 0.0, 0.0]),
            inlier_matches=np.zeros((0, 2), dtype=np.int32),
            inlier_mask=np.zeros((0,), dtype=bool),
            num_inliers=80, homography_inliers=0, median_tri_angle_deg=18.0,
        )

    th = np.radians(107.0)
    R_107 = np.array([[np.cos(th), 0.0, np.sin(th)], [0.0, 1.0, 0.0], [-np.sin(th), 0.0, np.cos(th)]])
    tvgs = {(1, 2): _tvg(R_107)}
    for k in (3, 4, 5, 6):
        tvgs[(1, k)] = _tvg(np.eye(3))
        tvgs[(2, k)] = _tvg(np.eye(3))

    mapper = IncrementalSfMMapper({1: cam}, metas, feats, tvgs)
    # 1. Seed triplet check rejects 107-deg corrupted (1, 2) and accepts clean (1, 3)
    assert not mapper._seed_pair_triplet_consistent(1, 2, R_107)
    assert mapper._seed_pair_triplet_consistent(1, 3, np.eye(3))

    # 2. Once >= 12 images are registered, corrupted init_pair[1] (img 2) is deregistered despite 40 obs
    mapper._init_pair = (1, 2)
    for i in range(1, n_imgs + 1):
        c = np.array([float(i - 7), 0.0, 0.0], dtype=np.float64)
        R_i = R_107 if i == 2 else np.eye(3)
        mapper.poses[i] = (R_i, -R_i @ c)
        mapper._mark_image_registered(i)
    for k in range(40):
        mapper._add_point3d(np.array([0.0, 0.0, 5.0]), [(i, k) for i in range(1, n_imgs + 1)])
    dereg = set()
    assert mapper._filter_bad_images(deregistered_once=dereg) == 1
    assert dereg == {2} and 2 not in mapper.poses and 1 in mapper.poses

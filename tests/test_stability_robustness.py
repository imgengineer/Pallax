"""Adversarial, degenerate, and edge-case regression tests for stability & robustness hardening.

Covers all 4 hardening waves:
  1. Geometry, cameras, SE(3), PnP, triangulation, two-view solvers, SIFT & matching
  2. Bundle adjustment, global SfM, rig extrinsics & reconstruction merging
  3. Dense MVS, stereo fusion, Poisson/Delaunay meshing, NNX models & checkpoints
  4. Pipeline, public API, COLMAP text/binary/PLY IO, SQLite database, dataloader & EXIF
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from pallax import api
from pallax.config import (
    BAConfig,
    FusionConfig,
    MVSConfig,
    MatchConfig,
    SiftConfig,
    TwoViewConfig,
)
from pallax.data.dataloader import _pillow_to_rgb_u8, decode_image_opencv, list_image_paths
from pallax.data.exif import wgs84_to_enu
from pallax.dense.fusion import fuse_dense_views, voxel_merge_point_cloud
from pallax.dense.meshing import (
    delaunay_surface_reconstruction,
    poisson_surface_reconstruction,
)
from pallax.dense.mvs.io import DiskLRUArrayCache
from pallax.dense.mvs.kernels import (
    _bilinear_sample_flat,
    _patchmatch_solve_view_core,
)
from pallax.dense.mvs.runner import DenseViewEstimate
from pallax.dense.mvs.view_selection import select_source_views_and_depth_ranges
from pallax.features.matching import match_descriptors
from pallax.features.sift import extract_sift_from_gray
from pallax.geometry.camera import (
    Camera,
    project_cam_points,
    unproject_pixels,
)
from pallax.geometry.pnp import estimate_absolute_pose
from pallax.geometry.se3 import (
    qvec_to_rotmat,
    qvec_to_rotmat_np,
    rodrigues_to_rotmat,
    rotmat_to_qvec,
    rotmat_to_qvec_np,
    rotmat_to_rodrigues,
)
from pallax.geometry.triangulation import (
    triangulate_and_filter_two_view,
    triangulate_multiview_dlt,
    triangulate_two_view_dlt,
)
from pallax.geometry.two_view.solvers import five_point_essential
from pallax.geometry.two_view.verify import estimate_two_view_geometry
from pallax.geometry.undistort import UndistortedView
from pallax.io.colmap import (
    Point3D,
    Reconstruction,
    RegisteredImage,
    read_cameras_binary,
    read_images_text,
    read_ply,
)
from pallax.io.database import (
    MAX_IMAGE_ID,
    ColmapDatabase,
    image_ids_to_pair_id,
    import_features_from_txt,
    keypoints_6_to_4,
    pair_id_to_image_ids,
)
from pallax.io.model_tools import (
    estimate_sim3_ransac,
    extract_colors_for_reconstruction,
    merge_reconstructions,
    transform_reconstruction,
    umeyama_sim3,
)
from pallax.nn.aliked import _preprocess_rgb_aliked
from pallax.nn.checkpoints import _StorageSpec, _tensor_from_storage
from pallax.nn.dino import _spatial_nms_keypoints, preprocess_rgb_for_dino
from pallax.nn.lightglue import (
    LightGlue,
    PretrainedLightGlueJAX,
    extract_mutual_matches_jax,
)
from pallax.nn.romav2 import (
    _prepare_rgb_host_for_gpu,
    merge_dense_matches_to_sfm_tracks,
)
from pallax.nn.superpoint import _preprocess_gray_for_superpoint
from pallax.pipeline import _atomic_write_text, _Frontend, _sanitize_json_value
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.solvers.global_sfm.positioning import solve_global_positions_gpu
from pallax.solvers.global_sfm.rotation_averaging import solve_global_rotations_gpu
from pallax.solvers.rig import (
    RigCameraSpec,
    RigSpec,
    estimate_rig_extrinsics_from_reconstruction,
)


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    # Exact geodesic angle for SO(3) without arccos(1 - eps) cancellation on FP32 matrices.
    chord = float(np.linalg.norm(R1 - R2)) / (2.0 * np.sqrt(2.0))
    return float(np.degrees(2.0 * np.arcsin(np.clip(chord, 0.0, 1.0))))


def _rodrigues_np(axis_angle: np.ndarray) -> np.ndarray:
    v = np.asarray(axis_angle, dtype=np.float64)
    theta = float(np.linalg.norm(v))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = v / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


# =============================================================================
# Wave 1: Geometry, Cameras & Features
# =============================================================================


@pytest.mark.parametrize(
    ("model", "params"),
    [
        ("FOV", np.array([500.0, 500.0, 320.0, 240.0, 0.9], dtype=np.float64)),
        ("FOV", np.array([500.0, 500.0, 320.0, 240.0, 1e-8], dtype=np.float64)),
        ("OPENCV_FISHEYE", np.array([400.0, 400.0, 320.0, 240.0, -0.05, 0.01, -0.002, 0.001], dtype=np.float64)),
        ("SIMPLE_RADIAL_FISHEYE", np.array([400.0, 320.0, 240.0, -0.08], dtype=np.float64)),
        ("RADIAL_FISHEYE", np.array([400.0, 320.0, 240.0, -0.08, 0.02], dtype=np.float64)),
        (
            "THIN_PRISM_FISHEYE",
            np.array([400.0, 400.0, 320.0, 240.0, -0.04, 0.01, 0.001, -0.001, 0.0, 0.0, 0.001, -0.001], dtype=np.float64),
        ),
    ],
)
def test_camera_wide_angle_projection_and_autodiff_finite(model: str, params: np.ndarray) -> None:
    cam = Camera(1, model, 640, 480, params)
    u = jnp.asarray(cam.to_unified(), dtype=jnp.float32)

    pts = jnp.array(
        [
            [0.0, 0.0, 1.0],       # optical axis (r = 0)
            [1e-6, -1e-6, 1.0],    # tiny r
            [2.0, 1.5, 0.5],       # wide angle
            [10.0, -8.0, 0.1],     # extreme grazing ray
            [0.3, -0.2, -1.0],     # behind camera
            [0.0, 0.0, 0.0],       # origin singularity
        ],
        dtype=jnp.float32,
    )
    proj = project_cam_points(pts, u)
    assert bool(jnp.all(jnp.isfinite(proj)))

    def _loss(p_cam: jnp.ndarray, u_p: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(project_cam_points(p_cam, u_p) ** 2)

    g_pts, g_u = jax.grad(_loss, argnums=(0, 1))(pts, u)
    assert bool(jnp.all(jnp.isfinite(g_pts)))
    assert bool(jnp.all(jnp.isfinite(g_u)))

    # Unprojection across center, corners, and far outside image bounds must stay finite
    pxs = jnp.array(
        [[320.0, 240.0], [0.0, 0.0], [640.0, 480.0], [-500.0, 1200.0], [320.0 + 1e-6, 240.0]],
        dtype=jnp.float32,
    )
    rays = unproject_pixels(pxs, u)
    assert bool(jnp.all(jnp.isfinite(rays)))


def test_se3_small_angle_pi_rotation_and_zero_quat_stability() -> None:
    test_rvecs = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([1e-9, -2e-9, 1e-9], dtype=np.float64),
        np.array([np.pi - 1e-6, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, np.pi, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, np.pi], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64) * (np.pi / np.sqrt(3.0)),
    ]
    for rv in test_rvecs:
        rv_j = jnp.asarray(rv, dtype=jnp.float32)
        R_j = rodrigues_to_rotmat(rv_j)
        R_np = np.asarray(R_j, dtype=np.float64)
        assert np.all(np.isfinite(R_np))
        np.testing.assert_allclose(R_np.T @ R_np, np.eye(3), atol=1e-4)
        assert abs(np.linalg.det(R_np) - 1.0) < 1e-4

        rv_back = np.asarray(rotmat_to_rodrigues(R_j), dtype=np.float64)
        assert np.all(np.isfinite(rv_back))
        R_rt = np.asarray(rodrigues_to_rotmat(jnp.asarray(rv_back, dtype=jnp.float32)), dtype=np.float64)
        assert _rot_err_deg(R_np, R_rt) < 1e-2

        q_j = rotmat_to_qvec(R_j)
        assert bool(jnp.all(jnp.isfinite(q_j)))
        R_q = np.asarray(qvec_to_rotmat(q_j), dtype=np.float64)
        assert _rot_err_deg(R_np, R_q) < 1e-2

        q_np = rotmat_to_qvec_np(R_np)
        assert np.all(np.isfinite(q_np))
        assert _rot_err_deg(R_np, qvec_to_rotmat_np(q_np)) < 1e-4

        # Autodiff at 0 and pi must stay finite
        g_rv = jax.grad(lambda x: jnp.sum(rodrigues_to_rotmat(x) ** 2))(rv_j)
        assert bool(jnp.all(jnp.isfinite(g_rv)))

    # Zero-norm quaternion fallback -> finite identity rotation
    R_zero_j = np.asarray(qvec_to_rotmat(jnp.zeros((4,), dtype=jnp.float32)))
    R_zero_np = qvec_to_rotmat_np(np.zeros((4,), dtype=np.float64))
    assert np.all(np.isfinite(R_zero_j)) and np.all(np.isfinite(R_zero_np))
    np.testing.assert_allclose(R_zero_j, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(R_zero_np, np.eye(3), atol=1e-5)


def test_pnp_utm_scale_coordinates_fp64_centering() -> None:
    rng = np.random.default_rng(42)
    cam = Camera(1, "PINHOLE", 800, 600, np.array([700.0, 700.0, 400.0, 300.0], dtype=np.float64))
    utm_origin = np.array([500_000.0, 4_500_000.0, 250.0], dtype=np.float64)
    pts_local = np.column_stack(
        [rng.uniform(-3.0, 3.0, 40), rng.uniform(-2.0, 2.0, 40), rng.uniform(5.0, 12.0, 40)]
    )
    pts_world = pts_local + utm_origin[None, :]

    R_gt = _rodrigues_np(np.array([0.12, -0.18, 0.07]))
    C_gt = utm_origin + np.array([0.5, -0.4, -1.0], dtype=np.float64)
    t_gt = -R_gt @ C_gt

    pts_cam = (R_gt @ pts_world.T).T + t_gt[None, :]
    K = cam.K_matrix()
    proj = (K @ pts_cam.T).T
    pts2d = proj[:, :2] / proj[:, 2:3]

    res = estimate_absolute_pose(pts2d, pts_world, cam)
    assert res.num_inliers >= 35
    assert _rot_err_deg(res.R, R_gt) < 0.2
    C_est = -res.R.T @ res.t
    assert np.linalg.norm(C_est - C_gt) < 0.05


def test_triangulation_zero_baseline_and_small_parallax_stability() -> None:
    R = jnp.eye(3, dtype=jnp.float32)
    t = jnp.zeros((3,), dtype=jnp.float32)
    uv = jnp.array([[0.1, -0.2], [0.0, 0.0], [0.5, 0.3]], dtype=jnp.float32)

    # Zero-baseline parallel rays are explicitly rejected as invalid in filter
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    u = jnp.asarray(cam.to_unified(), dtype=jnp.float32)
    px = uv * 500.0 + jnp.array([320.0, 240.0], dtype=jnp.float32)
    _X_out, mask_out, _err_out, _tri_deg = triangulate_and_filter_two_view(
        R, t, u, R, t, u, px, px, uv, uv, max_reproj_error=4.0, min_tri_angle_deg=1.5
    )
    assert int(jnp.sum(mask_out)) == 0

    # Small-parallax (~0.5 deg) two-view triangulation avoids FP32 cancellation via Lagrange cross-product
    X_gt = jnp.array([[0.2, -0.1, 20.0], [-1.0, 0.5, 30.0]], dtype=jnp.float32)
    t2 = jnp.array([-0.25, 0.0, 0.0], dtype=jnp.float32)
    uv1 = X_gt[:, :2] / X_gt[:, 2:3]
    X2 = X_gt + t2[None, :]
    uv2 = X2[:, :2] / X2[:, 2:3]
    X_est = triangulate_two_view_dlt(R, t, R, t2, uv1, uv2)
    assert bool(jnp.all(jnp.isfinite(X_est)))
    np.testing.assert_allclose(np.asarray(X_est), np.asarray(X_gt), atol=0.15)

    # Multi-view DLT with < 2 valid views cleanly returns NaN without crashing
    Rs = jnp.stack([R, R], axis=0)
    ts = jnp.stack([t, t2], axis=0)
    X_one = triangulate_multiview_dlt(Rs, ts, jnp.stack([uv1[0], uv2[0]], axis=0), jnp.array([1.0, 0.0], dtype=jnp.float32))
    assert not bool(jnp.all(jnp.isfinite(X_one)))
    X_ok = triangulate_multiview_dlt(Rs, ts, jnp.stack([uv1[0], uv2[0]], axis=0), jnp.array([1.0, 1.0], dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(X_ok)))
    np.testing.assert_allclose(np.asarray(X_ok), np.asarray(X_gt[0]), atol=0.2)


def test_five_point_degenerate_and_panoramic_two_view_rescue() -> None:
    # Degenerate identical/collinear 5-point pairs should never produce NaNs
    uv_deg = jnp.array(
        [[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0]], dtype=jnp.float32
    )
    Es, valid_mask = five_point_essential(uv_deg, uv_deg)
    assert bool(jnp.all(jnp.isfinite(Es)))
    assert valid_mask.shape == (10,)

    # Pure-rotation PANORAMIC pair -> verified cleanly with accurate homography & finite pose
    rng = np.random.default_rng(7)
    cam = Camera(1, "PINHOLE", 800, 600, np.array([650.0, 650.0, 400.0, 300.0], dtype=np.float64))
    K = cam.K_matrix()
    pts3d = np.column_stack(
        [rng.uniform(-2.0, 2.0, 90), rng.uniform(-1.5, 1.5, 90), rng.uniform(4.0, 10.0, 90)]
    )
    R_gt = _rodrigues_np(np.array([0.04, 0.14, -0.03]))
    p1_h = (K @ pts3d.T).T
    p1 = (p1_h[:, :2] / p1_h[:, 2:3]).astype(np.float32)
    p2_h = (K @ (R_gt @ pts3d.T)).T
    p2 = (p2_h[:, :2] / p2_h[:, 2:3]).astype(np.float32)
    matches = np.stack([np.arange(90, dtype=np.int32), np.arange(90, dtype=np.int32)], axis=-1)

    tvg = estimate_two_view_geometry(
        p1, p2, matches, cam, cam, config=TwoViewConfig(min_num_inliers=15)
    )
    assert tvg is not None
    assert tvg.config_type in ("PANORAMIC", "PLANAR_OR_PANORAMIC", "PLANAR")
    assert tvg.num_inliers >= 60
    assert tvg.H is not None and np.all(np.isfinite(tvg.H))
    if tvg.R is not None:
        assert np.all(np.isfinite(tvg.R))
        assert _rot_err_deg(tvg.R, R_gt) < 2.0


def test_sift_and_matching_empty_and_nan_inputs() -> None:
    # Constant and NaN-polluted grayscale arrays
    gray_nan = np.full((64, 64), 0.5, dtype=np.float32)
    gray_nan[10:20, 10:20] = np.nan
    gray_nan[30:35, 30:35] = np.inf
    feat = extract_sift_from_gray(gray_nan, config=SiftConfig(max_num_features=256))
    assert np.all(np.isfinite(feat.keypoints))
    assert np.all(np.isfinite(feat.descriptors))

    # Empty, single-row, and NaN descriptors in matcher
    empty = np.zeros((0, 128), dtype=np.float32)
    one = np.ones((1, 128), dtype=np.float32) / np.sqrt(128.0)
    assert match_descriptors(empty, one, config=MatchConfig()).shape == (0, 2)
    assert match_descriptors(one, empty, config=MatchConfig()).shape == (0, 2)

    bad = np.vstack([one, np.full((2, 128), np.nan, dtype=np.float32)])
    m = match_descriptors(bad, bad, config=MatchConfig(min_num_matches=1))
    assert m.ndim == 2 and m.shape[1] == 2
    assert np.all(m >= 0) and np.all(m < bad.shape[0])


# =============================================================================
# Wave 2: Bundle Adjustment, Global SfM, Rig & Model Tools
# =============================================================================


def test_bundle_adjustment_empty_noop_and_nan_priors() -> None:
    cam = Camera(1, "SIMPLE_RADIAL", 640, 480, np.array([550.0, 320.0, 240.0, 0.0], dtype=np.float64))
    Rs = np.stack([np.eye(3), np.eye(3)], axis=0)
    ts = np.array([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    pts3d = np.array([[0.0, 0.0, 5.0], [1.0, 0.5, 6.0]], dtype=np.float64)
    img_cam = np.array([0, 0], dtype=np.int32)

    # Empty M=0 observations should be a clean finite no-op
    res_empty = run_bundle_adjustment(
        Rs,
        ts,
        pts3d,
        [cam],
        img_cam,
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0, 2), dtype=np.float64),
        fixed_img_mask=np.array([True, False]),
        config=BAConfig(max_iterations=5),
    )
    assert np.all(np.isfinite(res_empty.Rs))
    assert np.all(np.isfinite(res_empty.ts))
    assert np.all(np.isfinite(res_empty.pts3d))

    # Behind-camera point + NaN pose prior must not pollute outputs with NaNs
    rng = np.random.default_rng(11)
    pts_ok = np.column_stack([rng.uniform(-1.5, 1.5, 20), rng.uniform(-1.0, 1.0, 20), rng.uniform(4.0, 8.0, 20)])
    pts_all = np.vstack([pts_ok, np.array([[0.0, 0.0, -2.0]])])  # last point behind camera
    K = cam.K_matrix()
    obs_i, obs_p, obs_xy = [], [], []
    for i_idx in range(2):
        for p_idx in range(pts_all.shape[0]):
            xc = Rs[i_idx] @ pts_all[p_idx] + ts[i_idx]
            z = xc[2] if abs(xc[2]) > 0.1 else 1.0
            uv = (K @ (xc / abs(z)))[:2]
            obs_i.append(i_idx)
            obs_p.append(p_idx)
            obs_xy.append(uv)
    priors = np.array([[np.nan, np.nan, np.nan], [1.0, 0.0, 0.0]], dtype=np.float64)
    prior_w = np.array([1.0, 1.0], dtype=np.float64)

    res = run_bundle_adjustment(
        Rs,
        ts,
        pts_all,
        [cam],
        img_cam,
        np.asarray(obs_i, dtype=np.int32),
        np.asarray(obs_p, dtype=np.int32),
        np.asarray(obs_xy, dtype=np.float64),
        fixed_img_mask=np.array([True, False]),
        pose_prior_positions=priors,
        pose_prior_weights=prior_w,
        config=BAConfig(max_iterations=8, refine_focal_length=False, refine_extra_params=False),
    )
    assert np.all(np.isfinite(res.Rs))
    assert np.all(np.isfinite(res.ts))
    assert np.all(np.isfinite(res.pts3d))
    assert np.all(np.isfinite(res.cam_unified))


def test_global_sfm_disconnected_rotations_and_zero_norm_positions() -> None:
    # Two disconnected components: (0-1) and (2-3)
    R01 = _rodrigues_np(np.array([0.0, 0.25, 0.0]))
    R23 = _rodrigues_np(np.array([0.2, -0.1, 0.15]))
    Rs_est = solve_global_rotations_gpu(
        num_nodes=4,
        edge_i=np.array([0, 2], dtype=np.int32),
        edge_j=np.array([1, 3], dtype=np.int32),
        R_ij=np.stack([R01, R23], axis=0),
        edge_weights=np.array([1.0, 1.0], dtype=np.float64),
        num_iters=15,
    )
    assert Rs_est.shape == (4, 3, 3) and np.all(np.isfinite(Rs_est))
    for k in range(4):
        np.testing.assert_allclose(Rs_est[k].T @ Rs_est[k], np.eye(3), atol=1e-4)
        assert abs(np.linalg.det(Rs_est[k]) - 1.0) < 1e-4
    # Relative rotation within each connected component must match
    assert _rot_err_deg(Rs_est[1] @ Rs_est[0].T, R01) < 1.0
    assert _rot_err_deg(Rs_est[3] @ Rs_est[2].T, R23) < 1.0

    # Global positions with zero-norm translation edge & NaN weight
    Rs_id = np.broadcast_to(np.eye(3, dtype=np.float64), (3, 3, 3)).copy()
    pos_est = solve_global_positions_gpu(
        num_nodes=3,
        edge_i=np.array([0, 1, 0], dtype=np.int32),
        edge_j=np.array([1, 2, 2], dtype=np.int32),
        Rs_global=Rs_id,
        t_ij=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float64),
        edge_weights=np.array([1.0, np.nan, 1.0], dtype=np.float64),
        num_iters=10,
    )
    assert pos_est.shape == (3, 3) and np.all(np.isfinite(pos_est))


def test_rig_extrinsics_non_identity_ref_and_unknown_sensor() -> None:
    cam1 = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    cam2 = Camera(2, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    R_ref = np.eye(3, dtype=np.float64)
    R_s2 = _rodrigues_np(np.array([0.0, 0.1, 0.0]))
    t_s2 = np.array([-0.2, 0.0, 0.0], dtype=np.float64)

    rec = Reconstruction(
        cameras={1: cam1, 2: cam2},
        images={
            1: RegisteredImage(1, "cam0/f001.jpg", 1, rotmat_to_qvec_np(R_ref), np.zeros(3), np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
            2: RegisteredImage(2, "cam1/f001.jpg", 2, rotmat_to_qvec_np(R_s2), t_s2, np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
        },
        points3D={},
    )
    # Non-identity ref prior + unknown cam2 (has_extrinsics=False)
    R_ref_nonid = _rodrigues_np(np.array([0.05, 0.0, 0.0]))
    rig = RigSpec(
        ref_camera_id=1,
        cameras=[
            RigCameraSpec(1, "cam0/", R_ref_nonid, np.array([0.1, 0.0, 0.0]), has_extrinsics=True),
            RigCameraSpec(2, "cam1/", np.eye(3), np.zeros(3), has_extrinsics=False),
        ],
    )
    est = estimate_rig_extrinsics_from_reconstruction(rec, [rig])
    assert len(est) == 1
    s1 = est[0].sensor_by_camera_id(1)
    s2 = est[0].sensor_by_camera_id(2)
    assert s1 is not None and s2 is not None
    # Reference sensor is normalized to identity; sensor 2 gets estimated extrinsics
    np.testing.assert_allclose(s1.rel_R, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(s1.rel_t, np.zeros(3), atol=1e-6)
    assert s2.has_extrinsics
    assert _rot_err_deg(s2.rel_R, R_s2) < 1e-3
    np.testing.assert_allclose(s2.rel_t, t_s2, atol=1e-5)


def test_model_tools_umeyama_ransac_and_merge_bijection() -> None:
    # Coincident points -> finite fallback without NaN
    pts_same = np.ones((5, 3), dtype=np.float64) * 3.0
    s_d, R_d, t_d = umeyama_sim3(pts_same, pts_same)
    assert np.isfinite(s_d) and np.all(np.isfinite(R_d)) and np.all(np.isfinite(t_d))

    # RANSAC with 40% gross outliers
    rng = np.random.default_rng(19)
    src = rng.uniform(-5.0, 5.0, size=(30, 3))
    s_gt = 2.3
    R_gt = _rodrigues_np(np.array([0.2, -0.3, 0.1]))
    t_gt = np.array([1.5, -2.0, 0.7], dtype=np.float64)
    dst = s_gt * (R_gt @ src.T).T + t_gt[None, :]
    dst[:12] += rng.uniform(-50.0, 50.0, size=(12, 3))
    s_e, R_e, t_e, inliers = estimate_sim3_ransac(src, dst, max_error=0.05, num_iters=200, seed=0)
    assert int(inliers.sum()) == 18
    assert abs(s_e - s_gt) < 1e-3
    assert _rot_err_deg(R_e, R_gt) < 0.1
    np.testing.assert_allclose(t_e, t_gt, atol=1e-3)

    # Merge two reconstructions with overlapping camera IDs and verify bijection
    cam_a = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    cam_b = Camera(1, "PINHOLE", 800, 600, np.array([600.0, 600.0, 400.0, 300.0], dtype=np.float64))
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rec1 = Reconstruction(
        cameras={1: cam_a},
        images={
            1: RegisteredImage(1, "a.jpg", 1, q0, np.array([0.0, 0.0, 0.0]), np.array([[10.0, 20.0]]), np.array([1], dtype=np.int64)),
            2: RegisteredImage(2, "shared1.jpg", 1, q0, np.array([1.0, 0.0, 0.0]), np.array([[11.0, 21.0]]), np.array([1], dtype=np.int64)),
            3: RegisteredImage(3, "shared2.jpg", 1, q0, np.array([0.0, 1.0, 0.0]), np.array([[12.0, 22.0]]), np.array([-1], dtype=np.int64)),
            4: RegisteredImage(4, "shared3.jpg", 1, q0, np.array([0.0, 0.0, 1.0]), np.array([[13.0, 23.0]]), np.array([-1], dtype=np.int64)),
        },
        points3D={
            1: Point3D(1, np.array([0.0, 0.0, 5.0]), np.array([255, 0, 0], dtype=np.uint8), 0.2, np.array([1, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32)),
        },
    )
    rec2 = Reconstruction(
        cameras={1: cam_b},
        images={
            1: RegisteredImage(1, "shared1.jpg", 1, q0, np.array([1.0, 0.0, 0.0]), np.array([[11.0, 21.0]]), np.array([1], dtype=np.int64)),
            2: RegisteredImage(2, "shared2.jpg", 1, q0, np.array([0.0, 1.0, 0.0]), np.array([[12.0, 22.0]]), np.array([1], dtype=np.int64)),
            3: RegisteredImage(3, "shared3.jpg", 1, q0, np.array([0.0, 0.0, 1.0]), np.array([[13.0, 23.0]]), np.array([-1], dtype=np.int64)),
            4: RegisteredImage(4, "b_only.jpg", 1, q0, np.array([2.0, 0.0, 0.0]), np.array([[14.0, 24.0]]), np.array([1], dtype=np.int64)),
        },
        points3D={
            1: Point3D(1, np.array([1.0, 0.0, 5.0]), np.array([0, 255, 0], dtype=np.uint8), 0.3, np.array([1, 2, 4], dtype=np.int32), np.array([0, 0, 0], dtype=np.int32)),
        },
    )
    merged = merge_reconstructions(rec1, rec2, max_align_error=0.1)
    assert merged is not None
    assert len(merged.images) == 5
    for im in merged.images.values():
        assert im.camera_id in merged.cameras
        for k_idx, pid in enumerate(im.point3D_ids.tolist()):
            if pid >= 0:
                assert pid in merged.points3D
                pt = merged.points3D[pid]
                assert any(int(ii) == im.image_id and int(ki) == k_idx for ii, ki in zip(pt.image_ids, pt.point2D_idxs))


# =============================================================================
# Wave 3: Dense MVS, Fusion, Meshing & NNX
# =============================================================================


def test_mvs_view_selection_zero_baseline_and_bilinear_precision() -> None:
    cam = Camera(1, "PINHOLE", 64, 48, np.array([50.0, 50.0, 32.0, 24.0], dtype=np.float64))
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rec = Reconstruction(
        cameras={1: cam},
        images={
            1: RegisteredImage(1, "v1.png", 1, q0, np.zeros(3), np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
            2: RegisteredImage(2, "v2.png", 1, q0, np.zeros(3), np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
        },
        points3D={
            1: Point3D(1, np.array([np.nan, 0.0, 5.0]), np.array([0, 0, 0], dtype=np.uint8), 0.0, np.array([1, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32)),
        },
    )
    views = {
        iid: UndistortedView(
            image_id=iid,
            name=f"v{iid}.png",
            rgb=np.zeros((48, 64, 3), dtype=np.uint8),
            gray=np.zeros((48, 64), dtype=np.float32),
            K=cam.K_matrix().astype(np.float32),
            R=np.eye(3, dtype=np.float32),
            t=np.zeros(3, dtype=np.float32),
            width=64,
            height=48,
        )
        for iid in (1, 2)
    }
    _src_map, depth_ranges = select_source_views_and_depth_ranges(rec, views, MVSConfig())
    for iid in (1, 2):
        d_lo, d_hi = depth_ranges[iid]
        assert np.isfinite(d_lo) and np.isfinite(d_hi) and 0.0 < d_lo < d_hi

    # Bilinear sampler at W=1, H=1 and W=5000 (FP32 precision boundary) + NaN coords
    img1 = jnp.array([0.42], dtype=jnp.float32)
    v1, ok1 = _bilinear_sample_flat(img1, 1, 1, jnp.array([0.0]), jnp.array([0.0]))
    assert bool(ok1[0]) and abs(float(v1[0]) - 0.42) < 1e-5

    w_big = 5000
    row = jnp.arange(w_big, dtype=jnp.float32)
    img_big = jnp.concatenate([row, row], axis=0)  # H=2, W=5000
    xs = jnp.array([4998.5, 4999.0, 4999.05, jnp.nan], dtype=jnp.float32)
    ys = jnp.array([0.5, 0.5, 0.5, 0.5], dtype=jnp.float32)
    vals, oks = _bilinear_sample_flat(img_big, 2, w_big, xs, ys)
    assert bool(jnp.all(jnp.isfinite(vals)))
    assert bool(oks[0]) and abs(float(vals[0]) - 4998.5) < 1e-2
    assert not bool(oks[2])  # out of bounds
    assert not bool(oks[3])  # NaN rejected


def test_mvs_patchmatch_nan_init_and_disk_lru_cache(tmp_path: Path) -> None:
    H, W = 16, 16
    rng = np.random.default_rng(3)
    ref_gray = jnp.asarray(rng.uniform(0.1, 0.9, size=(H, W)).astype(np.float32))
    src_grays_c = jnp.asarray((rng.uniform(0.1, 0.9, size=(2, H, W)) - 0.5).astype(np.float16))
    K = jnp.array([[50.0, 0.0, 8.0], [0.0, 50.0, 8.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    src_Ks = jnp.stack([K, K], axis=0)
    R_rels = jnp.stack([jnp.eye(3, dtype=jnp.float32), jnp.eye(3, dtype=jnp.float32)], axis=0)
    t_rels = jnp.array([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]], dtype=jnp.float32)

    init_d = np.full((H, W), 3.0, dtype=np.float32)
    init_d[0:4, 0:4] = np.nan
    init_d[4:8, 4:8] = np.inf
    init_n = np.zeros((H, W, 3), dtype=np.float32)  # degenerate zero normals
    init_n[0:4, 0:4, :] = np.nan

    d_out, n_out, c_out = _patchmatch_solve_view_core(
        ref_gray,
        K,
        src_grays_c,
        src_Ks,
        R_rels,
        t_rels,
        src_depths=None,
        init_depth=jnp.asarray(init_d),
        init_normal=jnp.asarray(init_n),
        d_min=1.0,
        d_max=10.0,
        sigma_spatial=2.0,
        sigma_color=0.2,
        geom_weight=0.0,
        geom_max_cost=1.0,
        key=jax.random.PRNGKey(0),
        num_iters=1,
        radius=1,
        step=1,
        top_k_views=2,
        use_geom=False,
    )
    d_np, n_np, c_np = np.asarray(d_out), np.asarray(n_out), np.asarray(c_out)
    assert np.all(np.isfinite(d_np)) and np.all((d_np >= 1.0) & (d_np <= 10.0))
    assert np.all(np.isfinite(n_np))
    assert np.allclose(np.linalg.norm(n_np, axis=-1), 1.0, atol=1e-3)
    assert np.all(np.isfinite(c_np))

    # DiskLRUArrayCache: overwrite stale file, dirty spill & reload, traversal guard
    cache_dir = tmp_path / "lru"
    with DiskLRUArrayCache(cache_dir, max_bytes=128) as cache:
        a1 = np.arange(32, dtype=np.float32)  # 128 bytes
        a2 = np.arange(32, 64, dtype=np.float32)
        cache.put("a", a1)
        cache.put("b", a2)  # evicts 'a' to disk
        assert (cache_dir / "a.npy").is_file()
        a1_new = a1 * 2.0
        cache.put("a", a1_new)  # overwrites 'a' -> removes stale disk file, evicts 'b'
        assert not (cache_dir / "a.npy").exists()
        np.testing.assert_array_equal(cache.get("b"), a2)
        np.testing.assert_array_equal(cache.get("a"), a1_new)
        with pytest.raises(ValueError):
            cache.put("../escape", a1)


def test_fusion_min_num_consistent_zero_and_extreme_voxel_coords() -> None:
    H, W = 8, 8
    cam = Camera(1, "PINHOLE", W, H, np.array([20.0, 20.0, 4.0, 4.0], dtype=np.float64))
    rgb = np.full((H, W, 3), 120, dtype=np.uint8)
    gray = np.full((H, W), 0.5, dtype=np.float32)
    views = {
        1: UndistortedView(1, "v1.png", rgb, gray, cam.K_matrix().astype(np.float32), np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), W, H),
        2: UndistortedView(2, "v2.png", rgb, gray, cam.K_matrix().astype(np.float32), np.eye(3, dtype=np.float32), np.array([-0.2, 0.0, 0.0], dtype=np.float32), W, H),
    }
    # View 1 has invalid depths everywhere (0 and NaN)
    d1 = np.zeros((H, W), dtype=np.float32)
    d1[:4, :] = np.nan
    n_ok = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H, W, 3)).copy()
    c_ok = np.zeros((H, W), dtype=np.float32)
    d2 = np.full((H, W), 5.0, dtype=np.float32)
    ests = {
        1: DenseViewEstimate(1, d1, n_ok, c_ok, 1.0, 10.0, [2]),
        2: DenseViewEstimate(2, d2, n_ok, c_ok, 1.0, 10.0, [1]),
    }
    # min_num_consistent=0 must STILL reject invalid reference pixels in view 1
    cloud = fuse_dense_views(
        views,
        ests,
        config=FusionConfig(min_num_consistent=0, voxel_size=0.0, max_reproj_error=4.0),
        verbose=False,
    )
    assert np.all(np.isfinite(cloud.xyz))
    assert cloud.xyz.shape[0] <= H * W  # only valid view 2 pixels, never view 1 invalid pixels

    # voxel_merge_point_cloud filters NaN, Inf, and int64-overflowing 1e30 coords
    xyz_bad = np.array(
        [
            [1.0, 2.0, 3.0],
            [1.01, 2.01, 3.01],
            [np.nan, 0.0, 0.0],
            [np.inf, 0.0, 0.0],
            [1e30, -1e30, 1e30],
        ],
        dtype=np.float32,
    )
    nrm_bad = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (5, 1))
    rgb_bad = np.full((5, 3), 200, dtype=np.uint8)
    sup_bad = np.ones((5,), dtype=np.int32)
    merged = voxel_merge_point_cloud(xyz_bad, nrm_bad, rgb_bad, sup_bad, voxel_size=0.1)
    assert merged.xyz.shape[0] == 1
    assert np.all(np.isfinite(merged.xyz)) and np.all(np.isfinite(merged.normals))
    assert merged.rgb.shape == (1, 3) and merged.support_views.shape == (1,)


def test_meshing_guards_and_delaunay_degenerate_recovery() -> None:
    pts = np.random.default_rng(5).uniform(-1.0, 1.0, size=(30, 3)).astype(np.float32)
    nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (30, 1))
    with pytest.raises(ValueError, match="grid_resolution"):
        poisson_surface_reconstruction(pts, nrms, grid_resolution=2)

    # All-zero normals are filtered out -> raises explicit ValueError (< 10 oriented points)
    with pytest.raises(ValueError, match="oriented points"):
        poisson_surface_reconstruction(pts, np.zeros_like(nrms), grid_resolution=16)

    # Coplanar + duplicate points + out-of-range point_cam_indices
    coplanar = np.zeros((20, 3), dtype=np.float32)
    coplanar[:, 0] = np.linspace(0.0, 1.0, 20)
    coplanar[:, 1] = np.sin(np.linspace(0.0, 3.0, 20))
    coplanar = np.vstack([coplanar, coplanar[:5]])  # duplicates
    cams = np.array([[0.5, 0.5, -2.0], [0.5, 0.5, 2.0]], dtype=np.float32)
    all_bad_pci = np.full((coplanar.shape[0],), 99, dtype=np.int32)
    with pytest.raises(ValueError, match="10 finite 3D points"):
        delaunay_surface_reconstruction(coplanar, cams, point_cam_indices=all_bad_pci)

    mixed_pci = np.zeros((coplanar.shape[0],), dtype=np.int32)
    mixed_pci[0] = 99
    mixed_pci[1] = -1
    mesh_del = delaunay_surface_reconstruction(coplanar, cams, point_cam_indices=mixed_pci)
    assert mesh_del.vertices.ndim == 2 and mesh_del.vertices.shape[1] == 3
    assert np.all(np.isfinite(mesh_del.vertices))


def test_lightglue_model_in_proj_and_empty_mutual_matches() -> None:
    D, H, L, n_heads = 64, 32, 2, 2
    head_dim = H // n_heads
    layers = {
        "s_wqkv_w": jnp.zeros((L, H, 3 * H), dtype=jnp.float32),
        "s_wqkv_b": jnp.zeros((L, 3 * H), dtype=jnp.float32),
        "s_out_w": jnp.zeros((L, H, H), dtype=jnp.float32),
        "s_out_b": jnp.zeros((L, H), dtype=jnp.float32),
        "s_ffn_w1": jnp.zeros((L, 2 * H, 2 * H), dtype=jnp.float32),
        "s_ffn_b1": jnp.zeros((L, 2 * H), dtype=jnp.float32),
        "s_ln_w": jnp.ones((L, 2 * H), dtype=jnp.float32),
        "s_ln_b": jnp.zeros((L, 2 * H), dtype=jnp.float32),
        "s_ffn_w2": jnp.zeros((L, 2 * H, H), dtype=jnp.float32),
        "s_ffn_b2": jnp.zeros((L, H), dtype=jnp.float32),
        "c_wq_w": jnp.zeros((L, H, H), dtype=jnp.float32),
        "c_wq_b": jnp.zeros((L, H), dtype=jnp.float32),
        "c_out_w": jnp.zeros((L, H, H), dtype=jnp.float32),
        "c_out_b": jnp.zeros((L, H), dtype=jnp.float32),
        "c_ffn_w1": jnp.zeros((L, 2 * H, 2 * H), dtype=jnp.float32),
        "c_ffn_b1": jnp.zeros((L, 2 * H), dtype=jnp.float32),
        "c_ln_w": jnp.ones((L, 2 * H), dtype=jnp.float32),
        "c_ln_b": jnp.zeros((L, 2 * H), dtype=jnp.float32),
        "c_ffn_w2": jnp.zeros((L, 2 * H, H), dtype=jnp.float32),
        "c_ffn_b2": jnp.zeros((L, H), dtype=jnp.float32),
    }
    params = {
        "pos_w": jnp.zeros((2, head_dim // 2), dtype=jnp.float32),
        "in_proj_w": jnp.zeros((D, H), dtype=jnp.float32),
        "in_proj_b": jnp.zeros((H,), dtype=jnp.float32),
        "final_proj_w": jnp.zeros((H, H), dtype=jnp.float32),
        "final_proj_b": jnp.zeros((H,), dtype=jnp.float32),
        "match_w": jnp.zeros((H, 1), dtype=jnp.float32),
        "match_b": jnp.zeros((1,), dtype=jnp.float32),
        "layers": layers,
    }
    lg = LightGlue(params, num_layers=L, num_heads=n_heads, hidden_size=H, use_fp16_tc=False)
    wrapper = PretrainedLightGlueJAX(model=lg, features="aliked")
    assert wrapper.input_dim == D
    assert wrapper.hidden_size == H

    idx0, keep0 = extract_mutual_matches_jax(
        jnp.zeros((1, 1), dtype=jnp.float32),
        jnp.zeros((0,), dtype=bool),
        jnp.zeros((0,), dtype=bool),
        0.1,
    )
    assert idx0.shape == (0,) and keep0.shape == (0,)


def test_checkpoints_broadcast_stride_oom_guard() -> None:
    spec = _StorageSpec("FloatStorage", "0", "cpu", 1)
    data_map = {("0", "FloatStorage"): np.array([1.0], dtype=np.float32)}
    with pytest.raises(ValueError, match="stride|size|limit|broadcast|exceeds|bytes|materialization"):
        _tensor_from_storage(spec, 0, (100_000, 100_000), (0, 0), data_map)


def test_nn_uint16_nan_preprocessing_and_dino_romav2_filtering() -> None:
    # uint16 midpoint (32768) should map near 0.5, NOT saturate to 1.0
    gray_u16 = np.full((32, 32), 32768, dtype=np.uint16)
    sp_arr, _sx, _sy = _preprocess_gray_for_superpoint(gray_u16, max_image_size=64)
    assert np.all(np.isfinite(sp_arr))
    assert 0.45 < float(np.mean(sp_arr)) < 0.55

    rgb_u16 = np.full((32, 32, 3), 32768, dtype=np.uint16)
    al_arr, _asx, _asy = _preprocess_rgb_aliked(rgb_u16, max_image_size=64)
    assert np.all(np.isfinite(al_arr))
    assert 0.45 < float(np.mean(al_arr)) < 0.55

    dino_arr = preprocess_rgb_for_dino(rgb_u16, max_image_size=64, patch_size=16)
    assert np.all(np.isfinite(dino_arr))

    roma_arr = _prepare_rgb_host_for_gpu(rgb_u16)
    assert np.all(np.isfinite(roma_arr))
    assert 0.45 < float(np.mean(roma_arr)) < 0.55

    # NaN float inputs sanitize cleanly
    rgb_nan = np.full((32, 32, 3), np.nan, dtype=np.float32)
    assert np.all(np.isfinite(_preprocess_gray_for_superpoint(rgb_nan[:, :, 0], 64)[0]))
    assert np.all(np.isfinite(_preprocess_rgb_aliked(rgb_nan, 64)[0]))
    assert np.all(np.isfinite(preprocess_rgb_for_dino(rgb_nan, 64, 16)))
    assert np.all(np.isfinite(_prepare_rgb_host_for_gpu(rgb_nan)))

    # DINO spatial NMS drops NaN coordinates/responses
    kpts = np.array([[10.0, 10.0], [np.nan, 20.0], [30.0, 30.0], [40.0, 40.0]], dtype=np.float32)
    resps = np.array([1.0, 5.0, np.nan, 0.5], dtype=np.float32)
    kept = _spatial_nms_keypoints(kpts, resps, radius_px=4.0)
    assert set(kept.tolist()) == {0, 3}

    # RoMaV2 track merger drops non-finite and extreme coordinates
    pair_corrs = {
        (1, 2): (
            np.array([[10.0, 10.0], [np.nan, 5.0], [1e20, 5.0], [20.0, 20.0]], dtype=np.float32),
            np.array([[11.0, 11.0], [6.0, 6.0], [7.0, 7.0], [21.0, 21.0]], dtype=np.float32),
            np.array([0.9, 0.8, 0.7, 0.95], dtype=np.float32),
        )
    }
    feats, matches = merge_dense_matches_to_sfm_tracks(
        pair_corrs, orig_sizes={1: (64, 64), 2: (64, 64)}, min_num_matches=1
    )
    assert (1, 2) in matches and matches[(1, 2)].shape == (2, 2)
    assert np.all(np.isfinite(feats[1].keypoints)) and np.all(np.isfinite(feats[2].keypoints))


# =============================================================================
# Wave 4: Pipeline, API, COLMAP IO, Database, Dataloader & EXIF
# =============================================================================


def test_api_uint16_scaling_and_missing_camera_validation() -> None:
    u16 = np.full((8, 8, 3), 32768, dtype=np.uint16)
    u8 = api._ensure_rgb_u8(u16)
    assert u8.dtype == np.uint8 and 126 <= int(u8[0, 0, 0]) <= 129
    gray = api._rgb_to_gray_f32(u16)
    assert gray.dtype == np.float32 and 0.48 < float(gray[0, 0]) < 0.52

    bad_f32 = np.full((8, 8, 3), np.nan, dtype=np.float32)
    assert np.all(np.isfinite(api._rgb_to_gray_f32(bad_f32)))
    assert api._ensure_rgb_u8(bad_f32).dtype == np.uint8

    # Missing camera_id in Reconstruction raises clear KeyError upfront
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    broken_rec = Reconstruction(
        cameras={},
        images={
            1: RegisteredImage(1, "a.png", 99, q0, np.zeros(3), np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
            2: RegisteredImage(2, "b.png", 99, q0, np.array([1.0, 0.0, 0.0]), np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)),
        },
        points3D={},
    )
    with pytest.raises(KeyError, match="camera"):
        api.bundle_adjust(broken_rec)
    with pytest.raises(KeyError, match="camera"):
        api.reconstruct_dense(broken_rec, {1: u8, 2: u8})


def test_pipeline_empty_frontend_json_sanitize_and_atomic_write(tmp_path: Path) -> None:
    fe = _Frontend(cameras={}, images={}, features={}, priors={}, match=MatchConfig())
    assert fe.mean_keypoints == 0.0

    dirty = {
        "nan": float("nan"),
        "inf": float("inf"),
        "np_nan": np.float32("nan"),
        "np_int": np.int64(7),
        "nested": [1.5, float("-inf"), {"ok": 2.0}],
    }
    clean = _sanitize_json_value(dirty)
    serialized = json.dumps(clean, allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["nan"] is None and parsed["inf"] is None and parsed["np_nan"] is None
    assert parsed["np_int"] == 7 and parsed["nested"][1] is None

    out = tmp_path / "report.json"
    _atomic_write_text(out, serialized)
    assert out.read_text(encoding="utf-8") == serialized
    assert list(tmp_path.glob(".*.tmp")) == []


def test_colmap_io_ply_oom_guard_and_corrupt_files(tmp_path: Path) -> None:
    # Binary PLY claiming 1 billion vertices with 12-byte body -> immediate ValueError (no OOM)
    bin_ply = tmp_path / "bomb_bin.ply"
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "element vertex 1000000000\n"
        "property float x\nproperty float y\nproperty float z\n"
        "end_header\n"
    ).encode("ascii")
    bin_ply.write_bytes(header + b"\x00" * 12)
    with pytest.raises(ValueError):
        read_ply(bin_ply)

    # ASCII PLY claiming 1 billion vertices with tiny body -> immediate ValueError
    asc_ply = tmp_path / "bomb_asc.ply"
    asc_ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1000000000\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError):
        read_ply(asc_ply)

    # Truncated binary cameras file claiming huge count -> ValueError
    bad_cams = tmp_path / "cameras.bin"
    bad_cams.write_bytes(struct.pack("<Q", 500_000))
    with pytest.raises(ValueError):
        read_cameras_binary(bad_cams)

    # Malformed images.txt with odd number of 2D point tokens -> ValueError
    bad_imgs = tmp_path / "images.txt"
    bad_imgs.write_text("1 1 0 0 0 0 0 0 1 a.jpg\n10.0 20.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_images_text(bad_imgs)


def test_database_validation_hardening(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        image_ids_to_pair_id(-1, 2)
    with pytest.raises(ValueError):
        image_ids_to_pair_id(MAX_IMAGE_ID, 1)
    with pytest.raises(ValueError):
        pair_id_to_image_ids(-10)
    with pytest.raises(ValueError):
        keypoints_6_to_4(np.zeros((3, 3), dtype=np.float32))

    db_path = tmp_path / "test.db"
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    with ColmapDatabase(db_path) as db:
        cid = db.add_camera(cam)
        i1 = db.add_image("a.jpg", cid)
        i2 = db.add_image("b.jpg", cid)

        with pytest.raises(ValueError):
            db.add_keypoints(i1, np.zeros((4, 3), dtype=np.float32))
        with pytest.raises(ValueError):
            db.add_keypoints(i1, np.array([[np.nan, 1.0, 1.0, 0.0]], dtype=np.float32))

        bad_desc = np.full((2, 128), np.nan, dtype=np.float32)
        with pytest.raises(ValueError, match="non-finite"):
            db.add_descriptors(i1, bad_desc)

        with pytest.raises(ValueError):
            db.add_matches(i1, i2, np.array([[-1, 0]], dtype=np.int32))
        with pytest.raises(ValueError):
            db.add_matches(i1, i2, np.array([0, 1], dtype=np.int32))

        # Inject corrupted blobs via raw SQL and verify readers raise clear ValueError
        pid = image_ids_to_pair_id(i1, i2)
        db.conn.execute(
            "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (pid, 5, 2, b"\x00" * 8),
        )
        with pytest.raises(ValueError, match="Corrupted matches blob"):
            db.read_all_matches()
        db.conn.execute("DELETE FROM matches")

        db.conn.execute(
            "INSERT OR REPLACE INTO two_view_geometries(pair_id, rows, cols, data, config, qvec, tvec) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, 1, 2, struct.pack("<2I", 0, 0), 2, b"\x00" * 16, b"\x00" * 24),
        )
        with pytest.raises(ValueError, match="Corrupted qvec blob"):
            db.read_all_two_view_geometries()
        db.conn.execute("DELETE FROM two_view_geometries")

        db.conn.execute("UPDATE cameras SET params = ? WHERE camera_id = ?", (b"\x00" * 8, cid))
        with pytest.raises(ValueError, match="Corrupted camera params blob"):
            db.read_cameras()

    # import_features_from_txt with malformed 3-col keypoint file -> ValueError
    img_dir = tmp_path / "imgs"
    imp_dir = tmp_path / "imp"
    img_dir.mkdir()
    imp_dir.mkdir()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(img_dir / "im0.png")
    (imp_dir / "im0.png.txt").write_text("1 0\n1.0 2.0 3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid keypoint column count"):
        import_features_from_txt(tmp_path / "imp.db", img_dir, imp_dir)


def test_model_tools_reflection_rejection_and_extract_colors(tmp_path: Path) -> None:
    cam = Camera(1, "PINHOLE", 16, 16, np.array([20.0, 20.0, 8.0, 8.0], dtype=np.float64))
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rec = Reconstruction(
        cameras={1: cam},
        images={
            1: RegisteredImage(
                1,
                "ok16.png",
                1,
                q0,
                np.zeros(3),
                np.array([[8.0, 8.0], [np.nan, 4.0]], dtype=np.float64),
                np.array([1, 2], dtype=np.int64),
            ),
            2: RegisteredImage(
                2,
                "corrupt.png",
                1,
                q0,
                np.array([1.0, 0.0, 0.0]),
                np.array([[8.0, 8.0]], dtype=np.float64),
                np.array([1], dtype=np.int64),
            ),
        },
        points3D={
            1: Point3D(1, np.array([0.0, 0.0, 5.0]), np.array([0, 0, 0], dtype=np.uint8), 0.1, np.array([1, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32)),
            2: Point3D(2, np.array([1.0, 0.0, 5.0]), np.array([0, 0, 0], dtype=np.uint8), 0.1, np.array([1], dtype=np.int32), np.array([1], dtype=np.int32)),
        },
    )

    # Reflection matrix (det < 0) and singular matrix rejected in both directions
    refl = np.diag([-1.0, 1.0, 1.0, 1.0])
    sing = np.zeros((4, 4), dtype=np.float64)
    sing[3, 3] = 1.0
    for bad_T in (refl, sing):
        for inv_flag in (False, True):
            with pytest.raises(ValueError):
                transform_reconstruction(rec, bad_T, is_inverse=inv_flag)

    # 16-bit PNG + 0-byte corrupt PNG + NaN keypoint -> extracts scaled color cleanly
    img_dir = tmp_path / "color_imgs"
    img_dir.mkdir()
    Image.fromarray(np.full((16, 16), 32768, dtype=np.uint16)).save(img_dir / "ok16.png")
    (img_dir / "corrupt.png").write_bytes(b"")
    colored = extract_colors_for_reconstruction(rec, img_dir)
    assert 125 <= int(colored.points3D[1].rgb[0]) <= 130


def test_dataloader_appledouble_16bit_corrupt_and_exif_wgs84(tmp_path: Path) -> None:
    img_dir = tmp_path / "dl"
    img_dir.mkdir()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(img_dir / "good.png")
    (img_dir / "._good.png").write_bytes(b"macOS resource fork junk")
    found = list_image_paths(img_dir)
    assert [p.name for p in found] == ["good.png"]

    # 16-bit Pillow image scales to ~128 instead of clipping to 255
    im16 = Image.fromarray(np.full((8, 8), 32768, dtype=np.uint16))
    rgb8_im = _pillow_to_rgb_u8(im16)
    rgb8 = np.asarray(rgb8_im)
    assert rgb8.shape == (8, 8, 3) and rgb8.dtype == np.uint8
    assert 125 <= int(rgb8[0, 0, 0]) <= 130

    # 0-byte corrupt image raises clean ValueError
    corrupt = tmp_path / "empty.jpg"
    corrupt.write_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_opencv(corrupt)

    # wgs84_to_enu edge cases: empty (0, 3), 1D (3,), non-finite origin, leading-NaN row 0
    assert wgs84_to_enu(np.zeros((0, 3), dtype=np.float64)).shape == (0, 3)
    single = wgs84_to_enu(np.array([25.0, 121.5, 10.0], dtype=np.float64))
    assert single.shape == (3,) and np.allclose(single, 0.0, atol=1e-6)
    with pytest.raises(ValueError):
        wgs84_to_enu(
            np.array([[25.0, 121.5, 10.0]], dtype=np.float64),
            origin_lat_lon_alt=np.array([np.nan, 121.5, 10.0]),
        )
    lla_nan0 = np.array(
        [[np.nan, np.nan, np.nan], [25.0, 121.5, 10.0], [25.001, 121.5, 10.0]],
        dtype=np.float64,
    )
    enu = wgs84_to_enu(lla_nan0)
    assert enu.shape == (3, 3)
    assert np.all(np.isfinite(enu[1:]))
    assert np.allclose(enu[1], 0.0, atol=1e-6)
    assert enu[2, 1] > 100.0  # ~111m north

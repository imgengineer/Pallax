"""Unit tests for FP64 homography refinement, Malis-Vargas decomposition, and planar Global SfM."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera
from pallax.config import TwoViewConfig
from pallax.features import ImageFeatures
from pallax.geometry import rodrigues_to_rotmat, rotation_angle_rad
from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper
from pallax.io.model_tools import umeyama_sim3
from pallax.solvers.sfm import ImageMeta
from pallax.geometry.two_view import (
    TwoViewGeometry,
    decompose_homography_matrix,
    refine_homography_fp64,
    verify_image_pairs_batch,
)


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(math.degrees(math.acos(float(np.clip(0.5 * (np.trace(R1 @ R2.T) - 1.0), -1.0, 1.0)))))


def _make_pose_look_at(C: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = (target - C) / np.linalg.norm(target - C)
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=0)
    t = -R @ C
    return R, t


def _project_pinhole(pts3d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xc = (R @ pts3d.T).T + t[None, :]
    uv = xc[:, :2] / xc[:, 2:3]
    px = np.column_stack([K[0, 0] * uv[:, 0] + K[0, 2], K[1, 1] * uv[:, 1] + K[1, 2]])
    return px, uv, xc[:, 2]


def test_homography_refine_and_malis_vargas_decomposition():
    """FP64 H refinement + Malis-Vargas SVD recovers accurate R, t on planar and pure-rotation pairs."""
    rng = np.random.default_rng(123)
    f = 1200.0
    cx, cy = 800.0, 600.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 1. Planar scene: Z = 5.0 plane seen from two views
    pts = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, size=180),
            rng.uniform(-1.5, 1.5, size=180),
            np.full(180, 5.0),
        ]
    )
    R1, t1 = _make_pose_look_at(np.array([-0.8, 0.1, 0.0]), np.array([0.0, 0.0, 5.0]))
    R2, t2 = _make_pose_look_at(np.array([0.9, -0.15, 0.25]), np.array([0.0, 0.0, 5.0]))
    R_gt = R2 @ R1.T
    t_gt = t2 - R_gt @ t1
    t_gt_u = t_gt / np.linalg.norm(t_gt)

    px1, uv1, _ = _project_pinhole(pts, R1, t1, K)
    px2, uv2, _ = _project_pinhole(pts, R2, t2, K)
    px1_n = px1 + rng.normal(0.0, 0.3, size=px1.shape)
    px2_n = px2 + rng.normal(0.0, 0.3, size=px2.shape)
    uv1_n = np.column_stack([(px1_n[:, 0] - cx) / f, (px1_n[:, 1] - cy) / f])
    uv2_n = np.column_stack([(px2_n[:, 0] - cx) / f, (px2_n[:, 1] - cy) / f])

    # Exact plane equation in cam1: n_cam1^T X1 = d_cam1 > 0
    X1 = (R1 @ pts.T).T + t1[None, :]
    n_c1 = R1[:, 2]  # unit normal along world +Z in cam1
    d_c1 = float(np.mean(X1 @ n_c1))
    if d_c1 < 0.0:
        n_c1 = -n_c1
        d_c1 = -d_c1
    H_norm_true = R_gt + np.outer(t_gt, n_c1) / d_c1
    H_norm_pert = H_norm_true + rng.normal(0.0, 1.5e-3, size=(3, 3))
    H_pert = K @ H_norm_pert @ np.linalg.inv(K)
    H_ref = refine_homography_fp64(H_pert, px1_n, px2_n, max_err_px=4.0)

    cands = decompose_homography_matrix(H_ref, K, K, uv1_n, uv2_n, is_panoramic=False)
    assert 1 <= len(cands) <= 2
    best_r_err = min(_rot_err_deg(R_c, R_gt) for R_c, _t_c, _n in cands)
    best_t_err = min(
        math.degrees(math.acos(float(np.clip(np.dot(t_c, t_gt_u), -1.0, 1.0))))
        for _R_c, t_c, _n in cands
    )
    assert best_r_err < 0.1, f"Expected planar R err < 0.1 deg, got {best_r_err:.4f}"
    assert best_t_err < 0.2, f"Expected planar t err < 0.2 deg, got {best_t_err:.4f}"

    # 2. Pure rotation (panoramic) pair
    pts_3d = np.column_stack(
        [
            rng.uniform(-3.0, 3.0, size=180),
            rng.uniform(-2.0, 2.0, size=180),
            rng.uniform(4.0, 10.0, size=180),
        ]
    )
    R_rot = np.asarray(rodrigues_to_rotmat(jnp.array([0.04, 0.18, -0.03])), dtype=np.float64)
    px1_r, _uv1_r, _ = _project_pinhole(pts_3d, np.eye(3), np.zeros(3), K)
    px2_r, _uv2_r, _ = _project_pinhole(pts_3d, R_rot, np.zeros(3), K)
    px1_rn = px1_r + rng.normal(0.0, 0.2, size=px1_r.shape)
    px2_rn = px2_r + rng.normal(0.0, 0.2, size=px2_r.shape)
    uv1_rn = np.column_stack([(px1_rn[:, 0] - cx) / f, (px1_rn[:, 1] - cy) / f])
    uv2_rn = np.column_stack([(px2_rn[:, 0] - cx) / f, (px2_rn[:, 1] - cy) / f])
    H_rot = refine_homography_fp64(K @ R_rot @ np.linalg.inv(K), px1_rn, px2_rn, max_err_px=4.0)
    cands_rot = decompose_homography_matrix(H_rot, K, K, uv1_rn, uv2_rn, is_panoramic=True)
    assert len(cands_rot) == 1
    assert _rot_err_deg(cands_rot[0][0], R_rot) < 0.05
    assert np.allclose(cands_rot[0][1], np.zeros(3))


def test_two_view_planar_and_panoramic_pose_recovery():
    """verify_image_pairs_batch refines H and recovers accurate poses for PLANAR and PANORAMIC pairs."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(77)
    w, h, f = 1600, 1200, 1200.0
    cx, cy = 800.0, 600.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = Camera(1, "PINHOLE", w, h, np.array([f, f, cx, cy]), prior_focal_length=True)

    # Pair (1, 2): pure planar wall
    pts_plane = np.column_stack(
        [rng.uniform(-2.0, 2.0, 180), rng.uniform(-1.5, 1.5, 180), np.full(180, 5.0)]
    )
    R1, t1 = _make_pose_look_at(np.array([-0.7, 0.0, 0.0]), np.array([0.0, 0.0, 5.0]))
    R2, t2 = _make_pose_look_at(np.array([0.8, 0.1, 0.2]), np.array([0.0, 0.0, 5.0]))
    R12_gt = R2 @ R1.T
    px1, _, _ = _project_pinhole(pts_plane, R1, t1, K)
    px2, _, _ = _project_pinhole(pts_plane, R2, t2, K)
    px1 += rng.normal(0.0, 0.2, px1.shape)
    px2 += rng.normal(0.0, 0.2, px2.shape)

    # Pair (3, 4): pure rotation (panoramic)
    pts_3d = np.column_stack(
        [rng.uniform(-3.0, 3.0, 180), rng.uniform(-2.0, 2.0, 180), rng.uniform(4.0, 10.0, 180)]
    )
    R3 = np.eye(3, dtype=np.float64)
    R4 = np.asarray(rodrigues_to_rotmat(jnp.array([0.03, 0.16, -0.02])), dtype=np.float64)
    px3, _, _ = _project_pinhole(pts_3d, R3, np.zeros(3), K)
    px4, _, _ = _project_pinhole(pts_3d, R4, np.zeros(3), K)
    px3 += rng.normal(0.0, 0.2, px3.shape)
    px4 += rng.normal(0.0, 0.2, px4.shape)

    def _feat(xy):
        n = xy.shape[0]
        kp = np.column_stack([xy, np.full(n, 2.0), np.zeros(n)]).astype(np.float32)
        return ImageFeatures(kp, np.zeros((n, 128), np.float32), np.ones(n, np.float32), w, h)

    feats = {1: _feat(px1), 2: _feat(px2), 3: _feat(px3), 4: _feat(px4)}
    metas = {i: ImageMeta(i, f"im{i}.jpg", 1, None) for i in (1, 2, 3, 4)}
    m12 = np.column_stack([np.arange(180), np.arange(180)]).astype(np.int32)
    raw_matches = {(1, 2): m12, (3, 4): m12}
    cfg = TwoViewConfig(num_ransac_iters=512, max_epipolar_error=4.0, max_homography_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0)
    tvgs = verify_image_pairs_batch(feats, raw_matches, {1: cam}, metas, config=cfg)

    assert (1, 2) in tvgs
    assert tvgs[(1, 2)].config_type == "PLANAR"
    assert _rot_err_deg(tvgs[(1, 2)].R, R12_gt) < 0.5

    assert (3, 4) in tvgs
    assert tvgs[(3, 4)].config_type in ("PANORAMIC", "PLANAR_OR_PANORAMIC")
    assert _rot_err_deg(tvgs[(3, 4)].R, R4 @ R3.T) < 0.5


def test_planar_cheirality_beats_degenerate_essential():
    """Cheirality scoring picks exact H pose over degenerate R~I Essential on pure planes."""
    from pallax.geometry.two_view.homography import (
        _refine_and_recover_planar_pose,
        _score_pose_epipolar_cheirality,
    )

    rng = np.random.default_rng(77)
    f, cx, cy = 1200.0, 800.0, 600.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_plane = np.column_stack(
        [rng.uniform(-2.0, 2.0, 180), rng.uniform(-1.5, 1.5, 180), np.full(180, 5.0)]
    )
    R1, t1 = _make_pose_look_at(np.array([-0.7, 0.0, 0.0]), np.array([0.0, 0.0, 5.0]))
    R2, t2 = _make_pose_look_at(np.array([0.8, 0.1, 0.2]), np.array([0.0, 0.0, 5.0]))
    R12_gt = R2 @ R1.T
    t12_gt = t2 - R12_gt @ t1
    t12_gt_u = t12_gt / np.linalg.norm(t12_gt)

    px1, _, _ = _project_pinhole(pts_plane, R1, t1, K)
    px2, _, _ = _project_pinhole(pts_plane, R2, t2, K)
    px1 += rng.normal(0.0, 0.2, px1.shape)
    px2 += rng.normal(0.0, 0.2, px2.shape)
    uv1 = np.column_stack([(px1[:, 0] - cx) / f, (px1[:, 1] - cy) / f])
    uv2 = np.column_stack([(px2[:, 0] - cx) / f, (px2[:, 1] - cy) / f])

    # Positive-depth ground truth must score all 180 points; negated translation (behind camera) must score 0
    n_pos, _, _, _, _, tri_pos = _score_pose_epipolar_cheirality(R12_gt, t12_gt_u, K, K, uv1, uv2, px1, px2, 4.0)
    n_neg, _, _, _, _, _ = _score_pose_epipolar_cheirality(R12_gt, -t12_gt_u, K, K, uv1, uv2, px1, px2, 4.0)
    assert n_pos == 180 and tri_pos > 10.0
    assert n_neg == 0

    # Simulate degenerate planar E (R~I, t~[0,0,-1], 120/180 inliers, med_tri=1.17 deg) classified PANORAMIC
    X1 = (R1 @ pts_plane.T).T + t1[None, :]
    n_c1 = R1[:, 2]
    d_c1 = float(np.mean(X1 @ n_c1))
    if d_c1 < 0.0:
        n_c1, d_c1 = -n_c1, -d_c1
    H_init = K @ (R12_gt + np.outer(t12_gt, n_c1) / d_c1) @ np.linalg.inv(K)
    R_deg = np.eye(3, dtype=np.float64)
    t_deg = np.array([0.01356, 0.01021, -0.99986], dtype=np.float64)
    t_deg /= np.linalg.norm(t_deg)
    deg_mask = np.zeros(180, dtype=bool)
    deg_mask[:120] = True

    _, R_rec, t_rec, _, _, mask_rec, tri_rec = _refine_and_recover_planar_pose(
        "PANORAMIC",
        H_init,
        R_deg,
        t_deg,
        np.eye(3),
        np.eye(3),
        K,
        K,
        uv1,
        uv2,
        4.0,
        4.0,
        inlier_mask=deg_mask,
        med_tri_deg=1.17,
    )
    assert _rot_err_deg(R_rec, R12_gt) < 0.1
    assert math.degrees(math.acos(float(np.clip(np.dot(t_rec, t12_gt_u), -1.0, 1.0)))) < 0.2
    assert mask_rec is not None and int(np.sum(mask_rec)) == 180
    assert tri_rec > 10.0


def test_global_sfm_planar_subcluster_rotation_averaging():
    """Confidence-weighted PLANAR edges eliminate sub-cluster drift and attach planar-only view 8."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(2026)
    w, h, f = 1600, 1200, 1200.0
    cx, cy = 800.0, 600.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = Camera(1, "PINHOLE", w, h, np.array([f, f, cx, cy]), prior_focal_length=True)

    # Room A (3D cloud) + White-Wall Sub-cluster B (dominant plane z = 6.0)
    pts_room = np.column_stack(
        [
            rng.uniform(-2.5, 1.5, 160),
            rng.uniform(-1.5, 1.5, 160),
            rng.uniform(3.0, 7.0, 160),
        ]
    )
    pts_wall = np.column_stack(
        [
            rng.uniform(0.0, 4.5, 160),
            rng.uniform(-1.5, 1.5, 160),
            np.full(160, 6.0),
        ]
    )
    all_pts = np.vstack([pts_room, pts_wall])  # 0..159 room, 160..319 wall

    cam_centers = {
        1: np.array([-2.2, 0.1, 0.0]),
        2: np.array([-1.4, -0.2, 0.3]),
        3: np.array([-0.6, 0.25, 0.0]),
        4: np.array([0.2, -0.1, 0.2]),
        5: np.array([1.2, 0.1, 0.0]),
        6: np.array([2.0, -0.15, 0.2]),
        7: np.array([2.8, 0.2, 0.0]),
        8: np.array([3.6, -0.1, 0.25]),
    }
    cam_targets = {
        1: np.array([-0.6, 0.0, 5.0]),
        2: np.array([-0.4, 0.0, 5.0]),
        3: np.array([0.0, 0.0, 5.0]),
        4: np.array([0.6, 0.0, 5.5]),
        5: np.array([1.8, 0.0, 6.0]),
        6: np.array([2.1, 0.0, 6.0]),
        7: np.array([2.5, 0.0, 6.0]),
        8: np.array([2.8, 0.0, 6.0]),
    }
    poses_gt = {}
    feats = {}
    metas = {}
    vis_maps = {}
    for iid in range(1, 9):
        R_g, t_g = _make_pose_look_at(cam_centers[iid], cam_targets[iid])
        poses_gt[iid] = (R_g, t_g, cam_centers[iid])
        px, _uv, z = _project_pinhole(all_pts, R_g, t_g, K)
        vis = np.nonzero(
            (z > 0.5) & (px[:, 0] > 20) & (px[:, 0] < w - 20) & (px[:, 1] > 20) & (px[:, 1] < h - 20)
        )[0]
        # Views 5..8 see only wall points (+ tiny shared room overlap for bridge views 5, 6)
        if iid in (7, 8):
            vis = vis[vis >= 160]
        elif iid in (5, 6):
            room_v = vis[vis < 160][:25]
            wall_v = vis[vis >= 160]
            vis = np.concatenate([room_v, wall_v])
        xy = px[vis] + rng.normal(0.0, 0.15, size=(vis.shape[0], 2))
        kp = np.column_stack([xy, np.full(vis.shape[0], 2.0), np.zeros(vis.shape[0])]).astype(np.float32)
        feats[iid] = ImageFeatures(kp, np.zeros((vis.shape[0], 128), np.float32), np.ones(vis.shape[0], np.float32), w, h)
        metas[iid] = ImageMeta(iid, f"im_{iid:02d}.jpg", 1, None)
        vis_maps[iid] = {int(p): k for k, p in enumerate(vis)}

    def _make_tvg(i: int, j: int, cfg_type: str, R_override=None, wall_only=False) -> TwoViewGeometry:
        shared = sorted(set(vis_maps[i]) & set(vis_maps[j]))
        if wall_only:
            shared = [p for p in shared if p >= 160]
        m = np.array([[vis_maps[i][p], vis_maps[j][p]] for p in shared], dtype=np.int32)
        R1, t1, _ = poses_gt[i]
        R2, t2, _ = poses_gt[j]
        R_rel = R2 @ R1.T
        t_rel = t2 - R_rel @ t1
        t_u = t_rel / max(float(np.linalg.norm(t_rel)), 1e-12)
        # Exact plane homography for Z = 6.0 plane
        n_c1 = R1[:, 2]
        X1_w = (R1 @ pts_wall.T).T + t1[None, :]
        d_c1 = float(np.mean(X1_w @ n_c1))
        if d_c1 < 0.0:
            n_c1, d_c1 = -n_c1, -d_c1
        H = K @ (R_rel + np.outer(t_rel, n_c1) / d_c1) @ np.linalg.inv(K)
        R_use = R_rel if R_override is None else R_override
        tx = np.array([[0, -t_u[2], t_u[1]], [t_u[2], 0, -t_u[0]], [-t_u[1], t_u[0], 0]], dtype=np.float64)
        E = tx @ R_use
        F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
        return TwoViewGeometry(
            config_type=cfg_type,
            E=E,
            F=F,
            H=H,
            R=R_use,
            t=t_u,
            inlier_matches=m,
            inlier_mask=np.ones(len(m), dtype=bool),
            num_inliers=len(m),
            homography_inliers=len([p for p in shared if p >= 160]),
            median_tri_angle_deg=12.0,
        )

    tvgs = {}
    # Room A: strong CALIBRATED clique (1, 2, 3, 4)
    for i in (1, 2, 3, 4):
        for j in (1, 2, 3, 4):
            if i < j:
                tvgs[(i, j)] = _make_tvg(i, j, "CALIBRATED")
    # Weak clean bridge (4, 5) + weak poisoned 10-deg bridge (3, 6) + (4, 6) clean so B links weakly
    R_poison = np.asarray(rodrigues_to_rotmat(jnp.array([0.08, 0.14, 0.06])), dtype=np.float64)
    tvgs[(4, 5)] = _make_tvg(4, 5, "CALIBRATED")
    tvgs[(3, 6)] = _make_tvg(3, 6, "CALIBRATED", R_override=R_poison @ (poses_gt[6][0] @ poses_gt[3][0].T))
    tvgs[(4, 6)] = _make_tvg(4, 6, "CALIBRATED", R_override=np.asarray(rodrigues_to_rotmat(jnp.array([0.06, -0.05, 0.03])), np.float64) @ (poses_gt[6][0] @ poses_gt[4][0].T))
    # Sub-cluster B internal edges: ALL PLANAR (with deliberately corrupted E rotation so H must supply the true pose!)
    R_bad_e = np.asarray(rodrigues_to_rotmat(jnp.array([0.2, -0.15, 0.1])), dtype=np.float64)
    for i in (5, 6, 7, 8):
        for j in (5, 6, 7, 8):
            if i < j:
                tvgs[(i, j)] = _make_tvg(
                    i,
                    j,
                    "PLANAR",
                    R_override=R_bad_e @ (poses_gt[j][0] @ poses_gt[i][0].T),
                    wall_only=True,
                )

    def _eval(use_planar: bool):
        gmapper = GlobalSfMMapper(
            {1: cam},
            metas,
            feats,
            tvgs,
            config=GlobalSfMConfig(use_planar_rotations=use_planar),
        )
        rec = gmapper.reconstruct_all(verbose=False)[0]
        ids = sorted(rec.images.keys())
        c_est = np.stack([rec.images[i].camera_center() for i in ids], axis=0)
        c_gt = np.stack([poses_gt[i][2] for i in ids], axis=0)
        _s, R_al, _t = umeyama_sim3(c_est, c_gt)
        max_rot = max(
            float(jnp.degrees(rotation_angle_rad(jnp.asarray(rec.images[i].R() @ R_al.T), jnp.asarray(poses_gt[i][0]))))
            for i in ids
        )
        return len(ids), max_rot

    n_off, rot_off = _eval(False)
    n_on, rot_on = _eval(True)
    assert n_off == 6, f"Expected views 7 & 8 missing without planar edges, got n={n_off}, max_rot={rot_off:.3f}"
    assert n_on == 8 and rot_on < 0.35, f"Expected 8/8 and <0.35 deg with planar edges, got n={n_on}, max_rot={rot_on:.3f}"


def test_global_sfm_planar_dual_bridge_cannot_cascade_split():
    """Tier-1 global rotation gating prevents dual planar homographies from splitting two halves."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(4242)
    w, h, f = 1600, 1200, 1200.0
    cx, cy = 800.0, 600.0
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = Camera(1, "PINHOLE", w, h, np.array([f, f, cx, cy]), prior_focal_length=True)

    # Two 3D room halves viewing a shared wall (z = 6.0) from asymmetric oblique viewpoints
    # so cross-cut planar homographies exhibit a genuine (>25 deg) cheirality-positive dual!
    pts_a = np.column_stack([rng.uniform(-2.5, 0.5, 100), rng.uniform(-1.2, 1.2, 100), rng.uniform(3.5, 6.5, 100)])
    pts_b = np.column_stack([rng.uniform(-0.5, 2.5, 100), rng.uniform(-1.2, 1.2, 100), rng.uniform(3.5, 6.5, 100)])
    pts_wall = np.column_stack([rng.uniform(-1.2, 1.2, 140), rng.uniform(-1.0, 1.0, 140), np.full(140, 6.0)])
    all_pts = np.vstack([pts_a, pts_b, pts_wall])

    centers = {
        1: np.array([-2.2, 0.1, 0.6]),
        2: np.array([-1.9, -0.1, 0.9]),
        3: np.array([-1.5, 0.2, 1.2]),
        4: np.array([-1.1, -0.15, 1.5]),
        5: np.array([1.2, 0.15, 2.5]),
        6: np.array([1.6, -0.2, 2.7]),
        7: np.array([2.0, 0.1, 2.9]),
        8: np.array([2.3, -0.1, 3.1]),
    }
    poses_gt, feats, metas, vis_maps = {}, {}, {}, {}
    for iid in range(1, 9):
        tgt = np.array([-0.3 if iid <= 4 else 0.3, 0.0, 6.0])
        R_g, t_g = _make_pose_look_at(centers[iid], tgt)
        poses_gt[iid] = (R_g, t_g, centers[iid])
        px, _uv, z = _project_pinhole(all_pts, R_g, t_g, K)
        vis = np.nonzero(
            (z > 0.5) & (px[:, 0] > 20) & (px[:, 0] < w - 20) & (px[:, 1] > 20) & (px[:, 1] < h - 20)
        )[0]
        xy = px[vis] + rng.normal(0.0, 0.1, size=(vis.shape[0], 2))
        kp = np.column_stack([xy, np.full(vis.shape[0], 2.0), np.zeros(vis.shape[0])]).astype(np.float32)
        feats[iid] = ImageFeatures(kp, np.zeros((vis.shape[0], 128), np.float32), np.ones(vis.shape[0], np.float32), w, h)
        metas[iid] = ImageMeta(iid, f"room_{iid:02d}.jpg", 1, None)
        vis_maps[iid] = {int(p): k for k, p in enumerate(vis)}

    def _make_pair(i: int, j: int, cfg_type: str, R_override=None, wall_only=False) -> TwoViewGeometry:
        shared = sorted(set(vis_maps[i]) & set(vis_maps[j]))
        if wall_only:
            shared = [p for p in shared if p >= 200]
        m = np.array([[vis_maps[i][p], vis_maps[j][p]] for p in shared], dtype=np.int32)
        R1, t1, _ = poses_gt[i]
        R2, t2, _ = poses_gt[j]
        R_rel = R2 @ R1.T
        t_rel = t2 - R_rel @ t1
        t_u = t_rel / max(float(np.linalg.norm(t_rel)), 1e-12)
        n_c1 = R1[:, 2]
        d_c1 = float(np.mean(((R1 @ pts_wall.T).T + t1[None, :]) @ n_c1))
        if d_c1 < 0.0:
            n_c1, d_c1 = -n_c1, -d_c1
        H = K @ (R_rel + np.outer(t_rel, n_c1) / d_c1) @ np.linalg.inv(K)
        R_use = R_rel if R_override is None else R_override
        tx = np.array([[0, -t_u[2], t_u[1]], [t_u[2], 0, -t_u[0]], [-t_u[1], t_u[0], 0]], dtype=np.float64)
        E = tx @ R_use
        F = np.linalg.inv(K).T @ E @ np.linalg.inv(K)
        return TwoViewGeometry(
            config_type=cfg_type,
            E=E,
            F=F,
            H=H,
            R=R_use,
            t=t_u,
            inlier_matches=m,
            inlier_mask=np.ones(len(m), dtype=bool),
            num_inliers=len(m),
            homography_inliers=len([p for p in shared if p >= 200]),
            median_tri_angle_deg=15.0,
        )

    tvgs = {}
    # Intra-half strong CALIBRATED cliques
    for grp in ((1, 2, 3, 4), (5, 6, 7, 8)):
        for a in grp:
            for b in grp:
                if a < b:
                    tvgs[(a, b)] = _make_pair(a, b, "CALIBRATED")
    # 3 clean CALIBRATED bridge edges across the cut
    for a, b in ((3, 5), (4, 5), (4, 6)):
        tvgs[(a, b)] = _make_pair(a, b, "CALIBRATED")

    # Find the exact dual homography rotation offset on bridge edge (2, 7) and plant ONE
    # noisy CALIBRATED edge (1, 7) aligned to that dual rotation to try to trigger a cascade!
    p27 = _make_pair(2, 7, "PLANAR", wall_only=True)
    m27 = p27.inlier_matches
    uv2 = (np.linalg.inv(K) @ np.column_stack([feats[2].keypoints[m27[:, 0], :2], np.ones(len(m27))]).T).T[:, :2]
    uv7 = (np.linalg.inv(K) @ np.column_stack([feats[7].keypoints[m27[:, 1], :2], np.ones(len(m27))]).T).T[:, :2]
    h_cands = decompose_homography_matrix(p27.H, K, K, uv2, uv7, is_panoramic=False)
    R27_true = poses_gt[7][0] @ poses_gt[2][0].T
    R27_dual = max(
        (c[0] for c in h_cands),
        key=lambda Rc: float(jnp.degrees(rotation_angle_rad(jnp.asarray(Rc), jnp.asarray(R27_true)))),
    )
    dual_gap = float(jnp.degrees(rotation_angle_rad(jnp.asarray(R27_dual), jnp.asarray(R27_true))))
    assert dual_gap > 25.0, f"Expected a genuine dual planar ambiguity (>25 deg), got {dual_gap:.2f} deg"

    # Compute the world-consistent dual shift R_dual_shift = R7^T R27_dual R2 ... so (1, 7) triggers (2, 7)'s dual!
    R_17_dual = R27_dual @ (poses_gt[2][0] @ poses_gt[1][0].T)
    tvgs[(1, 7)] = _make_pair(1, 7, "CALIBRATED", R_override=R_17_dual)
    # 9 cross-cut PLANAR wall edges (every one sharing the coherent dual plane reflection!)
    for a in (1, 2, 3):
        for b in (6, 7, 8):
            if (a, b) not in tvgs:
                tvgs[(a, b)] = _make_pair(a, b, "PLANAR", wall_only=True)

    gmapper = GlobalSfMMapper({1: cam}, metas, feats, tvgs, config=GlobalSfMConfig(use_planar_rotations=True))
    rec = gmapper.reconstruct_all(verbose=False)[0]
    assert len(rec.images) == 8
    dR = poses_gt[1][0].T @ rec.images[1].R()
    max_rot = max(
        float(jnp.degrees(rotation_angle_rad(jnp.asarray(rec.images[i].R()), jnp.asarray(poses_gt[i][0] @ dR))))
        for i in range(1, 9)
    )
    assert max_rot < 0.5, f"Dual planar cascade split the clusters! max_rot={max_rot:.2f} deg"

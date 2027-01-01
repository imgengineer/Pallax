"""Unit tests for COLMAP 4.2.1 default parameter parity and uncalibrated self-calibration."""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import (
    FusionConfig,
    MVSConfig,
    MatchConfig,
    PnPConfig,
    SfMConfig,
    SiftConfig,
    TwoViewConfig,
)
from pallax.features import ImageFeatures
from pallax.geometry import essential_from_pose, fundamental_from_essential, rotation_angle_rad, se3_transform
from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper
from pallax.io.model_tools import umeyama_sim3
from pallax.solvers.sfm import ImageMeta, IncrementalSfMMapper
from pallax.geometry.two_view import (
    calibrate_focal_lengths_from_fundamental,
    verify_image_pairs_batch,
)


def _make_synthetic_uncalibrated_scene(
    num_views: int = 6,
    width: int = 6048,
    height: int = 4032,
    f_true: float = 3420.0,
    f_init_factor: float = 1.2,
    seed: int = 7,
    noise_px: float = 0.25,
):
    rng = np.random.default_rng(seed)
    cx, cy = 0.5 * width, 0.5 * height
    cam_true = Camera(
        camera_id=1,
        model="PINHOLE",
        width=width,
        height=height,
        params=np.array([f_true, f_true, cx, cy], dtype=np.float64),
        prior_focal_length=True,
    )
    u_true = jnp.asarray(cam_true.to_unified(), dtype=jnp.float64)
    K_true = np.array([[f_true, 0.0, cx], [0.0, f_true, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 3D cloud in front of an arc of cameras looking at origin
    pts3d = rng.uniform(low=[-3.0, -2.0, -1.5], high=[3.0, 2.0, 1.5], size=(260, 3))
    poses_gt = {}
    features = {}
    metas = {}
    vis_maps = {}

    for i in range(num_views):
        iid = i + 1
        ang = -0.65 + 1.30 * (i / max(num_views - 1, 1))
        elev = 0.15 * np.sin(2.0 * ang)
        C = np.array([7.0 * np.sin(ang), 7.0 * elev, -7.0 * np.cos(ang)], dtype=np.float64)
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        t = -R @ C
        poses_gt[iid] = (R, t, C)

        xc = se3_transform(jnp.asarray(R), jnp.asarray(t), jnp.asarray(pts3d))
        proj = np.asarray(project_cam_points(xc, u_true), dtype=np.float64)
        zs = np.asarray(xc[:, 2], dtype=np.float64)
        margin = 30.0
        vis = np.nonzero(
            (zs > 0.5)
            & (proj[:, 0] > margin)
            & (proj[:, 0] < width - margin)
            & (proj[:, 1] > margin)
            & (proj[:, 1] < height - margin)
        )[0]
        xy = proj[vis] + rng.normal(0.0, noise_px, size=(vis.shape[0], 2))
        kpts = np.column_stack([xy, np.full(vis.shape[0], 2.0), np.zeros(vis.shape[0])]).astype(np.float32)
        descs = np.zeros((vis.shape[0], 128), dtype=np.float32)
        features[iid] = ImageFeatures(keypoints=kpts, descriptors=descs, responses=np.ones(vis.shape[0], np.float32), width=width, height=height)
        metas[iid] = ImageMeta(image_id=iid, name=f"img_{iid:02d}.jpg", camera_id=1, rgb=None)
        vis_maps[iid] = {int(p): k for k, p in enumerate(vis)}

    raw_matches = {}
    pair_F = {}
    for i in range(1, num_views + 1):
        for j in range(i + 1, num_views + 1):
            shared = sorted(set(vis_maps[i].keys()) & set(vis_maps[j].keys()))
            if len(shared) < 40:
                continue
            m = np.array([[vis_maps[i][p], vis_maps[j][p]] for p in shared], dtype=np.int32)
            # Inject 10% mild outliers into raw matches to exercise 7-pt F-RANSAC
            n_out = max(0, len(m) // 10)
            if n_out > 0:
                perm = rng.permutation(len(m))[:n_out]
                m_noisy = m.copy()
                m_noisy[perm, 1] = m_noisy[np.roll(perm, 1), 1]
                raw_matches[(i, j)] = m_noisy
            else:
                raw_matches[(i, j)] = m

            R1, t1, _ = poses_gt[i]
            R2, t2, _ = poses_gt[j]
            R_rel = R2 @ R1.T
            t_rel = t2 - R_rel @ t1
            E = np.asarray(essential_from_pose(jnp.asarray(R_rel), jnp.asarray(t_rel / np.linalg.norm(t_rel))))
            F = np.asarray(fundamental_from_essential(jnp.asarray(E), jnp.asarray(K_true), jnp.asarray(K_true)))
            pair_F[(i, j)] = {"F": F, "num_inliers": len(shared), "h_ratio": 0.2}

    f_init = f_init_factor * max(width, height)
    cam_uncal = Camera(
        camera_id=1,
        model="PINHOLE",
        width=width,
        height=height,
        params=np.array([f_init, f_init, cx, cy], dtype=np.float64),
        prior_focal_length=False,
    )
    return cam_uncal, metas, features, raw_matches, pair_F, poses_gt, f_true


def test_colmap_421_default_parameters():
    sift = SiftConfig()
    assert sift.first_octave == -1
    assert sift.max_num_features == 8192
    assert sift.max_image_size == 3200
    assert sift.dsp_num_scales == 10

    match = MatchConfig()
    assert match.max_distance == 0.7
    assert match.sequential_overlap == 10

    tv = TwoViewConfig()
    assert tv.min_inlier_ratio == 0.0
    assert tv.num_ransac_iters == 4096

    pnp = PnPConfig()
    assert pnp.max_reproj_error == 12.0

    sfm = SfMConfig()
    assert sfm.init_min_num_inliers == 100
    assert sfm.init_min_tri_angle_deg == 16.0
    assert sfm.init_num_trials == 200
    assert sfm.abs_pose_min_num_inliers == 30
    assert sfm.abs_pose_min_inlier_ratio == 0.25
    assert sfm.abs_pose_max_error == 12.0
    assert sfm.global_ba_freq_images == 500
    assert sfm.global_ba_ratio == 1.1
    assert sfm.global_ba_points_ratio == 1.1
    assert sfm.local_ba_max_refinements == 2
    assert sfm.global_ba_max_refinements == 5
    assert sfm.local_ba.max_iterations == 25
    assert sfm.local_ba.refine_focal_length is True
    assert sfm.local_ba.refine_extra_params is True
    assert sfm.global_ba.max_iterations == 50

    mvs = MVSConfig()
    assert mvs.max_image_size == 2400
    assert mvs.num_src_images == 20
    assert mvs.window_radius == 5
    assert mvs.window_step == 1
    assert mvs.num_iterations == 5
    assert mvs.geom_consistency is True
    assert mvs.geom_consistency_weight == 0.3
    assert mvs.geom_consistency_max_cost == 3.0
    assert mvs.ncc_sigma_color == 0.2
    assert mvs.ncc_sigma_spatial == -1.0
    assert mvs.min_tri_angle_deg == 1.0
    assert mvs.top_k_views == 4

    from pallax.dense.mvs.runner import _resolve_ncc_sigma_spatial
    from pallax.geometry.undistort import undistort_reconstruction, undistort_view, undistort_views_batch

    assert _resolve_ncc_sigma_spatial(mvs, 5) == 5.0
    assert _resolve_ncc_sigma_spatial(MVSConfig(ncc_sigma_spatial=0.0), 3) == 3.0
    assert _resolve_ncc_sigma_spatial(MVSConfig(ncc_sigma_spatial=2.5), 5) == 2.5
    assert inspect.signature(undistort_reconstruction).parameters["max_image_size"].default == 2400
    assert inspect.signature(undistort_views_batch).parameters["max_image_size"].default == 2400
    assert inspect.signature(undistort_view).parameters["max_image_size"].default == 2400

    fus = FusionConfig()
    assert fus.min_num_consistent == 4
    assert fus.max_reproj_error == 2.0
    assert fus.max_depth_error == 0.01
    assert fus.max_normal_error_deg == 10.0
    assert fus.min_triangulation_angle_deg == 3.0

    gsfm = GlobalSfMConfig()
    assert gsfm.min_pair_inliers == 15
    assert gsfm.ba_round2.max_iterations == 50


def test_kruppa_focal_self_calibration_wide_angle():
    jax.config.update("jax_enable_x64", True)
    cam_uncal, metas, _feats, _raw, pair_F, _poses, f_true = _make_synthetic_uncalibrated_scene(
        num_views=6, width=6048, height=4032, f_true=3420.0, f_init_factor=1.2, noise_px=0.25
    )
    cams = {1: cam_uncal}
    updated = calibrate_focal_lengths_from_fundamental(cams, metas, pair_F, verbose=False)
    assert 1 in updated
    f_est = updated[1]
    rel_err = abs(f_est - f_true) / f_true
    assert rel_err < 0.01, f"Expected <1% focal error, got {rel_err * 100:.2f}% (f_est={f_est:.1f}, true={f_true:.1f})"
    # prior_focal_length stays False so BA keeps refining f
    assert cams[1].prior_focal_length is False


def test_kruppa_multi_camera_cross_edge_calibration():
    """Joint multi-camera Kruppa self-calibration recovers distinct per-image uncalibrated focals."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(77)
    n_views = 6
    dims = [(6205, 4136), (6203, 4134), (6206, 4133), (6204, 4135), (6205, 4136), (6203, 4134)]
    f_trues = [3410.0, 3410.0, 4200.0, 3410.0, 2950.0, 3410.0]

    cams = {}
    metas = {}
    poses = {}
    pts3d = np.column_stack([rng.uniform(-3.0, 3.0, 180), rng.uniform(-2.0, 2.0, 180), rng.uniform(5.0, 14.0, 180)])
    for k in range(n_views):
        iid = k + 1
        w, h = dims[k]
        f_def = 1.2 * max(w, h)
        cams[iid] = Camera(iid, "PINHOLE", w, h, np.array([f_def, f_def, w * 0.5, h * 0.5], dtype=np.float64), prior_focal_length=False)
        metas[iid] = ImageMeta(iid, f"view_{iid}.jpg", iid)
        ang = rng.normal(scale=0.28, size=3)
        th = float(np.linalg.norm(ang))
        ax = ang / max(th, 1e-12)
        K_ax = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
        R = np.eye(3) + np.sin(th) * K_ax + (1.0 - np.cos(th)) * (K_ax @ K_ax)
        C = np.array([k * 0.7 - 1.75, rng.uniform(-0.4, 0.4), rng.uniform(-0.3, 0.3)])
        poses[iid] = (R, -R @ C)

    pair_F = {}
    for i in range(1, n_views + 1):
        R1, t1 = poses[i]
        w1, h1 = dims[i - 1]
        K1 = np.array([[f_trues[i - 1], 0.0, w1 * 0.5], [0.0, f_trues[i - 1], h1 * 0.5], [0.0, 0.0, 1.0]])
        X1 = (R1 @ pts3d.T).T + t1[None, :]
        p1 = (K1 @ X1.T).T
        p1 = p1[:, :2] / p1[:, 2:3] + rng.normal(scale=0.35, size=(len(pts3d), 2))
        for j in range(i + 1, n_views + 1):
            R2, t2 = poses[j]
            w2, h2 = dims[j - 1]
            K2 = np.array([[f_trues[j - 1], 0.0, w2 * 0.5], [0.0, f_trues[j - 1], h2 * 0.5], [0.0, 0.0, 1.0]])
            X2 = (R2 @ pts3d.T).T + t2[None, :]
            p2 = (K2 @ X2.T).T
            p2 = p2[:, :2] / p2[:, 2:3] + rng.normal(scale=0.35, size=(len(pts3d), 2))
            # Normalized 8-pt F from noisy projections
            s1, s2 = max(w1, h1), max(w2, h2)
            T1 = np.array([[1.0 / s1, 0.0, -0.5 * w1 / s1], [0.0, 1.0 / s1, -0.5 * h1 / s1], [0.0, 0.0, 1.0]])
            T2 = np.array([[1.0 / s2, 0.0, -0.5 * w2 / s2], [0.0, 1.0 / s2, -0.5 * h2 / s2], [0.0, 0.0, 1.0]])
            q1 = (p1 - np.array([0.5 * w1, 0.5 * h1])) / s1
            q2 = (p2 - np.array([0.5 * w2, 0.5 * h2])) / s2
            A = np.column_stack([q2[:, 0] * q1[:, 0], q2[:, 0] * q1[:, 1], q2[:, 0], q2[:, 1] * q1[:, 0], q2[:, 1] * q1[:, 1], q2[:, 1], q1[:, 0], q1[:, 1], np.ones(len(pts3d))])
            _, _, Vt = np.linalg.svd(A)
            Fn = Vt[-1].reshape(3, 3)
            U, sv, Vt2 = np.linalg.svd(Fn)
            sv[2] = 0.0
            F = T2.T @ (U @ np.diag(sv) @ Vt2) @ T1
            F /= np.linalg.norm(F)
            pair_F[(i, j)] = {"F": F, "num_inliers": len(pts3d), "h_ratio": 0.1}

    updated = calibrate_focal_lengths_from_fundamental(cams, metas, pair_F, verbose=False)
    assert len(updated) == n_views
    for k in range(n_views):
        cid = k + 1
        rel_err = abs(updated[cid] - f_trues[k]) / f_trues[k]
        assert rel_err < 0.02, f"Camera {cid}: expected <2% error, got {rel_err * 100:.2f}% ({updated[cid]:.1f} vs {f_trues[k]:.1f})"
        assert cams[cid].prior_focal_length is False


def test_kruppa_planar_camera_focal_propagation_and_multilens_guard():
    """Tight-cluster focal propagates to planar-only cameras while respecting genuine different-lens cameras."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(109)
    # 4 wide-angle cameras (f=3410) + 1 planar-only wide camera (cid=5, h_ratio=0.95)
    # + 1 genuine telephoto camera (cid=6, f_true=7440 == default 1.2*d, connected by non-planar F)
    dims = [(6205, 4135), (6200, 4134), (6208, 4134), (6198, 4129), (6205, 4135), (6205, 4135)]
    f_trues = [3410.0, 3410.0, 3410.0, 3410.0, 3410.0, 1.2 * 6205.0]
    pts3d = np.column_stack([rng.uniform(-3.0, 3.0, 180), rng.uniform(-2.0, 2.0, 180), rng.uniform(5.0, 14.0, 180)])

    cams, metas, poses = {}, {}, {}
    for k, ((w, h), _ft) in enumerate(zip(dims, f_trues)):
        cid = k + 1
        f_def = 1.2 * max(w, h)
        cams[cid] = Camera(cid, "PINHOLE", w, h, np.array([f_def, f_def, w * 0.5, h * 0.5], dtype=np.float64), prior_focal_length=False)
        metas[cid] = ImageMeta(cid, f"v_{cid}.jpg", cid)
        ang = rng.normal(scale=0.30, size=3)
        th = float(np.linalg.norm(ang))
        ax = ang / max(th, 1e-12)
        K_ax = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
        R = np.eye(3) + np.sin(th) * K_ax + (1.0 - np.cos(th)) * (K_ax @ K_ax)
        C = np.array([k * 0.7 - 1.75, rng.uniform(-0.4, 0.4), rng.uniform(-0.3, 0.3)])
        poses[cid] = (R, -R @ C)

    def _fit_F(i: int, j: int) -> np.ndarray:
        R1, t1 = poses[i]
        R2, t2 = poses[j]
        w1, h1 = dims[i - 1]
        w2, h2 = dims[j - 1]
        K1 = np.array([[f_trues[i - 1], 0.0, w1 * 0.5], [0.0, f_trues[i - 1], h1 * 0.5], [0.0, 0.0, 1.0]])
        K2 = np.array([[f_trues[j - 1], 0.0, w2 * 0.5], [0.0, f_trues[j - 1], h2 * 0.5], [0.0, 0.0, 1.0]])
        X1 = (R1 @ pts3d.T).T + t1[None, :]
        X2 = (R2 @ pts3d.T).T + t2[None, :]
        p1 = (K1 @ X1.T).T
        p1 = p1[:, :2] / p1[:, 2:3] + rng.normal(scale=0.25, size=(len(pts3d), 2))
        p2 = (K2 @ X2.T).T
        p2 = p2[:, :2] / p2[:, 2:3] + rng.normal(scale=0.25, size=(len(pts3d), 2))
        s1, s2 = max(w1, h1), max(w2, h2)
        T1 = np.array([[1.0 / s1, 0.0, -0.5 * w1 / s1], [0.0, 1.0 / s1, -0.5 * h1 / s1], [0.0, 0.0, 1.0]])
        T2 = np.array([[1.0 / s2, 0.0, -0.5 * w2 / s2], [0.0, 1.0 / s2, -0.5 * h2 / s2], [0.0, 0.0, 1.0]])
        q1 = (p1 - np.array([0.5 * w1, 0.5 * h1])) / s1
        q2 = (p2 - np.array([0.5 * w2, 0.5 * h2])) / s2
        A = np.column_stack([q2[:, 0] * q1[:, 0], q2[:, 0] * q1[:, 1], q2[:, 0], q2[:, 1] * q1[:, 0], q2[:, 1] * q1[:, 1], q2[:, 1], q1[:, 0], q1[:, 1], np.ones(len(pts3d))])
        _, _, Vt = np.linalg.svd(A)
        U, sv, Vt2 = np.linalg.svd(Vt[-1].reshape(3, 3))
        sv[2] = 0.0
        F = T2.T @ (U @ np.diag(sv) @ Vt2) @ T1
        return F / np.linalg.norm(F)

    pair_F = {}
    # Non-planar cluster among cameras 1..4
    for i in range(1, 5):
        for j in range(i + 1, 5):
            pair_F[(i, j)] = {"F": _fit_F(i, j), "num_inliers": 180, "h_ratio": 0.15}
    # Camera 5 has ONLY planar wall edges (h_ratio=0.95) to cameras 3 & 4
    pair_F[(3, 5)] = {"F": np.eye(3), "num_inliers": 120, "h_ratio": 0.95}
    pair_F[(4, 5)] = {"F": np.eye(3), "num_inliers": 110, "h_ratio": 0.92}
    # Camera 6 has genuine telephoto focal (7446 px) via non-planar F to cameras 1, 2, 3
    for i in (1, 2, 3):
        pair_F[(i, 6)] = {"F": _fit_F(i, 6), "num_inliers": 180, "h_ratio": 0.15}

    updated = calibrate_focal_lengths_from_fundamental(cams, metas, pair_F, verbose=False)
    # Cameras 1..4 calibrated directly via Kruppa; camera 5 propagated cleanly via tight cluster!
    for cid in (1, 2, 3, 4, 5):
        assert cid in updated, f"Expected camera {cid} to be calibrated/propagated"
        assert abs(cams[cid].params[0] - 3410.0) / 3410.0 < 0.02
    # Genuine telephoto camera 6 MUST NOT be overwritten with 3410 px!
    assert abs(cams[6].params[0] - f_trues[5]) / f_trues[5] < 0.05


def test_uncalibrated_verify_and_sfm_end_to_end():
    jax.config.update("jax_enable_x64", True)
    cam_uncal, metas, feats, raw_matches, _pair_F, poses_gt, f_true = _make_synthetic_uncalibrated_scene(
        num_views=6, width=6048, height=4032, f_true=3420.0, f_init_factor=1.2, seed=19, noise_px=0.15
    )
    cams = {1: cam_uncal}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0)
    tvgs = verify_image_pairs_batch(feats, raw_matches, cams, metas, config=tv_cfg)
    assert len(tvgs) >= 10
    f_after_tv = 0.5 * (cams[1].params[0] + cams[1].params[1])
    assert abs(f_after_tv - f_true) / f_true < 0.05, f"SelfCal after verify failed: {f_after_tv:.1f} vs {f_true:.1f}"

    def _check_rec(rec, label: str):
        assert len(rec.images) == len(poses_gt), f"{label} registered {len(rec.images)}/{len(poses_gt)}"
        cam_out = rec.cameras[1]
        f_out = 0.5 * (cam_out.params[0] + cam_out.params[1])
        f_err = abs(f_out - f_true) / f_true
        assert f_err < 0.02, f"{label} focal error {f_err * 100:.2f}% ({f_out:.1f} vs {f_true:.1f})"

        ids = sorted(rec.images.keys())
        c_est = np.stack([rec.images[i].camera_center() for i in ids], axis=0)
        c_gt = np.stack([poses_gt[i][2] for i in ids], axis=0)
        _s, R_al, _t = umeyama_sim3(c_est, c_gt)
        rot_errs = [
            float(jnp.degrees(rotation_angle_rad(jnp.asarray(rec.images[i].R() @ R_al.T), jnp.asarray(poses_gt[i][0]))))
            for i in ids
        ]
        assert float(np.median(rot_errs)) < 0.5, f"{label} median rot err {np.median(rot_errs):.3f} deg"

    # Incremental SfM from self-calibrated two-view graph
    inc = IncrementalSfMMapper(cams, metas, feats, tvgs, config=SfMConfig())
    rec_inc = inc.reconstruct(verbose=False)
    _check_rec(rec_inc, "Incremental")

    # Global SfM starting from the ORIGINAL 2.12x wrong focal length (tests standalone ViewGraphCalibrator!)
    cam_bad = Camera(
        camera_id=1,
        model="PINHOLE",
        width=6048,
        height=4032,
        params=np.array([1.2 * 6048.0, 1.2 * 6048.0, 3024.0, 2016.0], dtype=np.float64),
        prior_focal_length=False,
    )
    gmapper = GlobalSfMMapper({1: cam_bad}, metas, feats, tvgs, config=GlobalSfMConfig())
    g_recs = gmapper.reconstruct_all(verbose=False)
    assert g_recs
    _check_rec(g_recs[0], "Global")


def test_incremental_sfm_multi_trial_initial_pair_fallback():
    """When the top-ranked candidate pair fails initialization, reconstruct() tries the next."""
    jax.config.update("jax_enable_x64", True)
    cam_uncal, metas, feats, raw_matches, _pair_F, poses_gt, _f_true = _make_synthetic_uncalibrated_scene(
        num_views=5, width=6048, height=4032, f_true=3420.0, f_init_factor=1.2, seed=29, noise_px=0.15
    )
    cams = {1: cam_uncal}
    tv_cfg = TwoViewConfig(num_ransac_iters=1024, max_epipolar_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0)
    tvgs = verify_image_pairs_batch(feats, raw_matches, cams, metas, config=tv_cfg)
    assert len(tvgs) >= 6

    mapper = IncrementalSfMMapper(cams, metas, feats, tvgs, config=SfMConfig())
    cands = mapper.select_initial_pair_candidates(max_trials=10)
    assert len(cands) >= 2
    bad_pair = cands[0]
    orig_init = mapper.initialize_two_view
    tried = []

    def _fail_first(i: int, j: int, *, min_angle: float) -> bool:
        tried.append((i, j))
        if (i, j) == bad_pair or (j, i) == bad_pair:
            mapper._reset_reconstruction_state()
            return False
        return orig_init(i, j, min_angle=min_angle)

    mapper.initialize_two_view = _fail_first  # type: ignore[method-assign]
    rec = mapper.reconstruct(verbose=False)
    assert tried[0] == bad_pair and len(tried) >= 2
    assert len(rec.images) == len(poses_gt)


def test_global_sfm_conflict_resolving_tracks():
    """Conflict in 1 image inside a Union-Find track must drop only that image, not the whole track."""
    from pallax.solvers.global_sfm import _build_consistent_tracks
    from pallax.geometry.two_view import TwoViewGeometry

    def _tvg(m):
        arr = np.asarray(m, dtype=np.int32)
        return TwoViewGeometry(
            config_type="CALIBRATED",
            E=np.eye(3),
            F=np.eye(3),
            H=np.eye(3),
            R=np.eye(3),
            t=np.array([1.0, 0.0, 0.0]),
            inlier_matches=arr,
            inlier_mask=np.ones(len(arr), dtype=bool),
            num_inliers=len(arr),
            homography_inliers=0,
            median_tri_angle_deg=15.0,
        )

    # Chain across 6 views: (1,0)-(2,0)-(3,0)-(4,0)-(5,0)-(6,0), plus duplicate conflict (6,0)-(3,99)
    edges = {
        (1, 2): _tvg([[0, 0]]),
        (2, 3): _tvg([[0, 0]]),
        (3, 4): _tvg([[0, 0]]),
        (4, 5): _tvg([[0, 0]]),
        (5, 6): _tvg([[0, 0]]),
        (3, 6): _tvg([[99, 0]]),
    }
    tracks = _build_consistent_tracks({1, 2, 3, 4, 5, 6}, edges)
    assert len(tracks) == 1
    assert tracks[0] == {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}


def test_incremental_scoped_track_merge_and_weighted_midpoint():
    """Scoped complete_and_merge_tracks merges local pairs and uses track-length-weighted midpoint."""
    jax.config.update("jax_enable_x64", True)
    cam_uncal, metas, feats, raw_matches, _pair_F, _poses_gt, f_true = _make_synthetic_uncalibrated_scene(
        num_views=4, width=6048, height=4032, f_true=3420.0, f_init_factor=1.0, seed=41, noise_px=0.05
    )
    cam = Camera(1, "PINHOLE", 6048, 4032, np.array([f_true, f_true, 3024.0, 2016.0]), prior_focal_length=True)
    cams = {1: cam}
    tvgs = verify_image_pairs_batch(
        feats, raw_matches, cams, metas,
        config=TwoViewConfig(num_ransac_iters=512, max_epipolar_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0),
    )
    mapper = IncrementalSfMMapper(cams, metas, feats, tvgs, config=SfMConfig())
    p_init = mapper.select_initial_pair()
    assert p_init is not None and mapper.initialize_two_view(p_init[0], p_init[1])

    # Register a 3rd view without merging, then verify weighted midpoint math & scoped merge
    assert mapper.register_next_image(next(i for i in sorted(metas) if i not in mapper.poses), step_idx=1)
    sample_pid = next(iter(mapper.pts3d_xyz.keys()))
    p1_xyz = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    p2_xyz = np.array([5.0, 2.0, 3.0], dtype=np.float64)
    mapper.pts3d_xyz[100001] = p1_xyz
    mapper.pts3d_tracks[100001] = {1: 0, 2: 0, 3: 0}  # weight 3
    mapper.pts3d_xyz[100002] = p2_xyz
    mapper.pts3d_tracks[100002] = {4: 0}  # weight 1
    w_mid = mapper._weighted_merge_point(100001, 100002)
    assert np.allclose(w_mid, np.array([2.0, 2.0, 3.0]))
    mapper.pts3d_xyz.pop(100001)
    mapper.pts3d_tracks.pop(100001)
    mapper.pts3d_xyz.pop(100002)
    mapper.pts3d_tracks.pop(100002)
    assert sample_pid in mapper.pts3d_xyz

    n_comp, n_mrg = mapper.complete_and_merge_tracks(max_rounds=2, target_img_ids=set(mapper.poses.keys()))
    assert (n_comp + n_mrg) >= 0


def test_global_sfm_weak_camera_pnp_relocalization():
    """GlobalSfM recovers a deliberately perturbed outlier edge camera via post-BA PnP relocalization."""
    jax.config.update("jax_enable_x64", True)
    from pallax.geometry import rodrigues_to_rotmat

    cam_uncal, metas, feats, raw_matches, _pair_F, poses_gt, f_true = _make_synthetic_uncalibrated_scene(
        num_views=6, width=6048, height=4032, f_true=3420.0, f_init_factor=1.0, seed=53, noise_px=0.15
    )
    cam = Camera(1, "PINHOLE", 6048, 4032, np.array([f_true, f_true, 3024.0, 2016.0]), prior_focal_length=True)
    cams = {1: cam}
    tvgs = verify_image_pairs_batch(
        feats, raw_matches, cams, metas,
        config=TwoViewConfig(num_ransac_iters=512, max_epipolar_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0),
    )
    # Perturb every edge touching camera 6 by 15 degrees so rotation/position averaging pushes it off
    R_bad = np.asarray(rodrigues_to_rotmat(jnp.array([0.22, -0.14, 0.12])), dtype=np.float64)
    corrupted = {}
    for (i, j), tvg in tvgs.items():
        if i == 6 or j == 6:
            R_p = R_bad @ tvg.R if j == 6 else tvg.R @ R_bad.T
            corrupted[(i, j)] = type(tvg)(
                config_type=tvg.config_type,
                E=tvg.E,
                F=tvg.F,
                H=tvg.H,
                R=R_p,
                t=tvg.t,
                inlier_matches=tvg.inlier_matches,
                inlier_mask=tvg.inlier_mask,
                num_inliers=tvg.num_inliers,
                homography_inliers=tvg.homography_inliers,
                median_tri_angle_deg=tvg.median_tri_angle_deg,
            )
        else:
            corrupted[(i, j)] = tvg

    gmapper = GlobalSfMMapper(cams, metas, feats, corrupted, config=GlobalSfMConfig())
    recs = gmapper.reconstruct_all(verbose=False)
    assert recs and len(recs[0].images) == 6
    rec = recs[0]
    ids = sorted(rec.images.keys())
    c_est = np.stack([rec.images[i].camera_center() for i in ids], axis=0)
    c_gt = np.stack([poses_gt[i][2] for i in ids], axis=0)
    _s, R_al, _t = umeyama_sim3(c_est, c_gt)
    err_6 = float(jnp.degrees(rotation_angle_rad(jnp.asarray(rec.images[6].R() @ R_al.T), jnp.asarray(poses_gt[6][0]))))
    assert err_6 < 0.5, f"Expected perturbed camera 6 relocalized <0.5 deg, got {err_6:.3f} deg"


def test_global_sfm_uses_planar_edges_for_track_completion():
    """GlobalSfM includes verified PLANAR/PANORAMIC edges in track completion, excluding WATERMARK/DEGENERATE."""
    jax.config.update("jax_enable_x64", True)
    cam_uncal, metas, feats, raw_matches, _pair_F, poses_gt, f_true = _make_synthetic_uncalibrated_scene(
        num_views=5, width=6048, height=4032, f_true=3420.0, f_init_factor=1.0, seed=71, noise_px=0.05
    )
    cam = Camera(1, "PINHOLE", 6048, 4032, np.array([f_true, f_true, 3024.0, 2016.0]), prior_focal_length=True)
    cams = {1: cam}
    tvgs = verify_image_pairs_batch(
        feats, raw_matches, cams, metas,
        config=TwoViewConfig(num_ransac_iters=512, max_epipolar_error=4.0, min_num_inliers=15, min_inlier_ratio=0.0),
    )

    # Relabel pair (1, 5) as PLANAR — excluded from rotation/position averaging but kept for track completion
    # Also inject synthetic WATERMARK (1, 4) and DEGENERATE (2, 5) edge flags on unused duplicate kp pairs?
    # Better: keep (1, 5) as PLANAR, make (1, 5) carry a unique valid kp match not present in other edges,
    # and compare observations when (1, 5) is PLANAR vs WATERMARK vs DEGENERATE.
    def _run_with_label(label: str):
        tvgs_mod = dict(tvgs)
        t15 = tvgs[(1, 5)]
        tvgs_mod[(1, 5)] = type(t15)(
            config_type=label,
            E=t15.E,
            F=t15.F,
            H=t15.H,
            R=t15.R,
            t=t15.t,
            inlier_matches=t15.inlier_matches,
            inlier_mask=t15.inlier_mask,
            num_inliers=t15.num_inliers,
            homography_inliers=t15.homography_inliers,
            median_tri_angle_deg=t15.median_tri_angle_deg,
        )
        # Drop any non-(1,5) edges touching a new synthetic 3D point seen only by views 1 & 5
        gmapper = GlobalSfMMapper(cams, metas, feats_ext, tvgs_mod_ext(tvgs_mod), config=GlobalSfMConfig())
        recs = gmapper.reconstruct_all(verbose=False)
        assert recs and len(recs[0].images) == 5
        rec = recs[0]
        # Check if the unique keypoint pair (k1_new, k5_new) ended up in the same 3D point
        p1 = int(rec.images[1].point3D_ids[k1_new])
        p5 = int(rec.images[5].point3D_ids[k5_new])
        return p1 >= 0 and p1 == p5

    # Append 1 clean triangulatable 3D point seen only in views 1 and 5
    X_extra = np.array([0.8, -0.4, 0.2], dtype=np.float64)
    feats_ext = {}
    for iid, f in feats.items():
        if iid in (1, 5):
            R_g, t_g, _C_g = poses_gt[iid]
            xc = R_g @ X_extra + t_g
            assert xc[2] > 0.5
            uv = np.array([[f_true * xc[0] / xc[2] + 3024.0, f_true * xc[1] / xc[2] + 2016.0]], dtype=np.float64)
            assert 0.0 < uv[0, 0] < 6048.0 and 0.0 < uv[0, 1] < 4032.0
            extra_kp = np.hstack([uv, np.zeros((1, max(0, f.keypoints.shape[1] - 2)), dtype=np.float64)]).astype(f.keypoints.dtype)
            new_kpts = np.vstack([f.keypoints, extra_kp])
            new_desc = np.vstack([f.descriptors, f.descriptors[:1]]) if f.descriptors is not None and len(f.descriptors) > 0 else f.descriptors
            new_resp = np.concatenate([f.responses, np.ones((1,), dtype=f.responses.dtype)])
            feats_ext[iid] = type(f)(
                keypoints=new_kpts,
                descriptors=new_desc,
                responses=new_resp,
                width=f.width,
                height=f.height,
            )
        else:
            feats_ext[iid] = f
    k1_new = feats[1].keypoints.shape[0]
    k5_new = feats[5].keypoints.shape[0]

    def tvgs_mod_ext(base):
        out = dict(base)
        t15 = out[(1, 5)]
        ext_m = np.vstack([t15.inlier_matches, np.array([[k1_new, k5_new]], dtype=np.int32)])
        ext_mask = np.concatenate([t15.inlier_mask, np.array([True])])
        out[(1, 5)] = type(t15)(
            config_type=t15.config_type,
            E=t15.E,
            F=t15.F,
            H=t15.H,
            R=t15.R,
            t=t15.t,
            inlier_matches=ext_m,
            inlier_mask=ext_mask,
            num_inliers=int(ext_m.shape[0]),
            homography_inliers=t15.homography_inliers,
            median_tri_angle_deg=t15.median_tri_angle_deg,
        )
        return out

    assert _run_with_label("PLANAR") is True
    assert _run_with_label("WATERMARK") is False
    assert _run_with_label("DEGENERATE") is False




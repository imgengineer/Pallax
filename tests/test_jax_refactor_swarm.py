"""Regression tests for Phase 2 holistic JAX-native & Flax NNX refactoring."""

from __future__ import annotations

from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from pallax.api import bundle_adjust, bundle_adjust_scene
from pallax.config import (
    ALIKEDLightGlueConfig,
    BAConfig,
    FusionConfig,
    MVSConfig,
    MatchConfig,
    RoMaV2Config,
    SiftConfig,
    SuperPointLightGlueConfig,
)
from pallax.dense.fusion import fuse_dense_views
from pallax.dense.meshing import poisson_surface_reconstruction
from pallax.dense.mvs import run_patchmatch_mvs, write_dense_maps
from pallax.features import ImageFeatures, extract_sift_batch_gpu, extract_sift_from_gray
from pallax.features.matching import (
    _guided_match_jax,
    _guided_match_tiled_gpu,
    match_descriptors,
    match_image_pairs_gpu,
)
from pallax.geometry import rodrigues_to_rotmat
from pallax.geometry.camera import (
    Camera,
    analytical_brown_conrady_jac,
    project_cam_points,
    undistort_normalized_unified,
    unproject_pixels_brown_conrady,
)
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np
from pallax.io.model_tools import (
    cluster_reconstruction,
    estimate_sim3_ransac,
    filter_reconstruction_points,
)
from pallax.kernels.aot_cache import (
    activate_aot_bundle,
    clear_active_aot_bundle,
    export_pallax_aot_bundle,
    get_active_aot_kernel,
)
from pallax.nn import (
    ALIKEDPretrainedJAX,
    DINOBackboneJAX,
    PretrainedLightGlueJAX,
    RoMaV2JAX,
    SuperPointJAX,
)
from pallax.nn.ops import ModelBuffer, ViTBlockStack, fast_nnx_split
from pallax.nn.romav2 import sample_stratified_correspondences
from pallax.solvers.bundle_adjustment import (
    run_bundle_adjustment,
    run_bundle_adjustment_scene,
)
from pallax.solvers.global_sfm.positioning import (
    _solve_global_positioning_joint_jit,
    solve_global_positioning_joint_gpu,
)
from pallax.types import (
    FeatureSet,
    MatchSet,
    PnPLMState,
    PoseState,
    SampsonLMState,
    SceneState,
    Sim3Transform,
    TwoViewRansacState,
    x64_context,
)
from tests.test_aliked_romav2 import (
    _make_mini_aliked_sd,
    _make_mini_lg_pth_sd,
    _make_mini_romav2_sd,
)
from tests.test_dino_features import _make_synthetic_dinov3_dir
from tests.test_flax_jax_architecture import _make_mini_superpoint_sd
from tests.test_mvs_fusion import _render_textured_slanted_scene


def _make_small_reconstruction(
    *,
    offset: np.ndarray | None = None,
    perturb: float = 0.0,
    seed: int = 77,
    num_cams: int = 4,
    num_pts: int = 30,
) -> tuple[Reconstruction, np.ndarray]:
    rng = np.random.default_rng(seed)
    off = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    rel_pts = rng.uniform([-1.4, -1.0, 4.5], [1.4, 1.0, 8.0], size=(num_pts, 3)).astype(np.float64)
    world_pts = rel_pts + off[None, :]
    R_eye = np.eye(3, dtype=np.float64)
    q_eye = rotmat_to_qvec_np(R_eye)

    images = {}
    points3d = {}
    for i in range(num_cams):
        cam_c = np.array([0.55 * i, 0.08 * (i % 2), 0.0], dtype=np.float64) + off
        tvec = -(R_eye @ cam_c)
        xys = np.zeros((num_pts, 2), dtype=np.float64)
        for p in range(num_pts):
            pc = R_eye @ world_pts[p] + tvec
            xys[p, 0] = 500.0 * pc[0] / pc[2] + 320.0
            xys[p, 1] = 500.0 * pc[1] / pc[2] + 240.0
        t_init = tvec.copy()
        if i > 0 and perturb > 0.0:
            t_init += rng.normal(0.0, perturb, size=3)
        images[i + 1] = RegisteredImage(
            image_id=i + 1,
            name=f"im{i}.png",
            camera_id=1,
            qvec=q_eye.copy(),
            tvec=t_init,
            xys=xys,
            point3D_ids=np.arange(1, num_pts + 1, dtype=np.int64),
        )
    img_ids = np.arange(1, num_cams + 1, dtype=np.int32)
    for p in range(num_pts):
        xyz_init = world_pts[p].copy()
        if perturb > 0.0:
            xyz_init += rng.normal(0.0, perturb, size=3)
        points3d[p + 1] = Point3D(
            point3D_id=p + 1,
            xyz=xyz_init,
            rgb=np.array([128, 128, 128], dtype=np.uint8),
            error=0.0,
            image_ids=img_ids.copy(),
            point2D_idxs=np.full(num_cams, p, dtype=np.int32),
        )
    return Reconstruction(cameras={1: cam}, images=images, points3D=points3d), world_pts


def test_x64_context_non_leakage_across_ba_and_sim3() -> None:
    """Scoped x64_context preserves FP64 accuracy without leaking global jax_enable_x64=True."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", False)
        assert not bool(jax.config.jax_enable_x64)

        offset = np.array([1.0e7, -2.0e7, 5.0e6], dtype=np.float64)
        rec, world_pts = _make_small_reconstruction(offset=offset, perturb=0.0, seed=101)

        with x64_context(True):
            assert bool(jax.config.jax_enable_x64)
        assert not bool(jax.config.jax_enable_x64)

        refined, res = bundle_adjust(rec, config=BAConfig(max_iterations=5, use_float64=True))
        assert not bool(jax.config.jax_enable_x64)
        assert res.initial_rmse < 1e-4 and res.final_rmse < 1e-4
        assert refined.mean_reprojection_error() < 1e-4

        scene, _img_ids, _pt_ids, _cam_ids = SceneState.from_reconstruction(rec, dtype="float64")
        assert not bool(jax.config.jax_enable_x64)
        _scene_out, res_sc = run_bundle_adjustment_scene(
            scene, config=BAConfig(max_iterations=5, use_float64=True), return_obs_errors=True
        )
        assert not bool(jax.config.jax_enable_x64)
        assert res_sc.final_rmse < 1e-4 and res_sc.obs_errors is not None

        # Sim3 RANSAC with UTM offset also must not leak global x64
        R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.2, -0.35, 0.15], dtype=jnp.float32)), dtype=np.float64)
        dst = 1.75 * (world_pts @ R_gt.T) + np.array([3.5e6, -1.2e6, 2.0e6], dtype=np.float64)
        s, R_est, _t_est, inl = estimate_sim3_ransac(world_pts, dst, max_error=1e-2, num_iters=256, seed=0)
        assert not bool(jax.config.jax_enable_x64)
        assert abs(s - 1.75) < 1e-4 and np.allclose(R_est, R_gt, atol=1e-4) and int(np.sum(inl)) == len(world_pts)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_scene_state_ba_roundtrip_and_new_pytrees() -> None:
    """New Phase 2 PyTrees pass jit/vmap/grad cleanly and bundle_adjust_scene matches bundle_adjust."""
    rng = np.random.default_rng(2026)

    # 1. FeatureSet & MatchSet PyTrees with padding round-trip & jit
    f_raw = ImageFeatures(
        keypoints=rng.uniform(0, 100, size=(7, 4)).astype(np.float32),
        descriptors=rng.normal(size=(7, 32)).astype(np.float32),
        responses=rng.uniform(0, 1, size=(7,)).astype(np.float32),
        width=128,
        height=96,
    )
    fset = FeatureSet.from_image_features(f_raw, pad_to=16)
    fset_jit = jax.jit(lambda fs: fs.replace(responses=fs.responses * 2.0))(fset)
    f_back = fset_jit.to_image_features()
    assert f_back.keypoints.shape == (7, 4) and f_back.width == 128 and f_back.height == 96
    np.testing.assert_allclose(f_back.responses, f_raw.responses * 2.0, atol=1e-6)

    m_raw = np.array([[0, 1], [2, 3], [5, 4]], dtype=np.int32)
    mset = MatchSet.from_numpy(m_raw, pad_to=8)
    m_back = jax.jit(lambda ms: ms)(mset).to_numpy()
    np.testing.assert_array_equal(m_back, m_raw)

    # 2. Sim3Transform & PoseState helpers + AD through Sim3Transform.inverse/apply_points
    R = jnp.asarray(rodrigues_to_rotmat(jnp.array([0.2, -0.3, 0.1], dtype=jnp.float32)))
    sim3 = Sim3Transform(scale=jnp.float32(2.0), R=R, t=jnp.array([1.0, -2.0, 0.5], dtype=jnp.float32))
    pts = jnp.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], dtype=jnp.float32)
    pts_rt = sim3.inverse().apply_points(sim3.apply_points(pts))
    np.testing.assert_allclose(np.asarray(pts_rt), np.asarray(pts), atol=1e-4)
    g_s = jax.grad(lambda sc: jnp.sum(Sim3Transform(sc, R, sim3.t).inverse().apply_points(pts) ** 2))(jnp.float32(2.0))
    assert np.isfinite(float(g_s)) and abs(float(g_s)) > 1e-4

    q0 = jnp.array([[1.0, 0.0, 0.0, 0.0], [0.96, 0.28, 0.0, 0.0]], dtype=jnp.float32)
    t0 = jnp.array([[0.0, 0.0, 0.0], [-1.0, 0.2, 0.1]], dtype=jnp.float32)
    poses = PoseState.from_qvec_tvec(q0, t0)
    assert len(poses) == 2
    rel = poses[0].relative_to(poses[1])
    assert rel.Rs.shape == (3, 3) and np.all(np.isfinite(np.asarray(rel.ts)))
    poses_w = poses.apply_sim3(sim3.scale, sim3.R, sim3.t)
    np.testing.assert_allclose(
        np.asarray(poses_w.camera_centers()),
        np.asarray(sim3.apply_points(poses.camera_centers())),
        atol=1e-4,
    )

    # 3. PnPLMState, SampsonLMState, TwoViewRansacState jit round-trip
    pnp_st = jax.jit(lambda s: s)(PnPLMState(R=R, t=sim3.t, lam=jnp.float32(1e-2)))
    samp_st = jax.jit(lambda s: s)(SampsonLMState(R=R, t=sim3.t, lam=jnp.float32(1e-2)))
    tv_st = jax.jit(lambda s: s)(
        TwoViewRansacState(
            model=R,
            inliers=jnp.ones((4,), dtype=bool),
            best_cost=jnp.float32(1.0),
            num_inliers=jnp.int32(4),
            done_iters=jnp.int32(64),
            rng_key=jax.random.key(0),
        )
    )
    assert float(pnp_st.lam) == float(samp_st.lam) and int(tv_st.num_inliers) == 4

    # 4. SceneState BA round-trip parity vs api.bundle_adjust
    rec, _ = _make_small_reconstruction(perturb=0.05, seed=303)
    ba_cfg = BAConfig(max_iterations=15, use_float64=True, refine_focal_length=False, refine_extra_params=False)
    rec_ref, res_ref = bundle_adjust(rec, config=ba_cfg)
    scene_in, img_ids, pt_ids, cam_ids = SceneState.from_reconstruction(rec, dtype="float64")
    scene_out, res_sc = bundle_adjust_scene(scene_in, config=ba_cfg, return_obs_errors=True)
    rec_sc = scene_out.to_reconstruction(rec, img_ids, pt_ids, cam_ids)
    assert res_sc.obs_errors is not None
    assert abs(res_sc.final_rmse - res_ref.final_rmse) < 1e-4
    assert abs(rec_sc.mean_reprojection_error() - rec_ref.mean_reprojection_error()) < 1e-4


def test_jax_model_tools_sim3_filter_and_cluster() -> None:
    """JAX estimate_sim3_ransac (UTM + 40% outliers), filter_reconstruction_points, and cluster_reconstruction."""
    rng = np.random.default_rng(555)
    offset = np.array([4.5e6, -8.2e6, 1.1e6], dtype=np.float64)
    n_pts = 80
    src = rng.uniform(-10.0, 10.0, size=(n_pts, 3)) + offset[None, :]
    with x64_context(True):
        R_gt = np.asarray(rodrigues_to_rotmat(jnp.array([0.45, -0.3, 0.25], dtype=jnp.float64)), dtype=np.float64)
    s_gt = 2.35
    t_gt = np.array([1.2e6, 2.5e6, -7.0e5], dtype=np.float64)
    dst = s_gt * (src @ R_gt.T) + t_gt[None, :]
    n_out = int(0.40 * n_pts)
    dst[:n_out] += rng.uniform(50.0, 200.0, size=(n_out, 3))

    s_est, R_est, t_est, inl = estimate_sim3_ransac(src, dst, max_error=0.25, num_iters=1024, seed=7)
    assert abs(s_est - s_gt) < 1e-3
    assert np.allclose(R_est, R_gt, atol=1e-3)
    assert np.linalg.norm(t_est - t_gt) < 1e-1
    assert int(np.sum(inl[n_out:])) == n_pts - n_out and int(np.sum(inl[:n_out])) == 0

    # filter_reconstruction_points drops bad-reproj and tiny-parallax tracks while keeping good ones
    rec, _ = _make_small_reconstruction(perturb=0.0, seed=11, num_cams=4, num_pts=40)
    # Corrupt point 1 with large 3D error and point 2 with far-away tiny parallax
    rec.points3D[1].xyz = rec.points3D[1].xyz + np.array([5.0, -5.0, 0.0])
    rec.points3D[2].xyz = np.array([0.0, 0.0, 1000.0])
    filtered = filter_reconstruction_points(rec, min_track_len=2, max_reproj_error=2.0, min_tri_angle_deg=2.0)
    assert 1 not in filtered.points3D and 2 not in filtered.points3D
    assert len(filtered.points3D) >= 35

    # cluster_reconstruction splits 2 disconnected 4-camera components cleanly
    rec_a, _ = _make_small_reconstruction(seed=1, num_cams=4, num_pts=40)
    rec_b, _ = _make_small_reconstruction(seed=2, num_cams=4, num_pts=40)
    combined = Reconstruction(cameras=dict(rec_a.cameras), images=dict(rec_a.images), points3D=dict(rec_a.points3D))
    for iid, im in rec_b.images.items():
        combined.images[iid + 10] = RegisteredImage(
            image_id=iid + 10,
            name=f"b_{im.name}",
            camera_id=im.camera_id,
            qvec=im.qvec.copy(),
            tvec=im.tvec.copy(),
            xys=im.xys.copy(),
            point3D_ids=np.where(im.point3D_ids >= 0, im.point3D_ids + 1000, -1),
        )
    for pid, pt in rec_b.points3D.items():
        combined.points3D[pid + 1000] = Point3D(
            point3D_id=pid + 1000,
            xyz=pt.xyz.copy(),
            rgb=pt.rgb.copy(),
            error=pt.error,
            image_ids=pt.image_ids + 10,
            point2D_idxs=pt.point2D_idxs.copy(),
        )
    clusters = cluster_reconstruction(combined, min_covisibility_count=10, min_edge_weight_threshold=0.1, min_num_reg_frames=3)
    assert len(clusters) == 2 and sorted(len(c.images) for c in clusters) == [4, 4]


def test_custom_jvp_undistort_forward_and_reverse_ad_and_bc_jac() -> None:
    """custom_jvp IFT undistortion matches finite differences in forward & reverse AD, plus analytical_brown_conrady_jac."""
    models = [
        Camera(1, "RADIAL", 640, 480, np.array([520.0, 320.0, 240.0, -0.08, 0.02])),
        Camera(2, "OPENCV", 640, 480, np.array([520.0, 515.0, 320.0, 240.0, -0.07, 0.015, 0.001, -0.001])),
        Camera(3, "OPENCV_FISHEYE", 640, 480, np.array([420.0, 418.0, 320.0, 240.0, 0.02, -0.005, 0.001, -0.0005])),
        Camera(
            4,
            "FULL_OPENCV",
            640,
            480,
            np.array([520.0, 515.0, 320.0, 240.0, -0.06, 0.01, 0.001, -0.001, 0.002, 0.003, -0.001, 0.0005]),
        ),
        Camera(
            5,
            "THIN_PRISM_FISHEYE",
            640,
            480,
            np.array([440.0, 438.0, 320.0, 240.0, 0.01, -0.002, 0.0005, -0.0005, 0.0002, -0.0001, 0.0003, -0.0002]),
        ),
    ]
    xd = jnp.array([[0.12, -0.08], [-0.09, 0.14]], dtype=jnp.float32)
    tangent_x = jnp.array([[0.5, -0.3], [0.2, 0.7]], dtype=jnp.float32)

    for cam in models:
        u_arr = jnp.asarray(cam.to_unified(), dtype=jnp.float32)
        u_batch = jnp.broadcast_to(u_arr[None, :], (2, u_arr.shape[0]))
        def f_x(x, ub=u_batch):
            return undistort_normalized_unified(x, ub, num_iters=8)

        # Forward-mode JVP & jacfwd vs reverse-mode jacrev
        _primal, jvp_out = jax.jvp(f_x, (xd,), (tangent_x,))
        jf = np.asarray(jax.jacfwd(f_x)(xd))
        jr = np.asarray(jax.jacrev(f_x)(xd))
        np.testing.assert_allclose(jf, jr, rtol=2e-2, atol=2e-3)
        np.testing.assert_allclose(np.asarray(jvp_out), np.einsum("ijkl,kl->ij", jf, np.asarray(tangent_x)), rtol=2e-2, atol=2e-3)

    # unproject_pixels_brown_conrady forward & reverse AD
    bc_cam = models[1]
    u_bc = jnp.broadcast_to(jnp.asarray(bc_cam.to_unified(), dtype=jnp.float32)[None, :], (2, 17))
    pix = jnp.array([[360.0, 210.0], [260.0, 290.0]], dtype=jnp.float32)
    np.testing.assert_allclose(
        np.asarray(jax.jacfwd(lambda p: unproject_pixels_brown_conrady(p, u_bc))(pix)),
        np.asarray(jax.jacrev(lambda p: unproject_pixels_brown_conrady(p, u_bc))(pix)),
        rtol=2e-2,
        atol=2e-3,
    )

    # Canonical analytical_brown_conrady_jac matches jacfwd on project_cam_points
    X_cam = jnp.array([[0.3, -0.2, 2.5], [-0.4, 0.25, 3.2]], dtype=jnp.float32)
    J_xc, J_u = analytical_brown_conrady_jac(X_cam, u_bc, has_intr=True)
    J_xc_ref = jax.vmap(jax.jacfwd(lambda x, u: project_cam_points(x[None, :], u)[0], argnums=0))(X_cam, u_bc)
    J_u_ref = jax.vmap(jax.jacfwd(lambda x, u: project_cam_points(x[None, :], u)[0], argnums=1))(X_cam, u_bc)
    np.testing.assert_allclose(np.asarray(J_xc), np.asarray(J_xc_ref), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(J_u), np.asarray(J_u_ref), rtol=1e-4, atol=1e-3)


def test_sift_spatial_grid_gpu_and_jax_array_inputs() -> None:
    """SIFT spatial_grid GPU compaction and direct jax.Array inputs match host NumPy parity."""
    rng = np.random.default_rng(17)
    ys, xs = np.mgrid[0:192, 0:256].astype(np.float32)
    g0 = np.clip(
        0.4 * np.sin(0.11 * xs) * np.cos(0.09 * ys) + 0.4 * (((xs.astype(int) // 12 + ys.astype(int) // 12) % 2)) + 0.1 * rng.normal(size=(192, 256)),
        0.0,
        1.0,
    ).astype(np.float32)
    g1 = np.roll(g0, 5, axis=1)
    cfg = SiftConfig(first_octave=0, max_num_features=256, keep_mode="spatial_grid", spatial_grid_cols=8, spatial_grid_rows=6)

    f_np = extract_sift_from_gray(g0, config=cfg)
    f_j2d = extract_sift_from_gray(jnp.asarray(g0), config=cfg)
    assert f_np.keypoints.shape[0] > 30
    assert f_j2d.keypoints.shape == f_np.keypoints.shape
    np.testing.assert_allclose(f_j2d.keypoints, f_np.keypoints, atol=1e-4)

    fb_np = extract_sift_batch_gpu([g0, g1], config=cfg)
    fb_jlist = extract_sift_batch_gpu([jnp.asarray(g0), jnp.asarray(g1)], config=cfg)
    fb_j3d = extract_sift_batch_gpu(jnp.asarray(np.stack([g0, g1], axis=0)), config=cfg)
    for a, b, c in zip(fb_np, fb_jlist, fb_j3d):
        assert a.keypoints.shape == b.keypoints.shape == c.keypoints.shape
        np.testing.assert_allclose(b.keypoints, a.keypoints, atol=1e-4)
        np.testing.assert_allclose(c.keypoints, a.keypoints, atol=1e-4)


def test_guided_match_tiled_gpu_batched_fp16_and_aot_4tuple(tmp_path: Path) -> None:
    """_guided_match_tiled_gpu parity, >4-pair FP16 bank with NaN rows, and 4-tuple AOT key isolation."""
    rng = np.random.default_rng(88)
    n = 128
    tile = 64
    d1 = rng.normal(size=(n, 128)).astype(np.float32)
    d1 /= np.maximum(np.linalg.norm(d1, axis=-1, keepdims=True), 1e-8)
    d2 = d1.copy()
    d2[40:] = rng.normal(size=(n - 40, 128)).astype(np.float32)
    d2 /= np.maximum(np.linalg.norm(d2, axis=-1, keepdims=True), 1e-8)
    p1 = rng.uniform(20, 620, size=(n, 2)).astype(np.float32)
    p2 = p1.copy()
    p2[:40] += rng.normal(0.0, 0.5, size=(40, 2)).astype(np.float32)
    p2[40:] = rng.uniform(20, 620, size=(n - 40, 2)).astype(np.float32)
    v1 = jnp.ones((n,), dtype=bool)
    v2 = jnp.ones((n,), dtype=bool)
    H_id = jnp.eye(3, dtype=jnp.float32)
    F_mat = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1e-3], [0.0, 1e-3, 0.0]], dtype=jnp.float32)

    for use_h, mat in ((True, H_id), (False, F_mat)):
        for cc in (True, False):
            nn_ref, ok_ref = _guided_match_jax(
                jnp.asarray(d1), jnp.asarray(d2), jnp.asarray(p1), jnp.asarray(p2),
                v1, v2, mat, 16.0, 0.85, 0.8, cc, use_h, False,
            )
            nn_t, ok_t = _guided_match_tiled_gpu(
                jnp.asarray(d1).reshape(2, tile, 128),
                jnp.asarray(d2).reshape(2, tile, 128),
                jnp.asarray(p1).reshape(2, tile, 2),
                jnp.asarray(p2).reshape(2, tile, 2),
                v1.reshape(2, tile),
                v2.reshape(2, tile),
                mat, 16.0, 0.85, 0.8, cc, use_h, False,
            )
            np.testing.assert_array_equal(np.asarray(ok_t), np.asarray(ok_ref))
            ok_np = np.asarray(ok_ref, dtype=bool)
            np.testing.assert_array_equal(np.asarray(nn_t)[ok_np], np.asarray(nn_ref)[ok_np])

    # 6-pair batched FP16-bank path (>4 pairs) with injected NaN rows
    feats = {}
    for iid in range(1, 5):
        dd = d1.copy()
        dd[5] = np.nan
        kpts = np.column_stack([p1, np.ones(n), np.zeros(n)]).astype(np.float32)
        feats[iid] = ImageFeatures(kpts, dd, np.ones(n, dtype=np.float32), 640, 480)
    pairs = [(i, j) for i in range(1, 5) for j in range(i + 1, 5)]
    mcfg = MatchConfig(cross_check=True, max_ratio=0.85, max_distance=0.8)
    m_batch = match_image_pairs_gpu(feats, pairs, config=mcfg)
    assert len(m_batch) == 6
    m_single = match_descriptors(feats[1].descriptors, feats[2].descriptors, config=mcfg)
    assert np.all(m_batch[(1, 2)][:, 0] != 5) and abs(len(m_batch[(1, 2)]) - len(m_single)) <= 2

    # 4-tuple AOT cache isolation (128-D hit vs 256-D miss) + native uint8 undistort_rgb key
    try:
        export_pallax_aot_bundle(tmp_path / "aot", image_shape=(64, 64), desc_bucket=128, pair_bucket=4, pts_bucket=64)
        loaded = activate_aot_bundle(tmp_path / "aot")
        assert "match_descriptors" in loaded
        assert get_active_aot_kernel("match_descriptors", (128, 128, 128, True)) is not None
        assert get_active_aot_kernel("match_descriptors", (128, 128, 256, True)) is None
        assert get_active_aot_kernel("undistort_rgb", (64, 64, "uint8")) is not None
    finally:
        clear_active_aot_bundle()


def test_dense_x64_false_mixed_s_and_gpu_chaining(tmp_path: Path) -> None:
    """Under jax_enable_x64=False, mixed-S MVS -> write_dense_maps -> Fusion -> Poisson chain runs on GPU."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", False)
        views, _gt_d, _gt_n = _render_textured_slanted_scene(H=64, W=80, num_views=4)
        # Mixed len(src_ids): view 1 has 2 srcs, views 2..4 have 3 srcs
        src_map = {1: [2, 3], 2: [1, 3, 4], 3: [1, 2, 4], 4: [1, 2, 3]}
        depth_ranges = dict.fromkeys(views.keys(), (1.8, 5.5))
        mvs_cfg = MVSConfig(
            num_src_images=3,
            window_radius=2,
            window_step=2,
            num_iterations=3,
            multiscale=False,
            geom_consistency=True,
            geom_consistency_iters=1,
            top_k_views=2,
        )
        ests_dev = run_patchmatch_mvs(views, src_map, depth_ranges, config=mvs_cfg, verbose=False, return_device_arrays=True)
        assert isinstance(ests_dev[1].depth, jax.Array)
        write_dense_maps(tmp_path / "dense_maps", views, ests_dev)
        assert (tmp_path / "dense_maps" / "stereo" / "depth_maps").exists()

        cloud_dev = fuse_dense_views(
            views,
            ests_dev,
            config=FusionConfig(min_num_consistent=2, max_reproj_error=2.5, max_depth_error=0.04, max_normal_error_deg=35.0, max_ncc_cost=0.7, deduplicate=True),
            verbose=False,
            return_device_arrays=True,
        )
        assert isinstance(cloud_dev.xyz, jax.Array) and int(cloud_dev.xyz.shape[0]) > 200
        assert bool(jnp.all(jnp.isfinite(cloud_dev.xyz)))

        mesh = poisson_surface_reconstruction(cloud_dev.xyz, cloud_dev.normals, cloud_dev.rgb, grid_resolution=32)
        assert mesh.vertices.shape[0] > 0 and mesh.faces.shape[0] > 0
        assert np.all(np.isfinite(mesh.vertices))
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_nnx_jax_array_inputs_lightglue_featureset_and_romav2_gpu_sampling(tmp_path: Path) -> None:
    """Direct jax.Array inputs across NNX extractors, LightGlue FeatureSet/MatchSet, RoMaV2 GPU sampling, ModelBuffer, remat."""
    rng = np.random.default_rng(404)

    # 1. SuperPointJAX, ALIKEDPretrainedJAX, DINOBackboneJAX direct jax.Array parity
    sp = SuperPointJAX(SuperPointLightGlueConfig(enabled=True, keypoint_threshold=0.001, max_num_keypoints=32, use_fp16_tc=False), tensors=_make_mini_superpoint_sd(seed=1))
    rgb64 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    rgb64_f = rgb64.astype(np.float32) / 255.0
    f_sp_np = sp.extract(rgb64_f)
    f_sp_jx = sp.extract(jnp.asarray(rgb64_f))
    np.testing.assert_allclose(f_sp_jx.keypoints, f_sp_np.keypoints, atol=1e-4)
    f_sp_u8 = sp.extract(jnp.asarray(rgb64))
    assert f_sp_u8.keypoints.shape[0] == f_sp_np.keypoints.shape[0] and np.all(np.isfinite(f_sp_u8.keypoints))

    ak = ALIKEDPretrainedJAX(ALIKEDLightGlueConfig(enabled=True, max_num_keypoints=32, detection_threshold=0.0, use_fp16_tc=False), state_dict=_make_mini_aliked_sd(seed=2))
    f_ak_np = ak.extract(rgb64)
    f_ak_jx = ak.extract(jnp.asarray(rgb64))
    np.testing.assert_allclose(f_ak_jx.keypoints, f_ak_np.keypoints, atol=1e-4)

    dino_dir = _make_synthetic_dinov3_dir(tmp_path / "dino", hidden_size=32, num_heads=4, num_layers=2)
    dino = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    _c1, _p1, g_np = dino.extract_single(rgb64, max_image_size=64)
    _c2, _p2, g_jx = dino.extract_single(jnp.asarray(rgb64), max_image_size=64)
    np.testing.assert_allclose(g_jx, g_np, atol=1e-4)

    # 2. LightGlue FeatureSet -> MatchSet parity
    lg = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=3), use_fp16_tc=False, filter_threshold=0.0)
    f0 = ImageFeatures(
        keypoints=np.column_stack([rng.uniform(0, 64, 16), rng.uniform(0, 64, 16), np.ones(16), np.zeros(16)]).astype(np.float32),
        descriptors=rng.normal(size=(16, 128)).astype(np.float32),
        responses=np.ones(16, dtype=np.float32),
        width=64,
        height=64,
    )
    f1 = ImageFeatures(
        keypoints=np.column_stack([rng.uniform(0, 64, 16), rng.uniform(0, 64, 16), np.ones(16), np.zeros(16)]).astype(np.float32),
        descriptors=rng.normal(size=(16, 128)).astype(np.float32),
        responses=np.ones(16, dtype=np.float32),
        width=64,
        height=64,
    )
    fs0, fs1 = FeatureSet.from_image_features(f0), FeatureSet.from_image_features(f1)
    ms = lg.match_feature_sets_jax(fs0, fs1, filter_threshold=0.0, bucket_n=32)
    m_from_ms = ms.to_numpy()
    m_from_if = lg.match(f0, f1, filter_threshold=0.0)
    np.testing.assert_array_equal(m_from_ms, m_from_if)

    # 3. RoMaV2JAX jax.Array encode, GPU correspondence sampling parity, and ModelBuffer immutability
    rm = RoMaV2JAX(RoMaV2Config(enabled=True, setting="turbo", use_fp16_tc=False, bidirectional=False), state_dict=_make_mini_romav2_sd(seed=4))
    rm.H_lr = rm.W_lr = 64
    rgb_b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    ca_np = rm.encode_image(rgb64, store_dtype=np.float32)
    ca_jx = rm.encode_image(jnp.asarray(rgb64), store_dtype=np.float32)
    np.testing.assert_allclose(ca_jx.global_desc, ca_np.global_desc, atol=1e-4)
    cb = rm.encode_image(rgb_b, store_dtype=np.float32)

    dense_pred = rm.match_from_cached(ca_np, cb)
    pA_cpu, pB_cpu, c_cpu = sample_stratified_correspondences(
        dense_pred["warp_AB"], dense_pred["overlap_AB"], (64, 64), (64, 64), cert_threshold=0.0, max_matches=64, grid_cols=4, grid_rows=4
    )
    gpu_samples = list(rm.iter_sample_pairs_from_cached_batch([(ca_np, cb)], cert_threshold=0.0, max_matches=64, grid_cols=4, grid_rows=4))
    pA_gpu, pB_gpu, c_gpu = gpu_samples[0]
    assert pA_gpu.shape == pA_cpu.shape and pB_gpu.shape == pB_cpu.shape and c_gpu.shape == c_cpu.shape
    np.testing.assert_allclose(np.sort(c_gpu), np.sort(c_cpu), atol=1e-4)

    buf_before = jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), nnx.state(rm.model, ModelBuffer))
    opt = nnx.Optimizer(rm.model, optax.adam(1e-3), wrt=nnx.Param)
    img_a = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    img_b = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    _loss, grads = nnx.value_and_grad(lambda m: jnp.mean(m(img_a, img_b, bidirectional=False)[0] ** 2))(rm.model)
    opt.update(rm.model, grads)
    buf_after = jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), nnx.state(rm.model, ModelBuffer))
    for b0, b1 in zip(jax.tree_util.tree_leaves(buf_before), jax.tree_util.tree_leaves(buf_after)):
        np.testing.assert_array_equal(b0, b1)

    # 4. ViTBlockStack(remat=True) gradient parity vs remat=False
    base_layers = dino.model.blocks.as_scan_dict()
    stk_no = ViTBlockStack(base_layers, num_heads=4, remat=False)
    stk_re = ViTBlockStack(base_layers, num_heads=4, remat=True)
    x_tok = jnp.asarray(rng.normal(size=(1, 10, 32)).astype(np.float32))
    g_no = nnx.grad(lambda m: jnp.mean(m(x_tok) ** 2))(stk_no)
    g_re = nnx.grad(lambda m: jnp.mean(m(x_tok) ** 2))(stk_re)
    for l0, l1 in zip(jax.tree_util.tree_leaves(nnx.state(g_no)), jax.tree_util.tree_leaves(nnx.state(g_re))):
        np.testing.assert_allclose(np.asarray(l0), np.asarray(l1), rtol=1e-4, atol=1e-5)


def test_solvers_dynamic_run_lm_zero_recompile_and_ba_scene_fixed_intr() -> None:
    """Dynamic run_lm shares 1 XLA compile in global positioning and run_bundle_adjustment_scene matches run_bundle_adjustment."""
    rec, _ = _make_small_reconstruction(perturb=0.04, seed=909)
    scene, _img_ids, _pt_ids, _cam_ids = SceneState.from_reconstruction(rec, dtype="float64")
    ba_cfg = BAConfig(max_iterations=12, use_float64=True, refine_focal_length=False, refine_extra_params=False)
    _sc_out, res_sc = run_bundle_adjustment_scene(scene, cameras=None, config=ba_cfg, return_obs_errors=True)
    res_np = run_bundle_adjustment(
        np.asarray(scene.Rs),
        np.asarray(scene.ts),
        np.asarray(scene.points3d),
        [rec.cameras[1]],
        np.asarray(scene.img_cam_idx),
        np.asarray(scene.obs_img),
        np.asarray(scene.obs_pt),
        np.asarray(scene.obs_xy),
        config=ba_cfg,
        return_obs_errors=True,
    )
    assert res_sc.obs_errors is not None and res_np.obs_errors is not None
    assert abs(res_sc.final_rmse - res_np.final_rmse) < 1e-5
    np.testing.assert_allclose(res_sc.obs_errors, res_np.obs_errors, atol=1e-5)

    # Chained run_bundle_adjustment_scene(..., cameras=...) must preserve scene.cam_unified instead of overwriting with stale Camera
    rec_exact, _ = _make_small_reconstruction(perturb=0.0, seed=910)
    scene_exact, _i2, _p2, _c2 = SceneState.from_reconstruction(rec_exact, dtype="float64")
    stale_cam = Camera(1, "PINHOLE", 640, 480, np.array([420.0, 420.0, 320.0, 240.0], dtype=np.float64))
    sc_chained, res_chained = run_bundle_adjustment_scene(
        scene_exact,
        cameras=[stale_cam],
        config=BAConfig(max_iterations=0, use_float64=True, refine_focal_length=True),
    )
    assert res_chained.initial_rmse < 1e-4
    assert abs(float(np.asarray(sc_chained.cam_unified)[0, 0]) - 500.0) < 1e-4
    with pytest.raises(ValueError, match="cam_unified"):
        run_bundle_adjustment_scene(scene_exact, cameras=[stale_cam, stale_cam], config=ba_cfg)

    # Dynamic run_lm (True vs False) must share ONE XLA compile on _solve_global_positioning_joint_jit
    rng = np.random.default_rng(707)
    n_cams, n_pts = 4, 24
    Rs = np.broadcast_to(np.eye(3, dtype=np.float64), (n_cams, 3, 3)).copy()
    Cs_gt = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.1, 0.0], [3.0, -0.1, 0.0]], dtype=np.float64)
    X_gt = rng.uniform([-1.0, -0.8, 4.0], [4.0, 0.8, 7.0], size=(n_pts, 3))
    obs_img, obs_pt, obs_uv = [], [], []
    for i in range(n_cams):
        for p in range(n_pts):
            d = X_gt[p] - Cs_gt[i]
            obs_img.append(i)
            obs_pt.append(p)
            obs_uv.append(d[:2] / d[2])
    solve_global_positioning_joint_gpu(
        n_cams, Rs, np.asarray(obs_img, np.int32), np.asarray(obs_pt, np.int32), np.asarray(obs_uv, np.float64), n_pts,
        lm_iters=5,
    )
    cache_after_true = _solve_global_positioning_joint_jit._cache_size()
    solve_global_positioning_joint_gpu(
        n_cams, Rs, np.asarray(obs_img, np.int32), np.asarray(obs_pt, np.int32), np.asarray(obs_uv, np.float64), n_pts,
        lm_iters=0,
    )
    assert _solve_global_positioning_joint_jit._cache_size() == cache_after_true


def test_fast_nnx_split_mutation_and_invalidation_safety() -> None:
    """fast_nnx_split preserves live Optimizer.update visibility and invalidates on bool/int, array, and empty nnx.List edits."""

    class _ToyMod(nnx.Module):
        def __init__(self) -> None:
            self.w = nnx.Param(jnp.array([1.0, 2.0], dtype=jnp.float32))
            self.flag: object = False

    m = _ToyMod()
    gd0, st0 = fast_nnx_split(m)
    gd1, st1 = fast_nnx_split(m)
    assert gd0 is gd1
    np.testing.assert_array_equal(np.asarray(st0.w[...]), np.asarray(st1.w[...]))

    w0_np = np.asarray(st0.w[...]).copy()
    # 1. nnx.Optimizer.update live visibility while reusing identical cached GraphDef
    opt = nnx.Optimizer(m, optax.sgd(0.1), wrt=nnx.Param)
    grads = nnx.grad(lambda mod: jnp.sum(mod.w[...] ** 2))(m)
    opt.update(m, grads)
    gd2, st2 = fast_nnx_split(m)
    assert gd2 is gd0
    assert not np.allclose(np.asarray(st2.w[...]), w0_np)
    np.testing.assert_allclose(np.asarray(st2.w[...]), np.asarray(m.w[...]), atol=0.0)

    # 2. bool -> int static attribute swap invalidates cache cleanly
    m.flag = 0
    gd_int, _ = fast_nnx_split(m)
    gd_ref_int, _ = nnx.split(m)
    assert gd_int == gd_ref_int and gd_int is not gd0

    # 3. Replacing scalar static attr with multi-element array must not raise truthiness ValueError
    m.flag = nnx.data(np.zeros((2, 2), dtype=np.float32))
    gd_arr, _ = fast_nnx_split(m)
    gd_ref_arr, _ = nnx.split(m)
    assert gd_arr == gd_ref_arr

    # 4. Unvisited empty nnx.List mutation must never return stale GraphDef
    class _ListHolder(nnx.Module):
        def __init__(self) -> None:
            self.w = nnx.Param(jnp.ones((2,), dtype=jnp.float32))
            self.layers = nnx.List([])

    lh = _ListHolder()
    gd_l0, _ = fast_nnx_split(lh)
    lh.layers.append(_ToyMod())
    gd_l1, st_l1 = fast_nnx_split(lh)
    gd_ref_l1, st_ref_l1 = nnx.split(lh)
    assert gd_l1 == gd_ref_l1 and gd_l1 != gd_l0
    assert len(jax.tree_util.tree_leaves(st_l1)) == len(jax.tree_util.tree_leaves(st_ref_l1))


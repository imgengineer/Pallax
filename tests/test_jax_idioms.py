"""Regression tests for idiomatic JAX autodiff, PyTrees, XLA cache sharing, Flax NNX, and API precision."""

from __future__ import annotations

import ast
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image

from pallax.api import bundle_adjust, extract_features, match_features
from pallax.config import (
    ALIKEDLightGlueConfig,
    BAConfig,
    DINOConfig,
    MatchConfig,
    PipelineConfig,
    RoMaV2Config,
    SiftConfig,
    SuperPointLightGlueConfig,
)
from pallax.data.dataloader import iter_feature_images
from pallax.features.sift import _build_and_extract_octave_jax, _build_inc_blur_table, extract_sift_from_gray
from pallax.geometry.camera import (
    Camera,
    undistort_normalized,
    undistort_normalized_unified,
    unproject_pixels,
    unproject_pixels_brown_conrady,
)
from pallax.geometry.se3 import (
    safe_norm,
    safe_normalize,
    solve_cubic_all_real_roots,
    solve_cubic_real_root,
    triangulation_angle_rad,
)
from pallax.geometry.triangulation import triangulate_two_view_dlt
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np
from pallax.nn import (
    ALIKEDPretrainedJAX,
    DINOBackboneJAX,
    DINORetrieverJAX,
    PretrainedLightGlueJAX,
    RoMaV2,
    RoMaV2JAX,
    SuperPointJAX,
)
from pallax.nn.ops import nnx_apply_jit
from pallax.nn.romav2 import RoMaV2ArchSpec
from pallax.solvers.bundle_adjustment import run_bundle_adjustment
from pallax.solvers.bundle_adjustment.caspar import _run_ba_lm_caspar_gpu
from pallax.solvers.bundle_adjustment.ceres import _run_ba_lm_gpu
from pallax.types import (
    GlobalPosLMState,
    HomographyLMState,
    HomographyTrialState,
    PoseState,
    RigLMInnerState,
    RotAvgLMState,
    SceneState,
    SiftRefineState,
)
from tests.test_aliked_romav2 import _make_mini_aliked_sd, _make_mini_lg_pth_sd, _make_mini_romav2_sd
from tests.test_dino_features import _make_synthetic_dinov3_dir
from tests.test_flax_jax_architecture import _make_mini_superpoint_sd


def test_camera_undistort_and_unproject_reverse_mode_autodiff() -> None:
    """undistort_* and unproject_* support reverse-mode jax.grad / jax.jacrev matching finite differences."""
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
    pix = jnp.array([[360.0, 210.0], [260.0, 290.0]], dtype=jnp.float32)

    for cam in models:
        u_arr = jnp.asarray(cam.to_unified(), dtype=jnp.float32)
        u_batch = jnp.broadcast_to(u_arr[None, :], (2, u_arr.shape[0]))

        # Reverse-mode jacrev on unproject_pixels (exercises undistort_normalized_unified)
        jac_pix = jax.jacrev(lambda p, ub=u_batch: unproject_pixels(p, ub))(pix)
        assert jac_pix.shape == (2, 2, 2, 2)
        assert np.all(np.isfinite(np.asarray(jac_pix)))
        assert np.linalg.norm(np.asarray(jac_pix)) > 1e-4

        # Reverse-mode grad w.r.t. camera parameters on undistort_normalized_unified
        xd = jnp.array([[0.12, -0.08], [-0.09, 0.14]], dtype=jnp.float32)

        def _loss_cam(u_p: jax.Array, xd_in: jax.Array = xd) -> jax.Array:
            uu = undistort_normalized_unified(xd_in, jnp.broadcast_to(u_p[None, :], (2, u_p.shape[0])), num_iters=6)
            return jnp.sum(uu**2)

        g_cam = jax.grad(_loss_cam)(u_arr)
        assert np.all(np.isfinite(np.asarray(g_cam)))

        # Finite-difference check on undistort_normalized_unified w.r.t. distorted coords
        def _loss_x(x_in: jax.Array, ub: jax.Array = u_batch) -> jax.Array:
            return jnp.sum(undistort_normalized_unified(x_in, ub, num_iters=6) ** 2)

        g_ad = np.asarray(jax.grad(_loss_x)(xd))
        eps = 1e-3
        g_fd = np.zeros_like(g_ad)
        xd_np = np.asarray(xd)
        for i in range(2):
            for j in range(2):
                xp = xd_np.copy()
                xm = xd_np.copy()
                xp[i, j] += eps
                xm[i, j] -= eps
                g_fd[i, j] = (float(_loss_x(jnp.asarray(xp))) - float(_loss_x(jnp.asarray(xm)))) / (2.0 * eps)
        np.testing.assert_allclose(g_ad, g_fd, rtol=3e-2, atol=2e-3)

    # Also verify undistort_normalized and unproject_pixels_brown_conrady reverse-mode grad
    bc_cam = Camera(10, "OPENCV", 640, 480, np.array([520.0, 515.0, 320.0, 240.0, -0.07, 0.015, 0.001, -0.001]))
    u_bc = jnp.broadcast_to(jnp.asarray(bc_cam.to_unified(), dtype=jnp.float32)[None, :], (2, 17))
    g_bc = jax.grad(lambda p: jnp.sum(unproject_pixels_brown_conrady(p, u_bc) ** 2))(pix)
    assert np.all(np.isfinite(np.asarray(g_bc))) and np.linalg.norm(np.asarray(g_bc)) > 1e-4

    g_rad = jax.grad(
        lambda x: jnp.sum(
            undistort_normalized(
                x, jnp.float32(-0.08), jnp.float32(0.02), jnp.float32(0.001), jnp.float32(-0.001)
            )
            ** 2
        )
    )(jnp.array([[0.15, -0.10]], dtype=jnp.float32))
    assert np.all(np.isfinite(np.asarray(g_rad))) and np.linalg.norm(np.asarray(g_rad)) > 1e-3


def test_geometry_and_scene_state_nan_free_autodiff_at_degeneracies() -> None:
    """AD-safe norm, cubic roots, triangulation angle, two-view triangulation, and SceneState never emit NaN grads."""
    zero3 = jnp.zeros((3,), dtype=jnp.float32)
    g_sn = jax.grad(lambda v: safe_norm(v))(zero3)
    g_snorm = jax.grad(lambda v: jnp.sum(safe_normalize(v)))(zero3)
    assert np.all(np.isfinite(np.asarray(g_sn)))
    assert np.all(np.isfinite(np.asarray(g_snorm)))

    # Triangulation angle at exact collinear, antiparallel, coincident-with-camera, and normal points
    pts_deg = jnp.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 2.0]],
        dtype=jnp.float32,
    )
    c1 = jnp.zeros((4, 3), dtype=jnp.float32)
    c2 = jnp.broadcast_to(jnp.array([[1.0, 0.0, 0.0]], dtype=jnp.float32), (4, 3))
    g_p, g_c1, g_c2 = jax.grad(
        lambda p, a, b: jnp.sum(triangulation_angle_rad(p, a, b)), argnums=(0, 1, 2)
    )(pts_deg, c1, c2)
    assert np.all(np.isfinite(np.asarray(g_p)))
    assert np.all(np.isfinite(np.asarray(g_c1)))
    assert np.all(np.isfinite(np.asarray(g_c2)))

    # Cubic root solvers across positive, zero, negative discriminants and all-zero coefficients
    a = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    b = jnp.array([0.0, -3.0, 0.0, 0.0], dtype=jnp.float32)
    c = jnp.array([0.0, 3.0, -3.0, 1.0], dtype=jnp.float32)
    d = jnp.array([0.0, -1.0, 0.0, 1.0], dtype=jnp.float32)
    g_r1 = jax.grad(lambda bb, cc, dd: jnp.sum(solve_cubic_real_root(a, bb, cc, dd)), argnums=(0, 1, 2))(b, c, d)
    g_r3 = jax.grad(lambda bb, cc, dd: jnp.sum(solve_cubic_all_real_roots(a, bb, cc, dd)[0]), argnums=(0, 1, 2))(
        b, c, d
    )
    assert all(np.all(np.isfinite(np.asarray(g))) for g in (*g_r1, *g_r3))

    # Two-view triangulation AD (including parallel rays)
    R = jnp.eye(3, dtype=jnp.float32)
    t0 = jnp.zeros((3,), dtype=jnp.float32)
    t = jnp.array([-1.0, 0.0, 0.0], dtype=jnp.float32)
    x1 = jnp.array([[0.1, 0.05], [-0.2, 0.1], [0.0, 0.0]], dtype=jnp.float32)
    x2 = jnp.array([[-0.1, 0.05], [-0.4, 0.1], [0.0, 0.0]], dtype=jnp.float32)
    g_t = jax.grad(lambda tv: jnp.sum(triangulate_two_view_dlt(R, t0, R, tv, x1, x2) ** 2))(t)
    assert np.all(np.isfinite(np.asarray(g_t))) and np.linalg.norm(np.asarray(g_t)) > 0.0

    # SceneState differentiable projection & reprojection_errors (including exact zero residual)
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0]))
    Rs = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3))
    ts = jnp.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=jnp.float32)
    pts = jnp.array([[0.0, 0.0, 5.0], [0.5, -0.2, 4.0]], dtype=jnp.float32)
    cam_u = jnp.asarray(cam.to_unified(), dtype=jnp.float32)[None, :]
    scene_init = SceneState(
        Rs=Rs,
        ts=ts,
        points3d=pts,
        cam_unified=cam_u,
        img_cam_idx=jnp.array([0, 0], dtype=jnp.int32),
        obs_img=jnp.array([0, 1], dtype=jnp.int32),
        obs_cam=jnp.array([0, 0], dtype=jnp.int32),
        obs_pt=jnp.array([0, 1], dtype=jnp.int32),
        obs_xy=jnp.array([[320.0, 240.0], [321.0, 215.0]], dtype=jnp.float32),  # obs 0 has exact 0 error!
        obs_mask=jnp.ones((2,), dtype=jnp.float32),
    )
    proj0, depth0 = scene_init.project_observations()
    assert proj0.shape == (2, 2) and depth0.shape == (2,)
    g_scene = jax.jit(jax.grad(lambda s: jnp.sum(s.reprojection_errors()[0]), allow_int=True))(scene_init)
    assert isinstance(g_scene, SceneState)
    for arr in (g_scene.Rs, g_scene.ts, g_scene.points3d, g_scene.cam_unified, g_scene.obs_xy):
        assert np.all(np.isfinite(np.asarray(arr)))
    assert np.linalg.norm(np.asarray(g_scene.points3d)) > 0.0

    # PoseState.__getitem__ indexing
    poses = scene_init.poses
    p0 = poses[0]
    p_slice = poses[:1]
    assert isinstance(p0, PoseState) and p0.Rs.shape == (3, 3) and p0.ts.shape == (3,)
    assert isinstance(p_slice, PoseState) and p_slice.Rs.shape == (1, 3, 3) and p_slice.ts.shape == (1, 3)


def test_new_solver_and_geometry_pytrees_roundtrip() -> None:
    """All newly registered solver/geometry state dataclasses flatten/unflatten cleanly under jit."""
    z0 = jnp.array(0, dtype=jnp.int32)
    zf = jnp.array(0.0, dtype=jnp.float32)
    zb = jnp.array(False)
    z1 = jnp.zeros((2,), dtype=jnp.float32)
    z2 = jnp.zeros((2, 3), dtype=jnp.float32)
    z3 = jnp.zeros((3, 3), dtype=jnp.float32)

    states = [
        HomographyLMState(H=z3, res=z1, sq=z1, cost=zf, lam=zf, done=zb),
        HomographyTrialState(H=z3, res=z1, sq=z1, cost=zf, lam=zf, accepted=zb, step_small=zb),
        SiftRefineState(s=z0, y=z0, x=z0, dx=zf, dy=zf, ds=zf, ok=zb),
        RigLMInnerState(
            trial=z0, frame_Rs=z3, frame_ts=z2, sensor_Rs=z3, sensor_ts=z2,
            pts=z2, cost=zf, rmse=zf, lam=zf, accepted=zb, converged=zb,
        ),
        GlobalPosLMState(it=z0, C=z2, X=z2, scales=z1, lam=zf, small_cnt=z0, stalled=zb),
        RotAvgLMState(it=z0, Rs=z3, lam=zf, eff_step=zf),
    ]
    for st in states:
        leaves, treedef = jax.tree_util.tree_flatten(st)
        rebuilt = jax.jit(lambda x: x)(jax.tree_util.tree_unflatten(treedef, leaves))
        assert type(rebuilt) is type(st)
        for a, b in zip(leaves, jax.tree_util.tree_leaves(rebuilt)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_zero_extra_xla_compiles_for_dynamic_sift_and_ba_hyperparams() -> None:
    """Dynamic SIFT sigma_base and BA pcg_max_iters / adaptive_pcg_tol do not trigger XLA recompilation."""
    rng = np.random.default_rng(20261)

    # 1. SIFT octave kernel: changing sigma_base with fixed w_table shape -> 0 extra compiles
    img = jnp.asarray(rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32))
    w_tab = jnp.asarray(_build_inc_blur_table((1.0, 1.2, 1.4, 1.6, 1.8)))
    _build_and_extract_octave_jax(img, 1.6, 0.006, 10.0, 0.8, 3.0, w_tab, 3, 256, 2, True, False, 1)
    c_before = _build_and_extract_octave_jax._cache_size()
    _build_and_extract_octave_jax(img, 1.9, 0.012, 12.0, 0.7, 2.5, w_tab, 3, 256, 2, True, False, 1)
    assert _build_and_extract_octave_jax._cache_size() == c_before

    # Smoke check extract_sift_from_gray with varied sigma_base
    g_img = rng.uniform(0.0, 1.0, size=(96, 128)).astype(np.float32)
    f_a = extract_sift_from_gray(g_img, config=SiftConfig(num_octaves=2, max_num_features=128, sigma_base=1.6))
    f_b = extract_sift_from_gray(g_img, config=SiftConfig(num_octaves=2, max_num_features=128, sigma_base=1.8))
    assert f_a.keypoints.ndim == 2 and f_b.keypoints.ndim == 2

    # 2. Bundle Adjustment: varying pcg_max_iters and adaptive_pcg_tol -> 0 extra compiles
    cam = Camera(1, "SIMPLE_PINHOLE", 640, 480, np.array([500.0, 320.0, 240.0]))
    Rs = np.broadcast_to(np.eye(3, dtype=np.float64), (3, 3, 3)).copy()
    ts = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [-1.0, 0.1, 0.0]], dtype=np.float64)
    pts = rng.uniform([-1.0, -0.8, 3.0], [1.0, 0.8, 6.0], size=(24, 3)).astype(np.float64)
    obs_img, obs_pt, obs_xy = [], [], []
    for i in range(3):
        for p in range(24):
            pc = Rs[i] @ pts[p] + ts[i]
            u = 500.0 * pc[0] / pc[2] + 320.0
            v = 500.0 * pc[1] / pc[2] + 240.0
            obs_img.append(i)
            obs_pt.append(p)
            obs_xy.append([u + rng.normal(0, 0.3), v + rng.normal(0, 0.3)])
    obs_img_a = np.array(obs_img, dtype=np.int32)
    obs_pt_a = np.array(obs_pt, dtype=np.int32)
    obs_xy_a = np.array(obs_xy, dtype=np.float64)
    img_cam = np.zeros((3,), dtype=np.int32)

    # CERES PCG solver (dense_schur_max_cams=0 forces PCG path)
    cfg_ceres_1 = BAConfig(
        max_iterations=3,
        backend="ceres",
        dense_schur_max_cams=0,
        pcg_max_iters=30,
        use_float64=False,
    )
    cfg_ceres_2 = cfg_ceres_1.replace(pcg_max_iters=60)
    run_bundle_adjustment(Rs, ts, pts, [cam], img_cam, obs_img_a, obs_pt_a, obs_xy_a, config=cfg_ceres_1)
    c_ceres = _run_ba_lm_gpu._cache_size()
    run_bundle_adjustment(Rs, ts, pts, [cam], img_cam, obs_img_a, obs_pt_a, obs_xy_a, config=cfg_ceres_2)
    assert _run_ba_lm_gpu._cache_size() == c_ceres

    # CASPAR solver: varying caspar_pcg_max_iters and caspar_adaptive_pcg_tol
    cfg_caspar_1 = BAConfig(
        max_iterations=3,
        backend="caspar",
        caspar_solver_iter_max=3,
        caspar_pcg_max_iters=10,
        caspar_adaptive_pcg_tol=False,
        use_float64=False,
    )
    cfg_caspar_2 = cfg_caspar_1.replace(caspar_pcg_max_iters=20, caspar_adaptive_pcg_tol=True)
    run_bundle_adjustment(Rs, ts, pts, [cam], img_cam, obs_img_a, obs_pt_a, obs_xy_a, config=cfg_caspar_1)
    c_caspar = _run_ba_lm_caspar_gpu._cache_size()
    run_bundle_adjustment(Rs, ts, pts, [cam], img_cam, obs_img_a, obs_pt_a, obs_xy_a, config=cfg_caspar_2)
    assert _run_ba_lm_caspar_gpu._cache_size() == c_caspar


def test_nnx_cross_instance_xla_cache_sharing_and_romav2_end_to_end_training(tmp_path: Path) -> None:
    """All 5 Flax NNX wrappers share XLA cache across instances, and RoMaV2.__call__ trains end-to-end."""
    rng = np.random.default_rng(4242)

    # 1. SuperPointJAX cross-instance XLA cache sharing
    sp_cfg = SuperPointLightGlueConfig(enabled=True, use_fp16_tc=False)
    sp1 = SuperPointJAX(sp_cfg, tensors=_make_mini_superpoint_sd(seed=1))
    sp2 = SuperPointJAX(sp_cfg, tensors=_make_mini_superpoint_sd(seed=2))
    gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32)).astype(np.float32))
    sp1.forward_preprocessed(gray)
    cache_after_sp1 = nnx_apply_jit._cache_size()
    sp2.forward_preprocessed(gray)
    assert nnx_apply_jit._cache_size() == cache_after_sp1

    # 2. ALIKEDPretrainedJAX cross-instance XLA cache sharing
    ak_cfg = ALIKEDLightGlueConfig(enabled=True, use_fp16_tc=False)
    ak1 = ALIKEDPretrainedJAX(ak_cfg, state_dict=_make_mini_aliked_sd(seed=3))
    ak2 = ALIKEDPretrainedJAX(ak_cfg, state_dict=_make_mini_aliked_sd(seed=4))
    rgb32 = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)).astype(np.float32))
    ak1._dense_jit(ak1._state, rgb32)
    cache_after_ak1 = nnx_apply_jit._cache_size()
    ak2._dense_jit(ak2._state, rgb32)
    assert nnx_apply_jit._cache_size() == cache_after_ak1

    # 3. PretrainedLightGlueJAX cross-instance XLA cache sharing
    lg1 = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=5), use_fp16_tc=False)
    lg2 = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=6), use_fp16_tc=False)
    k0 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(8, 2)).astype(np.float32))
    k1 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(8, 2)).astype(np.float32))
    d0 = jnp.asarray(rng.normal(size=(8, 128)).astype(np.float32))
    d1 = jnp.asarray(rng.normal(size=(8, 128)).astype(np.float32))
    msk = jnp.ones((8,), dtype=bool)
    lg1._forward_jit(lg1._state, k0, k1, d0, d1, msk, msk)
    cache_after_lg1 = nnx_apply_jit._cache_size()
    lg2._forward_jit(lg2._state, k0, k1, d0, d1, msk, msk)
    assert nnx_apply_jit._cache_size() == cache_after_lg1

    # 4. DINOBackboneJAX cross-instance XLA cache sharing + NumPy DINORetrieverJAX.retrieve_query
    dino_dir = _make_synthetic_dinov3_dir(tmp_path / "dino_shared", hidden_size=32, num_heads=4, num_layers=1)
    d1_bb = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    d2_bb = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    d_in = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    d1_bb.forward_preprocessed(d_in)
    cache_after_d1 = nnx_apply_jit._cache_size()
    d2_bb.forward_preprocessed(d_in)
    assert nnx_apply_jit._cache_size() == cache_after_d1

    retriever = DINORetrieverJAX(DINOConfig(enabled=True, mode="retrieval", max_image_size=32), backbone=d1_bb)
    q_rgb = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
    _cls, _pm, q_vec = d1_bb.extract_single(q_rgb, max_image_size=32)
    db_vecs = {1: q_vec.copy(), 2: -q_vec.copy(), 3: rng.normal(size=q_vec.shape).astype(np.float32)}
    hits = retriever.retrieve_query(q_rgb, db_vecs, num_neighbors=2, exclude_image_id=1)
    assert len(hits) == 2 and all(iid != 1 for iid, _s in hits)

    # 5. RoMaV2JAX: hashable RoMaV2ArchSpec, zero __int__/ndarray in GraphDef, cache sharing, & end-to-end __call__ training
    rm_cfg = RoMaV2Config(enabled=True, setting="turbo", use_fp16_tc=False, bidirectional=False)
    rm1 = RoMaV2JAX(rm_cfg, state_dict=_make_mini_romav2_sd(seed=7))
    rm2 = RoMaV2JAX(rm_cfg, state_dict=_make_mini_romav2_sd(seed=8))
    rm1.H_lr = rm1.W_lr = rm2.H_lr = rm2.W_lr = 64

    assert isinstance(rm1.model, RoMaV2)
    assert isinstance(rm1.model.spec, RoMaV2ArchSpec)
    assert isinstance(hash(rm1.model.spec), int)
    assert rm1.dims["dino_heads"] == rm1.model.spec.dino_heads
    gd, _st = nnx.split(rm1.model)
    assert "ndarray" not in repr(gd)
    assert "__int__" not in repr(gd)

    rgb_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    rgb_b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    ca1 = rm1.encode_image(rgb_a, store_dtype=np.float32)
    cb1 = rm1.encode_image(rgb_b, store_dtype=np.float32)
    rm1.match_from_cached(ca1, cb1)
    cache_after_rm1 = nnx_apply_jit._cache_size()
    ca2 = rm2.encode_image(rgb_a, store_dtype=np.float32)
    cb2 = rm2.encode_image(rgb_b, store_dtype=np.float32)
    rm2.match_from_cached(ca2, cb2)
    assert nnx_apply_jit._cache_size() == cache_after_rm1

    # End-to-end differentiable RoMaV2.__call__ training step with nnx.value_and_grad + optax
    img_a = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    img_b = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    opt = nnx.Optimizer(rm1.model, optax.adam(1e-4), wrt=nnx.Param)

    def _roma_loss(m: RoMaV2) -> jax.Array:
        w_ab, c_ab, w_ba, c_ba = m(img_a, img_b, bidirectional=False)
        assert w_ba is None and c_ba is None
        return jnp.mean(w_ab**2) + jnp.mean(c_ab**2)

    @nnx.jit
    def _step(m, o):
        loss, grads = nnx.value_and_grad(_roma_loss)(m)
        o.update(m, grads)
        return loss, grads

    @nnx.jit
    def _eval_loss(m):
        return _roma_loss(m)

    loss0, grads0 = _step(rm1.model, opt)
    loss1 = _eval_loss(rm1.model)
    grad_leaves = jax.tree_util.tree_leaves(nnx.state(grads0))
    assert any(np.linalg.norm(np.asarray(g)) > 0.0 for g in grad_leaves)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grad_leaves)
    assert np.isfinite(float(loss1)) and float(loss1) < float(loss0)


def test_api_bundle_adjust_preserves_fp64_when_x64_starts_disabled() -> None:
    """api.bundle_adjust(use_float64=True) does not truncate FP64 world coords when jax_enable_x64 starts False."""
    prev_x64 = bool(jax.config.jax_enable_x64)
    try:
        jax.config.update("jax_enable_x64", False)
        # Large world coordinate offset (1e7 m) where float32 has ~1.0m ULP quantization error!
        offset = np.array([1.0e7, -2.0e7, 5.0e6], dtype=np.float64)
        cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
        rng = np.random.default_rng(99)
        rel_pts = rng.uniform([-1.5, -1.0, 4.0], [1.5, 1.0, 8.0], size=(20, 3)).astype(np.float64)
        world_pts = rel_pts + offset[None, :]
        # Camera centers near `offset`; t_i = -R_i @ C_i so R_i @ X + t_i = R_i @ (X - C_i)
        cam_centers = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=np.float64) + offset[None, :]
        R_eye = np.eye(3, dtype=np.float64)
        q_eye = rotmat_to_qvec_np(R_eye)

        images = {}
        points3d = {}
        for i in range(3):
            tvec = -(R_eye @ cam_centers[i])
            xys = np.zeros((20, 2), dtype=np.float64)
            p3d_ids = np.arange(1, 21, dtype=np.int64)
            for p in range(20):
                pc = R_eye @ world_pts[p] + tvec
                xys[p, 0] = 500.0 * pc[0] / pc[2] + 320.0
                xys[p, 1] = 500.0 * pc[1] / pc[2] + 240.0
            images[i + 1] = RegisteredImage(
                image_id=i + 1, name=f"im{i}.png", camera_id=1, qvec=q_eye.copy(), tvec=tvec, xys=xys, point3D_ids=p3d_ids
            )
        for p in range(20):
            points3d[p + 1] = Point3D(
                point3D_id=p + 1,
                xyz=world_pts[p].copy(),
                rgb=np.array([128, 128, 128], dtype=np.uint8),
                error=0.0,
                image_ids=np.array([1, 2, 3], dtype=np.int32),
                point2D_idxs=np.array([p, p, p], dtype=np.int32),
            )
        rec = Reconstruction(cameras={1: cam}, images=images, points3D=points3d)

        refined, res = bundle_adjust(rec, config=BAConfig(max_iterations=5, use_float64=True))
        # If FP64 had been truncated to FP32 before BA, initial_rmse would blow up to >50 pixels!
        assert res.initial_rmse < 1e-4, f"FP64 truncated before BA: initial_rmse={res.initial_rmse}"
        assert res.final_rmse < 1e-4
        for pid, pt in refined.points3D.items():
            np.testing.assert_allclose(pt.xyz, world_pts[pid - 1], atol=1e-4, rtol=0.0)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)


def test_api_jax_array_inputs_model_reuse_and_dataloader_rgb_only(tmp_path: Path) -> None:
    """API accepts jax.Array images, reuses passed NNX extractor/matcher, and dataloader skips gray when requested."""
    rng = np.random.default_rng(777)

    # 1. extract_features accepts jax.Array inputs and reuses passed extractor without reloading
    sp_cfg = SuperPointLightGlueConfig(enabled=True, keypoint_threshold=0.001, max_num_keypoints=32, use_fp16_tc=False)
    sp = SuperPointJAX(sp_cfg, tensors=_make_mini_superpoint_sd(seed=15))
    jax_imgs = [jnp.asarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)) for _ in range(2)]
    feats = extract_features(jax_imgs, backend="superpoint", extractor=sp)
    assert set(feats.keys()) == {1, 2}

    # 2. match_features reuses passed LightGlue matcher
    lg = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(32, False, seed=16), use_fp16_tc=False)
    matches = match_features(
        feats,
        config=MatchConfig(matcher_type="lightglue_aliked", min_num_matches=1),
        matcher=lg,
    )
    assert isinstance(matches, dict)

    # 3. PipelineConfig.effective_match_config matches DINO override rules
    pcfg = PipelineConfig(dino=DINOConfig(enabled=True, mode="dense_grid", retrieval_num_neighbors=12), match=MatchConfig(mode="dino"))
    eff_m = pcfg.effective_match_config()
    assert eff_m.max_distance == 1.05 and eff_m.max_ratio == 0.90 and eff_m.vocab_tree_num_neighbors == 12

    # 4. iter_feature_images(..., return_gray=False) skips grayscale allocation and keeps zero-JAX boundary
    img_paths = []
    for k in range(2):
        p = tmp_path / f"img_{k}.png"
        Image.fromarray(rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8)).save(p)
        img_paths.append(p)
    samples = list(iter_feature_images(img_paths, max_image_size=64, return_gray=False))
    assert len(samples) == 2
    assert all(s.gray is None and s.rgb.shape == (48, 64, 3) for s in samples)

    # Confirm pallax/data/{dataloader,exif}.py maintain a zero-JAX boundary for Grain workers
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("pallax/data/dataloader.py", "pallax/data/exif.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (alias.name == "jax" or alias.name.startswith("jax.")), f"{rel} imports {alias.name}"
                    assert not (alias.name == "flax" or alias.name.startswith("flax.")), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not (node.module == "jax" or node.module.startswith("jax.")), f"{rel} imports {node.module}"
                assert not (node.module == "flax" or node.module.startswith("flax.")), f"{rel} imports {node.module}"

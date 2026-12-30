"""Targeted regression tests covering all P0 code-review fixes across API, CLI, NNX, Kernels, Solvers & MVS."""

from __future__ import annotations

import argparse
import io
import pickle
import struct
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from pallax.api import ReconstructionOutput, bundle_adjust, reconstruct
from pallax.cli.commands import cmd_model
from pallax.cli.config_cli import apply_overrides, parse_config_overrides
from pallax.config import (
    ALIKEDLightGlueConfig,
    BAConfig,
    ConfigBase,
    GlobalSfMConfig,
    HierarchicalSfMConfig,
    MatchConfig,
    MVSConfig,
    PipelineConfig,
    PnPConfig,
    RoMaV2Config,
    SfMConfig,
    SuperPointLightGlueConfig,
)
from pallax.dense.fusion import _voxel_merge_gpu
from pallax.dense.meshing import poisson_surface_reconstruction
from pallax.dense.mvs.runner import _pack_padded_src_arrays, run_patchmatch_mvs
from pallax.features.matching import match_image_pairs_gpu
from pallax.features.sift import ImageFeatures
from pallax.geometry.camera import Camera
from pallax.geometry.pnp import estimate_absolute_pose
from pallax.geometry.se3 import rotmat_to_qvec_np
from pallax.geometry.two_view import TwoViewGeometry
from pallax.geometry.undistort import UndistortedView, rectify_stereo_pair_gpu, undistort_view
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, read_ply, write_ply
from pallax.kernels.distributed import sharded_match_pairs_batch, sharded_patchmatch_mvs
from pallax.nn import (
    ALIKEDPretrainedJAX,
    DINOBackboneJAX,
    PretrainedLightGlueJAX,
    RoMaV2JAX,
    SuperPointJAX,
)
from pallax.nn.checkpoints import download_cached_file, load_pytorch_checkpoint_numpy
from pallax.nn.dino import _extract_dense_grid_features
from pallax.nn.ops import deform_conv2d_nhwc, max_pool_2x2_nhwc, simple_nms_2d
from pallax.nn.romav2 import merge_dense_matches_to_sfm_tracks, sample_stratified_correspondences
from pallax.solvers.bundle_adjustment.common import _invert_spd_blocks_with_fallback
from pallax.solvers.bundle_adjustment.rig import run_rig_bundle_adjustment
from pallax.solvers.global_sfm.mapper import GlobalSfMMapper, _TrackCSR
from pallax.solvers.sfm.mapper import ImageMeta, IncrementalSfMMapper
from pallax.types import SceneState
from tests.test_aliked_romav2 import _make_mini_aliked_sd, _make_mini_lg_pth_sd, _make_mini_romav2_sd
from tests.test_dino_features import _make_synthetic_dinov3_dir
from tests.test_flax_jax_architecture import _make_mini_superpoint_sd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_rec(
    n_cams: int = 3,
    n_pts: int = 40,
    *,
    prior_focal_length: bool = True,
    noise_px: float = 0.0,
    seed: int = 42,
) -> Reconstruction:
    rng = np.random.default_rng(seed)
    cam = Camera(
        1,
        "PINHOLE",
        320,
        240,
        np.array([280.0, 280.0, 160.0, 120.0], dtype=np.float64),
        prior_focal_length=prior_focal_length,
    )
    pts3d = np.column_stack(
        [
            rng.uniform(-1.5, 1.5, size=n_pts),
            rng.uniform(-1.0, 1.0, size=n_pts),
            rng.uniform(4.0, 7.0, size=n_pts),
        ]
    )
    rec = Reconstruction(cameras={1: cam})
    obs_by_pt: Dict[int, tuple[list[int], list[int]]] = {p + 1: ([], []) for p in range(n_pts)}
    for ci in range(n_cams):
        iid = ci + 1
        ang = (ci - (n_cams - 1) / 2.0) * 0.12
        c_a, s_a = np.cos(ang), np.sin(ang)
        R = np.array([[c_a, 0.0, s_a], [0.0, 1.0, 0.0], [-s_a, 0.0, c_a]], dtype=np.float64)
        C = np.array([(ci - (n_cams - 1) / 2.0) * 0.6, 0.05 * ci, 0.0], dtype=np.float64)
        t = -R @ C
        X_c = (R @ pts3d.T).T + t
        u = cam.params[0] * (X_c[:, 0] / X_c[:, 2]) + cam.params[2]
        v = cam.params[1] * (X_c[:, 1] / X_c[:, 2]) + cam.params[3]
        xys = np.column_stack([u, v])
        if noise_px > 0.0:
            xys = xys + rng.normal(scale=noise_px, size=xys.shape)
        p3d_ids = np.arange(1, n_pts + 1, dtype=np.int64)
        rec.images[iid] = RegisteredImage(
            image_id=iid,
            name=f"img_{iid:02d}.png",
            camera_id=1,
            qvec=rotmat_to_qvec_np(R),
            tvec=t,
            xys=xys,
            point3D_ids=p3d_ids,
        )
        for p in range(n_pts):
            obs_by_pt[p + 1][0].append(iid)
            obs_by_pt[p + 1][1].append(p)
    for pid in range(1, n_pts + 1):
        iids, kidxs = obs_by_pt[pid]
        rec.points3D[pid] = Point3D(
            point3D_id=pid,
            xyz=pts3d[pid - 1].copy(),
            rgb=np.array([120, 140, 160], dtype=np.uint8),
            error=0.0,
            image_ids=np.asarray(iids, dtype=np.int32),
            point2D_idxs=np.asarray(kidxs, dtype=np.int32),
        )
    return rec


def _make_feats(kpts: np.ndarray, desc: np.ndarray, w: int = 64, h: int = 64) -> ImageFeatures:
    return ImageFeatures(
        keypoints=kpts,
        descriptors=desc,
        responses=np.ones((kpts.shape[0],), dtype=np.float32),
        width=w,
        height=h,
    )


def _write_synthetic_pth_zip(path: Path, data_pkl: bytes, blobs: Dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", data_pkl)
        for key, raw in blobs.items():
            zf.writestr(f"archive/data/{key}", raw)
    return path


# ---------------------------------------------------------------------------
# 1. API, Config, CLI & PLY I/O P0 Fixes
# ---------------------------------------------------------------------------

def test_api_reconstruct_hierarchical_dense_and_image_formats(tmp_path: Path) -> None:
    """reconstruct() normalizes gray/RGBA, returns single Reconstruction for hierarchical, and runs dense in-memory."""
    from PIL import Image
    from benchmarks.benchmark_synthetic_e2e import generate_dataset

    img_dir = tmp_path / "synth_p0"
    generate_dataset(img_dir, num_views=5, W=320, H=240)
    rgb_imgs = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(img_dir.glob("*.png"))]

    # Mixed grayscale (H,W), (H,W,1), and RGBA (H,W,4) formats must all normalize cleanly
    mixed_imgs = [
        rgb_imgs[0][..., 0],  # (H, W)
        rgb_imgs[1][..., :1],  # (H, W, 1)
        np.concatenate([rgb_imgs[2], np.full((240, 320, 1), 255, dtype=np.uint8)], axis=-1),  # (H, W, 4)
        rgb_imgs[3],
        rgb_imgs[4],
    ]
    base = PipelineConfig()
    cfg_sparse = base.replace(
        run_dense=False,
        sift=base.sift.replace(num_octaves=3, max_num_features=768, max_image_size=320),
        sfm=base.sfm.replace(shared_camera=True),
    )
    out_mixed = reconstruct(mixed_imgs, config=cfg_sparse, mapper="incremental", run_dense=False, verbose=False)
    assert isinstance(out_mixed, ReconstructionOutput)
    assert isinstance(out_mixed.reconstruction, Reconstruction)
    assert len(out_mixed.reconstruction.images) >= 3

    # Hierarchical mapper must return a single Reconstruction (not list[Reconstruction])
    out_hier = reconstruct(rgb_imgs, config=cfg_sparse, mapper="hierarchical", run_dense=False, verbose=False)
    assert isinstance(out_hier.reconstruction, Reconstruction)
    assert len(out_hier.reconstruction.images) >= 3

    # In-memory dense MVS must use undistort_views_batch cleanly without crashing
    cfg_dense = cfg_sparse.replace(
        run_dense=True,
        mvs=base.mvs.replace(
            max_image_size=96,
            multiscale=False,
            num_src_images=3,
            window_radius=2,
            window_step=2,
            num_iterations=2,
            geom_consistency=False,
        ),
        fusion=base.fusion.replace(min_num_consistent=2, max_ncc_cost=0.8),
    )
    out_dense = reconstruct(rgb_imgs, config=cfg_dense, mapper="incremental", run_dense=True, verbose=False)
    assert isinstance(out_dense.reconstruction, Reconstruction)
    assert out_dense.undistorted_views is not None and len(out_dense.undistorted_views) >= 3
    assert out_dense.dense_estimates is not None and len(out_dense.dense_estimates) >= 3


def test_api_bundle_adjust_empty_gauge_and_2d_pose_priors() -> None:
    """bundle_adjust handles empty recs, anchors gauge when fixed_image_ids=None, builds 2D prior_w, preserves prior_focal_length."""
    empty_rec, empty_res = bundle_adjust(Reconstruction())
    assert empty_res.solver_mode == "noop"
    assert len(empty_rec.images) == 0

    rec = _make_synthetic_rec(n_cams=3, n_pts=30, prior_focal_length=True, noise_px=0.3)
    for pid, p3d in rec.points3D.items():
        p3d.xyz = p3d.xyz + np.array([0.02, -0.02, 0.03]) * ((pid % 3) - 1)

    refined, ba_res = bundle_adjust(rec, fixed_image_ids=None, config=BAConfig(max_iterations=8))
    assert ba_res.final_rmse <= ba_res.initial_rmse + 1e-4
    np.testing.assert_allclose(refined.images[1].qvec, rec.images[1].qvec, atol=1e-6)
    np.testing.assert_allclose(refined.images[1].tvec, rec.images[1].tvec, atol=1e-6)
    assert refined.cameras[1].prior_focal_length is True

    # Pose priors with 3D world centers broadcast cleanly into 2D (N_img, 3) prior_w
    c1 = rec.images[1].camera_center()
    c2 = rec.images[2].camera_center()
    refined_p, ba_res_p = bundle_adjust(
        rec,
        pose_priors={1: c1, 2: c2},
        config=BAConfig(max_iterations=8, pose_prior_weight=2.0),
    )
    assert np.isfinite(ba_res_p.final_rmse)
    assert refined_p.cameras[1].prior_focal_length is True


def test_config_from_dict_optional_union_and_partial_merge() -> None:
    """ConfigBase.from_dict resolves Optional[GlobalSfMConfig] accurately and merges partial nested defaults."""
    hcfg = HierarchicalSfMConfig.from_dict({"global_config": {"max_positioning_tracks": 123}})
    assert isinstance(hcfg.global_config, GlobalSfMConfig)
    assert hcfg.global_config.max_positioning_tracks == 123

    gcfg = GlobalSfMConfig.from_dict({"ba_round1": {"max_iterations": 12}})
    assert gcfg.ba_round1 is not None
    assert gcfg.ba_round1.max_iterations == 12
    assert gcfg.ba_round1.loss_type == "cauchy"  # field default preserved!


@dataclass(frozen=True)
class _OptHolder(ConfigBase):
    sub: Optional[BAConfig] = None


def test_cli_overrides_validation_and_optional_config_descent() -> None:
    """config_cli rejects invalid --no-X / bare non-bool / None-on-non-Optional and descends into Optional[ConfigBase]."""
    pcfg = PipelineConfig()

    # --no- on non-bool field must raise
    with pytest.raises(ValueError, match="non-boolean"):
        apply_overrides(pcfg, parse_config_overrides(["--no-sift.max_num_features"]))

    # Bare non-bool flag without value must raise
    with pytest.raises(ValueError, match="non-boolean"):
        apply_overrides(pcfg, parse_config_overrides(["--sfm.camera_model"]))

    # Explicit null/none on non-Optional int field must raise
    with pytest.raises(ValueError, match="None"):
        apply_overrides(pcfg, parse_config_overrides(["--sift.max_num_features", "none"]))

    # Dotted descent into Optional[BAConfig] starting from None instantiates BAConfig
    holder = _OptHolder()
    assert holder.sub is None
    holder2 = apply_overrides(holder, parse_config_overrides(["--sub.max_iterations", "17"]))
    assert isinstance(holder2.sub, BAConfig)
    assert holder2.sub.max_iterations == 17

    # Partial JSON object override on nested BAConfig preserves field-specific defaults
    gcfg_part = apply_overrides(GlobalSfMConfig(), parse_config_overrides(["--ba_round1", '{"max_iterations": 7}']))
    assert gcfg_part.ba_round1 is not None
    assert gcfg_part.ba_round1.max_iterations == 7
    assert gcfg_part.ba_round1.loss_type == "cauchy"


def test_cli_model_missing_args_and_ply_roundtrip_and_truncation(tmp_path: Path) -> None:
    """cmd_model validates required args; read_ply parses ASCII, LE/BE binary, and rejects truncated headers."""
    for action, kwargs in [
        ("analyze", {"input": None}),
        ("convert", {"input": "a", "output": None, "format": "TXT"}),
        ("compare", {"input": "a", "ref": None}),
        ("merge", {"input": "a", "ref": "b", "output": None}),
        ("color", {"input": "a", "images": None, "output": "o"}),
    ]:
        ns = argparse.Namespace(
            action=action,
            input=kwargs.get("input"),
            output=kwargs.get("output"),
            ref=kwargs.get("ref"),
            images=kwargs.get("images"),
            format=kwargs.get("format", "BIN"),
            min_track_len=3,
            max_reproj_error=4.0,
            min_tri_angle=1.5,
        )
        with pytest.raises(ValueError):
            cmd_model(ns, [])

    xyz = np.array([[1.0, 2.0, 3.0], [-4.5, 0.25, 9.0]], dtype=np.float32)
    nrm = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    rgb = np.array([[10, 20, 30], [200, 150, 50]], dtype=np.uint8)

    # Binary little-endian roundtrip via write_ply + read_ply
    p_bin = tmp_path / "cloud_le.ply"
    write_ply(p_bin, xyz, rgb=rgb, normals=nrm)
    xyz_r, nrm_r, rgb_r = read_ply(p_bin)
    np.testing.assert_allclose(xyz_r, xyz, atol=1e-6)
    np.testing.assert_allclose(nrm_r, nrm, atol=1e-6)
    np.testing.assert_array_equal(rgb_r, rgb)

    # ASCII roundtrip
    p_asc = tmp_path / "cloud_asc.ply"
    p_asc.write_text(
        "ply\nformat ascii 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
        "1.0 2.0 3.0 0.0 0.0 1.0 10 20 30\n"
        "-4.5 0.25 9.0 1.0 0.0 0.0 200 150 50\n",
        encoding="ascii",
    )
    xyz_a, nrm_a, rgb_a = read_ply(p_asc)
    np.testing.assert_allclose(xyz_a, xyz, atol=1e-5)
    np.testing.assert_allclose(nrm_a, nrm, atol=1e-5)
    np.testing.assert_array_equal(rgb_a, rgb)

    # Binary big-endian roundtrip
    p_be = tmp_path / "cloud_be.ply"
    header_be = (
        "ply\nformat binary_big_endian 1.0\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    payload = b"".join(struct.pack(">6f3B", *xyz[i], *nrm[i], *rgb[i]) for i in range(2))
    p_be.write_bytes(header_be + payload)
    xyz_b, nrm_b, rgb_b = read_ply(p_be)
    np.testing.assert_allclose(xyz_b, xyz, atol=1e-6)
    np.testing.assert_allclose(nrm_b, nrm, atol=1e-6)
    np.testing.assert_array_equal(rgb_b, rgb)

    # Truncated header without end_header must raise ValueError immediately (not loop forever)
    p_bad = tmp_path / "truncated.ply"
    p_bad.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 2\n")
    with pytest.raises(ValueError, match="end_header"):
        read_ply(p_bad)


# ---------------------------------------------------------------------------
# 2. Flax NNX, Ops & Checkpoints P0 Fixes
# ---------------------------------------------------------------------------

def test_nnx_wrappers_live_state_sync_after_optimizer_update(tmp_path: Path) -> None:
    """Mutating wrapper.model via nnx.Optimizer immediately reflects in wrapper inference calls."""
    rng = np.random.default_rng(77)

    # 1. SuperPointJAX
    sp = SuperPointJAX(SuperPointLightGlueConfig(enabled=True, use_fp16_tc=False), tensors=_make_mini_superpoint_sd())
    img_gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 64)).astype(np.float32))
    _s0, d0 = sp._forward_jit(sp._state, img_gray)
    opt_sp = nnx.Optimizer(sp.model, optax.sgd(1.0), wrt=nnx.Param)
    grads_sp = nnx.grad(lambda m: jnp.mean(m(img_gray)[1] ** 2))(sp.model)
    opt_sp.update(sp.model, grads_sp)
    _s1, d1 = sp._forward_jit(sp._state, img_gray)
    assert not np.allclose(np.asarray(d0), np.asarray(d1))

    # 2. ALIKEDPretrainedJAX
    ak = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, use_fp16_tc=False), state_dict=_make_mini_aliked_sd(seed=11)
    )
    assert ak.use_fp16_tc is False  # respects cfg.use_fp16_tc=False
    rgb32 = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)).astype(np.float32))
    a0 = ak._dense_jit(ak._state, rgb32)[0]
    opt_ak = nnx.Optimizer(ak.model, optax.sgd(1.0), wrt=nnx.Param)
    grads_ak = nnx.grad(lambda m: jnp.mean((m(rgb32)[0] - 0.5) ** 2))(ak.model)
    opt_ak.update(ak.model, grads_ak)
    a1 = ak._dense_jit(ak._state, rgb32)[0]
    assert not np.allclose(np.asarray(a0), np.asarray(a1))

    # 3. PretrainedLightGlueJAX
    lg = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=13), use_fp16_tc=False)
    k0 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(8, 2)).astype(np.float32))
    k1 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(8, 2)).astype(np.float32))
    fd0 = jnp.asarray(rng.normal(size=(8, 128)).astype(np.float32))
    fd1 = jnp.asarray(rng.normal(size=(8, 128)).astype(np.float32))
    msk = jnp.ones((8,), dtype=bool)
    l0 = lg.model(k0, k1, fd0, fd1, msk, msk, early_stop=False)
    st_before = jax.tree_util.tree_leaves(lg._state)
    opt_lg = nnx.Optimizer(lg.model, optax.sgd(1.0), wrt=nnx.Param)
    grads_lg = nnx.grad(lambda m: jnp.mean(m(k0, k1, fd0, fd1, msk, msk, early_stop=False) ** 2))(lg.model)
    opt_lg.update(lg.model, grads_lg)
    l1 = lg.model(k0, k1, fd0, fd1, msk, msk, early_stop=False)
    st_after = jax.tree_util.tree_leaves(lg._state)
    assert not np.allclose(np.asarray(l0), np.asarray(l1))
    assert any(not np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(st_before, st_after))

    # 4. DINOBackboneJAX
    dino_dir = _make_synthetic_dinov3_dir(tmp_path / "dino_sync", hidden_size=32, num_heads=4, num_layers=1)
    dino = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    d_in = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    out0 = dino._forward_jit(dino._state, d_in)[0]
    opt_d = nnx.Optimizer(dino.model, optax.sgd(1.0), wrt=nnx.Param)
    grads_d = nnx.grad(lambda m: jnp.mean(m(d_in)[0] ** 2))(dino.model)
    opt_d.update(dino.model, grads_d)
    out1 = dino._forward_jit(dino._state, d_in)[0]
    assert not np.allclose(np.asarray(out0), np.asarray(out1))

    # 5. RoMaV2JAX
    roma = RoMaV2JAX(
        RoMaV2Config(enabled=True, use_fp16_tc=False, bidirectional=False), state_dict=_make_mini_romav2_sd(seed=21)
    )
    rgb_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    rgb_b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    ca = roma.encode_image(rgb_a, store_dtype=np.float32)
    cb = roma.encode_image(rgb_b, store_dtype=np.float32)
    r0 = roma.match_from_cached(ca, cb)["coarse_warp_AB"]
    fA0, fA1 = jnp.asarray(ca.f0[None]), jnp.asarray(ca.f1[None])
    fB0, fB1 = jnp.asarray(cb.f0[None]), jnp.asarray(cb.f1[None])
    opt_r = nnx.Optimizer(roma.model, optax.sgd(1.0), wrt=nnx.Param)
    grads_r = nnx.grad(lambda m: jnp.mean(m.match_coarse(fA0, fA1, fB0, fB1)[0] ** 2))(roma.model)
    opt_r.update(roma.model, grads_r)
    r1 = roma.match_from_cached(ca, cb)["coarse_warp_AB"]
    assert not np.allclose(r0, r1)


def test_romav2_zero_numpy_graphdef_dynamic_bidirectional_and_grid_tracks() -> None:
    """RoMaV2 keeps zero numpy arrays in GraphDef, supports dynamic bidirectional=True, gray/RGBA, and collision-free track merge."""
    rng = np.random.default_rng(31)
    roma = RoMaV2JAX(
        RoMaV2Config(enabled=True, use_fp16_tc=False, bidirectional=False), state_dict=_make_mini_romav2_sd(seed=31)
    )

    graphdef, _state = nnx.split(roma.model)
    assert "ndarray" not in repr(graphdef)

    gray_a = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
    rgba_b = rng.integers(0, 255, size=(64, 64, 4), dtype=np.uint8)
    ca = roma.encode_image(gray_a, store_dtype=np.float32)
    cb = roma.encode_image(rgba_b, store_dtype=np.float32)
    res_bi = roma.match_from_cached(ca, cb, bidirectional=True)
    assert res_bi["warp_BA"] is not None
    assert res_bi["overlap_BA"] is not None

    pA, pB, cf = sample_stratified_correspondences(
        res_bi["warp_AB"], res_bi["overlap_AB"], (64, 64), (64, 64), max_matches=0
    )
    assert pA.shape == (0, 2) and pB.shape == (0, 2) and cf.shape == (0,)

    pts_a = np.column_stack([np.linspace(10.0, 200000.0, 20), np.linspace(10.0, 100.0, 20)]).astype(np.float32)
    pts_b = pts_a + 1.0
    conf = np.ones((20,), dtype=np.float32)
    mask1 = np.ones((128, 256), dtype=bool)
    feats, matches = merge_dense_matches_to_sfm_tracks(
        {(1, 2): (pts_a, pts_b, conf)},
        {1: (250000, 128), 2: (250000, 128)},
        merge_radius_px=1.0,
        min_num_matches=5,
        masks={1: mask1, 2: None},
    )
    assert (1, 2) in matches and matches[(1, 2)].shape[0] == 20
    assert feats[1].keypoints.shape[0] == 20


def test_superpoint_aliked_lightglue_dino_and_ops_p0_fixes(tmp_path: Path) -> None:
    """SuperPoint subpixel & 8x8; ALIKED mask pre-filter & min size; LightGlue 0-kpt; DINO float PIL; ops dtype/padding."""
    rng = np.random.default_rng(99)

    # SuperPoint: subpixel_refine=True uses raw pre-NMS scores -> produces fractional offsets
    sp_no_ref = SuperPointJAX(
        SuperPointLightGlueConfig(enabled=True, use_fp16_tc=False, keypoint_threshold=0.0, subpixel_refine=False),
        tensors=_make_mini_superpoint_sd(seed=5),
    )
    sp_ref = SuperPointJAX(
        SuperPointLightGlueConfig(enabled=True, use_fp16_tc=False, keypoint_threshold=0.0, subpixel_refine=True),
        tensors=_make_mini_superpoint_sd(seed=5),
    )
    img = rng.integers(0, 255, size=(64, 64, 1), dtype=np.uint8)
    f_int = sp_no_ref.extract(img)
    f_sub = sp_ref.extract(img)
    assert f_sub.keypoints.shape[0] > 0
    frac = np.abs(f_sub.keypoints[:, :2] - np.rint(f_sub.keypoints[:, :2]))
    assert float(np.max(frac)) > 1e-4, "subpixel_refine=True should produce nonzero fractional offsets"
    assert float(np.max(np.abs(f_int.keypoints[:, :2] - np.rint(f_int.keypoints[:, :2])))) < 1e-6

    # SuperPoint tiny 8x8 image (w_c == 1, h_c == 1) must not NaN/divide-by-zero
    f_tiny = sp_no_ref.extract(rng.integers(0, 255, size=(8, 8), dtype=np.uint8))
    assert np.all(np.isfinite(f_tiny.keypoints)) and np.all(np.isfinite(f_tiny.descriptors))

    # ALIKED: mask pre-filtering before top-k truncation + max_num_keypoints=0 + <32 ValueError
    ak = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, use_fp16_tc=False, max_num_keypoints=5, detection_threshold=0.0),
        state_dict=_make_mini_aliked_sd(seed=15),
    )
    rgb64 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    mask_right = np.zeros((64, 64), dtype=bool)
    mask_right[:, 32:] = True
    f_ak_m = ak.extract(rgb64, mask=mask_right)
    if f_ak_m.keypoints.shape[0] > 0:
        assert np.all(f_ak_m.keypoints[:, 0] >= 31.0)
    ak_zero = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, use_fp16_tc=False, max_num_keypoints=0),
        state_dict=_make_mini_aliked_sd(seed=15),
    )
    f_ak_empty = ak_zero.extract(rgb64)
    assert f_ak_empty.keypoints.shape[0] == 0 and f_ak_empty.descriptors.shape[0] == 0
    with pytest.raises(ValueError):
        ak.model(jnp.zeros((1, 16, 16, 3), dtype=jnp.float32))

    # LightGlue: 0 keypoints / all-False mask must produce zero NaNs
    lg = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=13), use_fp16_tc=False)
    z_k = jnp.zeros((4, 2), dtype=jnp.float32)
    z_d = jnp.zeros((4, 128), dtype=jnp.float32)
    z_m = jnp.zeros((4,), dtype=bool)
    scores_zero = lg.model(z_k, z_k, z_d, z_d, z_m, z_m, early_stop=False)
    assert np.all(np.isfinite(np.asarray(scores_zero)))

    # DINO: float [0,1] grayscale image + max_keypoints=0
    dino_dir = _make_synthetic_dinov3_dir(tmp_path / "dino_edge", hidden_size=32, num_heads=4, num_layers=1)
    dino = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    gray_f = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float32)
    _cls, pmap, gdesc = dino.extract_single(gray_f, max_image_size=64)
    assert np.all(np.isfinite(gdesc))
    f_dino_zero = _extract_dense_grid_features(pmap, 64, 64, max_keypoints=0)
    assert f_dino_zero.keypoints.shape == (0, 4) and f_dino_zero.descriptors.shape[0] == 0

    # ops.py: simple_nms_2d dtype preservation (f16 & f64), deform_conv2d padding=0/2, max_pool_2x2 bounds
    for dt in (jnp.float16, jnp.float64):
        sc = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 8, 8)), dtype=dt)
        nms_out = simple_nms_2d(sc, nms_radius=1)
        assert nms_out.dtype == dt and np.all(np.isfinite(np.asarray(nms_out)))

    x_dc = jnp.ones((1, 10, 10, 4), dtype=jnp.float32)
    w_dc = jnp.ones((3, 3, 4, 2), dtype=jnp.float32)
    b_dc = jnp.zeros((2,), dtype=jnp.float32)
    off_p0 = jnp.zeros((1, 8, 8, 18), dtype=jnp.float32)
    off_p2 = jnp.zeros((1, 12, 12, 18), dtype=jnp.float32)
    assert deform_conv2d_nhwc(x_dc, off_p0, w_dc, b_dc, padding=0).shape == (1, 8, 8, 2)
    assert deform_conv2d_nhwc(x_dc, off_p2, w_dc, b_dc, padding=2).shape == (1, 12, 12, 2)
    with pytest.raises(ValueError):
        max_pool_2x2_nhwc(jnp.zeros((1, 1, 4, 2), dtype=jnp.float32))


def test_checkpoints_oob_torch_size_untyped_storage_and_truncated_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """checkpoints.py blocks OOB as_strided, unpickles torch.Size & PyTorch 2.x UntypedStorage, rejects truncated downloads."""

    def _build_tensor_v2_pkl(storage_type: str, key: str, numel: int, offset: int, size: tuple, stride: tuple) -> bytes:
        buf = io.BytesIO()
        buf.write(b"\x80\x02}")  # PROTO 2, EMPTY_DICT
        buf.write(pickle.dumps("w", protocol=2)[2:-1])  # key "w"
        buf.write(b"ctorch._utils\n_rebuild_tensor_v2\n(")  # outer args MARK
        buf.write(b"(")  # inner BINPERSID tuple MARK
        buf.write(pickle.dumps("storage", protocol=2)[2:-1])
        buf.write(f"ctorch\n{storage_type}\n".encode("ascii"))
        buf.write(pickle.dumps(key, protocol=2)[2:-1])
        buf.write(pickle.dumps("cpu", protocol=2)[2:-1])
        buf.write(pickle.dumps(numel, protocol=2)[2:-1])
        buf.write(b"tQ")  # closes inner tuple -> persistent_load
        buf.write(pickle.dumps(offset, protocol=2)[2:-1])
        buf.write(pickle.dumps(size, protocol=2)[2:-1])
        buf.write(pickle.dumps(stride, protocol=2)[2:-1])
        buf.write(b"\x89}tRs.")  # False, {}, closes outer tuple, REDUCE, SETITEM, STOP
        return buf.getvalue()

    # 1. OOB storage_offset must raise ValueError
    raw_f32 = np.arange(4, dtype=np.float32).tobytes()
    oob_pkl = _build_tensor_v2_pkl("FloatStorage", "0", 4, offset=2, size=(4,), stride=(1,))
    p_oob = _write_synthetic_pth_zip(tmp_path / "oob.pth", oob_pkl, {"0": raw_f32})
    with pytest.raises(ValueError, match="out of bounds"):
        load_pytorch_checkpoint_numpy(p_oob)

    # 2. torch.Size + PyTorch 2.x UntypedStorage + torch.storage.TypedStorage
    buf = io.BytesIO()
    buf.write(b"\x80\x02}")
    buf.write(pickle.dumps("meta_sz", protocol=2)[2:-1])
    buf.write(b"ctorch\nSize\n(")
    buf.write(pickle.dumps((3, 4), protocol=2)[2:-1])
    buf.write(b"tRs")
    buf.write(pickle.dumps("w", protocol=2)[2:-1])
    buf.write(b"ctorch._utils\n_rebuild_tensor_v2\n(")
    buf.write(b"ctorch.storage\nTypedStorage\n((")
    buf.write(pickle.dumps("storage", protocol=2)[2:-1])
    buf.write(b"ctorch\nUntypedStorage\n")
    buf.write(pickle.dumps("0", protocol=2)[2:-1])
    buf.write(pickle.dumps("cpu", protocol=2)[2:-1])
    buf.write(pickle.dumps(16, protocol=2)[2:-1])
    buf.write(b"tQctorch\nfloat32\ntR")
    buf.write(pickle.dumps(0, protocol=2)[2:-1])
    buf.write(b"ctorch\nSize\n(")
    buf.write(pickle.dumps((2, 2), protocol=2)[2:-1])
    buf.write(b"tR")
    buf.write(pickle.dumps((2, 1), protocol=2)[2:-1])
    buf.write(b"\x89}tRs.")
    p_v2 = _write_synthetic_pth_zip(tmp_path / "pt2.pth", buf.getvalue(), {"0": raw_f32})
    loaded = load_pytorch_checkpoint_numpy(p_v2)
    assert "w" in loaded
    np.testing.assert_allclose(loaded["w"], np.arange(4, dtype=np.float32).reshape(2, 2))

    # 3. Truncated Content-Length download must raise IOError and leave no partial cache file
    class _TruncatedResp:
        headers = {"Content-Length": "1000"}

        def __init__(self):
            self._done = False

        def read(self, _n: int = -1) -> bytes:
            if self._done:
                return b""
            self._done = True
            return b"0123456789"

        def __enter__(self):
            return self

        def __exit__(self, *exc: Any):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **kw: _TruncatedResp())
    dest_file = tmp_path / "dl_cache" / "weights.bin"
    with pytest.raises(RuntimeError, match="Incomplete download"):
        download_cached_file("https://example.invalid/weights.bin", dest_file)
    assert not dest_file.exists()


# ---------------------------------------------------------------------------
# 3. Kernels, Solvers, Geometry & MVS P0 Fixes
# ---------------------------------------------------------------------------

def test_scene_state_string_dtype_and_empty_cameras() -> None:
    """SceneState.from_reconstruction accepts string dtype ('float32') and uses UNIFIED_DIM for empty cameras."""
    state, img_ids, pt_ids, cam_ids = SceneState.from_reconstruction(Reconstruction(), dtype="float32")
    assert not img_ids and not pt_ids and not cam_ids
    assert state.Rs.dtype == jnp.float32
    assert state.cam_unified.shape == (0, 17)
    assert state.cam_unified.dtype == jnp.float32


def test_matching_preserves_both_orientations_in_batched_path() -> None:
    """match_image_pairs_gpu preserves both (a, b) and (b, a) when both orientations are requested."""
    rng = np.random.default_rng(123)
    d1 = rng.normal(size=(32, 128)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    perm = rng.permutation(32)
    d2 = d1[perm] + rng.normal(scale=0.02, size=d1.shape).astype(np.float32)
    d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
    kpts = np.zeros((32, 4), dtype=np.float32)
    feats = {1: _make_feats(kpts, d1), 2: _make_feats(kpts, d2)}
    out = match_image_pairs_gpu(feats, [(1, 2), (2, 1)], MatchConfig(min_num_matches=5))
    assert (1, 2) in out and (2, 1) in out
    assert out[(1, 2)].shape[0] >= 25
    assert out[(2, 1)].shape[0] == out[(1, 2)].shape[0]
    fwd = {(int(a), int(b)) for a, b in out[(1, 2)]}
    rev = {(int(b), int(a)) for a, b in out[(2, 1)]}
    assert fwd == rev


def test_fusion_voxel_merge_large_coords_and_poisson_small_residual() -> None:
    """_voxel_merge_gpu handles coordinates > 1e13 without sentinel corruption; Poisson PCG handles tiny scale."""
    base_coord = 5.0e13
    xyz = jnp.array(
        [
            [base_coord, base_coord, base_coord],
            [base_coord + 0.1, base_coord + 0.1, base_coord + 0.1],
            [base_coord + 5.0, base_coord, base_coord],
            [0.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    nrm = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), (4, 3))
    rgb = jnp.full((4, 3), 128.0, dtype=jnp.float32)
    cnt = jnp.ones((4,), dtype=jnp.int32)
    valid = jnp.array([True, True, True, False], dtype=bool)
    out_xyz, _out_nrm, _out_rgb, _out_cnt, n_vox = _voxel_merge_gpu(
        xyz, nrm, rgb, cnt, valid, jnp.asarray(1.0, dtype=jnp.float64)
    )
    assert int(n_vox) == 2
    assert np.all(np.isfinite(np.asarray(out_xyz[:2])))
    assert np.all(np.asarray(out_xyz[:2]) > 4.0e13)

    # Screened Poisson on tiny-scale unit sphere (1e-4) where initial residual norm squared is tiny
    rng = np.random.default_rng(7)
    u = rng.normal(size=(400, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    pts = (u * 1e-4).astype(np.float64)
    mesh = poisson_surface_reconstruction(pts, u.astype(np.float64), grid_resolution=32)
    assert mesh.vertices.shape[0] > 0 and mesh.faces.shape[0] > 0
    assert np.all(np.isfinite(mesh.vertices))


def test_undistort_pure_z_baseline_mixed_widths_and_zero_cam_width() -> None:
    """rectify_stereo_pair_gpu handles pure-Z baseline and mixed camera widths; undistort_view handles cam.width==0."""
    rgb1 = np.full((64, 80, 3), 120, dtype=np.uint8)
    rgb2 = np.full((48, 60, 3), 180, dtype=np.uint8)
    cam1 = Camera(1, "PINHOLE", 80, 64, np.array([70.0, 70.0, 40.0, 32.0], dtype=np.float64))
    cam2 = Camera(2, "PINHOLE", 60, 48, np.array([55.0, 55.0, 30.0, 24.0], dtype=np.float64))
    R1 = np.eye(3, dtype=np.float64)
    t1 = np.zeros(3, dtype=np.float64)
    R2 = np.eye(3, dtype=np.float64)
    t2 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r1, r2, K_rect, R_rect, Q = rectify_stereo_pair_gpu(rgb1, rgb2, cam1, cam2, R1, t1, R2, t2)
    assert r1.shape == r2.shape and r1.shape[2] == 3
    assert np.all(np.isfinite(K_rect)) and np.all(np.isfinite(R_rect)) and np.all(np.isfinite(Q))
    np.testing.assert_allclose(R_rect @ R_rect.T, np.eye(3), atol=1e-6)

    cam_zero = Camera(3, "PINHOLE", 0, 0, np.array([70.0, 70.0, 40.0, 32.0], dtype=np.float64))
    uv = undistort_view(1, "img.png", rgb1, cam_zero, R1, t1)
    assert uv.width == 80 and uv.height == 64 and np.all(np.isfinite(uv.K))


def test_pnp_respects_refine_iters_and_sfm_preserves_prior_focal_length() -> None:
    """estimate_absolute_pose honors cfg.refine_iters; IncrementalSfMMapper preserves prior_focal_length."""
    rng = np.random.default_rng(55)
    cam = Camera(1, "PINHOLE", 640, 480, np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float64))
    pts3d = np.column_stack(
        [rng.uniform(-2, 2, 40), rng.uniform(-1.5, 1.5, 40), rng.uniform(4, 8, 40)]
    )
    ang = 0.25
    R_gt = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    t_gt = np.array([0.3, -0.2, 0.5])
    Xc = (R_gt @ pts3d.T).T + t_gt
    xys = np.column_stack([500.0 * Xc[:, 0] / Xc[:, 2] + 320.0, 500.0 * Xc[:, 1] / Xc[:, 2] + 240.0])
    xys_noisy = xys + rng.normal(scale=0.8, size=xys.shape)

    res0 = estimate_absolute_pose(xys_noisy, pts3d, cam, PnPConfig(refine_iters=0, seed=7))
    res12 = estimate_absolute_pose(xys_noisy, pts3d, cam, PnPConfig(refine_iters=12, seed=7))
    assert res0.num_inliers >= 20 and res12.num_inliers >= 20

    def _rmse(R, t):
        Xp = (R @ pts3d.T).T + t
        uv = np.column_stack([500.0 * Xp[:, 0] / Xp[:, 2] + 320.0, 500.0 * Xp[:, 1] / Xp[:, 2] + 240.0])
        return float(np.sqrt(np.mean(np.sum((uv - xys_noisy) ** 2, axis=-1))))

    assert _rmse(res12.R, res12.t) <= _rmse(res0.R, res0.t) + 1e-6

    cam_pf = Camera(1, "SIMPLE_RADIAL", 320, 240, np.array([280.0, 160.0, 120.0, 0.0]), prior_focal_length=True)
    metas = {1: ImageMeta(image_id=1, name="a.png", camera_id=1)}
    feats = {1: _make_feats(np.zeros((2, 4), dtype=np.float32), np.zeros((2, 128), dtype=np.float32), 320, 240)}
    mapper = IncrementalSfMMapper({1: cam_pf}, metas, feats, {}, config=SfMConfig())
    rec_built = mapper.build_reconstruction()
    assert rec_built.cameras[1].prior_focal_length is True


def test_global_sfm_filters_degenerate_and_handles_empty_tracks() -> None:
    """GlobalSfM skips R=None/DEGENERATE edges in _prepare_view_graph and safely prunes <2-obs tracks on export."""
    cam = Camera(1, "PINHOLE", 320, 240, np.array([280.0, 280.0, 160.0, 120.0]), prior_focal_length=True)
    kpts = np.array([[100.0, 100.0, 1.0, 0.0], [160.0, 120.0, 1.0, 0.0], [200.0, 140.0, 1.0, 0.0]], dtype=np.float32)
    desc = np.zeros((3, 128), dtype=np.float32)
    metas = {i: ImageMeta(image_id=i, name=f"im{i}.png", camera_id=1) for i in (1, 2, 3)}
    feats = {i: _make_feats(kpts.copy(), desc.copy(), 320, 240) for i in (1, 2, 3)}
    inliers = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int32)
    in_mask = np.ones((3,), dtype=bool)
    tvgs = {
        (1, 2): TwoViewGeometry(
            config_type="CALIBRATED",
            E=None,
            F=None,
            H=None,
            inlier_mask=in_mask,
            inlier_matches=inliers,
            num_inliers=3,
            homography_inliers=0,
            R=np.eye(3),
            t=np.array([1.0, 0.0, 0.0]),
            median_tri_angle_deg=5.0,
        ),
        (2, 3): TwoViewGeometry(
            config_type="DEGENERATE",
            E=None,
            F=None,
            H=None,
            inlier_mask=in_mask,
            inlier_matches=inliers,
            num_inliers=3,
            homography_inliers=0,
            R=None,
            t=None,
            median_tri_angle_deg=0.0,
        ),
        (1, 3): TwoViewGeometry(
            config_type="CALIBRATED",
            E=None,
            F=None,
            H=None,
            inlier_mask=in_mask,
            inlier_matches=inliers,
            num_inliers=3,
            homography_inliers=0,
            R=None,
            t=np.array([1.0, 0.0, 0.0]),
            median_tri_angle_deg=5.0,
        ),
    }
    gm = GlobalSfMMapper({1: cam}, metas, feats, tvgs, config=GlobalSfMConfig(min_pair_inliers=2))
    cal_edges, filtered_edges, comps = gm._prepare_view_graph()
    assert (1, 2) in cal_edges and (2, 3) not in cal_edges and (1, 3) not in cal_edges
    assert (1, 2) in filtered_edges and comps[0] == [1, 2]

    csr = _TrackCSR(
        starts=np.array([0, 0, 1, 3], dtype=np.int64),
        obs_img=np.array([0, 0, 1], dtype=np.int32),
        obs_kidx=np.array([0, 1, 1], dtype=np.int32),
    )
    pts_f = np.array([[0.0, 0.0, 5.0], [0.1, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=np.float64)
    Rs = np.stack([np.eye(3), np.eye(3)], axis=0)
    ts = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=np.float64)
    kp_parts = [kpts[:, :2].astype(np.float64), kpts[:, :2].astype(np.float64)]
    all_xy = np.concatenate(kp_parts, axis=0)
    rec = gm._export_component_reconstruction(
        [1, 2],
        np.array([1, 2], dtype=np.int32),
        Rs,
        ts,
        pts_f,
        csr,
        {1: cam},
        {1: 0},
        cam.to_unified()[None, :],
        np.array([0, 0], dtype=np.int32),
        all_xy,
        kp_parts,
        np.array([3, 3], dtype=np.int64),
        np.array([0, 3], dtype=np.int64),
        0,
        False,
    )
    assert len(rec.points3D) == 1
    p_only = next(iter(rec.points3D.values()))
    assert np.isfinite(p_only.error) and p_only.image_ids.shape[0] == 2


def test_ba_cholesky_fallback_and_rig_ba_scale_gauge_and_padded_obs() -> None:
    """_invert_spd_blocks_with_fallback returns finite fallback for singular blocks; Rig BA anchors scale gauge cleanly."""
    bad_blocks = jnp.array(
        [
            [[1e-40, 0.0], [0.0, 1e-40]],
            [[0.0, 1.0], [1.0, 0.0]],
        ],
        dtype=jnp.float32,
    )
    I2 = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float32), (2, 2, 2))
    inv_fb = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float32), (2, 2, 2))
    out_a = _invert_spd_blocks_with_fallback(bad_blocks, I2, L_fallback=jnp.linalg.cholesky(bad_blocks))
    out_b = _invert_spd_blocks_with_fallback(bad_blocks, I2, inv_fallback=inv_fb)
    assert np.all(np.isfinite(np.asarray(out_a)))
    assert np.all(np.isfinite(np.asarray(out_b)))

    rng = np.random.default_rng(88)
    cam = Camera(1, "PINHOLE", 320, 240, np.array([280.0, 280.0, 160.0, 120.0], dtype=np.float64))
    frame_Rs_gt = np.stack([np.eye(3) for _ in range(3)], axis=0)
    frame_ts_gt = np.array([[0.0, 0.0, 0.0], [-0.8, 0.0, 0.0], [-1.6, 0.1, 0.0]], dtype=np.float64)
    sensor_Rs_gt = np.stack([np.eye(3), np.eye(3)], axis=0)
    sensor_ts_gt = np.array([[0.0, 0.0, 0.0], [0.0, -0.35, 0.0]], dtype=np.float64)
    pts_gt = np.column_stack([rng.uniform(-1.0, 2.5, 25), rng.uniform(-1.0, 1.0, 25), rng.uniform(4.5, 7.5, 25)])

    obs_f, obs_s, obs_c, obs_p, obs_xy = [], [], [], [], []
    for f in range(3):
        for s in range(2):
            R_tot = sensor_Rs_gt[s] @ frame_Rs_gt[f]
            t_tot = sensor_Rs_gt[s] @ frame_ts_gt[f] + sensor_ts_gt[s]
            Xc = (R_tot @ pts_gt.T).T + t_tot
            u = 280.0 * Xc[:, 0] / Xc[:, 2] + 160.0
            v = 280.0 * Xc[:, 1] / Xc[:, 2] + 120.0
            for p in range(25):
                obs_f.append(f)
                obs_s.append(s)
                obs_c.append(0)
                obs_p.append(p)
                obs_xy.append([u[p], v[p]])

    sensor_ts_init = sensor_ts_gt.copy()
    sensor_ts_init[1] += np.array([0.02, -0.02, 0.01])
    pts_init = pts_gt + rng.normal(scale=0.03, size=pts_gt.shape)
    res_rig = run_rig_bundle_adjustment(
        frame_Rs_gt,
        frame_ts_gt,
        sensor_Rs_gt,
        sensor_ts_init,
        pts_init,
        [cam],
        np.asarray(obs_f, dtype=np.int32),
        np.asarray(obs_s, dtype=np.int32),
        np.asarray(obs_c, dtype=np.int32),
        np.asarray(obs_p, dtype=np.int32),
        np.asarray(obs_xy, dtype=np.float64),
        refine_sensor_extrinsics=True,
        ref_sensor_idx=0,
        config=BAConfig(max_iterations=15),
    )
    assert np.isfinite(res_rig.final_rmse)
    assert res_rig.final_rmse < res_rig.initial_rmse
    assert np.isclose(res_rig.frame_ts[2, 0], frame_ts_gt[2, 0], atol=1e-6)


def test_distributed_and_mvs_edge_cases() -> None:
    """sharded_match_pairs_batch skips missing keys; sharded_patchmatch_mvs & run_patchmatch_mvs handle single/empty src views."""
    kpts = np.zeros((4, 4), dtype=np.float32)
    desc = np.ones((4, 128), dtype=np.float32) / np.sqrt(128.0)
    feats = {1: _make_feats(kpts, desc, 32, 32)}
    res_m = sharded_match_pairs_batch(feats, [(1, 999)], MatchConfig(min_num_matches=1))
    assert res_m == {}

    view1 = UndistortedView(
        image_id=1,
        name="v1.png",
        rgb=np.full((24, 32, 3), 100, dtype=np.uint8),
        gray=np.full((24, 32), 100.0, dtype=np.float32),
        K=np.array([[30.0, 0.0, 16.0], [0.0, 30.0, 12.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        R=np.eye(3, dtype=np.float64),
        t=np.zeros(3, dtype=np.float64),
        width=32,
        height=24,
    )
    packed_empty = _pack_padded_src_arrays([], {1: view1}, lambda s: view1.gray)
    assert packed_empty.shape == (0, 0, 0) and packed_empty.dtype == np.float32

    mvs_cfg = MVSConfig(num_iterations=1, multiscale=False, geom_consistency=False)
    est1 = run_patchmatch_mvs({1: view1}, {1: []}, {1: (1.0, 10.0)}, config=mvs_cfg, verbose=False)
    assert 1 in est1 and est1[1].depth.shape == (24, 32) and np.all(est1[1].depth == 0.0)
    est1_sharded = sharded_patchmatch_mvs({1: view1}, {1: []}, {1: (1.0, 10.0)}, config=mvs_cfg, verbose=False)
    assert 1 in est1_sharded and est1_sharded[1].depth.shape == (24, 32)

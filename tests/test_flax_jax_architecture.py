"""Architecture tests verifying Flax NNX modules, JAX PyTrees, frozen configs, lazy import & in-memory API."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import pallax
from pallax.api import ReconstructionOutput, bundle_adjust, reconstruct
from pallax.config import (
    ALIKEDLightGlueConfig,
    BAConfig,
    GlobalSfMConfig,
    HierarchicalSfMConfig,
    PipelineConfig,
    RoMaV2Config,
    SiftConfig,
    SuperPointLightGlueConfig,
)
from pallax.geometry.camera import project_cam_points
from pallax.nn import (
    ALIKED,
    ALIKEDPretrainedJAX,
    DINOBackbone,
    DINOBackboneJAX,
    LightGlue,
    PretrainedLightGlueJAX,
    RoMaV2,
    RoMaV2JAX,
    SuperPoint,
    SuperPointJAX,
)
from pallax.types import (
    BAOuterState,
    LMInnerState,
    PatchMatchState,
    PCGState,
    PoissonPCGState,
    PoseState,
    RigBAState,
    SceneState,
)
from tests.test_aliked_romav2 import _make_mini_aliked_sd, _make_mini_lg_pth_sd, _make_mini_romav2_sd
from tests.test_dino_features import _make_synthetic_dinov3_dir


def test_lazy_top_level_import_does_not_load_heavy_submodules() -> None:
    """``import pallax`` must stay light via PEP 562 lazy loading."""
    code = (
        "import sys, pallax\n"
        "heavy = ['pallax.nn', 'pallax.solvers', 'pallax.dense', 'pallax.kernels.mosaic']\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Eagerly loaded heavy modules: {loaded}'\n"
        "assert isinstance(pallax.__version__, str)\n"
        "assert pallax.PoseState.__name__ == 'PoseState'\n"
        "assert callable(pallax.reconstruct)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_registered_pytrees_jit_vmap_grad() -> None:
    """All solver/geometry state dataclasses are genuine JAX PyTrees supporting jit, vmap, and grad."""
    z = jnp.zeros((2, 3), dtype=jnp.float32)
    z1 = jnp.zeros((2,), dtype=jnp.float32)
    z0 = jnp.array(0, dtype=jnp.int32)
    zf = jnp.array(0.0, dtype=jnp.float32)
    zb = jnp.array(False)

    instances = [
        PoseState(Rs=jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3)), ts=z),
        SceneState(
            Rs=jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3)),
            ts=z,
            points3d=z,
            cam_unified=jnp.zeros((1, 17), dtype=jnp.float32),
            img_cam_idx=jnp.zeros((2,), dtype=jnp.int32),
            obs_img=jnp.zeros((2,), dtype=jnp.int32),
            obs_cam=jnp.zeros((2,), dtype=jnp.int32),
            obs_pt=jnp.zeros((2,), dtype=jnp.int32),
            obs_xy=jnp.zeros((2, 2), dtype=jnp.float32),
            obs_mask=jnp.ones((2,), dtype=jnp.float32),
        ),
        PCGState(k=z0, x=z1, r=z1, z=z1, p=z1, rz=zf),
        LMInnerState(trial=z0, Rs=z, ts=z, pts=z, cam_u=z, r=z1, w=z1, cost=zf, rmse=zf, lam=zf, nu=zf, aux=z1, accepted=zb, converged=zb),
        BAOuterState(it=z0, Rs=z, ts=z, pts=z, cam_u=z, r=z1, w=z1, cost=zf, rmse=zf, lam=zf, nu=zf, aux=z1, done=zb),
        RigBAState(it=z0, frame_Rs=z, frame_ts=z, sensor_Rs=z, sensor_ts=z, pts=z, cost=zf, rmse=zf, lam=zf, done=zb),
        PatchMatchState(depth=z, normal=jnp.zeros((2, 3, 3), dtype=jnp.float32), cost=z, rng_key=jax.random.PRNGKey(0)),
        PoissonPCGState(k=z0, x=z1, r=z1, p=z1, rz=zf),
    ]
    for obj in instances:
        leaves, treedef = jax.tree_util.tree_flatten(obj)
        rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
        assert type(rebuilt) is type(obj)
        for a, b in zip(leaves, jax.tree_util.tree_leaves(rebuilt)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # PoseState jit + vmap + grad roundtrip
    poses = PoseState(
        Rs=jnp.stack([jnp.eye(3, dtype=jnp.float32), jnp.eye(3, dtype=jnp.float32)], axis=0),
        ts=jnp.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 4.0]], dtype=jnp.float32),
    )
    inv_comp = jax.jit(lambda p: p.compose(p.inverse()))(poses)
    np.testing.assert_allclose(np.asarray(inv_comp.Rs), np.broadcast_to(np.eye(3), (2, 3, 3)), atol=1e-6)
    np.testing.assert_allclose(np.asarray(inv_comp.ts), np.zeros((2, 3)), atol=1e-6)

    pts = jnp.array([[0.1, -0.2, 5.0], [0.4, 0.3, 6.0]], dtype=jnp.float32)

    def _loss(p: PoseState) -> jax.Array:
        cam_pts = jax.vmap(lambda ps, x: ps.transform(x))(p, pts)
        return jnp.sum(cam_pts**2)

    grads = jax.jit(jax.grad(_loss))(poses)
    assert isinstance(grads, PoseState)
    assert np.all(np.isfinite(np.asarray(grads.ts))) and np.linalg.norm(np.asarray(grads.ts)) > 0.0


def test_frozen_configs_hashable_jit_static_and_json_roundtrip(tmp_path: Path) -> None:
    """Frozen ConfigBase dataclasses are immutable, hashable as jit static_argnames, and JSON-roundtrip."""
    scfg = SiftConfig(num_octaves=3, max_num_features=512)
    with pytest.raises(FrozenInstanceError):
        scfg.num_octaves = 5  # type: ignore[misc]
    assert isinstance(hash(scfg), int)

    @jax.jit(static_argnames=("cfg",))
    def _scale(x: jax.Array, *, cfg: SiftConfig) -> jax.Array:
        return x * jnp.float32(cfg.num_octaves)

    y = _scale(jnp.array([1.0, 2.0], dtype=jnp.float32), cfg=scfg)
    np.testing.assert_allclose(np.asarray(y), [3.0, 6.0], atol=1e-6)

    # Full nested PipelineConfig + GlobalSfMConfig + HierarchicalSfMConfig JSON roundtrip
    pcfg = PipelineConfig.from_preset("white_wall")
    pcfg2 = pcfg.replace(run_dense=False, sift=pcfg.sift.replace(max_num_features=1024))
    jpath = pcfg2.to_json(tmp_path / "pipeline.json")
    assert PipelineConfig.from_json(jpath) == pcfg2
    assert isinstance(hash(pcfg2), int)

    gcfg = GlobalSfMConfig(random_seed=77, gravity_world=(0.0, 0.0, -1.0))
    assert GlobalSfMConfig.from_dict(gcfg.to_dict()) == gcfg
    hcfg = HierarchicalSfMConfig(leaf_max_num_images=100)
    assert HierarchicalSfMConfig.from_dict(hcfg.to_dict()) == hcfg


def _make_mini_superpoint_sd(seed: int = 19) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sd: dict[str, np.ndarray] = {}
    channels = [(1, 8), (8, 8), (8, 8), (8, 8), (8, 16), (16, 16), (16, 16), (16, 16)]
    idx = 0
    for blk in range(4):
        for ab in ("a", "b"):
            ci, co = channels[idx]
            idx += 1
            sd[f"encoder.conv_blocks.{blk}.conv_{ab}.weight"] = rng.normal(scale=0.1, size=(co, ci, 3, 3)).astype(np.float32)
            sd[f"encoder.conv_blocks.{blk}.conv_{ab}.bias"] = np.zeros((co,), dtype=np.float32)
    sd["keypoint_decoder.conv_score_a.weight"] = rng.normal(scale=0.1, size=(16, 16, 3, 3)).astype(np.float32)
    sd["keypoint_decoder.conv_score_a.bias"] = np.zeros((16,), dtype=np.float32)
    sd["keypoint_decoder.conv_score_b.weight"] = rng.normal(scale=0.1, size=(65, 16, 1, 1)).astype(np.float32)
    sd["keypoint_decoder.conv_score_b.bias"] = np.zeros((65,), dtype=np.float32)
    sd["descriptor_decoder.conv_descriptor_a.weight"] = rng.normal(scale=0.1, size=(16, 16, 3, 3)).astype(np.float32)
    sd["descriptor_decoder.conv_descriptor_a.bias"] = np.zeros((16,), dtype=np.float32)
    sd["descriptor_decoder.conv_descriptor_b.weight"] = rng.normal(scale=0.1, size=(32, 16, 1, 1)).astype(np.float32)
    sd["descriptor_decoder.conv_descriptor_b.bias"] = np.zeros((32,), dtype=np.float32)
    return sd


def _assert_nnx_train_step_decreases_loss(model: nnx.Module, loss_fn) -> None:
    """Verify nnx.split/merge, nnx.value_and_grad, and 1 optax.adam step reduces loss cleanly."""
    assert isinstance(model, nnx.Module)
    graphdef, state = nnx.split(model)
    rebuilt = nnx.merge(graphdef, state)
    assert isinstance(rebuilt, type(model))

    optimizer = nnx.Optimizer(model, optax.adam(1e-2), wrt=nnx.Param)

    @nnx.jit
    def _step(m, opt):
        loss, grads = nnx.value_and_grad(loss_fn)(m)
        opt.update(m, grads)
        return loss, grads

    loss0, grads0 = _step(model, optimizer)
    loss1 = loss_fn(model)
    grad_leaves = jax.tree_util.tree_leaves(nnx.state(grads0))
    assert any(np.linalg.norm(np.asarray(g)) > 0.0 for g in grad_leaves)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in grad_leaves)
    assert float(loss1) < float(loss0), f"Expected loss to drop after 1 Adam step: {float(loss0)} -> {float(loss1)}"


def test_flax_nnx_models_differentiable_with_optax(tmp_path: Path) -> None:
    """Verify all 5 neural models are true flax.nnx.Modules supporting nnx.jit + nnx.value_and_grad + optax."""
    rng = np.random.default_rng(2026)

    # 1. SuperPoint (Flax NNX)
    sp = SuperPointJAX(SuperPointLightGlueConfig(enabled=True, use_fp16_tc=False), tensors=_make_mini_superpoint_sd())
    assert isinstance(sp.model, SuperPoint)
    gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32)).astype(np.float32))
    target_desc = jnp.ones((1, 4, 4, 32), dtype=jnp.float32) / jnp.sqrt(32.0)
    _assert_nnx_train_step_decreases_loss(
        sp.model,
        lambda m: jnp.mean((m(gray)[1] - target_desc) ** 2),
    )

    # 2. ALIKED (Flax NNX)
    ak = ALIKEDPretrainedJAX(ALIKEDLightGlueConfig(enabled=True), state_dict=_make_mini_aliked_sd(seed=11), use_fp16_tc=False)
    assert isinstance(ak.model, ALIKED)
    rgb_ak = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)).astype(np.float32))
    _assert_nnx_train_step_decreases_loss(
        ak.model,
        lambda m: jnp.mean((m(rgb_ak)[0] - 0.5) ** 2),
    )

    # 3. LightGlue (Flax NNX)
    lg = PretrainedLightGlueJAX(features="aliked", tensors=_make_mini_lg_pth_sd(128, False, seed=13), use_fp16_tc=False)
    assert isinstance(lg.model, LightGlue)
    k0 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(16, 2)).astype(np.float32))
    k1 = jnp.asarray(rng.uniform(-1.0, 1.0, size=(16, 2)).astype(np.float32))
    d0 = jnp.asarray(rng.normal(size=(16, 128)).astype(np.float32))
    d1 = jnp.asarray(rng.normal(size=(16, 128)).astype(np.float32))
    mask = jnp.ones((16,), dtype=bool)
    _assert_nnx_train_step_decreases_loss(
        lg.model,
        lambda m: jnp.mean((m(k0, k1, d0, d1, mask, mask) + 1.0) ** 2),
    )

    # 4. DINOv3 Backbone (Flax NNX)
    dino_dir = _make_synthetic_dinov3_dir(tmp_path / "dinov3_nnx", hidden_size=32, num_heads=4, num_layers=1)
    dino = DINOBackboneJAX(str(dino_dir), use_fp16_tc=False)
    assert isinstance(dino.model, DINOBackbone)
    rgb_dino = jnp.asarray(rng.normal(size=(1, 32, 32, 3)).astype(np.float32))
    _assert_nnx_train_step_decreases_loss(
        dino.model,
        lambda m: jnp.mean((m(rgb_dino)[0] - 0.5) ** 2),
    )

    # 5. RoMaV2 (Flax NNX)
    roma = RoMaV2JAX(RoMaV2Config(enabled=True, use_fp16_tc=False), state_dict=_make_mini_romav2_sd(seed=17))
    assert isinstance(roma.model, RoMaV2)
    graphdef, state = nnx.split(roma.model)
    assert len(jax.tree_util.tree_leaves(state)) > 10
    assert isinstance(nnx.merge(graphdef, state), RoMaV2)


def test_pure_in_memory_functional_api_reconstruct_and_bundle_adjust(tmp_path: Path) -> None:
    """``pallax.api.reconstruct`` and ``bundle_adjust`` run purely in memory with zero SQLite/INI files."""
    from PIL import Image
    from benchmarks.benchmark_synthetic_e2e import generate_dataset

    img_dir = tmp_path / "synth"
    generate_dataset(img_dir, num_views=5, W=320, H=240)
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in sorted(img_dir.glob("*.png"))]

    base = PipelineConfig()
    cfg = base.replace(
        run_dense=False,
        sift=base.sift.replace(num_octaves=3, max_num_features=768, max_image_size=320),
        sfm=base.sfm.replace(shared_camera=True),
    )
    out = reconstruct(imgs, config=cfg, mapper="incremental", run_dense=False, verbose=False)
    assert isinstance(out, ReconstructionOutput)
    assert isinstance(out.scene_state, SceneState)
    assert len(out.reconstruction.images) >= 4
    assert len(out.reconstruction.points3D) >= 30
    assert not any(tmp_path.rglob("*.db")) and not any(tmp_path.rglob("*.ini"))

    # Verify SceneState projection matches Reconstruction directly in JAX
    s = out.scene_state
    p_cam = s.poses.transform(s.points3d[s.obs_pt]) if s.Rs.shape[0] == s.obs_img.shape[0] else (
        jnp.einsum("nij,nj->ni", s.Rs[s.obs_img], s.points3d[s.obs_pt]) + s.ts[s.obs_img]
    )
    uv = project_cam_points(p_cam, s.cam_unified[s.obs_cam])
    mean_err = float(jnp.mean(jnp.linalg.norm(uv - s.obs_xy, axis=-1)))
    assert mean_err < 2.0

    # Standalone pure-in-memory bundle_adjust
    refined, ba_res = bundle_adjust(out.reconstruction, config=BAConfig(max_iterations=10))
    assert len(refined.images) == len(out.reconstruction.images)
    assert ba_res.final_rmse <= ba_res.initial_rmse + 1e-4
    assert pallax.__version__ >= "0.1.0"

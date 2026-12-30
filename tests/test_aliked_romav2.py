"""Offline unit tests for checkpoint_io, pure-JAX ALIKED/LightGlue, and RoMa v2."""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path
from typing import Dict

import jax.numpy as jnp
import numpy as np

from pallax.nn.aliked import ALIKEDPretrainedJAX, deform_conv2d_nchw
from pallax.nn.checkpoints import load_pytorch_checkpoint_numpy
from pallax.config import ALIKEDLightGlueConfig, PipelineConfig, RoMaV2Config
from pallax.features import ImageFeatures
from pallax.nn.romav2 import (
    RoMaV2JAX,
    bhwc_grid_sample_zero_jax,
    local_correlation_scan_jax,
    merge_dense_matches_to_sfm_tracks,
    sample_stratified_correspondences,
)
from pallax.nn import PretrainedLightGlueJAX


class _FakeFloatStorage:
    __module__ = "torch"
    __qualname__ = "FloatStorage"


class _FakeHalfStorage:
    __module__ = "torch"
    __qualname__ = "HalfStorage"


class _FakeBFloat16Storage:
    __module__ = "torch"
    __qualname__ = "BFloat16Storage"


class _FakeLongStorage:
    __module__ = "torch"
    __qualname__ = "LongStorage"


def _fake_rebuild_tensor_v2(storage, offset, size, stride, requires_grad, hooks):
    return None


_fake_rebuild_tensor_v2.__module__ = "torch._utils"
_fake_rebuild_tensor_v2.__name__ = "_rebuild_tensor_v2"
_fake_rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
_FakeFloatStorage.__name__ = "FloatStorage"
_FakeHalfStorage.__name__ = "HalfStorage"
_FakeBFloat16Storage.__name__ = "BFloat16Storage"
_FakeLongStorage.__name__ = "LongStorage"


class _PtZipWriter(pickle.Pickler):
    def persistent_id(self, obj):
        if isinstance(obj, tuple) and len(obj) == 5 and obj[0] == "storage":
            return obj
        return None


class _TensorProxy:
    def __init__(self, st_cls, key, numel, offset, size, stride):
        self.args = (("storage", st_cls, key, "cpu", numel), offset, size, stride, False, collections.OrderedDict())

    def __reduce__(self):
        return (_fake_rebuild_tensor_v2, self.args)


def _build_synthetic_pt_zip(path: Path) -> None:
    """Create a minimal PyTorch-format ZIP archive without importing torch."""
    f32 = np.linspace(-2.0, 3.0, 12, dtype=np.float32).reshape(3, 4)
    f16 = np.array([[1.5, -0.25], [0.5, 4.0]], dtype=np.float16)
    bf16_src = np.array([1.0, -2.5, 3.25, 0.0], dtype=np.float32)
    bf16_u16 = (bf16_src.view(np.uint32) >> 16).astype(np.uint16)
    i64 = np.array([10, 20, 30], dtype=np.int64)
    off_buf = np.array([99.0, 88.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)

    with zipfile.ZipFile(path, mode="w") as zf:
        zf.writestr("archive/data/0", f32.astype("<f4").tobytes())
        zf.writestr("archive/data/1", f16.astype("<f2").tobytes())
        zf.writestr("archive/data/2", bf16_u16.astype("<u2").tobytes())
        zf.writestr("archive/data/3", i64.astype("<i8").tobytes())
        zf.writestr("archive/data/4", off_buf.astype("<f4").tobytes())

        sd = collections.OrderedDict(
            [
                ("w_f32", _TensorProxy(_FakeFloatStorage, "0", 12, 0, (3, 4), (4, 1))),
                ("w_f16", _TensorProxy(_FakeHalfStorage, "1", 4, 0, (2, 2), (2, 1))),
                ("w_bf16", _TensorProxy(_FakeBFloat16Storage, "2", 4, 0, (4,), (1,))),
                ("idx_i64", _TensorProxy(_FakeLongStorage, "3", 3, 0, (3,), (1,))),
                ("w_offset", _TensorProxy(_FakeFloatStorage, "4", 8, 2, (2, 3), (3, 1))),
            ]
        )

        import sys
        import types

        fake_torch = types.ModuleType("torch")
        fake_torch.FloatStorage = _FakeFloatStorage
        fake_torch.HalfStorage = _FakeHalfStorage
        fake_torch.BFloat16Storage = _FakeBFloat16Storage
        fake_torch.LongStorage = _FakeLongStorage
        fake_utils = types.ModuleType("torch._utils")
        fake_utils._rebuild_tensor_v2 = _fake_rebuild_tensor_v2
        old_t = sys.modules.get("torch")
        old_u = sys.modules.get("torch._utils")
        sys.modules["torch"] = fake_torch
        sys.modules["torch._utils"] = fake_utils
        try:
            buf = io.BytesIO()
            _PtZipWriter(buf, protocol=2).dump(sd)
            zf.writestr("archive/data.pkl", buf.getvalue())
        finally:
            if old_t is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = old_t
            if old_u is None:
                sys.modules.pop("torch._utils", None)
            else:
                sys.modules["torch._utils"] = old_u


def test_checkpoint_io_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "mini.pt"
    _build_synthetic_pt_zip(ckpt)
    loaded = load_pytorch_checkpoint_numpy(ckpt)
    assert set(loaded.keys()) == {"w_f32", "w_f16", "w_bf16", "idx_i64", "w_offset"}
    assert np.allclose(loaded["w_f32"], np.linspace(-2.0, 3.0, 12, dtype=np.float32).reshape(3, 4))
    assert np.allclose(loaded["w_f16"], np.array([[1.5, -0.25], [0.5, 4.0]], dtype=np.float32))
    assert np.allclose(loaded["w_bf16"], np.array([1.0, -2.5, 3.25, 0.0], dtype=np.float32))
    assert np.array_equal(loaded["idx_i64"], np.array([10, 20, 30], dtype=np.int64))
    assert np.allclose(loaded["w_offset"], np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))


def test_deform_conv2d_exact_parity() -> None:
    rng = np.random.default_rng(0)
    B, C_in, C_out, H, W = 2, 4, 6, 7, 9
    x = rng.normal(size=(B, C_in, H, W)).astype(np.float32)
    off = rng.uniform(-2.0, 2.0, size=(B, 18, H, W)).astype(np.float32)
    w = rng.normal(size=(C_out, C_in, 3, 3)).astype(np.float32)
    bias = rng.normal(size=(C_out,)).astype(np.float32)

    out_jax = np.asarray(deform_conv2d_nchw(jnp.asarray(x), jnp.asarray(off), jnp.asarray(w), jnp.asarray(bias), padding=1))

    # Explicit reference loop matching torchvision.ops.deform_conv2d
    out_ref = np.zeros((B, C_out, H, W), dtype=np.float32)
    for b in range(B):
        for oh in range(H):
            for ow in range(W):
                val = bias.copy()
                for i in range(3):
                    for j in range(3):
                        idx = 3 * i + j
                        py = oh + (i - 1) + off[b, 2 * idx, oh, ow]
                        px = ow + (j - 1) + off[b, 2 * idx + 1, oh, ow]
                        samp = np.zeros((C_in,), dtype=np.float32)
                        if -1.0 < py < H and -1.0 < px < W:
                            y0, x0 = int(np.floor(py)), int(np.floor(px))
                            y1, x1 = y0 + 1, x0 + 1
                            ly, lx = py - y0, px - x0
                            hy, hx = 1.0 - ly, 1.0 - lx
                            if 0 <= y0 < H and 0 <= x0 < W:
                                samp += hy * hx * x[b, :, y0, x0]
                            if 0 <= y0 < H and 0 <= x1 < W:
                                samp += hy * lx * x[b, :, y0, x1]
                            if 0 <= y1 < H and 0 <= x0 < W:
                                samp += ly * hx * x[b, :, y1, x0]
                            if 0 <= y1 < H and 0 <= x1 < W:
                                samp += ly * lx * x[b, :, y1, x1]
                        val += w[:, :, i, j] @ samp
                out_ref[b, :, oh, ow] = val

    assert np.max(np.abs(out_jax - out_ref)) < 1e-5


def _make_mini_aliked_sd(seed: int = 1) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c1, c2, c3, c4, dim, M = 16, 32, 64, 128, 128, 16
    sd: Dict[str, np.ndarray] = {}

    def _conv(k: str, co: int, ci: int, kh: int = 3, bias: bool = False) -> None:
        sd[f"{k}.weight"] = rng.normal(scale=0.1, size=(co, ci, kh, kh)).astype(np.float32)
        if bias:
            sd[f"{k}.bias"] = rng.normal(scale=0.05, size=(co,)).astype(np.float32)

    def _bn(k: str, c: int) -> None:
        sd[f"{k}.weight"] = np.ones((c,), dtype=np.float32)
        sd[f"{k}.bias"] = np.zeros((c,), dtype=np.float32)
        sd[f"{k}.running_mean"] = np.zeros((c,), dtype=np.float32)
        sd[f"{k}.running_var"] = np.ones((c,), dtype=np.float32)

    _conv("block1.conv1", c1, 3)
    _bn("block1.bn1", c1)
    _conv("block1.conv2", c1, c1)
    _bn("block1.bn2", c1)
    _conv("block2.conv1", c2, c1)
    _bn("block2.bn1", c2)
    _conv("block2.conv2", c2, c2)
    _bn("block2.bn2", c2)
    _conv("block2.downsample", c2, c1, kh=1, bias=True)

    for b_idx, (ci, co) in ((3, (c2, c3)), (4, (c3, c4))):
        _conv(f"block{b_idx}.conv1.offset_conv", 18, ci, bias=True)
        _conv(f"block{b_idx}.conv1.regular_conv", co, ci)
        _bn(f"block{b_idx}.bn1", co)
        _conv(f"block{b_idx}.conv2.offset_conv", 18, co, bias=True)
        _conv(f"block{b_idx}.conv2.regular_conv", co, co)
        _bn(f"block{b_idx}.bn2", co)
        _conv(f"block{b_idx}.downsample", co, ci, kh=1, bias=True)

    for i, ci in ((1, c1), (2, c2), (3, c3), (4, c4)):
        _conv(f"conv{i}", dim // 4, ci, kh=1, bias=False)
    _conv("score_head.0", 8, dim, kh=1, bias=False)
    _conv("score_head.2", 4, 8, kh=3, bias=False)
    _conv("score_head.4", 4, 4, kh=3, bias=False)
    _conv("score_head.6", 1, 4, kh=3, bias=False)
    _conv("desc_head.offset_conv.0", 2 * M, dim, kh=3, bias=True)
    _conv("desc_head.offset_conv.2", 2 * M, 2 * M, kh=1, bias=True)
    _conv("desc_head.sf_conv", dim, dim, kh=1, bias=False)
    sd["desc_head.agg_weights"] = rng.normal(scale=0.1, size=(M, dim, dim)).astype(np.float32)
    return sd


def _make_mini_lg_pth_sd(input_dim: int, add_scale_ori: bool, seed: int = 2) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_layers, d, heads = 2, 32, 2
    head_dim = d // heads
    pos_in = 4 if add_scale_ori else 2
    sd: Dict[str, np.ndarray] = {
        "posenc.Wr.weight": rng.normal(scale=0.2, size=(head_dim // 2, pos_in)).astype(np.float32),
        "input_proj.weight": rng.normal(scale=0.2, size=(d, input_dim)).astype(np.float32),
        "input_proj.bias": np.zeros((d,), dtype=np.float32),
    }
    for i in range(n_layers):
        sd[f"transformers.{i}.self_attn.Wqkv.weight"] = rng.normal(scale=0.2, size=(3 * d, d)).astype(np.float32)
        sd[f"transformers.{i}.self_attn.Wqkv.bias"] = np.zeros((3 * d,), dtype=np.float32)
        sd[f"transformers.{i}.self_attn.out_proj.weight"] = rng.normal(scale=0.2, size=(d, d)).astype(np.float32)
        sd[f"transformers.{i}.self_attn.out_proj.bias"] = np.zeros((d,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_qk.weight"] = rng.normal(scale=0.2, size=(d, d)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_qk.bias"] = np.zeros((d,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_v.weight"] = rng.normal(scale=0.2, size=(d, d)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_v.bias"] = np.zeros((d,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_out.weight"] = rng.normal(scale=0.2, size=(d, d)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_out.bias"] = np.zeros((d,), dtype=np.float32)
        for pfx in ("self_attn", "cross_attn"):
            sd[f"transformers.{i}.{pfx}.ffn.0.weight"] = rng.normal(scale=0.2, size=(2 * d, 2 * d)).astype(np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.0.bias"] = np.zeros((2 * d,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.1.weight"] = np.ones((2 * d,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.1.bias"] = np.zeros((2 * d,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.3.weight"] = rng.normal(scale=0.2, size=(d, 2 * d)).astype(np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.3.bias"] = np.zeros((d,), dtype=np.float32)
    sd[f"log_assignment.{n_layers - 1}.final_proj.weight"] = rng.normal(scale=0.2, size=(d, d)).astype(np.float32)
    sd[f"log_assignment.{n_layers - 1}.final_proj.bias"] = np.zeros((d,), dtype=np.float32)
    sd[f"log_assignment.{n_layers - 1}.matchability.weight"] = rng.normal(scale=0.2, size=(1, d)).astype(np.float32)
    sd[f"log_assignment.{n_layers - 1}.matchability.bias"] = np.zeros((1,), dtype=np.float32)
    return sd


def test_aliked_and_lightglue_synthetic() -> None:
    rng = np.random.default_rng(7)
    ak = ALIKEDPretrainedJAX(
        ALIKEDLightGlueConfig(enabled=True, max_num_keypoints=64, detection_threshold=0.0, keep_mode="spatial_grid"),
        state_dict=_make_mini_aliked_sd(),
    )
    img = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
    feat = ak.extract(img, orig_size=(256, 192))
    assert feat.keypoints.shape[1] == 4 and feat.keypoints.shape[0] > 0
    assert feat.descriptors.shape == (feat.keypoints.shape[0], 128)
    norms = np.linalg.norm(feat.descriptors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Check ALIKED_LIGHTGLUE & SIFT_LIGHTGLUE bucket-padding invariance
    for feat_type, add_so in (("aliked", False), ("sift", True)):
        lg = PretrainedLightGlueJAX(
            features=feat_type,
            tensors=_make_mini_lg_pth_sd(128, add_so, seed=3 if add_so else 2),
            use_fp16_tc=False,
        )
        assert lg.add_scale_ori is add_so
        f0 = ImageFeatures(
            keypoints=np.column_stack([rng.uniform(0, 120, 19), rng.uniform(0, 90, 19), rng.uniform(1, 8, 19), rng.uniform(-np.pi, np.pi, 19)]).astype(np.float32),
            descriptors=rng.normal(size=(19, 128)).astype(np.float32),
            responses=np.ones((19,), dtype=np.float32),
            width=128,
            height=96,
        )
        f1 = ImageFeatures(
            keypoints=np.column_stack([rng.uniform(0, 120, 23), rng.uniform(0, 90, 23), rng.uniform(1, 8, 23), rng.uniform(-np.pi, np.pi, 23)]).astype(np.float32),
            descriptors=rng.normal(size=(23, 128)).astype(np.float32),
            responses=np.ones((23,), dtype=np.float32),
            width=128,
            height=96,
        )
        la_tight = np.asarray(lg.match_assignment(f0, f1, bucket_n=23))[:19, :23]
        la_pad = np.asarray(lg.match_assignment(f0, f1, bucket_n=64))[:19, :23]
        assert np.allclose(la_tight, la_pad, rtol=1e-4, atol=1e-3)


def _make_mini_romav2_sd(seed: int = 11) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sd: Dict[str, np.ndarray] = {}
    d_dim, d_heads, d_depth, d_patch = 32, 2, 2, 16
    mv_dim, mv_heads, mv_depth = 24, 2, 2
    dpt_f = 16
    dpt_oc = [8, 16, 32, 32]

    # DINOv3 mini backbone
    sd["f.patch_embed.proj.weight"] = rng.normal(scale=0.1, size=(d_dim, 3, d_patch, d_patch)).astype(np.float32)
    sd["f.patch_embed.proj.bias"] = np.zeros((d_dim,), dtype=np.float32)
    sd["f.cls_token"] = rng.normal(scale=0.1, size=(1, 1, d_dim)).astype(np.float32)
    sd["f.storage_tokens"] = rng.normal(scale=0.1, size=(1, 2, d_dim)).astype(np.float32)
    sd["f.rope_embed.periods"] = np.geomspace(1.0, 100.0, (d_dim // d_heads) // 4, dtype=np.float32)
    sd["f.norm.weight"] = np.ones((d_dim,), dtype=np.float32)
    sd["f.norm.bias"] = np.zeros((d_dim,), dtype=np.float32)
    for i in range(d_depth):
        p = f"f.blocks.{i}"
        sd[f"{p}.norm1.weight"] = np.ones((d_dim,), dtype=np.float32)
        sd[f"{p}.norm1.bias"] = np.zeros((d_dim,), dtype=np.float32)
        sd[f"{p}.attn.qkv.weight"] = rng.normal(scale=0.1, size=(3 * d_dim, d_dim)).astype(np.float32)
        sd[f"{p}.attn.qkv.bias"] = rng.normal(scale=0.01, size=(3 * d_dim,)).astype(np.float32)
        sd[f"{p}.attn.qkv.bias_mask"] = np.full((3 * d_dim,), np.nan, dtype=np.float32)
        sd[f"{p}.attn.proj.weight"] = rng.normal(scale=0.1, size=(d_dim, d_dim)).astype(np.float32)
        sd[f"{p}.attn.proj.bias"] = np.zeros((d_dim,), dtype=np.float32)
        sd[f"{p}.ls1.gamma"] = np.full((d_dim,), 0.1, dtype=np.float32)
        sd[f"{p}.norm2.weight"] = np.ones((d_dim,), dtype=np.float32)
        sd[f"{p}.norm2.bias"] = np.zeros((d_dim,), dtype=np.float32)
        sd[f"{p}.mlp.fc1.weight"] = rng.normal(scale=0.1, size=(2 * d_dim, d_dim)).astype(np.float32)
        sd[f"{p}.mlp.fc1.bias"] = np.zeros((2 * d_dim,), dtype=np.float32)
        sd[f"{p}.mlp.fc2.weight"] = rng.normal(scale=0.1, size=(d_dim, 2 * d_dim)).astype(np.float32)
        sd[f"{p}.mlp.fc2.bias"] = np.zeros((d_dim,), dtype=np.float32)
        sd[f"{p}.ls2.gamma"] = np.full((d_dim,), 0.1, dtype=np.float32)

    # Matcher mini
    sd["matcher.omega"] = rng.normal(scale=1.0, size=(d_dim // 2, 2)).astype(np.float32)
    sd["matcher.scale"] = np.array(1.0, dtype=np.float32)
    sd["matcher.temp"] = np.array(0.1, dtype=np.float32)
    sd["matcher.mv_vit.projector.weight"] = rng.normal(scale=0.1, size=(mv_dim, 2 * d_dim)).astype(np.float32)
    sd["matcher.mv_vit.projector.bias"] = np.zeros((mv_dim,), dtype=np.float32)
    sd["matcher.mv_vit.output_projector.weight"] = rng.normal(scale=0.1, size=(d_dim, mv_dim)).astype(np.float32)
    sd["matcher.mv_vit.output_projector.bias"] = np.zeros((d_dim,), dtype=np.float32)
    sd["matcher.mv_vit.norm.weight"] = np.ones((mv_dim,), dtype=np.float32)
    sd["matcher.mv_vit.norm.bias"] = np.zeros((mv_dim,), dtype=np.float32)
    sd["matcher.mv_vit.rope_embed.periods"] = np.geomspace(1.0, 100.0, (mv_dim // mv_heads) // 4, dtype=np.float32)
    for i in range(mv_depth):
        p = f"matcher.mv_vit.blocks.{i}"
        sd[f"{p}.norm1.weight"] = np.ones((mv_dim,), dtype=np.float32)
        sd[f"{p}.norm1.bias"] = np.zeros((mv_dim,), dtype=np.float32)
        sd[f"{p}.attn.qkv.weight"] = rng.normal(scale=0.1, size=(3 * mv_dim, mv_dim)).astype(np.float32)
        sd[f"{p}.attn.qkv.bias"] = np.zeros((3 * mv_dim,), dtype=np.float32)
        sd[f"{p}.attn.proj.weight"] = rng.normal(scale=0.1, size=(mv_dim, mv_dim)).astype(np.float32)
        sd[f"{p}.attn.proj.bias"] = np.zeros((mv_dim,), dtype=np.float32)
        sd[f"{p}.norm2.weight"] = np.ones((mv_dim,), dtype=np.float32)
        sd[f"{p}.norm2.bias"] = np.zeros((mv_dim,), dtype=np.float32)
        sd[f"{p}.mlp.fc1.weight"] = rng.normal(scale=0.1, size=(2 * mv_dim, mv_dim)).astype(np.float32)
        sd[f"{p}.mlp.fc1.bias"] = np.zeros((2 * mv_dim,), dtype=np.float32)
        sd[f"{p}.mlp.fc2.weight"] = rng.normal(scale=0.1, size=(mv_dim, 2 * mv_dim)).astype(np.float32)
        sd[f"{p}.mlp.fc2.bias"] = np.zeros((mv_dim,), dtype=np.float32)

    hp = "matcher.head"
    sd[f"{hp}.norm.weight"] = np.ones((d_dim,), dtype=np.float32)
    sd[f"{hp}.norm.bias"] = np.zeros((d_dim,), dtype=np.float32)
    for i, oc in enumerate(dpt_oc):
        sd[f"{hp}.projects.{i}.weight"] = rng.normal(scale=0.1, size=(oc, d_dim, 1, 1)).astype(np.float32)
        sd[f"{hp}.projects.{i}.bias"] = np.zeros((oc,), dtype=np.float32)
        sd[f"{hp}.scratch.layer{i + 1}_rn.weight"] = rng.normal(scale=0.1, size=(dpt_f, oc, 3, 3)).astype(np.float32)
    sd[f"{hp}.resize_layers.0.weight"] = rng.normal(scale=0.1, size=(dpt_oc[0], dpt_oc[0], 4, 4)).astype(np.float32)
    sd[f"{hp}.resize_layers.0.bias"] = np.zeros((dpt_oc[0],), dtype=np.float32)
    sd[f"{hp}.resize_layers.1.weight"] = rng.normal(scale=0.1, size=(dpt_oc[1], dpt_oc[1], 2, 2)).astype(np.float32)
    sd[f"{hp}.resize_layers.1.bias"] = np.zeros((dpt_oc[1],), dtype=np.float32)
    sd[f"{hp}.resize_layers.3.weight"] = rng.normal(scale=0.1, size=(dpt_oc[3], dpt_oc[3], 3, 3)).astype(np.float32)
    sd[f"{hp}.resize_layers.3.bias"] = np.zeros((dpt_oc[3],), dtype=np.float32)
    for r_idx in (1, 2, 3, 4):
        rp = f"{hp}.scratch.refinenet{r_idx}"
        sd[f"{rp}.out_conv.weight"] = rng.normal(scale=0.1, size=(dpt_f, dpt_f, 1, 1)).astype(np.float32)
        sd[f"{rp}.out_conv.bias"] = np.zeros((dpt_f,), dtype=np.float32)
        for tag in (("resConfUnit2",) if r_idx == 4 else ("resConfUnit1", "resConfUnit2")):
            sd[f"{rp}.{tag}.conv1.weight"] = rng.normal(scale=0.1, size=(dpt_f, dpt_f, 3, 3)).astype(np.float32)
            sd[f"{rp}.{tag}.conv1.bias"] = np.zeros((dpt_f,), dtype=np.float32)
            sd[f"{rp}.{tag}.conv2.weight"] = rng.normal(scale=0.1, size=(dpt_f, dpt_f, 3, 3)).astype(np.float32)
            sd[f"{rp}.{tag}.conv2.bias"] = np.zeros((dpt_f,), dtype=np.float32)
    sd[f"{hp}.scratch.output_conv1.weight"] = rng.normal(scale=0.1, size=(dpt_f // 2, dpt_f, 3, 3)).astype(np.float32)
    sd[f"{hp}.scratch.output_conv1.bias"] = np.zeros((dpt_f // 2,), dtype=np.float32)
    sd[f"{hp}.scratch.output_conv2.0.weight"] = rng.normal(scale=0.1, size=(8, dpt_f // 2, 3, 3)).astype(np.float32)
    sd[f"{hp}.scratch.output_conv2.0.bias"] = np.zeros((8,), dtype=np.float32)
    sd[f"{hp}.scratch.output_conv2.2.weight"] = rng.normal(scale=0.1, size=(3, 8, 1, 1)).astype(np.float32)
    sd[f"{hp}.scratch.output_conv2.2.bias"] = np.zeros((3,), dtype=np.float32)

    # VGG19_BN[:27]
    vgg_specs = [(0, 3, 64), (3, 64, 64), (7, 64, 128), (10, 128, 128), (14, 128, 256), (17, 256, 256), (20, 256, 256), (23, 256, 256)]
    for idx, ci, co in vgg_specs:
        sd[f"refiner_features.layers.{idx}.weight"] = rng.normal(scale=0.05, size=(co, ci, 3, 3)).astype(np.float32)
        sd[f"refiner_features.layers.{idx}.bias"] = np.zeros((co,), dtype=np.float32)
        sd[f"refiner_features.layers.{idx + 1}.weight"] = np.ones((co,), dtype=np.float32)
        sd[f"refiner_features.layers.{idx + 1}.bias"] = np.zeros((co,), dtype=np.float32)
        sd[f"refiner_features.layers.{idx + 1}.running_mean"] = np.zeros((co,), dtype=np.float32)
        sd[f"refiner_features.layers.{idx + 1}.running_var"] = np.ones((co,), dtype=np.float32)

    # Mini ConvRefiners (1 hidden block each)
    ref_specs = [(4, 256, 8, 4, 3), (2, 128, 6, 4, 1), (1, 64, 4, 4, None)]
    for ps, fd, pd, dd, lcr in ref_specs:
        hd = 2 * pd + dd + ((2 * lcr + 1) ** 2 if lcr is not None else 0)
        rp = f"refiners.{ps}"
        sd[f"{rp}.proj.weight"] = rng.normal(scale=0.1, size=(pd, fd)).astype(np.float32)
        sd[f"{rp}.proj.bias"] = np.zeros((pd,), dtype=np.float32)
        sd[f"{rp}.disp_emb.weight"] = rng.normal(scale=0.1, size=(dd, 2, 1, 1)).astype(np.float32)
        sd[f"{rp}.disp_emb.bias"] = np.zeros((dd,), dtype=np.float32)
        for bp in (f"{rp}.block1", f"{rp}.hidden_blocks.0"):
            sd[f"{bp}.conv_depthwise.weight"] = rng.normal(scale=0.05, size=(hd, 1, 5, 5)).astype(np.float32)
            sd[f"{bp}.conv_depthwise.bias"] = np.zeros((hd,), dtype=np.float32)
            sd[f"{bp}.norm.weight"] = np.ones((hd,), dtype=np.float32)
            sd[f"{bp}.norm.bias"] = np.zeros((hd,), dtype=np.float32)
            sd[f"{bp}.norm.running_mean"] = np.zeros((hd,), dtype=np.float32)
            sd[f"{bp}.norm.running_var"] = np.ones((hd,), dtype=np.float32)
            sd[f"{bp}.conv_pointwise.weight"] = rng.normal(scale=0.05, size=(hd, hd, 1, 1)).astype(np.float32)
            sd[f"{bp}.conv_pointwise.bias"] = np.zeros((hd,), dtype=np.float32)
        sd[f"{rp}.warp_head.weight"] = rng.normal(scale=0.05, size=(2, hd, 1, 1)).astype(np.float32)
        sd[f"{rp}.warp_head.bias"] = np.zeros((2,), dtype=np.float32)
        sd[f"{rp}.confidence_head.weight"] = rng.normal(scale=0.05, size=(4, hd, 1, 1)).astype(np.float32)
        sd[f"{rp}.confidence_head.bias"] = np.zeros((4,), dtype=np.float32)
    return sd


def test_romav2_local_corr_and_mini_forward() -> None:
    rng = np.random.default_rng(13)
    B, H, W, C, r = 1, 8, 10, 6, 2
    f0 = jnp.asarray(rng.normal(size=(B, H, W, C)).astype(np.float32))
    f1 = jnp.asarray(rng.normal(size=(B, H, W, C)).astype(np.float32))
    warp = jnp.asarray(rng.uniform(-0.8, 0.8, size=(B, H, W, 2)).astype(np.float32))
    corr_scan = np.asarray(local_correlation_scan_jax(f0, f1, warp, r))

    ys = np.linspace(-2.0 * r / H, 2.0 * r / H, 2 * r + 1, dtype=np.float32)
    xs = np.linspace(-2.0 * r / W, 2.0 * r / W, 2 * r + 1, dtype=np.float32)
    ref_list = []
    for dy in ys:
        for dx in xs:
            off = jnp.asarray([dx, dy], dtype=jnp.float32)[None, None, None, :]
            samp = bhwc_grid_sample_zero_jax(f1, warp + off)
            ref_list.append(np.asarray(jnp.sum(f0 * samp, axis=-1)) / np.sqrt(float(C)))
    corr_ref = np.stack(ref_list, axis=1)
    assert np.max(np.abs(corr_scan - corr_ref)) < 1e-5

    # Mini end-to-end RoMaV2 forward (setting overridden to tiny 64x64)
    model = RoMaV2JAX(
        RoMaV2Config(enabled=True, setting="turbo", use_fp16_tc=False),
        state_dict=_make_mini_romav2_sd(),
    )
    model.H_lr = model.W_lr = 64
    rgb0 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    rgb1 = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    pred = model.match(rgb0, rgb1)
    assert pred["warp_AB"].shape == (64, 64, 2)
    assert pred["overlap_AB"].shape == (64, 64)
    assert np.all(np.isfinite(pred["warp_AB"]))

    # Stratified sampling + multi-view track merger (verify track length >= 3 & weighted centroid)
    p12_a = np.array([[100.0, 200.0], [300.0, 400.0]] + [[50.0 + i * 20, 60.0] for i in range(18)], dtype=np.float32)
    p12_b = np.array([[110.0, 210.0], [310.0, 410.0]] + [[55.0 + i * 20, 65.0] for i in range(18)], dtype=np.float32)
    c12 = np.full((20,), 0.8, dtype=np.float32)
    p23_b = p12_b.copy()
    p23_b[0] += np.array([0.4, -0.2], dtype=np.float32)  # within 1.5 px merge radius!
    p23_c = np.array([[120.0, 220.0], [320.0, 420.0]] + [[60.0 + i * 20, 70.0] for i in range(18)], dtype=np.float32)
    c23 = np.full((20,), 0.4, dtype=np.float32)
    p13_a = p12_a.copy()
    p13_c = p23_c.copy()
    c13 = np.full((20,), 0.9, dtype=np.float32)

    feats, matches = merge_dense_matches_to_sfm_tracks(
        {(1, 2): (p12_a, p12_b, c12), (2, 3): (p23_b, p23_c, c23), (1, 3): (p13_a, p13_c, c13)},
        {1: (640, 480), 2: (640, 480), 3: (640, 480)},
        merge_radius_px=1.5,
        min_num_matches=15,
    )
    assert set(matches.keys()) == {(1, 2), (2, 3), (1, 3)}
    # Verify exact confidence-weighted centroid on image 2 point 0
    k2_0 = feats[2].keypoints[matches[(1, 2)][0, 1], :2]
    exp_x = (110.0 * 0.8 + 110.4 * 0.4) / 1.2
    exp_y = (210.0 * 0.8 + 209.8 * 0.4) / 1.2
    assert np.allclose(k2_0, [exp_x, exp_y], atol=1e-4)
    # Verify track length 3 consistency (1->2 matches 2->3 matches 1->3)
    m12 = dict(map(tuple, matches[(1, 2)].tolist()))
    m23 = dict(map(tuple, matches[(2, 3)].tolist()))
    m13 = dict(map(tuple, matches[(1, 3)].tolist()))
    assert all(m23[m12[k]] == m13[k] for k in m12)
    masked, pairs = merge_dense_matches_to_sfm_tracks(
        {(1, 2): (p12_a, p12_b, c12)}, {1: (640, 480), 2: (640, 480)},
        masks={2: np.zeros((240, 320), np.uint8)},
    )
    assert not pairs and not len(masked[1].keypoints) and not len(masked[2].keypoints)

    # Verify PipelineConfig presets construct cleanly
    for p_name in ("white_wall", "aliked_lg", "sift_lg", "splg_dino", "romav2_dino"):
        pc = PipelineConfig.from_preset(p_name)
        assert pc is not None
    # Verify sample_stratified_correspondences covers all quadrants evenly
    w_syn = np.zeros((32, 32, 2), dtype=np.float32)
    o_syn = np.full((32, 32), 0.9, dtype=np.float32)
    pa, pb, _cf = sample_stratified_correspondences(w_syn, o_syn, (320, 320), (320, 320), max_matches=64, grid_cols=4, grid_rows=4)
    assert pa.shape == (64, 2) and pb.shape == (64, 2)
    assert np.sum((pa[:, 0] > 160) & (pa[:, 1] > 160)) == 16

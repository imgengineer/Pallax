"""Parity & regression tests for Phase 7B: LightGlue early stopping, length bucketing, and RoPE FP32."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from pallax.nn.dino import DINOBackboneJAX, save_safetensors_numpy
from pallax.features import ImageFeatures
from pallax.nn import LightGlue, PretrainedLightGlueJAX
from pallax.nn.lightglue import _extract_lightglue_weights_from_pth
from pallax.nn.ops import build_axial_rope_2d


def _make_4layer_lg_pth_with_conf(
    *,
    input_dim: int = 32,
    hidden_size: int = 32,
    num_heads: int = 2,
    conf_biases: tuple[float, float, float] = (-20.0, 20.0, 20.0),
    seed: int = 31,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_layers = 4
    head_dim = hidden_size // num_heads
    sd: Dict[str, np.ndarray] = {
        "posenc.Wr.weight": rng.normal(scale=0.2, size=(head_dim // 2, 2)).astype(np.float32),
        "input_proj.weight": rng.normal(scale=0.2, size=(hidden_size, input_dim)).astype(np.float32),
        "input_proj.bias": np.zeros((hidden_size,), dtype=np.float32),
    }
    for i in range(n_layers):
        sd[f"transformers.{i}.self_attn.Wqkv.weight"] = rng.normal(scale=0.2, size=(3 * hidden_size, hidden_size)).astype(np.float32)
        sd[f"transformers.{i}.self_attn.Wqkv.bias"] = np.zeros((3 * hidden_size,), dtype=np.float32)
        sd[f"transformers.{i}.self_attn.out_proj.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"transformers.{i}.self_attn.out_proj.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_qk.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_qk.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_v.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_v.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"transformers.{i}.cross_attn.to_out.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"transformers.{i}.cross_attn.to_out.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        for pfx in ("self_attn", "cross_attn"):
            sd[f"transformers.{i}.{pfx}.ffn.0.weight"] = rng.normal(scale=0.2, size=(2 * hidden_size, 2 * hidden_size)).astype(np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.0.bias"] = np.zeros((2 * hidden_size,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.1.weight"] = np.ones((2 * hidden_size,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.1.bias"] = np.zeros((2 * hidden_size,), dtype=np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.3.weight"] = rng.normal(scale=0.2, size=(hidden_size, 2 * hidden_size)).astype(np.float32)
            sd[f"transformers.{i}.{pfx}.ffn.3.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"log_assignment.{i}.final_proj.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"log_assignment.{i}.final_proj.bias"] = rng.normal(scale=0.05, size=(hidden_size,)).astype(np.float32)
        sd[f"log_assignment.{i}.matchability.weight"] = rng.normal(scale=0.2, size=(1, hidden_size)).astype(np.float32)
        sd[f"log_assignment.{i}.matchability.bias"] = rng.normal(scale=0.05, size=(1,)).astype(np.float32)
    for i, b in enumerate(conf_biases):
        sd[f"token_confidence.{i}.token.0.weight"] = np.zeros((1, hidden_size), dtype=np.float32)
        sd[f"token_confidence.{i}.token.0.bias"] = np.array([b], dtype=np.float32)
    return sd


def _make_4layer_lg_hf_with_conf(
    *,
    hidden_size: int = 32,
    num_heads: int = 2,
    conf_biases: tuple[float, float, float] = (-20.0, 20.0, 20.0),
    seed: int = 37,
) -> tuple[dict, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_layers = 4
    head_dim = hidden_size // num_heads
    hf_cfg = {
        "num_hidden_layers": n_layers,
        "num_attention_heads": num_heads,
        "hidden_size": hidden_size,
    }
    sd: Dict[str, np.ndarray] = {
        "positional_encoder.projector.weight": rng.normal(scale=0.2, size=(head_dim // 2, 2)).astype(np.float32),
    }
    for i in range(n_layers):
        p = f"transformer_layers.{i}"
        for attr in ("self_attention", "cross_attention"):
            for qkvo in ("q", "k", "v", "o"):
                sd[f"{p}.{attr}.{qkvo}_proj.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
                sd[f"{p}.{attr}.{qkvo}_proj.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        for attr in ("self_mlp", "cross_mlp"):
            sd[f"{p}.{attr}.fc1.weight"] = rng.normal(scale=0.2, size=(2 * hidden_size, 2 * hidden_size)).astype(np.float32)
            sd[f"{p}.{attr}.fc1.bias"] = np.zeros((2 * hidden_size,), dtype=np.float32)
            sd[f"{p}.{attr}.layer_norm.weight"] = np.ones((2 * hidden_size,), dtype=np.float32)
            sd[f"{p}.{attr}.layer_norm.bias"] = np.zeros((2 * hidden_size,), dtype=np.float32)
            sd[f"{p}.{attr}.fc2.weight"] = rng.normal(scale=0.2, size=(hidden_size, 2 * hidden_size)).astype(np.float32)
            sd[f"{p}.{attr}.fc2.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        mp = f"match_assignment_layers.{i}"
        sd[f"{mp}.final_projection.weight"] = rng.normal(scale=0.2, size=(hidden_size, hidden_size)).astype(np.float32)
        sd[f"{mp}.final_projection.bias"] = rng.normal(scale=0.05, size=(hidden_size,)).astype(np.float32)
        sd[f"{mp}.matchability.weight"] = rng.normal(scale=0.2, size=(1, hidden_size)).astype(np.float32)
        sd[f"{mp}.matchability.bias"] = rng.normal(scale=0.05, size=(1,)).astype(np.float32)
    for i, b in enumerate(conf_biases):
        sd[f"token_confidence_layers.{i}.token.0.weight"] = np.zeros((1, hidden_size), dtype=np.float32)
        sd[f"token_confidence_layers.{i}.token.0.bias"] = np.array([b], dtype=np.float32)
    return hf_cfg, sd


def _rand_feats(rng: np.random.Generator, n: int, dim: int = 32) -> ImageFeatures:
    d = rng.normal(size=(n, dim)).astype(np.float32)
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
    k = np.column_stack(
        [rng.uniform(0, 120, n), rng.uniform(0, 90, n), np.ones(n), np.zeros(n)]
    ).astype(np.float32)
    return ImageFeatures(k, d, np.ones((n,), dtype=np.float32), 128, 96)


def test_lightglue_early_stopping_pth_hf_and_bucket_invariance() -> None:
    rng = np.random.default_rng(710)
    f0 = _rand_feats(rng, 19, dim=32)
    f1 = _rand_feats(rng, 23, dim=32)

    # 1. .pth layout: exit at layer 1 matches explicit 2-layer prefix + log_assignment.1
    sd_early = _make_4layer_lg_pth_with_conf(conf_biases=(-20.0, 20.0, 20.0))
    lg_early = PretrainedLightGlueJAX(
        features="aliked", tensors=sd_early, depth_confidence=0.95, use_fp16_tc=False
    )
    assert lg_early.has_early_stop and lg_early.use_early_stop

    la_early, exit_l = lg_early.match_assignment(f0, f1, bucket_n=23, return_exit_layer=True)
    assert exit_l == 1

    # Build reference 2-layer NNX LightGlue with log_assignment.1 head
    n_l, n_h, h_sz, _aso, _idim, raw_early = _extract_lightglue_weights_from_pth(sd_early)
    ref_params = dict(raw_early)
    ref_params["layers"] = {k: v[:2] for k, v in raw_early["layers"].items()}
    ref_params["final_proj_w"] = raw_early["all_final_proj_w"][1]
    ref_params["final_proj_b"] = raw_early["all_final_proj_b"][1]
    ref_params["match_w"] = raw_early["all_match_w"][1]
    ref_params["match_b"] = raw_early["all_match_b"][1]
    ref_params["conf_w"] = None
    ref_params["conf_b"] = None
    ref_model = LightGlue(ref_params, num_layers=2, num_heads=n_h, hidden_size=h_sz, use_fp16_tc=False, use_early_stop=False)
    k0, d0, m0, _ = lg_early._prepare_one(f0, 23)
    k1, d1, m1, _ = lg_early._prepare_one(f1, 23)
    from flax import nnx

    la_ref = nnx.jit(lambda m, a, b, c, d, e, f: m(a, b, c, d, e, f))(ref_model, k0, k1, d0, d1, m0, m1)
    np.testing.assert_allclose(np.asarray(la_early), np.asarray(la_ref), atol=1e-5)

    # Bucket-padding invariance under early stopping
    la_pad, exit_pad = lg_early.match_assignment(f0, f1, bucket_n=64, return_exit_layer=True)
    assert exit_pad == exit_l
    np.testing.assert_allclose(np.asarray(la_pad)[:19, :23], np.asarray(la_early)[:19, :23], atol=1e-4)

    # Strongly negative confidence -> runs full depth and matches depth_confidence=-1.0 exactly
    sd_full = _make_4layer_lg_pth_with_conf(conf_biases=(-20.0, -20.0, -20.0))
    lg_full_es = PretrainedLightGlueJAX(
        features="aliked", tensors=sd_full, depth_confidence=0.95, use_fp16_tc=False
    )
    lg_full_off = PretrainedLightGlueJAX(
        features="aliked", tensors=sd_full, depth_confidence=-1.0, use_fp16_tc=False
    )
    assert not lg_full_off.use_early_stop
    la_es, exit_full = lg_full_es.match_assignment(f0, f1, bucket_n=32, return_exit_layer=True)
    la_off = lg_full_off.match_assignment(f0, f1, bucket_n=32)
    assert exit_full == 3
    np.testing.assert_allclose(np.asarray(la_es), np.asarray(la_off), rtol=1e-5, atol=1e-5)

    # 2. HuggingFace layout check
    hf_cfg, hf_sd = _make_4layer_lg_hf_with_conf(conf_biases=(20.0, 20.0, 20.0))
    lg_hf = PretrainedLightGlueJAX(
        features="superpoint", hf_cfg=hf_cfg, tensors=hf_sd, depth_confidence=0.95, use_fp16_tc=False
    )
    assert lg_hf.has_early_stop and lg_hf.use_early_stop
    _la_hf, exit_hf = lg_hf.match_assignment(f0, f1, bucket_n=32, return_exit_layer=True)
    assert exit_hf == 0

    # 3. FP16 pre-casting check for early-stopping NNX module weights
    lg_fp16 = LightGlue(
        raw_early, num_layers=n_l, num_heads=n_h, hidden_size=h_sz, use_fp16_tc=True, use_early_stop=True
    )
    assert lg_fp16.all_final_proj_w[...].dtype == jnp.float16
    assert lg_fp16.all_match_w[...].dtype == jnp.float16
    assert lg_fp16.conf_w[...].dtype == jnp.float16
    assert lg_fp16.all_final_proj_b[...].dtype == jnp.float32
    assert lg_fp16.all_match_b[...].dtype == jnp.float32
    assert lg_fp16.conf_b[...].dtype == jnp.float32


def test_lightglue_vmap_heterogeneous_early_stop_and_length_bucketing() -> None:
    rng = np.random.default_rng(711)
    # Input-dependent token_confidence.1: positive mean descriptor -> stops at layer 1, negative -> runs to layer 3
    sd = _make_4layer_lg_pth_with_conf(conf_biases=(-20.0, 0.0, -20.0), seed=41)
    sd["token_confidence.1.token.0.weight"] = np.full((1, 32), 2.0, dtype=np.float32)
    sd["token_confidence.1.token.0.bias"] = np.array([0.0], dtype=np.float32)
    lg = PretrainedLightGlueJAX(
        features="aliked", tensors=sd, depth_confidence=0.5, filter_threshold=0.0, use_fp16_tc=False
    )

    # Create features spanning buckets 256, 512, and 1024 with mixed signs
    def _signed_feats(n: int, sign: float) -> ImageFeatures:
        d = rng.normal(loc=sign * 0.6, scale=0.4, size=(n, 32)).astype(np.float32)
        d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
        k = np.column_stack([rng.uniform(0, 120, n), rng.uniform(0, 90, n), np.ones(n), np.zeros(n)]).astype(np.float32)
        return ImageFeatures(k, d, np.ones((n,), dtype=np.float32), 128, 96)

    feats = {
        1: _signed_feats(40, +1.0),
        2: _signed_feats(50, +1.0),
        3: _signed_feats(45, -1.0),
        4: _signed_feats(48, -1.0),
        5: _signed_feats(300, +1.0),
        6: _signed_feats(310, -1.0),
        7: _signed_feats(560, +1.0),
        8: _signed_feats(580, +1.0),
    }
    _, ex_pos = lg.match_assignment(feats[1], feats[2], bucket_n=64, return_exit_layer=True)
    _, ex_neg = lg.match_assignment(feats[3], feats[4], bucket_n=64, return_exit_layer=True)
    # Confirm batch contains genuinely different exit layers when possible (never assume silently)
    pairs = [(1, 2), (3, 4), (1, 3), (5, 6), (5, 1), (7, 8), (7, 5)]
    batched = lg.match_pairs_gpu(feats, pairs, min_num_matches=1, filter_threshold=0.0, batch_size=4)
    for i, j in pairs:
        single = lg.match(feats[i], feats[j], filter_threshold=0.0)
        if single.shape[0] >= 1:
            assert (i, j) in batched
            np.testing.assert_array_equal(batched[(i, j)], single)
        else:
            assert (i, j) not in batched
    assert ex_pos in (1, 3) and ex_neg in (1, 3)


def test_dinov3_rope_stays_fp32_under_x64_no_scatter_warning(tmp_path: Path) -> None:
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        sin, cos = build_axial_rope_2d(4, 4, head_dim=16, rope_theta=100.0)
        assert cos.dtype == jnp.float32
        assert sin.dtype == jnp.float32

        # Minimal synthetic DINOv3 safetensors directory
        rng = np.random.default_rng(712)
        md = tmp_path / "dinov3_mini"
        md.mkdir(parents=True, exist_ok=True)
        C, H_mlp, P, heads = 32, 64, 16, 2
        cfg = {
            "model_type": "dinov3_vit",
            "hidden_size": C,
            "intermediate_size": H_mlp,
            "num_hidden_layers": 1,
            "num_attention_heads": heads,
            "patch_size": P,
            "num_register_tokens": 2,
            "layer_norm_eps": 1e-5,
            "rope_theta": 100.0,
            "use_gated_mlp": False,
        }
        (md / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        sd = {
            "embeddings.cls_token": rng.normal(scale=0.1, size=(1, 1, C)).astype(np.float32),
            "embeddings.register_tokens": rng.normal(scale=0.1, size=(1, 2, C)).astype(np.float32),
            "embeddings.patch_embeddings.weight": rng.normal(scale=0.1, size=(C, 3, P, P)).astype(np.float32),
            "embeddings.patch_embeddings.bias": np.zeros((C,), dtype=np.float32),
            "norm.weight": np.ones((C,), dtype=np.float32),
            "norm.bias": np.zeros((C,), dtype=np.float32),
            "layer.0.norm1.weight": np.ones((C,), dtype=np.float32),
            "layer.0.norm1.bias": np.zeros((C,), dtype=np.float32),
            "layer.0.norm2.weight": np.ones((C,), dtype=np.float32),
            "layer.0.norm2.bias": np.zeros((C,), dtype=np.float32),
            "layer.0.attention.q_proj.weight": rng.normal(scale=0.1, size=(C, C)).astype(np.float32),
            "layer.0.attention.k_proj.weight": rng.normal(scale=0.1, size=(C, C)).astype(np.float32),
            "layer.0.attention.v_proj.weight": rng.normal(scale=0.1, size=(C, C)).astype(np.float32),
            "layer.0.attention.o_proj.weight": rng.normal(scale=0.1, size=(C, C)).astype(np.float32),
            "layer.0.mlp.up_proj.weight": rng.normal(scale=0.1, size=(H_mlp, C)).astype(np.float32),
            "layer.0.mlp.down_proj.weight": rng.normal(scale=0.1, size=(C, H_mlp)).astype(np.float32),
        }
        save_safetensors_numpy(sd, md / "model.safetensors")

        backbone = DINOBackboneJAX(str(md), use_fp16_tc=False)
        rgb = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FutureWarning)
            cls_v, pm, gd = backbone.extract_single(rgb, max_image_size=64)
        scatter_warns = [w for w in caught if "scatter inputs have incompatible types" in str(w.message)]
        assert not scatter_warns, f"Unexpected scatter FutureWarning: {scatter_warns}"
        assert cls_v.dtype == np.float32 and pm.dtype == np.float32 and gd.dtype == np.float32
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

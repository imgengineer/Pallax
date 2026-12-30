"""Offline unit tests for pure-JAX DINOv2/DINOv3 backbone, retrieval, and hybrid extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import Camera
from pallax.cli import main as cli_main
from pallax.config import DINOConfig, MatchConfig, PipelineConfig
from pallax.io.database import ColmapDatabase
from pallax.nn.dino import (
    DINOBackboneJAX,
    DINOFeatureExtractorJAX,
    DINORetrieverJAX,
    _sample_patch_map_bilinear_np,
    extract_dino_features_collection,
    load_safetensors_numpy,
    preprocess_rgb_for_dino,
    project_descriptors_pca,
    save_safetensors_numpy,
)
from pallax.nn.ops import apply_rope_split, build_axial_rope_2d
from pallax.features import ImageFeatures
from pallax.features.matching import generate_image_pairs, match_descriptors, retrieve_pairs_from_global_descriptors
from benchmarks.benchmark_synthetic_e2e import generate_dataset
from pallax.pipeline import run_colmap_pipeline


def _make_synthetic_dinov3_dir(
    root: Path,
    *,
    patch_size: int = 16,
    hidden_size: int = 48,
    num_heads: int = 4,
    num_layers: int = 2,
    num_register_tokens: int = 4,
    use_gated_mlp: bool = False,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    mid = hidden_size * 4 if not use_gated_mlp else hidden_size * 2
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "dinov3_vit",
        "architectures": ["DINOv3ViTModel"],
        "patch_size": patch_size,
        "hidden_size": hidden_size,
        "intermediate_size": mid,
        "num_attention_heads": num_heads,
        "num_hidden_layers": num_layers,
        "num_register_tokens": num_register_tokens,
        "layer_norm_eps": 1e-5,
        "rope_theta": 100.0,
        "use_gated_mlp": use_gated_mlp,
        "key_bias": False,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    sd: Dict[str, np.ndarray] = {
        "embeddings.cls_token": rng.normal(0, 0.02, (1, 1, hidden_size)).astype(np.float32),
        "embeddings.mask_token": rng.normal(0, 0.02, (1, 1, hidden_size)).astype(np.float32),
        "embeddings.patch_embeddings.weight": rng.normal(
            0, 0.02, (hidden_size, 3, patch_size, patch_size)
        ).astype(np.float32),
        "embeddings.patch_embeddings.bias": rng.normal(0, 0.01, (hidden_size,)).astype(np.float32),
        "norm.weight": np.ones((hidden_size,), dtype=np.float32),
        "norm.bias": np.zeros((hidden_size,), dtype=np.float32),
    }
    if num_register_tokens > 0:
        sd["embeddings.register_tokens"] = rng.normal(
            0, 0.02, (1, num_register_tokens, hidden_size)
        ).astype(np.float32)

    for i in range(num_layers):
        p = f"layer.{i}"
        sd[f"{p}.norm1.weight"] = np.ones((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm1.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm2.weight"] = np.ones((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm2.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        for qkvo in ("q_proj", "k_proj", "v_proj", "o_proj"):
            sd[f"{p}.attention.{qkvo}.weight"] = rng.normal(
                0, 0.05, (hidden_size, hidden_size)
            ).astype(np.float32)
            # Omit k_proj.bias to match real DINOv3 weights
            if qkvo != "k_proj":
                sd[f"{p}.attention.{qkvo}.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{p}.layer_scale1.lambda1"] = np.full((hidden_size,), 0.5, dtype=np.float32)
        sd[f"{p}.layer_scale2.lambda1"] = np.full((hidden_size,), 0.5, dtype=np.float32)
        sd[f"{p}.mlp.up_proj.weight"] = rng.normal(0, 0.05, (mid, hidden_size)).astype(np.float32)
        sd[f"{p}.mlp.up_proj.bias"] = np.zeros((mid,), dtype=np.float32)
        if use_gated_mlp:
            sd[f"{p}.mlp.gate_proj.weight"] = rng.normal(0, 0.05, (mid, hidden_size)).astype(np.float32)
            sd[f"{p}.mlp.gate_proj.bias"] = np.zeros((mid,), dtype=np.float32)
        sd[f"{p}.mlp.down_proj.weight"] = rng.normal(0, 0.05, (hidden_size, mid)).astype(np.float32)
        sd[f"{p}.mlp.down_proj.bias"] = np.zeros((hidden_size,), dtype=np.float32)

    save_safetensors_numpy(sd, root / "model.safetensors")
    return root


def _make_synthetic_dinov2_dir(
    root: Path,
    *,
    patch_size: int = 14,
    hidden_size: int = 48,
    num_heads: int = 4,
    num_layers: int = 2,
    num_register_tokens: int = 4,
    base_grid: int = 4,
    use_swiglu_ffn: bool = False,
    seed: int = 1,
) -> Path:
    rng = np.random.default_rng(seed)
    mid = hidden_size * 4 if not use_swiglu_ffn else hidden_size * 2
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "dinov2_with_registers" if num_register_tokens > 0 else "dinov2",
        "architectures": ["Dinov2WithRegistersModel" if num_register_tokens > 0 else "Dinov2Model"],
        "patch_size": patch_size,
        "hidden_size": hidden_size,
        "num_attention_heads": num_heads,
        "num_hidden_layers": num_layers,
        "num_register_tokens": num_register_tokens,
        "layer_norm_eps": 1e-6,
        "use_swiglu_ffn": use_swiglu_ffn,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    sd: Dict[str, np.ndarray] = {
        "embeddings.cls_token": rng.normal(0, 0.02, (1, 1, hidden_size)).astype(np.float32),
        "embeddings.mask_token": rng.normal(0, 0.02, (1, hidden_size)).astype(np.float32),
        "embeddings.position_embeddings": rng.normal(
            0, 0.02, (1, 1 + base_grid * base_grid, hidden_size)
        ).astype(np.float32),
        "embeddings.patch_embeddings.projection.weight": rng.normal(
            0, 0.02, (hidden_size, 3, patch_size, patch_size)
        ).astype(np.float32),
        "embeddings.patch_embeddings.projection.bias": rng.normal(0, 0.01, (hidden_size,)).astype(np.float32),
        "layernorm.weight": np.ones((hidden_size,), dtype=np.float32),
        "layernorm.bias": np.zeros((hidden_size,), dtype=np.float32),
    }
    if num_register_tokens > 0:
        sd["embeddings.register_tokens"] = rng.normal(
            0, 0.02, (1, num_register_tokens, hidden_size)
        ).astype(np.float32)

    for i in range(num_layers):
        p = f"encoder.layer.{i}"
        sd[f"{p}.norm1.weight"] = np.ones((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm1.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm2.weight"] = np.ones((hidden_size,), dtype=np.float32)
        sd[f"{p}.norm2.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        for qkv in ("query", "key", "value"):
            sd[f"{p}.attention.attention.{qkv}.weight"] = rng.normal(
                0, 0.05, (hidden_size, hidden_size)
            ).astype(np.float32)
            sd[f"{p}.attention.attention.{qkv}.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{p}.attention.output.dense.weight"] = rng.normal(
            0, 0.05, (hidden_size, hidden_size)
        ).astype(np.float32)
        sd[f"{p}.attention.output.dense.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{p}.layer_scale1.lambda1"] = np.full((hidden_size,), 0.5, dtype=np.float32)
        sd[f"{p}.layer_scale2.lambda1"] = np.full((hidden_size,), 0.5, dtype=np.float32)
        if use_swiglu_ffn:
            sd[f"{p}.mlp.weights_in.weight"] = rng.normal(0, 0.05, (2 * mid, hidden_size)).astype(np.float32)
            sd[f"{p}.mlp.weights_in.bias"] = np.zeros((2 * mid,), dtype=np.float32)
            sd[f"{p}.mlp.weights_out.weight"] = rng.normal(0, 0.05, (hidden_size, mid)).astype(np.float32)
            sd[f"{p}.mlp.weights_out.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        else:
            sd[f"{p}.mlp.fc1.weight"] = rng.normal(0, 0.05, (mid, hidden_size)).astype(np.float32)
            sd[f"{p}.mlp.fc1.bias"] = np.zeros((mid,), dtype=np.float32)
            sd[f"{p}.mlp.fc2.weight"] = rng.normal(0, 0.05, (hidden_size, mid)).astype(np.float32)
            sd[f"{p}.mlp.fc2.bias"] = np.zeros((hidden_size,), dtype=np.float32)

    save_safetensors_numpy(sd, root / "model.safetensors")
    return root


def _textured_rgb(seed: int, h: int = 160, w: int = 224) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for _ in range(45):
        cx, cy = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
        rad = int(rng.integers(4, 16))
        color = tuple(int(c) for c in rng.integers(10, 245, size=3))
        cv2.circle(img, (cx, cy), rad, color, -1, lineType=cv2.LINE_AA)
    return img


def test_safetensors_roundtrip_f32_f16_bf16(tmp_path: Path):
    rng = np.random.default_rng(42)
    f32 = rng.standard_normal((7, 13)).astype(np.float32)
    f16_src = rng.standard_normal((5, 9)).astype(np.float32)
    bf16_src = rng.standard_normal((3, 11)).astype(np.float32)
    i32 = np.array([1, -2, 300], dtype=np.int32)

    path = save_safetensors_numpy(
        {"a_f32": f32, "b_f16": f16_src, "c_bf16": bf16_src, "d_i32": i32},
        tmp_path / "test.safetensors",
        dtypes={"b_f16": "F16", "c_bf16": "BF16"},
    )
    loaded = load_safetensors_numpy(path)
    assert np.array_equal(loaded["a_f32"], f32)
    assert loaded["b_f16"].dtype == np.float32
    np.testing.assert_allclose(loaded["b_f16"], f16_src.astype(np.float16).astype(np.float32), atol=1e-6)
    expected_bf16 = ((bf16_src.view(np.uint32) >> 16) << 16).view(np.float32)
    assert loaded["c_bf16"].dtype == np.float32
    np.testing.assert_array_equal(loaded["c_bf16"], expected_bf16)
    assert np.array_equal(loaded["d_i32"], i32)


def test_dinov3_backbone_forward_and_rope_properties(tmp_path: Path):
    # Verify 2D RoPE preserves L2 norm exactly
    sin, cos = build_axial_rope_2d(4, 6, head_dim=12, rope_theta=100.0)
    assert cos.shape == (24, 12) and sin.shape == (24, 12)
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((2, 4, 24, 12)).astype(np.float32))
    x_rot = apply_rope_split(x, sin[None, None], cos[None, None])
    np.testing.assert_allclose(
        np.asarray(jnp.linalg.norm(x_rot, axis=-1)),
        np.asarray(jnp.linalg.norm(x, axis=-1)),
        atol=1e-5,
    )

    for use_gated in (False, True):
        model_dir = _make_synthetic_dinov3_dir(
            tmp_path / f"dinov3_gated_{use_gated}",
            patch_size=16,
            hidden_size=48,
            num_heads=4,
            num_layers=2,
            num_register_tokens=4,
            use_gated_mlp=use_gated,
        )
        bb = DINOBackboneJAX(str(model_dir), use_fp16_tc=False)
        assert bb.family == "dinov3"
        assert bb.patch_size == 16
        rgb = _textured_rgb(11, h=128, w=192)
        pre = preprocess_rgb_for_dino(rgb, max_image_size=160, patch_size=16)
        assert pre.shape[0] % 16 == 0 and pre.shape[1] % 16 == 0 and max(pre.shape[:2]) <= 160
        cls_t, pm, gdesc = bb.extract_single(rgb, max_image_size=160)
        assert cls_t.shape == (48,)
        assert pm.shape == (pre.shape[0] // 16, pre.shape[1] // 16, 48)
        assert gdesc.shape == (96,)
        assert abs(float(np.linalg.norm(gdesc)) - 1.0) < 1e-5
        assert np.all(np.isfinite(pm))

        # Batch grouping across mixed aspect ratios
        rgb2 = _textured_rgb(12, h=192, w=128)
        out = bb.extract_backbone_batch([rgb, rgb2, rgb], max_image_size=160, batch_size=2)
        assert len(out) == 3
        np.testing.assert_allclose(out[0][2], gdesc, atol=1e-5)
        assert out[1][1].shape[0] > out[1][1].shape[1]


def test_dinov2_backbone_forward_and_pos_interp(tmp_path: Path):
    for n_reg, swiglu in ((4, False), (0, False), (4, True)):
        model_dir = _make_synthetic_dinov2_dir(
            tmp_path / f"dinov2_reg{n_reg}_sw{swiglu}",
            patch_size=14,
            hidden_size=48,
            num_heads=4,
            num_layers=2,
            num_register_tokens=n_reg,
            base_grid=4,
            use_swiglu_ffn=swiglu,
        )
        bb = DINOBackboneJAX(str(model_dir), use_fp16_tc=False)
        assert bb.family == "dinov2"
        assert bb.patch_size == 14
        rgb = _textured_rgb(20, h=112, w=168)
        cls_t, pm, gdesc = bb.extract_single(rgb, max_image_size=140)
        # 112x168 scaled to max 140 -> 98x140 (7x10 patches, non-square interpolation from 4x4!)
        assert cls_t.shape == (48,)
        assert pm.shape == (7, 10, 48)
        assert gdesc.shape == (96,)
        assert abs(float(np.linalg.norm(gdesc)) - 1.0) < 1e-5
        assert np.all(np.isfinite(pm))


def test_dino_hybrid_and_dino_only_and_dense_grid_modes(tmp_path: Path):
    # Exact half-patch center alignment check for bilinear sampling
    pm_grid = np.zeros((4, 4, 3), dtype=np.float32)
    pm_grid[1, 2] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Center of patch (y=1, x=2) for orig 64x64 is (x=(2+0.5)*16=40, y=(1+0.5)*16=24)
    sampled = _sample_patch_map_bilinear_np(pm_grid, np.array([[40.0, 24.0]], dtype=np.float32), 64.0, 64.0)
    np.testing.assert_allclose(sampled[0], [1.0, 0.0, 0.0], atol=1e-5)

    model_dir = _make_synthetic_dinov3_dir(tmp_path / "dinov3_modes", hidden_size=48, num_heads=4)
    bb = DINOBackboneJAX(str(model_dir), use_fp16_tc=False)

    rgb1 = _textured_rgb(31, h=128, w=160)
    rgb2 = _textured_rgb(32, h=128, w=160)
    rng = np.random.default_rng(33)
    # Place two keypoints very close together to test spatial NMS in dino_only mode
    kpts1 = np.array(
        [
            [40.0, 40.0, 2.0, 0.0],
            [42.0, 41.0, 2.0, 0.0],
            [110.0, 80.0, 2.5, 0.2],
            [80.0, 30.0, 1.8, -0.1],
        ],
        dtype=np.float32,
    )
    d1 = rng.standard_normal((4, 128)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    resps1 = np.array([10.0, 5.0, 8.0, 6.0], dtype=np.float32)
    base_f = {
        1: ImageFeatures(keypoints=kpts1, descriptors=d1, responses=resps1, width=160, height=128),
        2: ImageFeatures(keypoints=kpts1.copy(), descriptors=d1.copy(), responses=resps1.copy(), width=160, height=128),
    }

    # Hybrid mode: 128 + 48 = 176-D unit L2 descriptors
    hyb_cfg = DINOConfig(enabled=True, model_name=str(model_dir), mode="hybrid", dino_weight=0.5, max_image_size=160)
    hyb_feats, gdescs = extract_dino_features_collection(
        {1: rgb1, 2: rgb2}, {1: (160, 128), 2: (160, 128)}, base_features=base_f, config=hyb_cfg, backbone=bb
    )
    assert hyb_feats[1].descriptors.shape == (4, 176)
    np.testing.assert_allclose(np.linalg.norm(hyb_feats[1].descriptors, axis=-1), 1.0, atol=1e-5)
    assert gdescs[1].shape == (96,)

    # dino_only mode with NMS radius 8px should suppress [42, 41] in favor of [40, 40]
    only_cfg = DINOConfig(
        enabled=True,
        model_name=str(model_dir),
        mode="dino_only",
        max_image_size=160,
        dino_only_nms_radius_px=8.0,
    )
    only_feats, _ = extract_dino_features_collection(
        {1: rgb1, 2: rgb2}, {1: (160, 128), 2: (160, 128)}, base_features=base_f, config=only_cfg, backbone=bb
    )
    assert only_feats[1].keypoints.shape[0] == 3
    assert only_feats[1].descriptors.shape == (3, 48)
    np.testing.assert_allclose(np.linalg.norm(only_feats[1].descriptors, axis=-1), 1.0, atol=1e-5)

    # dense_grid mode without any base detector
    grid_cfg = DINOConfig(
        enabled=True, model_name=str(model_dir), mode="dense_grid", max_image_size=160, dense_grid_max_keypoints=32
    )
    grid_feats, _ = extract_dino_features_collection(
        {1: rgb1, 2: rgb2}, {1: (160, 128), 2: (160, 128)}, config=grid_cfg, backbone=bb
    )
    assert 1 <= grid_feats[1].keypoints.shape[0] <= 32
    assert grid_feats[1].descriptors.shape[1] == 48
    np.testing.assert_allclose(np.linalg.norm(grid_feats[1].descriptors, axis=-1), 1.0, atol=1e-5)

    # PCA compact projection + DB round-trip + Matcher + LightGlue compatibility
    proj_feats = project_descriptors_pca(hyb_feats, pca_dim=32)
    assert proj_feats[1].descriptors.shape == (4, 32)
    np.testing.assert_allclose(np.linalg.norm(proj_feats[1].descriptors, axis=-1), 1.0, atol=1e-5)

    ext = DINOFeatureExtractorJAX(
        DINOConfig(enabled=True, model_name=str(model_dir), mode="hybrid", max_image_size=160, pca_dim=32),
        backbone=bb,
    )
    f_single, g_single = ext.extract_single(rgb1, base_f[1], orig_size=(160, 128))
    assert f_single.descriptors.shape == (4, 32)
    assert g_single.shape == (96,)

    db_path = tmp_path / "dino.db"
    with ColmapDatabase(db_path) as db:
        cid = db.add_camera(Camera.from_default(1, 160, 128))
        iid = db.add_image("a.png", cid)
        db.add_keypoints(iid, hyb_feats[1].keypoints)
        db.add_descriptors(iid, hyb_feats[1].descriptors)
        db.commit()
        read_d = db.read_descriptors(iid)
        assert read_d.shape == (4, 176)
        np.testing.assert_allclose(read_d, hyb_feats[1].descriptors, atol=1e-5)

    m_nn = match_descriptors(
        grid_feats[1].descriptors,
        grid_feats[1].descriptors,
        MatchConfig(max_ratio=0.95, max_distance=1.2),
    )
    assert m_nn.shape[0] >= 10


def test_dino_global_retrieval_and_pipeline_e2e(tmp_path: Path):
    model_dir = _make_synthetic_dinov3_dir(tmp_path / "dinov3_e2e", hidden_size=48, num_heads=4)
    gdescs = {
        1: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.99, 0.1, 0.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        4: np.array([0.0, 0.0, 0.99, 0.1], dtype=np.float32),
    }
    pairs1 = retrieve_pairs_from_global_descriptors(gdescs, num_neighbors=1)
    pairs2 = generate_image_pairs([1, 2, 3, 4], MatchConfig(mode="dino", vocab_tree_num_neighbors=1), global_descriptors=gdescs)
    assert pairs1 == [(1, 2), (3, 4)]
    assert pairs1 == pairs2

    retriever = DINORetrieverJAX(DINOConfig(enabled=True, model_name=str(model_dir), mode="retrieval", max_image_size=128, use_fp16_tc=False))
    rgb_a = _textured_rgb(51, h=128, w=128)
    rgb_b = _textured_rgb(52, h=128, w=128)
    gmap = retriever.compute_global_descriptors({1: rgb_a, 2: rgb_b})
    assert len(gmap) == 2
    q_res = retriever.retrieve_query(rgb_a, gmap, num_neighbors=1)
    assert q_res[0][0] == 1 and q_res[0][1] > 0.999

    # End-to-end pipeline with textured raycast 3D multi-view dataset (hybrid + retrieval)
    img_dir = tmp_path / "synth_imgs"
    generate_dataset(img_dir, num_views=5, W=320, H=240)

    base = PipelineConfig()
    for mode in ("retrieval", "hybrid"):
        pcfg = base.replace(
            run_dense=False,
            sift=base.sift.replace(num_octaves=3, max_num_features=512),
            dino=DINOConfig(
                enabled=True,
                model_name=str(model_dir),
                mode=mode,
                dino_weight=0.15,  # small weight since synthetic checkpoint is randomly initialized
                max_image_size=128,
                batch_size=2,
                use_fp16_tc=False,
            ),
            sfm=base.sfm.replace(shared_camera=True),
            match=base.match.replace(mode="dino", vocab_tree_num_neighbors=4),
        )
        res = run_colmap_pipeline(img_dir, tmp_path / f"ws_{mode}", config=pcfg, verbose=False)
        assert res.report["dino_mode"] == mode
        assert res.report["num_matched_pairs"] >= 3
        assert len(res.reconstruction.images) >= 3
        assert "dino_extraction" in res.timings_sec

    # Quick CLI wiring check for extract with hybrid SIFT + DINOv3
    cli_ws = tmp_path / "cli_dino_ws"
    rc = cli_main([
        "extract",
        "--images", str(img_dir),
        "--workspace", str(cli_ws),
        "--dino.enabled", "true",
        "--dino.mode", "hybrid",
        "--dino.model_name", str(model_dir),
        "--dino.max_image_size", "128",
        "--dino.use_fp16_tc", "false",
        "--sift.max_num_features", "512",
        "--sift.max_image_size", "320",
        "--sfm.shared_camera", "true",
    ])
    assert rc == 0
    with ColmapDatabase(cli_ws / "database.db") as db:
        st = db.stats()
        assert st["images"] == 5
        d0 = db.read_descriptors(1)
        assert d0.shape[0] > 0 and d0.shape[1] == 176

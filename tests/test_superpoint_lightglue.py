"""Offline tests for white-wall SIFT preset, COLMAP 4.2.1 DB parity & pure-JAX SuperPoint+LightGlue."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

from pallax.geometry.camera import Camera
from pallax.config import (
    MatchConfig,
    SiftConfig,
    SuperPointLightGlueConfig,
)
from pallax.io.database import ColmapDatabase, PosePrior, RigSensorRecord
from pallax.nn.dino import save_safetensors_numpy
from pallax.features.sift import ImageFeatures, _select_keypoints_spatial_grid, extract_sift_from_gray
from pallax.features.matching import match_descriptors
from pallax.nn import PretrainedLightGlueJAX, SuperPointJAX


def _make_synthetic_sp_lg_dir(
    root: Path,
    *,
    num_layers: int = 2,
    hidden_size: int = 32,
    num_heads: int = 2,
    seed: int = 12,
) -> Path:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    head_dim = hidden_size // num_heads
    cfg = {
        "model_type": "lightglue",
        "architectures": ["LightGlueForKeypointMatching"],
        "descriptor_dim": hidden_size,
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_heads,
        "num_hidden_layers": num_layers,
        "filter_threshold": 0.1,
        "keypoint_detector_config": {
            "model_type": "superpoint",
            "encoder_hidden_sizes": [8, 8, 16, 16],
            "decoder_hidden_size": 16,
            "descriptor_decoder_dim": hidden_size,
            "keypoint_decoder_dim": 65,
            "nms_radius": 4,
            "border_removal_distance": 4,
            "keypoint_threshold": 0.005,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    sd: Dict[str, np.ndarray] = {}
    # SuperPoint synthetic weights (matching ETH-CVG/lightglue_superpoint keys)
    ch_in = [1, 8, 8, 16]
    ch_out = [8, 8, 16, 16]
    for i in range(4):
        sd[f"keypoint_detector.encoder.conv_blocks.{i}.conv_a.weight"] = rng.normal(
            0, 0.1, (ch_out[i], ch_in[i], 3, 3)
        ).astype(np.float32)
        sd[f"keypoint_detector.encoder.conv_blocks.{i}.conv_a.bias"] = np.zeros((ch_out[i],), dtype=np.float32)
        sd[f"keypoint_detector.encoder.conv_blocks.{i}.conv_b.weight"] = rng.normal(
            0, 0.1, (ch_out[i], ch_out[i], 3, 3)
        ).astype(np.float32)
        sd[f"keypoint_detector.encoder.conv_blocks.{i}.conv_b.bias"] = np.zeros((ch_out[i],), dtype=np.float32)

    sd["keypoint_detector.keypoint_decoder.conv_score_a.weight"] = rng.normal(0, 0.1, (16, 16, 3, 3)).astype(np.float32)
    sd["keypoint_detector.keypoint_decoder.conv_score_a.bias"] = np.zeros((16,), dtype=np.float32)
    sd["keypoint_detector.keypoint_decoder.conv_score_b.weight"] = rng.normal(0, 0.1, (65, 16, 1, 1)).astype(np.float32)
    sd["keypoint_detector.keypoint_decoder.conv_score_b.bias"] = np.zeros((65,), dtype=np.float32)

    sd["keypoint_detector.descriptor_decoder.conv_descriptor_a.weight"] = rng.normal(0, 0.1, (16, 16, 3, 3)).astype(np.float32)
    sd["keypoint_detector.descriptor_decoder.conv_descriptor_a.bias"] = np.zeros((16,), dtype=np.float32)
    sd["keypoint_detector.descriptor_decoder.conv_descriptor_b.weight"] = rng.normal(0, 0.1, (hidden_size, 16, 1, 1)).astype(np.float32)
    sd["keypoint_detector.descriptor_decoder.conv_descriptor_b.bias"] = np.zeros((hidden_size,), dtype=np.float32)

    # LightGlue synthetic weights
    sd["positional_encoder.projector.weight"] = rng.normal(0, 0.5, (head_dim // 2, 2)).astype(np.float32)
    for i in range(num_layers):
        p = f"transformer_layers.{i}"
        for attr in ("self_attention", "cross_attention"):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sd[f"{p}.{attr}.{proj}.weight"] = rng.normal(0, 0.1, (hidden_size, hidden_size)).astype(np.float32)
                sd[f"{p}.{attr}.{proj}.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        for attr in ("self_mlp", "cross_mlp"):
            sd[f"{p}.{attr}.fc1.weight"] = rng.normal(0, 0.1, (hidden_size * 2, hidden_size * 2)).astype(np.float32)
            sd[f"{p}.{attr}.fc1.bias"] = np.zeros((hidden_size * 2,), dtype=np.float32)
            sd[f"{p}.{attr}.layer_norm.weight"] = np.ones((hidden_size * 2,), dtype=np.float32)
            sd[f"{p}.{attr}.layer_norm.bias"] = np.zeros((hidden_size * 2,), dtype=np.float32)
            sd[f"{p}.{attr}.fc2.weight"] = rng.normal(0, 0.1, (hidden_size, hidden_size * 2)).astype(np.float32)
            sd[f"{p}.{attr}.fc2.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        mp = f"match_assignment_layers.{i}"
        sd[f"{mp}.final_projection.weight"] = rng.normal(0, 0.1, (hidden_size, hidden_size)).astype(np.float32)
        sd[f"{mp}.final_projection.bias"] = np.zeros((hidden_size,), dtype=np.float32)
        sd[f"{mp}.matchability.weight"] = rng.normal(0, 0.1, (1, hidden_size)).astype(np.float32)
        sd[f"{mp}.matchability.bias"] = np.zeros((1,), dtype=np.float32)

    save_safetensors_numpy(sd, root / "model.safetensors")
    return root


def test_sift_white_wall_preset_and_spatial_grid():
    # Spatial grid quota must preserve keypoints in low-contrast right half when left half is saturated
    rng = np.random.default_rng(1)
    kpts_left = np.column_stack([rng.uniform(0, 100, 300), rng.uniform(0, 200, 300), np.ones(300), np.zeros(300)])
    scores_left = rng.uniform(1.0, 2.0, 300)
    kpts_right = np.column_stack([rng.uniform(220, 300, 20), rng.uniform(20, 180, 20), np.ones(20), np.zeros(20)])
    scores_right = rng.uniform(0.05, 0.10, 20)
    kpts = np.vstack([kpts_left, kpts_right]).astype(np.float32)
    scores = np.concatenate([scores_left, scores_right]).astype(np.float32)

    idx_grid = _select_keypoints_spatial_grid(kpts, scores, 320, 240, max_num_features=60, grid_cols=8, grid_rows=6)
    assert idx_grid.shape[0] == 60
    assert int(np.sum(kpts[idx_grid, 0] >= 220.0)) >= 5

    # White-wall preset (first_octave=-1, peak=0.0022, spatial_grid) matching accuracy check
    img1 = np.full((240, 320), 0.72, dtype=np.float32)
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    # High-contrast left corner + very faint non-periodic plaster blobs on right side
    cv2.circle(img1, (60, 120), 18, 0.10, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img1, (20, 40), (90, 95), 0.15, 3)
    rng_tex = np.random.default_rng(77)
    for _ in range(90):
        cx = int(rng_tex.integers(145, 312))
        cy = int(rng_tex.integers(10, 230))
        rad = int(rng_tex.integers(3, 9))
        delta = float(rng_tex.choice([-0.035, 0.035]))
        cv2.circle(img1, (cx, cy), rad, float(0.72 + delta), -1, lineType=cv2.LINE_AA)
    img1 = np.clip(cv2.GaussianBlur(img1, (3, 3), 0.6), 0.0, 1.0)
    M = cv2.getRotationMatrix2D((160.0, 120.0), 10.0, 0.96)
    M[0, 2] += 6.0
    img2 = cv2.warpAffine(img1, M, (320, 240), borderMode=cv2.BORDER_REFLECT)

    cfg_ww = SiftConfig.white_wall_preset(max_image_size=320, max_num_features=1024)
    assert cfg_ww.first_octave == -1 and cfg_ww.keep_mode == "spatial_grid"
    f1 = extract_sift_from_gray(img1, cfg_ww)
    f2 = extract_sift_from_gray(img2, cfg_ww)
    assert f1.keypoints.shape[0] > 40
    assert int(np.sum(f1.keypoints[:, 0] > 140.0)) > 10

    m = match_descriptors(f1.descriptors, f2.descriptors, MatchConfig(max_ratio=0.80))
    assert m.shape[0] > 15
    p1h = np.hstack([f1.keypoints[m[:, 0], :2], np.ones((m.shape[0], 1))])
    p1_warped = (p1h @ M.T)
    err = np.linalg.norm(p1_warped - f2.keypoints[m[:, 1], :2], axis=-1)
    assert float(np.median(err)) < 0.8


def test_colmap42_database_schema_and_roundtrip(tmp_path: Path):
    db_path = tmp_path / "colmap42.db"
    with ColmapDatabase(db_path) as db:
        cols_rigs = db._table_columns("rigs")
        cols_rs = db._table_columns("rig_sensors")
        cols_desc = db._table_columns("descriptors")
        cols_pp = db._table_columns("pose_priors")
        assert "ref_sensor_type" in cols_rigs
        assert "sensor_from_rig" in cols_rs and "sensor_type" in cols_rs
        assert "type" in cols_desc
        assert "corr_data_id" in cols_pp and "corr_sensor_type" in cols_pp
        assert db._table_columns("frames") >= {"frame_id", "rig_id"}
        assert db._table_columns("frame_data") >= {"frame_id", "data_id", "sensor_id", "sensor_type"}

        c1 = db.add_camera(Camera.from_default(1, 320, 240, "PINHOLE"))
        c2 = db.add_camera(Camera.from_default(2, 320, 240, "PINHOLE"))
        i1 = db.add_image("im1.png", c1)
        db.add_pose_prior(PosePrior(i1, np.array([1.0, 2.0, 3.0]), coordinate_system=1))
        db.add_descriptors(i1, np.random.default_rng(0).standard_normal((5, 256)).astype(np.float32))
        db.add_rig(
            c1,
            [
                RigSensorRecord(c1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
                RigSensorRecord(c2, np.array([0.99, 0.0, 0.1, 0.0]) / np.linalg.norm([0.99, 0.0, 0.1, 0.0]), np.array([0.2, 0.0, 0.0])),
            ],
        )
        db.commit()
        assert i1 in db.read_pose_priors()
        rigs = db.read_rigs()
        assert len(rigs) == 1 and len(rigs[1].sensors) == 2
        np.testing.assert_allclose(rigs[1].sensors[1].tvec, [0.2, 0.0, 0.0], atol=1e-9)
        assert db.read_descriptors(i1).shape == (5, 256)


def test_superpoint_and_lightglue_synthetic_and_bucket_invariance(tmp_path: Path):
    model_dir = _make_synthetic_sp_lg_dir(tmp_path / "sp_lg_tiny", num_layers=2, hidden_size=32, num_heads=2)
    cfg = SuperPointLightGlueConfig(
        enabled=True,
        model_name=str(model_dir),
        max_image_size=160,
        max_num_keypoints=64,
        keypoint_threshold=0.005,
        nms_radius=4,
        border_removal_distance=4,
        filter_threshold=0.01,
        use_fp16_tc=False,
    )
    sp = SuperPointJAX(cfg, model_dir=model_dir)
    lg = PretrainedLightGlueJAX(cfg, model_dir=model_dir)

    rng = np.random.default_rng(5)
    img1 = np.clip(rng.uniform(0.0, 1.0, (128, 160)), 0.0, 1.0).astype(np.float32)
    img2 = np.roll(img1, shift=6, axis=1)
    f1 = sp.extract(img1)
    f2 = sp.extract(img2)
    assert f1.keypoints.shape[0] > 0 and f1.keypoints.shape[0] <= 64
    assert f1.descriptors.shape[1] == 32
    np.testing.assert_allclose(np.linalg.norm(f1.descriptors, axis=-1), 1.0, atol=1e-5)
    assert float(np.min(f1.keypoints[:, 0])) >= 4.0 and float(np.max(f1.keypoints[:, 0])) < 156.0

    # Verify bucket padding invariance (exact raw log-assignment match!)
    n_min = min(f1.keypoints.shape[0], f2.keypoints.shape[0], 12)
    s1 = ImageFeatures(f1.keypoints[:n_min], f1.descriptors[:n_min], f1.responses[:n_min], f1.width, f1.height)
    s2 = ImageFeatures(f2.keypoints[:n_min], f2.descriptors[:n_min], f2.responses[:n_min], f2.width, f2.height)
    la_exact = np.asarray(lg.match_assignment(s1, s2, bucket_n=n_min))
    la_pad = np.asarray(lg.match_assignment(s1, s2, bucket_n=32))
    np.testing.assert_allclose(la_pad[:n_min, :n_min], la_exact[:n_min, :n_min], atol=1e-4)
    np.testing.assert_allclose(la_pad[:n_min, 32], la_exact[:n_min, n_min], atol=1e-4)

    # Batch GPU matcher smoke check
    m = lg.match_pairs_gpu({1: f1, 2: f2}, [(1, 2)], min_num_matches=1, filter_threshold=0.0)
    assert isinstance(m, dict)

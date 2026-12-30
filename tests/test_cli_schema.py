"""Tests for the schema-driven JAX-first CLI and frozen ConfigBase JSON/override engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pallax.cli import (
    ALL_SUBCOMMANDS,
    apply_overrides,
    build_parser,
    format_config_schema,
    load_config,
    main as cli_main,
)
from pallax.cli.config_cli import parse_bool, parse_config_overrides
from pallax.config import BAConfig, GlobalSfMConfig, PipelineConfig, SfMConfig
from pallax.io.colmap import read_reconstruction
from benchmarks.benchmark_synthetic_e2e import generate_dataset


def test_help_version_info_and_subcommands(capsys):
    assert cli_main([]) == 0
    out_empty = capsys.readouterr().out
    assert "reconstruct" in out_empty
    assert "export-config" in out_empty

    for tok in ("help", "-h", "--help"):
        assert cli_main([tok]) == 0
        assert "reconstruct" in capsys.readouterr().out

    for tok in ("version", "-v", "--version"):
        assert cli_main([tok]) == 0
        assert "Pallax" in capsys.readouterr().out

    assert cli_main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert "jax_version" in info and "flax_version" in info and "devices" in info

    parser = build_parser()
    sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
    assert set(sub_actions[0].choices.keys()) == set(ALL_SUBCOMMANDS)


def test_parse_bool_and_schema_overrides_precedence(tmp_path: Path):
    for t in ("1", "true", "True", "yes", "on", True, 1):
        assert parse_bool(t) is True
    for f in ("0", "false", "False", "no", "off", False, 0):
        assert parse_bool(f) is False
    with pytest.raises(ValueError, match="Invalid boolean"):
        parse_bool("maybe")

    # Export preset JSON, then test precedence: CLI flags > -o > --config JSON > --preset > defaults
    cfg_path = tmp_path / "cfg.json"
    assert cli_main([
        "export-config",
        "--preset", "white_wall",
        "--output", str(cfg_path),
        "--sift.max_num_features", "2048",
    ]) == 0
    loaded_json = PipelineConfig.from_json(cfg_path)
    assert loaded_json.sift.max_num_features == 2048
    assert loaded_json.sift.keep_mode == "spatial_grid"
    assert loaded_json.dino.enabled is True

    # Apply layered overrides
    resolved = load_config(
        PipelineConfig,
        config_path=cfg_path,
        kv_overrides=["sift.max_num_features=1024", "sfm.global_ba.max_iterations=15"],
        extra_tokens=[
            "--sift.max_num_features", "512",
            "--no-run_dense",
            "--sfm.shared_camera",
            "--match.mode=sequential",
        ],
    )
    assert resolved.sift.max_num_features == 512  # CLI flag beats -o and JSON
    assert resolved.sfm.global_ba.max_iterations == 15  # -o applied
    assert resolved.run_dense is False  # --no-run_dense
    assert resolved.sfm.shared_camera is True  # bare boolean flag
    assert resolved.match.mode == "sequential"  # --k=v syntax

    # Unknown option raises clean ValueError
    with pytest.raises(ValueError, match="Unknown option"):
        apply_overrides(PipelineConfig(), ["sift.does_not_exist=1"])

    # Flat config + tuple coercion
    gcfg = load_config(
        GlobalSfMConfig,
        extra_tokens=["--gravity_world", "0,0,-1", "--random_seed", "19"],
    )
    assert gcfg.gravity_world == (0.0, 0.0, -1.0)
    assert gcfg.random_seed == 19

    # Schema helper lists nested fields
    schema_lines = format_config_schema(PipelineConfig)
    assert any("--sift.max_num_features" in ln for ln in schema_lines)
    assert any("--sfm.global_ba.max_iterations" in ln for ln in schema_lines)
    assert parse_config_overrides(["--no-run_dense"], ["sift.num_octaves=3"]) == [
        ("sift.num_octaves", "3"),
        ("run_dense", False),
    ]
    assert isinstance(BAConfig(), BAConfig) and isinstance(SfMConfig(), SfMConfig)


def test_reconstruct_cli_with_json_config_and_save_config(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    ws_dir = tmp_path / "ws"
    saved_cfg = tmp_path / "resolved.json"
    generate_dataset(img_dir, num_views=4, W=320, H=240)

    assert cli_main([
        "reconstruct",
        "--images", str(img_dir),
        "--workspace", str(ws_dir),
        "--no-dense",
        "--quiet",
        "--save-config", str(saved_cfg),
        "--sfm.shared_camera", "true",
        "--sift.max_num_features", "768",
        "--sift.max_image_size", "320",
    ]) == 0

    assert saved_cfg.exists()
    reloaded = PipelineConfig.from_json(saved_cfg)
    assert reloaded.run_dense is False
    assert reloaded.sift.max_num_features == 768
    rec = read_reconstruction(ws_dir / "sparse" / "0", binary=True)
    assert len(rec.images) >= 3 and len(rec.points3D) >= 20

> **Language / 语言**: [简体中文](../cli.md) | **English** · [Docs Home](index.md)

# Command-Line Interface (CLI)

`pallax` ships a concise **schema-driven JAX-first CLI** ([`pallax/cli/`](../../pallax/cli/)) with 15 subcommands driven directly by frozen [`ConfigBase`](../../pallax/config.py) dataclasses and JSON configs. Invoke it via `pallax` or `python3 -m pallax`.

> **Headless Engine Note**: `pallax` does not include a desktop GUI. Open generated `database.db`, `sparse/0`, and `*.ply` artifacts directly in official `colmap gui`, CloudCompare, MeshLab, or Blender.

---

## Global Entry Points

```bash
pallax help                # Equivalent to -h, --help, or no arguments (skips JAX/XLA init)
pallax version             # Equivalent to -v, --version (skips JAX/XLA init)
pallax info                # Prints JSON runtime capabilities (JAX, Flax, devices, Mosaic GPU, CuTe DSL, exec cache, cuDNN SDPA, Grain, OpenCV)
pallax <command> -h        # Subcommand-specific help
pallax --seed 42 <cmd> ... # Optional NumPy random seed
```

---

## Configuration Precedence & Override Syntax

Pipeline and BA commands share a single schema resolver ([`pallax/cli/config_cli.py`](../../pallax/cli/config_cli.py)) with strict precedence from highest to lowest:

```text
CLI --section.field flags  >  -o/--override KEY=VAL  >  --config config.json  >  --preset <name>  >  defaults
```

### 1. Named Presets (`--preset`)

- `white_wall`: White-wall boosted SIFT + DINOv3 global retrieval
- `aliked_lg`: Pretrained `ALIKED-N16ROT` + `LightGlue`
- `sift_lg`: White-wall boosted SIFT + `SIFT-LightGlue`
- `splg_dino`: Low-threshold `SuperPoint` + `LightGlue` + DINOv3 retrieval
- `romav2_dino`: Dense `RoMa v2` + zero-cost DINOv3 ViT-L retrieval (`reconstruct`, `batch`, `serve`, and `export-config`)

### 2. JSON Configs (`--config` / `export-config`)

```bash
# Export resolved PipelineConfig to readable JSON
pallax export-config --preset aliked_lg --output config.json --sift.max_num_features 4096

# Run from JSON config with targeted CLI overrides
pallax reconstruct --images imgs --workspace ws --config config.json -o mvs.max_image_size=640
```

### 3. Dotted Overrides & Booleans

Supports `-o KEY=VAL`, `--section.field VAL`, `--section.field=VAL`, bare boolean switches, and `--no-` negation:

```bash
# Equivalent ways to set a boolean field
-o sfm.shared_camera=true
--sfm.shared_camera true
--sfm.shared_camera

# Explicit disable
--no-run_dense
--sfm.shared_camera 0

# Nested fields & comma-separated tuples
-o sfm.global_ba.max_iterations=25
--fusion.bounding_box -10,-10,-5,10,10,5
```

Booleans accept `1`/`0`, `true`/`false`, `yes`/`no`, `on`/`off` (case-insensitive). Unknown keys raise an immediate error instead of silently being ignored.

---

## All 15 Subcommands

| Subcommand | Description |
| --- | --- |
| `reconstruct` | End-to-end 3D reconstruction (extraction → matching → verification → sparse SfM → optional dense MVS & meshing; supports `--worker SOCK` zero-JAX client) |
| `batch` | Reconstruct multiple scenes inside one warmed GPU process (`--manifest jobs.json` or `--scenes-dir DIR --output-dir DIR`) |
| `serve` | Resident warm-GPU worker server over Unix socket (`--socket PATH`) or `--stdio` JSONL (supports multi-GPU `--gpus 0,1` pool and `--ping` / `--shutdown`) |
| `extract` | Feature extraction into workspace `database.db` (supports `--worker SOCK`) |
| `match` | Feature matching and two-view geometric verification (supports `--worker SOCK`) |
| `sfm` | Sparse Structure-from-Motion (`incremental` / `global` / `hierarchical`, supports `--worker SOCK`) |
| `ba` | Standalone GPU Bundle Adjustment (`ceres` / `caspar`) on a sparse model |
| `dense` | Undistortion, PatchMatch MVS, stereo fusion, and optional meshing (supports `--worker SOCK`) |
| `mesh` | Screened Poisson or Delaunay surface meshing from a PLY point cloud |
| `model` | Sparse model utilities (`analyze`, `convert`, `compare`, `merge`, `orient`, `filter`, `color`, `synthetic`) |
| `export-config` | Export resolved `PipelineConfig` as JSON (skips JAX/XLA init) |
| `export-aot` | Precompile and export a `.jaxaot` StableHLO kernel bundle |
| `info` | Print JSON hardware, kernel backend, and executable disk-cache capabilities |
| `version` | Print `Pallax` version string |
| `help` | Show top-level CLI help |

---

## Subcommand Examples

### `reconstruct`

```bash
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --mapper global \                  # incremental | global | hierarchical
  --mesher both \                    # poisson | delaunay | both | tsdf | none
  --dense \                          # --dense or --no-dense
  --preset aliked_lg \               # optional named preset
  --masks /path/to/masks \           # optional mask directory
  --single-camera-per-folder \       # share intrinsics per subfolder
  --aot-cache ~/.cache/pallax_aot \  # optional .jaxaot bundle dir
  --worker /tmp/pallax.sock \        # optional: zero-JAX dispatch to resident pallax serve (~0.9–1.0s E2E)
  --save-config ws/config.json \     # save resolved JSON config
  -o sfm.shared_camera=true
```

> Notable advanced overrides: `-o mvs.pyramid_levels=3` (coarse-to-fine multi-scale MVS), `-o sfm.global_ba.linear_solver=sparse_direct` (cuDSS / SciPy sparse-direct Schur solver), `-o sfm.global_ba.pcg_preconditioner=two_level` (two-level SE(3) cluster preconditioner), `-o loader.decoder=nvimgcodec` (hardware GPU JPEG decode with automatic OpenCV fallback).

### Multi-Scene Batch & Resident Worker: `batch` / `serve`

```bash
# 1. Reconstruct a directory of scenes (or JSON manifest) in one warmed GPU process (~0.85s/scene steady)
pallax batch \
  --scenes-dir /data/scenes \
  --output-dir /data/outputs \
  --mapper global --mesher poisson --dense \
  --continue-on-error --report /data/outputs/batch_report.json

# Or supply an explicit JSON manifest with per-scene overrides
pallax batch --manifest jobs.json --report batch_report.json

# 2. Launch a resident warm-GPU worker (or multi-GPU pool via --gpus 0,1; also supports --stdio JSONL)
pallax serve \
  --socket /tmp/pallax.sock \
  --gpus 0,1 \
  --warmup-images /data/sample_scene/images \
  --mapper global --mesher both --dense &

# 3. Dispatch fresh shell invocations with zero JAX import (multi-GPU pool auto-balances concurrent requests & batch shards)
pallax serve --socket /tmp/pallax.sock --ping
pallax reconstruct --worker /tmp/pallax.sock --images /data/scene1/images --workspace /data/ws1
pallax serve --socket /tmp/pallax.sock --shutdown
```

### Modular Stages: `extract` / `match` / `sfm` / `dense`

```bash
pallax extract --images imgs --workspace ws --masks masks --single-camera-per-folder --sift.max_num_features 8192
pallax match   --images imgs --workspace ws --match.mode vocab_tree --match.guided_matching 1
pallax sfm     --images imgs --workspace ws --mapper global
pallax dense   --images imgs --workspace ws --mesher tsdf --masks masks --mvs.max_image_size 2400
```

### `ba` (Standalone Bundle Adjustment)

Accepts a `BAConfig` JSON file or direct dotted overrides:

```bash
pallax ba \
  --input ws/sparse/0 \
  --output ws/sparse_ba \
  --backend caspar \
  --max_iterations 50 \
  --refine_principal_point 0
# Pass --text to write COLMAP TXT instead of BIN
```

### `mesh` (Standalone Surface Meshing)

```bash
# Screened Poisson (requires input PLY with vertex normals nx, ny, nz)
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-poisson.ply \
  --method poisson --resolution 128 --screening-weight 4.0 --trim 5.0

# Visibility-guided Delaunay (pass --sparse to read camera centers)
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-delaunay.ply \
  --method delaunay --sparse ws/dense/sparse
```

### `model` (8 Sparse Model Utilities)

```bash
# 1. Model statistics JSON
pallax model analyze --input ws/sparse/0

# 2. Format conversion (BIN / TXT / PLY / NVM / BUNDLER / VRML / CAM)
pallax model convert --input ws/sparse/0 --output ws/sparse_txt --format TXT

# 3. Sim(3) pose & point comparison JSON
pallax model compare --input ws/sparse/0 --ref ref_sparse/0

# 4. Sim(3) RANSAC merge of overlapping sub-models
pallax model merge --input ws/sparse/0 --ref ws/sparse/1 --output ws/sparse_merged

# 5. Gravity and horizontal axis orientation alignment
pallax model orient --input ws/sparse/0 --output ws/sparse_aligned

# 6. Outlier point filtering
pallax model filter --input ws/sparse/0 --output ws/sparse_clean \
  --min-track-len 3 --max-reproj-error 2.0 --min-tri-angle 2.0

# 7. Re-extract RGB point colors from images
pallax model color --input ws/sparse/0 --images imgs --output ws/sparse_colored

# 8. Generate a synthetic ground-truth dataset
pallax model synthetic --output /tmp/synth_scene \
  --num-images 10 --num-points 250 --width 640 --height 480 \
  --camera-model SIMPLE_RADIAL --seed 42
```

### `export-aot`

```bash
pallax export-aot --output ~/.cache/pallax_aot \
  --height 900 --width 1200 --desc-bucket 4096 --pair-bucket 64 --pts-bucket 2048
```

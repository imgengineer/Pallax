# Changelog

All notable changes to **Pallax** are documented in this file.

## [Unreleased]

### Performance & GPU Kernels (Tesla T4 / `sm_75+`)

- **Fused Mosaic GPU `Lane` + Inline PTX PatchMatch MVS Kernel** (`pallax.kernels.mosaic.mosaic_mvs_eval_cost_pair`):
  - Replaces multi-stage XLA `fori_loop`/`scan` PatchMatch cost evaluation with a single `LoweringSemantics.Lane` + `inline_mgpu` kernel fusing all `S` source views, SMEM-staged FP16 bilateral weights, texture-cached `ld.global.nc` bilinear sampling, 1-step Newton-Raphson FP32 reciprocals (`ptx_rcp_nr1`), optional Stage-2 geometric consistency, and register-only Top-K reduction.
  - Sequential-hypothesis scheduling keeps register pressure compact for high SM occupancy while reusing SMEM weights across both hypotheses; cuts Tesla T4 PatchMatch MVS by **6.0×** (`4.86 s → 0.81 s`) and MVS cold compile by **52%** (`39.34 s → 18.91 s`).
- **Compilation Controls & Pinned-Host Runtime** (`pallax.kernels.compilation`, `pallax.kernels.runtime`):
  - Added `pallax_jit` (GPU `NO_AUTOTUNING` on non-cuBLAS hot paths + `paused_gc` cold tracing + automatic nested `jit`/`vmap`/`grad` option stripping), `compile_mosaic_kernels_parallel`, and `pinned_host_sharding` / `put_pinned_host`.
  - Fixed JAX 0.12+ reverse-mode AD fallback in `_is_ad_tracing` to detect both `JVPTracer` and `LinearizeTracer` across all Mosaic GPU kernels.
- **Zero-Copy Chaining & Pipeline I/O Optimizations**:
  - Reuses Stage-1 decoded RGB images in Stage-5 `undistort_reconstruction(..., cached_rgbs=...)` (cutting undistortion `0.307 s → 0.072 s`, **4.3× faster**).
  - Chains GPU-resident MVS estimates directly into `fuse_dense_views`, uses a 256-entry Jet LUT for depth previews, overlaps `write_dense_maps` + `fused.ply` export with GPU Poisson meshing, vectorizes COLMAP text/binary `points3D`/`images` writers, and stages atomic SQLite rebuilds with `synchronous=OFF; journal_mode=MEMORY`.
  - Verified on Tesla T4 Sceaux Castle (11 images): Cold Inc `155.31 s → 127.21 s` (`-18.1%`), Warm-Disk Inc `36.49 s → 27.46 s` (`-24.7%`), Steady Inc `8.09 s → 3.77 s` (**2.15× faster**), Steady Global+Both `8.32 s → 3.34 s` (**2.49× faster**).

## [0.1.0] - 2026-12-30

Initial public release of **Pallax** (`pallax`), an end-to-end 3D reconstruction engine built natively in JAX, Flax NNX, and Pallas Mosaic GPU.

### Highlights

- **Pure JAX-First Functional API & PyTrees**:
  - In-memory functional entry points (`pallax.reconstruct`, `extract_features`, `match_features`, `verify_two_view`, `reconstruct_sparse`, `bundle_adjust`, `bundle_adjust_scene`, `reconstruct_dense`, `fuse_depth_maps`, `reconstruct_mesh`) with zero mandatory SQLite/INI.
  - Registered JAX PyTree data structures (`FeatureSet`, `MatchSet`, `PoseState`, `SceneState`, `Sim3Transform`, solver states) and frozen hashable `ConfigBase` dataclasses with JSON serialization and 5 named presets (`white_wall`, `aliked_lg`, `sift_lg`, `splg_dino`, `romav2_dino`).
- **Schema-Driven CLI (`pallax`)**:
  - 13 concise subcommands (`reconstruct`, `extract`, `match`, `sfm`, `ba`, `dense`, `mesh`, `model`, `export-config`, `export-aot`, `info`, `version`, `help`) with `--config`, `--preset`, `-o/--override KEY=VAL`, and `--section.field` overrides.
- **Classical & Flax NNX Neural Vision Frontends**:
  - Pure GPU SIFT, RootSIFT, DSP-SIFT, and white-wall spatial-grid preset.
  - Zero-PyTorch pretrained Flax NNX implementations of `ALIKED`, `SuperPoint`, `LightGlue`, `DINOv2`/`DINOv3`, and dense `RoMa v2`.
  - Exhaustive, sequential (with loop closure), hierarchical GPU vocab-tree (`.npz` / `CVT1` / FAISS `IxFI`/`IxF2`), spatial, transitive, and guided matching.
- **Complete Camera Geometry & Multi-Path SfM**:
  - All 12 official COLMAP camera models (IDs `0`–`11`, including `RAD_TAN_THIN_PRISM_FISHEYE`) with unified 17-slot branchless JAX projection and `jax.jacfwd` 2×2 Newton-Raphson undistortion.
  - Vectorized GPU 5-pt Nistér `E`, 7-pt `F`, 8-pt `E`, 4-pt `H`, 3-pt Lambda-Twist `P3P`, multi-camera smooth Kruppa self-calibration, and planar-camera focal propagation.
  - Incremental multi-model SfM, paper-exact GLOMAP Global SfM, spectral-cut Hierarchical SfM, GPS/ENU pose priors, multi-camera Rig support, and GPU sparse Schur / matrix-free JVP-VJP (`ceres`) + `caspar` GPU PCG Bundle Adjustment.
- **Dense PatchMatch MVS, Meshing & GPU Acceleration**:
  - GPU image undistortion and epipolar rectification, FP16-texture multiscale PatchMatch MVS, deduplicated stereo fusion with `DiskLRUArrayCache` streaming, JAX 3D cuFFT Screened Poisson, and 3D Delaunay meshing.
  - Custom Pallas Mosaic GPU CUDA kernels (`sm_75`–`sm_120`), `jax.export` `.jaxaot` AOT precompilation, 4× shape bucketing, and `jax.sharding` multi-GPU SPMD.
  - 100% COLMAP 4.2.1 SQLite `database.db` and binary/text sparse model interoperability (`BIN`/`TXT`/`PLY`/`NVM`/`BUNDLER`/`VRML`/`CAM`).

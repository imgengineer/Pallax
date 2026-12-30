# Changelog

All notable changes to **Pallax** are documented in this file.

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

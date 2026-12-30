# Changelog

All notable changes to **Pallax** are documented in this file.

## [Unreleased]

### Performance & GPU Kernels (Tesla T4 `sm_75` & Ampere A100 `sm_80+`)

- **KDA Hardware-Counter-Driven PatchMatch MVS V3b (`mosaic_mvs_eval_cost_pair`, `pack_mvs_src_quads`)**:
  - Upgraded the fused `LoweringSemantics.Lane` + inline PTX Mosaic GPU PatchMatch kernel with 32-bit packed SMEM bilateral weights (`1× LDS.32`/tap), pre-packed 8-byte aligned `(Pool, Hs, Ws, 4)` FP16 bilinear quads (`ld.global.nc.v2.u32` + decoupled `ptx_bilinear_from_b64`), clamp-free predicated row-pipelined MLP=5 loads, and IEEE `mul+add` outer-loop homography setup (fixing `-1.19e-7` FMA border rounding for `0.00e+00` bit-exact parity).
  - Achieves `0` spill bytes (`88` registers, `49.4%` occupancy) and hits the T4 **75.5% SM + 75.0% L1/TEX** roofline knee on smooth depth maps (`-26.2%` executed instructions); cuts production MVS kernel time by **1.60×** (`679.2 ms → 425.7 ms`) and random refinement cycles by **1.84×** (`15.78M → 8.60M`) on top of the initial fused Mosaic MVS kernel (**6.0×** over XLA loops).
- **Pure-JAX Batched Minimal Solvers & Tiny-Matrix cuBLAS Elimination**:
  - Replaced batched `B=32,768` cuSOLVER Jacobi SVDs in `pallax.geometry.two_view.solvers` with direct Householder QR nullspace (`_nullspace_qr_9`) and a 5-sweep 3×3 One-Sided Jacobi SVD (`_project_essential_manifold`): locked-clock T4 **8-pt Essential 28.4× faster** (`59.12 ms → 2.08 ms`), **4-pt Homography 6.5× faster** (`9.35 ms → 1.45 ms`), cutting total Sceaux Castle `cusolver_jacobi` time by **15×** (`195.3 ms → 13.0 ms`).
  - Eliminated T4 1/32-rate FP64 `volta_dgemm_64x64` and tiny `volta_sgemm_64x64` launches across `bundle_adjustment/ceres.py` (fused elementwise `U_ii`/`g_intr`/prior assembly, 6-entry symmetric `V_blocks` scatter, zero-copy `(N_pts, 3, D)` `W` layouts, explicit 3-term coalesced FMA for `Vinv_W`: **BA kernel 2.24× faster**, `120.0 ms → 53.49 ms`), `two_view/solvers.py`, `triangulation.py`, `pnp.py`, and `dense/fusion.py` (cutting pipeline-wide `volta_dgemm` by **6.1×** and `volta_sgemm_64x64` by **33×**).
- **Ampere / Ada (`sm_80` / `sm_86` / `sm_89`) Mosaic GPU & FP32 Precision Fixes**:
  - Fixed an LLVM lowering crash (`Cannot select: intrinsic %llvm.nvvm.fence.proxy.async.shared_cta`) on Ampere/Ada GPUs in `pallax/kernels/mosaic/blackwell.py` by using `warpgroup_barrier()` via `plgpu.inline_mgpu` on `use_tma=False` `cp.async` paths while keeping `plgpu.commit_smem()` for Hopper/Blackwell TMA and interpret mode.
  - Enforced scoped `jax.default_matmul_precision("highest")` across all BA solvers (`ceres`, `caspar`, `rig`), explicit 3-term FMAs in sparse track-pair Schur assembly and `sampson_error_sq`/`symmetric_transfer_error_sq`, and `Precision.HIGHEST` on `use_fp16_tc=False` paths (`tc_matmul`, `conv2d_nhwc`, `fused_dot_product_attention`, `mosaic_match_descriptors_top2`), preserving full 23-bit IEEE FP32 accuracy on Ampere+ without leaking global config.
  - Added full **`jax[cuda13]>=0.12.2`** support (lifting the `<0.12.2` upper cap across `pyproject.toml`, CI, and install docs) via a lazy zero-overhead `flax<=0.12.12` compatibility shim (`pallax._jax_compat.ensure_flax_jax_compat` delegating to `jax.tree_util.is_tree_node`, matching upstream Flax PR #5640).
- **Compilation Controls, Pinned-Host Runtime & Full-Pipeline Async I/O Overlap**:
  - Added `pallax_jit` (GPU `NO_AUTOTUNING` on non-cuBLAS hot paths + `paused_gc` cold tracing + automatic nested `jit`/`vmap`/`grad` option stripping), `compile_mosaic_kernels_parallel`, `pinned_host_sharding`, and fixed JAX 0.12+ reverse-mode AD fallback in `_is_ad_tracing` (`JVPTracer` + `LinearizeTracer`).
  - Reuses Stage-1 decoded RGB images in Stage-5 `undistort_reconstruction(..., cached_rgbs=...)`, splits GPU unprojection (`prepare_undistorted_export`) from pure-CPU workspace writing (`write_undistorted_workspace`), overlaps `_save_database` with sparse SfM, overlaps `write_reconstruction` + `write_undistorted_workspace` with GIL-free GPU PatchMatch MVS (after vectorized `select_source_views_and_depth_ranges`), overlaps `write_dense_maps` + `fused.ply` with GPU Poisson meshing, and adds chunked early-exit `count_meshable_points` + native FP32 Poisson preprocessing.
- **Verified End-to-End Sceaux Castle Benchmarks (11 images, `--mvs-max-size 480`)**:
  - **Tesla T4 (`sm_75`)**: Steady Inc+Poisson `8.09 s → 3.77 s →` **`2.83 s`** (best `2.74 s`, **18.1× faster** than official COLMAP 4.2.1 CUDA `51.13 s`; Warm-Disk `32.98 s`), Steady Global+Both `8.32 s → 3.34 s →` **`2.88 s`** settled (4-run median `3.18 s`; Warm-Disk `28.30 s`).
  - **NVIDIA A100 80GB (`sm_80`)**: Cold Inc `67.52 s`, Warm-Disk Inc `19.60 s` / Global `19.18 s`, Steady Inc+Poisson **`0.97 s`** (best `0.955 s`), Steady Global+Both **`1.25 s`** (best `1.09 s`).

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

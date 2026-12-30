> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — beating official COLMAP 4.2.1 CUDA across every pipeline stage on the same Tesla T4 GPU.

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel`) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`): 2D separable Gaussian blur, 4-row register-blocked 3D DoG extrema, Sampson/H/PnP MSAC scoring, Split-Row Top-2 matching, CASPAR Schur kernels, and the **single-kernel `Lane` + inline PTX PatchMatch MVS evaluator** (`mosaic_mvs_eval_cost_pair`) |
| **Compile & Runtime Controls** (`pallax_jit`) | [`compilation.py`](../../pallax/kernels/compilation.py), [`runtime.py`](../../pallax/kernels/runtime.py) | Disables XLA GPU autotuning (`xla_gpu_autotune_level=0`) on non-cuBLAS paths with GC-paused cold tracing (`paused_gc`), automatic nested `jit`/`vmap`/`grad` option stripping, and pinned-host staging (`pinned_host_sharding`) |
| **Fused SDPA Attention** (`jax.nn.dot_product_attention`) | [`runtime.py`](../../pallax/kernels/runtime.py), [`dino.py`](../../pallax/nn/dino.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/) | Native `(B, T, N, H)` layout avoids 4 transposes per layer; auto-enables cuDNN FlashAttention on Ampere+ and XLA SDPA on T4/CPU |
| **True Batched Neural Frontends** | [`superpoint.py`](../../pallax/nn/superpoint.py), [`aliked.py`](../../pallax/nn/aliked.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | `LightGlue` `match_pairs_gpu(batch_size=8)`, batched `ALIKED`/`SuperPoint`, batched `RoMaV2JAX` encoding/matching, NumPy `lexsort` stratified sampling, and integer-hashed track merging |
| **Full-Pipeline Async I/O Overlap & Decode Reuse** | [`pipeline.py`](../../pallax/pipeline.py), [`undistort.py`](../../pallax/geometry/undistort.py), [`meshing.py`](../../pallax/dense/meshing.py), [`colmap.py`](../../pallax/io/colmap.py) | Reuses Stage-1 decoded RGBs in Stage-5 undistortion; overlaps SQLite `database.db` writes with sparse SfM, sparse model & undistorted workspace exports with GPU PatchMatch MVS, and dense map writes with GPU Poisson meshing; adds chunked early-exit `count_meshable_points` and native FP32 Poisson preprocessing |
| **KDA-Optimized 64-bit Quad MLP=5 PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`mosaic/runtime.py`](../../pallax/kernels/mosaic/runtime.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views with 32-bit packed SMEM bilateral weights (`1× LDS.32`/tap), pre-packed 8-byte `ld.global.nc.v2.u32` bilinear quads, and branch-free row-pipelined MLP=5 loads (0 spills, **75.5% SM + 75.0% L1/TEX** balanced roofline on T4) — **1.60×–1.84×** faster kernel body with bit-exact parity |
| **Pure-JAX Batched Minimal Solvers & Tiny-Matrix GEMM Elimination** | [`two_view/solvers.py`](../../pallax/geometry/two_view/solvers.py), [`bundle_adjustment/ceres.py`](../../pallax/solvers/bundle_adjustment/ceres.py), [`triangulation.py`](../../pallax/geometry/triangulation.py), [`fusion.py`](../../pallax/dense/fusion.py), [`pnp.py`](../../pallax/geometry/pnp.py) | Pure-JAX Householder QR nullspace + 3×3 One-Sided Jacobi SVD replace `B=32,768` cuSOLVER Jacobi (**28.4×** faster 8-pt `E`, **6.5×** faster 4-pt `H`); eliminates `volta_dgemm_64x64` FP64 and 95%-wasted `volta_sgemm_64x64` tile launches (**2.24×** faster BA GPU kernels, **1.41×** faster stereo fusion); Ampere+ `Precision.HIGHEST` Schur GEMMs & `warpgroup_barrier` `cp.async` sync |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing + XLA & `.jaxaot` Cache** | [`buckets.py`](../../pallax/kernels/buckets.py), [`aot_cache.py`](../../pallax/kernels/aot_cache.py) | Warm-disk fresh process (`28.3–33.0 s` on T4; **`19.18 s`** on A100) beats official C++ COLMAP (`51.13 s`) by **1.55×–2.67×**; `.jaxaot` load takes `4.0 ms` |
| **Multi-GPU `jax.sharding` SPMD** | [`distributed.py`](../../pallax/kernels/distributed.py) | Automatic data sharding across `Mesh("data")` for SIFT, matching, verification, undistortion, and MVS |
| **Disk-LRU Streaming Cache** | [`mvs/runner.py`](../../pallax/dense/mvs/runner.py), [`fusion.py`](../../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: Sceaux Castle vs Official COLMAP 4.2.1 CUDA (Tesla T4 & A100 80GB)

Dataset: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, `SIMPLE_RADIAL`, `SIFT max_image_size=1200, max_num_features=4096`, `MVS max_image_size=480, window_radius=2, window_step=2, num_iterations=5, multiscale=True, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | T4 Warm Disk (Inc) | T4 Steady (Inc) | T4 Steady (GLOMAP) | A100 80GB Steady (Inc / GLOMAP) | Official COLMAP 4.2.1 CUDA (T4) | Best T4 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature Extraction (SIFT) | 9.07 s | 0.70 s | **0.65 s** | **0.12 s** / **0.12 s** | 4.78 s | **7.3× faster** |
| Matching + Verification | 8.16 s | **0.20 s** | 0.21 s | **0.09 s** / **0.10 s** | 1.36 s | **6.9× faster** |
| Incremental SfM (incl. BA) | 7.29 s | **0.77 s** | — | **0.47 s** / — | 7.33 s | **9.6× faster** |
| Global SfM (GLOMAP) | — | — | **0.44 s** *(med 0.53 s)* | — / **0.31 s** | 5.20 s | **11.8× faster** |
| Image Undistortion (RGB cache + async export) | 0.46 s | **0.034 s** | **0.034 s** | **0.022 s** / **0.028 s** | 8.41 s | **247× faster** |
| PatchMatch MVS (64b Quad MLP=5) | 5.47 s | **0.81 s** *(kernel 0.43 s)* | 0.87 s | **0.16 s** / **0.16 s** | 11.89 s | **14.8× faster** |
| Stereo Fusion (zero-copy GPU-resident) | 0.91 s | **0.064 s** | 0.066 s | **0.027 s** / **0.028 s** | 1.23 s | **19.2× faster** |
| Poisson Meshing (3D cuFFT) | 1.61 s | **0.10 s** | 0.13 s (+`0.36 s` Delaunay) | **0.031 s** / 0.034 s (+`0.26 s` Del) | 16.14 s | **158× faster** |
| **Total End-to-End** | **32.98 s** *(Glob `28.30 s`)* | **2.83 s** *(best `2.74 s`)* | **2.88 s** *(4-run med `3.18 s`)* | **0.97 s** *(Cold `67.5 s` / Warm `19.6 s`)* / **1.25 s** | **51.13 s** | **18.1× faster** *(sub-second on A100)* |

### Sim(3) Pose Parity vs Official COLMAP 4.2.1

| Reconstruction | Registered | Sparse 3D Points / Reproj | Mean Rot Diff | Max Rot Diff | ATE RMSE |
| --- | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP 4.2.1 (Inc) | 11 / 11 | 4,036 / 0.741 px | 0.000° (ref) | 0.000° | 0.0000 |
| `Pallax` Incremental | 11 / 11 | 4,487 / 0.707 px | **0.063°** | **0.119°** | **0.00324** |
| `Pallax` GLOMAP | 11 / 11 | 3,900 / 0.676 px | **0.088°** | **0.165°** | **0.00634** |

---

## Benchmark 2: ETH3D `terrace` Textureless White Walls (Tesla T4)

| Pipeline | Reg | ATE | Rot Err | Total 3D | Wall 3D | Wall Cov | Wall Reproj | Verified Pairs |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP (`lowth`, Inc) | 23/23 | 0.29 cm | 0.067° | 12,651 | 2,879 | 59.19% | 0.653 px | 133/244 |
| `COLMAP42` DB + JAX `ALIKED-N16ROT+LG` | 23/23 | 0.35 cm | 0.057° | 6,534 | 126 | 25.91% | 0.855 px | 173/243 |
| `COLMAP42` DB + JAX `SIFT_ww+LG` | 23/23 | 0.41 cm | 0.066° | 8,401 | 339 | 26.22% | 0.872 px | 132/141 |
| `COLMAP42` DB + JAX `RoMa v2` (`512`, DINO-12) | 23/23 | 0.34 cm | 0.057° | 56,419 | **11,190** | **81.68%** | **0.440 px** | **164/164** |
| `COLMAP42` DB + JAX `RoMa v2` (`512`, Exhaustive) | 23/23 | 0.35 cm | 0.059° | 60,231 | **12,454** | **83.05%** | **0.450 px** | **238/240** |
| Pure JAX `RoMa v2` (`512`, mapper) | 23/23 | 0.31 cm | 0.056° | 192,615 | **48,710** | **93.00%** | **0.344 px** | 238/240 |

> **Key takeaway**: On textureless white walls, **RoMa v2 + zero-cost DINOv3 ViT-L retrieval** produces **4.33×** more wall 3D points than official COLMAP (`12,454` vs `2,879`), **98.8×** more than `ALIKED+LightGlue`, lower reprojection error (`0.450 px` vs `0.653 px`), and **99.2%–100%** view-graph connectivity.

---

## Tuning Tips

- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on 15–16 GB GPUs (e.g., Tesla T4) when running neural frontends or dense MVS.
- Keep `RoMaV2Config.use_fp16_tc=False` on Turing T4 (measured **1.65× faster** in FP32 on the 24-layer DINOv3 ViT-L backbone: `329.6 ms/pair` vs `543.6 ms/pair`).
- Reuse a persistent `PALLAX_XLA_CACHE_DIR` across runs, and optionally export a `.jaxaot` bundle via `pallax export-aot`.
- Set `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` for large scenes (> 200 views) to enable Disk-LRU streaming.

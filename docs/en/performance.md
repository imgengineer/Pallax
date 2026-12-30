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
| **Async Prefetch, Decode Reuse & Overlapped I/O** | [`dataloader.py`](../../pallax/data/dataloader.py), [`undistort.py`](../../pallax/geometry/undistort.py), [`colmap.py`](../../pallax/io/colmap.py), [`mvs/io.py`](../../pallax/dense/mvs/io.py) | Reuses Stage-1 decoded RGBs in Stage-5 undistortion (zero redundant JPEG decode); structured-NumPy COLMAP I/O & 256-entry Jet LUT depth previews; overlaps dense map export with GPU Poisson meshing |
| **Fused `Lane`+PTX PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views, SMEM-staged bilateral weights, texture-cached `ld.global.nc` bilinear sampling, 1-step Newton-Raphson `rcp`, and register-only Top-K — **6.0× faster** on T4 (`4.86 s → 0.81 s`) with zero-copy GPU-resident fusion chaining |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing + XLA & `.jaxaot` Cache** | [`buckets.py`](../../pallax/kernels/buckets.py), [`aot_cache.py`](../../pallax/kernels/aot_cache.py) | Cold compile down to `127.2 s`; warm-disk fresh process (`27.46 s`) beats official C++ COLMAP (`51.13 s`) by **1.86×**; `.jaxaot` load takes `4.0 ms` |
| **Multi-GPU `jax.sharding` SPMD** | [`distributed.py`](../../pallax/kernels/distributed.py) | Automatic data sharding across `Mesh("data")` for SIFT, matching, verification, undistortion, and MVS |
| **Disk-LRU Streaming Cache** | [`mvs/runner.py`](../../pallax/dense/mvs/runner.py), [`fusion.py`](../../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: Sceaux Castle vs Official COLMAP 4.2.1 CUDA (Tesla T4)

Dataset: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, `SIMPLE_RADIAL`, `SIFT max_image_size=1200, max_num_features=4096`, `MVS max_image_size=480, window_radius=2, window_step=2, num_iterations=5, multiscale=True, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | `Pallax` Cold | `Pallax` Warm Disk | `Pallax` Steady (Inc) | `Pallax` Steady (GLOMAP) | Official COLMAP 4.2.1 CUDA | Best Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature Extraction (SIFT) | 26.37 s | 8.22 s | 0.59 s | **0.55 s** | 4.78 s | **8.6× faster** |
| Matching + Verification | 34.03 s | 5.81 s | 0.42 s | **0.40 s** | 1.36 s | **3.4× faster** |
| Incremental SfM (incl. BA) | 30.51 s | 6.08 s | **1.03 s** | — | 7.33 s | **7.1× faster** |
| Global SfM (GLOMAP) | — | — | — | **0.63 s** | 5.20 s | **8.2× faster** |
| Image Undistortion | 3.11 s | 0.43 s | **0.07 s** | 0.09 s | 8.41 s | **117× faster** |
| PatchMatch MVS (Photo+Geom) | 18.91 s | 4.84 s | **0.81 s** | 0.82 s | 11.89 s | **14.7× faster** |
| Stereo Fusion | 5.41 s | 0.66 s | **0.09 s** | **0.09 s** | 1.23 s | **13.9× faster** |
| Poisson Meshing (3D cuFFT) | 8.04 s | 0.76 s | **0.12 s** | 0.16 s (+`0.33 s` Delaunay) | 16.14 s | **139× faster** |
| **Total End-to-End** | **127.21 s** | **27.46 s** | **3.77 s** | **3.34 s** | **51.13 s** | **15.3× faster** |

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

> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — beating official COLMAP 4.2.1 CUDA across every pipeline stage on the same Tesla T4 GPU.

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel`) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`): 2D separable Gaussian blur (`0.386 ms`), 4-row register-blocked 3D DoG extrema (`0.696 ms`), Sampson/H/PnP MSAC scoring, Split-Row Top-2 matching, and CASPAR Schur kernels |
| **Fused SDPA Attention** (`jax.nn.dot_product_attention`) | [`runtime.py`](../../pallax/kernels/runtime.py), [`dino.py`](../../pallax/nn/dino.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/) | Native `(B, T, N, H)` layout avoids 4 transposes per layer; auto-enables cuDNN FlashAttention on Ampere+ and XLA SDPA on T4/CPU |
| **True Batched Neural Frontends** | [`superpoint.py`](../../pallax/nn/superpoint.py), [`aliked.py`](../../pallax/nn/aliked.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | `LightGlue` `match_pairs_gpu(batch_size=8)`, batched `ALIKED`/`SuperPoint`, batched `RoMaV2JAX` encoding/matching, NumPy `lexsort` stratified sampling, and integer-hashed track merging |
| **Async Prefetch & Bucketed Verification** | [`dataloader.py`](../../pallax/data/dataloader.py), [`batch_verify.py`](../../pallax/geometry/two_view/batch_verify.py) | Google Grain + OpenCV decoding overlapped with async GPU SIFT; unified-bucket `verify_image_pairs_batch` instead of per-pair loops |
| **Register-Fused FP16-Texture MVS** | [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | FP16 grayscale textures halve HBM/L2 traffic; `donate_argnums` in-place buffer donation for normals/depths; online Top-K compare-swap registers |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing + XLA & `.jaxaot` Cache** | [`buckets.py`](../../pallax/kernels/buckets.py), [`aot_cache.py`](../../pallax/kernels/aot_cache.py) | Cuts cold compile by `-43.5 s`; warm-disk fresh process (`44.47 s`) beats official C++ COLMAP (`51.13 s`); `.jaxaot` load takes `4.0 ms` |
| **Multi-GPU `jax.sharding` SPMD** | [`distributed.py`](../../pallax/kernels/distributed.py) | Automatic data sharding across `Mesh("data")` for SIFT, matching, verification, undistortion, and MVS |
| **Disk-LRU Streaming Cache** | [`mvs/runner.py`](../../pallax/dense/mvs/runner.py), [`fusion.py`](../../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: Sceaux Castle vs Official COLMAP 4.2.1 CUDA (Tesla T4)

Dataset: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, `SIMPLE_RADIAL`, `SIFT max_image_size=1200, max_num_features=4096`, `MVS max_image_size=480, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | `Pallax` Cold | `Pallax` Warm Disk | `Pallax` Steady (Inc) | `Pallax` Steady (GLOMAP) | Official COLMAP 4.2.1 CUDA | Best Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature Extraction (SIFT) | 31.82 s | 13.61 s | **1.21 s** | 1.23 s | 4.78 s | **3.94× faster** |
| Matching + Verification | 44.02 s | 7.01 s | **1.31 s** | 1.33 s | 1.36 s | **1.04× faster** |
| Incremental SfM (incl. BA) | 83.60 s | 12.27 s | **3.15 s** | — | 7.33 s | **2.33× faster** |
| Global SfM (GLOMAP) | — | — | — | **2.09 s** | 5.20 s | **2.49× faster** |
| Image Undistortion | 2.22 s | 1.33 s | **1.00 s** | **1.00 s** | 8.41 s | **8.38× faster** |
| PatchMatch MVS (Photo+Geom) | 28.03 s | 6.50 s | 3.78 s | **3.66 s** | 11.89 s | **3.25× faster** |
| Stereo Fusion | 2.82 s | 0.54 s | **0.30 s** | 0.34 s | 1.23 s | **4.06× faster** |
| Poisson Meshing (3D cuFFT) | 3.54 s | 1.24 s | **0.99 s** | **0.99 s** | 16.14 s | **16.3× faster** |
| **Total End-to-End** | **198.62 s** | **44.47 s** | **13.12 s** | **12.77 s** | **51.13 s** | **4.00× faster** |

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

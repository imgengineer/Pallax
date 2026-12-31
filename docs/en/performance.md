> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — beating official COLMAP 4.2.1 CUDA across every pipeline stage on the same Tesla T4 GPU.

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel`) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`): 2D separable Gaussian blur, 4-row register-blocked 3D DoG extrema, Sampson/H/PnP MSAC scoring, Split-Row Top-2 matching, CASPAR Schur kernels, and the **single-kernel `Lane` + inline PTX PatchMatch MVS evaluator** (`mosaic_mvs_eval_cost_pair`) |
| **NVIDIA CuTe DSL Backend** (`cutlass.cute` + `cutlass.jax`) | [`pallax/kernels/cute/`](../../pallax/kernels/cute/), [`backend.py`](../../pallax/kernels/backend.py) | Symmetric full 18-kernel **CuTe DSL** backend (`sm_80+`), switchable at runtime via `PALLAX_KERNEL_BACKEND=cute` or `with pallax.kernel_backend("cute"):` with full `jax.jit`/`jax.vmap`/CUDA Graph/AD/CPU fallback parity: explicit row-major bank-conflict-free SMEM, register Top-4 & 5-way decoupled MLP 64-bit Quad PatchMatch MVS, warp-butterfly Top-2 matching, and single-barrier CASPAR reductions |
| **Compile & Runtime Controls** (`pallax_jit`) | [`compilation.py`](../../pallax/kernels/compilation.py), [`runtime.py`](../../pallax/kernels/runtime.py) | Disables XLA GPU autotuning (`xla_gpu_autotune_level=0`) on non-cuBLAS paths with GC-paused cold tracing (`paused_gc`), automatic nested `jit`/`vmap`/`grad` option stripping, and pinned-host staging (`pinned_host_sharding`) |
| **Fused SDPA Attention** (`jax.nn.dot_product_attention`) | [`runtime.py`](../../pallax/kernels/runtime.py), [`dino.py`](../../pallax/nn/dino.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/) | Native `(B, T, N, H)` layout avoids 4 transposes per layer; auto-enables cuDNN FlashAttention on Ampere+ and XLA SDPA on T4/CPU |
| **True Batched Neural Frontends** | [`superpoint.py`](../../pallax/nn/superpoint.py), [`aliked.py`](../../pallax/nn/aliked.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | `LightGlue` `match_pairs_gpu(batch_size=8)`, batched `ALIKED`/`SuperPoint`, batched `RoMaV2JAX` encoding/matching, NumPy `lexsort` stratified sampling, and integer-hashed track merging |
| **Full-Pipeline Async I/O Overlap & Decode Reuse** | [`pipeline.py`](../../pallax/pipeline.py), [`undistort.py`](../../pallax/geometry/undistort.py), [`meshing.py`](../../pallax/dense/meshing.py), [`colmap.py`](../../pallax/io/colmap.py) | Reuses Stage-1 decoded RGBs in Stage-5 undistortion and `sparse/0/points3D.{bin,ply}` via `shutil.copyfile`; overlaps SQLite `database.db` writes with sparse SfM, sparse & undistorted exports with GPU PatchMatch MVS, dense map writes with GPU Poisson meshing, and GIL-free C Qhull Delaunay prep with dense I/O & Poisson; GPU edge-sliver/ray/NN Delaunay visibility + native FP32 Poisson preprocessing |
| **KDA-Optimized 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`mosaic/runtime.py`](../../pallax/kernels/mosaic/runtime.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views and hypothesis pairs (`8×16` 2D CTA for 32B sector coalescing + 8-row L1 patch reuse, 32-bit packed SMEM bilateral weights, 8-byte `ld.global.nc.v2.u32` bilinear quads, deferred geom camera loads, 0 register spills, exact IEEE `mul+add` border parity) — **1.60×–1.84×** faster on T4 and up to **-25.9%** faster geom kernel on A100 |
| **Pure-JAX Minimal Solvers, Striped FP64 Scatters & SIFT Unroll** | [`two_view/`](../../pallax/geometry/two_view/), [`bundle_adjustment/ceres.py`](../../pallax/solvers/bundle_adjustment/ceres.py), [`global_sfm/`](../../pallax/solvers/global_sfm/), [`sfm/`](../../pallax/solvers/sfm/), [`sift.py`](../../pallax/features/sift.py), [`fusion.py`](../../pallax/dense/fusion.py) | Pure-JAX Householder QR nullspace + 3×3 Jacobi SVD (**28.4×** 8-pt `E`, **6.5×** 4-pt `H`) + GPU Wave-1 verify cache; fused adaptive striped FP64 BA/GLOMAP scatters & vectorized CSR/bincount SfM (`-18%` Inc / `-20%` Global on A100); unrolled 4×4 SIFT tile compare-select eliminating XLA 4-wide row-reduction overhead (`-19%` SIFT on A100); Ampere+ `Precision.HIGHEST` Schur GEMMs & `warpgroup_barrier` `cp.async` sync |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing + XLA & `.jaxaot` Cache** | [`buckets.py`](../../pallax/kernels/buckets.py), [`aot_cache.py`](../../pallax/kernels/aot_cache.py) | Warm-disk fresh process (`28.3–33.0 s` on T4; **`20.52 s`** on A100) beats official C++ COLMAP (`51.13 s`) by **1.55×–2.49×**; `.jaxaot` load takes `4.0 ms` |
| **Multi-GPU `jax.sharding` SPMD** | [`distributed.py`](../../pallax/kernels/distributed.py) | Automatic data sharding across `Mesh("data")` for SIFT, matching, verification, undistortion, and MVS |
| **Disk-LRU Streaming Cache** | [`mvs/runner.py`](../../pallax/dense/mvs/runner.py), [`fusion.py`](../../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: Sceaux Castle vs Official COLMAP 4.2.1 CUDA (Tesla T4 & A100 80GB)

Dataset: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, `SIMPLE_RADIAL`, `SIFT max_image_size=1200, max_num_features=4096`, `MVS max_image_size=480, window_radius=2, window_step=2, num_iterations=5, multiscale=True, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | T4 Warm Disk (Inc) | T4 Steady (Inc) | T4 Steady (GLOMAP) | A100 80GB Steady (Inc / GLOMAP) | Official COLMAP 4.2.1 CUDA (T4) | Best T4 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature Extraction (SIFT) | 9.07 s | 0.70 s | **0.65 s** | **0.109 s** / **0.107 s** | 4.78 s | **7.3× faster** |
| Matching + Verification | 8.16 s | **0.20 s** | 0.21 s | **0.116 s** / **0.105 s** *(best `0.098 s`)* | 1.36 s | **6.9× faster** |
| Incremental SfM (incl. BA) | 7.29 s | **0.77 s** | — | **0.386 s** *(best `0.375 s`)* / — | 7.33 s | **9.6× faster** |
| Global SfM (GLOMAP) | — | — | **0.44 s** *(med 0.53 s)* | — / **0.249 s** *(best `0.234 s`)* | 5.20 s | **11.8× faster** |
| Image Undistortion (RGB cache + async export) | 0.46 s | **0.034 s** | **0.034 s** | **0.024 s** / **0.024–0.032 s** | 8.41 s | **247× faster** |
| PatchMatch MVS (8×16 2D CTA 64b Quad) | 5.47 s | **0.81 s** *(kernel 0.43 s)* | 0.87 s | **0.146 s** / **0.149 s** *(best `0.142 s`)* | 11.89 s | **14.8× faster** |
| Stereo Fusion (zero-copy GPU-resident) | 0.91 s | **0.064 s** | 0.066 s | **0.026 s** / **0.025 s** | 1.23 s | **19.2× faster** |
| Poisson Meshing (3D cuFFT) | 1.61 s | **0.10 s** | 0.13 s (+`0.36 s` Delaunay) | **0.032 s** / 0.033 s (+`0.158 s` Del) | 16.14 s | **158× faster** |
| **Total End-to-End** | **32.98 s** *(Glob `28.30 s`)* | **2.83 s** *(best `2.74 s`)* | **2.88 s** *(4-run med `3.18 s`)* | **0.875 s** *(best `0.849 s`)* / **0.871 s** *(best `0.827 s`)* | **51.13 s** | **18.1× faster** *(A100 `0.83–0.88 s`)* |

### Sim(3) Pose Parity vs Official COLMAP 4.2.1

| Reconstruction | Registered | Sparse 3D Points / Reproj | Mean Rot Diff | Max Rot Diff | ATE RMSE |
| --- | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP 4.2.1 (Inc) | 11 / 11 | 4,036 / 0.741 px | 0.000° (ref) | 0.000° | 0.0000 |
| `Pallax` Incremental | 11 / 11 | 4,487 / 0.707 px | **0.063°** | **0.119°** | **0.00324** |
| `Pallax` GLOMAP | 11 / 11 | 3,900 / 0.676 px | **0.088°** | **0.165°** | **0.00634** |

---

## Benchmark 2: A100 80GB Dual GPU Kernel Cross-Verification & Co-Optimization (Pallas Mosaic GPU vs NVIDIA CuTe DSL)

Environment: Same **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, `jax[cuda13]==0.12.2`, `nvidia-cutlass-dsl==4.9.1`), isolated subprocesses comparing `PALLAX_KERNEL_BACKEND=mosaic` vs `PALLAX_KERNEL_BACKEND=cute`. Through bidirectional cross-pollination (CuTe → Mosaic `LoweringSemantics.Lane` zero-pad & on-chip warp reductions; Mosaic → CuTe SFU `ex2`/`rcp`/`rsqrt`, 1.15 KB SMEM warp-per-keypoint orientation, 2-way/4-way ILP, and `f0` register preloading), both independent compiler stacks achieved major speedups with `10⁻⁷–10⁻⁵` numerical parity across all 18 production GPU kernels.

### 1. Sceaux Castle End-to-End 5-Run Steady-State Comparison (`Inc+Poisson` & `Global+Both`)

| Stage / Metric | Pallas Mosaic GPU (med / best) | NVIDIA CuTe DSL (med / best) | Notes / Quality Parity |
| --- | :---: | :---: | --- |
| **Inc+Poisson Feature Extraction (SIFT)** | **`0.108 s`** / `0.103 s` | `0.109 s` / **`0.097 s`** | Tied (Mosaic **4%** faster vs initial) |
| **Inc+Poisson Feature Matching** | **`0.031 s` / `0.029 s`** | `0.034 s` / `0.030 s` | Mosaic **28%** faster (`0.043 → 0.031 s`) via Lane Top-2 & col-argmax |
| **Inc+Poisson Geometric Verification** | `0.070 s` / `0.065 s` | **`0.068 s`** / `0.065 s` | Tied |
| **Inc+Poisson Incremental SfM (incl. BA)** | `0.423 s` / `0.406 s` | **`0.398 s` / `0.394 s`** | CuTe **3%–6%** faster |
| **Inc+Poisson PatchMatch MVS** | **`0.145 s` / `0.144 s`** | `0.149 s` / `0.147 s` | Mosaic **6.5%** faster (`0.155 → 0.145 s`) |
| **Inc+Poisson Total End-to-End** | **`0.903 s`** / `0.894 s` | `0.911 s` / **`0.881 s`** | Both `11/11` reg, `5,503` pts, **`0.54903237 px`** reproj (`3×10⁻⁹ px` diff) |
| **Global+Both Total End-to-End** | `0.919 s` / `0.866 s` | **`0.887 s` / `0.863 s`** | Both `11/11` reg, `5,371` pts, **`0.54781993 px`** reproj (`9×10⁻⁹ px` diff) |

### 2. Per-Kernel Head-to-Head Microbenchmarks (All 18 Production GPU Kernels, A100 80GB Device-Side `fori_loop`)

| GPU Kernel | Problem Shape | Mosaic GPU (Before → After) | CuTe DSL (Before → After) | Device `M/C` | Rel Diff `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | `0.055 →` **`0.023 ms`** | `0.042 →` **`0.023 ms`** | **0.98×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | `0.089 →` **`0.047 ms`** | `0.055 →` **`0.048 ms`** | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | `0.093 →` **`0.017 ms`** | `0.111 →` **`0.017 ms`** | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | `0.039 ms` | **`0.033 ms`** | `1.17×` | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | `0.020 ms` | **`0.016 ms`** | `1.25×` | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | `0.019 ms` | **`0.018 ms`** | `1.06×` | `0.00e+00` |
| `match_descriptors_top2` (FP32) | `4096×4096×128` | `0.362 →` **`0.306 ms`** | `0.392 →` **`0.304 ms`** | **1.01×** | `0.00e+00` |
| `match_descriptors_top2` (FP16 TC) | `4096×4096×128` | `0.274 →` **`0.077 ms`** | `0.161 →` **`0.076 ms`** | **1.02×** | `0.00e+00` |
| `pnp_msac_scores` | `1024×1024` | `0.021 ms` | **`0.020 ms`** | `1.08×` | `1.06e-07` |
| `local_correlation_nhwc` (RoMa v2) | `2×64×64×128, r=3` | `0.361 →` **`0.090 ms`** | `0.138 →` **`0.075 ms`** | `1.20×` | `9.45e-08` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` | `0.128 →` **`0.042 ms`** | `0.053 →` **`0.042 ms`** | **1.00×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | `0.134 →` **`0.033 ms`** | `0.042 →` **`0.033 ms`** | **0.99×** | `2.38e-07` |
| `mvs_eval_cost_pair` (photo) | `532×400, S=8, k=4` | `0.457 →` **`0.409 ms`** | `0.408 →` **`0.378 ms`** | `1.08×` | `3.38e-05` |
| `mvs_eval_cost_pair` (geom) | `532×400, S=8, k=4` | `0.444 →` **`0.421 ms`** | `0.480 →` **`0.434 ms`** | **0.97×** | `2.95e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | `0.022 ms` | **`0.015 ms`** | `1.49×` | `3.61e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | `0.030 ms` | **`0.014 ms`** | `2.19×` | `9.83e-08` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.011 ms`** | `0.012 ms` | **0.91×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.012 ms`** | `0.013 ms` | **0.91×** | `1.50e-07` |

> **Key takeaway**: Cross-pollinating the two GPU backends lifted both to A100 hardware rooflines — Mosaic GPU gained **4.0×** on `local_correlation_nhwc`, **4.1×** on `mvs_propagate_planes_8nb`, **3.6×** on `match_descriptors_top2 FP16 TC` (`0.274 → 0.112 ms` host-dispatched / `0.077 ms` device-side), **3.0×** on `mvs_precompute_ref_bilateral`, and **1.9×** on `sift_dog_extrema_3d` (all verified `sm_75`-legal, benefiting Tesla T4 too); CuTe DSL gained **2×+** on `sift_orientation_hist_peaks`, **1.84×** on `local_correlation_nhwc`, **1.45–2.1×** on `match_descriptors_top2 FP16 TC`, **1.26×** on `mvs_precompute_ref_bilateral`, and **1.08–1.11×** on `mvs_eval_cost_pair`, lowering Sceaux Castle `Global+Both` E2E to **`0.887 s`** median (**`0.863 s`** best).

---

## Benchmark 3: ETH3D `terrace` Textureless White Walls (Tesla T4)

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

- On Ampere `sm_80+` GPUs with `.[cuda13,cute-cu13]` installed, set `PALLAX_KERNEL_BACKEND=cute` (or `with pallax.kernel_backend("cute"):`) to activate the NVIDIA CuTe DSL backend for lower kernel latency across SIFT, FP16 matching, RoMa local correlation, PatchMatch MVS, and CASPAR BA.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` on 15–16 GB GPUs (e.g., Tesla T4) when running neural frontends or dense MVS.
- Keep `RoMaV2Config.use_fp16_tc=False` on Turing T4 (measured **1.65× faster** in FP32 on the 24-layer DINOv3 ViT-L backbone: `329.6 ms/pair` vs `543.6 ms/pair`).
- Reuse a persistent `PALLAX_XLA_CACHE_DIR` across runs, and optionally export a `.jaxaot` bundle via `pallax export-aot`.
- Set `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` for large scenes (> 200 views) to enable Disk-LRU streaming.

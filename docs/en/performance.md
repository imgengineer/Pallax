> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — outperforming official **COLMAP 4.2.1 CUDA** across every single pipeline stage on the same **NVIDIA A100 80GB PCIe** GPU (**28.3×–30.1× faster** end-to-end in steady state, and **1.67×–1.89× faster** even from a fresh warm-disk subprocess).

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel`) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`): 2D separable Gaussian blur, 4-row register-blocked 3D DoG extrema, Sampson/H/PnP MSAC scoring, Split-Row Top-2 matching, CASPAR Schur kernels, and the **single-kernel `Lane` + inline PTX PatchMatch MVS evaluator** (`mosaic_mvs_eval_cost_pair`) |
| **NVIDIA CuTe DSL Backend** (`cutlass.cute` + `cutlass.jax`) | [`pallax/kernels/cute/`](../../pallax/kernels/cute/), [`backend.py`](../../pallax/kernels/backend.py) | Symmetric full 18-kernel **CuTe DSL** backend (`sm_80+`), switchable at runtime via `PALLAX_KERNEL_BACKEND=cute` or `with pallax.kernel_backend("cute"):` with full `jax.jit`/`jax.vmap`/CUDA Graph/AD/CPU fallback parity: explicit row-major bank-conflict-free SMEM, register Top-4 & 5-way decoupled MLP 64-bit Quad PatchMatch MVS, warp-butterfly Top-2 matching, and single-barrier CASPAR reductions |
| **Compile & Runtime Controls** (`pallax_jit`) | [`compilation.py`](../../pallax/kernels/compilation.py), [`runtime.py`](../../pallax/kernels/runtime.py) | Disables XLA GPU autotuning (`xla_gpu_autotune_level=0`) on non-cuBLAS paths with GC-paused cold tracing (`paused_gc`), automatic nested `jit`/`vmap`/`grad` option stripping, and pinned-host staging (`pinned_host_sharding`) |
| **Fused SDPA Attention** (`jax.nn.dot_product_attention`) | [`runtime.py`](../../pallax/kernels/runtime.py), [`dino.py`](../../pallax/nn/dino.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/) | Native `(B, T, N, H)` layout avoids 4 transposes per layer; auto-enables cuDNN FlashAttention on Ampere+ and XLA SDPA on Turing/CPU |
| **True Batched Neural Frontends** | [`superpoint.py`](../../pallax/nn/superpoint.py), [`aliked.py`](../../pallax/nn/aliked.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | `LightGlue` `match_pairs_gpu(batch_size=8)`, batched `ALIKED`/`SuperPoint`, batched `RoMaV2JAX` encoding/matching, NumPy `lexsort` stratified sampling, and integer-hashed track merging |
| **Full-Pipeline Async I/O Overlap & Decode Reuse** | [`pipeline.py`](../../pallax/pipeline.py), [`undistort.py`](../../pallax/geometry/undistort.py), [`meshing.py`](../../pallax/dense/meshing.py), [`colmap.py`](../../pallax/io/colmap.py) | Reuses Stage-1 decoded RGBs in Stage-5 undistortion and `sparse/0/points3D.{bin,ply}` via `shutil.copyfile`; overlaps SQLite `database.db` writes with sparse SfM, sparse & undistorted exports with GPU PatchMatch MVS, dense map writes with GPU Poisson meshing, and GIL-free C Qhull Delaunay prep with dense I/O & Poisson; GPU edge-sliver/ray/NN Delaunay visibility + native FP32 Poisson preprocessing |
| **KDA-Optimized 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`mosaic/runtime.py`](../../pallax/kernels/mosaic/runtime.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views and hypothesis pairs (`8×16` 2D CTA for 32B sector coalescing + 8-row L1 patch reuse, 32-bit packed SMEM bilateral weights, 8-byte `ld.global.nc.v2.u32` bilinear quads, deferred geom camera loads, 0 register spills, exact IEEE `mul+add` border parity) — **80.6× faster** end-to-end PatchMatch MVS than official COLMAP CUDA on A100 (`0.146 s` vs `11.77 s`) |
| **Pure-JAX Minimal Solvers, Striped FP64 Scatters & SIFT Unroll** | [`two_view/`](../../pallax/geometry/two_view/), [`bundle_adjustment/ceres.py`](../../pallax/solvers/bundle_adjustment/ceres.py), [`global_sfm/`](../../pallax/solvers/global_sfm/), [`sfm/`](../../pallax/solvers/sfm/), [`sift.py`](../../pallax/features/sift.py), [`fusion.py`](../../pallax/dense/fusion.py) | Pure-JAX Householder QR nullspace + 3×3 Jacobi SVD (**28.4×** 8-pt `E`, **6.5×** 4-pt `H`) + GPU Wave-1 verify cache; fused adaptive striped FP64 BA/GLOMAP scatters & vectorized CSR/bincount SfM (`-18%` Inc / `-20%` Global on A100); unrolled 4×4 SIFT tile compare-select eliminating XLA 4-wide row-reduction overhead (`-19%` SIFT on A100); Ampere+ `Precision.HIGHEST` Schur GEMMs & `warpgroup_barrier` `cp.async` sync |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing + XLA & `.jaxaot` Cache** | [`buckets.py`](../../pallax/kernels/buckets.py), [`aot_cache.py`](../../pallax/kernels/aot_cache.py) | Warm-disk fresh process on A100 (Mosaic Inc **`15.35 s`** / Global+Both **`13.02 s`**) beats official C++ COLMAP 4.2.1 CUDA (`25.66 s` tuned / `70.17 s` default) by **1.67×–1.89×** (**4.57×–5.31×** vs default); `.jaxaot` load takes `4.0 ms` |
| **Multi-GPU `jax.sharding` SPMD** | [`distributed.py`](../../pallax/kernels/distributed.py) | Automatic data sharding across `Mesh("data")` for SIFT, matching, verification, undistortion, and MVS |
| **Disk-LRU Streaming Cache** | [`mvs/runner.py`](../../pallax/dense/mvs/runner.py), [`fusion.py`](../../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: A100 80GB End-to-End vs Official COLMAP 4.2.1 CUDA (Sceaux Castle)

Hardware & software: Same idle **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, 64-core CPU), isolated subprocesses running **Pallax** (`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`, both Pallas Mosaic GPU & NVIDIA CuTe DSL backends) head-to-head against official **COLMAP 4.2.1 CUDA** (`pycolmap-cuda12==4.2.1`, `has_cuda=True`, CUDA enabled for SIFT, exhaustive matching, and PatchMatch MVS).

Dataset & matched config: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, shared `SIMPLE_RADIAL`, `SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`, `MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | Pallax Warm Disk (Mosaic Inc / Glob) | Pallax Steady Mosaic (Inc / Glob+Both) | Pallax Steady CuTe (Inc / Glob+Both) | Official COLMAP 4.2.1 CUDA (A100, 3-run med) | A100 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Feature Extraction (SIFT)** | 3.29 s / 3.26 s | **0.104 s** / 0.107 s | **0.104 s** / 0.105 s *(best `0.098 s`)* | 1.068 s *(CUDA)* | **10.3× faster** |
| **Matching + Verification** | 5.09 s / 4.99 s | 0.096 s / 0.100 s | **0.093 s** / 0.098 s *(best `0.091 s`)* | 0.155 s *(CUDA)* | **1.67× faster** |
| **Incremental SfM (incl. BA)** | 3.82 s / — | 0.392 s *(best `0.382 s`)* / — | **0.382 s** *(best `0.376 s`)* / — | 4.533 s *(Ceres C++)* | **11.9× faster** |
| **Global SfM (GLOMAP)** | — / 1.45 s | — / 0.215 s *(best `0.211 s`)* | — / **0.210 s** *(best `0.208 s`)* | 3.500 s *(GLOMAP C++)* | **16.7× faster** |
| **Image Undistortion (RGB cache + async export)** | 0.34 s / 0.29 s | **0.025 s** / **0.025 s** | **0.025 s** / 0.029 s | 0.770 s | **30.8× faster** |
| **PatchMatch MVS (8×16 2D CTA 64b Quad)** | 1.76 s / 1.72 s | 0.150 s / **0.146 s** *(best `0.143 s`)* | **0.146 s** / 0.147 s *(best `0.143 s`)* | 11.769 s *(CUDA)* | **80.6× faster** |
| **Stereo Fusion (zero-copy GPU-resident)** | 0.51 s / 0.51 s | 0.026 s / **0.025 s** | 0.026 s / 0.026 s | 0.490 s | **19.6× faster** |
| **Poisson Meshing (`3D cuFFT`)** | 0.53 s / 0.58 s (+`0.22 s` Del) | **0.031 s** / 0.034 s (+`0.164 s` Del) | 0.032 s / 0.034 s (+`0.164 s` Del) | 6.871 s *(optimal `num_threads=8`)*† | **222× faster** *(`1,650×` vs default)* |
| **Total End-to-End (Inc + Dense + Poisson)** | **15.35 s** *(cold `67.80 s`)* | **0.907 s** *(best `0.871 s`)* | **0.853 s** *(best `0.837 s`)* | **25.66 s** *(excl. mesh `18.79 s`)*† | **30.1× faster** *(warm disk `1.67×`)* |
| **Total End-to-End (Global + Dense + Both)** | **13.02 s** *(Poisson + Del)* | **0.828 s** *(best `0.821 s`)* | **0.870 s** *(best `0.828 s`)* | **24.62 s** *(Poisson only, no Del)*† | **29.7× faster** *(warm disk `1.89×`)* |

> **† Fair OpenMP Threading Note for Official COLMAP Poisson Meshing**: On this 64-core server, COLMAP's default `PoissonMeshingOptions(num_threads=-1)` suffers severe OpenMP oversubscription, regressing to **`51.16 s`** (`70.17 s` Inc / `69.12 s` Global total). To keep the comparison strictly fair without inflating speedups, we swept `num_threads ∈ {1, 4, 8, 16, 32}` (`10.77 s`, `7.12 s`, **`6.87 s`**, `7.41 s`, `8.83 s`) and report COLMAP's **optimal `num_threads=8` (`6.871 s`)** above (`benchmarks/benchmark_vs_colmap.py` also defaults to `min(cpu_count, 8)`). Even excluding meshing altogether, steady-state Pallax beats Official COLMAP (`18.79 s` Inc / `17.75 s` Global) by **22×–27×**; against default `num_threads=-1`, Pallax is **82.3× faster** in steady state and **4.57×–5.31× faster** on warm-disk startup.

### Sim(3) Pose & Dense Cloud Parity vs Official COLMAP 4.2.1 CUDA (A100 80GB)

| Reconstruction | Registered | Sparse 3D Points / Reproj | Mean Rot Diff (Med / Max) | ATE RMSE (% Radius) | Dense Points / F1@1% / F1@2% vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP 4.2.1 CUDA (Inc) | 11 / 11 | 4,037 / 0.741 px | 0.000° (ref) | 0.0000 | 50,350 (ref, `R=3.814`) |
| Official COLMAP 4.2.1 CUDA (GLOMAP) | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` Incremental (Mosaic / CuTe) | **11 / 11** | **5,503 (+36%)** / **0.549 px (-26%)** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,663** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP (Mosaic / CuTe) | **11 / 11** | **5,371 (+36%)** / **0.548 px (-28%)** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,180** (`1.12×`) · **85.2% / 95.7%** |

> **Dual-Backend Parity**: Pallas Mosaic GPU and NVIDIA CuTe DSL reconstruct identical sparse point counts (`5,503` Inc / `5,371` Global), agree to 8 significant digits on mean reprojection error (`0.54903237 px` vs `0.54903236 px`, `< 10⁻⁸ px` diff), match Sim(3) pose parity against Official COLMAP to 5 significant digits (`0.146°` / `0.00664`), and achieve **`95.6%–95.75%`** dense F1@2%.

---

## Benchmark 2: A100 80GB Dual GPU Kernel Cross-Verification & Co-Optimization (Pallas Mosaic GPU vs NVIDIA CuTe DSL)

Environment: Same **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, `jax[cuda13]==0.12.2`, `nvidia-cutlass-dsl==4.9.1`), isolated subprocesses comparing `PALLAX_KERNEL_BACKEND=mosaic` vs `PALLAX_KERNEL_BACKEND=cute`. Through bidirectional cross-pollination (CuTe → Mosaic `LoweringSemantics.Lane` zero-pad & on-chip warp reductions; Mosaic → CuTe SFU `ex2`/`rcp`/`rsqrt`, 1.15 KB SMEM warp-per-keypoint orientation, 2-way/4-way ILP, and `f0` register preloading), both independent compiler stacks achieved major speedups with `10⁻⁷–10⁻⁵` numerical parity across all 18 production GPU kernels.

### 1. Sceaux Castle End-to-End 5-Run Steady-State Comparison (`Inc+Poisson` & `Global+Both`)

| Stage / Metric | Pallas Mosaic GPU (med / best) | NVIDIA CuTe DSL (med / best) | Notes / Quality Parity |
| --- | :---: | :---: | --- |
| **Inc+Poisson Feature Extraction (SIFT)** | **`0.104 s`** / `0.102 s` | **`0.104 s`** / **`0.101 s`** | Tied (Global best `0.098 s`) |
| **Inc+Poisson Feature Matching** | **`0.029 s` / `0.028 s`** | **`0.029 s` / `0.028 s`** | Mosaic **33%** faster (`0.043 → 0.029 s`) via Lane Top-2 & col-argmax |
| **Inc+Poisson Geometric Verification** | `0.067 s` / `0.064 s` | **`0.064 s` / `0.063 s`** | CuTe ~4% faster |
| **Inc+Poisson Incremental SfM (incl. BA)** | `0.392 s` / `0.382 s` | **`0.382 s` / `0.376 s`** | CuTe **2%–3%** faster |
| **Inc+Poisson PatchMatch MVS** | `0.150 s` / **`0.144 s`** | **`0.146 s`** / `0.145 s` | Tied ~`0.145 s` (**80.6×** faster than Official COLMAP CUDA) |
| **Inc+Poisson Total End-to-End** | `0.907 s` / `0.871 s` | **`0.853 s` / `0.837 s`** | Both `11/11` reg, `5,503` pts, **`0.54903237 px`** reproj (`3×10⁻⁹ px` diff) |
| **Global+Both Total End-to-End** | **`0.828 s` / `0.821 s`** | `0.870 s` / `0.828 s` | Both `11/11` reg, `5,371` pts, **`0.54781992 px`** reproj (`4×10⁻⁹ px` diff) |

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

> **Key takeaway**: Cross-pollinating the two GPU backends lifted both to A100 hardware rooflines — Mosaic GPU gained **4.0×** on `local_correlation_nhwc`, **4.1×** on `mvs_propagate_planes_8nb`, **3.6×** on `match_descriptors_top2 FP16 TC` (`0.274 → 0.112 ms` host-dispatched / `0.077 ms` device-side), **3.0×** on `mvs_precompute_ref_bilateral`, and **1.9×** on `sift_dog_extrema_3d` (all verified `sm_75`-legal, benefiting Turing GPUs too); CuTe DSL gained **2×+** on `sift_orientation_hist_peaks`, **1.84×** on `local_correlation_nhwc`, **1.45–2.1×** on `match_descriptors_top2 FP16 TC`, **1.26×** on `mvs_precompute_ref_bilateral`, and **1.08–1.11×** on `mvs_eval_cost_pair`, bringing A100 Sceaux Castle E2E median latency down to **`0.853 s`** (`0.837 s` best) for `Inc+Poisson` and **`0.828 s`** (`0.821 s` best) for `Global+Both`.

---

## Benchmark 3: ETH3D `terrace` Textureless White Walls (Neural Frontend Accuracy)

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

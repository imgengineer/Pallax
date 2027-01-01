> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — outperforming official **COLMAP 4.2.1 CUDA** across every single pipeline stage on the same **NVIDIA A100 80GB PCIe** GPU (**29.5×–33.5× faster** end-to-end in steady state: breaking sub-0.8s on Inc+Poisson at **`0.797 s`** (`0.772 s` best), Global+TSDF at **`0.734 s`** (**`0.661 s`** best), and Global+Both at **`0.834 s`**; with `PLXEXEC2` BLAKE2b executable caching, manifest-driven parallel prefetching, and automatic one-shot CLI zero-prealloc, even a **fresh standalone warm-disk CLI** finishes in **`2.14–2.77 s`** run / **`3.25–4.03 s`** total shell wall-clock including Python+JAX imports — **6.1×–12.0× faster** than COLMAP 4.2.1 CUDA; and via a resident `pallax serve` (including multi-GPU `--gpus 0,1` pools) + zero-JAX `--worker` CLI client, fresh shell invocations complete in **`0.93–1.01 s`**, **25×–26× faster**).

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel` + `plgpu.mma` + TMA / Cluster) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`, **0 bytes spill** verified via `ptxas`): single-barrier zero-pad `Lane` kernels for SIFT, Sampson/H/PnP MSAC, CASPAR Schur (**1.5×–2.3× faster**), single-CTA SMEM FP64 `LDL^T` (**1.4×–4.2× faster** than cuSOLVER), and `128-bit vec4` zero-SMEM RoMa `local_corr` (**9.5×**); zero-spill Ampere/Ada `BM=64, BN=64` double-buffered `cp.async` + `plgpu.mma` Split-N fused Top-2 matcher; Hopper/Blackwell (`sm_90a`/`sm_100a`/`sm_120`) 2D TMA fused blur, RoMa local correlation, SMEM-resident bilateral MVS precompute, and 2-CTA TMA Cluster Multicast Sampson MSAC |
| **NVIDIA CuTe DSL Backend** (`cutlass.cute` + `cutlass.jax`) | [`pallax/kernels/cute/`](../../pallax/kernels/cute/), [`backend.py`](../../pallax/kernels/backend.py) | Symmetric full **CuTe DSL** backend (`sm_80+`), switchable at runtime via `PALLAX_KERNEL_BACKEND=cute` or `with pallax.kernel_backend("cute"):` with full `jax.jit`/`jax.vmap`/CUDA Graph/AD/CPU fallback parity: includes a **zero-HBM `mma.sync.m16n8k16` FP16 Tensor Core fused Top-2 matcher** (`0.0531 / 0.0930 ms` at `4096²`, **0/4096 mismatches** vs Mosaic FP32 accumulators), single-CTA SMEM FP64 `LDL^T`, 64-bit `v2` + NR1 MSAC, 5-way decoupled MLP 64-bit Quad PatchMatch MVS, and single-barrier CASPAR reductions |
| **Zero-Trace `PLXEXEC2` Cache + Parallel Manifest Prefetch** | [`exec_cache.py`](../../pallax/kernels/exec_cache.py), [`compilation.py`](../../pallax/kernels/compilation.py), [`cute/runtime.py`](../../pallax/kernels/cute/runtime.py) | Transparent `PLXEXEC2` BLAKE2b cross-process executable disk cache (~18× faster verification than SHA-256) + per-profile **concurrent background manifest deserialization** (31–32/32 hits, zero steady-state overhead) + automatic one-shot CLI zero-prealloc + CuTe ELF disk cache — slashing A100 fresh CLI total shell wall-clock to **`3.25–4.03 s`** (`run` **`2.14–2.77 s`**) |
| **Resident Warm-GPU Worker, Multi-GPU Pool & Batching** (`PallaxWorker` / `PallaxServerPool` / `pallax serve --gpus`) | [`worker.py`](../../pallax/worker.py), [`pallax/cli/`](../../pallax/cli/) | Reusable in-process `PallaxWorker` / `reconstruct_batch`, single-GPU `PallaxServer`, and multi-GPU **`PallaxServerPool`** (`pallax serve --gpus 0,1` with isolated `CUDA_VISIBLE_DEVICES` children, concurrent request load-balancing, and automatic parallel `batch` sharding); zero-JAX `--worker` CLI client (~35 ms) achieves **`0.93–1.01 s`** end-to-end |
| **BF16 Neural Frontends + Fused SDPA + Async RoMa v2** | [`runtime.py`](../../pallax/kernels/runtime.py), [`ops.py`](../../pallax/nn/ops.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | Auto-enabled cuDNN FlashAttention & **BF16 Tensor Core inference** on Ampere+ (`ALIKED`/`SuperPoint`/`LightGlue`/`DINO`/`RoMa v2` **1.67×–6.33×** kernel speedup, double-buffered async image prefetching in `DINOv3` and `RoMa v2`); full lazy imports in `pallax.pipeline` keep classical SIFT startup free of Flax |
| **Hardware GPU JPEG Decode + Async I/O & GPU TSDF Meshing** | [`gpu_decode.py`](../../pallax/data/gpu_decode.py), [`dataloader.py`](../../pallax/data/dataloader.py), [`pipeline.py`](../../pallax/pipeline.py), [`meshing.py`](../../pallax/dense/meshing.py) | Optional `nvidia-nvimgcodec` NVDEC zero-copy DLPack GPU JPEG decode + JIT GPU resize/gray (seamless OpenCV + Google Grain fallback); Stage-1 RGB reuse in undistortion, async overlap of SQLite / sparse / dense I/O & C Qhull Delaunay; plus **GPU Voxel TSDF + Marching Cubes meshing (`--mesher tsdf`, `28 ms` on A100)** |
| **Multi-Scale 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views and hypothesis pairs (`8×16` 2D CTA + `plgpu.planar_snake` + 32-bit packed SMEM weights + 64-bit bilinear quads) with coarse-to-fine `mvs.pyramid_levels=3` (**1.48× faster** and **+37%** dense points at 1600px) — **79.5× faster** end-to-end PatchMatch MVS than COLMAP CUDA on A100 (`0.148 s` vs `11.77 s`) |
| **Zero-cuSOLVER Solvers, Batch Registration & Sparse Schur BA** | [`linalg.py`](../../pallax/kernels/mosaic/linalg.py), [`sparse_schur.py`](../../pallax/solvers/bundle_adjustment/sparse_schur.py), [`ceres.py`](../../pallax/solvers/bundle_adjustment/ceres.py), [`sfm/mapper.py`](../../pallax/solvers/sfm/mapper.py) | Unrolled in-register `solve_spd_small` (`D <= 8`) + single-CTA SMEM FP64 `LDL^T` (`D <= 72`, Mosaic & CuTe, **1.4×–4.2× faster** than cuSOLVER) + fused Wave1/2/3 GPU gather/merge verification (`geometric_verification` down to **`0.039 s`**) + adaptive batch registration + **two-level SE(3) cluster preconditioner (`two_level`)** & **cuDSS / SciPy sparse-direct Schur BA (`sparse_direct`)**, bringing A100 Inc SfM to **`0.326 s`** and Global SfM to **`0.228 s`** |
| **4× Bucketing, Multi-GPU SPMD & Disk-LRU Streaming** | [`buckets.py`](../../pallax/kernels/buckets.py), [`distributed.py`](../../pallax/kernels/distributed.py), [`mvs/runner.py`](../../pallax/dense/mvs/runner.py) | Coarse 4× bucketing minimizes compiled variants; automatic `Mesh("data")` SPMD sharding across GPUs; `cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: A100 80GB End-to-End vs Official COLMAP 4.2.1 CUDA (Sceaux Castle)

Hardware & software: Same idle **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, 64-core CPU), isolated subprocesses running **Pallax** (`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`, both Pallas Mosaic GPU & NVIDIA CuTe DSL backends) head-to-head against official **COLMAP 4.2.1 CUDA** (`pycolmap-cuda12==4.2.1`, `has_cuda=True`, CUDA enabled for SIFT, exhaustive matching, and PatchMatch MVS).

Dataset & matched config: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, shared `SIMPLE_RADIAL`, `SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`, `MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | Pallax Fresh Warm Disk (Mosaic Inc / Glob) | Pallax Steady Mosaic (Inc / Glob+Both) | Pallax Steady CuTe (Inc / Glob+Both) | Official COLMAP 4.2.1 CUDA (A100, 3-run med) | A100 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Feature Extraction (SIFT)** | 0.857 s / 0.964 s | 0.112 s / 0.110 s *(best `0.095 s`)* | 0.109 s / **0.106 s** *(best `0.099 s`)* | 1.068 s *(CUDA)* | **10.1× faster** |
| **Matching + Verification (Fused Gather/Merge + Zero-HBM TC)** | 0.196 s / 0.196 s | 0.072 s / 0.073 s *(best `0.065 s`)* | 0.072 s / **0.068 s** *(best `0.066 s`)* | 0.155 s *(CUDA)* | **2.28× faster** |
| **Incremental SfM (incl. BA + Single-CTA LDL^T)** | 0.411 s / — | 0.338 s *(best `0.321 s`)* / — | **0.326 s** *(best `0.325 s`)* / — | 4.533 s *(Ceres C++)* | **13.9× faster** |
| **Global SfM (GLOMAP + Single-CTA LDL^T)** | — / 0.329 s | — / 0.229 s *(best `0.226 s`)* | — / **0.228 s** *(best `0.226 s`)* | 3.500 s *(GLOMAP C++)* | **15.4× faster** |
| **Image Undistortion (RGB cache + async export)** | 0.043 s / 0.050 s | 0.034 s / **0.033 s** | 0.034 s / **0.033 s** | 0.770 s | **23.3× faster** |
| **PatchMatch MVS (8×16 2D CTA 64b Quad)** | 0.234 s / 0.191 s | **0.148 s** / 0.149 s *(best `0.141 s`)* | 0.154 s / **0.148 s** *(best `0.144 s`)* | 11.769 s *(CUDA)* | **79.5× faster** |
| **Stereo Fusion (zero-copy GPU-resident)** | 0.056 s / 0.058 s | **0.025 s** / 0.026 s | **0.025 s** / **0.025 s** | 0.490 s | **19.6× faster** |
| **Surface Meshing (`3D cuFFT` Poisson / TSDF MC)** | 0.056 s / 0.074 s (+`0.126 s` Del) | 0.032 s / 0.035 s (+`0.154 s` Del) | **0.030 s** / 0.034 s (+`0.152 s` Del) | 6.871 s *(optimal `num_threads=8`)*† | **229× faster** *(TSDF `0.028 s` = `245×`)* |
| **Total End-to-End (Inc + Dense + Poisson)** | **2.14 s** CLI `run` *(shell wall `3.25 s`)* | **0.797 s** *(best `0.783 s`)* | **0.828 s** *(best **`0.772 s`**)* | **25.66 s** *(excl. mesh `18.79 s`)*† | **32.2× faster** *(warm `12.0×` / wall `7.89×`)* |
| **Total End-to-End (Global + Dense + Both)** | **2.38 s** CLI `run` *(shell wall `3.52 s`)* | **0.834 s** *(best **`0.804 s`**)* | **0.837 s** *(best `0.810 s`)* | **24.62 s** *(Poisson only, no Del)*† | **29.5× faster** *(warm `10.4×` / wall `7.00×`)* |
| **Total End-to-End (Global + Dense + GPU TSDF)** | **2.72 s** *(in-proc warm, 30/30 hits)* | **0.734 s** *(best **`0.661 s`**)* | **0.740 s** *(best `0.688 s`)* | **24.62 s** *(Poisson mesh)*† | **33.5× faster** *(best `37.2×`)* |

### Startup & Deployment Mode Comparison Including Warmup (A100 80GB, Sceaux Castle Full Wall-Clock)

| Execution Mode (Full Disk I/O Included) | Pallax Mosaic (Inc+P / Glob+Both) | Pallax CuTe (Inc+P / Glob+Both) | Speedup vs COLMAP 4.2.1 CUDA (`25.66 s` / `24.62 s`) |
| --- | :---: | :---: | :---: |
| **Fresh CLI Warm-Disk (`PLXEXEC2` + Manifest Prefetch, `run` time)** | **`2.141 s`** *(`2.129 s`)* / **`2.376 s`** *(`2.355 s`)* *(31–32/32 hits)* | **`2.598 s`** *(`2.565 s`)* / **`2.765 s`** *(`2.642 s`)* *(31–32/32 hits)* | **8.9×–12.0× faster** *(`25.0×–32.8×` vs default COLMAP)* |
| **Fresh CLI Warm-Disk (Total Shell Wall incl. Python+JAX)** | **`3.254 s`** *(`3.248 s`)* / **`3.519 s`** *(`3.489 s`)* | **`3.819 s`** *(`3.804 s`)* / **`4.025 s`** *(`4.006 s`)* | **6.1×–7.89× faster** *(`17.2×–21.6×` vs default COLMAP)* |
| **Multi-Scene `pallax batch` (5 scenes, 1 process incl. startup)** | **`9.54 s`** total (**`1.91 s`/scene**, steady `0.80–0.84 s`) | **`9.43 s`** total (**`1.89 s`/scene**, steady `0.83 s`) | **13.4×–13.6× faster** *(vs `5 × 25.66 s = 128.3 s`)* |
| **Resident `pallax serve` + `--worker` (Fresh Shell CLI Wall)** | **`1.014 s`** *(`0.964 s`)* / **`0.984 s`** *(`0.968 s`)* | **`0.977 s`** *(`0.970 s`)* / **`0.939 s`** *(`0.925 s`)* | **25.0×–26.3× faster** *(zero-JAX client; linear `--gpus` scaling)* |
| **In-Process Steady-State (5-run med, Inc+P / Glob+Both / Glob+TSDF)** | **`0.797 s`** / **`0.834 s`** / **`0.734 s`** | **`0.828 s`** / **`0.837 s`** / **`0.740 s`** | **29.5×–33.5× faster** *(best `0.661 s` / `37.2×`)* |

> **† Fair OpenMP Threading Note for Official COLMAP Poisson Meshing**: On this 64-core server, COLMAP's default `PoissonMeshingOptions(num_threads=-1)` suffers severe OpenMP oversubscription, regressing to **`51.16 s`** (`70.17 s` Inc / `69.12 s` Global total). To keep the comparison strictly fair without inflating speedups, we swept `num_threads ∈ {1, 4, 8, 16, 32}` (`10.77 s`, `7.12 s`, **`6.87 s`**, `7.41 s`, `8.83 s`) and report COLMAP's **optimal `num_threads=8` (`6.871 s`)** above (`benchmarks/benchmark_vs_colmap.py` also defaults to `min(cpu_count, 8)`). Even excluding meshing altogether, steady-state Pallax beats Official COLMAP (`18.79 s` Inc / `17.75 s` Global) by **23×–29×** and fresh warm-disk shell wall-clock beats it by **5.0×–5.8×**; against default `num_threads=-1`, Pallax is **84×–94× faster** in steady state and **17.2×–21.6× faster** on fresh warm-disk startup.

### Sim(3) Pose & Dense Cloud Parity vs Official COLMAP 4.2.1 CUDA (A100 80GB)

| Reconstruction | Registered | Sparse 3D Points / Reproj | Mean Rot Diff (Med / Max) | ATE RMSE (% Radius) | Dense Points / F1@1% / F1@2% vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP 4.2.1 CUDA (Inc) | 11 / 11 | 4,037 / 0.741 px | 0.000° (ref) | 0.0000 | 50,350 (ref, `R=3.814`) |
| Official COLMAP 4.2.1 CUDA (GLOMAP) | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` Incremental (Mosaic & CuTe Zero-HBM) | **11 / 11** | **5,545 (+37.4%)** / **0.5519 px** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,885–54,039** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP (Mosaic & CuTe Zero-HBM) | **11 / 11** | **5,350 (+35.3%)** / **0.5467 px** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,290–56,345** (`1.12×`) · **85.2% / 95.7%** |

> **Exact Dual-Backend Sparse Parity (Zero-HBM Tensor Core FP32 On-Chip Reduction)**: Both Pallas Mosaic GPU (`plgpu.mma`) and NVIDIA CuTe DSL (`mma.sync.m16n8k16`) now reduce Top-2 + mutual cross-checks directly from FP32 Tensor Core accumulators without materializing or FP16-truncating the similarity matrix in HBM (**0/4096 index mismatches** vs exact FP32 reference). Consequently, both backends now produce **identical** Sceaux Castle sparse models (**5,545** Inc pts / `0.5519 px`, **5,350** Global pts / `0.5467 px`). Warm-disk exec cache, resident worker, multi-GPU pools, and batch modes preserve 100% lossless parity with cold runs.

---

## Benchmark 2: A100 80GB Dual GPU Kernel Cross-Verification & Co-Optimization (Pallas Mosaic GPU vs NVIDIA CuTe DSL)

Environment: Same idle **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, `jax[cuda13]==0.12.2`, `nvidia-cutlass-dsl==4.9.1`), isolated subprocesses comparing `PALLAX_KERNEL_BACKEND=mosaic` vs `PALLAX_KERNEL_BACKEND=cute`. Following the P0–P3 optimization pass (single-CTA SMEM FP64 `LDL^T`, zero-HBM CuTe `mma.sync.m16n8k16` Top-2 matcher, fused GPU Wave1/2/3 verification gather/merge, GPU voxel TSDF meshing, and Hopper/Blackwell TMA+Cluster kernels), **both backends match bit-accurately on sparse reconstruction and run end-to-end in `0.73–0.83 s`**.

### 1. Sceaux Castle End-to-End 5-Run Steady-State Comparison (`Inc+Poisson`, `Global+Both` & `Global+TSDF`)

| Stage / Metric | Pallas Mosaic GPU (med / best) | NVIDIA CuTe DSL (med / best) | Notes / Quality Parity |
| --- | :---: | :---: | --- |
| **Feature Extraction (SIFT)** | `0.110 s` / **`0.095 s`** | **`0.106 s`** / `0.099 s` | Tied (`0/11` byte diffs on `descriptors`) |
| **Feature Matching (Zero-HBM FP16 TC)** | `0.031 s` / **`0.026 s`** | **`0.029 s`** / `0.027 s` | Both zero-HBM (`0/4096` mismatches) |
| **Geometric Verification (Fused GPU Gather/Merge)** | `0.041 s` / **`0.038 s`** | **`0.039 s`** / `0.039 s` | **-38%** faster (`0.063–0.071 → 0.039–0.041 s`) |
| **Incremental SfM (Single-CTA LDL^T + Batch Reg)** | `0.338 s` / **`0.321 s`** | **`0.326 s`** / `0.325 s` | **-11.8%** faster (`0.383 → 0.338 s`, `5,545` pts) |
| **Global SfM (GLOMAP + Single-CTA LDL^T)** | `0.229 s` / **`0.226 s`** | **`0.228 s`** / **`0.226 s`** | Exact dual-backend match (`5,350` pts / `0.5467 px`) |
| **PatchMatch MVS (8×16 2D CTA Quad)** | **`0.148 s`** (`0.141 s`) | **`0.148 s`** (`0.144 s`) | Tied (3-level 1600px multi-scale **1.48×** faster) |
| **Inc+Poisson Total End-to-End** | **`0.797 s`** / `0.783 s` | `0.828 s` / **`0.772 s`** | **First sub-0.80 s Inc+Poisson** (Mosaic `-65 ms`) |
| **Global+Both Total End-to-End** | **`0.834 s`** / **`0.804 s`** | `0.837 s` / `0.810 s` | Includes both Poisson + Delaunay (`Del` `0.152 s`) |
| **Global+TSDF Total End-to-End (`--mesher tsdf`)** | **`0.734 s`** / **`0.661 s`** | `0.740 s` / `0.688 s` | GPU Voxel TSDF + MC in **`0.028 s`** (~82K faces) |

### 2. Per-Kernel Head-to-Head Microbenchmarks (All 19 GPU Kernel Families, A100 80GB All-Leaves `fori_loop`)

| GPU Kernel | Problem Shape | Mosaic GPU (`ptxas` spill) | CuTe DSL | Device `M/C` | Rel Diff `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | **`0.0233 ms`** *(0 B)* | `0.0236 ms` | **0.99×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | **`0.0474 ms`** *(0 B)* | `0.0486 ms` | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | **`0.0172 ms`** *(0 B)* | `0.0173 ms` | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | **`0.0322 ms`** *(0 B)* | `0.0334 ms` | **0.96×** | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | **`0.0134 ms`** *(0 B)* | `0.0157 ms` | **0.85×** | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | **`0.0163 ms`** *(0 B)* | `0.0171 ms` | **0.95×** | `0.00e+00` |
| `match_descriptors_top2` (FP32, `cross=T`) | `4096×4096×128` | **`0.3507 ms`** *(0 B)* | `0.3592 ms` | **0.98×** | `0.00e+00` |
| `match_descriptors_top2` (FP16 TC, `cross=T`) | `4096×4096×128` | **`0.0918 ms`** *(0 B, `plgpu.mma`)* | `0.0930 ms` *(was `0.1108`, zero-HBM)* | **0.99×** | **`0.00e+00`** *(0/4096)* |
| `match_descriptors_top2` (FP16 TC, `cross=F`) | `4096×4096×128` | `0.0552 ms` *(0 B, `plgpu.mma`)* | **`0.0531 ms`** *(was `0.0763`, zero-HBM)* | `1.04×` | **`0.00e+00`** *(0/4096)* |
| `match_descriptors_top2` (FP16 TC, `cross=T`) | `8192×8192×128` | **`0.2584 ms`** *(0 B, `plgpu.mma`)* | `0.2878 ms` *(was `0.3728`, zero-HBM)* | **0.90×** | **`0.00e+00`** *(0/8192)* |
| `match_descriptors_top2` (FP16 TC, `cross=F`) | `8192×8192×128` | **`0.1457 ms`** *(0 B, `plgpu.mma`)* | `0.1550 ms` *(was `0.2552`, zero-HBM)* | **0.94×** | **`0.00e+00`** *(0/8192)* |
| `pnp_msac_scores` | `1024×1024` | **`0.0176 ms`** *(0 B)* | `0.0183 ms` | **0.96×** | `0.00e+00` |
| `local_correlation_nhwc` (RoMa v2) | `2×64×64×128, r=3` | **`0.0739 ms`** *(0 B)* | `0.0750 ms` | **0.99×** | `1.69e-07` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` / `1803×2400, r=5` | **`0.0414 ms`** / **`1.80 ms`** *(0 B)* | `0.0425 ms` / `1.86 ms` | **0.97×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | **`0.0334 ms`** *(0 B)* | **`0.0334 ms`** | **1.00×** | `2.38e-07` |
| `mvs_eval_cost_pair` (photo, `r=2`) | `532×400, S=8, k=4` | `0.4055 ms` *(0 B)* | **`0.3780 ms`** | `1.07×` | `3.25e-05` |
| `mvs_eval_cost_pair` (geom, `r=2`) | `532×400, S=8, k=4` | **`0.4283 ms`** *(0 B)* | `0.4343 ms` | **0.99×** | `3.15e-05` |
| `mvs_eval_cost_pair` (photo, `r=5` 11×11 `coop_dual`) | `1803×1200, S=20, k=4` | `36.84 ms` *(0 B, 30.25 KB SMEM)* | **`35.19 ms`** *(298B taps/s)* | `1.05×` | `1.56e-05` |
| `mvs_eval_cost_pair` (geom, `r=5` 11×11 `coop_dual`) | `1803×1200, S=20, k=4` | `37.87 ms` *(0 B, 30.25 KB SMEM)* | **`36.42 ms`** *(2D snake + 4-MLP)* | `1.04×` | `1.56e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | **`0.0140 ms`** *(0 B)* | `0.0146 ms` | **0.96×** | `1.63e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | **`0.0133 ms`** *(0 B)* | `0.0134 ms` | **1.00×** | `1.68e-07` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.0112 ms`** *(0 B)* | `0.0126 ms` | **0.89×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.0110 ms`** *(0 B)* | `0.0127 ms` | **0.87×** | `1.59e-07` |
| `ldlt_solve_f64` (50-iter loop, `D=16 / 48 / 66`) | `D×D` FP64 SPD | **`0.78 / 2.39 / 4.01 ms`** *(vs cuSOLVER `3.28 / 3.66 / 5.66 ms`)* | `1.00 / 2.54 / 4.08 ms` | **0.78–0.98×** | `< 1e-14` |

### 3. COLMAP 4.2.1 `Quality::HIGH` Default High-Resolution Dense End-to-End (A100 80GB, Sceaux Castle)

Zero-override default `PipelineConfig()` (`SIFT max_image_size=3200, max_num_features=8192`; `MVS max_image_size=2400 → 2400×1803`, `window_radius=5` 11×11, `window_step=1`, `num_iterations=5`, `num_src_images=20`, `geom_consistency=True (w=0.3, max=3.0)`, `ncc_sigma_color=0.2`, `ncc_sigma_spatial=-1 → 5.0`; `Fusion min_num_consistent=4` i.e. 5 total views incl. ref, `max_reproj_error=2.0`, `max_depth_error=0.01`, `max_normal_error_deg=10.0`, `min_triangulation_angle_deg=3.0`):

| Metric (Sceaux Castle `11 × 2832×2128 → 2400×1803`) | Pallas Mosaic GPU (steady) | NVIDIA CuTe DSL (steady) | Notes |
| --- | :---: | :---: | --- |
| **Sparse SfM (SIFT + Match + Verify + Inc SfM)** | `1.05 s` (`6,411` pts / `0.381 px`) | **`0.85 s`** (`6,411` pts / `0.381 px`) | Exact 11/11 dual-backend sparse parity |
| **Image Undistortion (`2400×1803`)** | **`0.312 s`** | `0.331 s` | Reuses Stage-1 decoded RGBs |
| **PatchMatch MVS (`r=5` 11×11 `coop_dual` + 4-MLP)** | `13.76 s` | **`12.35 s`** | Zero XLA fallback; matching per-view median cost |
| **Stereo Fusion (`min_num_consistent=4` = 5 views)** | **`0.897 s`** (`982,284` pts) | `0.899 s` (**`982,777` pts**) | Mean `6.45` consistent source views (`7.45` total) |
| **Poisson Meshing** | **`0.122 s`** (`79,568` faces) | `0.126 s` (`79,564` faces) | `60.6K` vertices |
| **Total End-to-End (incl. ~1 GB dense maps & PLY write)** | `24.99 s` *(compute `16.14 s`)* | **`20.71 s`** *(compute **`14.56 s`**)* | Out-of-the-box ~1M clean high-res dense points |

> **† Zero-DCE All-Leaves Methodology & Precision Note**: The device-side `jax.lax.fori_loop` harness sums every non-None output leaf to prevent XLA dead-code elimination. On FP16 descriptor matching, both Mosaic GPU (`plgpu.mma`) and CuTe DSL (`mma.sync.m16n8k16`) now reduce directly from FP32 Tensor Core accumulators without HBM truncation (**`0.00e+00`** diff between backends and **`0/4096`** index mismatches vs exact FP32). All Mosaic GPU kernels report **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** under `MOSAIC_GPU_DUMP_PTXAS=1`, all `Lane` kernels remain strictly `sm_75`-legal, and all 4 new Hopper/Blackwell TMA & Cluster Multicast kernels verify clean lowering on `(9,0)`/`(10,0)`/`(12,0)` and zero races under `InterpretGPUParams(detect_races=True)`.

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
- For multi-scene production workloads, use `pallax batch` or a resident `pallax serve --socket /tmp/pallax.sock` + zero-JAX `pallax reconstruct --worker /tmp/pallax.sock` client to keep per-scene wall-clock at **`0.85–1.01 s`**.
- Reuse a persistent `PALLAX_XLA_CACHE_DIR` across runs: GPU runs automatically enable the persistent compiled-executable disk cache (`exec_v1`) and CuTe ELF disk cache (`cute_elf_v1`) to bypass Python tracing and MLIR/CuTe lowering (opt out with `PALLAX_EXEC_CACHE=0` / `PALLAX_CUTE_CACHE=0`), and optionally export `.jaxaot` bundles via `pallax export-aot`.
- On 80 GB GPUs (e.g., A100/H100) running short one-off CLI invocations, setting `XLA_PYTHON_CLIENT_PREALLOCATE=false` avoids ~0.58 s of 60 GB BFC preallocation overhead (dropping total shell wall-clock to `3.84 s`); it is also recommended on 15–16 GB GPUs (e.g., Tesla T4) when running neural frontends or dense MVS.
- Keep `RoMaV2Config.use_fp16_tc=False` on Turing T4 (measured **1.65× faster** in FP32 on the 24-layer DINOv3 ViT-L backbone: `329.6 ms/pair` vs `543.6 ms/pair`).
- Set `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` for large scenes (> 200 views) to enable Disk-LRU streaming.

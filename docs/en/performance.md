> **Language / 语言**: [简体中文](../performance.md) | **English** · [Docs Home](index.md)

# Performance & Benchmarks

`pallax` is engineered from the ground up for native JAX, Flax NNX, and NVIDIA CUDA throughput — outperforming official **COLMAP 4.2.1 CUDA** across every single pipeline stage on the same **NVIDIA A100 80GB PCIe** GPU (**28.9×–30.8× faster** end-to-end in steady state, breaking sub-0.8s on Global+Both at **`0.799 s`**; with persistent compiled-executable & CuTe ELF disk caches, even a **fresh standalone warm-disk process** finishes in **`3.14–3.66 s`** run / **`4.48–5.00 s`** total shell wall-clock including Python+JAX imports — **5.1×–8.1× faster** than COLMAP 4.2.1 CUDA; and via a resident `pallax serve` + zero-JAX `--worker` CLI client, fresh shell invocations complete in **`0.93–1.01 s`**, **25×–26× faster**).

---

## Core JAX-CUDA Acceleration Architecture

| Optimization | Module(s) | Benefit |
| --- | --- | --- |
| **Pallas Mosaic GPU Kernels** (`plgpu.kernel` + `plgpu.mma`) | [`pallax/kernels/mosaic/`](../../pallax/kernels/mosaic/) | Custom CUDA kernels replacing Triton (`sm_75`–`sm_120`, **0 bytes spill** verified via `ptxas` across all 18 kernels): single-barrier zero-pad `Lane` kernels for SIFT, Sampson/H/PnP MSAC, CASPAR Schur (**1.5×–2.3× faster**), and `128-bit vec4` zero-SMEM RoMa `local_corr` (**9.5×**); zero-spill Ampere/Ada `BM=64, BN=64` double-buffered `cp.async` + `plgpu.mma` Split-N fused Top-2 matcher (**1.35×–1.75× faster** than cuBLAS+Lane with **0/4096** FP32-reference index mismatches); Hopper/Blackwell grouped TMA stores & double-buffered K-loops |
| **NVIDIA CuTe DSL Backend** (`cutlass.cute` + `cutlass.jax`) | [`pallax/kernels/cute/`](../../pallax/kernels/cute/), [`backend.py`](../../pallax/kernels/backend.py) | Symmetric full 18-kernel **CuTe DSL** backend (`sm_80+`), switchable at runtime via `PALLAX_KERNEL_BACKEND=cute` or `with pallax.kernel_backend("cute"):` with full `jax.jit`/`jax.vmap`/CUDA Graph/AD/CPU fallback parity: explicit row-major bank-conflict-free SMEM, 64-bit `v2` read-only loads + NR1 reciprocal MSAC, register Top-4 & 5-way decoupled MLP 64-bit Quad PatchMatch MVS, warp-butterfly Top-2 matching, and single-barrier CASPAR reductions |
| **Zero-Trace Executable Disk Cache + CuTe ELF Disk Cache** | [`exec_cache.py`](../../pallax/kernels/exec_cache.py), [`compilation.py`](../../pallax/kernels/compilation.py), [`cute/runtime.py`](../../pallax/kernels/cute/runtime.py) | Transparent `jax.experimental.serialize_executable` cross-process disk caching inside `@pallax_jit` (embedding Mosaic GPU kernels & CuTe FFI ELF cubins, SHA-256 self-validated & keyed on source/backend/device/dtype/static signature) plus persistent CuTe ELF disk caching and runtime probe caching — bypasses ~10–20 s of Python→Jaxpr tracing & MLIR/CuTe lowering, slashing A100 warm-disk latency to **`3.14–3.66 s`** (**4.2×–6.3× faster**, opt-out via `PALLAX_EXEC_CACHE=0`) |
| **Resident Warm-GPU Worker & Multi-Scene Batching** (`PallaxWorker` / `pallax serve` / `pallax batch`) | [`worker.py`](../../pallax/worker.py), [`pallax/cli/`](../../pallax/cli/) | Reusable in-process `PallaxWorker` / `reconstruct_batch` and Unix-socket / `--stdio` JSONL `PallaxServer`; `pallax reconstruct --worker SOCK` imports zero JAX/NumPy (~35 ms client), achieving **`0.93–1.01 s`** end-to-end from fresh shell commands; `pallax batch` reconstructs 5 scenes in one warmed process in **`9.43–9.54 s`** (`1.89 s/scene` amortized, `0.85 s/scene` steady) |
| **Fused SDPA Attention** (`jax.nn.dot_product_attention`) | [`runtime.py`](../../pallax/kernels/runtime.py), [`dino.py`](../../pallax/nn/dino.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/) | Native `(B, T, N, H)` layout avoids 4 transposes per layer; auto-enables cuDNN FlashAttention on Ampere+ and XLA SDPA on Turing/CPU |
| **True Batched Neural Frontends & Lazy Imports** | [`superpoint.py`](../../pallax/nn/superpoint.py), [`aliked.py`](../../pallax/nn/aliked.py), [`lightglue.py`](../../pallax/nn/lightglue.py), [`romav2/`](../../pallax/nn/romav2/), [`pipeline.py`](../../pallax/pipeline.py) | `LightGlue` `match_pairs_gpu(batch_size=8)`, batched `ALIKED`/`SuperPoint`, batched `RoMaV2JAX` encoding/matching; lazy neural imports in `pallax.pipeline` (classical SIFT startup skips Flax completely), NumPy `lexsort` stratified sampling, and integer-hashed track merging |
| **Full-Pipeline Async I/O Overlap & Decode Reuse** | [`pipeline.py`](../../pallax/pipeline.py), [`undistort.py`](../../pallax/geometry/undistort.py), [`meshing.py`](../../pallax/dense/meshing.py), [`colmap.py`](../../pallax/io/colmap.py) | Reuses Stage-1 decoded RGBs in Stage-5 undistortion (with tail-bucket reuse avoiding duplicate compiles) and `sparse/0/points3D.{bin,ply}` via `shutil.copyfile`; overlaps SQLite `database.db` writes with sparse SfM, sparse & undistorted exports with GPU PatchMatch MVS, dense map writes with GPU Poisson meshing, and GIL-free C Qhull Delaunay prep with dense I/O & Poisson |
| **KDA-Optimized 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../../pallax/kernels/mosaic/mvs.py), [`mosaic/runtime.py`](../../pallax/kernels/mosaic/runtime.py), [`pallax/dense/mvs/`](../../pallax/dense/mvs/) | Single `LoweringSemantics.Lane` kernel fusing all `S` source views and hypothesis pairs (`8×16` 2D CTA + `plgpu.planar_snake` 2D CTA swizzling for 32B sector coalescing + 8-row L1 patch reuse, 32-bit packed SMEM bilateral weights, 8-byte `ld.global.nc.v2.u32` bilinear quads, deferred geom camera & coordinate loads, 0 register spills, exact IEEE `mul+add` border parity) — **81.7× faster** end-to-end PatchMatch MVS than official COLMAP CUDA on A100 (`0.144 s` vs `11.77 s`) |
| **Zero-cuSOLVER Tiny Solvers, Striped FP64 Scatters & SIFT Unroll** | [`se3.py`](../../pallax/geometry/se3.py), [`pnp.py`](../../pallax/geometry/pnp.py), [`two_view/`](../../pallax/geometry/two_view/), [`bundle_adjustment/ceres.py`](../../pallax/solvers/bundle_adjustment/ceres.py), [`global_sfm/`](../../pallax/solvers/global_sfm/), [`sift.py`](../../pallax/features/sift.py) | Unrolled in-register `solve_spd_small` (`LDL^T` replacing 5×5/6×6/9×9 cuSOLVER — **4.8× faster** standalone and fused into XLA LM loops) + closed-form 3×3 cofactor P3P Newton polish; pure-JAX Householder QR + 3×3 Jacobi SVD (**28.4×** 8-pt `E`, **6.5×** 4-pt `H`); full-path adaptive striped FP64 scatters across Ceres BA & GLOMAP (**5.63× faster** `W_Vinv_gp`), bringing A100 Inc SfM to **`0.366 s`** and Global SfM to **`0.203 s`**; unrolled 4×4 SIFT compare-select |
| **Matrix-Free JVP/VJP & CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../../pallax/solvers/bundle_adjustment/) | Eliminates `(M, 2, 6)` and `(M, 2, 15)` Jacobian allocations (~7× less peak VRAM) with `< 1e-4 px` parity vs Cholesky; plus COLMAP 4.2 `caspar` GPU PCG backend |
| **4× Bucketing, Multi-GPU SPMD & Disk-LRU Streaming** | [`buckets.py`](../../pallax/kernels/buckets.py), [`distributed.py`](../../pallax/kernels/distributed.py), [`mvs/runner.py`](../../pallax/dense/mvs/runner.py) | Coarse 4× bucketing minimizes compiled variants; automatic `Mesh("data")` SPMD sharding across GPUs; `cache_size_gb` bounds RAM/VRAM on 500+ view dense reconstructions |

---

## Benchmark 1: A100 80GB End-to-End vs Official COLMAP 4.2.1 CUDA (Sceaux Castle)

Hardware & software: Same idle **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, 64-core CPU), isolated subprocesses running **Pallax** (`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`, both Pallas Mosaic GPU & NVIDIA CuTe DSL backends) head-to-head against official **COLMAP 4.2.1 CUDA** (`pycolmap-cuda12==4.2.1`, `has_cuda=True`, CUDA enabled for SIFT, exhaustive matching, and PatchMatch MVS).

Dataset & matched config: OpenMVG **Sceaux Castle** (`11 × 2832×2128` DSLR, shared `SIMPLE_RADIAL`, `SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`, `MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`). Reproducible script: [`benchmarks/benchmark_vs_colmap.py`](../../benchmarks/benchmark_vs_colmap.py).

| Pipeline Stage | Pallax Fresh Warm Disk (Mosaic Inc / Glob) | Pallax Steady Mosaic (Inc / Glob+Both) | Pallax Steady CuTe (Inc / Glob+Both) | Official COLMAP 4.2.1 CUDA (A100, 3-run med) | A100 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Feature Extraction (SIFT)** | 0.896 s / 0.903 s | 0.104 s / **0.103 s** *(best `0.094 s`)* | **0.103 s** / **0.103 s** *(best `0.095 s`)* | 1.068 s *(CUDA)* | **10.4× faster** |
| **Matching + Verification** | 0.480 s / 0.485 s | 0.102 s / **0.093 s** *(best `0.088 s`)* | 0.098 s / **0.093 s** *(best `0.089 s`)* | 0.155 s *(CUDA)* | **1.67× faster** |
| **Incremental SfM (incl. BA)** | 0.649 s / — | 0.383 s *(best `0.374 s`)* / — | **0.366 s** *(best `0.359 s`)* / — | 4.533 s *(Ceres C++)* | **12.4× faster** |
| **Global SfM (GLOMAP)** | — / 0.445 s | — / 0.234 s *(best `0.223 s`)* | — / **0.203 s** *(best `0.203 s`)* | 3.500 s *(GLOMAP C++)* | **17.2× faster** |
| **Image Undistortion (RGB cache + async export)** | 0.051 s / 0.046 s | 0.027 s / **0.024 s** *(best `0.021 s`)* | **0.024 s** / **0.024 s** | 0.770 s | **32.1× faster** |
| **PatchMatch MVS (8×16 2D CTA 64b Quad)** | 0.327 s / 0.321 s | 0.153 s / **0.144 s** *(best `0.142 s`)* | 0.147 s / **0.144 s** | 11.769 s *(CUDA)* | **81.7× faster** |
| **Stereo Fusion (zero-copy GPU-resident)** | 0.082 s / 0.083 s | 0.026 s / **0.025 s** | **0.025 s** / **0.025 s** | 0.490 s | **19.6× faster** |
| **Poisson Meshing (`3D cuFFT`)** | 0.102 s / 0.116 s (+`0.105 s` Del) | 0.031 s / 0.035 s (+`0.162 s` Del) | **0.030 s** / 0.035 s (+`0.161 s` Del) | 6.871 s *(optimal `num_threads=8`)*† | **229× faster** *(`1,705×` vs default)* |
| **Total End-to-End (Inc + Dense + Poisson)** | **3.15 s** *(shell wall `4.49 s`, cold `68.4 s`)* | **0.862 s** *(best `0.856 s`)* | **0.837 s** *(best `0.821 s`)* | **25.66 s** *(excl. mesh `18.79 s`)*† | **30.7× faster** *(warm disk `8.15×` / wall `5.71×`)* |
| **Total End-to-End (Global + Dense + Both)** | **3.14 s** *(shell wall `4.48 s`, Poisson+Del)* | **0.852 s** *(best `0.825 s`)* | **0.799 s** *(best `0.790 s`)* | **24.62 s** *(Poisson only, no Del)*† | **30.8× faster** *(warm disk `7.84×` / wall `5.50×`)* |

### Startup & Deployment Mode Comparison Including Warmup (A100 80GB, Sceaux Castle Full Wall-Clock)

| Execution Mode (Full Disk I/O Included) | Pallax Mosaic (Inc+P / Glob+Both) | Pallax CuTe (Inc+P / Glob+Both) | Speedup vs COLMAP 4.2.1 CUDA (`25.66 s` / `24.62 s`) |
| --- | :---: | :---: | :---: |
| **Fresh Process Warm-Disk (Pipeline `run` time)** | **`3.149 s`** / **`3.142 s`** *(27–28/28 hits)* | **`3.659 s`** / **`3.482 s`** *(27/27 hits)* | **7.0×–8.1× faster** *(`19.2×–22.3×` vs default COLMAP)* |
| **Fresh Process Warm-Disk (Total Shell Wall incl. Python+JAX)** | **`4.490 s`** / **`4.476 s`** *(`3.84 s` w/o prealloc)* | **`4.998 s`** / **`4.786 s`** *(best `4.777 s`)* | **5.1×–5.7× faster** *(`14.0×–15.6×` vs default COLMAP)* |
| **Multi-Scene `pallax batch` (5 scenes, 1 process incl. startup)** | **`9.54 s`** total (**`1.91 s`/scene**, steady `0.84–0.89 s`) | **`9.43 s`** total (**`1.89 s`/scene**, steady `0.85 s`) | **13.4×–13.6× faster** *(vs `5 × 25.66 s = 128.3 s`)* |
| **Resident `pallax serve` + `--worker` (Fresh Shell CLI Wall)** | **`1.014 s`** *(`0.964 s`)* / **`0.984 s`** *(`0.968 s`)* | **`0.977 s`** *(`0.970 s`)* / **`0.939 s`** *(`0.925 s`)* | **25.0×–26.3× faster** *(zero-JAX client)* |
| **In-Process `PallaxWorker` Steady-State (5-run median)** | **`0.866 s`** *(`0.859 s`)* / **`0.855 s`** *(`0.822 s`)* | **`0.863 s`** *(`0.846 s`)* / **`0.846 s`** *(`0.816 s`)* | **28.8×–29.7× faster** *(best kernel steady `0.790 s` / `30.8×`)* |

> **† Fair OpenMP Threading Note for Official COLMAP Poisson Meshing**: On this 64-core server, COLMAP's default `PoissonMeshingOptions(num_threads=-1)` suffers severe OpenMP oversubscription, regressing to **`51.16 s`** (`70.17 s` Inc / `69.12 s` Global total). To keep the comparison strictly fair without inflating speedups, we swept `num_threads ∈ {1, 4, 8, 16, 32}` (`10.77 s`, `7.12 s`, **`6.87 s`**, `7.41 s`, `8.83 s`) and report COLMAP's **optimal `num_threads=8` (`6.871 s`)** above (`benchmarks/benchmark_vs_colmap.py` also defaults to `min(cpu_count, 8)`). Even excluding meshing altogether, steady-state Pallax beats Official COLMAP (`18.79 s` Inc / `17.75 s` Global) by **23×–29×** and fresh warm-disk shell wall-clock beats it by **3.8×–4.2×**; against default `num_threads=-1`, Pallax is **83.8×–86.5× faster** in steady state and **14.0×–15.6× faster** on fresh warm-disk startup.

### Sim(3) Pose & Dense Cloud Parity vs Official COLMAP 4.2.1 CUDA (A100 80GB)

| Reconstruction | Registered | Sparse 3D Points / Reproj | Mean Rot Diff (Med / Max) | ATE RMSE (% Radius) | Dense Points / F1@1% / F1@2% vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| Official COLMAP 4.2.1 CUDA (Inc) | 11 / 11 | 4,037 / 0.741 px | 0.000° (ref) | 0.0000 | 50,350 (ref, `R=3.814`) |
| Official COLMAP 4.2.1 CUDA (GLOMAP) | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` Incremental (CuTe / Mosaic `plgpu.mma`) | **11 / 11** | **5,503 / 5,543 (+36%–37%)** / **0.549 / 0.552 px** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,661–54,151** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP (CuTe / Mosaic `plgpu.mma`) | **11 / 11** | **5,371 / 5,350 (+35%–36%)** / **0.548 / 0.547 px** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,136–56,269** (`1.12×`) · **85.2% / 95.7%** |

> **Dual-Backend Parity & On-Chip FP32 Tensor Core Precision**: Across all 18 GPU kernels, both backends agree within `0.00e+00`–`3.25e-05`. For `4096×4096` FP16 descriptor matching, Mosaic GPU's fused Ampere `plgpu.mma` kernel reduces directly from FP32 accumulators in registers without materializing or truncating the similarity matrix to FP16 — achieving **0/4096 index mismatches** and **`3.87e-07`** max error vs an exact FP32 reference (**315× more accurate** than CuTe's FP16-truncated `cuBLAS` buffer, which shows `1.22e-04` error and `11/4096` tie flips), yielding **+40** additional Incremental 3D points (`5,543` vs `5,503`) and lower Global reprojection error (`0.5467 px`). CuTe stays 10-digit bit-exact with previous verified parity (`5,503` / `5,371`, `0.54903237 px`). Warm-disk exec cache, resident worker, and batch modes preserve 100% lossless parity with cold runs.

---

## Benchmark 2: A100 80GB Dual GPU Kernel Cross-Verification & Co-Optimization (Pallas Mosaic GPU vs NVIDIA CuTe DSL)

Environment: Same idle **NVIDIA A100 80GB PCIe** (`sm_80`, CUDA 13.5, `jax[cuda13]==0.12.2`, `nvidia-cutlass-dsl==4.9.1`), isolated subprocesses comparing `PALLAX_KERNEL_BACKEND=mosaic` vs `PALLAX_KERNEL_BACKEND=cute`. Combining bidirectional cross-pollination with advanced Pallas Mosaic GPU features (single-barrier zero-pad `Lane` kernels, 128-bit `vec4` zero-SMEM RoMa `local_corr`, zero-spill Ampere `plgpu.mma` Split-N matcher, `plgpu.planar_snake` 2D CTA swizzling, 64-bit `v2` + NR1 MSAC, zero-cuSOLVER unrolled `LDL^T`, and full-path striped FP64 scatters), **all 18 Mosaic GPU kernels verify `0 bytes spill` in `ptxas`, Mosaic ties or beats CuTe on 17/18 kernels**, and both backends run end-to-end in the ~`0.8 s` range.

### 1. Sceaux Castle End-to-End 5-Run Steady-State Comparison (`Inc+Poisson` & `Global+Both`)

| Stage / Metric | Pallas Mosaic GPU (med / best) | NVIDIA CuTe DSL (med / best) | Notes / Quality Parity |
| --- | :---: | :---: | --- |
| **Inc+Poisson Feature Extraction (SIFT)** | `0.104 s` / **`0.094 s`** | **`0.103 s`** / `0.095 s` | Tied (`0/11` byte diffs on `descriptors`) |
| **Inc+Poisson Feature Matching** | `0.031 s` / **`0.028 s`** | **`0.030 s`** / **`0.028 s`** | Global best **`0.026 s`** (Mosaic) |
| **Inc+Poisson Geometric Verification** | `0.071 s` / `0.068 s` | **`0.068 s`** / **`0.061 s`** | Global tied at **`0.063 s`** |
| **Inc+Poisson Incremental SfM (incl. BA)** | `0.383 s` / `0.374 s` | **`0.366 s` / `0.359 s`** | **-4.2%** faster via striped `W_Vinv_gp` + zero-cuSOLVER PnP/5-DoF |
| **Global+Both Global SfM (GLOMAP)** | `0.234 s` / `0.223 s` | **`0.203 s` / `0.203 s`** | **-3.3%** faster via full-path striped GLOMAP scatters |
| **PatchMatch MVS (Global / Inc)** | **`0.144 s`** (`0.142 s`) / `0.153 s` | **`0.144 s`** / **`0.147 s`** | Tied at **`0.144 s`** (**81.7×** faster than Official COLMAP CUDA) |
| **Inc+Poisson Total End-to-End** | **`0.862 s`** / `0.856 s` | **`0.837 s` / `0.821 s`** | Mosaic **-45 ms** (`0.907 → 0.862 s`), warm disk **-1.49 s** (`15.35 → 13.86 s`) |
| **Global+Both Total End-to-End** | `0.852 s` / `0.825 s` | **`0.799 s` / `0.790 s`** | CuTe breaks **sub-0.80 s** (incl. both Poisson + Delaunay meshes) |

### 2. Per-Kernel Head-to-Head Microbenchmarks (All 18 Production GPU Kernels, A100 80GB All-Leaves `fori_loop`)

| GPU Kernel | Problem Shape | Mosaic GPU (`ptxas` spill) | CuTe DSL | Device `M/C` | Rel Diff `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | **`0.0233 ms`** *(0 B)* | `0.0236 ms` | **0.99×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | **`0.0474 ms`** *(0 B)* | `0.0486 ms` | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | **`0.0172 ms`** *(0 B)* | `0.0173 ms` | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | **`0.0322 ms`** *(0 B, was `0.039`)* | `0.0334 ms` | **0.96×** | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | **`0.0134 ms`** *(0 B, was `0.020`)* | `0.0157 ms` | **0.85×** | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | **`0.0163 ms`** *(0 B, was `0.019`)* | `0.0171 ms` | **0.95×** | `0.00e+00` |
| `match_descriptors_top2` (FP32, `cross=T`) | `4096×4096×128` | **`0.3507 ms`** *(0 B)* | `0.3592 ms` | **0.98×** | `0.00e+00` |
| `match_descriptors_top2` (FP16 TC, `cross=T`) | `4096×4096×128` | **`0.0818 ms`** *(0 B, `plgpu.mma`)* | `0.1108 ms` | **0.74×** | `3.87e-07`† *(0/4096)* |
| `match_descriptors_top2` (FP16 TC, `cross=F`) | `4096×4096×128` | **`0.0487 ms`** *(0 B, `plgpu.mma`)* | `0.0763 ms` | **0.64×** | `3.87e-07`† *(0/4096)* |
| `match_descriptors_top2` (FP16 TC, `cross=T`) | `8192×8192×128` | **`0.2584 ms`** *(0 B, `plgpu.mma`)* | `0.3728 ms` | **0.69×** | — |
| `match_descriptors_top2` (FP16 TC, `cross=F`) | `8192×8192×128` | **`0.1457 ms`** *(0 B, `plgpu.mma`)* | `0.2552 ms` | **0.57×** | — |
| `pnp_msac_scores` | `1024×1024` | **`0.0176 ms`** *(0 B, was `0.021`)* | `0.0183 ms` *(was `0.020`)* | **0.96×** | `0.00e+00` |
| `local_correlation_nhwc` (RoMa v2) | `2×64×64×128, r=3` | **`0.0739 ms`** *(0 B, was `0.090`)* | `0.0750 ms` | **0.99×** | `1.69e-07` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` | **`0.0414 ms`** *(0 B)* | `0.0425 ms` | **0.97×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | **`0.0334 ms`** *(0 B)* | **`0.0334 ms`** | **1.00×** | `2.38e-07` |
| `mvs_eval_cost_pair` (photo) | `532×400, S=8, k=4` | `0.4055 ms` *(0 B)* | **`0.3780 ms`** | `1.07×` | `3.25e-05` |
| `mvs_eval_cost_pair` (geom) | `532×400, S=8, k=4` | **`0.4283 ms`** *(0 B)* | `0.4343 ms` | **0.99×** | `3.15e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | **`0.0140 ms`** *(0 B, was `0.022`)* | `0.0146 ms` | **0.96×** | `1.63e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | **`0.0133 ms`** *(0 B, was `0.030`)* | `0.0134 ms` | **1.00×** | `1.68e-07` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.0112 ms`** *(0 B)* | `0.0126 ms` | **0.89×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.0110 ms`** *(0 B, was `0.012`)* | `0.0127 ms` | **0.87×** | `1.59e-07` |

> **† Zero-DCE All-Leaves Methodology & Precision Note**: The device-side `jax.lax.fori_loop` harness sums every non-None output leaf so XLA cannot dead-code-eliminate `nn21` cross-checks or auxiliary outputs. On FP16 descriptor matching, Mosaic GPU's fused Ampere `plgpu.mma` kernel reduces directly in FP32 accumulators (**`3.87e-07`** max error and **`0/4096`** index mismatches vs exact FP32 matmul), whereas CuTe's cuBLAS FP16 path truncates `sim` to FP16 in HBM (`1.22e-04` error, `11/4096` near-tie index flips). All 18 Mosaic GPU kernels report **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** under `MOSAIC_GPU_DUMP_PTXAS=1`, while all `Lane` kernels remain strictly `sm_75`-legal for Turing T4 compatibility.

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

<div align="center">

# Pallax

**High-performance 3D reconstruction engine in JAX, Flax NNX, and dual custom GPU kernel backends — Pallas Mosaic GPU & NVIDIA CuTe DSL (Neural & SIFT Features, Incremental / Global / Hierarchical SfM, Bundle Adjustment, PatchMatch MVS, and Surface Meshing).**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-0.11%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="Flax NNX" src="https://img.shields.io/badge/Flax-NNX-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="NVIDIA CuTe DSL" src="https://img.shields.io/badge/NVIDIA-CuTe%20DSL-2E5A84?style=flat-square&labelColor=0F172A">
  <a href="https://github.com/imgengineer/Pallax/actions/workflows/tests.yml"><img alt="CI" src="https://github.com/imgengineer/Pallax/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A"></a>
</p>

[简体中文](README.md) | **English** | [Documentation](docs/en/index.md) | [Installation](docs/en/install.md) | [Tutorial](docs/en/tutorial.md) | [CLI Reference](docs/en/cli.md) | [Python API](docs/en/python_api.md) | [Changelog](CHANGELOG.md)

</div>

---

**Pallax** (`pallax`) is an end-to-end 3D reconstruction engine built natively in **JAX, Flax NNX, and NVIDIA CUDA** with zero PyTorch or ONNX Runtime dependencies. It covers the complete photogrammetry pipeline — feature extraction and learned matching, sparse Structure-from-Motion (Incremental, GLOMAP Global, and Hierarchical SfM), GPU Bundle Adjustment, PatchMatch Multi-View Stereo, and surface meshing — while maintaining full interoperability with **COLMAP 4.2.1** SQLite `database.db` and binary/text sparse reconstructions.

- **Pure JAX-First Functional API & Frozen Configs**: In-memory functional entry points with zero mandatory SQLite/INI ([`pallax.api`](pallax/api.py)), registered JAX PyTree states ([`pallax.types`](pallax/types.py)), and hashable frozen `ConfigBase` dataclasses with JSON serialization ([`pallax.config`](pallax/config.py)).
- **Classical & Neural Vision Frontends (Flax NNX)**: Pure GPU SIFT / RootSIFT / DSP-SIFT / white-wall spatial-grid preset alongside pretrained **ALIKED**, **SuperPoint**, **LightGlue**, **DINOv2 / DINOv3**, and dense **RoMa v2** directly in Flax NNX.
- **Complete Geometry & Multi-Path SfM**: All **12 COLMAP camera models (IDs 0–11)**, exact GPU 5-pt Nistér `E` / 7-pt `F` / 4-pt `H` / 3-pt Lambda-Twist `P3P`, multi-camera smooth Kruppa self-calibration and planar focal propagation, **Incremental SfM**, paper-exact **GLOMAP Global SfM** (Pan et al., ECCV 2024), **Spectral-Cut Hierarchical SfM**, multi-camera **Rig** support, and **Ceres / CASPAR** GPU sparse Schur & matrix-free JVP/VJP Bundle Adjustment.
- **Dense MVS & Surface Meshing**: All-12-model GPU undistortion and epipolar rectification, FP16-texture coarse-to-fine PatchMatch MVS, cross-view deduplicated stereo fusion (`DiskLRUArrayCache` streaming, foreground masks, 3D bounding box), **JAX 3D cuFFT Screened Poisson**, and **3D Delaunay** meshing.
- **Dual Custom GPU Kernel Backends (Pallas Mosaic GPU + NVIDIA CuTe DSL) & Multi-GPU**: Custom `plgpu.kernel` (`sm_75`–`sm_120`) and full 18-kernel **NVIDIA CuTe DSL** (`cutlass.cute` + `cutlass.jax.cutlass_call`, `sm_80+`) backends switchable at runtime via `PALLAX_KERNEL_BACKEND=cute` or `with pallax.kernel_backend("cute"):`, plus `jax.export` `.jaxaot` AOT precompilation, 4× shape bucketing, and `jax.sharding` multi-GPU SPMD dispatch.

---

## Installation

Requires **Python >= 3.12**.

```bash
git clone https://github.com/imgengineer/Pallax.git
cd Pallax

# NVIDIA CUDA 13 (recommended)
pip install -e ".[cuda13]"

# NVIDIA CUDA 13 + optional NVIDIA CuTe DSL backend (Ampere sm_80+)
pip install -e ".[cuda13,cute-cu13]"

# NVIDIA CUDA 12 (add cute-cu12 for CuTe DSL)
pip install -e ".[cuda12]"

# CPU-only (development, unit tests, and sparse model tools)
pip install -e ".[dev]"
```

See the [Installation Guide](docs/en/install.md) for environment variables (`PALLAX_KERNEL_BACKEND`, `PALLAX_XLA_CACHE_DIR`, `PALLAX_AOT_CACHE_DIR`, `PALLAX_CACHE_DIR`, `HF_TOKEN`) and `uv` workflows.

---

## Quickstart

### 1. Schema-Driven CLI

```bash
# Inspect CLI help, version, and JAX/GPU runtime capabilities
pallax help
pallax version
pallax info

# One-shot end-to-end reconstruction (Global SfM + Dense MVS + Poisson & Delaunay Meshing)
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --mapper global \
  --mesher both \
  --dense \
  --sfm.camera_model SIMPLE_RADIAL \
  --sfm.shared_camera \
  -o sift.max_num_features=8192

# Learned dense preset for textureless / indoor white-wall scenes
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --preset romav2_dino \
  --mapper global \
  --dense

# Export a reproducible JSON config and run modular stages
pallax export-config --preset aliked_lg --output config.json
pallax extract --images /path/to/images --workspace ws --config config.json
pallax match   --images /path/to/images --workspace ws --config config.json
pallax sfm     --images /path/to/images --workspace ws --config config.json --mapper global
pallax dense   --images /path/to/images --workspace ws --config config.json --mesher poisson

# Multi-scene batch & resident warm-GPU worker (zero-JAX client: ~0.93–1.01 s/scene on A100)
pallax batch --scenes-dir /data/scenes --output-dir /data/outputs --mapper global --dense
pallax serve --socket /tmp/pallax.sock --warmup-images /data/sample/images --mapper global --dense &
pallax reconstruct --worker /tmp/pallax.sock --images /data/scene1/images --workspace /data/ws1
```

All 15 CLI subcommands: `reconstruct`, `batch`, `serve`, `extract`, `match`, `sfm`, `ba`, `dense`, `mesh`, `model` (`analyze`, `convert`, `compare`, `merge`, `orient`, `filter`, `color`, `synthetic`), `export-config`, `export-aot`, `info`, `version`, `help` (see [CLI Reference](docs/en/cli.md)).

### 2. Pure In-Memory Functional Python API

```python
import pallax
from pallax import PipelineConfig

# Pure in-memory reconstruction with zero mandatory SQLite/INI
cfg = PipelineConfig.from_preset("aliked_lg")
cfg = cfg.replace(
    sfm=cfg.sfm.replace(camera_model="SIMPLE_RADIAL", shared_camera=True),
    mvs=cfg.mvs.replace(max_image_size=640),
)

out = pallax.reconstruct(
    images,               # Sequence[np.ndarray | jax.Array] (H, W, 3) uint8
    config=cfg,
    mapper="global",      # "incremental" | "global" | "hierarchical"
    run_dense=True,
    run_mesh=True,
    mesh_method="poisson",
)
print(out.reconstruction.summary())
```

For COLMAP workspace / `database.db` interoperability, call `pallax.run_colmap_pipeline(...)`, reuse a warm session via `pallax.PallaxWorker` / `pallax.reconstruct_batch(...)`, or compose stages directly with `extract_features` → `match_features` → `verify_two_view` → `reconstruct_sparse` → `bundle_adjust` → `reconstruct_dense` → `reconstruct_mesh` (see [Python API](docs/en/python_api.md)).

---

## Feature Matrix

| Subsystem | Module(s) | Implementation |
| --- | --- | --- |
| **Functional API, Configs & PyTrees** | [`pallax/api.py`](pallax/api.py), [`pallax/config.py`](pallax/config.py), [`pallax/types.py`](pallax/types.py) | In-memory functional entry points, immutable JSON `ConfigBase` (5 named presets), registered JAX PyTree states (`FeatureSet`, `MatchSet`, `PoseState`, `SceneState`, `Sim3Transform`) |
| **All 12 Camera Models (IDs 0–11)** | [`pallax/geometry/camera.py`](pallax/geometry/camera.py), [`pallax/geometry/se3.py`](pallax/geometry/se3.py) | `SIMPLE_PINHOLE` through `RAD_TAN_THIN_PRISM_FISHEYE` (16 params); unified 17-slot branchless JAX projection + `jax.jacfwd` 2×2 Newton-Raphson undistortion; Taylor-safe `SO(3)`/`SE(3)` and Shepperd quaternions |
| **Two-View, Self-Calibration & PnP** | [`pallax/geometry/two_view/`](pallax/geometry/two_view/), [`pallax/geometry/pnp.py`](pallax/geometry/pnp.py), [`pallax/geometry/triangulation.py`](pallax/geometry/triangulation.py) | Exact GPU 5-pt Nistér `E`, 7-pt `F`, 8-pt `E`, 4-pt `H`, 3-pt Lambda-Twist `P3P`; LO-RANSAC + 5-DoF Sampson LM; multi-camera smooth Kruppa self-calibration & planar focal propagation; batched GPU pose recovery |
| **SIFT, Matchers & Vocab-Tree** | [`pallax/features/sift.py`](pallax/features/sift.py), [`pallax/features/matching.py`](pallax/features/matching.py) | Pure GPU Lowe SIFT / RootSIFT / DSP-SIFT / white-wall spatial-grid preset; cuBLAS SGEMM exhaustive, sequential (with loop closure), 2-level hierarchical GPU vocab-tree (`.npz` / `CVT1` / FAISS `IxFI`/`IxF2`), spatial, transitive, and guided matching |
| **Flax NNX Neural Vision Models** | [`pallax/nn/`](pallax/nn/) | Zero-PyTorch pretrained `ALIKED`, `SuperPoint`, `LightGlue` (2D-RoPE + Log-Sinkhorn OT), `DINOv2`/`DINOv3` (12 presets, 4 modes), and dense `RoMa v2` |
| **Incremental, Global & Hierarchical SfM / Rigs** | [`pallax/solvers/sfm/`](pallax/solvers/sfm/), [`pallax/solvers/global_sfm/`](pallax/solvers/global_sfm/), [`pallax/solvers/hierarchical.py`](pallax/solvers/hierarchical.py), [`pallax/solvers/rig.py`](pallax/solvers/rig.py) | Multi-model incremental SfM, GPS/ENU metric pose priors, spectral-cut hierarchical SfM, paper-exact **GLOMAP Global SfM** (MST + smooth L1 / Geman–McClure rotation averaging + joint camera/point positioning + zero-overlap multi-camera rigs) |
| **Bundle Adjustment (`ceres` & `caspar`)** | [`pallax/solvers/bundle_adjustment/`](pallax/solvers/bundle_adjustment/) | Sparse block Schur-Complement LM across all 12 camera models (Cholesky / Block-Jacobi PCG / matrix-free `jax.jvp`/`jax.vjp` Schur-PCG), COLMAP 4.2 `caspar` GPU PCG backend, pose-prior BA, and rig BA |
| **Undistortion, PatchMatch MVS & Meshing** | [`pallax/geometry/undistort.py`](pallax/geometry/undistort.py), [`pallax/dense/mvs/`](pallax/dense/mvs/), [`pallax/dense/fusion.py`](pallax/dense/fusion.py), [`pallax/dense/meshing.py`](pallax/dense/meshing.py) | All-12-model GPU undistortion & epipolar rectification; FP16-texture coarse-to-fine PatchMatch MVS; cross-view deduplicated stereo fusion (`DiskLRUArrayCache`, masks, 3D bounding box); JAX 3D cuFFT Screened Poisson & 3D Delaunay meshing |
| **Dual GPU Backends, Exec Cache & Worker** | [`pallax/kernels/`](pallax/kernels/), [`pallax/worker.py`](pallax/worker.py) | Full 18-kernel `plgpu.kernel` (`sm_75`–`sm_120`) + **NVIDIA CuTe DSL** (`sm_80+`); zero-trace persistent executable disk cache (`exec_v1`) + CuTe ELF cache (`cute_elf_v1`), `PallaxWorker` / `PallaxServer`, 4× bucketing & multi-GPU SPMD |
| **COLMAP 4.2.1 Interop & DataLoader** | [`pallax/io/`](pallax/io/), [`pallax/data/`](pallax/data/) | 11-table SQLite `database.db`, BIN/TXT sparse models, `PLY`/`NVM`/`BUNDLER`/`VRML`/`CAM` exporters, synthetic dataset generator, EXIF/GPS parser, and Google Grain + OpenCV prefetched image decoding |

---

## Verified NVIDIA A100 80GB Benchmarks

End-to-end throughput benchmarks below were measured back-to-back in isolated subprocesses on the same idle **NVIDIA A100 80GB PCIe (`sm_80`, CUDA 13.5, `jax[cuda13]==0.12.2`, `nvidia-cutlass-dsl==4.9.1`)** head-to-head against official **COLMAP 4.2.1 CUDA (`pycolmap-cuda12==4.2.1`, CUDA enabled for SIFT, matching, and PatchMatch MVS)** (see [`benchmarks/`](benchmarks/README.md) and full startup/deployment modes + per-kernel microbenchmarks in [Performance & Benchmarks](docs/en/performance.md)).

### 1. End-to-End Per-Stage Throughput (Sceaux Castle, A100 80GB, [`benchmarks/benchmark_vs_colmap.py`](benchmarks/benchmark_vs_colmap.py))

| Pipeline Stage | Pallax Fresh Warm Disk (Mosaic Inc / Glob) | Pallax Steady Mosaic (Inc / Glob+Both) | Pallax Steady CuTe (Inc / Glob+Both) | Official COLMAP 4.2.1 CUDA (A100, 3-run med) | A100 Steady vs COLMAP |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Feature Extraction (SIFT)** | 0.857 s / 0.964 s | 0.112 s / 0.110 s *(best `0.095 s`)* | 0.109 s / **0.106 s** *(best `0.099 s`)* | 1.068 s *(CUDA)* | **10.1× faster** |
| **Matching + Verification (Fused Gather/Merge + Zero-HBM TC)** | 0.196 s / 0.196 s | 0.072 s / 0.073 s *(best `0.065 s`)* | 0.072 s / **0.068 s** *(best `0.066 s`)* | 0.155 s *(CUDA)* | **2.28× faster** |
| **Incremental SfM (incl. BA + Single-CTA LDL^T)** | 0.411 s / — | 0.338 s *(best `0.321 s`)* / — | **0.326 s** *(best `0.325 s`)* / — | 4.533 s *(Ceres C++)* | **13.9× faster** |
| **Global SfM (GLOMAP + Single-CTA LDL^T)** | — / 0.329 s | — / 0.229 s *(best `0.226 s`)* | — / **0.228 s** *(best `0.226 s`)* | 3.500 s *(GLOMAP C++)* | **15.4× faster** |
| **Image Undistortion (RGB cache + async I/O)** | 0.043 s / 0.050 s | 0.034 s / **0.033 s** | 0.034 s / **0.033 s** | 0.770 s | **23.3× faster** |
| **PatchMatch MVS (8×16 2D CTA 64b Quad)** | 0.234 s / 0.191 s | **0.148 s** / 0.149 s *(best `0.141 s`)* | 0.154 s / **0.148 s** *(best `0.144 s`)* | 11.769 s *(CUDA)* | **79.5× faster** |
| **Stereo Fusion (zero-copy GPU-resident)** | 0.056 s / 0.058 s | **0.025 s** / 0.026 s | **0.025 s** / **0.025 s** | 0.490 s | **19.6× faster** |
| **Surface Meshing (`3D cuFFT` Poisson / GPU TSDF)** | 0.056 s / 0.074 s (+`0.126 s` Del) | 0.032 s / 0.035 s (+`0.154 s` Del) | **0.030 s** / 0.034 s (+`0.152 s` Del) | 6.871 s *(optimal `num_threads=8`)*† | **229× faster** *(TSDF `0.028 s` = `245×`)* |
| **Total End-to-End (Inc + Dense + Poisson)** | **2.14 s** CLI `run` *(shell wall `3.25 s`)* | **0.797 s** *(best `0.783 s`)* | **0.828 s** *(best **`0.772 s`**)* | **25.66 s** *(excl. mesh `18.79 s`)*† | **32.2× faster** *(warm `12.0×` / wall `7.89×`)* |
| **Total End-to-End (Global + Dense + Both)** | **2.38 s** CLI `run` *(shell wall `3.52 s`)* | **0.834 s** *(best **`0.804 s`**)* | **0.837 s** *(best `0.810 s`)* | **24.62 s** *(Poisson only, no Del)*† | **29.5× faster** *(warm `10.4×` / wall `7.00×`)* |
| **Total End-to-End (Global + Dense + GPU TSDF)** | **2.72 s** *(in-proc warm, 30/30 hits)* | **0.734 s** *(best **`0.661 s`**)* | **0.740 s** *(best `0.688 s`)* | **24.62 s** *(Poisson mesh)*† | **33.5× faster** *(best `37.2×`)* |

> **† Fairness & Startup-Included Note**: On this 64-core server, Official COLMAP's default `PoissonMeshingOptions(num_threads=-1)` regresses to `51.16 s` (`70.17 s` Inc / `69.12 s` Global total) due to OpenMP oversubscription; above we report COLMAP's swept optimal `num_threads=8` (`6.871 s`) as a fair baseline. Even **including full startup/warmup wall-clock**: fresh warm-disk CLI shell wall-clock is **`3.25–4.03 s`** (**6.1×–7.89× faster**, `PLXEXEC2` 31–32/32 manifest prefetch hits); 5-scene `pallax batch` completes in **`9.43–9.54 s`** (**`1.89 s/scene`** amortized, **13.5× faster**); and resident `pallax serve` (including multi-GPU `--gpus 0,1` pools) + `--worker` fresh CLI invocations finish in **`0.93–1.01 s`** (**25×–26× faster**).

### 2. Multi-Dataset Quantitative Accuracy ([`benchmarks/benchmark_accuracy_multi_dataset.py`](benchmarks/benchmark_accuracy_multi_dataset.py))

| Dataset | Mode | Registered | 3D Points | Obs Reproj | GT ATE RMSE (Med) / vs COLMAP | GT Rot Med (Max) / vs COLMAP | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Sceaux Castle** *(11 imgs, A100 Dense)* | `Pallax` Inc / Glob | **11/11** / **11/11** | **5,545** / **5,350** | **0.552** / **0.547 px** | `0.17%R` / `0.18%R` vs COLMAP | `0.131°` (`0.29°`) / `0.124°` (`0.28°`) | Dense MVS: **53,885–56,345 vs 50,350** (`1.07–1.12×`), **F1@2% = 95.6%–95.7%** (exact Mosaic & CuTe parity) |
| | Official COLMAP Inc / Glob | 11/11 / 11/11 | 4,037 / 3,955 | 0.741 / 0.764 px | — | — | |
| **ETH3D `pipes`** *(14 imgs, Laser GT)* | `Pallax` Inc / Glob | **14/14** / **14/14** | 3,358 / 3,191 | **0.745** / **0.754 px** | **7.41 mm** (5.47) / **7.52 mm** (5.40) | **0.284°** (0.36°) / **0.287°** (0.37°) | Registers all 14 views (COLMAP Inc: 11/14); Glob beats COLMAP Glob (`7.94 mm`); Dense **F1@5cm = 78.0%** |
| | Official COLMAP Inc / Glob | 11/14 / 14/14 | 1,106 / 1,144 | 0.790 / 0.848 px | 6.10 mm (3.79) / 7.94 mm (6.34) | 0.196° (0.23°) / 0.301° (0.36°) | |
| **ETH3D `terrace`** *(23 imgs, 4 res, Laser GT)* | `Pallax` Inc / Glob | **23/23** / **23/23** | 11,095 / 10,859 | **0.832** / **0.851 px** | **13.45 mm** (7.22) / **11.70 mm** (8.48) | **0.294°** (0.38°) / **0.316°** (0.44°) | Multi-cam Kruppa self-cal beats both Official Inc & Glob; Dense **F1@2% = 74.3%** |
| | Official COLMAP Inc / Glob | 23/23 / 23/23 | 6,273 / 5,655 | 0.916 / 1.117 px | 13.08 mm (11.62) / 18.64 mm (14.15) | 0.325° (0.54°) / 0.308° (0.58°) | |
| **ETH3D `office`** *(26 imgs, white walls, Laser GT)* | `Pallax` Inc / Glob | **22/26** / **26/26** | 2,757 / 3,465 | **0.961** / **0.911 px** | **8.71 mm** (6.15) / **11.01 mm** (8.02) | **0.416°** (0.48°) / **0.536°** (0.74°) | Indoor white walls: both Inc & Glob beat Official COLMAP (**40×** lower ATE than COLMAP Glob `437.6 mm`) |
| | Official COLMAP Inc / Glob | 21/26 / 26/26 | 1,290 / 1,581 | 1.120 / 1.092 px | 11.34 mm (6.19) / 437.58 mm (220.5) | 0.523° (0.75°) / 6.966° (82.5°) | |
| **ETH3D `courtyard`** *(38 imgs, planar plaza, Laser GT)* | `Pallax` Inc / Glob | **38/38** / **38/38** | 18,509 / 16,008 | **0.654** / **0.635 px** | **58.28 mm** (34.8) / **239.68 mm** (169.5) | **0.165°** (0.73°) / **0.227°** (2.19°) | Planar-camera focal propagation calibrates **38/38** cameras, **20×–83×** more accurate than Official COLMAP |
| | Official COLMAP Inc / Glob | 30/38 / 38/38 | 6,742 / 8,425 | 0.834 / 1.475 px | 4,838.85 mm / 4,686.78 mm | 33.815° / 174.523° | |
| **South-Building** *(128 imgs, 8,124 pairs)* | `Pallax` Inc / Glob | **128/128** / **128/128** | 47,773 / 46,024 | **0.554** / **0.539 px** | `0.210%R` / **`0.072%R`** vs COLMAP Inc | `0.177°` / **`0.051°`** vs COLMAP Inc | Stable Global convergence without divergence; **33%** lower reprojection error |
| | Official COLMAP Inc / Glob | 128/128 / 128/128 | 39,039 / 37,833 | 0.805 / 0.821 px | — / `89.6%R` (diverged) | — / `56.6°` (diverged) | |

> *Note: ETH3D FARO laser-scanner GT and South-Building accuracy audits in Table 2 compare matched configurations against Official COLMAP 4.2.1 (hardware-independent geometric accuracy, previously validated on Tesla T4).*

### Dense PatchMatch MVS Depth Previews

| Real-World Sceaux Castle (`100_7105`) | Synthetic Ground-Truth Scene (`frame_0005`) |
| :---: | :---: |
| ![Sceaux Castle Depth](assets/sceaux_castle_depth.png) | ![Synthetic Scene Depth](assets/synthetic_e2e_depth.png) |

---

## Documentation

- [English Documentation Home](docs/en/index.md) · [简体中文文档](docs/README.md)
- Getting Started: [Installation](docs/en/install.md) · [Tutorial](docs/en/tutorial.md) · [Concepts](docs/en/concepts.md) · [Features & Matching](docs/en/features.md)
- Reference: [CLI Reference](docs/en/cli.md) · [Python API](docs/en/python_api.md) · [Camera Models](docs/en/cameras.md) · [Multi-Camera Rigs](docs/en/rigs.md) · [Database Format](docs/en/database.md) · [Output Format](docs/en/format.md)
- Performance & Help: [Performance & Benchmarks](docs/en/performance.md) · [FAQ](docs/en/faq.md) · [Bibliography](docs/en/bibliography.md)

---

## Citation

If you use Pallax in your research or software, please cite this repository along with the foundational COLMAP and GLOMAP papers (see [`CITATION.cff`](CITATION.cff) and [Bibliography](docs/en/bibliography.md)):

```bibtex
@software{pallax2026,
  author  = {{Pallax contributors}},
  title   = {Pallax: Flax NNX \& JAX-CUDA 3D Reconstruction Engine},
  year    = {2026},
  url     = {https://github.com/imgengineer/Pallax},
  license = {Apache-2.0},
}
```

## License

Released under the [Apache License 2.0](LICENSE). Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

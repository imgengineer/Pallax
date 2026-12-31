> **Language / 语言**: [简体中文](../README.md) | **English** · [Docs Home](index.md)

# Pallax Documentation

**Pallax** (`pallax`) is a high-performance 3D reconstruction engine built natively in **JAX, Flax NNX, and NVIDIA CUDA** — featuring a zero-SQLite pure functional in-memory API, a schema-driven CLI, custom **Pallas Mosaic GPU / NVIDIA CuTe DSL** CUDA kernels, fused SDPA attention, paper-exact **GLOMAP Global SfM**, and zero-PyTorch/ONNX neural vision frontends (**DINOv2/DINOv3**, **SuperPoint + LightGlue**, **ALIKED + LightGlue**, **SIFT + LightGlue**, and dense **RoMa v2**), while remaining 100% interoperable with **COLMAP 4.2.1** SQLite `database.db` and binary/text sparse reconstructions.

> **Headless Engine Note**: `pallax` focuses on GPU batch throughput, functional research workflows, and CLI automation; it does not include a desktop GUI. All outputs (`database.db`, `sparse/0/{cameras,images,points3D}.{bin,txt}`, `fused.ply`, `meshed-*.ply`) open directly in official **COLMAP GUI**, **CloudCompare**, **MeshLab**, or **Blender**.

---

## Core Capabilities

| Subsystem | Key Features | Docs |
| --- | --- | --- |
| **Structure-from-Motion (SfM)** | Multi-model incremental SfM, GPS/ENU metric pose priors, spectral-cut hierarchical SfM, paper-exact GLOMAP global SfM, Ceres sparse Schur / matrix-free JVP-VJP & CASPAR GPU PCG BA | [Tutorial](tutorial.md) · [Concepts](concepts.md) |
| **Features & Neural Matching (Flax NNX)** | GPU SIFT / RootSIFT / DSP-SIFT / white-wall preset, pretrained `ALIKED` (`n16rot`/`n32`), `SuperPoint`, `LightGlue`, `DINOv2`/`DINOv3` (12 presets, 4 modes), and dense `RoMa v2` (`DINOv3 ViT-L` + `ConvRefiners`) | [Features & Matching](features.md) |
| **Dense MVS & Surface Meshing** | All-12-model GPU undistortion & epipolar rectification, FP16-texture multiscale PatchMatch MVS, cross-view deduplicated fusion (`DiskLRUArrayCache`, masks, 3D bounding box), 3D cuFFT Screened Poisson & Delaunay meshing | [Tutorial](tutorial.md) · [Performance](performance.md) |
| **Camera Models & Multi-Camera Rigs** | All 12 official camera models (IDs `0`–`11`, incl. `RAD_TAN_THIN_PRISM_FISHEYE`), unified 17-slot branchless JAX projection, rig calibration & joint Rig BA, native zero-overlap rig fusion in GLOMAP | [Cameras](cameras.md) · [Rigs](rigs.md) |
| **COLMAP 4.2.1 Interop & CLI** | 11-table SQLite `database.db`, BIN/TXT sparse models, legacy exports (`NVM`, `BUNDLER`, `VRML`, `CAM`), schema-driven 13-subcommand CLI with JSON configs, presets, and dotted overrides | [Database](database.md) · [Formats](format.md) · [CLI](cli.md) |
| **Python API & JAX Acceleration** | Pure in-memory functional API (`pallax.api`), frozen `ConfigBase`, `PipelineConfig.from_preset`, registered PyTrees, Pallas Mosaic GPU (`sm_75`–`sm_120`) & NVIDIA CuTe DSL (`sm_80+`), `jax.export` AOT cache, multi-GPU `jax.sharding` SPMD | [Python API](python_api.md) · [Performance](performance.md) |

---

## 3-Step Quickstart

1. **Install** `pallax` (Python >= 3.12, CUDA 13 / CUDA 12 / CPU — see [Installation](install.md)).
2. **Verify CLI and hardware** (`help` and `version` run instantly without JAX/XLA initialization):
   ```bash
   pallax help
   pallax version
   pallax info
   ```
3. **Run one-shot sparse + dense + mesh reconstruction**:
   ```bash
   pallax reconstruct \
     --images /path/to/images \
     --workspace /path/to/workspace \
     --mapper global \
     --mesher both \
     --dense \
     --sfm.camera_model SIMPLE_RADIAL \
     --sfm.shared_camera
   ```
   Continue with the [Tutorial](tutorial.md) and [Python API](python_api.md) for modular stage execution, JSON configs, and pure in-memory array workflows.

---

## Table of Contents

### Getting Started
- [Installation](install.md) — Requirements, `pip`/`uv` install, `HF_TOKEN`, XLA & AOT caches
- [Tutorial](tutorial.md) — One-shot reconstruction, modular CLI stages, SfM modes, MVS, meshing, and JSON configs
- [Concepts](concepts.md) — Sensors, images, keypoints/tracks, rigs/frames, pose priors, and coordinate conventions
- [Features & Matching](features.md) — SIFT, DSP-SIFT, white-wall preset, ALIKED, SuperPoint, LightGlue, DINOv2/v3, and RoMa v2

### Reference
- [Database Format](database.md) — All 11 COLMAP 4.2.1 tables, `pair_id` encoding, descriptor storage, and interop
- [Camera Models](cameras.md) — All 12 camera models (IDs `0`–`11`), parameter order, undistortion, and OpenCV/Kalibr mapping
- [Multi-Camera Rigs](rigs.md) — `rig_config.json`, database configuration, unknown extrinsic calibration, and zero-overlap rigs
- [Output Formats](format.md) — Sparse BIN/TXT, dense workspace layout, and format conversion
- [CLI Reference](cli.md) — All 13 subcommands, JSON configs, presets, and dotted override syntax
- [Python API](python_api.md) — `pallax.api` functional interface, frozen configs, Flax NNX models, PyTrees, and `ColmapDatabase`

### Performance, Help & Citations
- [Performance & Benchmarks](performance.md) — Mosaic GPU / CuTe DSL, fused SDPA, AOT/XLA caching, multi-GPU SPMD, and A100 80GB benchmarks
- [FAQ](faq.md) — Model selection, white walls, GPS priors, fixing intrinsics, VRAM control, and `HF_TOKEN`
- [Bibliography](bibliography.md) — BibTeX citations for COLMAP, GLOMAP, solvers, frontends, and meshing

---

## Citation

If you use `pallax` in your research or software, please cite this repository along with the COLMAP and GLOMAP papers (see [Bibliography](bibliography.md)):

```bibtex
@software{pallax2026,
  author  = {{Pallax contributors}},
  title   = {Pallax: Flax NNX \& JAX-CUDA 3D Reconstruction Engine},
  year    = {2026},
  url     = {https://github.com/imgengineer/Pallax},
  license = {Apache-2.0},
}
```

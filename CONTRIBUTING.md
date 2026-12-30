# Contributing to `Pallax`

Thank you for your interest in contributing to **Pallax**. Bug reports, documentation improvements, test cases, kernel optimizations, and feature PRs are all welcome. By participating in this repository, you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting Bugs and Requesting Features

- **Bug reports**: Open an issue at [github.com/imgengineer/Pallax/issues](https://github.com/imgengineer/Pallax/issues) with your `pallax info` output (Pallax, Python, JAX, Flax, and GPU/CPU device details), command or minimal reproducer, and full traceback.
- **Feature requests and architectural proposals**: Open an issue first before making large API or solver changes so public contracts stay clean and aligned with JAX/Flax conventions.

## Development Setup

`pallax` requires **Python >= 3.12**.

```bash
git clone https://github.com/imgengineer/Pallax.git
cd Pallax

# CPU-only local development & tests
pip install -e ".[dev]"

# NVIDIA GPU (CUDA 13 recommended, or cuda12)
pip install -e ".[cuda13,dev]"
```

You can also use [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Architecture Overview

| Directory / Module | Responsibility |
| --- | --- |
| `pallax/api.py`, `pallax/config.py`, `pallax/types.py` | Pure in-memory functional API, frozen hashable `ConfigBase` dataclasses, and registered JAX PyTree states |
| `pallax/cli/` | Schema-driven CLI (`reconstruct`, `extract`, `match`, `sfm`, `ba`, `dense`, `mesh`, `model`, `export-config`, `export-aot`, `info`, `version`, `help`) |
| `pallax/geometry/` | All 12 camera models, `SO(3)`/`SE(3)`, two-view minimal solvers & RANSAC, multi-camera Kruppa self-calibration, Lambda-Twist P3P, triangulation, undistortion |
| `pallax/features/` | GPU SIFT / RootSIFT / DSP-SIFT, brute-force / sequential / spatial / transitive / hierarchical GPU vocab-tree matching |
| `pallax/nn/` | Flax NNX neural vision models (`ALIKED`, `SuperPoint`, `LightGlue`, `DINOv2`/`DINOv3`, `RoMa v2`) and checkpoint loaders |
| `pallax/solvers/` | Incremental SfM, GLOMAP Global SfM, Hierarchical SfM, Multi-Camera Rigs, and Ceres / CASPAR GPU Bundle Adjustment |
| `pallax/dense/` | Coarse-to-fine PatchMatch MVS, Disk-LRU streaming cache, deduplicated stereo fusion, 3D cuFFT Screened Poisson & Delaunay meshing |
| `pallax/kernels/` | Pallas Mosaic GPU kernels, XLA/`jax.export` AOT caching, shape bucketing, and `jax.sharding` multi-GPU SPMD |
| `pallax/io/`, `pallax/data/` | COLMAP 4.2.1 SQLite `database.db`, binary/text sparse I/O, model tools, EXIF/GPS, and Grain + OpenCV dataloader |

## Code Style & Testing

Before opening a pull request, please ensure lint and CPU tests pass cleanly with zero deprecation warnings:

```bash
ruff check pallax tests benchmarks
JAX_PLATFORMS=cpu pytest -v -W error::DeprecationWarning tests/
```

For GPU kernel or Mosaic changes, please also validate on an NVIDIA GPU and include benchmark or parity numbers in your PR description.

## Licensing

By contributing to Pallax, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).

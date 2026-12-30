# Benchmarks

Reproducible accuracy and throughput benchmarks comparing **Pallax** against official COLMAP 4.2.1 (`pycolmap`) and laser-scanner ground truth.

| Script | Description |
| --- | --- |
| `benchmark_accuracy_multi_dataset.py` | Quantitative pose (Sim(3) ATE / rotation) and dense MVS (Chamfer / F-score) evaluation across Sceaux Castle, ETH3D (`pipes`, `terrace`, `office`, `courtyard`), and South-Building |
| `benchmark_vs_colmap.py` | Head-to-head cold, warm-disk, steady-state incremental, and GLOMAP throughput comparison vs official COLMAP 4.2.1 CUDA on Sceaux Castle |
| `benchmark_large_scenes.py` | Large-scale end-to-end and shared-database mapper comparison (Ceres BA, CASPAR GPU PCG BA, Incremental SfM, GLOMAP) |
| `benchmark_mipnerf360.py` | End-to-end Mip-NeRF 360 sparse reconstruction & Sim(3) pose audit |
| `benchmark_blackwell_mosaic.py` | Micro-benchmarks for Pallas Mosaic GPU kernels on Hopper/Blackwell (`sm_90a`/`sm_100a`/`sm_120`) |
| `benchmark_real_world.py` | Real-world Sceaux Castle end-to-end SfM + MVS + fusion runner |
| `benchmark_sceaux_global_mesh.py` | Global SfM + dense MVS + Poisson & Delaunay meshing on Sceaux Castle |
| `benchmark_synthetic_e2e.py` | Synthetic scene generator and end-to-end SfM + MVS + meshing verification |

## Running

```bash
# Example: synthetic end-to-end benchmark (no external datasets required)
python benchmarks/benchmark_synthetic_e2e.py

# Example: head-to-head vs official COLMAP (requires pycolmap installed)
PALLAX_XLA_CACHE_DIR=~/.cache/pallax_xla python benchmarks/benchmark_vs_colmap.py
```

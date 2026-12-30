"""Pure JAX-CUDA PatchMatch Multi-View Stereo (COLMAP / Schönberger et al. ECCV 2016).

Implements GPU Red-Black Checkerboard PatchMatch Stereo natively in JAX:
  1. Automatic per-view source view selection & sparse depth range estimation.
  2. Exact plane-induced ray-plane intersection warping across slanted local patches.
  3. Bilaterally-weighted Zero-Mean Normalized Cross-Correlation (NCC) photometric
     cost with occlusion-robust Top-K source view aggregation.
  4. Multi-radius checkerboard plane propagation (1px, 3px, 7px) + decaying random
     depth/normal refinement.
  5. Second-pass Geometric Consistency refinement (forward-backward reprojection
     consistency across source depth maps, matching COLMAP's ``geom_consistency=true``).
"""

from __future__ import annotations

from .io import (
    DenseViewEstimate,
    DiskLRUArrayCache,
    _save_depth_preview,
    dense_map_stems,
    load_view_mask,
    write_dense_maps,
)
from .kernels import (
    MVSRefPrecomp,
    NCCAccum,
    _bilinear_sample_2d,
    _bilinear_sample_flat,
    _compute_ray_grid,
    _evaluate_hypothesis_cost_half,
    _evaluate_hypothesis_cost_pair_half,
    _patchmatch_geom_shared_batch_gpu,
    _patchmatch_geom_view_gpu,
    _patchmatch_geom_view_impl,
    _patchmatch_photo_shared_batch_gpu,
    _patchmatch_photo_view_gpu,
    _patchmatch_photo_view_impl,
    _patchmatch_solve_view_gpu,
    _sample_random_normals,
)
from .runner import run_patchmatch_mvs
from .view_selection import select_source_views_and_depth_ranges

__all__ = [
    "DenseViewEstimate",
    "DiskLRUArrayCache",
    "MVSRefPrecomp",
    "NCCAccum",
    "dense_map_stems",
    "load_view_mask",
    "run_patchmatch_mvs",
    "select_source_views_and_depth_ranges",
    "write_dense_maps",
    "_bilinear_sample_2d",
    "_bilinear_sample_flat",
    "_compute_ray_grid",
    "_evaluate_hypothesis_cost_half",
    "_evaluate_hypothesis_cost_pair_half",
    "_patchmatch_geom_shared_batch_gpu",
    "_patchmatch_geom_view_gpu",
    "_patchmatch_geom_view_impl",
    "_patchmatch_photo_shared_batch_gpu",
    "_patchmatch_photo_view_gpu",
    "_patchmatch_photo_view_impl",
    "_patchmatch_solve_view_gpu",
    "_sample_random_normals",
    "_save_depth_preview",
]

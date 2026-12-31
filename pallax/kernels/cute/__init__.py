"""NVIDIA CuTe DSL (``cutlass.cute`` + ``cutlass.jax``) custom CUDA kernels for Pallax.

Implements a complete, symmetric GPU kernel backend alongside Pallas Mosaic GPU
using ``nvidia-cutlass-dsl`` (``cutlass.cute`` + ``cutlass.jax.cutlass_call``),
targeting NVIDIA Ampere (``sm_80``/``sm_86``), Ada (``sm_89``), Hopper (``sm_90a``),
and Blackwell (``sm_100a``/``sm_120``) GPUs with exact XLA fallbacks on CPU,
Turing (``sm_75``), autodiff traces, or environments without ``nvidia-cutlass-dsl``.
"""

from .caspar import (
    cute_caspar_tiled_bc_linearize,
    cute_caspar_tiled_schur_bwd,
    cute_caspar_tiled_schur_fwd,
    cute_caspar_tiled_schur_precond,
)
from .geometry import (
    cute_homography_msac_scores,
    cute_local_correlation_nhwc,
    cute_match_descriptors_top2,
    cute_match_descriptors_top2_tensorcore,
    cute_pnp_msac_scores,
    cute_sampson_msac_scores,
)
from .linalg import (
    cute_ldlt_solve_batched_f64,
    cute_ldlt_solve_f64,
)
from .mvs import (
    cute_mvs_eval_cost_pair,
    cute_mvs_precompute_ref_bilateral,
    cute_mvs_propagate_planes_8nb,
    pack_mvs_src_quads,
)
from .runtime import get_cute_dsl_version, has_cute_dsl
from .sift import (
    build_sift_descriptor_cell_tables,
    cute_blur_1d_horizontal,
    cute_blur_1d_horizontal_dynamic,
    cute_blur_1d_vertical,
    cute_blur_1d_vertical_dynamic,
    cute_dog_extrema_3d,
    cute_separable_blur_2d,
    cute_separable_blur_2d_dynamic,
    cute_sift_descriptor_hist_128,
    cute_sift_orientation_hist_peaks,
)

__all__ = [
    "build_sift_descriptor_cell_tables",
    "cute_blur_1d_horizontal",
    "cute_blur_1d_horizontal_dynamic",
    "cute_blur_1d_vertical",
    "cute_blur_1d_vertical_dynamic",
    "cute_caspar_tiled_bc_linearize",
    "cute_caspar_tiled_schur_bwd",
    "cute_caspar_tiled_schur_fwd",
    "cute_caspar_tiled_schur_precond",
    "cute_dog_extrema_3d",
    "cute_homography_msac_scores",
    "cute_ldlt_solve_batched_f64",
    "cute_ldlt_solve_f64",
    "cute_local_correlation_nhwc",
    "cute_match_descriptors_top2",
    "cute_match_descriptors_top2_tensorcore",
    "cute_mvs_eval_cost_pair",
    "cute_mvs_precompute_ref_bilateral",
    "cute_mvs_propagate_planes_8nb",
    "cute_pnp_msac_scores",
    "cute_sampson_msac_scores",
    "cute_separable_blur_2d",
    "cute_separable_blur_2d_dynamic",
    "cute_sift_descriptor_hist_128",
    "cute_sift_orientation_hist_peaks",
    "get_cute_dsl_version",
    "has_cute_dsl",
    "pack_mvs_src_quads",
]

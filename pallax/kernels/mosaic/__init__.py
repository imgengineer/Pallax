"""Pure JAX Pallas Mosaic GPU (``plgpu.kernel``) custom CUDA kernels for Pallax.

Uses JAX's modern **Mosaic GPU** backend (replacing deprecated Triton) which compiles
natively across NVIDIA Turing (Tesla T4, ``sm_75``), Ampere (``sm_80``), Hopper
(``sm_90a``), and Blackwell (``sm_100a``) GPUs, with exact XLA fallbacks on CPU.

All kernels follow Mosaic GPU best practices from the official JAX Pallas GPU docs:
  - Grid indexing strictly via named axes (``jax.lax.axis_index``) for transparent
    composition with ``jax.jit``, ``jax.vmap``, and ``jax.sharding`` / ``shard_map``.
  - ``jnp.where`` comparisons (avoiding ``max.NaN``/``min.NaN`` PTX unsupported on ``sm_75``).
  - Zero dynamic JAX tracer closures (runtime scalars passed via 1-element GMEM refs).

Implemented kernels:
  1. ``mosaic_separable_blur_2d``: 128-wide coalesced horizontal + 4-row register-blocked
     vertical separable 1D Gaussian convolution for SIFT scale-space pyramids.
  2. ``mosaic_dog_extrema_3d``: 4-row register-blocked single-pass 26-neighbor 3D DoG
     extrema detector sharing overlapping row loads in registers across 4 output rows.
  3. ``mosaic_sampson_msac_scores``: 4-hypothesis register-blocked zero-HBM-matrix
     Sampson MSAC scoring kernel for 8-pt E, 5-pt Nister E, and 7-pt F RANSAC.
  4. ``mosaic_homography_msac_scores``: 4-hypothesis register-blocked symmetric transfer
     error MSAC scoring kernel with in-register 3x3 cofactor inversion.
  5. ``mosaic_match_descriptors_top2``: Split-Row multi-CTA coalesced Top-2 + mutual
     cross-check matcher eliminating ``sim_masked`` HBM traffic and bitonic ``top_k``.
  6. ``mosaic_pnp_msac_scores``: 2-pose register-blocked Brown-Conrady projection +
     cheirality + MSAC scoring kernel for Lambda-Twist P3P RANSAC.
  7. ``mosaic_local_correlation_nhwc``: Bilinear-linearity factorized local correlation
     kernel for RoMa v2 ``ConvRefiner`` (zero indirect vector gathers).
  8. ``mosaic_sift_orientation_hist_peaks``: Zero-atomic register-binned 36-bin SIFT
     orientation histogram, 2x circular smoothing, and top-2 parabolic peak finder.
  9. ``mosaic_sift_descriptor_hist_128``: Spatial-cell coalesced 128-D SIFT descriptor
     histogram kernel eliminating 1024-element scatter-adds.
  10. ``mosaic_mvs_precompute_ref_bilateral``: Two-pass parity-split coalesced bilateral
      reference patch pre-whitening kernel outputting FP16 ``w_norm``/``w_rhat``.
  11. ``mosaic_mvs_propagate_planes_8nb``: Coalesced SoA 8-neighbor Red-Black checkerboard
      slanted-plane propagation kernel.
  12. ``mosaic_caspar_tiled_bc_linearize``: Camera-tiled 128-wide FP32 fused
      Brown-Conrady CASPAR linearization kernel with 128x in-register pose/intrinsics
      reductions (emitting compact ``jxc_prot (9, M)`` instead of ``J_pt``/``J_pose``).
  13. ``mosaic_caspar_tiled_schur_precond``: Single-pass camera-tiled exact 6x6
      Schur-Jacobi preconditioner kernel (eliminates 6-pass probing loop).
  14. ``mosaic_caspar_tiled_schur_fwd``: Camera-tiled Stage-1 implicit Schur matvec
      kernel with inline Brown-Conrady intrinsics JVP.
  15. ``mosaic_caspar_tiled_schur_bwd``: Camera-tiled Stage-2 implicit Schur matvec
      and RHS kernel with 128x in-register pose & intrinsics adjoint reductions.
"""

from .blackwell import (
    mosaic_homography_msac_scores_tma,
    mosaic_match_descriptors_top2_tensorcore,
    mosaic_sampson_msac_scores_tma,
    mosaic_tma_local_correlation_nhwc,
    mosaic_tma_mvs_bilateral_precompute,
    mosaic_tma_separable_blur_2d,
)
from .caspar import (
    mosaic_caspar_tiled_bc_linearize,
    mosaic_caspar_tiled_schur_bwd,
    mosaic_caspar_tiled_schur_fwd,
    mosaic_caspar_tiled_schur_precond,
)
from .geometry import (
    mosaic_homography_msac_scores,
    mosaic_local_correlation_nhwc,
    mosaic_match_descriptors_top2,
    mosaic_pnp_msac_scores,
    mosaic_sampson_msac_scores,
)
from .linalg import (
    mosaic_ldlt_solve_batched_f64,
    mosaic_ldlt_solve_f64,
    solve_spd_dense_batched_gpu,
    solve_spd_dense_gpu,
)
from .mvs import (
    mosaic_mvs_eval_cost_pair,
    mosaic_mvs_precompute_ref_bilateral,
    mosaic_mvs_propagate_planes_8nb,
    pack_mvs_src_quads,
)
from .runtime import (
    get_gpu_compute_capability,
    get_mosaic_gpu_arch_tier,
    has_ampere_mma,
    has_blackwell_sm120,
    has_blackwell_tcgen05,
    has_hopper_wgmma,
    has_mosaic_gpu,
    has_tma_mosaic_gpu,
)
from .sift import (
    build_sift_descriptor_cell_tables,
    mosaic_blur_1d_horizontal,
    mosaic_blur_1d_horizontal_dynamic,
    mosaic_blur_1d_vertical,
    mosaic_blur_1d_vertical_dynamic,
    mosaic_dog_extrema_3d,
    mosaic_separable_blur_2d,
    mosaic_separable_blur_2d_dynamic,
    mosaic_sift_descriptor_hist_128,
    mosaic_sift_orientation_hist_peaks,
)

__all__ = [
    "build_sift_descriptor_cell_tables",
    "get_gpu_compute_capability",
    "get_mosaic_gpu_arch_tier",
    "has_ampere_mma",
    "has_blackwell_sm120",
    "has_blackwell_tcgen05",
    "has_hopper_wgmma",
    "has_mosaic_gpu",
    "has_tma_mosaic_gpu",
    "mosaic_blur_1d_horizontal",
    "mosaic_blur_1d_horizontal_dynamic",
    "mosaic_blur_1d_vertical",
    "mosaic_blur_1d_vertical_dynamic",
    "mosaic_caspar_tiled_bc_linearize",
    "mosaic_caspar_tiled_schur_bwd",
    "mosaic_caspar_tiled_schur_fwd",
    "mosaic_caspar_tiled_schur_precond",
    "mosaic_dog_extrema_3d",
    "mosaic_homography_msac_scores",
    "mosaic_homography_msac_scores_tma",
    "mosaic_ldlt_solve_batched_f64",
    "mosaic_ldlt_solve_f64",
    "mosaic_local_correlation_nhwc",
    "mosaic_match_descriptors_top2",
    "mosaic_match_descriptors_top2_tensorcore",
    "mosaic_mvs_eval_cost_pair",
    "mosaic_mvs_precompute_ref_bilateral",
    "mosaic_mvs_propagate_planes_8nb",
    "mosaic_pnp_msac_scores",
    "mosaic_sampson_msac_scores",
    "mosaic_sampson_msac_scores_tma",
    "mosaic_separable_blur_2d",
    "mosaic_separable_blur_2d_dynamic",
    "mosaic_sift_descriptor_hist_128",
    "mosaic_sift_orientation_hist_peaks",
    "mosaic_tma_local_correlation_nhwc",
    "mosaic_tma_mvs_bilateral_precompute",
    "mosaic_tma_separable_blur_2d",
    "pack_mvs_src_quads",
    "solve_spd_dense_batched_gpu",
    "solve_spd_dense_gpu",
]

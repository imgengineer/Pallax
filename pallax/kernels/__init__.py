"""JAX/CUDA acceleration infrastructure: Mosaic GPU Pallas kernels, AOT cache, bucketing & SPMD."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CONCURRENT": ("pallax.kernels.compilation", "CONCURRENT"),
    "NO_AUTOTUNING": ("pallax.kernels.compilation", "NO_AUTOTUNING"),
    "NO_AUTOTUNING_CONCURRENT": ("pallax.kernels.compilation", "NO_AUTOTUNING_CONCURRENT"),
    "activate_aot_bundle": ("pallax.kernels.aot_cache", "activate_aot_bundle"),
    "batch_project_observations": ("pallax.kernels.runtime", "batch_project_observations"),
    "batch_project_observations_jax": ("pallax.kernels.runtime", "batch_project_observations_jax"),
    "bucket_size": ("pallax.kernels.buckets", "bucket_size"),
    "clear_active_aot_bundle": ("pallax.kernels.aot_cache", "clear_active_aot_bundle"),
    "coarse_bucket_size": ("pallax.kernels.buckets", "coarse_bucket_size"),
    "compile_in_threads": ("pallax.kernels.compilation", "compile_in_threads"),
    "compile_mosaic_kernels_parallel": ("pallax.kernels.compilation", "compile_mosaic_kernels_parallel"),
    "configure_jax_runtime": ("pallax.kernels.runtime", "configure_jax_runtime"),
    "export_pallax_aot_bundle": ("pallax.kernels.aot_cache", "export_pallax_aot_bundle"),
    "export_function_aot": ("pallax.kernels.aot_cache", "export_function_aot"),
    "fused_dot_product_attention": ("pallax.kernels.runtime", "fused_dot_product_attention"),
    "get_active_aot_kernel": ("pallax.kernels.aot_cache", "get_active_aot_kernel"),
    "get_data_mesh": ("pallax.kernels.distributed", "get_data_mesh"),
    "gpu_compiler_options": ("pallax.kernels.compilation", "gpu_compiler_options"),
    "has_cudnn_sdpa": ("pallax.kernels.runtime", "has_cudnn_sdpa"),
    "has_cudnn_sdpa_masked": ("pallax.kernels.runtime", "has_cudnn_sdpa_masked"),
    "has_mosaic_gpu": ("pallax.kernels.mosaic", "has_mosaic_gpu"),
    "is_gpu_backend": ("pallax.kernels.runtime", "is_gpu_backend"),
    "load_pallax_aot_bundle": ("pallax.kernels.aot_cache", "load_pallax_aot_bundle"),
    "load_function_aot": ("pallax.kernels.aot_cache", "load_function_aot"),
    "make_data_sharding": ("pallax.kernels.distributed", "make_data_sharding"),
    "mosaic_caspar_tiled_bc_linearize": ("pallax.kernels.mosaic", "mosaic_caspar_tiled_bc_linearize"),
    "mosaic_caspar_tiled_schur_bwd": ("pallax.kernels.mosaic", "mosaic_caspar_tiled_schur_bwd"),
    "mosaic_caspar_tiled_schur_fwd": ("pallax.kernels.mosaic", "mosaic_caspar_tiled_schur_fwd"),
    "mosaic_caspar_tiled_schur_precond": ("pallax.kernels.mosaic", "mosaic_caspar_tiled_schur_precond"),
    "mosaic_dog_extrema_3d": ("pallax.kernels.mosaic", "mosaic_dog_extrema_3d"),
    "mosaic_homography_msac_scores": ("pallax.kernels.mosaic", "mosaic_homography_msac_scores"),
    "mosaic_local_correlation_nhwc": ("pallax.kernels.mosaic", "mosaic_local_correlation_nhwc"),
    "mosaic_match_descriptors_top2": ("pallax.kernels.mosaic", "mosaic_match_descriptors_top2"),
    "mosaic_mvs_eval_cost_pair": ("pallax.kernels.mosaic", "mosaic_mvs_eval_cost_pair"),
    "mosaic_mvs_precompute_ref_bilateral": ("pallax.kernels.mosaic", "mosaic_mvs_precompute_ref_bilateral"),
    "mosaic_mvs_propagate_planes_8nb": ("pallax.kernels.mosaic", "mosaic_mvs_propagate_planes_8nb"),
    "mosaic_pnp_msac_scores": ("pallax.kernels.mosaic", "mosaic_pnp_msac_scores"),
    "mosaic_sampson_msac_scores": ("pallax.kernels.mosaic", "mosaic_sampson_msac_scores"),
    "mosaic_separable_blur_2d": ("pallax.kernels.mosaic", "mosaic_separable_blur_2d"),
    "mosaic_sift_descriptor_hist_128": ("pallax.kernels.mosaic", "mosaic_sift_descriptor_hist_128"),
    "mosaic_sift_orientation_hist_peaks": ("pallax.kernels.mosaic", "mosaic_sift_orientation_hist_peaks"),
    "num_devices": ("pallax.kernels.distributed", "num_devices"),
    "pad_array": ("pallax.kernels.buckets", "pad_array"),
    "pad_camera_pose_tables": ("pallax.kernels.buckets", "pad_camera_pose_tables"),
    "pad_with_mask": ("pallax.kernels.buckets", "pad_with_mask"),
    "pallax_jit": ("pallax.kernels.compilation", "pallax_jit"),
    "paused_gc": ("pallax.kernels.compilation", "paused_gc"),
    "pinned_host_sharding": ("pallax.kernels.runtime", "pinned_host_sharding"),
    "put_pinned_host": ("pallax.kernels.runtime", "put_pinned_host"),
    "sample_distinct_indices": ("pallax.kernels.buckets", "sample_distinct_indices"),
    "sample_distinct_indices_batch_gpu": ("pallax.kernels.buckets", "sample_distinct_indices_batch_gpu"),
    "sample_distinct_indices_from_key": ("pallax.kernels.buckets", "sample_distinct_indices_from_key"),
    "shard_batch": ("pallax.kernels.distributed", "shard_batch"),
    "sharded_extract_sift_batch": ("pallax.kernels.distributed", "sharded_extract_sift_batch"),
    "sharded_match_pairs_batch": ("pallax.kernels.distributed", "sharded_match_pairs_batch"),
    "sharded_patchmatch_mvs": ("pallax.kernels.distributed", "sharded_patchmatch_mvs"),
    "sharded_verify_two_view_batch": ("pallax.kernels.distributed", "sharded_verify_two_view_batch"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("aot_cache", "buckets", "compilation", "distributed", "mosaic", "runtime",))

__all__ = sorted(_LAZY_EXPORTS)

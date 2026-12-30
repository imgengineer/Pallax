"""Pure JAX-CUDA pretrained RoMa v2 (``Parskatt/RoMaV2``, ``romav2.0.1.pt``) dense matcher.

Zero PyTorch / ONNX runtime dependency. Implements the full two-stage RoMa v2 architecture:
  1. Frozen ``DINOv3 ViT-L/16`` backbone (``jax.lax.scan``, 24 layers, 2D axial RoPE, reg4,
     masked k-bias) returning intermediate layers ``[11, 17]`` AND a zero-cost 2048-D global
     retrieval descriptor ``[CLS, mean(patch)]``.
  2. Multi-View ``MatchTransformer`` (ViT-B, 12 alternating cross-view / per-view RoPE blocks
     via 6 paired ``jax.lax.scan`` steps) + cosine correlation Fourier match embeddings +
     ``DPTHead`` coarse warp & overlap predictor at 1/4 resolution.
  3. ``VGG19_BN[:27]`` fine feature pyramid (scales 1, 2, 4 with folded eval BatchNorm).
  4. Progressive ``ConvRefiners`` (scales 4, 2, 1) with memory-fused Mosaic GPU / factorized
     XLA ``local_correlation`` (no ``(C, H, W, K)`` VRAM explosion).
  5. On-device & CPU spatially stratified balanced sampling +
     ``merge_dense_matches_to_sfm_tracks`` for multi-view subpixel SfM track construction.
"""

from __future__ import annotations

from pallax.nn.romav2.modules import (
    RoMaV2,
    RoMaV2ConvRefiner,
    RoMaV2DINOBackbone,
    RoMaV2DPTHead,
    RoMaV2DPTRefineUnit,
    RoMaV2Matcher,
    RoMaV2RefinerPyramid,
    RoMaV2VGG19Fine,
)
from pallax.nn.romav2.runner import (
    RoMaV2CachedImage,
    RoMaV2JAX,
    _bicubic_resize_imagenet_nhwc,
    _prepare_rgb_host_for_gpu,
    _preprocess_rgb_batch_nhwc_gpu,
)
from pallax.nn.romav2.spec import (
    ROMAV2_CHECKPOINT_URL,
    ROMAV2_SETTINGS,
    RoMaV2ArchSpec,
    _build_axial_rope_sincos,
    _dinov3_backbone_forward,
    _get_normalized_grid_jax,
    _infer_romav2_dims,
    _pack_dino_params,
    _pack_vit_block_stack,
    bhwc_grid_sample_zero_jax,
    local_correlation_scan_jax,
)
from pallax.nn.romav2.tracks import (
    _load_romav2_cached,
    _romav2_cached_nbytes,
    _save_romav2_cached,
    extract_and_match_romav2_collection,
    merge_dense_matches_to_sfm_tracks,
    sample_stratified_correspondences,
)

__all__ = [
    "ROMAV2_CHECKPOINT_URL",
    "ROMAV2_SETTINGS",
    "RoMaV2",
    "RoMaV2ArchSpec",
    "RoMaV2CachedImage",
    "RoMaV2ConvRefiner",
    "RoMaV2DINOBackbone",
    "RoMaV2DPTHead",
    "RoMaV2DPTRefineUnit",
    "RoMaV2JAX",
    "RoMaV2Matcher",
    "RoMaV2RefinerPyramid",
    "RoMaV2VGG19Fine",
    "_bicubic_resize_imagenet_nhwc",
    "_build_axial_rope_sincos",
    "_dinov3_backbone_forward",
    "_get_normalized_grid_jax",
    "_infer_romav2_dims",
    "_load_romav2_cached",
    "_pack_dino_params",
    "_pack_vit_block_stack",
    "_prepare_rgb_host_for_gpu",
    "_preprocess_rgb_batch_nhwc_gpu",
    "_romav2_cached_nbytes",
    "_save_romav2_cached",
    "bhwc_grid_sample_zero_jax",
    "extract_and_match_romav2_collection",
    "local_correlation_scan_jax",
    "merge_dense_matches_to_sfm_tracks",
    "sample_stratified_correspondences",
]

"""Classical GPU SIFT / DSP-SIFT extraction, cuBLAS descriptor matching & VocabTree retrieval."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ImageFeatures": ("pallax.features.sift", "ImageFeatures"),
    "ImageMeta": ("pallax.features.sift", "ImageMeta"),
    "SiftQueue": ("pallax.features.sift", "SiftQueue"),
    "VocabTreeGPU": ("pallax.features.matching", "VocabTreeGPU"),
    "enqueue_sift_from_gray": ("pallax.features.sift", "enqueue_sift_from_gray"),
    "extract_sift_batch_gpu": ("pallax.features.sift", "extract_sift_batch_gpu"),
    "extract_sift_from_file": ("pallax.features.sift", "extract_sift_from_file"),
    "extract_sift_from_gray": ("pallax.features.sift", "extract_sift_from_gray"),
    "finalize_sift_from_pending": ("pallax.features.sift", "finalize_sift_from_pending"),
    "generate_image_pairs": ("pallax.features.matching", "generate_image_pairs"),
    "keypoints_in_mask": ("pallax.features.sift", "keypoints_in_mask"),
    "load_image_gray_rgb": ("pallax.features.sift", "load_image_gray_rgb"),
    "load_image_metas": ("pallax.features.sift", "load_image_metas"),
    "match_image_pairs_gpu": ("pallax.features.matching", "match_image_pairs_gpu"),
    "retrieve_pairs_from_global_descriptors": ("pallax.features.matching", "retrieve_pairs_from_global_descriptors"),
    "transitive_match_pairs": ("pallax.features.matching", "transitive_match_pairs"),
    "write_faiss_flat_index": ("pallax.features.matching", "write_faiss_flat_index"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("matching", "sift",))

__all__ = sorted(_LAZY_EXPORTS)

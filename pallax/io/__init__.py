"""I/O adapters for COLMAP binary/text/PLY models, SQLite database.db, and model tools."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ColmapDatabase": ("pallax.io.database", "ColmapDatabase"),
    "Point3D": ("pallax.io.colmap", "Point3D"),
    "PosePrior": ("pallax.io.database", "PosePrior"),
    "Reconstruction": ("pallax.io.colmap", "Reconstruction"),
    "RegisteredImage": ("pallax.io.colmap", "RegisteredImage"),
    "RigRecord": ("pallax.io.database", "RigRecord"),
    "RigSensorRecord": ("pallax.io.database", "RigSensorRecord"),
    "align_model_orientation": ("pallax.io.model_tools", "align_model_orientation"),
    "align_model_sim3_ransac": ("pallax.io.model_tools", "align_model_sim3_ransac"),
    "analyze_reconstruction": ("pallax.io.model_tools", "analyze_reconstruction"),
    "apply_sim3_to_reconstruction": ("pallax.io.model_tools", "apply_sim3_to_reconstruction"),
    "cluster_reconstruction": ("pallax.io.model_tools", "cluster_reconstruction"),
    "compare_reconstructions": ("pallax.io.model_tools", "compare_reconstructions"),
    "convert_reconstruction": ("pallax.io.model_tools", "convert_reconstruction"),
    "crop_reconstruction": ("pallax.io.model_tools", "crop_reconstruction"),
    "delete_images_from_reconstruction": ("pallax.io.model_tools", "delete_images_from_reconstruction"),
    "estimate_sim3_ransac": ("pallax.io.model_tools", "estimate_sim3_ransac"),
    "export_bundler": ("pallax.io.model_tools", "export_bundler"),
    "export_cam_files": ("pallax.io.model_tools", "export_cam_files"),
    "export_nvm": ("pallax.io.model_tools", "export_nvm"),
    "export_vrml": ("pallax.io.model_tools", "export_vrml"),
    "extract_colors_for_reconstruction": ("pallax.io.model_tools", "extract_colors_for_reconstruction"),
    "filter_reconstruction_images": ("pallax.io.model_tools", "filter_reconstruction_images"),
    "filter_reconstruction_points": ("pallax.io.model_tools", "filter_reconstruction_points"),
    "generate_synthetic_dataset": ("pallax.io.model_tools", "generate_synthetic_dataset"),
    "image_ids_to_pair_id": ("pallax.io.database", "image_ids_to_pair_id"),
    "load_transform_matrix_txt": ("pallax.io.model_tools", "load_transform_matrix_txt"),
    "merge_databases": ("pallax.io.database", "merge_databases"),
    "merge_reconstructions": ("pallax.io.model_tools", "merge_reconstructions"),
    "pair_id_to_image_ids": ("pallax.io.database", "pair_id_to_image_ids"),
    "read_ply": ("pallax.io.colmap", "read_ply"),
    "read_reconstruction": ("pallax.io.colmap", "read_reconstruction"),
    "rebuild_database": ("pallax.io.database", "rebuild_database"),
    "split_reconstruction": ("pallax.io.model_tools", "split_reconstruction"),
    "transform_reconstruction": ("pallax.io.model_tools", "transform_reconstruction"),
    "umeyama_sim3": ("pallax.io.model_tools", "umeyama_sim3"),
    "umeyama_sim3_jax": ("pallax.io.model_tools", "umeyama_sim3_jax"),
    "write_ply": ("pallax.io.colmap", "write_ply"),
    "write_reconstruction": ("pallax.io.colmap", "write_reconstruction"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("colmap", "database", "model_tools",))

__all__ = sorted(_LAZY_EXPORTS)

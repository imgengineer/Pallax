"""COLMAP-compatible sparse model manipulation and analysis tools.

Decomposed into cohesive submodules:
  - ``sim3``: JAX-accelerated Umeyama Sim(3), batched GPU RANSAC, alignment & transforms
  - ``ops``: Model merging, cropping, clustering, splitting, GPU point filtering, comparison & colors
  - ``exporters``: BIN/TXT/PLY/NVM/Bundler/VRML/CAM conversion & transform text reader
  - ``synthetic``: Batched JAX synthetic dataset generator
"""

from __future__ import annotations

from pallax.io.model_tools.exporters import (
    convert_reconstruction,
    export_bundler,
    export_cam_files,
    export_nvm,
    export_vrml,
    load_transform_matrix_txt,
)
from pallax.io.model_tools.ops import (
    _subset_reconstruction_by_images,
    analyze_reconstruction,
    cluster_reconstruction,
    compare_reconstructions,
    crop_reconstruction,
    delete_images_from_reconstruction,
    extract_colors_for_reconstruction,
    filter_reconstruction_images,
    filter_reconstruction_points,
    merge_reconstructions,
    split_reconstruction,
)
from pallax.io.model_tools.sim3 import (
    align_model_orientation,
    align_model_sim3_ransac,
    apply_sim3_to_reconstruction,
    estimate_sim3_ransac,
    transform_reconstruction,
    umeyama_sim3,
    umeyama_sim3_jax,
)
from pallax.io.model_tools.synthetic import (
    _generate_synthetic_dataset,
    generate_synthetic_dataset,
)

__all__ = [
    "_generate_synthetic_dataset",
    "_subset_reconstruction_by_images",
    "align_model_orientation",
    "align_model_sim3_ransac",
    "analyze_reconstruction",
    "apply_sim3_to_reconstruction",
    "cluster_reconstruction",
    "compare_reconstructions",
    "convert_reconstruction",
    "crop_reconstruction",
    "delete_images_from_reconstruction",
    "estimate_sim3_ransac",
    "export_bundler",
    "export_cam_files",
    "export_nvm",
    "export_vrml",
    "extract_colors_for_reconstruction",
    "filter_reconstruction_images",
    "filter_reconstruction_points",
    "generate_synthetic_dataset",
    "load_transform_matrix_txt",
    "merge_reconstructions",
    "split_reconstruction",
    "transform_reconstruction",
    "umeyama_sim3",
    "umeyama_sim3_jax",
]

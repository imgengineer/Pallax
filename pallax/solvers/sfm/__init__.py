"""Pure JAX-CUDA Incremental Structure-from-Motion (SfM) Mapper.

Implements the complete COLMAP incremental mapping pipeline:
  1. SceneGraph construction from verified two-view geometries.
  2. Initial pair selection (focal priors, correspondences and parallax) &
     two-view triangulation + initial GPU Bundle Adjustment.
  3. Next-best-view selection with spatial 4x4 grid coverage scoring.
  4. GPU Lambda-Twist P3P-RANSAC + LM absolute pose estimation.
  5. Track completion, track merging, and GPU two-view triangulation + refinement.
  6. Local GPU Schur-Complement BA around newly registered cameras (with fixed
     boundary covisible cameras).
  7. Periodic & final Global GPU BA (jointly refining poses, 3D points, focal
     lengths, and distortion) + geometric outlier filtering + re-triangulation.
"""

from __future__ import annotations

from pallax.features.sift import ImageMeta
from pallax.solvers.sfm.mapper import IncrementalSfMMapper
from pallax.solvers.sfm.models import (
    reconstruct_multiple_models,
    register_images_into_model,
    triangulate_points_from_poses,
)
from pallax.solvers.sfm.scene_graph import SceneGraph, _ContiguousPointDict
from pallax.geometry.two_view import estimate_two_view_geometry

__all__ = [
    "ImageMeta",
    "IncrementalSfMMapper",
    "SceneGraph",
    "_ContiguousPointDict",
    "estimate_two_view_geometry",
    "reconstruct_multiple_models",
    "register_images_into_model",
    "triangulate_points_from_poses",
]

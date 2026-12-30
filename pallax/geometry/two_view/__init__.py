"""Pure JAX-CUDA two-view geometric verification (7-pt F, 8-pt E, 4-pt H RANSAC + pose recovery).

Covers all official COLMAP ``TwoViewGeometry`` estimation modes:
  - Calibrated Essential Matrix RANSAC + LO-RANSAC + 5-DoF ``SO(3) x S^2`` Sampson LM.
  - Exact 7-point Fundamental Matrix minimal solver (all 3 cubic roots) + Uncalibrated F-RANSAC.
  - 4-point Homography RANSAC for ``PLANAR`` / ``PANORAMIC`` / ``PLANAR_OR_PANORAMIC`` classification.
  - Watermark correspondence detection (``WATERMARK``).
  - Optional epipolar-guided rematching after initial verification.
"""

from .calibration import (
    _get_camera_focal as _get_camera_focal,
    calibrate_focal_lengths_from_fundamental,
    detect_watermark,
)
from .homography import decompose_homography_matrix, refine_homography_fp64
from .solvers import (
    _project_essential_manifold as _project_essential_manifold,
    decompose_essential_and_recover_pose,
    five_point_essential,
    refine_relative_pose_sampson,
    seven_point_fundamental,
)
from .pose_recovery import (
    TwoViewGeometry,
    _prepare_two_view_points_batch_gpu as _prepare_two_view_points_batch_gpu,
    recover_relative_poses,
)
from .verify import (
    estimate_fundamental_ransac,
    estimate_two_view_geometry,
)
from .batch_verify import verify_image_pairs_batch

__all__ = [
    "TwoViewGeometry",
    "calibrate_focal_lengths_from_fundamental",
    "decompose_essential_and_recover_pose",
    "decompose_homography_matrix",
    "detect_watermark",
    "estimate_fundamental_ransac",
    "estimate_two_view_geometry",
    "recover_relative_poses",
    "five_point_essential",
    "refine_homography_fp64",
    "refine_relative_pose_sampson",
    "seven_point_fundamental",
    "verify_image_pairs_batch",
]

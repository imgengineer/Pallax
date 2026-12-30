"""Pure functional JAX 3D geometry, camera models, triangulation, PnP, two-view & undistortion."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CAMERA_MODEL_IDS": ("pallax.geometry.camera", "CAMERA_MODEL_IDS"),
    "CAMERA_MODEL_NAMES": ("pallax.geometry.camera", "CAMERA_MODEL_NAMES"),
    "CAMERA_MODEL_NUM_PARAMS": ("pallax.geometry.camera", "CAMERA_MODEL_NUM_PARAMS"),
    "Camera": ("pallax.geometry.camera", "Camera"),
    "FAMILY_SLOT": ("pallax.geometry.camera", "FAMILY_SLOT"),
    "PnPResult": ("pallax.geometry.pnp", "PnPResult"),
    "TwoViewGeometry": ("pallax.geometry.two_view", "TwoViewGeometry"),
    "UNIFIED_DIM": ("pallax.geometry.camera", "UNIFIED_DIM"),
    "UndistortedView": ("pallax.geometry.undistort", "UndistortedView"),
    "analytical_brown_conrady_jac": ("pallax.geometry.camera", "analytical_brown_conrady_jac"),
    "camera_center": ("pallax.geometry.se3", "camera_center"),
    "check_camera_intrinsics_valid": ("pallax.geometry.camera", "check_camera_intrinsics_valid"),
    "cubic_det_coeffs": ("pallax.geometry.se3", "cubic_det_coeffs"),
    "essential_from_pose": ("pallax.geometry.se3", "essential_from_pose"),
    "estimate_absolute_pose": ("pallax.geometry.pnp", "estimate_absolute_pose"),
    "estimate_two_view_geometry": ("pallax.geometry.two_view", "estimate_two_view_geometry"),
    "five_point_essential": ("pallax.geometry.two_view", "five_point_essential"),
    "fundamental_from_essential": ("pallax.geometry.se3", "fundamental_from_essential"),
    "normalize_points_2d": ("pallax.geometry.se3", "normalize_points_2d"),
    "p3p_lambda_twist": ("pallax.geometry.pnp", "p3p_lambda_twist"),
    "project_cam_points": ("pallax.geometry.camera", "project_cam_points"),
    "qvec_to_rotmat": ("pallax.geometry.se3", "qvec_to_rotmat"),
    "qvec_to_rotmat_np": ("pallax.geometry.se3", "qvec_to_rotmat_np"),
    "recover_relative_poses": ("pallax.geometry.two_view", "recover_relative_poses"),
    "rectify_stereo_pair_gpu": ("pallax.geometry.undistort", "rectify_stereo_pair_gpu"),
    "refine_pnp_lm": ("pallax.geometry.pnp", "refine_pnp_lm"),
    "refine_two_view_points": ("pallax.geometry.triangulation", "refine_two_view_points"),
    "rodrigues_to_rotmat": ("pallax.geometry.se3", "rodrigues_to_rotmat"),
    "rotation_angle_rad": ("pallax.geometry.se3", "rotation_angle_rad"),
    "rotmat_to_qvec": ("pallax.geometry.se3", "rotmat_to_qvec"),
    "rotmat_to_qvec_np": ("pallax.geometry.se3", "rotmat_to_qvec_np"),
    "rotmat_to_rodrigues": ("pallax.geometry.se3", "rotmat_to_rodrigues"),
    "sampson_error_sq": ("pallax.geometry.se3", "sampson_error_sq"),
    "se3_compose": ("pallax.geometry.se3", "se3_compose"),
    "se3_invert": ("pallax.geometry.se3", "se3_invert"),
    "se3_transform": ("pallax.geometry.se3", "se3_transform"),
    "skew": ("pallax.geometry.se3", "skew"),
    "symmetric_transfer_error_sq": ("pallax.geometry.se3", "symmetric_transfer_error_sq"),
    "to_homogeneous": ("pallax.geometry.se3", "to_homogeneous"),
    "triangulate_and_filter_two_view": ("pallax.geometry.triangulation", "triangulate_and_filter_two_view"),
    "triangulate_multiview_dlt": ("pallax.geometry.triangulation", "triangulate_multiview_dlt"),
    "triangulate_two_view_dlt": ("pallax.geometry.triangulation", "triangulate_two_view_dlt"),
    "triangulation_angle_rad": ("pallax.geometry.se3", "triangulation_angle_rad"),
    "undistort_reconstruction": ("pallax.geometry.undistort", "undistort_reconstruction"),
    "undistort_standalone_images": ("pallax.geometry.undistort", "undistort_standalone_images"),
    "undistort_views_batch": ("pallax.geometry.undistort", "undistort_views_batch"),
    "unproject_keypoints_chunked": ("pallax.geometry.camera", "unproject_keypoints_chunked"),
    "unproject_pixels": ("pallax.geometry.camera", "unproject_pixels"),
    "unproject_pixels_brown_conrady": ("pallax.geometry.camera", "unproject_pixels_brown_conrady"),
    "verify_image_pairs_batch": ("pallax.geometry.two_view", "verify_image_pairs_batch"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("camera", "pnp", "se3", "triangulation", "two_view", "undistort",))

__all__ = sorted(_LAZY_EXPORTS)

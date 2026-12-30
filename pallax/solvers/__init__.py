"""Pure JAX optimization & Structure-from-Motion solvers (BA, Incremental, Global, Hierarchical, Rig)."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "BAResult": ("pallax.solvers.bundle_adjustment", "BAResult"),
    "GlobalSfMMapper": ("pallax.solvers.global_sfm", "GlobalSfMMapper"),
    "IncrementalSfMMapper": ("pallax.solvers.sfm", "IncrementalSfMMapper"),
    "RigBAResult": ("pallax.solvers.bundle_adjustment", "RigBAResult"),
    "RigCameraSpec": ("pallax.solvers.rig", "RigCameraSpec"),
    "RigSpec": ("pallax.solvers.rig", "RigSpec"),
    "configure_database_rigs": ("pallax.solvers.rig", "configure_database_rigs"),
    "convert_pose_priors_to_cartesian": ("pallax.solvers.global_sfm", "convert_pose_priors_to_cartesian"),
    "load_rig_config_json": ("pallax.solvers.rig", "load_rig_config_json"),
    "reconstruct_multiple_global_models": ("pallax.solvers.global_sfm", "reconstruct_multiple_global_models"),
    "reconstruct_multiple_models": ("pallax.solvers.sfm", "reconstruct_multiple_models"),
    "register_images_into_model": ("pallax.solvers.sfm", "register_images_into_model"),
    "run_bundle_adjustment": ("pallax.solvers.bundle_adjustment", "run_bundle_adjustment"),
    "run_bundle_adjustment_scene": ("pallax.solvers.bundle_adjustment", "run_bundle_adjustment_scene"),
    "run_hierarchical_sfm": ("pallax.solvers.hierarchical", "run_hierarchical_sfm"),
    "run_rig_bundle_adjustment": ("pallax.solvers.bundle_adjustment", "run_rig_bundle_adjustment"),
    "run_rig_bundle_adjustment_on_reconstruction": ("pallax.solvers.rig", "run_rig_bundle_adjustment_on_reconstruction"),
    "save_rig_config_json": ("pallax.solvers.rig", "save_rig_config_json"),
    "solve_global_positioning_joint_gpu": ("pallax.solvers.global_sfm", "solve_global_positioning_joint_gpu"),
    "solve_global_rotations_gpu": ("pallax.solvers.global_sfm", "solve_global_rotations_gpu"),
    "triangulate_points_from_poses": ("pallax.solvers.sfm", "triangulate_points_from_poses"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("bundle_adjustment", "global_sfm", "hierarchical", "rig", "sfm",))

__all__ = sorted(_LAZY_EXPORTS)

"""Compatibility barrel re-exporting GLOMAP rotation averaging and global positioning solvers."""

from __future__ import annotations

from pallax.config import GlobalSfMConfig as GlobalSfMConfig
from .positioning import (
    _align_sim3_robust as _align_sim3_robust,
    _pos_edge_dir_res as _pos_edge_dir_res,
    _solve_global_positioning_joint_jit as _solve_global_positioning_joint_jit,
    _solve_global_positions_jit as _solve_global_positions_jit,
    convert_pose_priors_to_cartesian,
    solve_global_positioning_joint_gpu,
    solve_global_positions_gpu,
)
from .rotation_averaging import (
    _analytical_so3_grav_jac as _analytical_so3_grav_jac,
    _analytical_so3_rot_edge_jacs as _analytical_so3_rot_edge_jacs,
    _compute_triplet_stats as _compute_triplet_stats,
    _connected_components as _connected_components,
    _filter_view_graph_triplets as _filter_view_graph_triplets,
    _get_dir_R as _get_dir_R,
    _mst_initial_rotations as _mst_initial_rotations,
    _rot_align_vectors as _rot_align_vectors,
    _rot_err_deg_np as _rot_err_deg_np,
    _solve_global_rotations_jit as _solve_global_rotations_jit,
    solve_global_rotations_gpu,
)

__all__ = [
    "GlobalSfMConfig",
    "convert_pose_priors_to_cartesian",
    "solve_global_positioning_joint_gpu",
    "solve_global_positions_gpu",
    "solve_global_rotations_gpu",
]

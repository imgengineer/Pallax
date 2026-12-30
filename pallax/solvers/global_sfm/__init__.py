"""GLOMAP-style global reconstruction in JAX.

Initialize rotations on a spanning tree and refine them with L1 and Geman-McClure
weights. Joint positioning estimates camera centers, points and positive observation
scales using a Huber loss. Calibrated rigs use relative baselines to initialize
disjoint views. Optional pose priors anchor the scene before bundle adjustment.
"""

from .mapper import GlobalSfMMapper, reconstruct_multiple_global_models
from .solvers import (
    GlobalSfMConfig,
    _align_sim3_robust as _align_sim3_robust,
    _analytical_so3_grav_jac as _analytical_so3_grav_jac,
    _analytical_so3_rot_edge_jacs as _analytical_so3_rot_edge_jacs,
    _filter_view_graph_triplets as _filter_view_graph_triplets,
    convert_pose_priors_to_cartesian,
    solve_global_positioning_joint_gpu,
    solve_global_positions_gpu,
    solve_global_rotations_gpu,
)
from .tracks import (
    _TrackCSR as _TrackCSR,
    _build_consistent_tracks as _build_consistent_tracks,
    _csr_to_tracks as _csr_to_tracks,
    _extend_tracks_conflict_free as _extend_tracks_conflict_free,
    _tracks_to_csr as _tracks_to_csr,
)

__all__ = [
    "GlobalSfMConfig",
    "GlobalSfMMapper",
    "convert_pose_priors_to_cartesian",
    "reconstruct_multiple_global_models",
    "solve_global_positioning_joint_gpu",
    "solve_global_positions_gpu",
    "solve_global_rotations_gpu",
]

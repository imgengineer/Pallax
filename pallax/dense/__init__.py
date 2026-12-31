"""Pure JAX dense 3D reconstruction: PatchMatch MVS, Stereo Fusion, and Surface Meshing."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DelaunayWalkState": ("pallax.dense.meshing", "DelaunayWalkState"),
    "DenseViewEstimate": ("pallax.dense.mvs", "DenseViewEstimate"),
    "DiskLRUArrayCache": ("pallax.dense.mvs", "DiskLRUArrayCache"),
    "FusedPointCloud": ("pallax.dense.fusion", "FusedPointCloud"),
    "FusionParams": ("pallax.dense.fusion", "FusionParams"),
    "FusionPoolState": ("pallax.dense.fusion", "FusionPoolState"),
    "FusionViewBank": ("pallax.dense.fusion", "FusionViewBank"),
    "MVSRefPrecomp": ("pallax.dense.mvs", "MVSRefPrecomp"),
    "NCCAccum": ("pallax.dense.mvs", "NCCAccum"),
    "TriangleMesh": ("pallax.dense.meshing", "TriangleMesh"),
    "delaunay_surface_reconstruction": ("pallax.dense.meshing", "delaunay_surface_reconstruction"),
    "fuse_dense_views": ("pallax.dense.fusion", "fuse_dense_views"),
    "poisson_surface_reconstruction": ("pallax.dense.meshing", "poisson_surface_reconstruction"),
    "run_patchmatch_mvs": ("pallax.dense.mvs", "run_patchmatch_mvs"),
    "select_source_views_and_depth_ranges": ("pallax.dense.mvs", "select_source_views_and_depth_ranges"),
    "tsdf_surface_reconstruction": ("pallax.dense.meshing", "tsdf_surface_reconstruction"),
    "write_dense_maps": ("pallax.dense.mvs", "write_dense_maps"),
    "write_mesh_ply": ("pallax.dense.meshing", "write_mesh_ply"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("fusion", "meshing", "mvs",))

__all__ = sorted(_LAZY_EXPORTS)

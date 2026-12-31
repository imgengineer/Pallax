"""GPU RANSAC single-pair two-view geometric verification and batched RANSAC kernels."""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import (
    bucket_size,
    coarse_bucket_size,
    pad_array,
    pad_with_mask,
    sample_distinct_indices_from_key,
)
from pallax.kernels.compilation import pallax_jit
from pallax.types import TwoViewRansacState
from pallax.geometry.camera import FAMILY_SLOT, Camera, unproject_keypoints_chunked
from pallax.config import MatchConfig, TwoViewConfig
from pallax.geometry.se3 import (
    fundamental_from_essential,
    sampson_error_sq,
    se3_transform,
    symmetric_transfer_error_sq,
    triangulation_angle_rad,
)
from pallax.features.matching import guided_match_descriptors
from pallax.kernels.mosaic import (
    mosaic_homography_msac_scores,
    mosaic_sampson_msac_scores,
)
from pallax.geometry.triangulation import triangulate_two_view_dlt
from .calibration import detect_watermark
from .homography import _refine_and_recover_planar_pose
from .pose_recovery import (
    TwoViewGeometry,
    _prepare_two_view_points_batch_gpu as _prepare_two_view_points_batch_gpu,
    _prepare_two_view_points_bc_batch_gpu as _prepare_two_view_points_bc_batch_gpu,
    _prepare_two_view_points_bc_gpu as _prepare_two_view_points_bc_gpu,
    _prepare_two_view_points_gpu as _prepare_two_view_points_gpu,
    _ransac_required_iters as _ransac_required_iters,
    recover_relative_poses as recover_relative_poses,
)
from .solvers import (
    _eight_point_essential,
    _four_point_homography,
    _weighted_eight_point_essential,
    _weighted_eight_point_fundamental,
    decompose_essential_and_recover_pose,
    five_point_essential,
    refine_relative_pose_sampson,
    seven_point_fundamental,
)


@pallax_jit
def _ransac_fundamental_7pt_gpu(
    px1: jnp.ndarray,
    px2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    idx_batch: jnp.ndarray,
    thresh_px: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fully vectorized GPU 7-point Fundamental Matrix MSAC-RANSAC (evaluates 3*I roots via Mosaic GPU)."""
    thresh_sq = thresh_px * thresh_px
    mask_f = valid_mask.astype(px1.dtype)
    invalid_cost = jnp.sum(mask_f) * thresh_sq + 1.0

    Fs_all, valids_all = jax.vmap(lambda idx: seven_point_fundamental(px1[idx], px2[idx]))(idx_batch)
    Fs_flat = Fs_all.reshape(-1, 3, 3)
    valids_flat = valids_all.reshape(-1)
    raw_costs = mosaic_sampson_msac_scores(Fs_flat, px1, px2, valid_mask, thresh_sq)
    costs_flat = jnp.where(valids_flat, raw_costs, invalid_cost)

    best_idx = jnp.argmin(costs_flat)
    best_F = Fs_flat[best_idx]
    best_cost = costs_flat[best_idx]
    best_valid = valids_flat[best_idx]
    inliers = best_valid & (sampson_error_sq(best_F, px1, px2) < thresh_sq) & valid_mask
    return best_F, inliers, best_cost, jnp.sum(inliers.astype(jnp.int32))


@pallax_jit
def _lo_polish_fundamental_gpu(
    F_init: jnp.ndarray,
    inliers_init: jnp.ndarray,
    px1: jnp.ndarray,
    px2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fused 3-iter FP64 weighted 8-pt LO-RANSAC polish for Fundamental matrix."""

    def body(_i, state):
        F_cur, in_cur = state
        n_cur = jnp.sum(in_cur.astype(jnp.int32))
        F_lo = _weighted_eight_point_fundamental(px1, px2, in_cur)
        in_lo = (sampson_error_sq(F_lo, px1, px2) < thresh_sq) & valid_mask
        n_lo = jnp.sum(in_lo.astype(jnp.int32))
        accept = (n_cur >= 8) & (n_lo >= n_cur) & jnp.all(jnp.isfinite(F_lo))
        return (jnp.where(accept, F_lo, F_cur), jnp.where(accept, in_lo, in_cur))

    return jax.lax.fori_loop(0, 3, body, (F_init, inliers_init))


@pallax_jit
def _ransac_essential_5pt_gpu(
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    valid_mask: jnp.ndarray,
    idx_batch: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    thresh_px: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fully vectorized bucketed GPU 5-point Nister Essential MSAC-RANSAC (evaluates 10*I roots via Mosaic GPU)."""
    dtype = px1_u.dtype
    thresh_sq = thresh_px * thresh_px
    mask_f = valid_mask.astype(dtype)
    invalid_cost = jnp.sum(mask_f) * thresh_sq + 1.0

    Es_64_all, valids_all = jax.vmap(lambda idx: five_point_essential(uv1[idx], uv2[idx]))(idx_batch)
    Es_flat = Es_64_all.astype(dtype).reshape(-1, 3, 3)
    valids_flat = valids_all.reshape(-1)
    Fs_flat = fundamental_from_essential(Es_flat, K1, K2)
    raw_costs = mosaic_sampson_msac_scores(Fs_flat, px1_u, px2_u, valid_mask, thresh_sq)
    costs_flat = jnp.where(valids_flat & jnp.isfinite(raw_costs), raw_costs, invalid_cost)

    best_idx = jnp.argmin(costs_flat)
    best_E = Es_flat[best_idx]
    best_cost = costs_flat[best_idx]
    best_valid = valids_flat[best_idx]
    best_F = fundamental_from_essential(best_E, K1, K2)
    inliers = best_valid & (sampson_error_sq(best_F, px1_u, px2_u) < thresh_sq) & valid_mask
    return best_E, inliers, best_cost, jnp.sum(inliers.astype(jnp.int32))


@pallax_jit
def _ransac_essential_gpu(
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    valid_mask: jnp.ndarray,
    idx_batch: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    thresh_px: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fully vectorized bucketed GPU MSAC-RANSAC for Essential matrix (Mosaic GPU scoring)."""
    thresh_sq = thresh_px * thresh_px
    Es = jax.vmap(lambda idx: _eight_point_essential(uv1[idx], uv2[idx]))(idx_batch)
    Fs = fundamental_from_essential(Es, K1, K2)
    costs = mosaic_sampson_msac_scores(Fs, px1_u, px2_u, valid_mask, thresh_sq)

    best_i = jnp.argmin(costs)
    best_E = Es[best_i]
    best_cost = costs[best_i]
    best_F = fundamental_from_essential(best_E, K1, K2)
    best_err_sq = sampson_error_sq(best_F, px1_u, px2_u)
    inliers = jnp.all(jnp.isfinite(best_E)) & (best_err_sq < thresh_sq) & valid_mask
    return best_E, inliers, best_cost, jnp.sum(inliers.astype(jnp.int32))


@pallax_jit
def _ransac_homography_gpu(
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    valid_mask: jnp.ndarray,
    idx_batch: jnp.ndarray,
    thresh_px: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fully vectorized bucketed GPU MSAC-RANSAC for Homography estimation (Mosaic GPU scoring)."""
    thresh_sq = thresh_px * thresh_px
    Hs = jax.vmap(lambda idx: _four_point_homography(px1_u[idx], px2_u[idx]))(idx_batch)
    costs = mosaic_homography_msac_scores(Hs, px1_u, px2_u, valid_mask, thresh_sq)

    best_i = jnp.argmin(costs)
    best_H = Hs[best_i]
    best_cost = costs[best_i]
    inliers = (symmetric_transfer_error_sq(best_H, px1_u, px2_u) < thresh_sq) & valid_mask
    return best_H, inliers, best_cost, jnp.sum(inliers.astype(jnp.int32))


@pallax_jit
def _verify_refined_pose_gpu(
    R_ref, t_ref, E_ref, uv1, uv2, px1_u, px2_u, valid_mask, K1, K2, thresh_sq
):
    F_ref = fundamental_from_essential(E_ref, K1, K2)
    sampson_inliers = (sampson_error_sq(F_ref, px1_u, px2_u) < thresh_sq) & valid_mask
    I3, z3 = jnp.eye(3, dtype=E_ref.dtype), jnp.zeros(3, dtype=E_ref.dtype)
    pts3d = triangulate_two_view_dlt(I3, z3, R_ref, t_ref, uv1, uv2)
    pts2_c = se3_transform(R_ref, t_ref, pts3d)
    cheiral_ref = (
        sampson_inliers
        & (pts3d[:, 2] > 1e-4)
        & (pts2_c[:, 2] > 1e-4)
        & (pts3d[:, 2] < 500.0)
        & (pts2_c[:, 2] < 500.0)
        & jnp.all(jnp.isfinite(pts3d), axis=-1)
    )
    C2 = -R_ref.T @ t_ref
    angs = jnp.degrees(triangulation_angle_rad(pts3d, z3, C2))
    med_tri = jnp.nanmedian(jnp.where(cheiral_ref, angs, jnp.nan))
    med_tri = jnp.where(jnp.isfinite(med_tri), med_tri, 0.0)
    return F_ref, cheiral_ref, med_tri


@pallax_jit
def _polish_and_verify_two_view_gpu(
    E_init: jnp.ndarray,
    inliers_init: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    valid_mask: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    thresh_sq: jnp.ndarray,
    huber_delta: jnp.ndarray,
):
    """Single-launch FP64 LO-RANSAC + pose decomposition + 5-DoF Sampson LM + cheirality check."""

    def _msac_eval(E_m):
        F_m = fundamental_from_essential(E_m, K1, K2)
        err_sq = sampson_error_sq(F_m, px1_u, px2_u)
        in_m = (err_sq < thresh_sq) & valid_mask
        clipped = jnp.where(jnp.isfinite(err_sq) & (err_sq < thresh_sq), err_sq, thresh_sq)
        cost_m = jnp.sum(jnp.where(valid_mask, clipped, 0.0))
        return in_m, cost_m

    _in_init_e, cost_init = _msac_eval(E_init)

    def lo_step(_i, state):
        E_cur, in_cur, cost_cur = state
        n_cur = jnp.sum(in_cur.astype(jnp.int32))
        E_lo = _weighted_eight_point_essential(uv1, uv2, in_cur)
        in_lo, cost_lo = _msac_eval(E_lo)
        accept = (n_cur >= 8) & (cost_lo < cost_cur) & jnp.all(jnp.isfinite(E_lo))
        return (
            jnp.where(accept, E_lo, E_cur),
            jnp.where(accept, in_lo, in_cur),
            jnp.where(accept, cost_lo, cost_cur),
        )

    E_best, inliers_e, _ = jax.lax.fori_loop(0, 3, lo_step, (E_init, inliers_init, cost_init))
    num_e_inliers = jnp.sum(inliers_e.astype(jnp.int32))

    R_init, t_init, cheiral_mask, med_init = decompose_essential_and_recover_pose(
        E_best, uv1, uv2, inliers_e
    )
    R_ref, t_ref, E_ref = refine_relative_pose_sampson(
        R_init, t_init, px1_u, px2_u, K1, K2, cheiral_mask, huber_delta
    )
    F_ref, cheiral_ref, med_tri_ref = _verify_refined_pose_gpu(
        R_ref, t_ref, E_ref, uv1, uv2, px1_u, px2_u, valid_mask, K1, K2, thresh_sq
    )

    F_init = fundamental_from_essential(E_best, K1, K2)
    err_sq_init = sampson_error_sq(F_init, px1_u, px2_u)
    clip_init = jnp.where(jnp.isfinite(err_sq_init) & (err_sq_init < thresh_sq), err_sq_init, thresh_sq)
    cost_init_c = jnp.sum(
        jnp.where(
            valid_mask,
            jnp.where(cheiral_mask, clip_init, thresh_sq),
            0.0,
        )
    )
    err_sq_ref = sampson_error_sq(F_ref, px1_u, px2_u)
    clip_ref = jnp.where(jnp.isfinite(err_sq_ref) & (err_sq_ref < thresh_sq), err_sq_ref, thresh_sq)
    cost_ref_c = jnp.sum(
        jnp.where(
            valid_mask,
            jnp.where(cheiral_ref, clip_ref, thresh_sq),
            0.0,
        )
    )

    n_cheiral_init = jnp.sum(cheiral_mask.astype(jnp.int32))
    n_cheiral_ref = jnp.sum(cheiral_ref.astype(jnp.int32))
    min_keep = jnp.maximum(jnp.minimum(n_cheiral_init, jnp.int32(5)), (n_cheiral_init * 9) // 10)
    use_ref = (
        ((n_cheiral_ref >= n_cheiral_init) | ((cost_ref_c < cost_init_c) & (n_cheiral_ref >= min_keep)))
        & (cost_ref_c <= cost_init_c + jnp.asarray(1e-6, dtype=cost_init_c.dtype))
        & jnp.all(jnp.isfinite(R_ref))
        & jnp.all(jnp.isfinite(t_ref))
    )

    R_out = jnp.where(use_ref, R_ref, R_init)
    t_out = jnp.where(use_ref, t_ref, t_init)
    E_out = jnp.where(use_ref, E_ref, E_best)
    F_out = jnp.where(use_ref, F_ref, F_init)
    mask_out = jnp.where(use_ref, cheiral_ref, cheiral_mask)
    med_out = jnp.where(use_ref, med_tri_ref, med_init)
    n_out = jnp.where(use_ref, n_cheiral_ref, n_cheiral_init)
    return R_out, t_out, E_out, F_out, mask_out, num_e_inliers, n_cheiral_init, n_out, med_out


@pallax_jit
def _polish_and_verify_batch_gpu(
    E_init, inliers_init, uv1, uv2, px1_u, px2_u, valid_mask, K1, K2, thresh_sq, huber_delta
):
    return jax.vmap(
        _polish_and_verify_two_view_gpu,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None),
    )(E_init, inliers_init, uv1, uv2, px1_u, px2_u, valid_mask, K1, K2, thresh_sq, huber_delta)


@pallax_jit
def _ransac_homography_batch_gpu(px1_u, px2_u, valid_mask, idx_batch, thresh_px):
    return jax.vmap(_ransac_homography_gpu, in_axes=(0, 0, 0, 0, None))(
        px1_u, px2_u, valid_mask, idx_batch, thresh_px
    )


@pallax_jit
def _ransac_essential_batch_gpu(uv1, uv2, px1_u, px2_u, valid_mask, idx_batch, K1, K2, thresh_px):
    return jax.vmap(_ransac_essential_gpu, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))(
        uv1, uv2, px1_u, px2_u, valid_mask, idx_batch, K1, K2, thresh_px
    )


@pallax_jit
def _ransac_essential_5pt_batch_gpu(uv1, uv2, px1_u, px2_u, valid_mask, idx_batch, K1, K2, thresh_px):
    return jax.vmap(_ransac_essential_5pt_gpu, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))(
        uv1, uv2, px1_u, px2_u, valid_mask, idx_batch, K1, K2, thresh_px
    )


@pallax_jit
def _ransac_fundamental_7pt_batch_gpu(px1, px2, valid_mask, idx_batch, thresh_px):
    return jax.vmap(_ransac_fundamental_7pt_gpu, in_axes=(0, 0, 0, 0, None))(
        px1, px2, valid_mask, idx_batch, thresh_px
    )


@pallax_jit
def _lo_polish_fundamental_batch_gpu(F_init, inliers_init, px1, px2, valid_mask, thresh_sq):
    return jax.vmap(_lo_polish_fundamental_gpu, in_axes=(0, 0, 0, 0, 0, None))(
        F_init, inliers_init, px1, px2, valid_mask, thresh_sq
    )


@pallax_jit
def _select_better_essential_batch_gpu(
    E_a: jnp.ndarray,
    in_a: jnp.ndarray,
    E_b: jnp.ndarray,
    in_b: jnp.ndarray,
    px1_u: jnp.ndarray,
    px2_u: jnp.ndarray,
    valid_mask: jnp.ndarray,
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    thresh_sq: jnp.ndarray,
):
    """Select the lower-MSAC-Sampson Essential matrix between ``E_a`` and ``E_b`` per pair."""

    def _one(ea, ia, eb, ib, p1, p2, vm, k1, k2):
        fa = fundamental_from_essential(ea, k1, k2)
        fb = fundamental_from_essential(eb, k1, k2)
        ea_sq = sampson_error_sq(fa, p1, p2)
        eb_sq = sampson_error_sq(fb, p1, p2)
        ca = jnp.sum(
            jnp.where(vm, jnp.where(jnp.isfinite(ea_sq) & (ea_sq < thresh_sq), ea_sq, thresh_sq), 0.0)
        )
        cb = jnp.sum(
            jnp.where(vm, jnp.where(jnp.isfinite(eb_sq) & (eb_sq < thresh_sq), eb_sq, thresh_sq), 0.0)
        )
        use_b = (cb < ca) & jnp.all(jnp.isfinite(eb))
        return jnp.where(use_b, eb, ea), jnp.where(use_b, ib, ia)

    return jax.vmap(_one)(E_a, in_a, E_b, in_b, px1_u, px2_u, valid_mask, K1, K2)


@pallax_jit(static_argnames=("num_iters",))
def _ransac_homography_sampled_batch_gpu(
    px1_b: jnp.ndarray,
    px2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    n_items_b: jnp.ndarray,
    seeds_b: jnp.ndarray,
    thresh_32: jnp.ndarray,
    num_iters: int,
):
    """Fused on-device 4-pt sampling + Homography RANSAC across ``P`` pairs (1 kernel launch)."""

    def _one(p1, p2, vm, n_it, seed):
        idx = sample_distinct_indices_from_key(n_it, 4, num_iters, jax.random.key(seed))
        return _ransac_homography_gpu(p1, p2, vm, idx, thresh_32)

    return jax.vmap(_one)(px1_b, px2_b, vm_b, n_items_b.astype(jnp.int32), seeds_b.astype(jnp.int32))


@pallax_jit(static_argnames=("num_iters",))
def _ransac_essential_sampled_batch_gpu(
    uv1_b: jnp.ndarray,
    uv2_b: jnp.ndarray,
    px1_b: jnp.ndarray,
    px2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    n_items_b: jnp.ndarray,
    seeds_b: jnp.ndarray,
    K1_b: jnp.ndarray,
    K2_b: jnp.ndarray,
    thresh_32: jnp.ndarray,
    num_iters: int,
):
    """Fused on-device 8-pt sampling + Essential RANSAC across ``P`` pairs (1 kernel launch)."""

    def _one(u1, u2, p1, p2, vm, n_it, seed, k1, k2):
        idx = sample_distinct_indices_from_key(n_it, 8, num_iters, jax.random.key(seed))
        return _ransac_essential_gpu(u1, u2, p1, p2, vm, idx, k1, k2, thresh_32)

    return jax.vmap(_one)(
        uv1_b, uv2_b, px1_b, px2_b, vm_b, n_items_b.astype(jnp.int32), seeds_b.astype(jnp.int32), K1_b, K2_b
    )


@pallax_jit(static_argnames=("num_iters",))
def _ransac_essential_5pt_sampled_batch_gpu(
    uv1_b: jnp.ndarray,
    uv2_b: jnp.ndarray,
    px1_b: jnp.ndarray,
    px2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    n_items_b: jnp.ndarray,
    seeds_b: jnp.ndarray,
    K1_b: jnp.ndarray,
    K2_b: jnp.ndarray,
    thresh_32: jnp.ndarray,
    num_iters: int,
):
    """Fused on-device 5-pt sampling + Nister Essential RANSAC across ``P`` pairs (1 kernel launch)."""

    def _one(u1, u2, p1, p2, vm, n_it, seed, k1, k2):
        idx = sample_distinct_indices_from_key(n_it, 5, num_iters, jax.random.key(seed))
        return _ransac_essential_5pt_gpu(u1, u2, p1, p2, vm, idx, k1, k2, thresh_32)

    return jax.vmap(_one)(
        uv1_b, uv2_b, px1_b, px2_b, vm_b, n_items_b.astype(jnp.int32), seeds_b.astype(jnp.int32), K1_b, K2_b
    )


@pallax_jit(static_argnames=("num_iters",))
def _ransac_fundamental_7pt_sampled_batch_gpu(
    px1_b: jnp.ndarray,
    px2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    n_items_b: jnp.ndarray,
    seeds_b: jnp.ndarray,
    thresh_32: jnp.ndarray,
    num_iters: int,
):
    """Fused on-device 7-pt sampling + Fundamental RANSAC across ``P`` pairs (1 kernel launch)."""

    def _one(p1, p2, vm, n_it, seed):
        idx = sample_distinct_indices_from_key(n_it, 7, num_iters, jax.random.key(seed))
        return _ransac_fundamental_7pt_gpu(p1, p2, vm, idx, thresh_32)

    return jax.vmap(_one)(px1_b, px2_b, vm_b, n_items_b.astype(jnp.int32), seeds_b.astype(jnp.int32))


@pallax_jit(static_argnames=("num_h_iters",))
def _wave3_polish_and_homography_batch_gpu(
    E_b: jnp.ndarray,
    in_b: jnp.ndarray,
    uv1_b: jnp.ndarray,
    uv2_b: jnp.ndarray,
    px1_b: jnp.ndarray,
    px2_b: jnp.ndarray,
    vm_b: jnp.ndarray,
    K1_b: jnp.ndarray,
    K2_b: jnp.ndarray,
    n_items_b: jnp.ndarray,
    seeds_h_b: jnp.ndarray,
    thresh_sq: jnp.ndarray,
    huber_j: jnp.ndarray,
    thresh_h_32: jnp.ndarray,
    num_h_iters: int,
):
    """Single-launch Wave-3 FP64 LO-RANSAC + Sampson LM + 4-pt Homography RANSAC across ``P`` pairs."""

    def _one(E_i, in_i, u1, u2, p1, p2, vm, k1, k2, n_it, seed_h):
        pol = _polish_and_verify_two_view_gpu(
            E_i, in_i, u1, u2, p1, p2, vm, k1, k2, thresh_sq, huber_j
        )
        idx_h = sample_distinct_indices_from_key(n_it, 4, num_h_iters, jax.random.key(seed_h))
        H1, in1_h, cost1_h, n_h1 = _ransac_homography_gpu(
            p1.astype(jnp.float32), p2.astype(jnp.float32), vm, idx_h, thresh_h_32
        )
        return pol + (H1, in1_h, cost1_h, n_h1)

    return jax.vmap(_one)(
        E_b,
        in_b,
        uv1_b,
        uv2_b,
        px1_b,
        px2_b,
        vm_b,
        K1_b,
        K2_b,
        n_items_b.astype(jnp.int32),
        seeds_h_b.astype(jnp.int32),
    )


def _adaptive_needed_iters_jax(
    n_in: jnp.ndarray,
    n_pts: jnp.ndarray,
    sample_size: int,
    max_iters: jnp.ndarray,
    log_one_minus_conf: float,
) -> jnp.ndarray:
    """Device-side Hartley-Zisserman adaptive RANSAC stopping bound."""
    w = jnp.clip(
        n_in.astype(jnp.float32) / jnp.maximum(n_pts.astype(jnp.float32), jnp.float32(1.0)),
        jnp.float32(1e-3),
        jnp.float32(0.999),
    )
    p_all = w ** sample_size
    req = jnp.where(
        p_all >= jnp.float32(1.0 - 1e-6),
        jnp.int32(1),
        jnp.ceil(
            jnp.float32(log_one_minus_conf)
            / jnp.log1p(-jnp.minimum(p_all, jnp.float32(0.999999)))
        ).astype(jnp.int32),
    )
    return jnp.minimum(jnp.maximum(req, jnp.int32(1)), max_iters)


@pallax_jit(static_argnames=("round_iters",))
def _adaptive_fundamental_ransac_and_polish_gpu(
    p1: jnp.ndarray,
    p2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    n_pts: jnp.ndarray,
    thresh_f32: jnp.ndarray,
    thresh_sq: jnp.ndarray,
    max_it: jnp.ndarray,
    seed: jnp.ndarray,
    round_iters: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Single-launch adaptive GPU 7-pt F-RANSAC (``while_loop``) + FP64 weighted 8-pt LO-RANSAC polish."""
    dtype = p1.dtype
    p1_32 = p1.astype(jnp.float32)
    p2_32 = p2.astype(jnp.float32)

    init_st = TwoViewRansacState(
        model=jnp.zeros((3, 3), dtype=jnp.float32),
        inliers=jnp.zeros((p1.shape[0],), dtype=bool),
        best_cost=jnp.float32(jnp.inf),
        num_inliers=jnp.int32(0),
        done_iters=jnp.int32(0),
        rng_key=jax.random.key(seed),
    )

    def _cond(st: TwoViewRansacState):
        target = _adaptive_needed_iters_jax(st.num_inliers, n_pts, 7, max_it, -9.210340371976184)
        return (st.done_iters == jnp.int32(0)) | ((st.done_iters < max_it) & (st.done_iters < target))

    def _body(st: TwoViewRansacState) -> TwoViewRansacState:
        key, sub = jax.random.split(st.rng_key)
        idx = sample_distinct_indices_from_key(n_pts, 7, round_iters, sub)
        F_r, in_r, cost_r, n_r = _ransac_fundamental_7pt_gpu(p1_32, p2_32, valid_mask, idx, thresh_f32)
        F_r32 = F_r.astype(jnp.float32)
        cost_r32 = cost_r.astype(jnp.float32)
        n_r32 = n_r.astype(jnp.int32)
        take = cost_r32 < st.best_cost
        return TwoViewRansacState(
            model=jnp.where(take, F_r32, st.model),
            inliers=jnp.where(take, in_r, st.inliers),
            best_cost=jnp.where(take, cost_r32, st.best_cost),
            num_inliers=jnp.where(take, n_r32, st.num_inliers),
            done_iters=st.done_iters + jnp.int32(round_iters),
            rng_key=key,
        )

    fin = jax.lax.while_loop(_cond, _body, init_st)
    return _lo_polish_fundamental_gpu(fin.model.astype(dtype), fin.inliers, p1, p2, valid_mask, thresh_sq)


@pallax_jit(
    static_argnames=("is_bc", "solver_mode", "round_e_iters", "round_5pt_iters", "round_h_iters"),
)
def _verify_two_view_single_fused_gpu(
    p1_raw: jnp.ndarray,
    p2_raw: jnp.ndarray,
    valid_mask: jnp.ndarray,
    u1_cam: jnp.ndarray,
    u2_cam: jnp.ndarray,
    n_pts: jnp.ndarray,
    thresh_e_32: jnp.ndarray,
    thresh_h_32: jnp.ndarray,
    thresh_sq: jnp.ndarray,
    huber_j: jnp.ndarray,
    max_e_it: jnp.ndarray,
    max_h_it: jnp.ndarray,
    min_num_inliers: jnp.ndarray,
    min_inlier_ratio: jnp.ndarray,
    seed: jnp.ndarray,
    is_bc: bool,
    solver_mode: str,
    round_e_iters: int,
    round_5pt_iters: int,
    round_h_iters: int,
):
    """Single-launch fused single-pair two-view verifier (prep + adaptive E + LO/LM + adaptive H)."""
    dtype = p1_raw.dtype
    prep_fn = _prepare_two_view_points_bc_gpu if is_bc else _prepare_two_view_points_gpu
    K1, K2, uv1, uv2, px1_u, px2_u = prep_fn(p1_raw, p2_raw, u1_cam, u2_cam)
    uv1_32, uv2_32 = uv1.astype(jnp.float32), uv2.astype(jnp.float32)
    px1_32, px2_32 = px1_u.astype(jnp.float32), px2_u.astype(jnp.float32)
    K1_32, K2_32 = K1.astype(jnp.float32), K2.astype(jnp.float32)
    n_pts_f = jnp.maximum(n_pts.astype(jnp.float32), jnp.float32(1.0))

    key0 = jax.random.key(seed)
    key_e, key_fb, key_h = jax.random.split(key0, 3)

    init_e = TwoViewRansacState(
        model=jnp.eye(3, dtype=jnp.float32),
        inliers=jnp.zeros((p1_raw.shape[0],), dtype=bool),
        best_cost=jnp.float32(jnp.inf),
        num_inliers=jnp.int32(0),
        done_iters=jnp.int32(0),
        rng_key=key_e,
    )

    if solver_mode == "5pt":
        max_5 = jnp.minimum(max_e_it, jnp.int32(2048))

        def _cond_5(st: TwoViewRansacState):
            target = _adaptive_needed_iters_jax(st.num_inliers, n_pts, 5, max_5, -6.907755278982137)
            return (st.done_iters == jnp.int32(0)) | ((st.done_iters < max_5) & (st.done_iters < target))

        def _body_5(st: TwoViewRansacState) -> TwoViewRansacState:
            key, sub = jax.random.split(st.rng_key)
            idx = sample_distinct_indices_from_key(n_pts, 5, round_5pt_iters, sub)
            E_r, in_r, c_r, n_r = _ransac_essential_5pt_gpu(
                uv1, uv2, px1_32, px2_32, valid_mask, idx, K1_32, K2_32, thresh_e_32
            )
            E_r32 = E_r.astype(jnp.float32)
            c_r32 = c_r.astype(jnp.float32)
            n_r32 = n_r.astype(jnp.int32)
            take = c_r32 < st.best_cost
            return TwoViewRansacState(
                model=jnp.where(take, E_r32, st.model),
                inliers=jnp.where(take, in_r, st.inliers),
                best_cost=jnp.where(take, c_r32, st.best_cost),
                num_inliers=jnp.where(take, n_r32, st.num_inliers),
                done_iters=st.done_iters + jnp.int32(round_5pt_iters),
                rng_key=key,
            )

        st_e = jax.lax.while_loop(_cond_5, _body_5, init_e)
    else:
        def _cond_8(st: TwoViewRansacState):
            target = _adaptive_needed_iters_jax(st.num_inliers, n_pts, 8, max_e_it, -6.907755278982137)
            return (st.done_iters == jnp.int32(0)) | ((st.done_iters < max_e_it) & (st.done_iters < target))

        def _body_8(st: TwoViewRansacState) -> TwoViewRansacState:
            key, sub = jax.random.split(st.rng_key)
            idx = sample_distinct_indices_from_key(n_pts, 8, round_e_iters, sub)
            E_r, in_r, c_r, n_r = _ransac_essential_gpu(
                uv1_32, uv2_32, px1_32, px2_32, valid_mask, idx, K1_32, K2_32, thresh_e_32
            )
            E_r32 = E_r.astype(jnp.float32)
            c_r32 = c_r.astype(jnp.float32)
            n_r32 = n_r.astype(jnp.int32)
            take = c_r32 < st.best_cost
            return TwoViewRansacState(
                model=jnp.where(take, E_r32, st.model),
                inliers=jnp.where(take, in_r, st.inliers),
                best_cost=jnp.where(take, c_r32, st.best_cost),
                num_inliers=jnp.where(take, n_r32, st.num_inliers),
                done_iters=st.done_iters + jnp.int32(round_e_iters),
                rng_key=key,
            )

        st_e = jax.lax.while_loop(_cond_8, _body_8, init_e)

        if solver_mode == "auto":
            need_5_fb = (st_e.num_inliers < min_num_inliers) | (
                (st_e.num_inliers.astype(jnp.float32) / n_pts_f) < jnp.float32(0.30)
            )

            def _do_5_fb(_):
                idx_5 = sample_distinct_indices_from_key(n_pts, 5, round_5pt_iters, key_fb)
                E5, in5, c5, n5 = _ransac_essential_5pt_gpu(
                    uv1, uv2, px1_32, px2_32, valid_mask, idx_5, K1_32, K2_32, thresh_e_32
                )
                E5_32 = E5.astype(jnp.float32)
                c5_32 = c5.astype(jnp.float32)
                n5_32 = n5.astype(jnp.int32)
                take = c5_32 < st_e.best_cost
                return (
                    jnp.where(take, E5_32, st_e.model),
                    jnp.where(take, in5, st_e.inliers),
                    jnp.where(take, n5_32, st_e.num_inliers),
                )

            def _skip_5_fb(_):
                return st_e.model, st_e.inliers, st_e.num_inliers

            E_m, in_m, n_m = jax.lax.cond(need_5_fb, _do_5_fb, _skip_5_fb, operand=None)
            st_e = st_e.replace(model=E_m, inliers=in_m, num_inliers=n_m)

    min_e_pre = jnp.maximum(jnp.int32(8), min_num_inliers // jnp.int32(2))
    pass_pre = st_e.num_inliers >= min_e_pre

    def _do_polish_and_h(_):
        R_ref, t_ref, E_ref, F_ref, mask_e, num_e_in, n_ch_init, n_in_e, med_tri = (
            _polish_and_verify_two_view_gpu(
                st_e.model.astype(dtype),
                st_e.inliers,
                uv1,
                uv2,
                px1_u,
                px2_u,
                valid_mask,
                K1,
                K2,
                thresh_sq,
                huber_j,
            )
        )
        num_e_in = num_e_in.astype(jnp.int32)
        n_ch_init = n_ch_init.astype(jnp.int32)
        n_in_e = n_in_e.astype(jnp.int32)
        pass_e = (num_e_in >= min_num_inliers) & (
            (num_e_in.astype(jnp.float32) / n_pts_f) >= min_inlier_ratio
        )
        cheiral_ok = (n_ch_init >= min_num_inliers) & (n_in_e >= min_num_inliers)
        h_denom = jnp.maximum(jnp.where(cheiral_ok, n_in_e, num_e_in).astype(jnp.float32), jnp.float32(1.0))

        def _do_h(_):
            key_h1, key_h2 = jax.random.split(key_h)
            idx_h1 = sample_distinct_indices_from_key(n_pts, 4, round_h_iters, key_h1)
            H1, in_h1, c_h1, n_h1 = _ransac_homography_gpu(
                px1_32, px2_32, valid_mask, idx_h1, thresh_h_32
            )
            st_h0 = TwoViewRansacState(
                model=H1.astype(jnp.float32),
                inliers=in_h1,
                best_cost=c_h1.astype(jnp.float32),
                num_inliers=n_h1.astype(jnp.int32),
                done_iters=jnp.int32(round_h_iters),
                rng_key=key_h2,
            )
            plausibly_planar = (st_h0.num_inliers.astype(jnp.float32) / h_denom) >= jnp.float32(0.45)

            def _cond_h(sh: TwoViewRansacState):
                target = _adaptive_needed_iters_jax(sh.num_inliers, n_pts, 4, max_h_it, -6.907755278982137)
                return plausibly_planar & (sh.done_iters < max_h_it) & (sh.done_iters < target)

            def _body_h(sh: TwoViewRansacState) -> TwoViewRansacState:
                k_next, k_sub = jax.random.split(sh.rng_key)
                idx_h = sample_distinct_indices_from_key(n_pts, 4, round_h_iters, k_sub)
                Hr, inr, cr, nr = _ransac_homography_gpu(
                    px1_32, px2_32, valid_mask, idx_h, thresh_h_32
                )
                Hr32 = Hr.astype(jnp.float32)
                cr32 = cr.astype(jnp.float32)
                nr32 = nr.astype(jnp.int32)
                take = cr32 < sh.best_cost
                return TwoViewRansacState(
                    model=jnp.where(take, Hr32, sh.model),
                    inliers=jnp.where(take, inr, sh.inliers),
                    best_cost=jnp.where(take, cr32, sh.best_cost),
                    num_inliers=jnp.where(take, nr32, sh.num_inliers),
                    done_iters=sh.done_iters + jnp.int32(round_h_iters),
                    rng_key=k_next,
                )

            st_hf = jax.lax.while_loop(_cond_h, _body_h, st_h0)
            return st_hf.model.astype(dtype), st_hf.inliers, st_hf.num_inliers.astype(jnp.int32)

        def _skip_h(_):
            return (
                jnp.eye(3, dtype=dtype),
                jnp.zeros((p1_raw.shape[0],), dtype=bool),
                jnp.int32(0),
            )

        H_best, in_h, h_inliers = jax.lax.cond(pass_e, _do_h, _skip_h, operand=None)
        return (
            pass_e,
            R_ref,
            t_ref,
            E_ref,
            F_ref,
            mask_e,
            num_e_in,
            n_ch_init,
            n_in_e,
            med_tri,
            H_best,
            in_h,
            h_inliers,
        )

    def _skip_polish(_):
        eye3 = jnp.eye(3, dtype=dtype)
        z3 = jnp.zeros((3,), dtype=dtype)
        zmask = jnp.zeros((p1_raw.shape[0],), dtype=bool)
        z0 = jnp.int32(0)
        return (
            jnp.bool_(False),
            eye3,
            z3,
            eye3,
            eye3,
            zmask,
            z0,
            z0,
            z0,
            jnp.asarray(0.0, dtype=dtype),
            eye3,
            zmask,
            z0,
        )

    out_core = jax.lax.cond(pass_pre, _do_polish_and_h, _skip_polish, operand=None)
    return out_core + (K1, K2, uv1, uv2)


def estimate_fundamental_ransac(
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: np.ndarray,
    config: TwoViewConfig | None = None,
    seed_offset: int = 0,
    bucket_override: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Uncalibrated 7-point FP32 GPU F-RANSAC + FP64 weighted 8-point LO-RANSAC refit (single GPU launch)."""
    cfg = config or TwoViewConfig()
    M = matches.shape[0]
    if M < max(7, cfg.min_num_inliers):
        return None
    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    B = max(bucket_override, M) if bucket_override is not None else bucket_size(M, min_bucket=512)
    p1_pad, valid_np = pad_with_mask(pts1[matches[:, 0], :2].astype(np_dtype), B, fill_value=0.0)
    p2_pad = pad_array(pts2[matches[:, 1], :2].astype(np_dtype), B, fill_value=0.0)
    p1_j, p2_j, valid_mask = jax.device_put((p1_pad, p2_pad, valid_np))

    max_it = max(1, int(cfg.num_ransac_iters))
    round_it = min(256, max_it)
    F_best, inliers = _adaptive_fundamental_ransac_and_polish_gpu(
        p1_j,
        p2_j,
        valid_mask,
        np.int32(M),
        np.float32(cfg.max_epipolar_error),
        np_dtype(cfg.max_epipolar_error ** 2),
        np.int32(max_it),
        np.int32(int(cfg.seed) + int(seed_offset)),
        round_iters=round_it,
    )
    F_h, in_h = jax.device_get((F_best, inliers))
    mask_np = np.asarray(in_h, dtype=bool)[:M]
    if int(np.sum(mask_np)) < cfg.min_num_inliers:
        return None
    return np.asarray(F_h, dtype=np.float64), mask_np


def estimate_two_view_geometry(
    pts1: np.ndarray,
    pts2: np.ndarray,
    matches: np.ndarray,
    cam1: Camera,
    cam2: Camera,
    config: TwoViewConfig | None = None,
    seed_offset: int = 0,
    uncalibrated: bool = False,
    desc1: Optional[np.ndarray] = None,
    desc2: Optional[np.ndarray] = None,
    guided_matching: bool = False,
    match_config: Optional[MatchConfig] = None,
    bucket_override: Optional[int] = None,
    detect_watermarks: bool = True,
) -> TwoViewGeometry | None:
    """Run single-launch fused FP32-RANSAC + FP64-polish bucketed GPU geometric verification."""
    cfg = config or TwoViewConfig()
    M = matches.shape[0]
    if M < max(8, cfg.min_num_inliers):
        return None

    if detect_watermarks and detect_watermark(pts1[matches[:, 0], :2], pts2[matches[:, 1], :2], cam1, cam2):
        return TwoViewGeometry(
            config_type="WATERMARK",
            E=np.eye(3),
            F=np.eye(3),
            H=np.eye(3),
            R=np.eye(3),
            t=np.zeros(3),
            inlier_matches=matches.copy(),
            inlier_mask=np.ones(M, dtype=bool),
            num_inliers=M,
            homography_inliers=M,
            median_tri_angle_deg=0.0,
        )

    if uncalibrated:
        f_res = estimate_fundamental_ransac(
            pts1, pts2, matches, config=cfg, seed_offset=seed_offset, bucket_override=bucket_override
        )
        if f_res is None:
            return None
        F_est, mask_np = f_res
        in_m = matches[mask_np]
        return TwoViewGeometry(
            config_type="UNCALIBRATED",
            E=None,
            F=F_est,
            H=None,
            R=None,
            t=None,
            inlier_matches=in_m.copy(),
            inlier_mask=mask_np,
            num_inliers=int(in_m.shape[0]),
            homography_inliers=0,
            median_tri_angle_deg=None,
        )

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    if bucket_override is not None:
        B = max(bucket_override, M)
    else:
        B = coarse_bucket_size(M, min_bucket=256, factor=4)
        if 1024 < M <= 2048:
            B = 2048
    p1_pad, valid_np = pad_with_mask(pts1[matches[:, 0], :2].astype(np_dtype), B, fill_value=0.0)
    p2_pad = pad_array(pts2[matches[:, 1], :2].astype(np_dtype), B, fill_value=0.0)
    u1_np = cam1.to_unified().astype(np_dtype)
    u2_np = cam2.to_unified().astype(np_dtype)
    is_bc = int(round(float(u1_np[FAMILY_SLOT]))) == 0 and int(round(float(u2_np[FAMILY_SLOT]))) == 0

    solver_mode = str(getattr(cfg, "essential_solver", "auto"))
    max_e_it = max(1, int(cfg.num_ransac_iters))
    num_h_iters = max(512, max_e_it // 2)
    round_e = min(512, max_e_it)
    round_5 = min(256, min(max_e_it, 2048))
    round_h = min(256, num_h_iters)

    p1_raw, p2_raw, valid_mask, u1_cam, u2_cam = jax.device_put(
        (p1_pad, p2_pad, valid_np, u1_np, u2_np)
    )
    out_host = jax.device_get(
        _verify_two_view_single_fused_gpu(
            p1_raw,
            p2_raw,
            valid_mask,
            u1_cam,
            u2_cam,
            np.int32(M),
            np.float32(cfg.max_epipolar_error),
            np.float32(cfg.max_homography_error),
            np_dtype(cfg.max_epipolar_error ** 2),
            np_dtype(0.5 * cfg.max_epipolar_error),
            np.int32(max_e_it),
            np.int32(num_h_iters),
            np.int32(cfg.min_num_inliers),
            np.float32(cfg.min_inlier_ratio),
            np.int32(int(cfg.seed) + int(seed_offset)),
            is_bc=is_bc,
            solver_mode=solver_mode,
            round_e_iters=round_e,
            round_5pt_iters=round_5,
            round_h_iters=round_h,
        )
    )
    (
        pass_e_h,
        R_h,
        t_h,
        E_h,
        F_h,
        mask_e_h,
        num_e_in_h,
        n_ch_init_h,
        n_in_e_h,
        med_tri_h,
        H_h,
        in_h_h,
        h_in_h,
        K1_h,
        K2_h,
        uv1_h,
        uv2_h,
    ) = out_host

    if not bool(pass_e_h):
        return None
    num_e_inliers = int(num_e_in_h)
    num_inliers = int(n_in_e_h)
    h_inliers = int(h_in_h)
    cheiral_ok = int(n_ch_init_h) >= cfg.min_num_inliers and num_inliers >= cfg.min_num_inliers
    med_tri_deg = float(med_tri_h) if cheiral_ok else 0.0

    if not cheiral_ok:
        # Pure-rotation (panoramic) pairs fail E cheirality because baseline ~ 0; rescue via H!
        if (
            h_inliers < cfg.min_num_inliers
            or (h_inliers / float(M)) < cfg.min_inlier_ratio
            or (h_inliers / float(max(num_e_inliers, 1))) <= 0.5
        ):
            return None
        inlier_mask_np = np.asarray(in_h_h, dtype=bool)[:M]
        num_inliers = h_inliers
        med_tri_deg = 0.0
        config_type = "PANORAMIC"
    else:
        inlier_mask_np = np.asarray(mask_e_h, dtype=bool)[:M]
        h_ratio = h_inliers / float(max(num_inliers, 1))
        if med_tri_deg < cfg.min_tri_angle_deg:
            config_type = "PANORAMIC" if h_ratio > 0.5 else "PLANAR_OR_PANORAMIC"
        elif h_ratio > cfg.max_homography_ratio:
            config_type = "PLANAR"
        else:
            config_type = "CALIBRATED"

    is_planar = config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
    uv1_all_m = np.asarray(uv1_h, dtype=np.float64)[:M] if is_planar else None
    uv2_all_m = np.asarray(uv2_h, dtype=np.float64)[:M] if is_planar else None
    H_out_np = np.asarray(H_h, dtype=np.float64)
    R_out_np = np.asarray(R_h, dtype=np.float64)
    t_out_np = np.asarray(t_h, dtype=np.float64)
    E_out_np = np.asarray(E_h, dtype=np.float64)
    F_out_np = np.asarray(F_h, dtype=np.float64)
    K1_np = np.asarray(K1_h, dtype=np.float64)
    K2_np = np.asarray(K2_h, dtype=np.float64)

    def _guided_inputs():
        uv1_all = unproject_keypoints_chunked(
            pts1[:, :2],
            np.zeros((len(pts1),), dtype=np.int32),
            u1_np[None, :],
        )
        uv2_all = unproject_keypoints_chunked(
            pts2[:, :2],
            np.zeros((len(pts2),), dtype=np.int32),
            u2_np[None, :],
        )
        px1_u = np.column_stack([uv1_all[:, 0] * K1_np[0, 0] + K1_np[0, 2], uv1_all[:, 1] * K1_np[1, 1] + K1_np[1, 2]])
        px2_u = np.column_stack([uv2_all[:, 0] * K2_np[0, 0] + K2_np[0, 2], uv2_all[:, 1] * K2_np[1, 1] + K2_np[1, 2]])
        return px1_u, desc1, px2_u, desc2

    return _build_final_two_view_geometry(
        config_type=config_type,
        matches=matches,
        inlier_mask_np=inlier_mask_np,
        H_out_np=H_out_np,
        R_out_np=R_out_np,
        t_out_np=t_out_np,
        E_out_np=E_out_np,
        F_out_np=F_out_np,
        K1_np=K1_np,
        K2_np=K2_np,
        h_inliers=h_inliers,
        med_tri_deg=med_tri_deg,
        cfg=cfg,
        run_planar_refine=is_planar,
        uv1_all_m=uv1_all_m,
        uv2_all_m=uv2_all_m,
        guided_inputs_fn=_guided_inputs if (guided_matching and desc1 is not None and desc2 is not None) else None,
        match_config=match_config,
    )


def _build_final_two_view_geometry(
    config_type: str,
    matches: np.ndarray,
    inlier_mask_np: np.ndarray,
    H_out_np: np.ndarray,
    R_out_np: np.ndarray,
    t_out_np: np.ndarray,
    E_out_np: np.ndarray,
    F_out_np: np.ndarray,
    K1_np: np.ndarray,
    K2_np: np.ndarray,
    h_inliers: int,
    med_tri_deg: float,
    cfg: TwoViewConfig,
    *,
    run_planar_refine: bool = False,
    uv1_all_m: Optional[np.ndarray] = None,
    uv2_all_m: Optional[np.ndarray] = None,
    H_refined: Optional[np.ndarray] = None,
    promoted_type: str = "CALIBRATED",
    guided_types: Tuple[str, ...] = ("CALIBRATED",),
    guided_inputs_fn=None,
    match_config: Optional[MatchConfig] = None,
) -> TwoViewGeometry:
    """Shared post-verification planar pose refinement, guided rematching, and result packaging."""
    if run_planar_refine:
        H_out_np, R_out_np, t_out_np, E_out_np, F_out_np, updated_mask, med_tri_deg = (
            _refine_and_recover_planar_pose(
                config_type,
                H_out_np,
                R_out_np,
                t_out_np,
                E_out_np,
                F_out_np,
                K1_np,
                K2_np,
                uv1_all_m,
                uv2_all_m,
                float(cfg.max_epipolar_error),
                float(cfg.max_homography_error),
                inlier_mask=inlier_mask_np,
                med_tri_deg=med_tri_deg,
                H_refined=H_refined,
            )
        )
        if updated_mask is not None:
            inlier_mask_np = updated_mask
    inlier_matches_out = matches[inlier_mask_np].copy()
    if run_planar_refine and config_type == "PANORAMIC" and float(np.linalg.norm(t_out_np)) > 0.5:
        h_ratio_post = h_inliers / float(max(inlier_matches_out.shape[0], 1))
        if h_ratio_post > cfg.max_homography_ratio:
            config_type = "PLANAR"
        elif med_tri_deg >= cfg.min_tri_angle_deg:
            config_type = promoted_type

    if guided_inputs_fn is not None and config_type in guided_types:
        px1_all_u, desc1_g, px2_all_u, desc2_g = guided_inputs_fn()
        guided_m = guided_match_descriptors(
            px1_all_u,
            desc1_g,
            px2_all_u,
            desc2_g,
            F_out_np,
            max_geom_error=float(cfg.max_epipolar_error),
            use_homography=False,
            config=match_config,
        )
        if guided_m.shape[0] > inlier_matches_out.shape[0]:
            inlier_matches_out = guided_m

    return TwoViewGeometry(
        config_type=config_type,
        E=E_out_np,
        F=F_out_np,
        H=H_out_np,
        R=R_out_np,
        t=t_out_np,
        inlier_matches=inlier_matches_out,
        inlier_mask=inlier_mask_np,
        num_inliers=int(inlier_matches_out.shape[0]),
        homography_inliers=h_inliers,
        median_tri_angle_deg=float(med_tri_deg),
    )


# Re-export batched multi-pair verifier & chunk-size helper for backward compatibility
from .batch_verify import (  # noqa: E402
    _compute_pair_chunk_size as _compute_pair_chunk_size,
    verify_image_pairs_batch as verify_image_pairs_batch,
)

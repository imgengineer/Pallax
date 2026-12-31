"""TwoViewGeometry data structure, point-preparation kernels, and relative pose recovery."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size, coarse_bucket_size
from pallax.kernels.compilation import pallax_jit
from pallax.geometry.camera import (
    FAMILY_SLOT,
    intrinsics_matrix,
    unproject_pixels,
    unproject_pixels_brown_conrady,
)
from .homography import decompose_homography_matrix
from .solvers import _weighted_eight_point_essential, decompose_essential_and_recover_pose


@dataclass
class TwoViewGeometry:
    """Verified two-view geometry matching COLMAP's TwoViewGeometry structure."""

    config_type: str  # "CALIBRATED", "UNCALIBRATED", "PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC", "WATERMARK", "DEGENERATE"
    E: np.ndarray | None  # (3, 3) Essential matrix
    F: np.ndarray | None  # (3, 3) Fundamental matrix (on undistorted pixel coords)
    H: np.ndarray | None  # (3, 3) Homography matrix
    R: np.ndarray | None  # (3, 3) relative rotation cam1 -> cam2
    t: np.ndarray | None  # (3,) unit relative translation cam1 -> cam2
    inlier_matches: np.ndarray  # (K, 2) int32 verified keypoint index pairs
    inlier_mask: np.ndarray  # (M,) bool mask over input matches
    num_inliers: int
    homography_inliers: int
    median_tri_angle_deg: float | None


def _ransac_required_iters(
    inlier_ratio: float,
    sample_size: int,
    max_iters: int,
    confidence: float = 0.9999,
) -> int:
    """COLMAP/Hartley-Zisserman adaptive RANSAC stopping bound for given inlier ratio."""
    w = min(max(float(inlier_ratio), 1e-3), 0.999)
    p_all_in = w ** sample_size
    if p_all_in >= 1.0 - 1e-9:
        return 1
    denom = float(np.log(max(1.0 - p_all_in, 1e-12)))
    if denom >= 0.0:
        return max_iters
    req = int(np.ceil(float(np.log(1.0 - confidence)) / denom))
    return min(max(req, 1), max_iters)


@pallax_jit
def _prepare_two_view_points_gpu(
    p1_raw: jnp.ndarray,
    p2_raw: jnp.ndarray,
    u1_cam: jnp.ndarray,
    u2_cam: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-kernel unprojection and undistorted pixel computation (all 12 models)."""
    K1 = intrinsics_matrix(u1_cam)
    K2 = intrinsics_matrix(u2_cam)
    uv1 = unproject_pixels(p1_raw, u1_cam)
    uv2 = unproject_pixels(p2_raw, u2_cam)
    px1_u = jnp.stack([uv1[:, 0] * K1[0, 0] + K1[0, 2], uv1[:, 1] * K1[1, 1] + K1[1, 2]], axis=-1)
    px2_u = jnp.stack([uv2[:, 0] * K2[0, 0] + K2[0, 2], uv2[:, 1] * K2[1, 1] + K2[1, 2]], axis=-1)
    return K1, K2, uv1, uv2, px1_u, px2_u


@pallax_jit
def _prepare_two_view_points_bc_gpu(
    p1_raw: jnp.ndarray,
    p2_raw: jnp.ndarray,
    u1_cam: jnp.ndarray,
    u2_cam: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fast analytical Brown-Conrady (Family 0) unprojection & undistorted pixel prep (~6x faster compile)."""
    K1 = intrinsics_matrix(u1_cam)
    K2 = intrinsics_matrix(u2_cam)
    uv1 = unproject_pixels_brown_conrady(p1_raw, u1_cam)
    uv2 = unproject_pixels_brown_conrady(p2_raw, u2_cam)
    px1_u = jnp.stack([uv1[:, 0] * K1[0, 0] + K1[0, 2], uv1[:, 1] * K1[1, 1] + K1[1, 2]], axis=-1)
    px2_u = jnp.stack([uv2[:, 0] * K2[0, 0] + K2[0, 2], uv2[:, 1] * K2[1, 1] + K2[1, 2]], axis=-1)
    return K1, K2, uv1, uv2, px1_u, px2_u


@pallax_jit
def _prepare_two_view_points_batch_gpu(
    p1_raw: jnp.ndarray,
    p2_raw: jnp.ndarray,
    u1_cam: jnp.ndarray,
    u2_cam: jnp.ndarray,
):
    return jax.vmap(_prepare_two_view_points_gpu, in_axes=(0, 0, 0, 0))(
        p1_raw, p2_raw, u1_cam, u2_cam
    )


@pallax_jit
def _prepare_two_view_points_bc_batch_gpu(
    p1_raw: jnp.ndarray,
    p2_raw: jnp.ndarray,
    u1_cam: jnp.ndarray,
    u2_cam: jnp.ndarray,
):
    return jax.vmap(_prepare_two_view_points_bc_gpu, in_axes=(0, 0, 0, 0))(
        p1_raw, p2_raw, u1_cam, u2_cam
    )

def _partition_match_buckets(items: list) -> list[tuple[int, list]]:
    if not items:
        return []
    if len(items) < 64:
        max_m = max(x[4] for x in items)
        b_single = coarse_bucket_size(max_m, min_bucket=256, factor=4)
        if 1024 < max_m <= 2048:
            b_single = 2048
        return [(b_single, items)]
    tiers: dict[int, list] = {}
    for it in items:
        m_val = it[4]
        if m_val <= 256:
            tb = 256
        elif m_val <= 1024:
            tb = 1024
        elif m_val <= 2048:
            tb = 2048
        elif m_val <= 4096:
            tb = 4096
        else:
            tb = bucket_size(m_val, min_bucket=4096)
        tiers.setdefault(tb, []).append(it)
    keys_sorted = sorted(tiers.keys())
    for idx_k, tb in enumerate(keys_sorted):
        if tb not in tiers or len(tiers[tb]) >= 32:
            continue
        larger = [k2 for k2 in keys_sorted[idx_k + 1 :] if k2 in tiers]
        if larger:
            tiers[larger[0]].extend(tiers.pop(tb))
    return [(tb, tiers[tb]) for tb in sorted(tiers.keys())]


def _recover_essential_pose_single(
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    valid: jnp.ndarray,
    E_in: jnp.ndarray,
    has_E: jnp.ndarray,
):
    E_use = jax.lax.cond(
        has_E,
        lambda: E_in,
        lambda: _weighted_eight_point_essential(uv1, uv2, valid.astype(uv1.dtype)),
    )
    R, t, mask, angle = decompose_essential_and_recover_pose(E_use, uv1, uv2, valid)
    return R, t, jnp.sum(mask.astype(jnp.int32)), angle, E_use


@pallax_jit
def _recover_essential_pose_batch_gpu(
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    valid: jnp.ndarray,
    E_in: jnp.ndarray,
    has_E: jnp.ndarray,
):
    return jax.vmap(_recover_essential_pose_single, in_axes=(0, 0, 0, 0, 0))(
        uv1, uv2, valid, E_in, has_E
    )


def recover_relative_poses(cameras, images, features, geometries):
    """Recover missing COLMAP poses in memory using batched GPU pose decomposition."""
    resolved = {}
    pending = []
    for pair_idx, ((i, j), g) in enumerate(geometries.items()):
        if g.config_type in ("UNDEFINED", "DEGENERATE", "WATERMARK", "MULTIPLE"):
            continue
        if g.R is not None and g.t is not None:
            if np.isfinite(g.R).all() and np.isfinite(g.t).all():
                resolved[i, j] = g
            continue
        m = g.inlier_matches
        x1, x2 = features[i].keypoints, features[j].keypoints
        if len(m) > 0 and (np.any(m < 0) or np.any(m[:, 0] >= len(x1)) or np.any(m[:, 1] >= len(x2))):
            raise ValueError(f"Invalid keypoint index for pair {(i, j)}")
        if len(m) == 0:
            continue
        c1 = images[i].camera_id
        c2 = images[j].camera_id
        pending.append((pair_idx, i, j, m, int(len(m)), c1, c2, g))

    if not pending:
        return resolved

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    cam_u_np = {cid: cam.to_unified().astype(np_dtype) for cid, cam in cameras.items()}
    u_dim = next(iter(cam_u_np.values())).shape[0]
    all_bc = bool(all(int(round(float(u[FAMILY_SLOT]))) == 0 for u in cam_u_np.values()))
    prep_batch_fn = (
        _prepare_two_view_points_bc_batch_gpu if all_bc else _prepare_two_view_points_batch_gpu
    )

    for B_tier, tier_items in _partition_match_buckets(pending):
        k_tier = len(tier_items)
        max_chunk = 64 if B_tier <= 2048 else 32
        P_b = max_chunk if k_tier > max_chunk else coarse_bucket_size(k_tier, min_bucket=16, factor=4)
        P_b = min(P_b, max_chunk)

        for start in range(0, k_tier, P_b):
            chunk = tier_items[start : start + P_b]
            k_sub = len(chunk)
            p1_all = np.zeros((P_b, B_tier, 2), dtype=np_dtype)
            p2_all = np.zeros((P_b, B_tier, 2), dtype=np_dtype)
            vm_all = np.zeros((P_b, B_tier), dtype=bool)
            u1_all = np.zeros((P_b, u_dim), dtype=np_dtype)
            u2_all = np.zeros((P_b, u_dim), dtype=np_dtype)
            for k_i, (_pidx, i, j, m, M, c1, c2, _g) in enumerate(chunk):
                p1_all[k_i, :M] = features[i].keypoints[m[:, 0], :2].astype(np_dtype)
                p2_all[k_i, :M] = features[j].keypoints[m[:, 1], :2].astype(np_dtype)
                vm_all[k_i, :M] = True
                u1_all[k_i] = cam_u_np[c1]
                u2_all[k_i] = cam_u_np[c2]
            if k_sub < P_b:
                p1_all[k_sub:] = p1_all[k_sub - 1]
                p2_all[k_sub:] = p2_all[k_sub - 1]
                vm_all[k_sub:] = vm_all[k_sub - 1]
                u1_all[k_sub:] = u1_all[k_sub - 1]
                u2_all[k_sub:] = u2_all[k_sub - 1]

            p1_j, p2_j, u1_j, u2_j, vm_b = jax.device_put((p1_all, p2_all, u1_all, u2_all, vm_all))
            K1_b, K2_b, uv1_b, uv2_b, _px1_b, _px2_b = prep_batch_fn(p1_j, p2_j, u1_j, u2_j)

            need_K = any(
                (
                    g.config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
                    and g.H is not None
                )
                or (g.F is not None and (g.E is None or g.config_type == "UNCALIBRATED"))
                for *_prefix, g in chunk
            )
            homog_indices = [
                k_i
                for k_i, (*_prefix, g) in enumerate(chunk)
                if g.config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC") and g.H is not None
            ]
            K1_np = K2_np = uv1_np = uv2_np = None
            if need_K and homog_indices:
                K1_h, K2_h, uv1_h, uv2_h = jax.device_get((K1_b, K2_b, uv1_b, uv2_b))
                K1_np = np.asarray(K1_h, dtype=np.float64)[:k_sub]
                K2_np = np.asarray(K2_h, dtype=np.float64)[:k_sub]
                uv1_np = np.asarray(uv1_h, dtype=np.float64)[:k_sub]
                uv2_np = np.asarray(uv2_h, dtype=np.float64)[:k_sub]
            elif need_K:
                K1_h, K2_h = jax.device_get((K1_b, K2_b))
                K1_np = np.asarray(K1_h, dtype=np.float64)[:k_sub]
                K2_np = np.asarray(K2_h, dtype=np.float64)[:k_sub]

            if homog_indices:
                for k_i in homog_indices:
                    _pidx, i, j, _m, M, _c1, _c2, g = chunk[k_i]
                    poses = decompose_homography_matrix(
                        g.H,
                        K1_np[k_i],
                        K2_np[k_i],
                        uv1_np[k_i, :M],
                        uv2_np[k_i, :M],
                        is_panoramic=g.config_type == "PANORAMIC",
                    )
                    if poses:
                        R, t, _ = poses[0]
                        resolved[i, j] = replace(g, R=R, t=t)

            homog_set = set(homog_indices)
            E_in_all = np.broadcast_to(np.eye(3, dtype=np_dtype), (P_b, 3, 3)).copy()
            has_E_all = np.ones((P_b,), dtype=bool)
            ess_slots = []
            for k_i, (_pidx, i, j, _m, M, _c1, _c2, g) in enumerate(chunk):
                if k_i in homog_set:
                    continue
                E = g.E
                if g.F is not None and (E is None or g.config_type == "UNCALIBRATED"):
                    E = K2_np[k_i].T @ g.F @ K1_np[k_i]
                if E is None:
                    if M < 8:
                        continue
                    has_E_all[k_i] = False
                    ess_slots.append((k_i, i, j, g, False))
                else:
                    E_arr = np.asarray(E, dtype=np.float64)
                    if not np.isfinite(E_arr).all() or np.linalg.matrix_rank(E_arr) < 2:
                        continue
                    E_in_all[k_i] = E_arr.astype(np_dtype)
                    has_E_all[k_i] = True
                    ess_slots.append((k_i, i, j, g, True))

            if not ess_slots:
                continue

            E_in_j, has_E_j = jax.device_put((E_in_all, has_E_all))
            R_b, t_b, n_ch_b, ang_b, E_used_b = _recover_essential_pose_batch_gpu(
                uv1_b, uv2_b, vm_b, E_in_j, has_E_j
            )
            need_E_check = any(not supplied for *_rest, supplied in ess_slots)
            if need_E_check:
                R_h, t_h, n_ch_h, ang_h, Eu_h = jax.device_get((R_b, t_b, n_ch_b, ang_b, E_used_b))
                E_used_np = np.asarray(Eu_h, dtype=np.float64)[:k_sub]
            else:
                R_h, t_h, n_ch_h, ang_h = jax.device_get((R_b, t_b, n_ch_b, ang_b))
                E_used_np = None
            R_np = np.asarray(R_h, dtype=np.float64)[:k_sub]
            t_np = np.asarray(t_h, dtype=np.float64)[:k_sub]
            n_ch_np = np.asarray(n_ch_h, dtype=np.int32)[:k_sub]
            ang_np = np.asarray(ang_h, dtype=np.float64)[:k_sub]

            for k_i, i, j, g, supplied in ess_slots:
                if not supplied:
                    Eu = E_used_np[k_i]
                    if not np.isfinite(Eu).all() or np.linalg.matrix_rank(Eu) < 2:
                        continue
                if int(n_ch_np[k_i]) >= 5 and float(ang_np[k_i]) > 0:
                    resolved[i, j] = replace(
                        g,
                        R=R_np[k_i].copy(),
                        t=t_np[k_i].copy(),
                        median_tri_angle_deg=float(ang_np[k_i]),
                    )
    return resolved


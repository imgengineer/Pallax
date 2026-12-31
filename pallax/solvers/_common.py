"""Internal shared solver utilities: validated BA, fused observation filters, RGB & Sim(3) helpers."""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import BAConfig
from pallax.features.sift import ImageMeta
from pallax.geometry.camera import (
    FAMILY_SLOT,
    Camera,
    check_camera_intrinsics_valid,
    project_cam_points,
    project_cam_points_brown_conrady,
)
from pallax.geometry.se3 import camera_center, se3_transform
from pallax.io.model_tools import estimate_sim3_ransac, umeyama_sim3
from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.runtime import batch_project_observations, is_gpu_backend


def _dedup_2d3d_votes(
    ku_all: np.ndarray,
    pid_all: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate (2D keypoint, 3D point) correspondence votes into 1-to-1 pairs by descending votes."""
    if ku_all.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int64)

    ku_i64 = np.asarray(ku_all, dtype=np.int64)
    pid_i64 = np.asarray(pid_all, dtype=np.int64)
    if int(np.max(pid_i64)) < (1 << 31) and int(np.max(ku_i64)) < (1 << 31):
        keys = (ku_i64 << 32) | pid_i64
        u_keys, u_counts = np.unique(keys, return_counts=True)
        u_ku = (u_keys >> 32).astype(np.int32)
        u_pid = (u_keys & np.int64(0xFFFFFFFF)).astype(np.int64)
    else:
        stacked = np.column_stack([ku_i64, pid_i64])
        u_pairs, u_counts = np.unique(stacked, axis=0, return_counts=True)
        u_ku = u_pairs[:, 0].astype(np.int32)
        u_pid = u_pairs[:, 1].astype(np.int64)

    # Keep highest-voted 3D point per 2D keypoint
    ord_kp = np.lexsort((-u_counts, u_ku))
    ku1 = u_ku[ord_kp]
    pid1 = u_pid[ord_kp]
    cnt1 = u_counts[ord_kp]
    keep_kp = np.empty(ku1.shape[0], dtype=bool)
    keep_kp[0] = True
    keep_kp[1:] = ku1[1:] != ku1[:-1]
    best_ku = ku1[keep_kp]
    best_pid = pid1[keep_kp]
    best_cnt = cnt1[keep_kp]

    # Deduplicate 3D points so strongest tracks win, preserving descending-vote order
    ord_pid = np.lexsort((-best_cnt, best_pid))
    pid2 = best_pid[ord_pid]
    ku2 = best_ku[ord_pid]
    cnt2 = best_cnt[ord_pid]
    keep_pid = np.empty(pid2.shape[0], dtype=bool)
    keep_pid[0] = True
    keep_pid[1:] = pid2[1:] != pid2[:-1]
    kp_s = ku2[keep_pid]
    pid_s = pid2[keep_pid]
    cnt_s = cnt2[keep_pid]
    vote_ord = np.argsort(-cnt_s, kind="stable")
    return kp_s[vote_ord], pid_s[vote_ord]


def _align_centers_sim3(
    src_c: np.ndarray,
    dst_c: np.ndarray,
    *,
    max_error: Optional[float] = None,
    num_iters: int = 256,
    seed: int = 0,
) -> Tuple[bool, float, np.ndarray, np.ndarray]:
    """Estimate robust Sim(3) mapping ``src_c -> dst_c`` with finite & positive-scale validation."""
    eye3 = np.eye(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)
    if src_c.shape[0] < 3 or src_c.shape[0] != dst_c.shape[0]:
        return False, 1.0, eye3, zero3
    if not (np.all(np.isfinite(src_c)) and np.all(np.isfinite(dst_c))):
        return False, 1.0, eye3, zero3
    if src_c.shape[0] >= 4:
        dst_span = float(np.linalg.norm(np.max(dst_c, axis=0) - np.min(dst_c, axis=0)))
        eff_err = max(1.0, 0.1 * dst_span) if max_error is None else float(max_error)
        s_al, R_al, t_al, inl = estimate_sim3_ransac(
            src_c, dst_c, max_error=eff_err, num_iters=num_iters, seed=seed
        )
        if int(np.sum(inl)) < 3:
            return False, 1.0, eye3, zero3
    else:
        s_al, R_al, t_al = umeyama_sim3(src_c, dst_c)
    ok = bool(
        np.isfinite(s_al)
        and s_al > 1e-6
        and np.all(np.isfinite(R_al))
        and np.all(np.isfinite(t_al))
    )
    if not ok:
        return False, 1.0, eye3, zero3
    return True, float(s_al), R_al, t_al


def _run_validated_ba(
    Rs: np.ndarray,
    ts: np.ndarray,
    pts3d: np.ndarray,
    cameras: List[Camera],
    img_cam_indices: np.ndarray,
    obs_img_idx: np.ndarray,
    obs_pt_idx: np.ndarray,
    obs_xy: np.ndarray,
    ba_cfg: BAConfig,
    *,
    fixed_img_mask: Optional[np.ndarray] = None,
    pose_prior_positions: Optional[np.ndarray] = None,
    pose_prior_weights: Optional[np.ndarray] = None,
    base_cam_params: Optional[Sequence[np.ndarray]] = None,
    min_focal_length_ratio: float = 0.1,
    max_focal_length_ratio: float = 10.0,
    max_extra_param: float = 1.0,
    ba_fn: Optional[Callable] = None,
):
    """Run GPU BA with atomic finiteness + camera-intrinsics validation and fixed-intrinsics retry.

    Returns ``(ba_result, finite_ok, refined_cam_params_or_None)``.
    """
    if ba_fn is None:
        from pallax.solvers.bundle_adjustment import run_bundle_adjustment

        ba_fn = run_bundle_adjustment

    call_kwargs = {
        "pose_prior_positions": pose_prior_positions,
        "pose_prior_weights": pose_prior_weights,
        "config": ba_cfg,
    }
    if fixed_img_mask is not None:
        call_kwargs["fixed_img_mask"] = fixed_img_mask

    res = ba_fn(
        Rs,
        ts,
        pts3d,
        cameras,
        img_cam_indices,
        obs_img_idx,
        obs_pt_idx,
        obs_xy,
        **call_kwargs,
    )
    refine_intr = bool(
        ba_cfg.refine_focal_length
        or ba_cfg.refine_principal_point
        or ba_cfg.refine_extra_params
    )
    finite_ok = (
        bool(np.all(np.isfinite(res.Rs)))
        and bool(np.all(np.isfinite(res.ts)))
        and bool(np.all(np.isfinite(res.pts3d)))
        and bool(np.all(np.isfinite(res.cam_unified)))
    )
    cand_params: List[np.ndarray] = []
    intr_all_valid = True
    if finite_ok and refine_intr:
        for ci, cam in enumerate(cameras):
            p_base = base_cam_params[ci].copy() if base_cam_params is not None else cam.params.copy()
            probe = Camera(
                cam.camera_id,
                cam.model,
                cam.width,
                cam.height,
                p_base,
                cam.prior_focal_length,
            )
            probe.update_from_unified(res.cam_unified[ci])
            if not check_camera_intrinsics_valid(
                probe,
                min_focal_length_ratio=min_focal_length_ratio,
                max_focal_length_ratio=max_focal_length_ratio,
                max_extra_param=max_extra_param,
            ):
                intr_all_valid = False
                break
            cand_params.append(probe.params.copy())

    if (not finite_ok) or (refine_intr and not intr_all_valid):
        if refine_intr:
            fixed_cfg = replace(
                ba_cfg,
                refine_focal_length=False,
                refine_principal_point=False,
                refine_extra_params=False,
            )
            retry_kwargs = dict(call_kwargs)
            retry_kwargs["config"] = fixed_cfg
            res = ba_fn(
                Rs,
                ts,
                pts3d,
                cameras,
                img_cam_indices,
                obs_img_idx,
                obs_pt_idx,
                obs_xy,
                **retry_kwargs,
            )
            finite_ok = (
                bool(np.all(np.isfinite(res.Rs)))
                and bool(np.all(np.isfinite(res.ts)))
                and bool(np.all(np.isfinite(res.pts3d)))
            )
            refine_intr = False
        if not finite_ok:
            return res, False, None

    return res, True, (cand_params if (refine_intr and cand_params) else None)


def _extract_track_rgb_colors(
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
    obs_kp: np.ndarray,
    img_ids: Sequence[int],
    n_pts: int,
    image_metas: Dict[int, ImageMeta],
    cameras: Dict[int, Camera],
    kpts_by_pos: Sequence[np.ndarray],
) -> np.ndarray:
    """Vectorized mean RGB track color extraction across observed images."""
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    rgbs_final = np.full((n_pts, 3), 180, dtype=np.uint8)
    if obs_img.shape[0] == 0:
        return rgbs_final

    n_imgs = len(img_ids)
    rgb_sum = np.zeros((n_pts, 3), dtype=np.float64)
    rgb_cnt = np.zeros((n_pts,), dtype=np.int32)
    order = np.argsort(obs_img, kind="stable")
    bounds = np.cumsum(np.bincount(obs_img, minlength=n_imgs))
    for idx, iid in enumerate(img_ids):
        rgb_img = image_metas[iid].rgb
        if rgb_img is None:
            continue
        b0 = int(bounds[idx - 1]) if idx else 0
        b1 = int(bounds[idx])
        if b0 >= b1:
            continue
        rows = order[b0:b1]
        h, w = rgb_img.shape[:2]
        cam = cameras[image_metas[iid].camera_id]
        ks_arr = obs_kp[rows]
        xys_i = kpts_by_pos[idx][ks_arr]
        xs_i = np.clip(np.rint(xys_i[:, 0] * (w / max(cam.width, 1))).astype(np.int32), 0, w - 1)
        ys_i = np.clip(np.rint(xys_i[:, 1] * (h / max(cam.height, 1))).astype(np.int32), 0, h - 1)
        ps_arr = obs_pt[rows]
        colors = rgb_img[ys_i, xs_i].astype(np.float64)
        rgb_sum[:, 0] += np.bincount(ps_arr, weights=colors[:, 0], minlength=n_pts)
        rgb_sum[:, 1] += np.bincount(ps_arr, weights=colors[:, 1], minlength=n_pts)
        rgb_sum[:, 2] += np.bincount(ps_arr, weights=colors[:, 2], minlength=n_pts)
        rgb_cnt += np.bincount(ps_arr, minlength=n_pts).astype(np.int32)

    has_rgb = rgb_cnt > 0
    if np.any(has_rgb):
        rgbs_final[has_rgb] = np.clip(
            np.rint(rgb_sum[has_rgb] / rgb_cnt[has_rgb, None]), 0, 255
        ).astype(np.uint8)
    return rgbs_final


@pallax_jit(static_argnames=("is_bc_only",))
def _check_reproj_inliers_jit(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_u: jnp.ndarray,
    pts3d: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    obs_xy: jnp.ndarray,
    max_err_sq: jnp.ndarray,
    *,
    is_bc_only: bool,
) -> jnp.ndarray:
    """Fused GPU projection + cheirality + squared-reprojection threshold returning compact bool mask."""
    pts_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = (
        project_cam_points_brown_conrady(pts_cam, cam_u[obs_img])
        if is_bc_only
        else project_cam_points(pts_cam, cam_u[obs_img])
    )
    diff = proj - obs_xy
    err_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    return (pts_cam[:, 2] > 1e-4) & jnp.isfinite(err_sq) & (err_sq <= max_err_sq)


def _check_reproj_inliers_gpu(
    Rs: np.ndarray,
    ts: np.ndarray,
    img_cam_u: np.ndarray,
    pts3d: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
    obs_xy: np.ndarray,
    max_err_sq: float,
) -> np.ndarray:
    """Evaluate cheirality + reprojection inlier mask, returning only 1-byte/obs bools from GPU."""
    M = int(obs_img.shape[0])
    if M == 0:
        return np.zeros((0,), dtype=bool)
    is_bc_only = bool(np.all(np.abs(img_cam_u[:, FAMILY_SLOT]) < 0.5))
    if (M <= 32768 and is_bc_only) or (not is_gpu_backend()):
        proj, zs = batch_project_observations(Rs, ts, img_cam_u, pts3d, obs_img, obs_pt)
        diff = proj - obs_xy
        err_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        return (zs > 1e-4) & np.isfinite(err_sq) & (err_sq <= max_err_sq)

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    B_i = bucket_size(max(Rs.shape[0], 1), min_bucket=16)
    B_p = coarse_bucket_size(max(pts3d.shape[0], 1), min_bucket=4096, factor=4)
    B_m = coarse_bucket_size(max(M, 1), min_bucket=16384, factor=4)

    Rs_p = np.broadcast_to(np.eye(3, dtype=np_dtype), (B_i, 3, 3)).copy()
    Rs_p[: Rs.shape[0]] = Rs
    ts_p = pad_array(ts.astype(np_dtype, copy=False), B_i, fill_value=0.0)
    cu_p = np.repeat(img_cam_u[0:1].astype(np_dtype, copy=False), B_i, axis=0)
    cu_p[: img_cam_u.shape[0]] = img_cam_u
    pts_p = np.zeros((B_p, 3), dtype=np_dtype)
    pts_p[:, 2] = 1.0
    pts_p[: pts3d.shape[0]] = pts3d
    oi_p = pad_array(obs_img.astype(np.int32, copy=False), B_m, fill_value=0)
    op_p = pad_array(obs_pt.astype(np.int32, copy=False), B_m, fill_value=0)
    xy_p = pad_array(obs_xy.astype(np_dtype, copy=False), B_m, fill_value=0.0)

    Rs_j, ts_j, cu_j, pts_j, oi_j, op_j, xy_j = jax.device_put(
        (Rs_p, ts_p, cu_p, pts_p, oi_p, op_p, xy_p)
    )
    ok_j = _check_reproj_inliers_jit(
        Rs_j,
        ts_j,
        cu_j,
        pts_j,
        oi_j,
        op_j,
        xy_j,
        np_dtype(max_err_sq),
        is_bc_only=is_bc_only,
    )
    return np.asarray(jax.device_get(ok_j), dtype=bool)[:M]


@pallax_jit(static_argnames=("is_bc_only", "drop_bad_ray_obs"))
def _eval_filter_obs_metrics_jit(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_u: jnp.ndarray,
    pts3d: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    obs_xy: jnp.ndarray,
    max_err_sq: jnp.ndarray,
    cos_thresh: jnp.ndarray,
    max_z: jnp.ndarray,
    n_obs_real: jnp.ndarray,
    *,
    is_bc_only: bool,
    drop_bad_ray_obs: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused GPU projection + reprojection + exact mean-ray parallax screening.

    Returns compact boolean masks ``(bad_obs (B_m,), definitely_bad (B_p,), borderline (B_p,))``
    avoiding ``(M, 2) + (M,)`` FP64 D2H transfers and host ray/bincount loops.
    """
    dtype = Rs.dtype
    B_p = pts3d.shape[0]
    B_m = obs_img.shape[0]
    obs_real = jnp.arange(B_m, dtype=jnp.int32) < n_obs_real

    pts_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = (
        project_cam_points_brown_conrady(pts_cam, cam_u[obs_img])
        if is_bc_only
        else project_cam_points(pts_cam, cam_u[obs_img])
    )
    diff = proj - obs_xy
    err_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    zs = pts_cam[:, 2]
    pt_finite = jnp.all(jnp.isfinite(pts3d), axis=-1)
    bad_reproj = (
        (~jnp.isfinite(err_sq))
        | (zs <= jnp.asarray(1e-4, dtype=dtype))
        | (zs >= max_z)
        | (err_sq > max_err_sq)
        | (~pt_finite[obs_pt])
    )

    Cs = camera_center(Rs, ts)
    rays = pts3d[obs_pt] - Cs[obs_img]
    ray_n = jnp.linalg.norm(rays, axis=-1)
    ray_ok = jnp.isfinite(ray_n) & (ray_n >= jnp.asarray(1e-8, dtype=dtype))
    safe_norm = jnp.where(ray_ok, ray_n, jnp.asarray(1.0, dtype=dtype))
    unit_rays = jnp.where(ray_ok[:, None], rays / safe_norm[:, None], jnp.asarray(0.0, dtype=dtype))

    if drop_bad_ray_obs:
        bad_obs = bad_reproj | (~ray_ok)
        surv = obs_real & (~bad_obs)
        has_bad_ray = jnp.zeros((B_p,), dtype=jnp.bool_)
    else:
        bad_obs = bad_reproj
        surv = obs_real & (~bad_obs)
        bad_ray_obs = surv & (~ray_ok)
        has_bad_ray = jnp.zeros((B_p,), dtype=jnp.int32).at[obs_pt].add(bad_ray_obs.astype(jnp.int32)) > 0

    counts = jnp.zeros((B_p,), dtype=jnp.int32).at[obs_pt].add(surv.astype(jnp.int32))
    ray_sum = jnp.zeros((B_p, 3), dtype=dtype).at[obs_pt].add(
        jnp.where(surv[:, None], unit_rays, jnp.asarray(0.0, dtype=dtype))
    )
    valid_c = jnp.maximum(counts, jnp.int32(1)).astype(dtype)
    mean_ray = ray_sum / valid_c[:, None]
    mean_norm_sq = jnp.sum(mean_ray * mean_ray, axis=-1)

    definitely_bad = (counts < jnp.int32(2)) | (~pt_finite) | has_bad_ray
    definitely_good = (~definitely_bad) & (mean_norm_sq < cos_thresh)
    borderline = (~definitely_bad) & (~definitely_good)
    return bad_obs, definitely_bad, borderline


def _eval_filter_obs_metrics_gpu(
    Rs: np.ndarray,
    ts: np.ndarray,
    img_cam_u: np.ndarray,
    pts3d: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
    obs_xy: np.ndarray,
    max_err_sq: float,
    cos_thresh: float,
    *,
    max_z: float = float("inf"),
    drop_bad_ray_obs: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(bad_obs (M,), definitely_bad (P,), borderline (P,))`` with GPU fast-path for large M."""
    M = int(obs_img.shape[0])
    P = int(pts3d.shape[0])
    if M == 0 or P == 0:
        return (
            np.zeros((M,), dtype=bool),
            np.ones((P,), dtype=bool),
            np.zeros((P,), dtype=bool),
        )
    is_bc_only = bool(np.all(np.abs(img_cam_u[:, FAMILY_SLOT]) < 0.5))
    if (M <= 32768 and is_bc_only) or (not is_gpu_backend()):
        proj, zs = batch_project_observations(Rs, ts, img_cam_u, pts3d, obs_img, obs_pt)
        diff = proj - obs_xy
        err_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        finite_pts = np.all(np.isfinite(pts3d), axis=-1)
        bad_obs = (
            (~np.isfinite(err_sq))
            | (zs <= 1e-4)
            | (zs >= max_z)
            | (err_sq > max_err_sq)
            | (~finite_pts[obs_pt])
        )
        surv_mask = ~bad_obs
        if not np.any(surv_mask):
            return bad_obs, np.ones((P,), dtype=bool), np.zeros((P,), dtype=bool)
        Cs = -np.einsum("nji,nj->ni", Rs, ts)
        surv_idx = np.nonzero(surv_mask)[0]
        surv_p = obs_pt[surv_idx]
        surv_i = obs_img[surv_idx]
        rays_all = pts3d[surv_p] - Cs[surv_i]
        ray_norms = np.linalg.norm(rays_all, axis=-1)
        bad_ray = (~np.isfinite(ray_norms)) | (ray_norms < 1e-8)
        if drop_bad_ray_obs:
            if np.any(bad_ray):
                bad_obs[surv_idx[bad_ray]] = True
                good_r = ~bad_ray
                surv_p = surv_p[good_r]
                rays_all = rays_all[good_r]
                ray_norms = ray_norms[good_r]
            if surv_p.shape[0] == 0:
                return bad_obs, np.ones((P,), dtype=bool), np.zeros((P,), dtype=bool)
            unit_rays = rays_all / ray_norms[:, None]
            has_bad_ray = np.zeros(P, dtype=bool)
        else:
            safe_norms = np.where(bad_ray, 1.0, ray_norms)
            unit_rays = np.where(bad_ray[:, None], 0.0, rays_all / safe_norms[:, None])
            has_bad_ray = np.zeros(P, dtype=bool)
            if np.any(bad_ray):
                has_bad_ray[surv_p[bad_ray]] = True
        counts = np.bincount(surv_p, minlength=P)
        ray_sum = np.column_stack([
            np.bincount(surv_p, weights=unit_rays[:, 0], minlength=P),
            np.bincount(surv_p, weights=unit_rays[:, 1], minlength=P),
            np.bincount(surv_p, weights=unit_rays[:, 2], minlength=P),
        ])
        valid_c = np.maximum(counts, 1)
        mean_norm_sq = np.sum((ray_sum / valid_c[:, None]) ** 2, axis=-1)
        definitely_bad = (counts < 2) | (~finite_pts) | has_bad_ray
        definitely_good = (~definitely_bad) & (mean_norm_sq < cos_thresh)
        borderline = (~definitely_bad) & (~definitely_good)
        return bad_obs, definitely_bad, borderline

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    B_i = bucket_size(max(Rs.shape[0], 1), min_bucket=16)
    B_p = coarse_bucket_size(max(P, 1), min_bucket=4096, factor=4)
    B_m = coarse_bucket_size(max(M, 1), min_bucket=16384, factor=4)

    Rs_p = np.broadcast_to(np.eye(3, dtype=np_dtype), (B_i, 3, 3)).copy()
    Rs_p[: Rs.shape[0]] = Rs
    ts_p = pad_array(ts.astype(np_dtype, copy=False), B_i, fill_value=0.0)
    cu_p = np.repeat(img_cam_u[0:1].astype(np_dtype, copy=False), B_i, axis=0)
    cu_p[: img_cam_u.shape[0]] = img_cam_u
    pts_p = np.zeros((B_p, 3), dtype=np_dtype)
    pts_p[:, 2] = 1.0
    pts_p[:P] = pts3d
    oi_p = pad_array(obs_img.astype(np.int32, copy=False), B_m, fill_value=0)
    op_p = pad_array(obs_pt.astype(np.int32, copy=False), B_m, fill_value=0)
    xy_p = pad_array(obs_xy.astype(np_dtype, copy=False), B_m, fill_value=0.0)

    Rs_j, ts_j, cu_j, pts_j, oi_j, op_j, xy_j = jax.device_put(
        (Rs_p, ts_p, cu_p, pts_p, oi_p, op_p, xy_p)
    )
    bad_j, def_bad_j, bord_j = _eval_filter_obs_metrics_jit(
        Rs_j,
        ts_j,
        cu_j,
        pts_j,
        oi_j,
        op_j,
        xy_j,
        np_dtype(max_err_sq),
        np_dtype(cos_thresh),
        np_dtype(max_z),
        np.int32(M),
        is_bc_only=is_bc_only,
        drop_bad_ray_obs=drop_bad_ray_obs,
    )
    bad_h, def_bad_h, bord_h = jax.device_get((bad_j, def_bad_j, bord_j))
    return (
        np.asarray(bad_h, dtype=bool)[:M],
        np.asarray(def_bad_h, dtype=bool)[:P],
        np.asarray(bord_h, dtype=bool)[:P],
    )

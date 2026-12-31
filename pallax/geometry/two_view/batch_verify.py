"""Unified-bucket multi-pair batched GPU two-view geometric verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import (
    coarse_bucket_size,
    sample_distinct_indices_batch_gpu,
)
from pallax.kernels.compilation import pallax_jit
from pallax.geometry.camera import (
    FAMILY_SLOT,
    unproject_keypoints_chunked,
)
from pallax.config import MatchConfig, TwoViewConfig
from . import verify as _verify_mod
from .calibration import calibrate_focal_lengths_from_fundamental
from .homography import batch_refine_homography_gpu
from .pose_recovery import (
    TwoViewGeometry,
    _partition_match_buckets,
    _prepare_two_view_points_batch_gpu,
    _prepare_two_view_points_bc_batch_gpu,
    _ransac_required_iters,
)
from .solvers import _project_essential_manifold, decompose_essential_and_recover_pose
from .verify import (
    _build_final_two_view_geometry,
    _lo_polish_fundamental_batch_gpu,
    _polish_and_verify_batch_gpu,
    _ransac_essential_5pt_batch_gpu,
    _ransac_essential_5pt_sampled_batch_gpu,
    _ransac_essential_sampled_batch_gpu,
    _ransac_fundamental_7pt_sampled_batch_gpu,
    _ransac_homography_sampled_batch_gpu,
    _select_better_essential_batch_gpu,
    _wave3_polish_and_homography_batch_gpu,
)


@dataclass
class _BatchVerifyContext:
    """Shared state, caches, and JAX sharding helpers for ``verify_image_pairs_batch``."""

    features: dict
    cameras: dict
    image_metas: dict
    cfg: TwoViewConfig
    dtype: object
    np_dtype: object
    max_e_it: int
    stage1_e: int
    num_h_iters: int
    stage1_h: int
    thresh_e_32: jnp.ndarray
    thresh_h_32: jnp.ndarray
    thresh_sq: jnp.ndarray
    huber_j: jnp.ndarray
    solver_mode: str
    sample_k: int
    stage1_n: int
    u_dim: int
    prep_batch_fn: object
    guided_matching: bool
    match_config: Optional[MatchConfig]
    sharding: object
    n_dev: int
    cam_u_np_cache: dict
    cam_u_cache: dict
    guided_px_cache: dict
    uv_by_img: dict
    px_u_by_img: dict
    uv32_by_img: dict
    px32_by_img: dict
    K_by_cam: dict
    K32_by_cam: dict

    def put_sharded(self, arr_np: np.ndarray, jdtype):
        arr_c = np.asarray(arr_np, dtype=np.dtype(jdtype))
        if self.sharding is not None:
            return jax.device_put(arr_c, self.sharding)
        return jax.device_put(arr_c)

    def put_sharded_tuple(self, items: tuple[tuple[np.ndarray, object], ...]) -> tuple:
        """Single batched H2D transfer for multiple batch-axis arrays (respects SPMD sharding)."""
        arrs = tuple(np.asarray(a, dtype=np.dtype(dt)) for a, dt in items)
        if self.sharding is not None:
            return jax.device_put(arrs, self.sharding)
        return jax.device_put(arrs)

    def get_guided_undist_px(self, img_id: int, cam_id: int, K_mat: np.ndarray) -> np.ndarray:
        ckey = (img_id, cam_id)
        cached = self.guided_px_cache.get(ckey)
        if cached is not None:
            return cached
        pre_px = self.px_u_by_img.get(img_id)
        if pre_px is not None:
            px_u = pre_px.astype(np.float64, copy=False)
            self.guided_px_cache[ckey] = px_u
            return px_u
        u_cam_np = np.asarray(self.cam_u_np_cache[cam_id], dtype=np.float64)
        kpts_xy = self.features[img_id].keypoints[:, :2]
        uv_all = unproject_keypoints_chunked(
            kpts_xy,
            np.zeros((len(kpts_xy),), dtype=np.int32),
            u_cam_np[None, :],
        )
        px_u = np.column_stack(
            [uv_all[:, 0] * K_mat[0, 0] + K_mat[0, 2], uv_all[:, 1] * K_mat[1, 1] + K_mat[1, 2]]
        ).astype(np.float64, copy=False)
        self.guided_px_cache[ckey] = px_u
        return px_u


def _precompute_calibrated_image_rays(
    cal_items: list,
    features: dict,
    image_metas: dict,
    cam_u_np_cache: dict,
    all_bc: bool,
    dtype,
    np_dtype,
) -> tuple[dict, dict, dict, dict, dict, dict]:
    """Unproject every calibrated image ONCE in VRAM-bounded 1D GPU chunks."""
    if not cal_items:
        return {}, {}, {}, {}, {}, {}
    img_ids = sorted({it[1] for it in cal_items} | {it[2] for it in cal_items})
    cids = sorted({image_metas[iid].camera_id for iid in img_ids})
    cid_to_idx = {cid: k for k, cid in enumerate(cids)}
    K_by_cam = {}
    for cid in cids:
        u = cam_u_np_cache[cid]
        K_by_cam[cid] = np.array(
            [[u[0], 0.0, u[2]], [0.0, u[1], u[3]], [0.0, 0.0, 1.0]], dtype=np_dtype
        )
    K32_by_cam = {cid: K.astype(np.float32) for cid, K in K_by_cam.items()}

    kp_parts = []
    cam_idx_parts = []
    counts = []
    for iid in img_ids:
        kpts = features[iid].keypoints[:, :2]
        n_kp = int(kpts.shape[0])
        counts.append(n_kp)
        if n_kp > 0:
            kp_parts.append(kpts.astype(np_dtype, copy=False))
            cam_idx_parts.append(
                np.full(n_kp, cid_to_idx[image_metas[iid].camera_id], dtype=np.int32)
            )

    if not kp_parts:
        empty_d = np.zeros((0, 2), dtype=np_dtype)
        empty_32 = np.zeros((0, 2), dtype=np.float32)
        return (
            dict.fromkeys(img_ids, empty_d),
            dict.fromkeys(img_ids, empty_d),
            dict.fromkeys(img_ids, empty_32),
            dict.fromkeys(img_ids, empty_32),
            K_by_cam,
            K32_by_cam,
        )

    pts_flat = np.concatenate(kp_parts, axis=0)
    cam_idx_flat = np.concatenate(cam_idx_parts, axis=0)
    cam_u_arr = np.stack([cam_u_np_cache[cid] for cid in cids], axis=0).astype(np_dtype, copy=False)
    uv_flat, px_flat = unproject_keypoints_chunked(
        pts_flat,
        cam_idx_flat,
        cam_u_arr,
        return_undistorted_px=True,
        np_dtype=np_dtype,
    )

    uv_by_img = {}
    px_u_by_img = {}
    uv32_by_img = {}
    px32_by_img = {}
    off = 0
    for idx, iid in enumerate(img_ids):
        n_kp = counts[idx]
        uv_i = np.ascontiguousarray(uv_flat[off : off + n_kp])
        px_i = np.ascontiguousarray(px_flat[off : off + n_kp])
        off += n_kp
        uv_by_img[iid] = uv_i
        px_u_by_img[iid] = px_i
        uv32_by_img[iid] = uv_i.astype(np.float32, copy=False)
        px32_by_img[iid] = px_i.astype(np.float32, copy=False)
    return uv_by_img, px_u_by_img, uv32_by_img, px32_by_img, K_by_cam, K32_by_cam


def _compute_pair_chunk_size(k_cand: int, stage1_iters: int, b_pts: int, n_dev: int) -> tuple[int, int]:
    """Return ``(max_pair_chunk, P_b)`` in coarse {16, 64} tiers (multiples of ``n_dev``) to bound VRAM & compiles."""
    est_bytes_per_pair = max(1, stage1_iters * b_pts * 4)
    raw_cap = max(16, min(64, (256 * 1024 * 1024) // est_bytes_per_pair))
    max_pair_chunk = 64 if raw_cap >= 64 else 16
    if max_pair_chunk % n_dev != 0:
        max_pair_chunk = ((max_pair_chunk + n_dev - 1) // n_dev) * n_dev
    p_b = 16 if k_cand <= 16 else 64
    if p_b % n_dev != 0:
        p_b = ((p_b + n_dev - 1) // n_dev) * n_dev
    return max_pair_chunk, min(p_b, max_pair_chunk)


def _pack_prep_chunk(
    sub_records: list,
    seeds_list: list[int],
    P_target: int,
    B_uni: int,
    ctx: _BatchVerifyContext,
    *,
    fp32_only: bool = False,
    px_only: bool = False,
):
    k_sub = len(sub_records)
    vm_all = np.zeros((P_target, B_uni), dtype=bool)
    ms_all = np.zeros((P_target,), dtype=np.int32)
    seeds_all = np.zeros((P_target,), dtype=np.int32)

    if ctx.uv_by_img:
        # Fast path: reuse pre-unprojected per-image rays/pixels (zero GPU unprojection kernel!)
        arr_np_dt = np.float32 if (fp32_only or px_only) else ctx.np_dtype
        arr_j_dt = jnp.float32 if (fp32_only or px_only) else ctx.dtype
        px_src = ctx.px32_by_img if (fp32_only or px_only) else ctx.px_u_by_img
        px1_all = np.empty((P_target, B_uni, 2), dtype=arr_np_dt)
        px2_all = np.empty((P_target, B_uni, 2), dtype=arr_np_dt)
        if not px_only:
            uv_src = ctx.uv32_by_img if fp32_only else ctx.uv_by_img
            K_src = ctx.K32_by_cam if fp32_only else ctx.K_by_cam
            uv1_all = np.empty((P_target, B_uni, 2), dtype=arr_np_dt)
            uv2_all = np.empty((P_target, B_uni, 2), dtype=arr_np_dt)
            K1_all = np.empty((P_target, 3, 3), dtype=arr_np_dt)
            K2_all = np.empty((P_target, 3, 3), dtype=arr_np_dt)
        for k_i, rec in enumerate(sub_records):
            if isinstance(rec, dict):
                i, j = rec["pair"]
                matches = rec["matches"]
                M = rec["M"]
                c1 = rec["c1"]
                c2 = rec["c2"]
            else:
                _pair_idx, i, j, matches, M, c1, c2 = rec
            m0 = matches[:, 0]
            m1 = matches[:, 1]
            px1_all[k_i, :M] = px_src[i][m0]
            px2_all[k_i, :M] = px_src[j][m1]
            if M < B_uni:
                px1_all[k_i, M:] = 0.0
                px2_all[k_i, M:] = 0.0
            if not px_only:
                uv1_all[k_i, :M] = uv_src[i][m0]
                uv2_all[k_i, :M] = uv_src[j][m1]
                if M < B_uni:
                    uv1_all[k_i, M:] = 0.0
                    uv2_all[k_i, M:] = 0.0
                K1_all[k_i] = K_src[c1]
                K2_all[k_i] = K_src[c2]
            vm_all[k_i, :M] = True
            ms_all[k_i] = M
            seeds_all[k_i] = int(seeds_list[k_i])
        if k_sub < P_target:
            px1_all[k_sub:] = px1_all[k_sub - 1]
            px2_all[k_sub:] = px2_all[k_sub - 1]
            if not px_only:
                uv1_all[k_sub:] = uv1_all[k_sub - 1]
                uv2_all[k_sub:] = uv2_all[k_sub - 1]
                K1_all[k_sub:] = K1_all[k_sub - 1]
                K2_all[k_sub:] = K2_all[k_sub - 1]
            vm_all[k_sub:] = vm_all[k_sub - 1]
            ms_all[k_sub:] = ms_all[k_sub - 1]
            seeds_all[k_sub:] = seeds_all[k_sub - 1]
        if px_only:
            px1_b, px2_b, vm_b = ctx.put_sharded_tuple(
                ((px1_all, arr_j_dt), (px2_all, arr_j_dt), (vm_all, bool))
            )
            return None, None, None, None, px1_b, px2_b, vm_b, ms_all, seeds_all
        K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b = ctx.put_sharded_tuple(
            (
                (K1_all, arr_j_dt),
                (K2_all, arr_j_dt),
                (uv1_all, arr_j_dt),
                (uv2_all, arr_j_dt),
                (px1_all, arr_j_dt),
                (px2_all, arr_j_dt),
                (vm_all, bool),
            )
        )
        return K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b, ms_all, seeds_all

    p1_all = np.zeros((P_target, B_uni, 2), dtype=ctx.np_dtype)
    p2_all = np.zeros((P_target, B_uni, 2), dtype=ctx.np_dtype)
    u1_all = np.zeros((P_target, ctx.u_dim), dtype=ctx.np_dtype)
    u2_all = np.zeros((P_target, ctx.u_dim), dtype=ctx.np_dtype)
    for k_i, rec in enumerate(sub_records):
        if isinstance(rec, dict):
            i, j = rec["pair"]
            matches = rec["matches"]
            M = rec["M"]
            c1 = rec["c1"]
            c2 = rec["c2"]
        else:
            _pair_idx, i, j, matches, M, c1, c2 = rec
        p1_all[k_i, :M] = ctx.features[i].keypoints[matches[:, 0], :2].astype(ctx.np_dtype)
        p2_all[k_i, :M] = ctx.features[j].keypoints[matches[:, 1], :2].astype(ctx.np_dtype)
        vm_all[k_i, :M] = True
        u1_all[k_i] = ctx.cam_u_np_cache[c1]
        u2_all[k_i] = ctx.cam_u_np_cache[c2]
        ms_all[k_i] = M
        seeds_all[k_i] = int(seeds_list[k_i])
    if k_sub < P_target:
        p1_all[k_sub:] = p1_all[k_sub - 1]
        p2_all[k_sub:] = p2_all[k_sub - 1]
        vm_all[k_sub:] = vm_all[k_sub - 1]
        u1_all[k_sub:] = u1_all[k_sub - 1]
        u2_all[k_sub:] = u2_all[k_sub - 1]
        ms_all[k_sub:] = ms_all[k_sub - 1]
        seeds_all[k_sub:] = seeds_all[k_sub - 1]
    p1_j, p2_j, u1_j, u2_j, vm_b = ctx.put_sharded_tuple(
        (
            (p1_all, ctx.dtype),
            (p2_all, ctx.dtype),
            (u1_all, ctx.dtype),
            (u2_all, ctx.dtype),
            (vm_all, bool),
        )
    )
    from pallax.kernels.aot_cache import get_active_aot_kernel

    aot_prep = (
        get_active_aot_kernel("two_view_prep", (int(P_target), int(B_uni), str(jnp.dtype(ctx.dtype))))
        if ctx.sharding is None
        else None
    )
    prep_fn = aot_prep if aot_prep is not None else ctx.prep_batch_fn
    K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b = prep_fn(p1_j, p2_j, u1_j, u2_j)
    return K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b, ms_all, seeds_all


def _pack_raw_chunk(
    sub_records: list,
    P_target: int,
    B_u: int,
    ctx: _BatchVerifyContext,
    *,
    fp32_only: bool = False,
):
    k_sub = len(sub_records)
    out_np_dtype = np.float32 if fp32_only else ctx.np_dtype
    out_jnp_dtype = jnp.float32 if fp32_only else ctx.dtype
    p1_all = np.zeros((P_target, B_u, 2), dtype=out_np_dtype)
    p2_all = np.zeros((P_target, B_u, 2), dtype=out_np_dtype)
    vm_all = np.zeros((P_target, B_u), dtype=bool)
    ms_all = np.zeros((P_target,), dtype=np.int32)
    for k_i, rec in enumerate(sub_records):
        if isinstance(rec, dict):
            i, j = rec["pair"]
            matches = rec["matches"]
            M = rec["M"]
        else:
            _pair_idx, i, j, matches, M, _c1, _c2 = rec
        p1_all[k_i, :M] = ctx.features[i].keypoints[matches[:, 0], :2].astype(out_np_dtype, copy=False)
        p2_all[k_i, :M] = ctx.features[j].keypoints[matches[:, 1], :2].astype(out_np_dtype, copy=False)
        vm_all[k_i, :M] = True
        ms_all[k_i] = M
    if k_sub < P_target:
        p1_all[k_sub:] = p1_all[k_sub - 1]
        p2_all[k_sub:] = p2_all[k_sub - 1]
        vm_all[k_sub:] = vm_all[k_sub - 1]
        ms_all[k_sub:] = ms_all[k_sub - 1]
    p1_j, p2_j, vm_j = ctx.put_sharded_tuple(
        ((p1_all, out_jnp_dtype), (p2_all, out_jnp_dtype), (vm_all, bool))
    )
    return p1_j, p2_j, vm_j, ms_all


def _run_calibrated_wave25_tier(tier_items: list, stage_5: int, B_uni: int, ctx: _BatchVerifyContext) -> None:
    """Rescue low-inlier calibrated pairs with adaptive 5-pt Essential RANSAC tiers."""
    if not tier_items:
        return
    cfg = ctx.cfg

    raw_p5 = max(8, min(32, (128 * 1024 * 1024) // max(1, stage_5 * 10 * B_uni * 4)))
    max_p5 = 8
    while max_p5 * 2 <= raw_p5:
        max_p5 *= 2
    if max_p5 % ctx.n_dev != 0:
        max_p5 = ((max_p5 + ctx.n_dev - 1) // ctx.n_dev) * ctx.n_dev

    if len(tier_items) > max_p5:
        P_5 = max_p5
    else:
        P_5 = coarse_bucket_size(len(tier_items), min_bucket=max(8, ctx.n_dev), factor=4)
        if P_5 % ctx.n_dev != 0:
            P_5 = ((P_5 + ctx.n_dev - 1) // ctx.n_dev) * ctx.n_dev

    prev_pending = None

    def _drain_w25(sub_fb_d, k_fb_d, E5_b_d, in5_b_d, cost5_b_d, n5_b_d):
        E5_h, in5_h, cost5_h, n5_h = jax.device_get((E5_b_d, in5_b_d, cost5_b_d, n5_b_d))
        E5_np = np.asarray(E5_h, dtype=np.float32)[:k_fb_d]
        in5_np = np.asarray(in5_h, dtype=bool)[:k_fb_d]
        cost5_np = np.asarray(cost5_h, dtype=np.float64)[:k_fb_d]
        n5_np = np.asarray(n5_h, dtype=np.int32)[:k_fb_d]
        for loc_i, item in enumerate(sub_fb_d):
            c5 = float(cost5_np[loc_i])
            if c5 < item["cost_e"]:
                item["E_32_np"] = E5_np[loc_i]
                item["in_e_np"] = in5_np[loc_i]
                item["cost_e"] = c5
                item["n_e"] = int(n5_np[loc_i])
                item["gpu_best"] = False

    for f_start in range(0, len(tier_items), P_5):
        sub_fb = tier_items[f_start : f_start + P_5]
        k_fb = len(sub_fb)
        seeds_fb = [int(cfg.seed + it["seed_offset"] + 77777) for it in sub_fb]
        K1_b5, K2_b5, uv1_b5, uv2_b5, px1_b5, px2_b5, vm_b5, ms_fb, sd_fb = _pack_prep_chunk(
            sub_fb, seeds_fb, P_5, B_uni, ctx
        )
        ms_j, sd_j = ctx.put_sharded_tuple(((ms_fb, jnp.int32), (sd_fb, jnp.int32)))
        E5_b, in5_b, cost5_b, n5_b = _ransac_essential_5pt_sampled_batch_gpu(
            uv1_b5,
            uv2_b5,
            px1_b5.astype(jnp.float32),
            px2_b5.astype(jnp.float32),
            vm_b5,
            ms_j,
            sd_j,
            K1_b5.astype(jnp.float32),
            K2_b5.astype(jnp.float32),
            ctx.thresh_e_32,
            stage_5,
        )
        if prev_pending is not None:
            _drain_w25(*prev_pending)
        prev_pending = (sub_fb, k_fb, E5_b, in5_b, cost5_b, n5_b)
    if prev_pending is not None:
        _drain_w25(*prev_pending)


def _make_ctx_guided_inputs(ctx: _BatchVerifyContext, i: int, j: int, c1: int, c2: int, K1: np.ndarray, K2: np.ndarray):
    """Build lazy guided-matching input provider for ``_build_final_two_view_geometry``."""
    if not ctx.guided_matching:
        return None
    return lambda: (
        ctx.get_guided_undist_px(i, c1, K1),
        ctx.features[i].descriptors,
        ctx.get_guided_undist_px(j, c2, K2),
        ctx.features[j].descriptors,
    )


def _finalize_calibrated_pair_result(
    item: dict,
    ctx: _BatchVerifyContext,
    H_refined: Optional[np.ndarray] = None,
) -> TwoViewGeometry:
    """Classify planar/panoramic/calibrated geometry, optionally recover H-pose and rematch."""
    cfg = ctx.cfg
    i, j = item["pair"]
    R_ref, t_ref, E_ref, F_ref, final_mask = item["pose_pack"]
    h_inliers = item["h_inliers"]
    num_inliers = item["num_inliers"]
    med_tri_deg = item["med_tri_deg"]
    h_ratio = h_inliers / float(max(num_inliers, 1))
    if med_tri_deg < cfg.min_tri_angle_deg:
        config_type = "PANORAMIC" if h_ratio > 0.5 else "PLANAR_OR_PANORAMIC"
    elif h_ratio > cfg.max_homography_ratio:
        config_type = "PLANAR"
    else:
        config_type = "CALIBRATED"

    M = item["M"]
    inlier_mask_np = np.asarray(final_mask, dtype=bool)[:M]
    K1_np, K2_np = item["K1_np"], item["K2_np"]
    run_planar = (
        config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
        and int(np.count_nonzero(inlier_mask_np)) >= 8
    )
    return _build_final_two_view_geometry(
        config_type=config_type,
        matches=item["matches"],
        inlier_mask_np=inlier_mask_np,
        H_out_np=np.asarray(item["H_32"], dtype=np.float64),
        R_out_np=np.asarray(R_ref, dtype=np.float64),
        t_out_np=np.asarray(t_ref, dtype=np.float64),
        E_out_np=np.asarray(E_ref, dtype=np.float64),
        F_out_np=np.asarray(F_ref, dtype=np.float64),
        K1_np=K1_np,
        K2_np=K2_np,
        h_inliers=h_inliers,
        med_tri_deg=med_tri_deg,
        cfg=cfg,
        run_planar_refine=run_planar,
        uv1_all_m=item["uv1_np"][:M] if run_planar else None,
        uv2_all_m=item["uv2_np"][:M] if run_planar else None,
        H_refined=H_refined,
        guided_inputs_fn=_make_ctx_guided_inputs(ctx, i, j, item["c1"], item["c2"], K1_np, K2_np),
        match_config=ctx.match_config,
    )


@pallax_jit
def _cast_w1_to_f32_jit(
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1: jnp.ndarray,
    px2: jnp.ndarray,
):
    return (
        K1.astype(jnp.float32),
        K2.astype(jnp.float32),
        uv1.astype(jnp.float32),
        uv2.astype(jnp.float32),
        px1.astype(jnp.float32),
        px2.astype(jnp.float32),
    )


@pallax_jit
def _gather_w1_7_jit(
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1: jnp.ndarray,
    px2: jnp.ndarray,
    vm: jnp.ndarray,
    slots: jnp.ndarray,
):
    return K1[slots], K2[slots], uv1[slots], uv2[slots], px1[slots], px2[slots], vm[slots]


@pallax_jit
def _gather_w1_px_jit(
    px1: jnp.ndarray,
    px2: jnp.ndarray,
    vm: jnp.ndarray,
    slots: jnp.ndarray,
):
    return px1[slots], px2[slots], vm[slots]


@pallax_jit
def _merge_w2_best_jit(
    E_best: jnp.ndarray,
    in_best: jnp.ndarray,
    E2: jnp.ndarray,
    in2: jnp.ndarray,
    src_loc: jnp.ndarray,
    update_mask: jnp.ndarray,
):
    """Fixed-shape duplicate-safe Wave-2 best-model merge on GPU (zero dynamic scatters)."""
    return (
        jnp.where(update_mask[:, None, None], E2[src_loc], E_best),
        jnp.where(update_mask[:, None], in2[src_loc], in_best),
    )


@pallax_jit(static_argnames=("to_f64",))
def _gather_w3_with_best_jit(
    K1: jnp.ndarray,
    K2: jnp.ndarray,
    uv1: jnp.ndarray,
    uv2: jnp.ndarray,
    px1: jnp.ndarray,
    px2: jnp.ndarray,
    vm: jnp.ndarray,
    E_best: jnp.ndarray,
    in_best: jnp.ndarray,
    slots: jnp.ndarray,
    *,
    to_f64: bool,
):
    e_sel = E_best[slots]
    return (
        K1[slots],
        K2[slots],
        uv1[slots],
        uv2[slots],
        px1[slots],
        px2[slots],
        vm[slots],
        e_sel.astype(jnp.float64) if to_f64 else e_sel,
        in_best[slots],
    )


def _verify_calibrated_bucket(bucket_items: list, B_uni: int, ctx: _BatchVerifyContext) -> dict:
    """Verify one uniform match-count bucket of calibrated camera pairs in GPU waves."""
    K_cand = len(bucket_items)
    if K_cand == 0:
        return {}
    cfg = ctx.cfg
    max_pair_chunk, P_b = _compute_pair_chunk_size(K_cand, ctx.stage1_n, B_uni, ctx.n_dev)

    # Wave 1: Double-buffered batched Essential RANSAC (reuse GPU-packed chunk across waves when K_cand <= P_b)
    wave1 = []
    reuse_w1_gpu = (ctx.sharding is None) and (K_cand <= P_b)
    use_fp32_w1 = (ctx.solver_mode != "5pt") and (not reuse_w1_gpu)
    w1_gpu_cache = None
    w1_f32_cache = None
    w1_best_E_gpu: Optional[jax.Array] = None
    w1_best_in_gpu: Optional[jax.Array] = None
    prev_w1 = None

    def _build_w1_slots(items_list, seeds_list, P_target: int):
        k_sub = len(items_list)
        ms_arr = np.empty((P_target,), dtype=np.int32)
        sd_arr = np.empty((P_target,), dtype=np.int32)
        slots = np.empty((P_target,), dtype=np.int32)
        is_identity = (P_target == P_b) and (k_sub == K_cand)
        for loc_i, it in enumerate(items_list):
            sl = int(it["w1_slot"])
            slots[loc_i] = sl
            if is_identity and sl != loc_i:
                is_identity = False
            ms_arr[loc_i] = int(it["M"])
            sd_arr[loc_i] = int(seeds_list[loc_i])
        if k_sub < P_target:
            slots[k_sub:] = slots[k_sub - 1]
            ms_arr[k_sub:] = ms_arr[k_sub - 1]
            sd_arr[k_sub:] = sd_arr[k_sub - 1]
        return slots, ms_arr, sd_arr, is_identity

    def _gather_from_w1_gpu(
        items_list, seeds_list, P_target: int, *, px_only: bool = False, use_f32: bool = False
    ):
        assert w1_gpu_cache is not None
        K1_c, K2_c, uv1_c, uv2_c, px1_c, px2_c, vm_c = w1_gpu_cache
        if use_f32 and w1_f32_cache is not None:
            K1_s, K2_s, uv1_s, uv2_s, px1_s, px2_s = w1_f32_cache
            if ctx.solver_mode == "5pt":
                uv1_s, uv2_s = uv1_c, uv2_c
        else:
            K1_s, K2_s, uv1_s, uv2_s, px1_s, px2_s = K1_c, K2_c, uv1_c, uv2_c, px1_c, px2_c
        slots, ms_arr, sd_arr, is_identity = _build_w1_slots(items_list, seeds_list, P_target)
        if is_identity:
            if px_only:
                return None, None, None, None, px1_s, px2_s, vm_c, ms_arr, sd_arr, None
            return K1_s, K2_s, uv1_s, uv2_s, px1_s, px2_s, vm_c, ms_arr, sd_arr, None
        slots_j = jax.device_put(slots)
        if px_only:
            px1_g, px2_g, vm_g = _gather_w1_px_jit(px1_s, px2_s, vm_c, slots_j)
            return None, None, None, None, px1_g, px2_g, vm_g, ms_arr, sd_arr, slots_j
        K1_g, K2_g, uv1_g, uv2_g, px1_g, px2_g, vm_g = _gather_w1_7_jit(
            K1_s, K2_s, uv1_s, uv2_s, px1_s, px2_s, vm_c, slots_j
        )
        return K1_g, K2_g, uv1_g, uv2_g, px1_g, px2_g, vm_g, ms_arr, sd_arr, slots_j

    def _drain_w1(sub_cands_d, K_sub_d, E1_b_d, in1_b_d, cost1_b_d, n1_b_d):
        nonlocal w1_best_E_gpu, w1_best_in_gpu
        if reuse_w1_gpu:
            # Zero-mask-D2H fast path: keep (E1_b, in1_b) resident on GPU, download only tiny scalars!
            w1_best_E_gpu = E1_b_d
            w1_best_in_gpu = in1_b_d
            n1_h, cost1_h = jax.device_get((n1_b_d, cost1_b_d))
            n1_np = np.asarray(n1_h, dtype=np.int32)[:K_sub_d]
            cost1_np = np.asarray(cost1_h, dtype=np.float64)[:K_sub_d]
            for k_i, (pair_idx, i, j, matches, M, c1, c2) in enumerate(sub_cands_d):
                wave1.append(
                    {
                        "pair": (i, j),
                        "matches": matches,
                        "M": M,
                        "c1": c1,
                        "c2": c2,
                        "w1_slot": k_i,
                        "seed_offset": pair_idx * 37 + i * 7 + j,
                        "E_32_np": None,
                        "in_e_np": None,
                        "gpu_best": True,
                        "cost_e": float(cost1_np[k_i]),
                        "n_e": int(n1_np[k_i]),
                    }
                )
            return
        E1_h, in1_h, n1_h, cost1_h = jax.device_get((E1_b_d, in1_b_d, n1_b_d, cost1_b_d))
        E1_np = np.asarray(E1_h, dtype=np.float32)[:K_sub_d]
        in1_np = np.asarray(in1_h, dtype=bool)[:K_sub_d]
        n1_np = np.asarray(n1_h, dtype=np.int32)[:K_sub_d]
        cost1_np = np.asarray(cost1_h, dtype=np.float64)[:K_sub_d]
        for k_i, (pair_idx, i, j, matches, M, c1, c2) in enumerate(sub_cands_d):
            wave1.append(
                {
                    "pair": (i, j),
                    "matches": matches,
                    "M": M,
                    "c1": c1,
                    "c2": c2,
                    "w1_slot": k_i,
                    "seed_offset": pair_idx * 37 + i * 7 + j,
                    "E_32_np": E1_np[k_i],
                    "in_e_np": in1_np[k_i],
                    "gpu_best": False,
                    "cost_e": float(cost1_np[k_i]),
                    "n_e": int(n1_np[k_i]),
                }
            )

    for c_start in range(0, K_cand, P_b):
        sub_cands = bucket_items[c_start : c_start + P_b]
        K_sub = len(sub_cands)
        seeds_w1 = [int(cfg.seed + pair_idx * 37 + i * 7 + j) for pair_idx, i, j, _m, _M, _c1, _c2 in sub_cands]
        K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b, ms_all, seeds_all = _pack_prep_chunk(
            sub_cands, seeds_w1, P_b, B_uni, ctx, fp32_only=use_fp32_w1
        )
        if reuse_w1_gpu:
            w1_gpu_cache = (K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b)
        K1_32_b, K2_32_b, uv1_32_b, uv2_32_b, px1_32_b, px2_32_b = (
            (K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b)
            if use_fp32_w1
            else _cast_w1_to_f32_jit(K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b)
        )
        if reuse_w1_gpu:
            w1_f32_cache = (K1_32_b, K2_32_b, uv1_32_b, uv2_32_b, px1_32_b, px2_32_b)
        ms_j, sd_j = ctx.put_sharded_tuple(((ms_all, jnp.int32), (seeds_all, jnp.int32)))
        if ctx.solver_mode == "5pt":
            E1_b, in1_b, cost1_b, n1_b = _ransac_essential_5pt_sampled_batch_gpu(
                uv1_b,
                uv2_b,
                px1_32_b,
                px2_32_b,
                vm_b,
                ms_j,
                sd_j,
                K1_32_b,
                K2_32_b,
                ctx.thresh_e_32,
                ctx.stage1_n,
            )
        else:
            E1_b, in1_b, cost1_b, n1_b = _ransac_essential_sampled_batch_gpu(
                uv1_32_b,
                uv2_32_b,
                px1_32_b,
                px2_32_b,
                vm_b,
                ms_j,
                sd_j,
                K1_32_b,
                K2_32_b,
                ctx.thresh_e_32,
                ctx.stage1_n,
            )
        if prev_w1 is not None:
            _drain_w1(*prev_w1)
        prev_w1 = (sub_cands, K_sub, E1_b, in1_b, cost1_b, n1_b)
    if prev_w1 is not None:
        _drain_w1(*prev_w1)

    # Wave 2: Reuse compiled Wave-1 kernel (P_b, stage1_n) with garbage-pair early exit & double buffering
    w2_tasks = []
    min_w2_inliers = max(8, cfg.min_num_inliers // 2)
    for item in wave1:
        n1 = item["n_e"]
        w_est = n1 / float(item["M"])
        if ctx.solver_mode == "5pt":
            max_5 = min(ctx.max_e_it, 2048)
            req_5 = _ransac_required_iters(w_est, 5, max_5, confidence=0.999)
            if req_5 > ctx.stage1_n and max_5 > ctx.stage1_n:
                extra_n = min(req_5, max_5) - ctx.stage1_n
                n_rds = max(1, (extra_n + ctx.stage1_n - 1) // ctx.stage1_n)
                for rd in range(n_rds):
                    w2_tasks.append((item, int(cfg.seed + item["seed_offset"] + 50001 + rd * 1009)))
        else:
            if n1 < min_w2_inliers and w_est < 0.08:
                continue
            req_e = _ransac_required_iters(w_est, 8, ctx.max_e_it, confidence=0.999)
            if req_e > ctx.stage1_n and ctx.max_e_it > ctx.stage1_n:
                extra_n = min(req_e, ctx.max_e_it) - ctx.stage1_n
                n_rds = max(1, (extra_n + ctx.stage1_n - 1) // ctx.stage1_n)
                if w_est < 0.12 and n1 < cfg.min_num_inliers:
                    n_rds = min(n_rds, 2)
                for rd in range(n_rds):
                    w2_tasks.append((item, int(cfg.seed + item["seed_offset"] + 50001 + rd * 1009)))

    prev_w2 = None

    def _drain_w2(sub_t_d, k_t_d, E2_b_d, in2_b_d, cost2_b_d, n2_b_d):
        nonlocal w1_best_E_gpu, w1_best_in_gpu
        if w1_best_E_gpu is not None and w1_best_in_gpu is not None:
            cost2_h, n2_h = jax.device_get((cost2_b_d, n2_b_d))
            cost2_np = np.asarray(cost2_h, dtype=np.float64)[:k_t_d]
            n2_np = np.asarray(n2_h, dtype=np.int32)[:k_t_d]
            src_loc_np = np.zeros((P_b,), dtype=np.int32)
            upd_mask_np = np.zeros((P_b,), dtype=bool)
            any_upd = False
            for loc_i, (item, _) in enumerate(sub_t_d):
                c2 = float(cost2_np[loc_i])
                if c2 < item["cost_e"]:
                    item["cost_e"] = c2
                    item["n_e"] = int(n2_np[loc_i])
                    item["gpu_best"] = True
                    sl = int(item["w1_slot"])
                    src_loc_np[sl] = loc_i
                    upd_mask_np[sl] = True
                    any_upd = True
            if any_upd:
                src_j, m_j = jax.device_put((src_loc_np, upd_mask_np))
                w1_best_E_gpu, w1_best_in_gpu = _merge_w2_best_jit(
                    w1_best_E_gpu, w1_best_in_gpu, E2_b_d, in2_b_d, src_j, m_j
                )
            return
        E2_h, in2_h, cost2_h, n2_h = jax.device_get((E2_b_d, in2_b_d, cost2_b_d, n2_b_d))
        E2_np = np.asarray(E2_h, dtype=np.float32)[:k_t_d]
        in2_np = np.asarray(in2_h, dtype=bool)[:k_t_d]
        cost2_np = np.asarray(cost2_h, dtype=np.float64)[:k_t_d]
        n2_np = np.asarray(n2_h, dtype=np.int32)[:k_t_d]
        for loc_i, (item, _) in enumerate(sub_t_d):
            c2 = float(cost2_np[loc_i])
            if c2 < item["cost_e"]:
                item["E_32_np"] = E2_np[loc_i]
                item["in_e_np"] = in2_np[loc_i]
                item["cost_e"] = c2
                item["n_e"] = int(n2_np[loc_i])

    for w_start in range(0, len(w2_tasks), P_b):
        sub_t = w2_tasks[w_start : w_start + P_b]
        k_t = len(sub_t)
        items_t = [it for it, _sd in sub_t]
        seeds_t = [sd for _it, sd in sub_t]
        if w1_gpu_cache is not None:
            K1_32_b2, K2_32_b2, uv1_b2, uv2_b2, px1_32_b2, px2_32_b2, vm_b2, ms_t, sd_t, _slots_w2 = (
                _gather_from_w1_gpu(items_t, seeds_t, P_b, use_f32=True)
            )
            uv1_32_b2, uv2_32_b2 = uv1_b2, uv2_b2
        else:
            K1_b2, K2_b2, uv1_b2, uv2_b2, px1_b2, px2_b2, vm_b2, ms_t, sd_t = _pack_prep_chunk(
                items_t, seeds_t, P_b, B_uni, ctx, fp32_only=use_fp32_w1
            )
            if use_fp32_w1:
                K1_32_b2, K2_32_b2, uv1_32_b2, uv2_32_b2, px1_32_b2, px2_32_b2 = (
                    K1_b2, K2_b2, uv1_b2, uv2_b2, px1_b2, px2_b2
                )
            else:
                K1_32_b2, K2_32_b2, uv1_32_b2, uv2_32_b2, px1_32_b2, px2_32_b2 = (
                    _cast_w1_to_f32_jit(K1_b2, K2_b2, uv1_b2, uv2_b2, px1_b2, px2_b2)
                )
        ms_j2, sd_j2 = ctx.put_sharded_tuple(((ms_t, jnp.int32), (sd_t, jnp.int32)))
        if ctx.solver_mode == "5pt":
            E2_b, in2_b, cost2_b, n2_b = _ransac_essential_5pt_sampled_batch_gpu(
                uv1_b2, uv2_b2, px1_32_b2, px2_32_b2, vm_b2, ms_j2, sd_j2, K1_32_b2, K2_32_b2, ctx.thresh_e_32, ctx.stage1_n
            )
        else:
            E2_b, in2_b, cost2_b, n2_b = _ransac_essential_sampled_batch_gpu(
                uv1_32_b2,
                uv2_32_b2,
                px1_32_b2,
                px2_32_b2,
                vm_b2,
                ms_j2,
                sd_j2,
                K1_32_b2,
                K2_32_b2,
                ctx.thresh_e_32,
                ctx.stage1_n,
            )
        if prev_w2 is not None:
            _drain_w2(*prev_w2)
        prev_w2 = (sub_t, k_t, E2_b, in2_b, cost2_b, n2_b)
    if prev_w2 is not None:
        _drain_w2(*prev_w2)

    # Wave 2.5 (Hybrid GPU): rescue low-inlier pairs with adaptive 5-pt iteration tiers
    if ctx.solver_mode == "auto":
        fb_fast = []
        fb_full = []
        max_5_cap = min(256, ctx.max_e_it)
        for item in wave1:
            M_it = item["M"]
            n_it = item["n_e"]
            if M_it >= cfg.min_num_inliers and (
                n_it < max(cfg.min_num_inliers, 20)
                or ((n_it / float(M_it)) < 0.22 and M_it >= 20)
            ):
                min_w_possible = min(0.99, cfg.min_num_inliers / float(max(M_it, 1)))
                max_useful_5 = _ransac_required_iters(min_w_possible, 5, max_5_cap, confidence=0.999)
                if max_useful_5 <= 64:
                    fb_fast.append(item)
                else:
                    fb_full.append(item)
        if len(fb_fast) < 16 and fb_full:
            fb_full.extend(fb_fast)
            fb_fast = []
        _run_calibrated_wave25_tier(fb_fast, min(64, ctx.max_e_it), B_uni, ctx)
        _run_calibrated_wave25_tier(fb_full, max_5_cap, B_uni, ctx)

    # Wave 3: Single-launch fused LO-RANSAC + Sampson LM + Homography RANSAC mega-batches
    grp_all = [it for it in wave1 if it["n_e"] >= max(8, cfg.min_num_inliers // 2)]
    if not grp_all:
        return {}
    max_w3_chunk = max(max(16, ctx.n_dev), min(64, max_pair_chunk))
    if max_w3_chunk % ctx.n_dev != 0:
        max_w3_chunk = ((max_w3_chunk + ctx.n_dev - 1) // ctx.n_dev) * ctx.n_dev
    K_grp_all = len(grp_all)
    P_w3 = max_w3_chunk if K_grp_all > max_w3_chunk else (P_b if P_b <= max_w3_chunk else max_w3_chunk)

    h2_tasks = []
    passing = []
    use_pre_uv = bool(ctx.uv_by_img)
    prev_w3 = None

    def _drain_w3(grp_d, K_grp_d, w3_out_d, K1_b3_d, K2_b3_d, uv1_b3_d, uv2_b3_d):
        if use_pre_uv:
            (
                R_h, t_h, E_h, F_h, mask_h, n_e_in_h, n_ch_init_h, n_in_h, med_tri_h,
                H1_h, in1_h_h, cost_h_h, n_h1_h,
            ) = jax.device_get(w3_out_d)
            K1_np_b = K2_np_b = uv1_np_b = uv2_np_b = None
        else:
            (
                R_h, t_h, E_h, F_h, mask_h, n_e_in_h, n_ch_init_h, n_in_h, med_tri_h,
                H1_h, in1_h_h, cost_h_h, n_h1_h, K1_h, K2_h, uv1_h, uv2_h,
            ) = jax.device_get(w3_out_d + (K1_b3_d, K2_b3_d, uv1_b3_d, uv2_b3_d))
            K1_np_b = np.asarray(K1_h, dtype=np.float64)[:K_grp_d]
            K2_np_b = np.asarray(K2_h, dtype=np.float64)[:K_grp_d]
            uv1_np_b = np.asarray(uv1_h, dtype=np.float64)[:K_grp_d]
            uv2_np_b = np.asarray(uv2_h, dtype=np.float64)[:K_grp_d]
        R_np = np.asarray(R_h, dtype=np.float64)[:K_grp_d]
        t_np = np.asarray(t_h, dtype=np.float64)[:K_grp_d]
        E_np = np.asarray(E_h, dtype=np.float64)[:K_grp_d]
        F_np = np.asarray(F_h, dtype=np.float64)[:K_grp_d]
        mask_np_all = np.asarray(mask_h, dtype=bool)[:K_grp_d]
        n_e_in_np = np.asarray(n_e_in_h, dtype=np.int32)[:K_grp_d]
        n_ch_init_np = np.asarray(n_ch_init_h, dtype=np.int32)[:K_grp_d]
        n_in_np = np.asarray(n_in_h, dtype=np.int32)[:K_grp_d]
        med_tri_np = np.asarray(med_tri_h, dtype=np.float64)[:K_grp_d]
        H1_np = np.asarray(H1_h, dtype=np.float64)[:K_grp_d]
        in1_h_np = np.asarray(in1_h_h, dtype=bool)[:K_grp_d]
        cost_h_np = np.asarray(cost_h_h, dtype=np.float64)[:K_grp_d]
        n_h1_np = np.asarray(n_h1_h, dtype=np.int32)[:K_grp_d]

        for k_idx, item in enumerate(grp_d):
            num_e_inliers = int(n_e_in_np[k_idx])
            num_inliers = int(n_in_np[k_idx])
            h_inliers = int(n_h1_np[k_idx])
            if (
                num_e_inliers < cfg.min_num_inliers
                or (num_e_inliers / float(item["M"])) < cfg.min_inlier_ratio
            ):
                continue
            cheiral_ok = (
                int(n_ch_init_np[k_idx]) >= cfg.min_num_inliers
                and num_inliers >= cfg.min_num_inliers
            )
            if not cheiral_ok:
                if (
                    h_inliers < cfg.min_num_inliers
                    or (h_inliers / float(item["M"])) < cfg.min_inlier_ratio
                    or (h_inliers / float(max(num_e_inliers, 1))) <= 0.5
                ):
                    continue
                num_inliers = h_inliers
                med_tri_deg_k = 0.0
                pair_mask = in1_h_np[k_idx]
                item["is_panoramic_rescue"] = True
            else:
                med_tri_deg_k = float(med_tri_np[k_idx])
                pair_mask = mask_np_all[k_idx]
                item["is_panoramic_rescue"] = False
            h_ratio_1 = h_inliers / float(max(num_inliers, 1))
            item["h_inliers"] = h_inliers
            item["H_32"] = H1_np[k_idx]
            item["cost_h"] = float(cost_h_np[k_idx])
            item["num_inliers"] = num_inliers
            item["med_tri_deg"] = med_tri_deg_k
            if use_pre_uv:
                item["K1_np"] = ctx.K_by_cam[item["c1"]].astype(np.float64, copy=False)
                item["K2_np"] = ctx.K_by_cam[item["c2"]].astype(np.float64, copy=False)
            else:
                item["K1_np"] = K1_np_b[k_idx]
                item["K2_np"] = K2_np_b[k_idx]
            if (
                med_tri_deg_k < cfg.min_tri_angle_deg
                or h_ratio_1 >= 0.45
                or h_ratio_1 > cfg.max_homography_ratio
            ):
                if use_pre_uv:
                    i_it, j_it = item["pair"]
                    m_it = item["matches"]
                    item["uv1_np"] = ctx.uv_by_img[i_it][m_it[:, 0]].astype(np.float64, copy=False)
                    item["uv2_np"] = ctx.uv_by_img[j_it][m_it[:, 1]].astype(np.float64, copy=False)
                else:
                    item["uv1_np"] = uv1_np_b[k_idx]
                    item["uv2_np"] = uv2_np_b[k_idx]
            item["pose_pack"] = (
                R_np[k_idx],
                t_np[k_idx],
                E_np[k_idx],
                F_np[k_idx],
                pair_mask,
            )
            passing.append(item)

            req_h = _ransac_required_iters(h_inliers / float(item["M"]), 4, ctx.num_h_iters, confidence=0.999)
            if h_ratio_1 >= 0.45 and req_h > ctx.stage1_h and ctx.num_h_iters > ctx.stage1_h:
                extra_h = min(req_h, ctx.num_h_iters) - ctx.stage1_h
                n_rds_h = max(1, (extra_h + ctx.stage1_h - 1) // ctx.stage1_h)
                for rd in range(n_rds_h):
                    h2_tasks.append((item, int(cfg.seed + item["seed_offset"] + 150007 + rd * 1009)))

    for w_start in range(0, K_grp_all, P_w3):
        grp = grp_all[w_start : w_start + P_w3]
        K_grp = len(grp)
        seeds_h = [int(cfg.seed + it["seed_offset"] + 100003) for it in grp]
        if w1_gpu_cache is not None and w1_best_E_gpu is not None and w1_best_in_gpu is not None:
            # Patch any Wave-2.5 5-pt CPU-rescued slots back into GPU cache via fixed-shape merge (rare)
            cpu_patched = [it for it in grp if not it.get("gpu_best", False)]
            if cpu_patched:
                p_E_np = np.zeros((P_b, 3, 3), dtype=np.float32)
                p_in_np = np.zeros((P_b, B_uni), dtype=bool)
                p_mask_np = np.zeros((P_b,), dtype=bool)
                for it in cpu_patched:
                    sl = int(it["w1_slot"])
                    p_E_np[sl] = it["E_32_np"].astype(np.float32, copy=False)
                    p_in_np[sl] = it["in_e_np"]
                    p_mask_np[sl] = True
                    it["gpu_best"] = True
                p_E_j, p_in_j, p_idx_j, p_m_j = jax.device_put(
                    (p_E_np, p_in_np, np.arange(P_b, dtype=np.int32), p_mask_np)
                )
                w1_best_E_gpu, w1_best_in_gpu = _merge_w2_best_jit(
                    w1_best_E_gpu, w1_best_in_gpu, p_E_j, p_in_j, p_idx_j, p_m_j
                )
            slots_w3_np, ms_h_np, seeds_h_np, is_id_w3 = _build_w1_slots(grp, seeds_h, P_w3)
            K1_c, K2_c, uv1_c, uv2_c, px1_c, px2_c, vm_c = w1_gpu_cache
            if is_id_w3:
                K1_b3, K2_b3, uv1_b3, uv2_b3, px1_b3, px2_b3, vm_b3 = (
                    K1_c, K2_c, uv1_c, uv2_c, px1_c, px2_c, vm_c
                )
                E_b3 = w1_best_E_gpu.astype(ctx.dtype) if ctx.dtype != jnp.float32 else w1_best_E_gpu
                in_b3 = w1_best_in_gpu
                ms_h_j, sd_h_j = ctx.put_sharded_tuple(((ms_h_np, jnp.int32), (seeds_h_np, jnp.int32)))
            else:
                slots_w3_j, ms_h_j, sd_h_j = ctx.put_sharded_tuple(
                    ((slots_w3_np, jnp.int32), (ms_h_np, jnp.int32), (seeds_h_np, jnp.int32))
                )
                K1_b3, K2_b3, uv1_b3, uv2_b3, px1_b3, px2_b3, vm_b3, E_b3, in_b3 = (
                    _gather_w3_with_best_jit(
                        K1_c,
                        K2_c,
                        uv1_c,
                        uv2_c,
                        px1_c,
                        px2_c,
                        vm_c,
                        w1_best_E_gpu,
                        w1_best_in_gpu,
                        slots_w3_j,
                        to_f64=(ctx.dtype == jnp.float64),
                    )
                )
        else:
            K1_b3, K2_b3, uv1_b3, uv2_b3, px1_b3, px2_b3, vm_b3, ms_h_np, seeds_h_np = (
                _pack_prep_chunk(grp, seeds_h, P_w3, B_uni, ctx)
            )
            E_np3 = np.stack([it["E_32_np"].astype(ctx.np_dtype, copy=False) for it in grp], axis=0)
            in_np3 = np.stack([it["in_e_np"] for it in grp], axis=0)
            if K_grp < P_w3:
                pad_n = P_w3 - K_grp
                E_np3 = np.concatenate([E_np3, np.repeat(E_np3[-1:], pad_n, axis=0)], axis=0)
                in_np3 = np.concatenate([in_np3, np.repeat(in_np3[-1:], pad_n, axis=0)], axis=0)
            E_b3, in_b3, ms_h_j, sd_h_j = ctx.put_sharded_tuple(
                ((E_np3, ctx.dtype), (in_np3, bool), (ms_h_np, jnp.int32), (seeds_h_np, jnp.int32))
            )
        w3_out = _wave3_polish_and_homography_batch_gpu(
            E_b3,
            in_b3,
            uv1_b3,
            uv2_b3,
            px1_b3,
            px2_b3,
            vm_b3,
            K1_b3,
            K2_b3,
            ms_h_j,
            sd_h_j,
            ctx.thresh_sq,
            ctx.huber_j,
            ctx.thresh_h_32,
            ctx.stage1_h,
        )
        if prev_w3 is not None:
            _drain_w3(*prev_w3)
        prev_w3 = (grp, K_grp, w3_out, K1_b3, K2_b3, uv1_b3, uv2_b3)
    if prev_w3 is not None:
        _drain_w3(*prev_w3)

    prev_h2 = None

    def _drain_h2(sub_h_d, k_h_d, H2_b_d, in2_h_b_d, cost2_h_b_d, n_h2_b_d):
        H2_h, in2_h_h, c2_h_h, n2_h_h = jax.device_get((H2_b_d, in2_h_b_d, cost2_h_b_d, n_h2_b_d))
        H2_np = np.asarray(H2_h, dtype=np.float64)[:k_h_d]
        in2_h_np = np.asarray(in2_h_h, dtype=bool)[:k_h_d]
        c2_h_np = np.asarray(c2_h_h, dtype=np.float64)[:k_h_d]
        n2_h_np = np.asarray(n2_h_h, dtype=np.int32)[:k_h_d]
        for loc_i, (item, _) in enumerate(sub_h_d):
            if float(c2_h_np[loc_i]) < float(item["cost_h"]):
                item["H_32"] = H2_np[loc_i]
                item["cost_h"] = float(c2_h_np[loc_i])
                item["h_inliers"] = int(n2_h_np[loc_i])
                if item.get("is_panoramic_rescue"):
                    item["num_inliers"] = int(n2_h_np[loc_i])
                    R_p, t_p, E_p, F_p, _m_p = item["pose_pack"]
                    item["pose_pack"] = (R_p, t_p, E_p, F_p, in2_h_np[loc_i])

    for h_start in range(0, len(h2_tasks), P_w3):
        sub_h = h2_tasks[h_start : h_start + P_w3]
        k_h = len(sub_h)
        items_h = [it for it, _sd in sub_h]
        seeds_h = [sd for _it, sd in sub_h]
        if w1_gpu_cache is not None:
            _K1_bh, _K2_bh, _uv1_bh, _uv2_bh, px1_bh, px2_bh, vm_bh, ms_h, sd_h, _slots_h2 = (
                _gather_from_w1_gpu(items_h, seeds_h, P_w3, px_only=True, use_f32=True)
            )
            px1_bh_32, px2_bh_32 = px1_bh, px2_bh
        else:
            _K1_bh, _K2_bh, _uv1_bh, _uv2_bh, px1_bh, px2_bh, vm_bh, ms_h, sd_h = (
                _pack_prep_chunk(items_h, seeds_h, P_w3, B_uni, ctx, px_only=True)
            )
            px1_bh_32 = px1_bh.astype(jnp.float32)
            px2_bh_32 = px2_bh.astype(jnp.float32)
        ms_hj, sd_hj = ctx.put_sharded_tuple(((ms_h, jnp.int32), (sd_h, jnp.int32)))
        H2_b, in2_h_b, cost2_h_b, n_h2_b = _ransac_homography_sampled_batch_gpu(
            px1_bh_32, px2_bh_32, vm_bh, ms_hj, sd_hj, ctx.thresh_h_32, ctx.stage1_h
        )
        if prev_h2 is not None:
            _drain_h2(*prev_h2)
        prev_h2 = (sub_h, k_h, H2_b, in2_h_b, cost2_h_b, n_h2_b)
    if prev_h2 is not None:
        _drain_h2(*prev_h2)

    # Batch-refine all planar/panoramic homographies in ONE GPU jax.vmap pass
    planar_pairs_idx = []
    planar_H_inits = []
    planar_px1 = []
    planar_px2 = []
    for p_idx, item in enumerate(passing):
        num_inl = int(item["num_inliers"])
        h_ratio = item["h_inliers"] / float(max(num_inl, 1))
        is_pl = (item["med_tri_deg"] < cfg.min_tri_angle_deg) or (h_ratio > cfg.max_homography_ratio)
        if is_pl and num_inl >= 8:
            M = item["M"]
            K1_f = np.asarray(item["K1_np"], dtype=np.float64)
            K2_f = np.asarray(item["K2_np"], dtype=np.float64)
            uv1_m = np.asarray(item["uv1_np"][:M], dtype=np.float64)
            uv2_m = np.asarray(item["uv2_np"][:M], dtype=np.float64)
            px1_m = np.column_stack([uv1_m[:, 0] * K1_f[0, 0] + K1_f[0, 2], uv1_m[:, 1] * K1_f[1, 1] + K1_f[1, 2]])
            px2_m = np.column_stack([uv2_m[:, 0] * K2_f[0, 0] + K2_f[0, 2], uv2_m[:, 1] * K2_f[1, 1] + K2_f[1, 2]])
            planar_pairs_idx.append(p_idx)
            planar_H_inits.append(np.asarray(item["H_32"], dtype=np.float64))
            planar_px1.append(px1_m)
            planar_px2.append(px2_m)
    H_ref_map: dict[int, np.ndarray] = {}
    if planar_pairs_idx:
        H_ref_list = batch_refine_homography_gpu(
            planar_H_inits, planar_px1, planar_px2, max_err_px=float(cfg.max_homography_error)
        )
        for p_idx, H_r in zip(planar_pairs_idx, H_ref_list):
            H_ref_map[p_idx] = H_r

    return {
        item["pair"]: _finalize_calibrated_pair_result(item, ctx, H_refined=H_ref_map.get(p_idx))
        for p_idx, item in enumerate(passing)
    }


def _verify_uncalibrated_bucket_fundamental(
    bucket_items: list, B_u: int, ctx: _BatchVerifyContext
) -> tuple[list, dict, int]:
    """Run Waves 1, 2, and 2.5 (7-pt F-RANSAC + FP64 LO polish + H check) on one uncalibrated bucket."""
    K_cand = len(bucket_items)
    if K_cand == 0:
        return [], {}, 0
    cfg = ctx.cfg
    stage1_f = min(256, ctx.max_e_it)
    max_pair_chunk, P_b = _compute_pair_chunk_size(K_cand, stage1_f, B_u, ctx.n_dev)

    # Wave 1: Double-buffered batched 7-pt Fundamental RANSAC directly on FP32 pixel coords
    f_wave = []
    prev_w1 = None

    def _drain_w1(sub_cands_d, K_sub_d, F1_b_d, in1_b_d, cost1_b_d, n1_b_d):
        F1_h, in1_h, n1_h, cost1_h = jax.device_get((F1_b_d, in1_b_d, n1_b_d, cost1_b_d))
        F1_np = np.asarray(F1_h, dtype=np.float32)[:K_sub_d]
        in1_np = np.asarray(in1_h, dtype=bool)[:K_sub_d]
        n1_np = np.asarray(n1_h, dtype=np.int32)[:K_sub_d]
        cost1_np = np.asarray(cost1_h, dtype=np.float64)[:K_sub_d]
        for k_i, (pair_idx, i, j, matches, M, c1, c2) in enumerate(sub_cands_d):
            f_wave.append(
                {
                    "pair": (i, j),
                    "matches": matches,
                    "M": M,
                    "c1": c1,
                    "c2": c2,
                    "seed_offset": pair_idx * 37 + i * 7 + j,
                    "F_32_np": F1_np[k_i],
                    "in_f_np": in1_np[k_i],
                    "cost_f": float(cost1_np[k_i]),
                    "n_f": int(n1_np[k_i]),
                }
            )

    for c_start in range(0, K_cand, P_b):
        sub_cands = bucket_items[c_start : c_start + P_b]
        K_sub = len(sub_cands)
        p1_j, p2_j, vm_b, ms_all = _pack_raw_chunk(sub_cands, P_b, B_u, ctx, fp32_only=True)
        seeds_all = np.empty((P_b,), dtype=np.int32)
        for k_i, (pair_idx, i, j, _m, _M, _c1, _c2) in enumerate(sub_cands):
            seeds_all[k_i] = int(cfg.seed + pair_idx * 37 + i * 7 + j)
        if K_sub < P_b:
            seeds_all[K_sub:] = seeds_all[K_sub - 1]
        ms_j, sd_j = ctx.put_sharded_tuple(((ms_all, jnp.int32), (seeds_all, jnp.int32)))
        F1_b, in1_b, cost1_b, n1_b = _ransac_fundamental_7pt_sampled_batch_gpu(
            p1_j, p2_j, vm_b, ms_j, sd_j, ctx.thresh_e_32, stage1_f
        )
        if prev_w1 is not None:
            _drain_w1(*prev_w1)
        prev_w1 = (sub_cands, K_sub, F1_b, in1_b, cost1_b, n1_b)
    if prev_w1 is not None:
        _drain_w1(*prev_w1)

    # Wave 2: Double-buffered adaptive extra 7-pt F-RANSAC iterations reusing (P_b, stage1_f)
    w2_tasks = []
    min_w2_inliers = max(8, cfg.min_num_inliers // 2)
    for item in f_wave:
        n1 = item["n_f"]
        w_est = n1 / float(item["M"])
        if n1 < min_w2_inliers and w_est < 0.08:
            continue
        req_f = _ransac_required_iters(w_est, 7, ctx.max_e_it, confidence=0.999)
        if req_f > stage1_f and ctx.max_e_it > stage1_f:
            extra_f = min(req_f, ctx.max_e_it) - stage1_f
            n_rds = max(1, (extra_f + stage1_f - 1) // stage1_f)
            if w_est < 0.12 and n1 < cfg.min_num_inliers:
                n_rds = min(n_rds, 2)
            for rd in range(n_rds):
                w2_tasks.append((item, int(cfg.seed + item["seed_offset"] + 70001 + rd * 1009)))

    prev_w2 = None

    def _drain_w2(sub_t_d, k_t_d, F2_b_d, in2_b_d, cost2_b_d, n2_b_d):
        F2_h, in2_h, c2_h, n2_h = jax.device_get((F2_b_d, in2_b_d, cost2_b_d, n2_b_d))
        F2_np = np.asarray(F2_h, dtype=np.float32)[:k_t_d]
        in2_np = np.asarray(in2_h, dtype=bool)[:k_t_d]
        c2_np = np.asarray(c2_h, dtype=np.float64)[:k_t_d]
        n2_np = np.asarray(n2_h, dtype=np.int32)[:k_t_d]
        for loc_i, (item, _) in enumerate(sub_t_d):
            if float(c2_np[loc_i]) < item["cost_f"]:
                item["F_32_np"] = F2_np[loc_i]
                item["in_f_np"] = in2_np[loc_i]
                item["cost_f"] = float(c2_np[loc_i])
                item["n_f"] = int(n2_np[loc_i])

    for w_start in range(0, len(w2_tasks), P_b):
        sub_t = w2_tasks[w_start : w_start + P_b]
        k_t = len(sub_t)
        items_t = [it for it, _sd in sub_t]
        sd_t = np.array([sd for _it, sd in sub_t], dtype=np.int32)
        if k_t < P_b:
            sd_t = np.concatenate([sd_t, np.repeat(sd_t[-1:], P_b - k_t)])
        p1_b2, p2_b2, vm_b2, ms_t = _pack_raw_chunk(items_t, P_b, B_u, ctx, fp32_only=True)
        ms_j2, sd_j2 = ctx.put_sharded_tuple(((ms_t, jnp.int32), (sd_t, jnp.int32)))
        F2_b, in2_b, cost2_b, n2_b = _ransac_fundamental_7pt_sampled_batch_gpu(
            p1_b2, p2_b2, vm_b2, ms_j2, sd_j2, ctx.thresh_e_32, stage1_f
        )
        if prev_w2 is not None:
            _drain_w2(*prev_w2)
        prev_w2 = (sub_t, k_t, F2_b, in2_b, cost2_b, n2_b)
    if prev_w2 is not None:
        _drain_w2(*prev_w2)

    # Wave 2.5: Double-buffered FP64 weighted 8-pt LO-RANSAC polish + Homography check
    cand_f = [it for it in f_wave if it["n_f"] >= max(8, cfg.min_num_inliers // 2)]
    if not cand_f:
        return [], {}, 0
    max_w3_chunk = max(max(16, ctx.n_dev), min(64, max_pair_chunk))
    if max_w3_chunk % ctx.n_dev != 0:
        max_w3_chunk = ((max_w3_chunk + ctx.n_dev - 1) // ctx.n_dev) * ctx.n_dev
    P_w3 = max_w3_chunk if len(cand_f) > max_w3_chunk else (P_b if P_b <= max_w3_chunk else max_w3_chunk)

    passing_f = []
    pair_f_for_cal = {}
    prev_w25 = None

    def _drain_w25_u(grp_d, k_g_d, F_pol_b_d, in_pol_b_d, H1_b_d, n_h1_b_d):
        F_pol_h, in_pol_h, H1_h, n_h1_h = jax.device_get((F_pol_b_d, in_pol_b_d, H1_b_d, n_h1_b_d))
        F_pol_np = np.asarray(F_pol_h, dtype=np.float64)[:k_g_d]
        in_pol_np = np.asarray(in_pol_h, dtype=bool)[:k_g_d]
        H1_np = np.asarray(H1_h, dtype=np.float64)[:k_g_d]
        n_h1_np = np.asarray(n_h1_h, dtype=np.int32)[:k_g_d]
        for loc_i, item in enumerate(grp_d):
            M = item["M"]
            in_m = in_pol_np[loc_i, :M]
            n_f = int(np.sum(in_m))
            if n_f < cfg.min_num_inliers or (n_f / float(M)) < cfg.min_inlier_ratio:
                continue
            h_inliers = int(n_h1_np[loc_i])
            h_ratio = h_inliers / float(max(n_f, 1))
            item["F_pol_np"] = F_pol_np[loc_i]
            item["in_pol_full_np"] = in_pol_np[loc_i]
            item["in_pol_np"] = in_m
            item["n_f_pol"] = n_f
            item["H_32"] = H1_np[loc_i]
            item["h_inliers"] = h_inliers
            item["h_ratio"] = h_ratio
            passing_f.append(item)
            pair_f_for_cal[item["pair"]] = {
                "F": F_pol_np[loc_i],
                "num_inliers": n_f,
                "h_ratio": h_ratio,
            }

    for w_start in range(0, len(cand_f), P_w3):
        grp = cand_f[w_start : w_start + P_w3]
        k_g = len(grp)
        p1_b3, p2_b3, vm_b3, ms_h_np = _pack_raw_chunk(grp, P_w3, B_u, ctx)
        F_init_np = np.stack([it["F_32_np"].astype(ctx.np_dtype, copy=False) for it in grp], axis=0)
        in_init_np = np.stack([it["in_f_np"] for it in grp], axis=0)
        seeds_h_np = np.array(
            [int(cfg.seed + it["seed_offset"] + 100003) for it in grp], dtype=np.int32
        )
        if k_g < P_w3:
            pad_n = P_w3 - k_g
            F_init_np = np.concatenate([F_init_np, np.repeat(F_init_np[-1:], pad_n, axis=0)], axis=0)
            in_init_np = np.concatenate([in_init_np, np.repeat(in_init_np[-1:], pad_n, axis=0)], axis=0)
            seeds_h_np = np.concatenate([seeds_h_np, np.repeat(seeds_h_np[-1:], pad_n)])

        F_init_j, in_init_j, ms_h_j, sd_h_j = ctx.put_sharded_tuple(
            ((F_init_np, ctx.dtype), (in_init_np, bool), (ms_h_np, jnp.int32), (seeds_h_np, jnp.int32))
        )
        F_pol_b, in_pol_b = _lo_polish_fundamental_batch_gpu(
            F_init_j, in_init_j, p1_b3, p2_b3, vm_b3, ctx.thresh_sq
        )
        H1_b, _in1_h_b, _c1_h_b, n_h1_b = _ransac_homography_sampled_batch_gpu(
            p1_b3.astype(jnp.float32), p2_b3.astype(jnp.float32), vm_b3, ms_h_j, sd_h_j, ctx.thresh_h_32, ctx.stage1_h
        )
        if prev_w25 is not None:
            _drain_w25_u(*prev_w25)
        prev_w25 = (grp, k_g, F_pol_b, in_pol_b, H1_b, n_h1_b)
    if prev_w25 is not None:
        _drain_w25_u(*prev_w25)

    return passing_f, pair_f_for_cal, P_w3


@pallax_jit
def _project_F_to_essential_batch_gpu(
    F_b: jnp.ndarray,
    K1_b: jnp.ndarray,
    K2_b: jnp.ndarray,
) -> jnp.ndarray:
    """Fused batched E = project_essential(K2^T F K1) avoiding eager vmap staging."""
    E_raw_b = jnp.einsum("nij,njk,nkl->nil", jnp.swapaxes(K2_b, -1, -2), F_b, K1_b)
    return jax.vmap(_project_essential_manifold)(E_raw_b)


def _verify_uncalibrated_bucket_wave3(
    passing_f: list,
    B_u: int,
    P_w3: int,
    cal_updated: dict,
    ctx: _BatchVerifyContext,
) -> dict:
    """Wave 3: Reuse precomputed self-calibrated rays, project E = K2^T F K1, run Sampson LM + GPU H refine."""
    if not passing_f:
        return {}
    cfg = ctx.cfg
    min_inliers = max(8, cfg.min_num_inliers)
    uncal_results = {}
    planar_pending = []
    use_precomp = bool(ctx.uv_by_img)
    prev_w3 = None

    def _drain_w3_u(grp_d, k_g_d, pol_b_d, E_init_b_d, K1_b_d, K2_b_d, uv1_b_d, uv2_b_d):
        R_all, t_all, E_all, F_all, mask_all, _n_e_in, n_ch_init_all, n_in_all, med_tri_all = pol_b_d
        base_dev = (
            R_all,
            t_all,
            E_all,
            F_all,
            mask_all,
            n_ch_init_all,
            n_in_all,
            med_tri_all,
            E_init_b_d,
        )
        if use_precomp:
            R_h, t_h, E_h, F_h, mask_h, n_ch_init_h, n_in_h, med_tri_h, E_init_h = jax.device_get(base_dev)
        else:
            (
                R_h, t_h, E_h, F_h, mask_h, n_ch_init_h, n_in_h, med_tri_h, E_init_h,
                K1_h, K2_h, uv1_h, uv2_h,
            ) = jax.device_get(base_dev + (K1_b_d, K2_b_d, uv1_b_d, uv2_b_d))
            K1_np_b = np.asarray(K1_h, dtype=np.float64)[:k_g_d]
            K2_np_b = np.asarray(K2_h, dtype=np.float64)[:k_g_d]
            uv1_np_all = np.asarray(uv1_h, dtype=np.float64)[:k_g_d]
            uv2_np_all = np.asarray(uv2_h, dtype=np.float64)[:k_g_d]
        R_np = np.asarray(R_h, dtype=np.float64)[:k_g_d]
        t_np = np.asarray(t_h, dtype=np.float64)[:k_g_d]
        E_np = np.asarray(E_h, dtype=np.float64)[:k_g_d]
        F_np = np.asarray(F_h, dtype=np.float64)[:k_g_d]
        mask_np_all = np.asarray(mask_h, dtype=bool)[:k_g_d]
        n_ch_init_np = np.asarray(n_ch_init_h, dtype=np.int32)[:k_g_d]
        n_in_np = np.asarray(n_in_h, dtype=np.int32)[:k_g_d]
        med_tri_np = np.asarray(med_tri_h, dtype=np.float64)[:k_g_d]
        E_init_np = np.asarray(E_init_h, dtype=np.float64)[:k_g_d]

        for loc_i, item in enumerate(grp_d):
            i, j = item["pair"]
            M = item["M"]
            if use_precomp:
                K1_i = np.asarray(ctx.K_by_cam[item["c1"]], dtype=np.float64)
                K2_i = np.asarray(ctx.K_by_cam[item["c2"]], dtype=np.float64)
                uv1_all_m = np.asarray(ctx.uv_by_img[i][item["matches"][:, 0]], dtype=np.float64)
                uv2_all_m = np.asarray(ctx.uv_by_img[j][item["matches"][:, 1]], dtype=np.float64)
            else:
                K1_i = K1_np_b[loc_i]
                K2_i = K2_np_b[loc_i]
                uv1_all_m = uv1_np_all[loc_i, :M]
                uv2_all_m = uv2_np_all[loc_i, :M]

            n_in = int(n_in_np[loc_i])
            n_ch_init = int(n_ch_init_np[loc_i])
            both_cal = (
                (ctx.cameras[item["c1"]].prior_focal_length or item["c1"] in cal_updated)
                and (ctx.cameras[item["c2"]].prior_focal_length or item["c2"] in cal_updated)
            )
            if n_in >= min_inliers and n_ch_init >= min_inliers:
                R_ref, t_ref, E_ref, F_ref = R_np[loc_i], t_np[loc_i], E_np[loc_i], F_np[loc_i]
                inlier_mask_np = mask_np_all[loc_i, :M]
                med_tri_deg = float(med_tri_np[loc_i])
            else:
                uv1_pad_fb = np.zeros((B_u, 2), dtype=ctx.np_dtype)
                uv2_pad_fb = np.zeros((B_u, 2), dtype=ctx.np_dtype)
                uv1_pad_fb[:M] = uv1_all_m
                uv2_pad_fb[:M] = uv2_all_m
                R_fb, t_fb, ch_fb, med_fb = decompose_essential_and_recover_pose(
                    jnp.asarray(E_init_np[loc_i], dtype=ctx.dtype),
                    jnp.asarray(uv1_pad_fb, dtype=ctx.dtype),
                    jnp.asarray(uv2_pad_fb, dtype=ctx.dtype),
                    jnp.asarray(item["in_pol_full_np"], dtype=bool),
                )
                ch_fb_np = np.asarray(ch_fb, dtype=bool)[:M]
                n_in = int(np.sum(ch_fb_np))
                if n_in < min_inliers:
                    continue
                R_ref = np.asarray(R_fb, dtype=np.float64)
                t_ref = np.asarray(t_fb, dtype=np.float64)
                E_ref = E_init_np[loc_i]
                F_ref = item["F_pol_np"]
                inlier_mask_np = ch_fb_np
                med_tri_deg = float(med_fb)

            h_inliers = item["h_inliers"]
            h_ratio = h_inliers / float(max(n_in, 1))
            if med_tri_deg < cfg.min_tri_angle_deg:
                config_type = "PANORAMIC" if h_ratio > 0.5 else "PLANAR_OR_PANORAMIC"
            elif h_ratio > cfg.max_homography_ratio:
                config_type = "PLANAR"
            else:
                config_type = "CALIBRATED" if both_cal else "UNCALIBRATED"

            H_out_np = np.asarray(item["H_32"], dtype=np.float64)
            R_out_np = np.asarray(R_ref, dtype=np.float64)
            t_out_np = np.asarray(t_ref, dtype=np.float64)
            E_out_np = np.asarray(E_ref, dtype=np.float64)
            F_out_np = np.asarray(F_ref, dtype=np.float64)

            if (
                config_type in ("PLANAR", "PANORAMIC", "PLANAR_OR_PANORAMIC")
                and int(np.count_nonzero(inlier_mask_np)) >= 8
            ):
                planar_pending.append((
                    item,
                    config_type,
                    both_cal,
                    H_out_np,
                    R_out_np,
                    t_out_np,
                    E_out_np,
                    F_out_np,
                    K1_i,
                    K2_i,
                    uv1_all_m,
                    uv2_all_m,
                    inlier_mask_np,
                    med_tri_deg,
                    h_inliers,
                ))
                continue

            uncal_results[(i, j)] = _build_final_two_view_geometry(
                config_type=config_type,
                matches=item["matches"],
                inlier_mask_np=inlier_mask_np,
                H_out_np=H_out_np,
                R_out_np=R_out_np,
                t_out_np=t_out_np,
                E_out_np=E_out_np,
                F_out_np=F_out_np,
                K1_np=K1_i,
                K2_np=K2_i,
                h_inliers=h_inliers,
                med_tri_deg=med_tri_deg,
                cfg=cfg,
                guided_types=("CALIBRATED", "UNCALIBRATED"),
                guided_inputs_fn=_make_ctx_guided_inputs(ctx, i, j, item["c1"], item["c2"], K1_i, K2_i),
                match_config=ctx.match_config,
            )

    def _run_wave3_group(items_sub: list, refine_5pt: bool) -> None:
        nonlocal prev_w3
        for w_start in range(0, len(items_sub), P_w3):
            grp = items_sub[w_start : w_start + P_w3]
            k_g = len(grp)
            F_np3 = np.stack([it["F_pol_np"].astype(ctx.np_dtype, copy=False) for it in grp], axis=0)
            in_np3 = np.stack([it["in_pol_full_np"] for it in grp], axis=0)
            if k_g < P_w3:
                pad_n = P_w3 - k_g
                F_np3 = np.concatenate([F_np3, np.repeat(F_np3[-1:], pad_n, axis=0)], axis=0)
                in_np3 = np.concatenate([in_np3, np.repeat(in_np3[-1:], pad_n, axis=0)], axis=0)

            if use_precomp:
                seeds_dummy = [0] * k_g
                K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b, vm_b3, _ms_u, _sd_u = _pack_prep_chunk(
                    grp, seeds_dummy, P_w3, B_u, ctx
                )
            else:
                p1_b3, p2_b3, vm_b3, _ms_unused = _pack_raw_chunk(grp, P_w3, B_u, ctx)
                u1_np = np.stack([ctx.cam_u_np_cache[it["c1"]] for it in grp], axis=0)
                u2_np = np.stack([ctx.cam_u_np_cache[it["c2"]] for it in grp], axis=0)
                if k_g < P_w3:
                    pad_n = P_w3 - k_g
                    u1_np = np.concatenate([u1_np, np.repeat(u1_np[-1:], pad_n, axis=0)], axis=0)
                    u2_np = np.concatenate([u2_np, np.repeat(u2_np[-1:], pad_n, axis=0)], axis=0)
                K1_b, K2_b, uv1_b, uv2_b, px1_b, px2_b = ctx.prep_batch_fn(
                    p1_b3, p2_b3, ctx.put_sharded(u1_np, ctx.dtype), ctx.put_sharded(u2_np, ctx.dtype)
                )
            F_b = ctx.put_sharded(F_np3, ctx.dtype)
            in_b = ctx.put_sharded(in_np3, bool)
            E_init_b = _project_F_to_essential_batch_gpu(F_b, K1_b, K2_b)

            if refine_5pt:
                # 5-DoF calibrated Essential re-estimation directly on F-filtered inliers for
                # near-planar pairs, eliminating the 2-DoF planar nullspace of unconstrained 7-pt F.
                in_pos_np = np.zeros((P_w3, B_u), dtype=np.int32)
                nf_np = np.full((P_w3,), 5, dtype=np.int32)
                sd5_np = np.zeros((P_w3,), dtype=np.int32)
                for loc_i, it in enumerate(grp):
                    pos_i = np.flatnonzero(it["in_pol_np"]).astype(np.int32)
                    n_p = int(pos_i.shape[0])
                    if n_p >= 5:
                        in_pos_np[loc_i, :n_p] = pos_i
                        nf_np[loc_i] = n_p
                    else:
                        n_all = min(int(it["M"]), B_u)
                        in_pos_np[loc_i, :n_all] = np.arange(n_all, dtype=np.int32)
                        nf_np[loc_i] = max(n_all, 5)
                    sd5_np[loc_i] = int(cfg.seed + it["seed_offset"] + 210011)
                if k_g < P_w3:
                    in_pos_np[k_g:] = in_pos_np[k_g - 1]
                    nf_np[k_g:] = nf_np[k_g - 1]
                    sd5_np[k_g:] = sd5_np[k_g - 1]
                raw5_b = sample_distinct_indices_batch_gpu(
                    ctx.put_sharded(nf_np, jnp.int32), 5, 64, ctx.put_sharded(sd5_np, jnp.int32)
                )
                in_pos_b = ctx.put_sharded(in_pos_np, jnp.int32)
                idx5_b = in_pos_b[jnp.arange(P_w3, dtype=jnp.int32)[:, None, None], raw5_b]
                E5_b, in5_b, _c5_b, _n5_b = _ransac_essential_5pt_batch_gpu(
                    uv1_b,
                    uv2_b,
                    px1_b.astype(jnp.float32),
                    px2_b.astype(jnp.float32),
                    vm_b3,
                    idx5_b,
                    K1_b.astype(jnp.float32),
                    K2_b.astype(jnp.float32),
                    ctx.thresh_e_32,
                )
                E_init_b, in_b = _select_better_essential_batch_gpu(
                    E_init_b,
                    in_b,
                    E5_b.astype(ctx.dtype),
                    in5_b,
                    px1_b,
                    px2_b,
                    vm_b3,
                    K1_b,
                    K2_b,
                    ctx.thresh_sq,
                )

            pol_b = _polish_and_verify_batch_gpu(
                E_init_b, in_b, uv1_b, uv2_b, px1_b, px2_b, vm_b3, K1_b, K2_b, ctx.thresh_sq, ctx.huber_j
            )
            if prev_w3 is not None:
                _drain_w3_u(*prev_w3)
            prev_w3 = (grp, k_g, pol_b, E_init_b, K1_b, K2_b, uv1_b, uv2_b)

    use_5pt_borderline = cfg.essential_solver != "8pt"
    passing_std = []
    passing_5pt = []
    for it in passing_f:
        both_cal_it = (
            (ctx.cameras[it["c1"]].prior_focal_length or it["c1"] in cal_updated)
            and (ctx.cameras[it["c2"]].prior_focal_length or it["c2"] in cal_updated)
        )
        if (
            use_5pt_borderline
            and both_cal_it
            and 0.55 <= float(it["h_ratio"]) <= float(cfg.max_homography_ratio)
            and int(it["n_f_pol"]) >= min_inliers
        ):
            passing_5pt.append(it)
        else:
            passing_std.append(it)

    if passing_std:
        _run_wave3_group(passing_std, refine_5pt=False)
    if passing_5pt:
        _run_wave3_group(passing_5pt, refine_5pt=True)
    if prev_w3 is not None:
        _drain_w3_u(*prev_w3)

    # Batch-refine all planar/panoramic homographies on GPU in ONE jax.vmap launch!
    if planar_pending:
        H_inits_pl = []
        px1_pl = []
        px2_pl = []
        for rec in planar_pending:
            _, _, _, H_out_np, _, _, _, _, K1_i, K2_i, uv1_m, uv2_m, _, _, _ = rec
            px1_m = np.column_stack([uv1_m[:, 0] * K1_i[0, 0] + K1_i[0, 2], uv1_m[:, 1] * K1_i[1, 1] + K1_i[1, 2]])
            px2_m = np.column_stack([uv2_m[:, 0] * K2_i[0, 0] + K2_i[0, 2], uv2_m[:, 1] * K2_i[1, 1] + K2_i[1, 2]])
            H_inits_pl.append(H_out_np)
            px1_pl.append(px1_m)
            px2_pl.append(px2_m)
        H_refined_list = batch_refine_homography_gpu(
            H_inits_pl, px1_pl, px2_pl, max_err_px=float(cfg.max_homography_error)
        )
        for rec, H_ref in zip(planar_pending, H_refined_list):
            (
                item,
                config_type,
                both_cal,
                H_out_np,
                R_out_np,
                t_out_np,
                E_out_np,
                F_out_np,
                K1_i,
                K2_i,
                uv1_all_m,
                uv2_all_m,
                inlier_mask_np,
                med_tri_deg,
                h_inliers,
            ) = rec
            i, j = item["pair"]
            uncal_results[(i, j)] = _build_final_two_view_geometry(
                config_type=config_type,
                matches=item["matches"],
                inlier_mask_np=inlier_mask_np,
                H_out_np=H_out_np,
                R_out_np=R_out_np,
                t_out_np=t_out_np,
                E_out_np=E_out_np,
                F_out_np=F_out_np,
                K1_np=K1_i,
                K2_np=K2_i,
                h_inliers=h_inliers,
                med_tri_deg=med_tri_deg,
                cfg=cfg,
                run_planar_refine=True,
                uv1_all_m=uv1_all_m,
                uv2_all_m=uv2_all_m,
                H_refined=H_ref,
                promoted_type="CALIBRATED" if both_cal else "UNCALIBRATED",
                guided_types=("CALIBRATED", "UNCALIBRATED"),
                guided_inputs_fn=_make_ctx_guided_inputs(ctx, i, j, item["c1"], item["c2"], K1_i, K2_i),
                match_config=ctx.match_config,
            )
    return uncal_results


def verify_image_pairs_batch(
    features: dict,
    raw_matches: dict,
    cameras: dict,
    image_metas: dict,
    config: TwoViewConfig | None = None,
    guided_matching: bool = False,
    match_config: Optional[MatchConfig] = None,
    sharding=None,
    detect_watermarks: bool = True,
) -> dict:
    """Unified-bucket batched GPU two-view geometric verification across all matched pairs.

    Pads all candidate pairs into uniform coarse point buckets and launches Wave 1
    (prep + Essential/Fundamental RANSAC) and Wave 3 (LO-RANSAC + Sampson LM + Homography RANSAC)
    as single ``jax.vmap`` GPU batches across all SMs (and across multiple GPUs when
    ``sharding`` is provided).
    """
    cfg = config or TwoViewConfig()
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    max_e_it = int(cfg.num_ransac_iters)
    stage1_e = min(512, max_e_it)
    num_h_iters = max(512, max_e_it // 2)
    stage1_h = min(128, num_h_iters)
    solver_mode = getattr(cfg, "essential_solver", "auto")

    cam_u_np_cache = {cid: cam.to_unified().astype(np_dtype) for cid, cam in cameras.items()}
    cam_u_cache = {cid: jnp.asarray(u, dtype=dtype) for cid, u in cam_u_np_cache.items()}

    cand_items = []
    for pair_idx, ((i, j), matches) in enumerate(sorted(raw_matches.items())):
        M = matches.shape[0]
        if M < max(8, cfg.min_num_inliers):
            continue
        cam1 = cameras[image_metas[i].camera_id]
        cam2 = cameras[image_metas[j].camera_id]
        pts1 = features[i].keypoints
        pts2 = features[j].keypoints
        if detect_watermarks and _verify_mod.detect_watermark(pts1[matches[:, 0], :2], pts2[matches[:, 1], :2], cam1, cam2):
            continue
        cand_items.append((pair_idx, i, j, matches, M, cam1.camera_id, cam2.camera_id))

    if not cand_items:
        return {}

    n_dev = len(sharding.mesh.devices.flat) if sharding is not None else 1
    all_bc = bool(all(int(round(float(u[FAMILY_SLOT]))) == 0 for u in cam_u_np_cache.values()))
    cal_items = [
        it for it in cand_items if cameras[it[5]].prior_focal_length and cameras[it[6]].prior_focal_length
    ]
    uncal_items = [
        it
        for it in cand_items
        if not (cameras[it[5]].prior_focal_length and cameras[it[6]].prior_focal_length)
    ]

    uv_by_img, px_u_by_img, uv32_by_img, px32_by_img, K_by_cam, K32_by_cam = (
        _precompute_calibrated_image_rays(
            cal_items, features, image_metas, cam_u_np_cache, all_bc, dtype, np_dtype
        )
    )
    ctx = _BatchVerifyContext(
        features=features,
        cameras=cameras,
        image_metas=image_metas,
        cfg=cfg,
        dtype=dtype,
        np_dtype=np_dtype,
        max_e_it=max_e_it,
        stage1_e=stage1_e,
        num_h_iters=num_h_iters,
        stage1_h=stage1_h,
        thresh_e_32=jnp.asarray(cfg.max_epipolar_error, dtype=jnp.float32),
        thresh_h_32=jnp.asarray(cfg.max_homography_error, dtype=jnp.float32),
        thresh_sq=jnp.asarray(cfg.max_epipolar_error ** 2, dtype=dtype),
        huber_j=jnp.asarray(0.5 * cfg.max_epipolar_error, dtype=dtype),
        solver_mode=solver_mode,
        sample_k=5 if solver_mode == "5pt" else 8,
        stage1_n=min(256, max_e_it) if solver_mode == "5pt" else stage1_e,
        u_dim=next(iter(cam_u_np_cache.values())).shape[0],
        prep_batch_fn=_prepare_two_view_points_bc_batch_gpu if all_bc else _prepare_two_view_points_batch_gpu,
        guided_matching=guided_matching,
        match_config=match_config,
        sharding=sharding,
        n_dev=n_dev,
        cam_u_np_cache=cam_u_np_cache,
        cam_u_cache=cam_u_cache,
        guided_px_cache={},
        uv_by_img=uv_by_img,
        px_u_by_img=px_u_by_img,
        uv32_by_img=uv32_by_img,
        px32_by_img=px32_by_img,
        K_by_cam=K_by_cam,
        K32_by_cam=K32_by_cam,
    )

    merged_out = {}
    for B_tier, tier_items in _partition_match_buckets(cal_items):
        merged_out.update(_verify_calibrated_bucket(tier_items, B_tier, ctx))

    if uncal_items:
        uncal_buckets = []
        all_pair_f_for_cal = {}
        for B_tier, tier_items in _partition_match_buckets(uncal_items):
            passing_f, pair_f_cal, P_w3 = _verify_uncalibrated_bucket_fundamental(tier_items, B_tier, ctx)
            if passing_f:
                uncal_buckets.append((passing_f, B_tier, P_w3))
                all_pair_f_for_cal.update(pair_f_cal)
        if uncal_buckets:
            # Self-calibrate across ALL uncalibrated view-graph edges jointly before Wave 3
            cal_updated = calibrate_focal_lengths_from_fundamental(
                ctx.cameras,
                ctx.image_metas,
                all_pair_f_for_cal,
                max_homography_ratio=float(cfg.max_homography_ratio),
            )
            for cid, cam in ctx.cameras.items():
                ctx.cam_u_np_cache[cid] = cam.to_unified().astype(ctx.np_dtype)
                ctx.cam_u_cache[cid] = jnp.asarray(ctx.cam_u_np_cache[cid], dtype=ctx.dtype)
            if cal_updated:
                ctx.guided_px_cache.clear()
            # Precompute ALL uncalibrated images' rays ONCE after self-calibration
            # so Wave 3 skips per-pair GPU unprojection and K/uv GPU->CPU downloads!
            u_uv, u_px, u_uv32, u_px32, u_K, u_K32 = _precompute_calibrated_image_rays(
                uncal_items,
                features,
                image_metas,
                ctx.cam_u_np_cache,
                all_bc,
                ctx.dtype,
                ctx.np_dtype,
            )
            ctx.uv_by_img.update(u_uv)
            ctx.px_u_by_img.update(u_px)
            ctx.uv32_by_img.update(u_uv32)
            ctx.px32_by_img.update(u_px32)
            ctx.K_by_cam.update(u_K)
            ctx.K32_by_cam.update(u_K32)
            for passing_f, B_tier, P_w3 in uncal_buckets:
                merged_out.update(
                    _verify_uncalibrated_bucket_wave3(passing_f, B_tier, P_w3, cal_updated, ctx)
                )
    return merged_out

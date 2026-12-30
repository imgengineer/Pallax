"""JAX-accelerated Sim(3) Umeyama estimation, batched GPU RANSAC, and model alignment."""

from __future__ import annotations

from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.data.exif import wgs84_to_enu
from pallax.geometry.se3 import qvec_to_rotmat_np, rotmat_to_qvec_np
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage
from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array
from pallax.types import Sim3Transform, x64_context


def umeyama_sim3_jax(
    src: jax.Array,
    dst: jax.Array,
    weights: jax.Array | None = None,
) -> Sim3Transform:
    """Differentiable closed-form Umeyama Sim(3) minimizing weighted ``||s R src_i + t - dst_i||^2``."""
    dtype = src.dtype
    n = src.shape[0]
    w = jnp.ones((n,), dtype=dtype) if weights is None else jnp.maximum(jnp.asarray(weights, dtype=dtype), 0.0)
    w_sum = jnp.sum(w)
    has_w = w_sum > 1e-12
    safe_w_sum = jnp.where(has_w, w_sum, jnp.asarray(1.0, dtype=dtype))

    mu_s = jnp.sum(src * w[:, None], axis=0) / safe_w_sum
    mu_d = jnp.sum(dst * w[:, None], axis=0) / safe_w_sum
    sc = src - mu_s
    dc = dst - mu_d
    var_s = jnp.sum(w * jnp.sum(sc * sc, axis=-1)) / safe_w_sum
    cov = ((dc * w[:, None]).T @ sc) / safe_w_sum

    eye3 = jnp.eye(3, dtype=dtype)
    cov_ok = has_w & jnp.isfinite(var_s) & (var_s > 1e-12) & jnp.all(jnp.isfinite(cov))
    U, D, Vt = jnp.linalg.svd(jnp.where(cov_ok, cov, eye3))
    det_sign = jnp.where(jnp.linalg.det(U) * jnp.linalg.det(Vt) < 0.0, jnp.asarray(-1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    s_diag = jnp.array([1.0, 1.0, det_sign], dtype=dtype)
    R_raw = (U * s_diag[None, :]) @ Vt
    safe_var = jnp.where(cov_ok, var_s, jnp.asarray(1.0, dtype=dtype))
    scale_raw = jnp.sum(D * s_diag) / safe_var

    ok = cov_ok & jnp.isfinite(scale_raw) & jnp.all(jnp.isfinite(R_raw))
    scale = jnp.where(ok, scale_raw, jnp.asarray(1.0, dtype=dtype))
    R = jnp.where(ok, R_raw, eye3)
    t = mu_d - scale * (R @ mu_s)
    return Sim3Transform(scale=scale, R=R, t=t)


_RANSAC_CHUNK = 64


@partial(jax.jit, static_argnames=("b_iters",))
def _sim3_ransac_jax(
    src_pad: jax.Array,
    dst_pad: jax.Array,
    valid_mask: jax.Array,
    nv_dyn: jax.Array,
    n_iters_dyn: jax.Array,
    thresh_sq: jax.Array,
    rng_key: jax.Array,
    *,
    b_iters: int,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Batched ``lax.scan`` + ``vmap`` 3-point Umeyama Sim(3) MSAC RANSAC + inlier refit."""
    dtype = src_pad.dtype
    valid_f = valid_mask.astype(dtype)

    # All-point baseline candidate (mirrors legacy behavior when outlier ratio is low)
    sim_all = umeyama_sim3_jax(src_pad, dst_pad, weights=valid_f)
    all_ok = (
        jnp.isfinite(sim_all.scale)
        & (sim_all.scale > 1e-6)
        & jnp.all(jnp.isfinite(sim_all.R))
        & jnp.all(jnp.isfinite(sim_all.t))
    )
    pred_all = sim_all.apply_points(src_pad)
    err_all = jnp.sum((pred_all - dst_pad) ** 2, axis=-1)
    cost_all = jnp.where(
        all_ok,
        jnp.sum(jnp.where(valid_mask, jnp.minimum(err_all, thresh_sq), jnp.asarray(0.0, dtype=dtype))),
        jnp.asarray(jnp.inf, dtype=dtype),
    )

    # Rejection-free exact uniform 3-without-replacement triplet sampling on device (nv >= 3)
    nv_safe = jnp.maximum(nv_dyn, jnp.int32(3))
    k0, k1, k2 = jax.random.split(rng_key, 3)
    i0 = jax.random.randint(k0, (b_iters,), 0, nv_safe, dtype=jnp.int32)
    r1 = jax.random.randint(k1, (b_iters,), 0, nv_safe - 1, dtype=jnp.int32)
    i1 = r1 + (r1 >= i0).astype(jnp.int32)
    lo = jnp.minimum(i0, i1)
    hi = jnp.maximum(i0, i1)
    r2 = jax.random.randint(k2, (b_iters,), 0, nv_safe - 2, dtype=jnp.int32)
    i2 = r2 + (r2 >= lo).astype(jnp.int32)
    i2 = i2 + (i2 >= hi).astype(jnp.int32)
    triplets = jnp.stack([i0, i1, i2], axis=-1)
    iter_valid = jnp.arange(b_iters, dtype=jnp.int32) < n_iters_dyn

    n_chunks = b_iters // _RANSAC_CHUNK
    trip_chunks = triplets.reshape(n_chunks, _RANSAC_CHUNK, 3)
    iv_chunks = iter_valid.reshape(n_chunks, _RANSAC_CHUNK)

    def _eval_one(trip: jax.Array, iv: jax.Array):
        sim = umeyama_sim3_jax(src_pad[trip], dst_pad[trip])
        ok = (
            iv
            & jnp.isfinite(sim.scale)
            & (sim.scale > 1e-6)
            & jnp.all(jnp.isfinite(sim.R))
            & jnp.all(jnp.isfinite(sim.t))
        )
        pred = sim.apply_points(src_pad)
        err_sq = jnp.sum((pred - dst_pad) ** 2, axis=-1)
        cost = jnp.where(
            ok,
            jnp.sum(jnp.where(valid_mask, jnp.minimum(err_sq, thresh_sq), jnp.asarray(0.0, dtype=dtype))),
            jnp.asarray(jnp.inf, dtype=dtype),
        )
        return cost, sim.scale, sim.R, sim.t

    def _scan_body(carry, chunk_inputs):
        best_cost, best_s, best_R, best_t = carry
        t_ch, iv_ch = chunk_inputs
        costs, scales, Rs, ts = jax.vmap(_eval_one)(t_ch, iv_ch)
        idx = jnp.argmin(costs)
        c_min = costs[idx]
        better = c_min < best_cost
        new_carry = (
            jnp.where(better, c_min, best_cost),
            jnp.where(better, scales[idx], best_s),
            jnp.where(better, Rs[idx], best_R),
            jnp.where(better, ts[idx], best_t),
        )
        return new_carry, None

    init_carry = (cost_all, sim_all.scale, sim_all.R, sim_all.t)
    (best_cost, best_s, best_R, best_t), _ = jax.lax.scan(_scan_body, init_carry, (trip_chunks, iv_chunks))

    best_sim = Sim3Transform(scale=best_s, R=best_R, t=best_t)
    best_ok = jnp.isfinite(best_cost)
    pred_best = best_sim.apply_points(src_pad)
    err_best = jnp.sum((pred_best - dst_pad) ** 2, axis=-1)
    inliers_best = valid_mask & best_ok & (err_best < thresh_sq)

    # Least-squares refit on consensus inliers if >= 3 inliers
    n_inl = jnp.sum(inliers_best.astype(jnp.int32))
    refit_sim = umeyama_sim3_jax(src_pad, dst_pad, weights=inliers_best.astype(dtype))
    refit_ok = (
        (n_inl >= 3)
        & jnp.isfinite(refit_sim.scale)
        & (refit_sim.scale > 1e-6)
        & jnp.all(jnp.isfinite(refit_sim.R))
        & jnp.all(jnp.isfinite(refit_sim.t))
    )
    pred_refit = refit_sim.apply_points(src_pad)
    inliers_refit = valid_mask & (jnp.sum((pred_refit - dst_pad) ** 2, axis=-1) < thresh_sq)

    out_s = jnp.where(refit_ok, refit_sim.scale, best_s)
    out_R = jnp.where(refit_ok, refit_sim.R, best_R)
    out_t = jnp.where(refit_ok, refit_sim.t, best_t)
    out_inl = jnp.where(refit_ok, inliers_refit, inliers_best)
    return out_s, out_R, out_t, out_inl


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) ``(scale, R, t)`` minimizing ``||s R src_i + t - dst_i||``."""
    src_in = np.asarray(src, dtype=np.float64)
    dst_in = np.asarray(dst, dtype=np.float64)
    if src_in.ndim != 2 or dst_in.ndim != 2 or src_in.shape != dst_in.shape or src_in.shape[1] != 3:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    valid = np.all(np.isfinite(src_in), axis=-1) & np.all(np.isfinite(dst_in), axis=-1)
    src = src_in[valid]
    dst = dst_in[valid]
    if src.shape[0] == 0:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    if src.shape[0] == 1:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float(np.mean(np.sum(sc * sc, axis=-1)))
    if not np.isfinite(var_s) or var_s < 1e-12:
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    cov = (dc.T @ sc) / float(src.shape[0])
    if not np.all(np.isfinite(cov)):
        return 1.0, np.eye(3, dtype=np.float64), mu_d - mu_s
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def estimate_sim3_ransac(
    src: np.ndarray,
    dst: np.ndarray,
    max_error: float = 0.5,
    num_iters: int = 1000,
    seed: int = 0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Robust 3-point Umeyama Sim(3) RANSAC + least-squares inlier refit (vectorized JAX kernel)."""
    src_in = np.asarray(src, dtype=np.float64)
    dst_in = np.asarray(dst, dtype=np.float64)
    N = src_in.shape[0]
    if N < 3:
        raise ValueError(f"Need >= 3 correspondences for Sim(3) alignment, got {N}")
    valid = np.all(np.isfinite(src_in), axis=-1) & np.all(np.isfinite(dst_in), axis=-1)
    valid_idx = np.nonzero(valid)[0]
    if valid_idx.shape[0] < 3:
        raise ValueError(
            f"Need >= 3 finite correspondences for Sim(3) alignment, got {valid_idx.shape[0]}"
        )
    src = src_in[valid_idx]
    dst = dst_in[valid_idx]
    Nv = src.shape[0]
    thresh_sq = float(max(max_error, 1e-12)) ** 2

    def _expand_mask(mask_v: np.ndarray) -> np.ndarray:
        out = np.zeros(N, dtype=bool)
        out[valid_idx] = mask_v
        return out

    if Nv == 3 or int(num_iters) <= 0:
        s, R, t = umeyama_sim3(src, dst)
        if not (np.isfinite(s) and s > 1e-6 and np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            return s, R, t, np.zeros(N, dtype=bool)
        pred = s * (src @ R.T) + t[None, :]
        inl_v = np.sum((pred - dst) ** 2, axis=-1) < thresh_sq
        return s, R, t, _expand_mask(inl_v)

    # Center coordinates before FP64 JAX RANSAC for numerical stability on UTM-scale worlds
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    src_c = src - mu_s[None, :]
    dst_c = dst - mu_d[None, :]

    b_pts = coarse_bucket_size(Nv, min_bucket=64, factor=4)
    n_it = int(num_iters)
    b_iters = max(_RANSAC_CHUNK, bucket_size(n_it, min_bucket=256))
    if b_iters % _RANSAC_CHUNK != 0:
        b_iters = ((b_iters + _RANSAC_CHUNK - 1) // _RANSAC_CHUNK) * _RANSAC_CHUNK

    src_pad = pad_array(src_c, b_pts, fill_value=0.0)
    dst_pad = pad_array(dst_c, b_pts, fill_value=0.0)
    mask_pad = np.zeros((b_pts,), dtype=bool)
    mask_pad[:Nv] = True

    with x64_context(True):
        src_j, dst_j, mask_j = jax.device_put((src_pad, dst_pad, mask_pad))
        rng_key = jax.random.key(int(seed))
        s_j, R_j, t_c_j, inl_j = _sim3_ransac_jax(
            src_j,
            dst_j,
            mask_j,
            jnp.int32(Nv),
            jnp.int32(n_it),
            jnp.float64(thresh_sq),
            rng_key,
            b_iters=b_iters,
        )
        s_h, R_h, t_c_h, inl_h = jax.device_get((s_j, R_j, t_c_j, inl_j))

    s_out = float(s_h)
    R_out = np.asarray(R_h, dtype=np.float64)
    t_c_out = np.asarray(t_c_h, dtype=np.float64)
    t_out = mu_d + t_c_out - s_out * (R_out @ mu_s)
    inl_v = np.asarray(inl_h, dtype=bool)[:Nv]
    return s_out, R_out, t_out, _expand_mask(inl_v)


def apply_sim3_to_reconstruction(
    rec: Reconstruction,
    scale: float,
    R_align: np.ndarray,
    t_align: np.ndarray,
) -> Reconstruction:
    """Apply world-frame Sim(3) ``X' = s R_align X + t_align`` to all poses and 3D points (batched)."""
    from pallax.geometry.camera import Camera

    R_al = np.asarray(R_align, dtype=np.float64)
    t_al = np.asarray(t_align, dtype=np.float64)
    s = float(scale)

    new_cams = {
        cid: Camera(
            cid,
            cam.model,
            cam.width,
            cam.height,
            cam.params.copy(),
            prior_focal_length=cam.prior_focal_length,
        )
        for cid, cam in rec.cameras.items()
    }

    new_imgs: Dict[int, RegisteredImage] = {}
    if rec.images:
        img_ids = list(rec.images.keys())
        imgs = [rec.images[i] for i in img_ids]
        qvecs = np.stack([im.qvec for im in imgs], axis=0)
        tvecs = np.stack([im.tvec for im in imgs], axis=0).astype(np.float64, copy=False)
        Rs_old = qvec_to_rotmat_np(qvecs)
        # X_cam' = s * X_cam => R' (s R_al X + t_al) + t' = s (R X + t)
        # => R' = R @ R_al^T, t' = s * t - R' @ t_al
        Rs_new = np.matmul(Rs_old, R_al.T)
        ts_new = s * tvecs - np.einsum("nij,j->ni", Rs_new, t_al)
        qvecs_new = rotmat_to_qvec_np(Rs_new)
        for k, (iid, im) in enumerate(zip(img_ids, imgs)):
            new_imgs[iid] = RegisteredImage(
                image_id=im.image_id,
                name=im.name,
                camera_id=im.camera_id,
                qvec=qvecs_new[k].copy(),
                tvec=ts_new[k].copy(),
                xys=im.xys.copy(),
                point3D_ids=im.point3D_ids.copy(),
            )

    new_pts: Dict[int, Point3D] = {}
    if rec.points3D:
        pt_ids = list(rec.points3D.keys())
        pts = [rec.points3D[p] for p in pt_ids]
        xyz_old = np.stack([p.xyz for p in pts], axis=0).astype(np.float64, copy=False)
        xyz_new = s * (xyz_old @ R_al.T) + t_al[None, :]
        for k, (pid, pt) in enumerate(zip(pt_ids, pts)):
            new_pts[pid] = Point3D(
                point3D_id=pt.point3D_id,
                xyz=xyz_new[k].copy(),
                rgb=pt.rgb.copy(),
                error=pt.error,
                image_ids=pt.image_ids.copy(),
                point2D_idxs=pt.point2D_idxs.copy(),
            )

    return Reconstruction(cameras=new_cams, images=new_imgs, points3D=new_pts)


def align_model_sim3_ransac(
    rec: Reconstruction,
    ref_positions_by_name: Dict[str, np.ndarray],
    is_gps_wgs84: bool = False,
    max_error: float = 1.0,
) -> Tuple[Reconstruction, Dict[str, float | int]]:
    """COLMAP ``model_aligner``: align camera centers to reference GPS/Cartesian positions."""
    by_name = {img.name: img for img in rec.images.values()}
    names = sorted(n for n in by_name if n in ref_positions_by_name)
    if len(names) < 3:
        raise ValueError(f"model_aligner requires >= 3 common images with priors, found {len(names)}")
    src = rec.camera_centers([by_name[n].image_id for n in names])
    dst = np.stack([np.asarray(ref_positions_by_name[n], dtype=np.float64) for n in names], axis=0)
    if is_gps_wgs84:
        dst = wgs84_to_enu(dst)

    s, R, t, inliers = estimate_sim3_ransac(src, dst, max_error=max_error)
    if int(np.sum(inliers)) < 3 or not (
        np.isfinite(s) and s > 1e-6 and np.all(np.isfinite(R)) and np.all(np.isfinite(t))
    ):
        raise ValueError(
            f"model_aligner failed to find a valid Sim(3) alignment "
            f"(inliers={int(np.sum(inliers))}, scale={s:.3g})"
        )
    aligned = apply_sim3_to_reconstruction(rec, s, R, t)
    pred = s * (src @ R.T) + t[None, :]
    errs = np.linalg.norm(pred - dst, axis=-1)
    stats = {
        "num_common": len(names),
        "num_inliers": int(np.sum(inliers)),
        "scale": float(s),
        "rmse_all": float(np.sqrt(np.mean(errs * errs))),
        "rmse_inliers": (
            float(np.sqrt(np.mean(errs[inliers] ** 2)))
            if np.any(inliers)
            else float(np.sqrt(np.mean(errs * errs)))
        ),
        "transform_3x4": np.hstack([s * R, t[:, None]]).tolist(),
    }
    return aligned, stats


def align_model_orientation(rec: Reconstruction) -> Reconstruction:
    """COLMAP ``model_orientation_aligner``: align scene gravity/up-axis and principal horizontal axes."""
    if not rec.images:
        return apply_sim3_to_reconstruction(rec, 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    # Estimate gravity (world down = +Y in COLMAP convention) from mean camera +Y down-axis
    qvecs = np.stack([img.qvec for img in rec.images.values()], axis=0)
    Rs = qvec_to_rotmat_np(qvecs)
    down_raw = Rs[:, 1, :]
    down_vecs = down_raw[np.all(np.isfinite(down_raw), axis=-1)]
    mean_down = (
        np.mean(down_vecs, axis=0)
        if down_vecs.shape[0] > 0
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    norm_d = float(np.linalg.norm(mean_down))
    if not np.isfinite(norm_d) or norm_d < 1e-6:
        mean_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        mean_down = mean_down / norm_d

    # Construct right-handed basis [x_axis, y_axis=mean_down, z_axis] using horizontal PCA of points/cameras
    if len(rec.points3D) >= 10:
        pts_raw, _ = rec.points3d_arrays()
    else:
        pts_raw = rec.camera_centers()
    pts = pts_raw[np.all(np.isfinite(pts_raw), axis=-1)]
    if pts.shape[0] == 0:
        return apply_sim3_to_reconstruction(rec, 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
    centroid = np.median(pts, axis=0)
    centered = pts - centroid
    # Normalize scale before covariance to avoid overflow on large-magnitude coordinates
    proj = centered - np.outer(centered @ mean_down, mean_down)
    proj_scale = float(np.max(np.abs(proj))) if proj.size > 0 else 0.0
    if proj_scale > 1e-12 and np.isfinite(proj_scale):
        proj_n = proj / proj_scale
        cov = proj_n.T @ proj_n
        _eigvals, eigvecs = np.linalg.eigh(cov)
        x_axis = eigvecs[:, -1]
    else:
        x_axis = np.zeros(3, dtype=np.float64)
    x_axis = x_axis - np.dot(x_axis, mean_down) * mean_down
    if not np.all(np.isfinite(x_axis)) or np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(mean_down, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.cross(mean_down, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, mean_down)
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(mean_down, z_axis)

    R_align = np.stack([x_axis, mean_down, z_axis], axis=0)  # rows map old world -> aligned [X, Y(down), Z]
    if np.linalg.det(R_align) < 0:
        R_align[2] *= -1.0
    t_align = -(R_align @ centroid)
    return apply_sim3_to_reconstruction(rec, 1.0, R_align, t_align)


def transform_reconstruction(
    rec: Reconstruction,
    transform_matrix: np.ndarray,
    is_inverse: bool = False,
) -> Reconstruction:
    """COLMAP ``model_transformer``: apply an explicit 3x4/4x4 Sim(3) or SE(3) matrix."""
    M = np.asarray(transform_matrix, dtype=np.float64)
    if M.shape not in ((3, 4), (4, 4)):
        raise ValueError(f"transform_matrix must be (3, 4) or (4, 4), got {M.shape}")
    if not bool(np.all(np.isfinite(M))):
        raise ValueError("Non-finite entries in transform_matrix in model_transformer.")
    det_raw = float(np.linalg.det(M[:3, :3]))
    if not np.isfinite(det_raw) or abs(det_raw) < 1e-15:
        raise ValueError("Singular transformation matrix in model_transformer.")
    if det_raw < 0.0:
        raise ValueError(
            f"Reflection transformation (det(A)={det_raw:.3g} < 0) is not a valid Sim(3) transform."
        )
    if is_inverse:
        M4 = np.eye(4, dtype=np.float64)
        M4[:3, :4] = M[:3, :4]
        try:
            M = np.linalg.inv(M4)[:3, :4]
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Singular transformation matrix in model_transformer: {exc}") from exc
    A = M[:3, :3]
    t = M[:3, 3]
    det_a = float(np.linalg.det(A))
    if not np.isfinite(det_a) or abs(det_a) < 1e-15 or det_a < 0.0:
        raise ValueError("Invalid or singular transformation matrix in model_transformer.")
    scale = float(det_a ** (1.0 / 3.0))
    U, _, Vt = np.linalg.svd(A / scale)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, 2] *= -1.0
        R = U @ Vt
    return apply_sim3_to_reconstruction(rec, scale, R, t)

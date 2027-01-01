"""Pure JAX-CUDA pinhole image undistortion supporting ALL 11 COLMAP camera models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.geometry.camera import (
    Camera,
    distort_normalized_unified,
    unproject_keypoints_chunked,
)
from pallax.config import DataLoaderConfig
from pallax.data.dataloader import UndistortImageSample, has_opencv, iter_undistort_images, list_image_paths
from pallax.io.colmap import Reconstruction, RegisteredImage, write_reconstruction
from pallax.kernels.compilation import pallax_jit


@dataclass
class UndistortedView:
    """Rectified pinhole view ready for PatchMatch MVS and Stereo Fusion."""

    image_id: int
    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    gray: np.ndarray  # (H, W) float32 in [0, 1]
    K: np.ndarray  # (3, 3) float32 pinhole intrinsics
    R: np.ndarray  # (3, 3) float32 world-to-camera rotation
    t: np.ndarray  # (3,) float32 world-to-camera translation
    width: int
    height: int


def _bilinear_sample_rgb_u8(
    rgb_in: jnp.ndarray,
    x_src: jnp.ndarray,
    y_src: jnp.ndarray,
    in_bounds: jnp.ndarray,
) -> jnp.ndarray:
    """Shared bilinear RGB sampler casting only the 4 gathered taps to float32 (uint8 H2D friendly)."""
    H_s, W_s, _ = rgb_in.shape
    xc = jnp.clip(jnp.where(jnp.isfinite(x_src), x_src, 0.0), 0.0, max(W_s - 1.0001, 0.0))
    yc = jnp.clip(jnp.where(jnp.isfinite(y_src), y_src, 0.0), 0.0, max(H_s - 1.0001, 0.0))
    x0 = jnp.minimum(jnp.floor(xc).astype(jnp.int32), max(W_s - 1, 0))
    y0 = jnp.minimum(jnp.floor(yc).astype(jnp.int32), max(H_s - 1, 0))
    x1 = jnp.minimum(x0 + 1, max(W_s - 1, 0))
    y1 = jnp.minimum(y0 + 1, max(H_s - 1, 0))
    wx = (xc - x0)[..., None]
    wy = (yc - y0)[..., None]

    # Cast only the 4 gathered taps so uint8 input stays compact in GPU HBM & PCIe (4x less H2D)
    v00 = rgb_in[y0, x0].astype(jnp.float32)
    v01 = rgb_in[y0, x1].astype(jnp.float32)
    v10 = rgb_in[y1, x0].astype(jnp.float32)
    v11 = rgb_in[y1, x1].astype(jnp.float32)
    out = (
        (1.0 - wy) * (1.0 - wx) * v00
        + (1.0 - wy) * wx * v01
        + wy * (1.0 - wx) * v10
        + wy * wx * v11
    )
    out = jnp.where(in_bounds[..., None], out, 0.0)
    return jnp.clip(jnp.round(out), 0.0, 255.0).astype(jnp.uint8)


@pallax_jit(static_argnames=("out_h", "out_w"))
def _undistort_rgb_gpu(
    rgb_in: jnp.ndarray,
    src_unified: jnp.ndarray,
    dst_K: jnp.ndarray,
    out_h: int,
    out_w: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Rectify an RGB image ``(H_src, W_src, 3)`` (uint8 or float32) onto a pinhole grid."""
    H_s, W_s, _ = rgb_in.shape
    ys = jnp.arange(out_h, dtype=jnp.float32) + 0.5
    xs = jnp.arange(out_w, dtype=jnp.float32) + 0.5
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")

    safe_fx = jnp.where(jnp.abs(dst_K[0, 0]) > 1e-9, dst_K[0, 0], 1.0)
    safe_fy = jnp.where(jnp.abs(dst_K[1, 1]) > 1e-9, dst_K[1, 1], 1.0)
    u = (xx - dst_K[0, 2]) / safe_fx
    v = (yy - dst_K[1, 2]) / safe_fy
    uv = jnp.stack([u, v], axis=-1)

    uv_d = distort_normalized_unified(uv, src_unified)
    x_src = src_unified[0] * uv_d[..., 0] + src_unified[2] - 0.5
    y_src = src_unified[1] * uv_d[..., 1] + src_unified[3] - 0.5

    # Mask barrel-distortion fold-back (radial sign inversion or local Jacobian det <= 0)
    r2_uv = u * u + v * v
    radial_ok = (r2_uv <= 1e-2) | ((uv_d[..., 0] * u + uv_d[..., 1] * v) > 0.0)
    if out_h >= 2 and out_w >= 2:
        dx_dx = jnp.concatenate([x_src[:, 1:] - x_src[:, :-1], x_src[:, -1:] - x_src[:, -2:-1]], axis=1)
        dy_dx = jnp.concatenate([y_src[:, 1:] - y_src[:, :-1], y_src[:, -1:] - y_src[:, -2:-1]], axis=1)
        dx_dy = jnp.concatenate([x_src[1:, :] - x_src[:-1, :], x_src[-1:, :] - x_src[-2:-1, :]], axis=0)
        dy_dy = jnp.concatenate([y_src[1:, :] - y_src[:-1, :], y_src[-1:, :] - y_src[-2:-1, :]], axis=0)
        det_j = dx_dx * dy_dy - dx_dy * dy_dx
        jac_ok = jnp.isfinite(det_j) & (det_j > 0.0)
    else:
        jac_ok = jnp.ones_like(radial_ok)

    in_bounds = (
        jnp.isfinite(x_src)
        & jnp.isfinite(y_src)
        & radial_ok
        & jac_ok
        & (x_src >= 0.0)
        & (x_src <= float(W_s - 1))
        & (y_src >= 0.0)
        & (y_src <= float(H_s - 1))
    )
    rgb_u8 = _bilinear_sample_rgb_u8(rgb_in, x_src, y_src, in_bounds)
    gray_f = (
        0.299 * rgb_u8[..., 0].astype(jnp.float32)
        + 0.587 * rgb_u8[..., 1].astype(jnp.float32)
        + 0.114 * rgb_u8[..., 2].astype(jnp.float32)
    ) / 255.0
    return rgb_u8, gray_f


@pallax_jit(static_argnames=("out_h", "out_w"))
def _undistort_rgb_batch_gpu(
    rgbs_in: jnp.ndarray,
    src_unifieds: jnp.ndarray,
    dst_Ks: jnp.ndarray,
    out_h: int,
    out_w: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Batched ``jax.vmap`` pinhole undistortion across ``(N, H, W, 3)`` (uint8 or float32) images."""
    return jax.vmap(
        lambda rgb, u, K: _undistort_rgb_gpu(rgb, u, K, out_h, out_w)
    )(rgbs_in, src_unifieds, dst_Ks)


def _scale_camera_unified(
    camera: Camera,
    src_h: int,
    src_w: int,
) -> Tuple[np.ndarray, int, int]:
    """Scale camera intrinsics from ``(camera.width, camera.height)`` to ``(src_w, src_h)``."""
    ref_w = int(camera.width) if camera.width > 0 else src_w
    ref_h = int(camera.height) if camera.height > 0 else src_h
    u_src = camera.to_unified().astype(np.float64)
    sx_in = src_w / float(ref_w)
    sy_in = src_h / float(ref_h)
    u_src[0] *= sx_in
    u_src[1] *= sy_in
    u_src[2] *= sx_in
    u_src[3] *= sy_in
    if not (np.isfinite(u_src[0]) and np.isfinite(u_src[1]) and u_src[0] > 0.0 and u_src[1] > 0.0):
        raise ValueError(f"Camera {camera.camera_id} has invalid non-positive/non-finite focal length")
    return u_src, ref_w, ref_h


def _build_dst_K(u_src: np.ndarray, src_w: int, src_h: int, out_w: int, out_h: int) -> np.ndarray:
    sx_out = out_w / float(src_w)
    sy_out = out_h / float(src_h)
    return np.array(
        [
            [u_src[0] * sx_out, 0.0, u_src[2] * sx_out],
            [0.0, u_src[1] * sy_out, u_src[3] * sy_out],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _undistort_chunk_cap(src_h: int, src_w: int) -> int:
    raw = max(1, min(16, (64 * 1024 * 1024) // max(1, src_h * src_w * 4)))
    p = 1
    while p * 2 <= raw:
        p *= 2
    return p


def undistort_views_batch(
    rgbs: List[np.ndarray] | jax.Array,
    cameras: List[Camera],
    Rs: List[np.ndarray],
    ts: List[np.ndarray],
    image_ids: List[int],
    names: List[str],
    max_image_size: int = 2400,
    sharding=None,
) -> Dict[int, UndistortedView]:
    """Batched ``jax.vmap`` (and optional SPMD-sharded) pinhole undistortion for same-shape views.

    Accepts either a list of host/device ``(H, W, 3)`` RGB arrays or a single device-resident
    4D ``jax.Array`` of shape ``(N, H, W, 3)`` (zero D2H round-trip), with 1-slot double-buffered
    readbacks and bucketed tail padding.
    """
    is_batched_jax = isinstance(rgbs, jax.Array)
    if is_batched_jax:
        if rgbs.ndim != 4 or int(rgbs.shape[0]) == 0:
            return {}
        N = int(rgbs.shape[0])
        first_shape = tuple(int(s) for s in rgbs.shape[1:])
        if first_shape[0] <= 0 or first_shape[1] <= 0 or first_shape[2] != 3:
            raise ValueError(f"Expected non-empty RGB image of shape (H, W, 3), got {first_shape}")
        all_jax = True
    else:
        if not rgbs:
            return {}
        N = len(rgbs)
        all_jax = all(isinstance(r, jax.Array) for r in rgbs)
        if all_jax:
            shapes = [tuple(int(s) for s in r.shape) for r in rgbs]
            first_shape = shapes[0]
            if len(first_shape) != 3 or first_shape[0] <= 0 or first_shape[1] <= 0 or first_shape[2] != 3:
                raise ValueError(f"Expected non-empty RGB image of shape (H, W, 3), got {first_shape}")
            if any(sh != first_shape for sh in shapes):
                return {
                    iid: undistort_view(iid, nm, np.asarray(rgb), cam, R, t, max_image_size=max_image_size)
                    for iid, nm, rgb, cam, R, t in zip(image_ids, names, rgbs, cameras, Rs, ts)
                }
        else:
            first_arr = np.asarray(rgbs[0])
            if first_arr.ndim != 3 or first_arr.shape[0] <= 0 or first_arr.shape[1] <= 0 or first_arr.shape[2] != 3:
                raise ValueError(f"Expected non-empty RGB image of shape (H, W, 3), got {first_arr.shape}")
            first_shape = first_arr.shape
            if any(np.asarray(r).shape != first_shape for r in rgbs):
                return {
                    iid: undistort_view(iid, nm, rgb, cam, R, t, max_image_size=max_image_size)
                    for iid, nm, rgb, cam, R, t in zip(image_ids, names, rgbs, cameras, Rs, ts)
                }

    src_h, src_w = int(first_shape[0]), int(first_shape[1])
    max_dim = max(src_h, src_w)
    if max_image_size > 0 and max_dim > max_image_size:
        scale = max_image_size / float(max_dim)
        out_w = max(32, int(round(src_w * scale)))
        out_h = max(32, int(round(src_h * scale)))
    else:
        out_w, out_h = src_w, src_h

    u_list, K_list = [], []
    for cam in cameras:
        u_src, _rw, _rh = _scale_camera_unified(cam, src_h, src_w)
        u_list.append(u_src.astype(np.float32))
        K_list.append(_build_dst_K(u_src, src_w, src_h, out_w, out_h))

    chunk_cap = _undistort_chunk_cap(src_h, src_w)
    if sharding is not None:
        n_dev = len(sharding.mesh.devices.flat)
        chunk_cap = max(n_dev, ((chunk_cap + n_dev - 1) // n_dev) * n_dev)
        target_b = chunk_cap if N > chunk_cap else ((N + n_dev - 1) // n_dev) * n_dev
    else:
        target_b = chunk_cap if N > chunk_cap else N

    if not all_jax:
        all_u8 = all(np.asarray(r).dtype == np.uint8 for r in rgbs)
        in_dtype = np.uint8 if all_u8 else np.float32

    views: Dict[int, UndistortedView] = {}
    prev_pending = None

    def _drain(start_c: int, k_sub_c: int, rgb_fut, gray_fut) -> None:
        rgb_bh, gray_bh = jax.device_get((rgb_fut, gray_fut))
        rgb_u8_np = np.asarray(rgb_bh, dtype=np.uint8)[:k_sub_c]
        gray_f_np = np.asarray(gray_bh, dtype=np.float32)[:k_sub_c]
        for loc in range(k_sub_c):
            idx = start_c + loc
            views[image_ids[idx]] = UndistortedView(
                image_id=image_ids[idx],
                name=names[idx],
                rgb=rgb_u8_np[loc],
                gray=gray_f_np[loc],
                K=K_list[idx],
                R=np.asarray(Rs[idx], dtype=np.float32),
                t=np.asarray(ts[idx], dtype=np.float32),
                width=out_w,
                height=out_h,
            )

    for start in range(0, N, chunk_cap):
        end = min(N, start + chunk_cap)
        k_sub = end - start
        u_arr = np.stack(u_list[start:end], axis=0)
        K_arr = np.stack(K_list[start:end], axis=0)
        pad_n = max(0, target_b - k_sub) if N > chunk_cap or sharding is not None else 0
        if pad_n > 0:
            u_arr = np.concatenate([u_arr, np.repeat(u_arr[-1:], pad_n, axis=0)], axis=0)
            K_arr = np.concatenate([K_arr, np.repeat(K_arr[-1:], pad_n, axis=0)], axis=0)

        if all_jax:
            rgb_j = rgbs[start:end] if is_batched_jax else jnp.stack(rgbs[start:end], axis=0)
            if rgb_j.dtype != jnp.uint8:
                rgb_j = rgb_j.astype(jnp.float32)
            if pad_n > 0:
                rgb_j = jnp.concatenate([rgb_j, jnp.repeat(rgb_j[-1:], pad_n, axis=0)], axis=0)
            if sharding is not None:
                rgb_j = jax.device_put(rgb_j, sharding)
                u_j, K_j = jax.device_put((u_arr, K_arr), sharding)
            else:
                u_j, K_j = jax.device_put((u_arr, K_arr))
        else:
            rgb_arr = np.stack([np.asarray(r, dtype=in_dtype) for r in rgbs[start:end]], axis=0)
            if pad_n > 0:
                rgb_arr = np.concatenate([rgb_arr, np.repeat(rgb_arr[-1:], pad_n, axis=0)], axis=0)
            if sharding is not None:
                rgb_j, u_j, K_j = jax.device_put((rgb_arr, u_arr, K_arr), sharding)
            else:
                rgb_j, u_j, K_j = jax.device_put((rgb_arr, u_arr, K_arr))

        rgb_u8_b, gray_f_b = _undistort_rgb_batch_gpu(rgb_j, u_j, K_j, out_h, out_w)
        if prev_pending is not None:
            _drain(*prev_pending)
        prev_pending = (start, k_sub, rgb_u8_b, gray_f_b)
    if prev_pending is not None:
        _drain(*prev_pending)
    return views


def _prepare_undistort_params(
    rgb: np.ndarray,
    camera: Camera,
    max_image_size: int = 2400,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute scaled unified source intrinsics, destination pinhole K, and output dimensions."""
    rgb_arr = np.asarray(rgb)
    if rgb_arr.ndim != 3 or rgb_arr.shape[0] <= 0 or rgb_arr.shape[1] <= 0 or rgb_arr.shape[2] != 3:
        raise ValueError(f"Expected non-empty RGB image of shape (H, W, 3), got {rgb_arr.shape}")
    src_h, src_w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    u_src, ref_w, ref_h = _scale_camera_unified(camera, src_h, src_w)
    max_dim = max(ref_h, ref_w)
    if max_image_size > 0 and max_dim > max_image_size:
        scale = max_image_size / float(max_dim)
        out_w = max(32, int(round(ref_w * scale)))
        out_h = max(32, int(round(ref_h * scale)))
    else:
        out_w, out_h = src_w, src_h

    K_dst = _build_dst_K(u_src, src_w, src_h, out_w, out_h)
    rgb_in = rgb_arr if rgb_arr.dtype == np.uint8 else np.asarray(rgb_arr, dtype=np.float32)
    return rgb_in, u_src.astype(np.float32), K_dst, out_w, out_h


def _lookup_aot_undistort(src_h: int, src_w: int, out_h: int, out_w: int, rgb_dtype: np.dtype):
    """Look up a matching AOT undistort kernel without forcing a 4x uint8->float32 host cast."""
    if src_h != out_h or src_w != out_w:
        return None, False
    from pallax.kernels.aot_cache import get_active_aot_kernel

    dtype_str = str(np.dtype(rgb_dtype))
    fn_typed = get_active_aot_kernel("undistort_rgb", (int(out_h), int(out_w), dtype_str))
    if fn_typed is not None:
        return fn_typed, False
    # Legacy float32 bundle fallback if only float32 was exported
    if dtype_str != "float32":
        fn_f32 = get_active_aot_kernel("undistort_rgb", (int(out_h), int(out_w), "float32"))
        if fn_f32 is not None:
            return fn_f32, True
    return None, False


def _enqueue_undistort_view(
    image_id: int,
    name: str,
    rgb: np.ndarray,
    camera: Camera,
    R: np.ndarray,
    t: np.ndarray,
    max_image_size: int = 2400,
):
    rgb_in, u_src_f32, K_dst, out_w, out_h = _prepare_undistort_params(rgb, camera, max_image_size)
    src_h, src_w = rgb_in.shape[:2]
    aot_undist, cast_f32 = _lookup_aot_undistort(src_h, src_w, out_h, out_w, rgb_in.dtype)
    if aot_undist is not None:
        rgb_arg = np.asarray(rgb_in, dtype=np.float32) if cast_f32 else rgb_in
        rgb_u8_j, gray_f_j = aot_undist(rgb_arg, u_src_f32, K_dst)
    else:
        rgb_u8_j, gray_f_j = _undistort_rgb_gpu(rgb_in, u_src_f32, K_dst, out_h, out_w)
    return (image_id, name, rgb_u8_j, gray_f_j, K_dst, R, t, out_w, out_h)


def undistort_view(
    image_id: int,
    name: str,
    rgb: np.ndarray,
    camera: Camera,
    R: np.ndarray,
    t: np.ndarray,
    max_image_size: int = 2400,
) -> UndistortedView:
    """Undistort and resize a single view (any of the 12 COLMAP camera models) on GPU."""
    iid, nm, rgb_u8_j, gray_f_j, K_dst, R_in, t_in, out_w, out_h = _enqueue_undistort_view(
        image_id, name, rgb, camera, R, t, max_image_size=max_image_size
    )
    rgb_h, gray_h = jax.device_get((rgb_u8_j, gray_f_j))
    return UndistortedView(
        image_id=iid,
        name=nm,
        rgb=np.asarray(rgb_h, dtype=np.uint8),
        gray=np.asarray(gray_h, dtype=np.float32),
        K=K_dst,
        R=np.asarray(R_in, dtype=np.float32),
        t=np.asarray(t_in, dtype=np.float32),
        width=out_w,
        height=out_h,
    )


def _output_image_path(root: Path, name: str) -> Path:
    dst = root / name
    if not dst.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Image path outside output directory: {name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    return dst


def undistort_reconstruction(
    rec: Reconstruction,
    image_dir: str | Path,
    max_image_size: int = 2400,
    output_dir: Optional[str | Path] = None,
    loader_config: Optional[DataLoaderConfig] = None,
    cached_rgbs: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[int, UndistortedView]:
    """Undistort all registered images on GPU using Grain + OpenCV parallel prefetch & double-buffering."""
    img_root = Path(image_dir)
    sorted_ids = sorted(rec.images.keys())
    cached_samples: List[UndistortImageSample] = []
    disk_items: List[Tuple[int, str, Path]] = []
    for iid in sorted_ids:
        name = rec.images[iid].name
        if cached_rgbs is not None and iid in cached_rgbs and cached_rgbs[iid] is not None:
            cached_samples.append(UndistortImageSample(image_id=iid, name=name, rgb=cached_rgbs[iid]))
        else:
            disk_items.append((iid, name, img_root / name))
    decode_max = int(round(max_image_size * 1.45)) if max_image_size > 0 else 0

    views: Dict[int, UndistortedView] = {}
    shape_buffers: Dict[Tuple[int, int, int, int, np.dtype], list] = {}
    flushed_keys: set[Tuple[int, int, int, int, np.dtype]] = set()
    pending_singles = []
    prev_batch_fut = None

    def _drain_batch_fut(sub_c: list, k_real_c: int, rgb_fut, gray_fut) -> None:
        rgb_bh, gray_bh = jax.device_get((rgb_fut, gray_fut))
        rgb_np = np.asarray(rgb_bh, dtype=np.uint8)[:k_real_c]
        gray_np = np.asarray(gray_bh, dtype=np.float32)[:k_real_c]
        for idx, (iid, nm, _ri, _u, K_dst, R_in, t_in, _cam, ow, oh) in enumerate(sub_c):
            views[iid] = UndistortedView(
                image_id=iid,
                name=nm,
                rgb=rgb_np[idx],
                gray=gray_np[idx],
                K=K_dst,
                R=np.asarray(R_in, dtype=np.float32),
                t=np.asarray(t_in, dtype=np.float32),
                width=ow,
                height=oh,
            )

    def _flush_batch_chunk(
        sub: list,
        out_h: int,
        out_w: int,
        chunk_n: int,
    ) -> None:
        nonlocal prev_batch_fut
        k_real = len(sub)
        if k_real == 0:
            return
        sub_copy = list(sub)
        rgb_b = np.stack([e[2] for e in sub_copy], axis=0)
        u_b = np.stack([e[3] for e in sub_copy], axis=0)
        K_b = np.stack([e[4] for e in sub_copy], axis=0)
        if k_real < chunk_n:
            pad_n = chunk_n - k_real
            rgb_b = np.concatenate([rgb_b, np.repeat(rgb_b[-1:], pad_n, axis=0)], axis=0)
            u_b = np.concatenate([u_b, np.repeat(u_b[-1:], pad_n, axis=0)], axis=0)
            K_b = np.concatenate([K_b, np.repeat(K_b[-1:], pad_n, axis=0)], axis=0)
        rgb_j, u_j, K_j = jax.device_put((rgb_b, u_b, K_b))
        rgb_u8_j, gray_f_j = _undistort_rgb_batch_gpu(rgb_j, u_j, K_j, out_h, out_w)
        # 1-slot double-buffering: drain previous chunk while current chunk executes on GPU
        if prev_batch_fut is not None:
            _drain_batch_fut(*prev_batch_fut)
        prev_batch_fut = (sub_copy, k_real, rgb_u8_j, gray_f_j)

    def _flush_singles() -> None:
        if not pending_singles:
            return
        single_hosts = jax.device_get([(ps[2], ps[3]) for ps in pending_singles])
        for (iid, nm, _rj, _gj, K_dst, R_in, t_in, out_w, out_h), (rgb_h, gray_h) in zip(
            pending_singles, single_hosts
        ):
            views[iid] = UndistortedView(
                image_id=iid,
                name=nm,
                rgb=np.asarray(rgb_h, dtype=np.uint8),
                gray=np.asarray(gray_h, dtype=np.float32),
                K=K_dst,
                R=np.asarray(R_in, dtype=np.float32),
                t=np.asarray(t_in, dtype=np.float32),
                width=out_w,
                height=out_h,
            )
        pending_singles.clear()

    def _chunk_cap(src_h: int, src_w: int) -> int:
        return _undistort_chunk_cap(src_h, src_w)

    def _iter_all_samples():
        yield from cached_samples
        if disk_items:
            yield from iter_undistort_images(disk_items, decode_max_size=decode_max, config=loader_config)

    for sample in _iter_all_samples():
        iid = sample.image_id
        reg = rec.images[iid]
        cam = rec.cameras[reg.camera_id]
        rgb_in, u_src_f32, K_dst, out_w, out_h = _prepare_undistort_params(
            sample.rgb, cam, max_image_size=max_image_size
        )
        src_h, src_w = rgb_in.shape[:2]
        aot_undist, _cast_f32 = _lookup_aot_undistort(src_h, src_w, out_h, out_w, rgb_in.dtype)
        if aot_undist is not None:
            pending_singles.append(
                _enqueue_undistort_view(
                    image_id=iid,
                    name=reg.name,
                    rgb=rgb_in,
                    camera=cam,
                    R=reg.R(),
                    t=reg.tvec,
                    max_image_size=max_image_size,
                )
            )
            if len(pending_singles) >= 8:
                _flush_singles()
            continue

        key = (src_h, src_w, out_h, out_w, rgb_in.dtype)
        buf = shape_buffers.setdefault(key, [])
        buf.append((iid, reg.name, rgb_in, u_src_f32, K_dst, reg.R(), reg.tvec, cam, out_w, out_h))
        cap = _chunk_cap(src_h, src_w)
        if len(buf) >= cap:
            _flush_batch_chunk(buf, out_h, out_w, cap)
            flushed_keys.add(key)
            buf.clear()

    # Flush remaining partial shape buffers: reuse already-compiled ``cap`` bucket when a full
    # chunk was already flushed for this shape (avoids compiling a second batch size for the tail).
    for key, buf in shape_buffers.items():
        if not buf:
            continue
        src_h, src_w, out_h, out_w, _dt = key
        cap = _chunk_cap(src_h, src_w)
        if key in flushed_keys:
            _flush_batch_chunk(buf, out_h, out_w, cap)
        elif len(buf) >= 2:
            chunk_n = min(cap, 1 << (len(buf) - 1).bit_length())
            _flush_batch_chunk(buf, out_h, out_w, chunk_n)
        else:
            iid, nm, rgb_in, _u, _K, R_in, t_in, cam, _ow, _oh = buf[0]
            pending_singles.append(
                _enqueue_undistort_view(
                    image_id=iid,
                    name=nm,
                    rgb=rgb_in,
                    camera=cam,
                    R=R_in,
                    t=t_in,
                    max_image_size=max_image_size,
                )
            )
            if len(pending_singles) >= 8:
                _flush_singles()
        buf.clear()
    if prev_batch_fut is not None:
        _drain_batch_fut(*prev_batch_fut)
        prev_batch_fut = None
    _flush_singles()

    if output_dir is not None:
        pinhole_rec = prepare_undistorted_export(rec, views)
        write_undistorted_workspace(pinhole_rec, views, output_dir)

    return views


def prepare_undistorted_export(
    rec: Reconstruction,
    views: Dict[int, UndistortedView],
) -> Reconstruction:
    """Build the undistorted PINHOLE ``Reconstruction`` in memory (single GPU keypoint pass, no disk I/O)."""
    pinhole_rec = Reconstruction(points3D=rec.points3D)
    sorted_views = sorted(views.items())

    # Batch keypoint unprojection in bounded chunks across all cameras (single GPU pass)
    cam_ids_ordered: List[int] = []
    cam_id_to_idx: Dict[int, int] = {}
    xys_parts: List[np.ndarray] = []
    cidx_parts: List[np.ndarray] = []
    view_slices: List[Tuple[int, int, int]] = []
    off = 0
    for iid, _v in sorted_views:
        orig_img = rec.images[iid]
        n_i = int(len(orig_img.xys))
        if n_i > 0:
            cid = orig_img.camera_id
            cidx = cam_id_to_idx.get(cid)
            if cidx is None:
                cidx = len(cam_ids_ordered)
                cam_id_to_idx[cid] = cidx
                cam_ids_ordered.append(cid)
            xys_parts.append(np.asarray(orig_img.xys, dtype=np.float64))
            cidx_parts.append(np.full((n_i,), cidx, dtype=np.int32))
            view_slices.append((iid, off, off + n_i))
            off += n_i

    rays_by_iid: Dict[int, np.ndarray] = {}
    if xys_parts:
        cam_u_arr = np.stack([rec.cameras[cid].to_unified() for cid in cam_ids_ordered], axis=0)
        rays_all = unproject_keypoints_chunked(
            np.concatenate(xys_parts, axis=0),
            np.concatenate(cidx_parts, axis=0),
            cam_u_arr,
            chunk_size=65536,
        )
        for iid, s0, s1 in view_slices:
            rays_by_iid[iid] = rays_all[s0:s1]

    for iid, v in sorted_views:
        pinhole_rec.cameras[iid] = Camera(
            iid,
            "PINHOLE",
            v.width,
            v.height,
            np.array([v.K[0, 0], v.K[1, 1], v.K[0, 2], v.K[1, 2]], dtype=np.float64),
        )
        orig_img = rec.images[iid]
        rays = rays_by_iid.get(iid)
        if rays is not None:
            xys = rays * v.K.diagonal()[:2] + v.K[:2, 2]
        else:
            xys = orig_img.xys
        pinhole_rec.images[iid] = RegisteredImage(
            image_id=iid,
            name=v.name,
            camera_id=iid,
            qvec=orig_img.qvec.copy(),
            tvec=orig_img.tvec.copy(),
            xys=xys,
            point3D_ids=orig_img.point3D_ids.copy(),
        )
    return pinhole_rec


def write_undistorted_workspace(
    pinhole_rec: Reconstruction,
    views: Dict[int, UndistortedView],
    output_dir: str | Path,
    *,
    max_workers: Optional[int] = None,
    reuse_points3d_dir: Optional[str | Path] = None,
) -> None:
    """Write undistorted images, COLMAP PINHOLE sparse model, and stereo configs (pure CPU/disk I/O)."""
    import shutil

    out_p = Path(output_dir)
    imgs_dir = out_p / "images"
    sparse_dir = out_p / "sparse"
    stereo_dir = out_p / "stereo"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    (stereo_dir / "depth_maps").mkdir(parents=True, exist_ok=True)
    (stereo_dir / "normal_maps").mkdir(parents=True, exist_ok=True)

    use_cv2_write = has_opencv()
    cv2_mod = None
    if use_cv2_write:
        import cv2 as cv2_mod  # type: ignore

    sorted_views = sorted(views.items())
    write_jobs = [(_output_image_path(imgs_dir, v.name), v.rgb) for _iid, v in sorted_views]
    png_params = [int(cv2_mod.IMWRITE_PNG_COMPRESSION), 1] if use_cv2_write else None

    def _write_one(job: Tuple[Path, np.ndarray]) -> None:
        dst_img, rgb_arr = job
        if use_cv2_write:
            bgr = cv2_mod.cvtColor(rgb_arr, cv2_mod.COLOR_RGB2BGR)
            ok = (
                cv2_mod.imwrite(str(dst_img), bgr, png_params)
                if dst_img.suffix.lower() == ".png"
                else cv2_mod.imwrite(str(dst_img), bgr)
            )
            if not ok:
                raise OSError(f"Failed to write undistorted image: {dst_img}")
        else:
            Image.fromarray(rgb_arr).save(dst_img)

    default_workers = max(1, min(8, os.cpu_count() or 4))
    n_workers = min(len(write_jobs), max(1, int(max_workers)) if max_workers is not None else default_workers)
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_write_one, write_jobs))
    else:
        for job in write_jobs:
            _write_one(job)

    pm_cfg_lines: List[str] = []
    fusion_lines: List[str] = []
    for _iid, v in sorted_views:
        pm_cfg_lines.extend([v.name, "__auto__, 20"])
        fusion_lines.append(v.name)

    reuse_p = Path(reuse_points3d_dir) if reuse_points3d_dir is not None else None
    src_pts_bin = reuse_p / "points3D.bin" if reuse_p is not None else None
    if src_pts_bin is not None and src_pts_bin.is_file():
        from pallax.io.colmap import write_cameras_binary, write_images_binary

        sparse_dir.mkdir(parents=True, exist_ok=True)
        write_cameras_binary(pinhole_rec.cameras, sparse_dir / "cameras.bin")
        write_images_binary(pinhole_rec.images, sparse_dir / "images.bin")
        shutil.copyfile(src_pts_bin, sparse_dir / "points3D.bin")
        src_pts_ply = reuse_p / "points3D.ply"
        if pinhole_rec.points3D and src_pts_ply.is_file():
            shutil.copyfile(src_pts_ply, sparse_dir / "points3D.ply")
        elif pinhole_rec.points3D:
            from pallax.io.colmap import write_ply

            xyz, rgb = pinhole_rec.points3d_arrays()
            write_ply(sparse_dir / "points3D.ply", xyz, rgb=rgb)
    else:
        write_reconstruction(pinhole_rec, sparse_dir, binary=True, text=False)
    (stereo_dir / "patch-match.cfg").write_text("\n".join(pm_cfg_lines) + "\n", encoding="utf-8")
    (stereo_dir / "fusion.cfg").write_text("\n".join(fusion_lines) + "\n", encoding="utf-8")


@pallax_jit(static_argnames=("out_h", "out_w"))
def _rectify_rgb_gpu(
    rgb_in: jnp.ndarray,
    src_unified: jnp.ndarray,
    dst_K: jnp.ndarray,
    R_src_from_rect: jnp.ndarray,
    out_h: int,
    out_w: int,
) -> jnp.ndarray:
    """Warp an RGB image (uint8 or float32) from ANY of the 12 COLMAP models onto a rotated rectified pinhole grid."""
    H_s, W_s, _ = rgb_in.shape
    ys = jnp.arange(out_h, dtype=jnp.float32) + 0.5
    xs = jnp.arange(out_w, dtype=jnp.float32) + 0.5
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")

    safe_fx = jnp.where(jnp.abs(dst_K[0, 0]) > 1e-9, dst_K[0, 0], 1.0)
    safe_fy = jnp.where(jnp.abs(dst_K[1, 1]) > 1e-9, dst_K[1, 1], 1.0)
    u_r = (xx - dst_K[0, 2]) / safe_fx
    v_r = (yy - dst_K[1, 2]) / safe_fy
    rays_r = jnp.stack([u_r, v_r, jnp.ones_like(u_r)], axis=-1)  # (H, W, 3)
    rays_s = jnp.einsum("ij,hwj->hwi", R_src_from_rect, rays_r)
    z_ok = rays_s[..., 2] > 1e-4
    safe_z = jnp.where(z_ok, rays_s[..., 2], 1.0)
    uv_s = rays_s[..., :2] / safe_z[..., None]

    uv_d = distort_normalized_unified(uv_s, src_unified)
    x_src = src_unified[0] * uv_d[..., 0] + src_unified[2] - 0.5
    y_src = src_unified[1] * uv_d[..., 1] + src_unified[3] - 0.5

    in_bounds = (
        z_ok
        & jnp.isfinite(x_src)
        & jnp.isfinite(y_src)
        & (x_src >= 0.0)
        & (x_src <= float(W_s - 1))
        & (y_src >= 0.0)
        & (y_src <= float(H_s - 1))
    )
    return _bilinear_sample_rgb_u8(rgb_in, x_src, y_src, in_bounds)


def rectify_stereo_pair_gpu(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    cam1: Camera,
    cam2: Camera,
    R1: np.ndarray,
    t1: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
    max_image_size: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """COLMAP ``image_rectifier``: GPU epipolar stereo rectification aligning scanlines ``y1 == y2``.

    Returns ``(rect_rgb1, rect_rgb2, K_rect, R_rect, Q_disp_to_depth)``.
    """
    C1 = -R1.T @ t1
    C2 = -R2.T @ t2
    baseline_vec = C2 - C1
    baseline = float(np.linalg.norm(baseline_vec))
    if baseline < 1e-8:
        raise ValueError("Cannot stereo-rectify a zero-baseline camera pair.")

    # Bouguet / Fusiello-Trucco-Verri horizontal epipolar frame (+X baseline, +Y down, +Z forward)
    e1 = baseline_vec / baseline
    z_mean = R1[2] + R2[2]
    z_norm = float(np.linalg.norm(z_mean))
    z_mean = (z_mean / z_norm) if z_norm > 1e-8 else R1[2]
    e2 = np.cross(z_mean, e1)
    e2_n = float(np.linalg.norm(e2))
    if e2_n < 1e-8:
        ref_axis = np.array([1.0, 0.0, 0.0]) if abs(float(e1[2])) > 0.9 else np.array([0.0, 0.0, 1.0])
        e2 = np.cross(ref_axis, e1)
        e2_n = float(np.linalg.norm(e2))
    e2 = e2 / max(e2_n, 1e-12)
    e3 = np.cross(e1, e2)
    e3 = e3 / max(float(np.linalg.norm(e3)), 1e-12)
    R_rect = np.stack([e1, e2, e3], axis=0)  # world -> rectified camera

    h1, w1 = rgb1.shape[:2]
    h2, w2 = rgb2.shape[:2]
    out_w, out_h = w1, h1
    if max_image_size > 0 and max(w1, h1) > max_image_size:
        sc = max_image_size / float(max(w1, h1))
        out_w = max(32, int(round(w1 * sc)))
        out_h = max(32, int(round(h1 * sc)))

    u1, _w1, _h1 = _scale_camera_unified(cam1, h1, w1)
    u2, _w2, _h2 = _scale_camera_unified(cam2, h2, w2)
    f_rect = 0.5 * (u1[0] * (out_w / float(w1)) + u2[0] * (out_w / float(w2)))
    K_rect = np.array(
        [[f_rect, 0.0, 0.5 * out_w], [0.0, f_rect, 0.5 * out_h], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    R1_from_rect = R1 @ R_rect.T
    R2_from_rect = R2 @ R_rect.T

    rgb1_in = np.asarray(rgb1, dtype=np.uint8) if np.asarray(rgb1).dtype == np.uint8 else np.asarray(rgb1, dtype=np.float32)
    rgb2_in = np.asarray(rgb2, dtype=np.uint8) if np.asarray(rgb2).dtype == np.uint8 else np.asarray(rgb2, dtype=np.float32)
    rgb1_j, rgb2_j, u1_j, u2_j, K_j, R1_j, R2_j = jax.device_put(
        (
            rgb1_in,
            rgb2_in,
            u1.astype(np.float32),
            u2.astype(np.float32),
            K_rect.astype(np.float32),
            R1_from_rect.astype(np.float32),
            R2_from_rect.astype(np.float32),
        )
    )
    rect1_j = _rectify_rgb_gpu(rgb1_j, u1_j, K_j, R1_j, out_h, out_w)
    rect2_j = _rectify_rgb_gpu(rgb2_j, u2_j, K_j, R2_j, out_h, out_w)
    rect1_h, rect2_h = jax.device_get((rect1_j, rect2_j))
    rect1 = np.asarray(rect1_h, dtype=np.uint8)
    rect2 = np.asarray(rect2_h, dtype=np.uint8)
    # Standard OpenCV/COLMAP disparity-to-3D reprojection matrix Q
    Q = np.array(
        [
            [1.0, 0.0, 0.0, -K_rect[0, 2]],
            [0.0, 1.0, 0.0, -K_rect[1, 2]],
            [0.0, 0.0, 0.0, f_rect],
            [0.0, 0.0, 1.0 / baseline, 0.0],
        ],
        dtype=np.float64,
    )
    return rect1, rect2, K_rect, R_rect, Q


def undistort_standalone_images(
    image_dir: str | Path,
    camera: Camera,
    output_dir: str | Path,
    max_image_size: int = 0,
    image_names: Optional[List[str]] = None,
) -> List[Path]:
    """COLMAP ``image_undistorter_standalone``: undistort raw images from a camera spec on GPU."""
    img_root = Path(image_dir)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    if image_names:
        files = [img_root / n for n in image_names if (img_root / n).exists()]
    else:
        files = list_image_paths(img_root)

    items = [
        (idx + 1, p.relative_to(img_root).as_posix(), p)
        for idx, p in enumerate(files)
    ]
    if not items:
        return []
    decode_max = int(round(max_image_size * 1.45)) if max_image_size > 0 else 0
    use_cv2_write = has_opencv()
    cv2_mod = None
    if use_cv2_write:
        import cv2 as cv2_mod  # type: ignore

    def _save_one(job: Tuple[Path, np.ndarray]) -> Path:
        dst, rgb_arr = job
        if use_cv2_write:
            if not cv2_mod.imwrite(str(dst), cv2_mod.cvtColor(rgb_arr, cv2_mod.COLOR_RGB2BGR)):
                raise OSError(f"Failed to write undistorted image: {dst}")
        else:
            Image.fromarray(rgb_arr).save(dst)
        return dst

    # Group same-shape images into batched _undistort_rgb_batch_gpu chunks with 1-slot overlap
    n_workers = min(len(items), max(1, min(8, os.cpu_count() or 4)))
    saved: List[Path] = []
    shape_buffers: Dict[Tuple[int, int, int, int, np.dtype], list] = {}
    prev_fut = None

    def _drain_and_write(
        names_c: List[str], k_real_c: int, rgb_fut, pool: Optional[ThreadPoolExecutor]
    ) -> None:
        rgb_bh = jax.device_get(rgb_fut)
        rgb_np = np.asarray(rgb_bh, dtype=np.uint8)[:k_real_c]
        write_jobs = [(_output_image_path(out_p, nm), rgb_np[idx]) for idx, nm in enumerate(names_c)]
        if pool is not None and len(write_jobs) > 1:
            saved.extend(pool.map(_save_one, write_jobs))
        else:
            saved.extend(_save_one(job) for job in write_jobs)

    def _enqueue_chunk(
        sub: list, out_h: int, out_w: int, chunk_n: int, pool: Optional[ThreadPoolExecutor]
    ) -> None:
        nonlocal prev_fut
        k_real = len(sub)
        if k_real == 0:
            return
        names_c = [e[0] for e in sub]
        rgb_b = np.stack([e[1] for e in sub], axis=0)
        u_b = np.stack([e[2] for e in sub], axis=0)
        K_b = np.stack([e[3] for e in sub], axis=0)
        if k_real < chunk_n:
            pad_n = chunk_n - k_real
            rgb_b = np.concatenate([rgb_b, np.repeat(rgb_b[-1:], pad_n, axis=0)], axis=0)
            u_b = np.concatenate([u_b, np.repeat(u_b[-1:], pad_n, axis=0)], axis=0)
            K_b = np.concatenate([K_b, np.repeat(K_b[-1:], pad_n, axis=0)], axis=0)
        rgb_j, u_j, K_j = jax.device_put((rgb_b, u_b, K_b))
        rgb_u8_j, _gray_j = _undistort_rgb_batch_gpu(rgb_j, u_j, K_j, out_h, out_w)
        if prev_fut is not None:
            _drain_and_write(*prev_fut, pool)
        prev_fut = (names_c, k_real, rgb_u8_j)

    pool_ctx = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        for sample in iter_undistort_images(items, decode_max_size=decode_max):
            rgb_in, u_src_f32, K_dst, out_w, out_h = _prepare_undistort_params(
                sample.rgb, camera, max_image_size=max_image_size
            )
            src_h, src_w = rgb_in.shape[:2]
            key = (src_h, src_w, out_h, out_w, rgb_in.dtype)
            buf = shape_buffers.setdefault(key, [])
            buf.append((sample.name, rgb_in, u_src_f32, K_dst))
            cap = _undistort_chunk_cap(src_h, src_w)
            if len(buf) >= cap:
                _enqueue_chunk(buf, out_h, out_w, cap, pool_ctx)
                buf.clear()

        for (src_h, src_w, out_h, out_w, _dt), buf in shape_buffers.items():
            if not buf:
                continue
            cap = _undistort_chunk_cap(src_h, src_w)
            chunk_n = min(cap, 1 << (len(buf) - 1).bit_length())
            _enqueue_chunk(buf, out_h, out_w, chunk_n, pool_ctx)
            buf.clear()
        if prev_fut is not None:
            _drain_and_write(*prev_fut, pool_ctx)
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)
    return saved

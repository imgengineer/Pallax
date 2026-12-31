"""JAX CUDA runtime configuration: persistent XLA compilation cache & fast batch utilities."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from pallax.geometry.camera import project_cam_points, project_cam_points_brown_conrady
from pallax.geometry.se3 import se3_transform
from pallax.kernels.compilation import pallax_jit

_CACHE_INITIALIZED = False


@lru_cache(maxsize=1)
def is_gpu_backend() -> bool:
    """Return True when the active primary JAX device is a GPU."""
    try:
        return jax.devices()[0].platform == "gpu"
    except Exception:
        return False


@lru_cache(maxsize=4)
def pinned_host_sharding(device: jax.Device | None = None):
    """Return a JAX ``pinned_host`` NamedSharding for DMA-accelerated H2D copies, or ``None``."""
    if not is_gpu_backend():
        return None
    try:
        dev = device if device is not None else jax.devices()[0]
        if dev.platform != "gpu":
            return None
        mesh = jax.sharding.Mesh(np.array([dev]), ("host",))
        return jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(), memory_kind="pinned_host"
        )
    except Exception:
        return None


def put_pinned_host(tree, device: jax.Device | None = None):
    """Stage NumPy array(s) in page-locked host memory on GPU (no-op fallback on CPU)."""
    sh = pinned_host_sharding(device)
    if sh is None:
        return tree
    try:
        return jax.device_put(tree, sh)
    except Exception:
        return tree


def configure_jax_runtime(
    enable_x64: bool = True,
    cache_dir: str | Path | None = None,
    aot_cache_dir: str | Path | None = None,
) -> Path:
    """Enable persistent XLA disk compilation cache (and optional ``.jaxaot`` AOT bundle).

    Safe to call multiple times; respects ``PALLAX_XLA_CACHE_DIR`` and
    ``PALLAX_AOT_CACHE_DIR`` env overrides.
    """
    global _CACHE_INITIALIZED
    if enable_x64 and not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)

    target = Path(
        cache_dir
        or os.environ.get("PALLAX_XLA_CACHE_DIR")
        or (Path.home() / ".cache" / "pallax_xla")
    )
    if not _CACHE_INITIALIZED:
        target.mkdir(parents=True, exist_ok=True)
        try:
            # Official JAX 501/compilation-cache.html recommended settings:
            # -1 disables size-restriction overrides, 0 caches all compiled functions,
            # "all" enables both autotune cache and xla_gpu_kernel_cache_file (PTX/SASS).
            jax.config.update("jax_compilation_cache_dir", str(target))
            jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
            jax.config.update("jax_persistent_cache_enable_xla_caches", "all")
        except Exception:
            try:
                jax.config.update("jax_compilation_cache_dir", str(target))
                jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
                jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
            except Exception:
                pass
        _CACHE_INITIALIZED = True

    aot_target = aot_cache_dir or os.environ.get("PALLAX_AOT_CACHE_DIR")
    if aot_target:
        try:
            from pallax.kernels.aot_cache import activate_aot_bundle

            activate_aot_bundle(aot_target)
        except Exception:
            pass
    return target


@pallax_jit
def _batch_project_obs_gpu(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_u: jnp.ndarray,
    pts3d: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single-kernel batched projection of M observations (returns ``proj (M,2), zs (M,)``)."""
    pts_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = project_cam_points(pts_cam, cam_u[obs_img])
    return proj, pts_cam[:, 2]


@pallax_jit
def _batch_project_obs_bc_gpu(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    cam_u: jnp.ndarray,
    pts3d: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fast Brown-Conrady-only (Family 0) GPU batched projection (zero fisheye/FOV branches)."""
    pts_cam = se3_transform(Rs[obs_img], ts[obs_img], pts3d[obs_pt])
    proj = project_cam_points_brown_conrady(pts_cam, cam_u[obs_img])
    return proj, pts_cam[:, 2]


def _project_observations_cpu_standard(
    Rs: np.ndarray,
    ts: np.ndarray,
    img_cam_u: np.ndarray,
    pts3d: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized NumPy projection for perspective/radial/OpenCV models (family_id == 0).

    Avoids PCIe transfer & GPU padding overhead for small observation batches (M <= 1024).
    """
    M = int(obs_img.shape[0])
    N_img = int(Rs.shape[0])
    if (
        M >= 512
        and 0 < N_img <= 128
        and int(obs_img[0]) >= 0
        and int(obs_img[-1]) < N_img
        and bool(np.all(obs_img[:-1] <= obs_img[1:]))
    ):
        pts_cam = np.empty((M, 3), dtype=np.float64)
        splits = np.searchsorted(obs_img, np.arange(N_img + 1, dtype=obs_img.dtype))
        for i in range(N_img):
            s0 = int(splits[i])
            s1 = int(splits[i + 1])
            if s1 > s0:
                np.matmul(pts3d[obs_pt[s0:s1]], Rs[i].T, out=pts_cam[s0:s1])
                pts_cam[s0:s1] += ts[i]
    else:
        R_m = Rs[obs_img]
        X_m = pts3d[obs_pt]
        pts_cam = np.einsum("mij,mj->mi", R_m, X_m)
        pts_cam += ts[obs_img]
    zs = pts_cam[:, 2]
    safe_z = np.where(np.abs(zs) > 1e-9, zs, 1e-9)
    x = np.clip(pts_cam[:, 0] / safe_z, -1e6, 1e6)
    y = np.clip(pts_cam[:, 1] / safe_z, -1e6, 1e6)

    # Check distortion sparsity on the tiny (N_img, 12) table to skip unused polynomial/tangential terms
    has_rational = bool(np.any(img_cam_u[:, 8:12] != 0.0))
    has_tangential = bool(np.any(img_cam_u[:, 6:8] != 0.0))
    has_k2 = bool(np.any(img_cam_u[:, 5] != 0.0))
    has_k1 = bool(np.any(img_cam_u[:, 4] != 0.0))

    if not (has_k1 or has_k2 or has_tangential or has_rational):
        if img_cam_u.shape[0] == 1 or bool(np.all(img_cam_u[:, :4] == img_cam_u[0:1, :4])):
            fx, fy, cx, cy = img_cam_u[0, :4]
        else:
            u4 = img_cam_u[obs_img, :4]
            fx, fy, cx, cy = u4[:, 0], u4[:, 1], u4[:, 2], u4[:, 3]
        xd, yd = x, y
    elif not (has_k2 or has_tangential or has_rational):
        r2 = x * x + y * y
        if img_cam_u.shape[0] == 1 or bool(np.all(img_cam_u[:, :5] == img_cam_u[0:1, :5])):
            fx, fy, cx, cy, k1 = img_cam_u[0, :5]
        else:
            u5 = img_cam_u[obs_img, :5]
            fx, fy, cx, cy, k1 = u5[:, 0], u5[:, 1], u5[:, 2], u5[:, 3], u5[:, 4]
        rad = 1.0 + k1 * r2
        xd = x * rad
        yd = y * rad
    elif not (has_tangential or has_rational):
        r2 = x * x + y * y
        if img_cam_u.shape[0] == 1 or bool(np.all(img_cam_u[:, :6] == img_cam_u[0:1, :6])):
            fx, fy, cx, cy, k1, k2 = img_cam_u[0, :6]
        else:
            u6 = img_cam_u[obs_img, :6]
            fx, fy, cx, cy, k1, k2 = u6[:, 0], u6[:, 1], u6[:, 2], u6[:, 3], u6[:, 4], u6[:, 5]
        rad = 1.0 + r2 * (k1 + k2 * r2)
        xd = x * rad
        yd = y * rad
    else:
        u = img_cam_u[obs_img, :12]
        fx, fy, cx, cy = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
        k1, k2, p1, p2 = u[:, 4], u[:, 5], u[:, 6], u[:, 7]
        r2 = x * x + y * y
        r4 = r2 * r2
        if has_rational:
            k3, k4, k5, k6 = u[:, 8], u[:, 9], u[:, 10], u[:, 11]
            r6 = r4 * r2
            num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
            rad = num / np.where(np.abs(den) > 1e-6, den, 1e-6)
        else:
            rad = 1.0 + k1 * r2 + k2 * r4
        xy = x * y
        xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy

    proj = np.empty((obs_img.shape[0], 2), dtype=np.float64)
    proj[:, 0] = fx * xd + cx
    proj[:, 1] = fy * yd + cy
    return proj, zs.astype(np.float64)


def batch_project_observations_jax(
    Rs: jnp.ndarray,
    ts: jnp.ndarray,
    img_cam_u: jnp.ndarray,
    pts3d: jnp.ndarray,
    obs_img: jnp.ndarray,
    obs_pt: jnp.ndarray,
    *,
    is_brown_conrady: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Project device-resident observations ``(Rs, ts, img_cam_u, pts3d, obs_img, obs_pt) -> (proj, zs)``."""
    proj_fn = _batch_project_obs_bc_gpu if is_brown_conrady else _batch_project_obs_gpu
    return proj_fn(Rs, ts, img_cam_u, pts3d, obs_img, obs_pt)


def batch_project_observations(
    Rs: np.ndarray,
    ts: np.ndarray,
    img_cam_u: np.ndarray,
    pts3d: np.ndarray,
    obs_img: np.ndarray,
    obs_pt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project arbitrary M observations (fast CPU NumPy for small batches, single GPU kernel for large)."""
    M = obs_img.shape[0]
    if M == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    is_bc_only = bool(np.all(np.abs(img_cam_u[:, -1]) < 0.5))
    # Standard perspective/radial/OpenCV models (family_id == 0): vectorized NumPy takes ~1-3ms
    # up to 64K obs, avoiding cold XLA compilation & PCIe roundtrips on small/medium scenes!
    if M <= 65536 and is_bc_only:
        return _project_observations_cpu_standard(Rs, ts, img_cam_u, pts3d, obs_img, obs_pt)

    # Pad to coarse coupled buckets so GPU projection compiles at most once
    from pallax.kernels.buckets import (
        bucket_size,
        coarse_bucket_size,
        pad_array,
        pad_camera_pose_tables,
    )

    np_dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    B_i = bucket_size(Rs.shape[0], min_bucket=16)
    B_p = coarse_bucket_size(pts3d.shape[0], min_bucket=4096, factor=4)
    B_m = coarse_bucket_size(M, min_bucket=16384, factor=4)

    Rs_p, ts_p, cu_p = pad_camera_pose_tables(Rs, ts, img_cam_u, B_i, np_dtype)
    pts_p = np.zeros((B_p, 3), dtype=np_dtype)
    pts_p[:, 2] = 1.0
    pts_p[: pts3d.shape[0]] = pts3d
    oi_p = pad_array(obs_img.astype(np.int32), B_m, fill_value=0)
    op_p = pad_array(obs_pt.astype(np.int32), B_m, fill_value=0)

    proj_fn = _batch_project_obs_bc_gpu if is_bc_only else _batch_project_obs_gpu
    proj, zs = jax.device_get(proj_fn(Rs_p, ts_p, cu_p, pts_p, oi_p, op_p))
    return np.asarray(proj, dtype=np.float64)[:M], np.asarray(zs, dtype=np.float64)[:M]


@lru_cache(maxsize=1)
def has_cudnn_sdpa() -> bool:
    """Return True if cuDNN fused FlashAttention is supported on the active GPU."""
    try:
        if not is_gpu_backend():
            return False
        with jax.ensure_compile_time_eval():
            def _probe(q, k, v):
                return jax.nn.dot_product_attention(q, k, v, implementation="cudnn")

            z = jnp.zeros((1, 16, 4, 32), dtype=jnp.float16)
            out = jax.jit(_probe)(z, z, z)
            _ = float(out[0, 0, 0, 0])
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def has_cudnn_sdpa_masked() -> bool:
    """Return True if cuDNN FlashAttention supports ``(B, 1, 1, S)`` boolean key-padding masks."""
    if not has_cudnn_sdpa():
        return False
    try:
        with jax.ensure_compile_time_eval():
            def _probe_masked(q, k, v, m):
                return jax.nn.dot_product_attention(q, k, v, mask=m, implementation="cudnn")

            z = jnp.zeros((2, 16, 4, 32), dtype=jnp.float16)
            m = jnp.ones((2, 1, 1, 16), dtype=jnp.bool_)
            out = jax.jit(_probe_masked)(z, z, z, m)
            _ = float(out[0, 0, 0, 0])
        return True
    except Exception:
        return False


def fused_dot_product_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    *,
    mask: jnp.ndarray | None = None,
    bias: jnp.ndarray | None = None,
    use_fp16: bool = False,
    compute_dtype: jnp.dtype | None = None,
) -> jnp.ndarray:
    """Fused SDPA on native ``(B, T, N, H)`` / ``(B, S, N, H)`` tensors (cuDNN FA or XLA).

    Eliminates manual ``(0, 2, 1, 3)`` pre/post transposes and materializing ``(B, N, T, S)``
    attention matrices when cuDNN FlashAttention is available (Ampere/Hopper/Blackwell).
    Always returns ``float32``; probes masked cuDNN support separately when ``mask`` is provided.
    """
    head_dim = int(q.shape[-1])
    if compute_dtype is not None:
        dt = jnp.dtype(compute_dtype)
    elif use_fp16:
        from pallax.nn.ops import resolve_tc_dtype

        dt = resolve_tc_dtype(True)
    else:
        dt = jnp.float32

    can_cudnn = (
        dt in (jnp.float16, jnp.bfloat16)
        and head_dim <= 128
        and head_dim % 8 == 0
        and (has_cudnn_sdpa() if mask is None else has_cudnn_sdpa_masked())
    )
    impl = "cudnn" if can_cudnn else "xla"
    b_arg = bias.astype(dt) if bias is not None else None
    if dt == jnp.float32:
        with jax.default_matmul_precision("highest"):
            out = jax.nn.dot_product_attention(
                q.astype(dt),
                k.astype(dt),
                v.astype(dt),
                bias=b_arg,
                mask=mask,
                implementation=impl,
            )
    else:
        out = jax.nn.dot_product_attention(
            q.astype(dt),
            k.astype(dt),
            v.astype(dt),
            bias=b_arg,
            mask=mask,
            implementation=impl,
        )
    return out.astype(jnp.float32)

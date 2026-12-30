"""Shared internal JAX primitives for ``pallax.dense`` (bilinear sampling & spatial hashing)."""

from __future__ import annotations

from typing import Optional, Tuple

import jax
import jax.numpy as jnp


def _bilinear_coords_and_weights(
    H: int,
    W: int,
    x: jnp.ndarray,
    y: jnp.ndarray,
    valid_h: Optional[jnp.ndarray] = None,
    valid_w: Optional[jnp.ndarray] = None,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Compute sanitized bilinear corner indices ``(x0, y0, x1, y1)``, weights ``(wx, wy)``, and ``in_bounds``."""
    max_wi = max(W - 1, 0)
    max_hi = max(H - 1, 0)
    x_fin = jnp.isfinite(x)
    y_fin = jnp.isfinite(y)
    x_safe = jnp.where(x_fin, x, jnp.float32(0.0))
    y_safe = jnp.where(y_fin, y, jnp.float32(0.0))
    if valid_h is not None and valid_w is not None:
        vh = jnp.maximum(jnp.asarray(valid_h, dtype=jnp.float32), jnp.float32(1.0))
        vw = jnp.maximum(jnp.asarray(valid_w, dtype=jnp.float32), jnp.float32(1.0))
        max_x = jnp.minimum(vw - jnp.float32(1.0), jnp.float32(max_wi))
        max_y = jnp.minimum(vh - jnp.float32(1.0), jnp.float32(max_hi))
        in_bounds = (
            x_fin
            & y_fin
            & (x_safe >= jnp.float32(0.0))
            & (x_safe <= max_x)
            & (y_safe >= jnp.float32(0.0))
            & (y_safe <= max_y)
        )
        xc = jnp.clip(x_safe, jnp.float32(0.0), max_x)
        yc = jnp.clip(y_safe, jnp.float32(0.0), max_y)
        max_xi = jnp.minimum(jnp.floor(max_x).astype(jnp.int32), jnp.int32(max_wi))
        max_yi = jnp.minimum(jnp.floor(max_y).astype(jnp.int32), jnp.int32(max_hi))
    else:
        max_x_f = jnp.float32(max_wi)
        max_y_f = jnp.float32(max_hi)
        in_bounds = (
            x_fin
            & y_fin
            & (x_safe >= jnp.float32(0.0))
            & (x_safe <= max_x_f)
            & (y_safe >= jnp.float32(0.0))
            & (y_safe <= max_y_f)
        )
        xc = jnp.clip(x_safe, jnp.float32(0.0), max_x_f)
        yc = jnp.clip(y_safe, jnp.float32(0.0), max_y_f)
        max_xi = jnp.int32(max_wi)
        max_yi = jnp.int32(max_hi)
    x0 = jnp.clip(jnp.floor(xc).astype(jnp.int32), jnp.int32(0), max_xi)
    y0 = jnp.clip(jnp.floor(yc).astype(jnp.int32), jnp.int32(0), max_yi)
    x1 = jnp.minimum(x0 + jnp.int32(1), max_xi)
    y1 = jnp.minimum(y0 + jnp.int32(1), max_yi)
    wx = (xc - x0.astype(jnp.float32)).astype(jnp.float32)
    wy = (yc - y0.astype(jnp.float32)).astype(jnp.float32)
    return x0, y0, x1, y1, wx, wy, in_bounds


def _sort_and_group_quantized_coords(
    coords_q: jnp.ndarray,
    valid_mask: jnp.ndarray,
    *,
    use_60bit_key: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Radix-sort quantized 3D integer coords and return ``(order, seg_ids, is_first, n_unique)``.

    Uses a single-key 60-bit CUB radix sort when ``use_60bit_key=True`` (x64 mode with
    coordinates clipped to ``[0, 2^20 - 1]``) and falls back cleanly to a 3-key ``int32``
    ``jax.lax.sort`` when ``jax_enable_x64`` is disabled so GPU kernels never stall to CPU.
    """
    B = int(coords_q.shape[0])
    if B == 0:
        z_i = jnp.zeros((0,), dtype=jnp.int32)
        z_b = jnp.zeros((0,), dtype=bool)
        return z_i, z_i, z_b, jnp.int32(0)

    if use_60bit_key:
        sentinel = jnp.int64((1 << 62) - 1)
        q64 = coords_q.astype(jnp.int64)
        keys = jnp.where(
            valid_mask,
            (q64[:, 0] << 40) | (q64[:, 1] << 20) | q64[:, 2],
            sentinel,
        )
        order = jnp.argsort(keys).astype(jnp.int32)
        s_keys = keys[order]
        is_new = jnp.concatenate(
            [jnp.ones((1,), dtype=jnp.int32), (s_keys[1:] != s_keys[:-1]).astype(jnp.int32)]
        )
        seg_ids = jnp.cumsum(is_new, dtype=jnp.int32) - jnp.int32(1)
        is_first = (is_new == jnp.int32(1)) & (s_keys < sentinel)
        n_unique = jnp.sum(is_first, dtype=jnp.int32)
        return order, seg_ids, is_first, n_unique

    sentinel_i32 = jnp.int32(jnp.iinfo(jnp.int32).max)
    max_valid_i32 = sentinel_i32 - jnp.int32(1)
    q32 = coords_q.astype(jnp.int32)
    k0 = jnp.where(valid_mask, jnp.minimum(q32[:, 0], max_valid_i32), sentinel_i32)
    k1 = jnp.where(valid_mask, jnp.minimum(q32[:, 1], max_valid_i32), sentinel_i32)
    k2 = jnp.where(valid_mask, jnp.minimum(q32[:, 2], max_valid_i32), sentinel_i32)
    idx0 = jnp.arange(B, dtype=jnp.int32)
    s0, s1, s2, order = jax.lax.sort((k0, k1, k2, idx0), num_keys=3)
    same = (s0[1:] == s0[:-1]) & (s1[1:] == s1[:-1]) & (s2[1:] == s2[:-1])
    is_new = jnp.concatenate([jnp.ones((1,), dtype=jnp.int32), (~same).astype(jnp.int32)])
    seg_ids = jnp.cumsum(is_new, dtype=jnp.int32) - jnp.int32(1)
    is_first = (is_new == jnp.int32(1)) & (s0 < sentinel_i32)
    n_unique = jnp.sum(is_first, dtype=jnp.int32)
    return order, seg_ids, is_first, n_unique

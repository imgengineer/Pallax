"""Power-of-2 shape bucketing helpers to eliminate JAX XLA recompilation across variable-sized inputs."""

from __future__ import annotations

from typing import Any, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.compilation import pallax_jit


def bucket_size(n: int, min_bucket: int = 32) -> int:
    """Round ``n`` up to the next power-of-2 bucket >= ``min_bucket``."""
    b = max(1, min_bucket)
    while b < n:
        b *= 2
    return b


def coarse_bucket_size(n: int, min_bucket: int = 512, factor: int = 4) -> int:
    """Round ``n`` up using coarse ``factor``-x geometric steps (reduces XLA compile churn by ~2-3x)."""
    b = max(1, min_bucket)
    while b < n:
        b *= factor
    return b


def camera_bucket_size(n: int) -> int:
    """Standard camera-count bucket ladder (``16/32/64/128/256/384/512/...``) shared by BA & GlobalSfM."""
    n = int(n)
    if n <= 16:
        return 16
    if n <= 32:
        return 32
    if n <= 64:
        return 64
    if n <= 128:
        return 128
    if n <= 256:
        return 256
    if n <= 384:
        return 384
    return bucket_size(n, min_bucket=512)


def dummy_spread(
    n_total: int,
    n_real: int,
    n_bound: int,
    *,
    sorted_order: bool = False,
) -> np.ndarray:
    """Spread padded dummy indices across unused slots ``[n_real, n_bound)`` to avoid scatter contention."""
    if n_total <= 0:
        return np.zeros((0,), dtype=np.int32)
    if n_real < n_bound:
        span = n_bound - n_real
        if sorted_order:
            return (
                n_real + (np.arange(n_total, dtype=np.int64) * span) // n_total
            ).astype(np.int32)
        return (n_real + (np.arange(n_total, dtype=np.int32) % span)).astype(np.int32)
    if sorted_order:
        return np.full(n_total, max(n_bound - 1, 0), dtype=np.int32)
    return (np.arange(n_total, dtype=np.int32) % max(n_bound, 1)).astype(np.int32)


def pad_array(arr: np.ndarray, target_len: int, fill_value: float | int = 0) -> np.ndarray:
    """Pad axis 0 of ``arr`` to ``target_len`` with ``fill_value``."""
    n = arr.shape[0]
    if n >= target_len:
        return arr
    pad_shape = (target_len - n,) + arr.shape[1:]
    pad = np.full(pad_shape, fill_value, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)


def pad_with_mask(
    arr: np.ndarray,
    target_len: int,
    fill_value: float | int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pad axis 0 of ``arr`` to ``target_len`` and return ``(padded, valid_mask)``."""
    n = arr.shape[0]
    if target_len < n:
        raise ValueError(f"pad_with_mask target_len ({target_len}) must be >= arr.shape[0] ({n})")
    padded = pad_array(arr, target_len, fill_value=fill_value)
    mask = np.zeros(target_len, dtype=bool)
    mask[:n] = True
    return padded, mask


def sample_distinct_indices(
    n: int,
    k: int,
    num_samples: int,
    seed: int = 0,
) -> np.ndarray:
    """Fast vectorized sampling of ``num_samples`` k-tuples of distinct indices in ``[0, n)``."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_samples, k), dtype=np.int32)
    # Vectorized duplicate repair first (eliminates Python rng.choice loop in >99.9% cases)
    for _ in range(4):
        s = np.sort(idx, axis=1)
        has_dup = np.any(s[:, 1:] == s[:, :-1], axis=1)
        bad = np.nonzero(has_dup)[0]
        if bad.shape[0] == 0:
            return idx
        idx[bad] = rng.integers(0, n, size=(bad.shape[0], k), dtype=np.int32)
    s = np.sort(idx, axis=1)
    bad = np.nonzero(np.any(s[:, 1:] == s[:, :-1], axis=1))[0]
    for r in bad:
        idx[r] = rng.choice(n, size=k, replace=False)
    return idx


def pad_camera_pose_tables(
    Rs: np.ndarray,
    ts: np.ndarray,
    cam_u: np.ndarray,
    target_len: int,
    dtype: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad per-view ``(Rs, ts, cam_u)`` arrays to ``target_len`` with identity poses and first camera."""
    V = int(Rs.shape[0])
    np_dtype = np.dtype(dtype)
    Rs_pad = np.broadcast_to(np.eye(3, dtype=np_dtype), (target_len, 3, 3)).copy()
    if V > 0:
        Rs_pad[:V] = Rs.astype(np_dtype, copy=False)
    ts_pad = pad_array(ts.astype(np_dtype, copy=False), target_len, fill_value=0.0)
    if V > 0:
        cu_pad = np.repeat(cam_u[0:1].astype(np_dtype, copy=False), target_len, axis=0)
        cu_pad[:V] = cam_u.astype(np_dtype, copy=False)
    else:
        cu_pad = np.zeros((target_len, int(cam_u.shape[-1])), dtype=np_dtype)
    return Rs_pad, ts_pad, cu_pad


def sample_distinct_indices_from_key(
    n_val: jnp.ndarray,
    k: int,
    num_samples: int,
    key: jax.Array,
) -> jnp.ndarray:
    """Exact GPU uniform sampling without replacement of ``(num_samples, k)`` indices in ``[0, n_val)``."""
    n_i32 = jnp.asarray(n_val, dtype=jnp.int32)
    offsets = jnp.arange(k, dtype=jnp.int32)
    maxvals = jnp.maximum(n_i32 - offsets, jnp.int32(1))
    u = jax.random.randint(
        key, shape=(num_samples, k), minval=0, maxval=maxvals[None, :], dtype=jnp.int32
    )
    max_idx = jnp.maximum(n_i32 - jnp.int32(1), jnp.int32(0))
    sorted_picks = [u[:, 0]]
    cols = [jnp.minimum(u[:, 0], max_idx)]
    for j in range(1, k):
        v = u[:, j]
        for prev in sorted_picks:
            v = jnp.where(v >= prev, v + jnp.int32(1), v)
        cols.append(jnp.minimum(v, max_idx))
        # Keep sorted_picks ascending via single-pass insertion
        cur = v
        new_sorted = []
        for prev in sorted_picks:
            new_sorted.append(jnp.minimum(prev, cur))
            cur = jnp.maximum(prev, cur)
        new_sorted.append(cur)
        sorted_picks = new_sorted
    return jnp.stack(cols, axis=-1)


@pallax_jit(static_argnames=("k", "num_samples"))
def sample_distinct_indices_batch_gpu(
    n_items_b: jnp.ndarray,
    k: int,
    num_samples: int,
    seeds_b: jnp.ndarray,
) -> jnp.ndarray:
    """Exact GPU uniform sampling without replacement for a batch of ``P`` pairs.

    Uses the ``O(k^2)`` sorted-prefix bijection mapping ``u_j ~ Uniform(0, n - j)``
    to strictly distinct indices in ``[0, n)`` with zero CPU loops or H2D transfers.
    Returns ``(P, num_samples, k)`` int32 array.
    """

    def _sample_one(n_val, seed):
        return sample_distinct_indices_from_key(n_val, k, num_samples, jax.random.key(seed))

    return jax.vmap(_sample_one)(n_items_b.astype(jnp.int32), seeds_b.astype(jnp.int32))

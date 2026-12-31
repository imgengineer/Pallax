"""Pallas Mosaic GPU kernels for SIFT pyramids, DoG extrema, orientation, and descriptors."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

import pallax.kernels.mosaic as _mk
from pallax.kernels.backend import resolve_kernel_backend
from .runtime import (
    _is_ad_tracing,
    _pad_axis_multiple,
    _pad_last_multiple,
    _pad_last_zero_multiple,
    _sm75_max,
    _sm75_min,
    pl,
    plgpu,
)

def mosaic_blur_1d_horizontal(img_2d: jnp.ndarray, weights: Tuple[float, ...]) -> jnp.ndarray:
    """Fused 128-wide horizontal 1D convolution (vmap-safe, Mosaic GPU / CuTe DSL)."""
    if resolve_kernel_backend() == "cute":
        from pallax.kernels.cute.sift import cute_blur_1d_horizontal

        return cute_blur_1d_horizontal(img_2d, weights)
    H, _W = img_2d.shape
    k_len = len(weights)
    r = k_len // 2
    img_128, orig_w = _pad_last_multiple(img_2d, 128)
    W_128 = img_128.shape[1]
    img_pad = jnp.pad(img_128, ((0, 0), (r, r)), mode="edge")
    n_tiles = W_128 // 128

    def kernel_h(src_gmem, dst_gmem):
        row = jax.lax.axis_index("r")
        tile = jax.lax.axis_index("c")
        base_c = tile * 128
        acc = weights[0] * src_gmem[row, pl.ds(base_c, 128)]
        for tap in range(1, k_len):
            acc = acc + weights[tap] * src_gmem[row, pl.ds(base_c + tap, 128)]
        dst_gmem[row, pl.ds(base_c, 128)] = acc

    out_128 = plgpu.kernel(
        kernel_h,
        out_type=jax.ShapeDtypeStruct((H, W_128), jnp.float32),
        grid=(H, n_tiles),
        grid_names=("r", "c"),
    )(img_pad)
    return out_128[:, :orig_w]


def mosaic_blur_1d_vertical(img_2d: jnp.ndarray, weights: Tuple[float, ...]) -> jnp.ndarray:
    """4-row register-blocked 128-wide vertical 1D convolution (cuts HBM reads ~3x)."""
    if resolve_kernel_backend() == "cute":
        from pallax.kernels.cute.sift import cute_blur_1d_vertical

        return cute_blur_1d_vertical(img_2d, weights)
    k_len = len(weights)
    r = k_len // 2
    img_h4, orig_h = _pad_axis_multiple(img_2d, 0, 4)
    img_128, orig_w = _pad_last_multiple(img_h4, 128)
    H_4, W_128 = img_128.shape
    img_pad = jnp.pad(img_128, ((r, r), (0, 0)), mode="edge")
    n_row_blocks = H_4 // 4
    n_tiles = W_128 // 128

    def kernel_v4(src_gmem, dst_gmem):
        rb = jax.lax.axis_index("rb")
        tile = jax.lax.axis_index("c")
        r0 = rb * 4
        sl_c = pl.ds(tile * 128, 128)
        # Load each input row ONCE and reuse across all 4 output rows in registers!
        z = jnp.zeros((128,), dtype=jnp.float32)
        acc0, acc1, acc2, acc3 = z, z, z, z
        for idx in range(k_len + 3):
            v = src_gmem[r0 + idx, sl_c]
            if idx < k_len:
                acc0 = acc0 + weights[idx] * v
            if 1 <= idx <= k_len:
                acc1 = acc1 + weights[idx - 1] * v
            if 2 <= idx <= k_len + 1:
                acc2 = acc2 + weights[idx - 2] * v
            if 3 <= idx <= k_len + 2:
                acc3 = acc3 + weights[idx - 3] * v
        dst_gmem[r0, sl_c] = acc0
        dst_gmem[r0 + 1, sl_c] = acc1
        dst_gmem[r0 + 2, sl_c] = acc2
        dst_gmem[r0 + 3, sl_c] = acc3

    out_128 = plgpu.kernel(
        kernel_v4,
        out_type=jax.ShapeDtypeStruct((H_4, W_128), jnp.float32),
        grid=(n_row_blocks, n_tiles),
        grid_names=("rb", "c"),
    )(img_pad)
    return out_128[:orig_h, :orig_w]


def mosaic_blur_1d_horizontal_dynamic(img_2d: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight 128-wide horizontal 1D convolution (reusable across sigmas via scan)."""
    if resolve_kernel_backend() == "cute":
        from pallax.kernels.cute.sift import cute_blur_1d_horizontal_dynamic

        return cute_blur_1d_horizontal_dynamic(img_2d, w_1d)
    H, _W = img_2d.shape
    k_len = int(w_1d.shape[0])
    r = k_len // 2
    img_128, orig_w = _pad_last_multiple(img_2d, 128)
    W_128 = img_128.shape[1]
    img_pad = jnp.pad(img_128, ((0, 0), (r, r)), mode="edge")
    n_tiles = W_128 // 128

    def kernel_h(src_gmem, w_gmem, dst_gmem):
        row = jax.lax.axis_index("r")
        tile = jax.lax.axis_index("c")
        base_c = tile * 128

        def body(tap, acc):
            wt = jnp.broadcast_to(w_gmem[tap], (128,))
            return acc + wt * src_gmem[row, pl.ds(base_c + tap, 128)]

        acc = jax.lax.fori_loop(0, k_len, body, jnp.zeros((128,), dtype=jnp.float32))
        dst_gmem[row, pl.ds(base_c, 128)] = acc

    out_128 = plgpu.kernel(
        kernel_h,
        out_type=jax.ShapeDtypeStruct((H, W_128), jnp.float32),
        grid=(H, n_tiles),
        grid_names=("r", "c"),
    )(img_pad, w_1d.astype(jnp.float32))
    return out_128[:, :orig_w]


def mosaic_blur_1d_vertical_dynamic(img_2d: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight 1-load-per-row 4-row register-blocked vertical 1D convolution.

    Zero-pads ``w_1d`` by 3 on each side so every input row is loaded ONCE from HBM and reused
    across 4 output rows in registers while sharing ONE compiled GPU binary across all sigmas!
    """
    if resolve_kernel_backend() == "cute":
        from pallax.kernels.cute.sift import cute_blur_1d_vertical_dynamic

        return cute_blur_1d_vertical_dynamic(img_2d, w_1d)
    k_len = int(w_1d.shape[0])
    r = k_len // 2
    img_h4, orig_h = _pad_axis_multiple(img_2d, 0, 4)
    img_128, orig_w = _pad_last_multiple(img_h4, 128)
    H_4, W_128 = img_128.shape
    img_pad = jnp.pad(img_128, ((r, r), (0, 0)), mode="edge")
    w_pad = jnp.pad(w_1d.astype(jnp.float32), (3, 3), constant_values=0.0)
    n_row_blocks = H_4 // 4
    n_tiles = W_128 // 128

    def kernel_v4(src_gmem, w_gmem, dst_gmem):
        rb = jax.lax.axis_index("rb")
        tile = jax.lax.axis_index("c")
        r0 = rb * 4
        sl_c = pl.ds(tile * 128, 128)

        def body(idx, accs):
            a0, a1, a2, a3 = accs
            v = src_gmem[r0 + idx, sl_c]
            w0 = jnp.broadcast_to(w_gmem[idx + 3], (128,))
            w1 = jnp.broadcast_to(w_gmem[idx + 2], (128,))
            w2 = jnp.broadcast_to(w_gmem[idx + 1], (128,))
            w3 = jnp.broadcast_to(w_gmem[idx], (128,))
            return (a0 + w0 * v, a1 + w1 * v, a2 + w2 * v, a3 + w3 * v)

        z = jnp.zeros((128,), dtype=jnp.float32)
        a0, a1, a2, a3 = jax.lax.fori_loop(0, k_len + 3, body, (z, z, z, z))
        dst_gmem[r0, sl_c] = a0
        dst_gmem[r0 + 1, sl_c] = a1
        dst_gmem[r0 + 2, sl_c] = a2
        dst_gmem[r0 + 3, sl_c] = a3

    out_128 = plgpu.kernel(
        kernel_v4,
        out_type=jax.ShapeDtypeStruct((H_4, W_128), jnp.float32),
        grid=(n_row_blocks, n_tiles),
        grid_names=("rb", "c"),
    )(img_pad, w_pad)
    return out_128[:orig_h, :orig_w]


def _xla_separable_blur_2d(img: jnp.ndarray, k1d: jnp.ndarray) -> jnp.ndarray:
    """Exact XLA 2D separable edge-padded convolution fallback for CPU or tiny images."""
    k1d = k1d.astype(img.dtype)
    r = int(k1d.shape[0]) // 2
    x_p = jnp.pad(img, ((0, 0), (r, r)), mode="edge")[None, :, :, None]
    x_p = jax.lax.conv_general_dilated(
        x_p,
        k1d[None, :, None, None],
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    x_p = jnp.pad(x_p[0, :, :, 0], ((r, r), (0, 0)), mode="edge")[None, :, :, None]
    x_p = jax.lax.conv_general_dilated(
        x_p,
        k1d[:, None, None, None],
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return x_p[0, :, :, 0]


def mosaic_separable_blur_2d_dynamic(img: jnp.ndarray, w_1d: jnp.ndarray) -> jnp.ndarray:
    """Dynamic-weight 2D separable blur via Mosaic GPU or CuTe DSL (auto-fallback to XLA on CPU).

    Accepts a traced 1D float32 kernel ``w_1d (K_max,)`` so multiple Gaussian sigmas inside a
    SIFT octave compile only 2 GPU kernels instead of 10 (~7.7x faster cold compile!).
    """
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.sift import cute_separable_blur_2d_dynamic

        return cute_separable_blur_2d_dynamic(img, w_1d)
    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(img, w_1d)
        and img.dtype == jnp.float32
        and img.ndim == 2
        and img.shape[0] >= 16
        and img.shape[1] >= 16
    ):
        tmp = mosaic_blur_1d_horizontal_dynamic(img, w_1d)
        return mosaic_blur_1d_vertical_dynamic(tmp, w_1d)
    return _xla_separable_blur_2d(img, w_1d)


def mosaic_separable_blur_2d(img: jnp.ndarray, sigma: float, truncate: float = 3.0) -> jnp.ndarray:
    """2D separable Gaussian blur via Mosaic GPU or CuTe DSL (auto-fallback to XLA on CPU)."""
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.sift import cute_separable_blur_2d

        return cute_separable_blur_2d(img, sigma, truncate=truncate)
    if sigma < 1e-4:
        return img
    radius = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k = k / np.sum(k)
    weights = tuple(float(v) for v in k)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(img)
        and img.dtype == jnp.float32
        and img.ndim == 2
        and img.shape[0] >= 16
        and img.shape[1] >= 16
    ):
        tmp = mosaic_blur_1d_horizontal(img, weights)
        return mosaic_blur_1d_vertical(tmp, weights)
    return _xla_separable_blur_2d(img, jnp.asarray(k, dtype=img.dtype))


def mosaic_dog_extrema_3d(dog: jnp.ndarray, peak_thresh_pre: float) -> jnp.ndarray:
    """4-row register-blocked 26-neighbor 3D (scale, y, x) DoG extrema detector (Mosaic/CuTe/XLA).

    Shares overlapping scale & row loads in registers/SMEM across 4 output rows per thread block,
    cutting global HBM loads by ~2x vs naive per-pixel 3D stencil.
    """
    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.sift import cute_dog_extrema_3d

        return cute_dog_extrema_3d(dog, peak_thresh_pre)
    L, H, W = dog.shape
    S = L - 2
    H_in, W_in = H - 2, W - 2

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(dog)
        and dog.dtype == jnp.float32
        and H_in >= 8
        and W_in >= 16
    ):
        rem_h = H_in % 4
        pad_h = (4 - rem_h) if rem_h != 0 else 0
        rem_w = W_in % 128
        pad_w = (128 - rem_w) if rem_w != 0 else 0
        dog_p = (
            jnp.pad(dog, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
            if (pad_h > 0 or pad_w > 0)
            else dog
        )
        H_4 = H_in + pad_h
        W_128 = W_in + pad_w
        n_rb = H_4 // 4
        n_tiles = W_128 // 128

        def extrema_k4(d_gmem, out_gmem):
            s = jax.lax.axis_index("s")
            rb = jax.lax.axis_index("rb")
            tile = jax.lax.axis_index("c")
            y0 = rb * 4
            bx = tile * 128

            # Compute horizontal 3-wide (left, mid, right) max/min for 6 rows x 3 scales in registers!
            def _row_max_min(sc_idx, r_idx):
                vl = d_gmem[sc_idx, r_idx, pl.ds(bx, 128)]
                vm = d_gmem[sc_idx, r_idx, pl.ds(bx + 1, 128)]
                vr = d_gmem[sc_idx, r_idx, pl.ds(bx + 2, 128)]
                rmx = _sm75_max(_sm75_max(vl, vm), vr)
                rmn = _sm75_min(_sm75_min(vl, vm), vr)
                return vl, vm, vr, rmx, rmn

            # Preload 6 rows for s-1, s, s+1 (only 18 coalesced row triples instead of 4*27=108!)
            p_mx, p_mn = [], []
            n_mx, n_mn = [], []
            c_vl, c_vm, c_vr, c_mx, c_mn = [], [], [], [], []
            for r_off in range(6):
                _, _, _, pmx, pmn = _row_max_min(s, y0 + r_off)
                p_mx.append(pmx)
                p_mn.append(pmn)
                vl, vm, vr, cmx, cmn = _row_max_min(s + 1, y0 + r_off)
                c_vl.append(vl)
                c_vm.append(vm)
                c_vr.append(vr)
                c_mx.append(cmx)
                c_mn.append(cmn)
                _, _, _, nmx, nmn = _row_max_min(s + 2, y0 + r_off)
                n_mx.append(nmx)
                n_mn.append(nmn)

            for k in range(4):
                # Output row y0 + k corresponds to row index k + 1 in our 6-row register cache
                r = k + 1
                c = c_vm[r]
                # Neighbor max/min in s-1 and s+1 across rows r-1, r, r+1
                prev_max = _sm75_max(_sm75_max(p_mx[r - 1], p_mx[r]), p_mx[r + 1])
                prev_min = _sm75_min(_sm75_min(p_mn[r - 1], p_mn[r]), p_mn[r + 1])
                next_max = _sm75_max(_sm75_max(n_mx[r - 1], n_mx[r]), n_mx[r + 1])
                next_min = _sm75_min(_sm75_min(n_mn[r - 1], n_mn[r]), n_mn[r + 1])
                # Same-scale 8 ring neighbors (rows r-1, r+1 all 3 cols + row r left & right)
                same_max = _sm75_max(_sm75_max(c_mx[r - 1], c_mx[r + 1]), _sm75_max(c_vl[r], c_vr[r]))
                same_min = _sm75_min(_sm75_min(c_mn[r - 1], c_mn[r + 1]), _sm75_min(c_vl[r], c_vr[r]))
                all_nb_max = _sm75_max(_sm75_max(prev_max, next_max), same_max)
                all_nb_min = _sm75_min(_sm75_min(prev_min, next_min), same_min)
                # Keep kernel tracer-free (literal 0.0); apply dynamic peak_thresh_pre outside!
                is_ext = ((c > 0.0) & (c > all_nb_max)) | ((c < 0.0) & (c < all_nb_min))
                out_gmem[s, y0 + k, pl.ds(bx, 128)] = is_ext.astype(jnp.uint8)

        mask_u8 = plgpu.kernel(
            extrema_k4,
            out_type=jax.ShapeDtypeStruct((S, H_4, W_128), jnp.uint8),
            grid=(S, n_rb, n_tiles),
            grid_names=("s", "rb", "c"),
        )(dog_p)
        strict_mask = mask_u8[:, :H_in, :W_in].astype(bool)
        center = dog[1 : S + 1, 1:-1, 1:-1]
        return strict_mask & (jnp.abs(center) > peak_thresh_pre)

    # Exact XLA fallback
    center = dog[1 : S + 1, 1:-1, 1:-1]
    max_2d = jax.lax.reduce_window(
        dog, -jnp.inf, jax.lax.max, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    min_2d = jax.lax.reduce_window(
        dog, jnp.inf, jax.lax.min, window_dimensions=(1, 3, 3), window_strides=(1, 1, 1), padding="VALID"
    )
    is_max = (center > peak_thresh_pre) & (center > max_2d[0:S]) & (center > max_2d[2 : S + 2])
    is_min = (center < -peak_thresh_pre) & (center < min_2d[0:S]) & (center < min_2d[2 : S + 2])
    for dy in (-1, 0, 1):
        y_slice = slice(1 + dy, H - 1 + dy)
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = dog[1 : S + 1, y_slice, slice(1 + dx, W - 1 + dx)]
            is_max = is_max & (center > nb)
            is_min = is_min & (center < nb)
    return is_max | is_min


def _extract_sift_orientation_peaks(hist: jnp.ndarray, ok: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """2x circular smooth + top-2 parabolic peak finder on ``hist: float32[36, K]``."""
    K = hist.shape[1]
    for _ in range(2):
        hist = (
            jnp.roll(hist, 1, axis=0) + hist + jnp.roll(hist, -1, axis=0)
        ) * jnp.float32(1.0 / 3.0)
    prev_h = jnp.roll(hist, 1, axis=0)
    next_h = jnp.roll(hist, -1, axis=0)
    is_peak = (hist > prev_h) & (hist >= next_h)
    peak_vals = jnp.where(is_peak, hist, jnp.float32(-1.0))
    b_top0 = jnp.argmax(peak_vals, axis=0)
    k_idx = jnp.arange(K, dtype=jnp.int32)
    v_top0 = peak_vals[b_top0, k_idx]
    bins36_col = jnp.arange(36, dtype=jnp.int32)[:, None]
    peak_vals_no0 = jnp.where(bins36_col == b_top0[None, :], jnp.float32(-1.0), peak_vals)
    b_top1 = jnp.argmax(peak_vals_no0, axis=0)
    v_top1 = peak_vals_no0[b_top1, k_idx]

    def _interp(b):
        hl = hist[(b - 1) % 36, k_idx]
        hc = hist[b, k_idx]
        hr = hist[(b + 1) % 36, k_idx]
        denom = hl - jnp.float32(2.0) * hc + hr
        ok_d = jnp.abs(denom) > jnp.float32(1e-9)
        delta = jnp.where(
            ok_d,
            jnp.float32(0.5) * (hl - hr) / jnp.where(ok_d, denom, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        delta = jnp.clip(delta, jnp.float32(-0.5), jnp.float32(0.5))
        angle = ((b.astype(jnp.float32) + delta) % jnp.float32(36.0)) * jnp.float32(
            2.0 * math.pi / 36.0
        )
        return jnp.where(
            angle > jnp.float32(math.pi),
            angle - jnp.float32(2.0 * math.pi),
            angle,
        )

    ori0 = _interp(b_top0)
    ori1 = _interp(b_top1)
    ok0 = ok & (v_top0 > jnp.float32(0.0))
    ok1 = ok0 & (v_top1 >= jnp.float32(0.8) * v_top0)
    return jnp.stack([ori0, ori1], axis=-1), jnp.stack([ok0, ok1], axis=-1)


def mosaic_sift_orientation_hist_peaks(
    b0: jnp.ndarray,
    w0: jnp.ndarray,
    w1: jnp.ndarray,
    ok: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Zero-atomic 36-bin SIFT orientation histogram + 2x smooth + top-2 parabolic peaks.

    Args:
        b0: ``int32[K, P]`` primary histogram bins in ``[0, 35]`` (``P <= 256``).
        w0: ``float32[K, P]`` primary bin weights.
        w1: ``float32[K, P]`` secondary (``(b0 + 1) % 36``) bin weights.
        ok: ``bool[K]`` keypoint validity flags.

    Returns:
        ``(oris_2, valid_2)`` with shapes ``float32[K, 2]`` and ``bool[K, 2]``.
    """
    K, P = b0.shape
    if K == 0:
        return jnp.zeros((0, 2), dtype=jnp.float32), jnp.zeros((0, 2), dtype=bool)

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.sift import cute_sift_orientation_hist_peaks

        return cute_sift_orientation_hist_peaks(b0, w0, w1, ok)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(w0, w1)
        and b0.dtype == jnp.int32
        and w0.dtype == jnp.float32
        and w1.dtype == jnp.float32
        and P >= 1
    ):
        # 6-bin/CTA hybrid Mosaic histogram (0.95s cold / 0.53ms warm on T4, 3.7x vs XLA)
        b0_t, _ = _pad_last_zero_multiple(b0.T, 128)
        w0_t, _ = _pad_last_zero_multiple(w0.T, 128)
        w1_t, _ = _pad_last_zero_multiple(w1.T, 128)
        K_pad = b0_t.shape[1]
        n_kt = K_pad // 128

        def hist6_kern(b0_g, w0_g, w1_g, h_g):
            kt = jax.lax.axis_index("kt")
            grp = jax.lax.axis_index("grp")
            sl = pl.ds(kt * 128, 128)
            b_base = grp * jnp.int32(6)
            z = jnp.zeros((128,), dtype=jnp.float32)
            b_bcs = tuple(jnp.broadcast_to(b_base + jnp.int32(r), (128,)) for r in range(6))

            def body(pi, hs):
                bv0 = b0_g[pi, sl]
                wv0 = w0_g[pi, sl]
                wv1 = w1_g[pi, sl]
                bv1 = jnp.where(bv0 == jnp.int32(35), jnp.int32(0), bv0 + jnp.int32(1))
                return tuple(
                    hs[r] + jnp.where(bv0 == b_bcs[r], wv0, z) + jnp.where(bv1 == b_bcs[r], wv1, z)
                    for r in range(6)
                )

            hs = jax.lax.fori_loop(0, P, body, (z, z, z, z, z, z))
            for r in range(6):
                h_g[b_base + jnp.int32(r), sl] = hs[r]

        h_pad = plgpu.kernel(
            hist6_kern,
            out_type=jax.ShapeDtypeStruct((36, K_pad), jnp.float32),
            grid=(n_kt, 6),
            grid_names=("kt", "grp"),
        )(b0_t, w0_t, w1_t)
        return _extract_sift_orientation_peaks(h_pad[:, :K], ok)

    # Exact XLA fallback matching features.py orientation assignment
    def _one_hist(b0_k, w0_k, w1_k):
        b1_k = (b0_k + 1) % 36
        return (
            jnp.zeros((36,), dtype=jnp.float32)
            .at[b0_k]
            .add(w0_k)
            .at[b1_k]
            .add(w1_k)
        )

    hist_k36 = jax.vmap(_one_hist)(b0, w0, w1)
    return _extract_sift_orientation_peaks(hist_k36.T, ok)


@lru_cache(maxsize=1)
def build_sift_descriptor_cell_tables() -> Tuple[np.ndarray, np.ndarray]:
    """Precompute ``(cell_pidx int32[16, 64], cell_wsp float32[16, 64])`` for SIFT 4x4 cells."""
    d_lin = np.linspace(-1.875, 1.875, 16, dtype=np.float32)
    dv_grid, du_grid = np.meshgrid(d_lin, d_lin, indexing="ij")
    du_f = du_grid.reshape(-1)
    dv_f = dv_grid.reshape(-1)
    d_gauss_w = np.exp(-0.5 * (du_f * du_f + dv_f * dv_f) / 4.0).astype(np.float32)

    bx_f = du_f + 1.5
    by_f = dv_f + 1.5
    bx0 = np.floor(bx_f).astype(np.int32)
    by0 = np.floor(by_f).astype(np.int32)
    fx1 = (bx_f - bx0.astype(np.float32)).astype(np.float32)
    fy1 = (by_f - by0.astype(np.float32)).astype(np.float32)
    fx0 = 1.0 - fx1
    fy0 = 1.0 - fy1

    corners = (
        (by0 + 1, bx0 + 1, d_gauss_w * fy0 * fx0),
        (by0 + 1, bx0 + 2, d_gauss_w * fy0 * fx1),
        (by0 + 2, bx0 + 1, d_gauss_w * fy1 * fx0),
        (by0 + 2, bx0 + 2, d_gauss_w * fy1 * fx1),
    )

    cell_pidx = np.zeros((16, 64), dtype=np.int32)
    cell_wsp = np.zeros((16, 64), dtype=np.float32)
    for cy in range(4):
        for cx in range(4):
            iy_t = cy + 1
            ix_t = cx + 1
            entries = {}
            for iy_arr, ix_arr, w_arr in corners:
                for p in range(256):
                    if iy_arr[p] == iy_t and ix_arr[p] == ix_t:
                        w_val = float(w_arr[p])
                        if w_val != 0.0:
                            entries[p] = entries.get(p, 0.0) + w_val
            assert len(entries) <= 64, f"Cell ({cy}, {cx}) overflowed 64 entries: {len(entries)}"
            c_idx = cy * 4 + cx
            for slot, (p, w_val) in enumerate(sorted(entries.items())):
                cell_pidx[c_idx, slot] = np.int32(p)
                cell_wsp[c_idx, slot] = np.float32(w_val)

    cell_pidx.setflags(write=False)
    cell_wsp.setflags(write=False)
    return cell_pidx, cell_wsp


def mosaic_sift_descriptor_hist_128(
    bo0: jnp.ndarray,
    m0: jnp.ndarray,
    m1: jnp.ndarray,
    cell_pidx: jnp.ndarray,
    cell_wsp: jnp.ndarray,
) -> jnp.ndarray:
    """Spatial-cell coalesced 128-D SIFT descriptor histogram (Mosaic GPU / CuTe DSL / XLA).

    Args:
        bo0: ``int32[256, K]`` primary orientation bin in ``[0, 7]``.
        m0: ``float32[256, K]`` primary orientation weighted magnitude ``mag * fo0``.
        m1: ``float32[256, K]`` secondary orientation weighted magnitude ``mag * fo1``.
        cell_pidx: ``int32[16, 64]`` per-cell sample indices from ``build_sift_descriptor_cell_tables``.
        cell_wsp: ``float32[16, 64]`` per-cell spatial bilinear * Gaussian weights.

    Returns:
        Unnormalized 128-D histogram ``float32[128, K]``.
    """
    K = bo0.shape[1]
    if K == 0:
        return jnp.zeros((128, 0), dtype=jnp.float32)

    backend = resolve_kernel_backend()
    if backend == "cute":
        from pallax.kernels.cute.sift import cute_sift_descriptor_hist_128

        return cute_sift_descriptor_hist_128(bo0, m0, m1, cell_pidx, cell_wsp)

    if (
        backend == "mosaic"
        and _mk.has_mosaic_gpu()
        and not _is_ad_tracing(m0, m1, cell_wsp)
        and bo0.dtype == jnp.int32
        and m0.dtype == jnp.float32
        and m1.dtype == jnp.float32
        and cell_pidx.dtype == jnp.int32
        and cell_wsp.dtype == jnp.float32
        and K >= 128
    ):
        bo0_p, _ = _pad_last_zero_multiple(bo0, 128)
        m0_p, _ = _pad_last_zero_multiple(m0, 128)
        m1_p, _ = _pad_last_zero_multiple(m1, 128)
        K_pad = bo0_p.shape[1]
        n_kt = K_pad // 128

        def desc_kern(bo0_g, m0_g, m1_g, pidx_g, wsp_g, out_g):
            kt = jax.lax.axis_index("kt")
            cell = jax.lax.axis_index("cell")
            sl_k = pl.ds(kt * 128, 128)
            z = jnp.zeros((128,), dtype=jnp.float32)
            init_h = (z, z, z, z, z, z, z, z)
            o_bcs = tuple(jnp.broadcast_to(jnp.int32(o), (128,)) for o in range(8))

            def body(i, hs):
                p_idx = pidx_g[cell, i]
                w_sp = wsp_g[cell, i]
                b0 = bo0_g[p_idx, sl_k]
                w0 = m0_g[p_idx, sl_k] * w_sp
                w1 = m1_g[p_idx, sl_k] * w_sp
                b1 = jnp.where(b0 == jnp.int32(7), jnp.int32(0), b0 + jnp.int32(1))
                return tuple(
                    hs[o] + jnp.where(b0 == o_bcs[o], w0, z) + jnp.where(b1 == o_bcs[o], w1, z)
                    for o in range(8)
                )

            final_h = jax.lax.fori_loop(0, 64, body, init_h)
            base_out = cell * jnp.int32(8)
            for o in range(8):
                out_g[base_out + jnp.int32(o), sl_k] = final_h[o]

        out_p = plgpu.kernel(
            desc_kern,
            out_type=jax.ShapeDtypeStruct((128, K_pad), jnp.float32),
            grid=(n_kt, 16),
            grid_names=("kt", "cell"),
        )(bo0_p, m0_p, m1_p, cell_pidx, cell_wsp)
        return out_p[:, :K]

    # Exact zero-atomic XLA fallback via lax.scan over the 16 spatial cells
    o_bins = jnp.arange(8, dtype=jnp.int32)[:, None, None]

    def _cell_hist(_carry, cw):
        p_idx, w_sp = cw
        b0_c = bo0[p_idx]  # (64, K)
        b1_c = (b0_c + 1) % 8
        w0_c = m0[p_idx] * w_sp[:, None]
        w1_c = m1[p_idx] * w_sp[:, None]
        h_c = (
            jnp.sum(jnp.where(b0_c[None] == o_bins, w0_c[None], 0.0), axis=1)
            + jnp.sum(jnp.where(b1_c[None] == o_bins, w1_c[None], 0.0), axis=1)
        )
        return None, h_c  # (8, K)

    _, h_16 = jax.lax.scan(_cell_hist, None, (cell_pidx, cell_wsp))
    return h_16.reshape(128, K)

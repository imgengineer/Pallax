"""Pure JAX-CUDA SIFT, RootSIFT, and Domain-Size-Pooling (DSP-SIFT) feature extraction.

Implements Lowe (IJCV 2004) / COLMAP SIFT end-to-end on GPU via JAX:
  1. Separable 1D Gaussian scale-space pyramid & Difference-of-Gaussians (DoG).
  2. 26-neighbor 3D (x, y, scale) extrema detection.
  3. Sub-pixel and sub-scale 3x3 Taylor/Hessian iterative refinement + contrast
     and edge-ratio (Tr(H)^2 / Det(H)) filtering.
  4. 36-bin circular Gaussian-weighted orientation assignment with parabolic
     peak interpolation and secondary orientation splitting (>= 80% peak).
  5. 128-D rotated trilinear-interpolated SIFT descriptors with optional
     Domain Size Pooling (DSP-SIFT across multiple pooling scales), 0.2 clamping,
     RootSIFT (L1 -> sqrt -> L2), and binary mask filtering.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import DataLoaderConfig, SiftConfig
from pallax.data.dataloader import decode_image_opencv, decode_mask_opencv, iter_undistort_images
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.mosaic import (
    build_sift_descriptor_cell_tables,
    mosaic_dog_extrema_3d,
    mosaic_separable_blur_2d,
    mosaic_separable_blur_2d_dynamic,
    mosaic_sift_descriptor_hist_128,
    mosaic_sift_orientation_hist_peaks,
)


@dataclass
class ImageFeatures:
    """Extracted local features for one image (COLMAP coordinate convention)."""

    keypoints: np.ndarray  # (N, 4): [x, y, scale, orientation_rad]
    descriptors: np.ndarray  # (N, 128) float32 unit-normalized SIFT/RootSIFT
    responses: np.ndarray  # (N,) float32 DoG contrast scores
    width: int
    height: int


@dataclass
class ImageMeta:
    """Input metadata for an image before SfM registration."""

    image_id: int
    name: str
    camera_id: int
    rgb: Optional[np.ndarray] = None  # optional (H, W, 3) uint8 for coloring 3D points


def load_image_metas(
    images: dict[int, tuple[str, int]],
    image_dir: str | Path | None = None,
    *,
    max_image_size: int = 0,
    config: DataLoaderConfig | None = None,
) -> dict[int, ImageMeta]:
    """Load RGB only for selected database images that have files on disk."""
    metas = {i: ImageMeta(i, name, cid) for i, (name, cid) in images.items()}
    if image_dir:
        root = Path(image_dir)
        items = [(i, m.name, root / m.name) for i, m in metas.items() if (root / m.name).is_file()]
        for sample in iter_undistort_images(items, decode_max_size=max_image_size, config=config):
            metas[sample.image_id].rgb = sample.rgb
    return metas


def _gaussian_blur_2d(img: jnp.ndarray, sigma: float) -> jnp.ndarray:
    """Separable 2D Gaussian blur via Pallas Mosaic GPU (with exact XLA fallback on CPU)."""
    return mosaic_separable_blur_2d(img, sigma, truncate=3.0)


def _bilinear_sample_pair_3d(
    stack1: jnp.ndarray,
    stack2: jnp.ndarray,
    s_idx: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Fused 3D bilinear sampling at scale ``s_idx`` without materializing ``(K, H, W)`` under ``vmap``."""
    H, W = stack1.shape[1], stack1.shape[2]
    xc = jnp.clip(x, 0.0, W - 1.0001)
    yc = jnp.clip(y, 0.0, H - 1.0001)
    x0 = jnp.floor(xc).astype(jnp.int32)
    y0 = jnp.floor(yc).astype(jnp.int32)
    x1 = jnp.minimum(x0 + 1, W - 1)
    y1 = jnp.minimum(y0 + 1, H - 1)
    wx = xc - x0
    wy = yc - y0
    w00 = (1.0 - wy) * (1.0 - wx)
    w01 = (1.0 - wy) * wx
    w10 = wy * (1.0 - wx)
    w11 = wy * wx
    v1 = (
        w00 * stack1[s_idx, y0, x0]
        + w01 * stack1[s_idx, y0, x1]
        + w10 * stack1[s_idx, y1, x0]
        + w11 * stack1[s_idx, y1, x1]
    )
    v2 = (
        w00 * stack2[s_idx, y0, x0]
        + w01 * stack2[s_idx, y0, x1]
        + w10 * stack2[s_idx, y1, x0]
        + w11 * stack2[s_idx, y1, x1]
    )
    return v1, v2


def _compute_gradients(gauss_stack: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute central-difference (gx, gy) for Gaussian stack ``(L, H, W)``."""
    gx = jnp.zeros_like(gauss_stack)
    gy = jnp.zeros_like(gauss_stack)
    gx = gx.at[:, :, 1:-1].set(0.5 * (gauss_stack[:, :, 2:] - gauss_stack[:, :, :-2]))
    gy = gy.at[:, 1:-1, :].set(0.5 * (gauss_stack[:, 2:, :] - gauss_stack[:, :-2, :]))
    return gx, gy


@pallax_jit(
    static_argnames=(
        "octave_resolution",
        "max_candidates",
        "border_margin",
        "root_sift",
        "upright",
        "dsp_num_scales",
    ),
)
def _extract_octave_jax(
    gauss_stack: jnp.ndarray,
    sigma_base: float,
    peak_threshold: float,
    edge_threshold: float,
    dsp_min_scale: float,
    dsp_max_scale: float,
    octave_resolution: int,
    max_candidates: int,
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Run full SIFT/DSP-SIFT detection + orientation + 128-D descriptors on one octave on GPU."""
    S = octave_resolution
    dog = gauss_stack[1:] - gauss_stack[:-1]  # (S+2, H, W)
    _, H, W = dog.shape

    # 1. Detect 3D (s, y, x) local extrema across 26 neighbors via 4-row register-blocked Mosaic GPU kernel
    center = dog[1 : S + 1, 1:-1, 1:-1]
    abs_c = jnp.abs(center)
    pre_thresh = 0.8 * peak_threshold
    extrema_mask = mosaic_dog_extrema_3d(dog, pre_thresh) & (abs_c >= pre_thresh)

    bm = max(1, border_margin - 1)
    ys_grid = jnp.arange(H - 2)[:, None]
    xs_grid = jnp.arange(W - 2)[None, :]
    in_border = (
        (ys_grid >= bm)
        & (ys_grid < (H - 2 - bm))
        & (xs_grid >= bm)
        & (xs_grid < (W - 2 - bm))
    )
    extrema_mask = extrema_mask & in_border[None, :, :]

    score_map = jnp.where(extrema_mask, abs_c, -1.0)  # (S, H-2, W-2)
    S_d, H2, W2 = score_map.shape
    flat_n = S_d * H2 * W2
    K = min(max_candidates, flat_n)

    # Transpose-free 4x4 spatial tile pre-filtering for large octaves:
    # reduces top_k input 16x (e.g. 3.24M -> 202K, ~2.5x faster on T4), retains >99.6% of
    # extrema (natural 4x4 spatial NMS), never truncates row-major, and compiles faster than nonzero.
    if H2 >= 16 and W2 >= 16 and flat_n > 16 * K:
        bh, bw = 4, 4
        ph = (-H2) % bh
        pw = (-W2) % bw
        sc_pad = (
            jnp.pad(score_map, ((0, 0), (0, ph), (0, pw)), constant_values=-1.0)
            if (ph or pw)
            else score_map
        )
        Hp, Wp = sc_pad.shape[1], sc_pad.shape[2]
        Hy, Wx = Hp // bh, Wp // bw
        # Pass 1: contiguous 4-wide x-blocks via explicit 4-way compare-select (bit-exact
        # first-max tie-breaking, pure elementwise loop fusion — avoids XLA's 4-wide row-reduction
        # emitter which spawns 437k 256-thread blocks with 87.5% idle lanes on octave 0).
        sx = sc_pad.reshape(S_d, Hp, Wx, bw)
        v0, v1, v2, v3 = sx[..., 0], sx[..., 1], sx[..., 2], sx[..., 3]
        g01 = v1 > v0
        v01 = jnp.where(g01, v1, v0)
        i01 = jnp.where(g01, jnp.uint8(1), jnp.uint8(0))
        g23 = v3 > v2
        v23 = jnp.where(g23, v3, v2)
        i23 = jnp.where(g23, jnp.uint8(3), jnp.uint8(2))
        g_x = v23 > v01
        vx = jnp.where(g_x, v23, v01)
        ix = jnp.where(g_x, i23, i01)
        # Pass 2: 4-wide y-blocks via explicit 4-way compare-select
        vy = vx.reshape(S_d, Hy, bh, Wx)
        r0, r1, r2, r3 = vy[:, :, 0, :], vy[:, :, 1, :], vy[:, :, 2, :], vy[:, :, 3, :]
        h01 = r1 > r0
        u01 = jnp.where(h01, r1, r0)
        j01 = jnp.where(h01, jnp.uint8(1), jnp.uint8(0))
        h23 = r3 > r2
        u23 = jnp.where(h23, r3, r2)
        j23 = jnp.where(h23, jnp.uint8(3), jnp.uint8(2))
        h_y = u23 > u01
        vt = jnp.where(h_y, u23, u01)
        iy = jnp.where(h_y, j23, j01)
        top_vals, top_tile = jax.lax.top_k(vt.reshape(-1), K)
        hw_t = Hy * Wx
        ts = top_tile // hw_t
        rem_t = top_tile % hw_t
        ty = rem_t // Wx
        tx = rem_t % Wx
        loc_y = iy[ts, ty, tx].astype(jnp.int32)
        y_local = ty * bh + loc_y
        loc_x = ix[ts, y_local, tx].astype(jnp.int32)
        x_local = tx * bw + loc_x
        cand_s = ts + 1
        cand_y = jnp.minimum(y_local, H2 - 1) + 1
        cand_x = jnp.minimum(x_local, W2 - 1) + 1
    else:
        flat_scores = score_map.reshape(-1)
        top_vals, top_flat_idx = jax.lax.top_k(flat_scores, K)
        hw = H2 * W2
        cand_s = (top_flat_idx // hw) + 1
        rem = top_flat_idx % hw
        cand_y = (rem // W2) + 1
        cand_x = (rem % W2) + 1
    cand_init_valid = top_vals > 0.0

    # 2. Sub-pixel & sub-scale 3D quadratic Taylor refinement
    edge_ratio_lim = ((edge_threshold + 1.0) ** 2) / edge_threshold

    from pallax.types import SiftRefineState

    def refine_one(s0, y0, x0, v0):
        def step_fn(_i, state: SiftRefineState) -> SiftRefineState:
            sc = jnp.clip(state.s, 1, S)
            yc = jnp.clip(state.y, 1, H - 2)
            xc = jnp.clip(state.x, 1, W - 2)

            v = dog[sc, yc, xc]
            dx = 0.5 * (dog[sc, yc, xc + 1] - dog[sc, yc, xc - 1])
            dy = 0.5 * (dog[sc, yc + 1, xc] - dog[sc, yc - 1, xc])
            ds = 0.5 * (dog[sc + 1, yc, xc] - dog[sc - 1, yc, xc])

            dxx = dog[sc, yc, xc + 1] + dog[sc, yc, xc - 1] - 2.0 * v
            dyy = dog[sc, yc + 1, xc] + dog[sc, yc - 1, xc] - 2.0 * v
            dss = dog[sc + 1, yc, xc] + dog[sc - 1, yc, xc] - 2.0 * v

            dxy = 0.25 * (
                dog[sc, yc + 1, xc + 1]
                - dog[sc, yc + 1, xc - 1]
                - dog[sc, yc - 1, xc + 1]
                + dog[sc, yc - 1, xc - 1]
            )
            dxs = 0.25 * (
                dog[sc + 1, yc, xc + 1]
                - dog[sc + 1, yc, xc - 1]
                - dog[sc - 1, yc, xc + 1]
                + dog[sc - 1, yc, xc - 1]
            )
            dys = 0.25 * (
                dog[sc + 1, yc + 1, xc]
                - dog[sc + 1, yc - 1, xc]
                - dog[sc - 1, yc + 1, xc]
                + dog[sc - 1, yc - 1, xc]
            )

            # Closed-form symmetric 3x3 cofactor solve (avoids LU decomposition HLO inside vmap+fori_loop)
            c00 = dyy * dss - dys * dys
            c01 = dxs * dys - dxy * dss
            c02 = dxy * dys - dxs * dyy
            c11 = dxx * dss - dxs * dxs
            c12 = dxy * dxs - dxx * dys
            c22 = dxx * dyy - dxy * dxy
            det = dxx * c00 + dxy * c01 + dxs * c02
            det_ok = jnp.abs(det) > 1e-10
            inv_neg_det = jnp.where(det_ok, -1.0 / jnp.where(det_ok, det, 1.0), 0.0)
            ox = (c00 * dx + c01 * dy + c02 * ds) * inv_neg_det
            oy = (c01 * dx + c11 * dy + c12 * ds) * inv_neg_det
            os_ = (c02 * dx + c12 * dy + c22 * ds) * inv_neg_det
            need_shift = (jnp.abs(ox) > 0.5) | (jnp.abs(oy) > 0.5) | (jnp.abs(os_) > 0.5)
            can_shift = (_i < 3) & need_shift

            sx = jnp.where(ox > 0.5, 1, jnp.where(ox < -0.5, -1, 0))
            sy = jnp.where(oy > 0.5, 1, jnp.where(oy < -0.5, -1, 0))
            ss = jnp.where(os_ > 0.5, 1, jnp.where(os_ < -0.5, -1, 0))

            nx = jnp.where(can_shift, state.x + sx, state.x)
            ny = jnp.where(can_shift, state.y + sy, state.y)
            ns = jnp.where(can_shift, state.s + ss, state.s)

            in_bounds = (
                (ns >= 1)
                & (ns <= S)
                & (ny >= border_margin)
                & (ny < H - border_margin)
                & (nx >= border_margin)
                & (nx < W - border_margin)
            )
            return SiftRefineState(
                s=ns,
                y=ny,
                x=nx,
                dx=ox,
                dy=oy,
                ds=os_,
                ok=state.ok & in_bounds & det_ok,
            )

        fin = jax.lax.fori_loop(
            0,
            4,
            step_fn,
            SiftRefineState(
                s=s0,
                y=y0,
                x=x0,
                dx=jnp.float32(0.0),
                dy=jnp.float32(0.0),
                ds=jnp.float32(0.0),
                ok=v0,
            ),
        )
        s, y, x, ox, oy, os_, ok = fin.s, fin.y, fin.x, fin.dx, fin.dy, fin.ds, fin.ok

        sc = jnp.clip(s, 1, S)
        yc = jnp.clip(y, 1, H - 2)
        xc = jnp.clip(x, 1, W - 2)
        v = dog[sc, yc, xc]
        dx = 0.5 * (dog[sc, yc, xc + 1] - dog[sc, yc, xc - 1])
        dy = 0.5 * (dog[sc, yc + 1, xc] - dog[sc, yc - 1, xc])
        ds = 0.5 * (dog[sc + 1, yc, xc] - dog[sc - 1, yc, xc])
        dxx = dog[sc, yc, xc + 1] + dog[sc, yc, xc - 1] - 2.0 * v
        dyy = dog[sc, yc + 1, xc] + dog[sc, yc - 1, xc] - 2.0 * v
        dxy = 0.25 * (
            dog[sc, yc + 1, xc + 1]
            - dog[sc, yc + 1, xc - 1]
            - dog[sc, yc - 1, xc + 1]
            + dog[sc, yc - 1, xc - 1]
        )

        contrast = jnp.abs(v + 0.5 * (dx * ox + dy * oy + ds * os_))
        tr = dxx + dyy
        det_xy = dxx * dyy - dxy * dxy
        edge_ok = (det_xy > 0.0) & ((tr * tr) < edge_ratio_lim * det_xy)
        off_ok = (jnp.abs(ox) <= 0.6) & (jnp.abs(oy) <= 0.6) & (jnp.abs(os_) <= 0.6)

        xf = x.astype(jnp.float32) + ox
        yf = y.astype(jnp.float32) + oy
        sf = s.astype(jnp.float32) + os_
        sigma_oct = sigma_base * (2.0 ** (sf / float(S)))

        final_ok = ok & edge_ok & off_ok & (contrast >= peak_threshold) & (sf >= 0.0) & (sf <= S + 1.0)
        return xf, yf, sc, sigma_oct, contrast, final_ok

    rx, ry, rsc, rsigma, rscore, rvalid = jax.vmap(refine_one)(
        cand_s, cand_y, cand_x, cand_init_valid
    )

    gx_stack, gy_stack = _compute_gradients(gauss_stack)

    # 3. Orientation assignment (36 bins, up to 2 peaks) via Mosaic GPU / zero-atomic XLA
    if upright:
        oris_2 = jnp.zeros((rx.shape[0], 2), dtype=jnp.float32)
        valid_2 = jnp.stack([rvalid, jnp.zeros_like(rvalid)], axis=-1)
    else:
        grid_1d = jnp.linspace(-3.0, 3.0, 15, dtype=jnp.float32)
        ogy, ogx = jnp.meshgrid(grid_1d, grid_1d, indexing="ij")
        ogx_f = ogx.reshape(-1)
        ogy_f = ogy.reshape(-1)
        o_gauss_w = jnp.exp(-0.5 * (ogx_f * ogx_f + ogy_f * ogy_f))

        def _sample_ori_bins(xf, yf, sc, sigma_oct):
            scale_rad = 1.5 * sigma_oct
            sx = xf + ogx_f * scale_rad
            sy = yf + ogy_f * scale_rad
            gx, gy = _bilinear_sample_pair_3d(gx_stack, gy_stack, sc, sx, sy)
            mag = jnp.sqrt(gx * gx + gy * gy + 1e-12)
            ang = jnp.arctan2(gy, gx)
            ang = jnp.where(ang < 0.0, ang + 2.0 * jnp.pi, ang)

            bin_f = (ang / (2.0 * jnp.pi)) * 36.0
            b0 = jnp.floor(bin_f).astype(jnp.int32) % 36
            f1 = bin_f - jnp.floor(bin_f)
            f0 = 1.0 - f1
            w = mag * o_gauss_w
            return b0, w * f0, w * f1

        b0_all, w0_all, w1_all = jax.vmap(_sample_ori_bins)(rx, ry, rsc, rsigma)
        oris_2, valid_2 = mosaic_sift_orientation_hist_peaks(b0_all, w0_all, w1_all, rvalid)

    fx_all = jnp.repeat(rx, 2)
    fy_all = jnp.repeat(ry, 2)
    fsc_all = jnp.repeat(rsc, 2)
    fsig_all = jnp.repeat(rsigma, 2)
    fscore_all = jnp.repeat(rscore, 2)
    fori_all = oris_2.reshape(-1)
    fvalid_all = valid_2.reshape(-1)

    # Compact valid oriented keypoints from 2*K -> K BEFORE 128-D descriptor extraction
    # (2x faster GPU descriptors + 2x less D2H PCIe transfer with zero loss of top-K features!)
    K_desc = min(K, fx_all.shape[0])
    compact_scores = jnp.where(fvalid_all, fscore_all, -1.0)
    _, keep_idx = jax.lax.top_k(compact_scores, K_desc)
    fx_c = fx_all[keep_idx]
    fy_c = fy_all[keep_idx]
    fsc_c = fsc_all[keep_idx]
    fsig_c = fsig_all[keep_idx]
    fscore_c = fscore_all[keep_idx]
    fori_c = fori_all[keep_idx]
    fvalid_c = fvalid_all[keep_idx]

    # 4. 128-D rotated trilinear SIFT / DSP-SIFT descriptor extraction (Mosaic GPU spatial cells)
    d_lin = jnp.linspace(-1.875, 1.875, 16, dtype=jnp.float32)
    dv_grid, du_grid = jnp.meshgrid(d_lin, d_lin, indexing="ij")
    du_f = du_grid.reshape(-1)
    dv_f = dv_grid.reshape(-1)
    cell_pidx_np, cell_wsp_np = build_sift_descriptor_cell_tables()
    cell_pidx = jnp.asarray(cell_pidx_np, dtype=jnp.int32)
    cell_wsp = jnp.asarray(cell_wsp_np, dtype=jnp.float32)

    def _sample_desc_grad_bins(xf, yf, sc, sigma_oct, ori, scale_mult):
        c = jnp.cos(ori)
        s = jnp.sin(ori)
        bin_w = 3.0 * sigma_oct * scale_mult

        sx = xf + (du_f * c - dv_f * s) * bin_w
        sy = yf + (du_f * s + dv_f * c) * bin_w

        gx, gy = _bilinear_sample_pair_3d(gx_stack, gy_stack, sc, sx, sy)
        mag = jnp.sqrt(gx * gx + gy * gy + 1e-12)
        rel_ang = jnp.mod(jnp.arctan2(gy, gx) - ori, 2.0 * jnp.pi)

        ob_f = rel_ang * (8.0 / (2.0 * jnp.pi))
        bo0 = jnp.floor(ob_f).astype(jnp.int32) % 8
        fo1 = ob_f - jnp.floor(ob_f)
        fo0 = 1.0 - fo1
        return bo0, mag * fo0, mag * fo1

    def _normalize_sift_128(raw_128):
        norm1 = jnp.maximum(jnp.linalg.norm(raw_128, axis=-1, keepdims=True), 1e-7)
        clipped = jnp.minimum(raw_128 / norm1, 0.2)
        norm2 = jnp.maximum(jnp.linalg.norm(clipped, axis=-1, keepdims=True), 1e-7)
        return clipped / norm2

    if dsp_num_scales > 1:
        dsp_mults = jnp.linspace(dsp_min_scale, dsp_max_scale, dsp_num_scales, dtype=jnp.float32)
        bo0_sk, m0_sk, m1_sk = jax.vmap(
            lambda xf, yf, sc, sigma_oct, ori: jax.vmap(
                lambda sm: _sample_desc_grad_bins(xf, yf, sc, sigma_oct, ori, sm)
            )(dsp_mults)
        )(fx_c, fy_c, fsc_c, fsig_c, fori_c)
        # Batched single Mosaic GPU call across K_desc * dsp_num_scales
        K_eff = K_desc * dsp_num_scales
        bo0_t = bo0_sk.reshape(K_eff, 256).T
        m0_t = m0_sk.reshape(K_eff, 256).T
        m1_t = m1_sk.reshape(K_eff, 256).T
        raw_128 = mosaic_sift_descriptor_hist_128(bo0_t, m0_t, m1_t, cell_pidx, cell_wsp).T
        descs_scales = _normalize_sift_128(raw_128).reshape(K_desc, dsp_num_scales, 128)
        descs = jnp.mean(descs_scales, axis=1)
        descs = descs / jnp.maximum(jnp.linalg.norm(descs, axis=-1, keepdims=True), 1e-7)
    else:
        bo0_k, m0_k, m1_k = jax.vmap(
            lambda xf, yf, sc, sigma_oct, ori: _sample_desc_grad_bins(xf, yf, sc, sigma_oct, ori, 1.0)
        )(fx_c, fy_c, fsc_c, fsig_c, fori_c)
        raw_128 = mosaic_sift_descriptor_hist_128(bo0_k.T, m0_k.T, m1_k.T, cell_pidx, cell_wsp).T
        descs = _normalize_sift_128(raw_128)

    if root_sift:
        l1 = jnp.maximum(jnp.sum(jnp.abs(descs), axis=-1, keepdims=True), 1e-7)
        descs = jnp.sqrt(jnp.maximum(descs / l1, 0.0))
        l2 = jnp.maximum(jnp.linalg.norm(descs, axis=-1, keepdims=True), 1e-7)
        descs = descs / l2

    kpts_oct = jnp.stack([fx_c, fy_c, fsig_c, fori_c], axis=-1)
    return kpts_oct, descs, fscore_c, fvalid_c


def load_image_gray_rgb(
    image_path: str,
    max_image_size: int = 1600,
) -> Tuple[np.ndarray, np.ndarray, int, int, float, float]:
    """Load image as float32 gray ``[0,1]`` and uint8 RGB via OpenCV (default) with Pillow fallback."""
    gray, rgb, orig_w, orig_h, scale_x, scale_y = decode_image_opencv(
        image_path,
        max_image_size=max_image_size,
        return_gray=True,
    )
    assert gray is not None
    return gray, rgb, orig_w, orig_h, scale_x, scale_y


def _upsample_2x_bilinear(img: jnp.ndarray) -> jnp.ndarray:
    """Separable 2x half-pixel bilinear upsample (exact match to ``jax.image.resize(..., 'bilinear')``).

    Avoids ``dot_general`` / matrix-multiply overhead and guarantees 0.0 ULP single-vs-vmap parity.
    """
    def _up_axis(x: jnp.ndarray, axis: int) -> jnp.ndarray:
        ax = axis % x.ndim
        pad = [(0, 0)] * x.ndim
        pad[ax] = (1, 1)
        xp = jnp.pad(x, pad, mode="edge")
        sl_l = [slice(None)] * x.ndim
        sl_r = [slice(None)] * x.ndim
        sl_l[ax] = slice(0, -2)
        sl_r[ax] = slice(2, None)
        even = jnp.float32(0.75) * x + jnp.float32(0.25) * xp[tuple(sl_l)]
        odd = jnp.float32(0.75) * x + jnp.float32(0.25) * xp[tuple(sl_r)]
        stacked = jnp.stack([even, odd], axis=ax + 1)
        new_shape = x.shape[:ax] + (x.shape[ax] * 2,) + x.shape[ax + 1 :]
        return stacked.reshape(new_shape)

    return _up_axis(_up_axis(img, -2), -1)


def _prepare_sift_base_impl(
    img: jnp.ndarray,
    upsample_2x: bool,
    w_init: jnp.ndarray,
) -> jnp.ndarray:
    """Optional 2x bilinear upsample + dynamic-weight initial Gaussian blur."""
    if upsample_2x:
        img = _upsample_2x_bilinear(img)
    return mosaic_separable_blur_2d_dynamic(img, w_init)


@pallax_jit(static_argnames=("upsample_2x",))
def _prepare_sift_base_jax(
    img: jnp.ndarray,
    upsample_2x: bool,
    w_init: jnp.ndarray,
) -> jnp.ndarray:
    """Single-kernel optional 2x upsample + dynamic-sigma initial Gaussian blur (zero sigma recompiles)."""
    return _prepare_sift_base_impl(img, upsample_2x, w_init)


def _build_1d_gaussian_padded(sigma: float, r_pad: int) -> np.ndarray:
    """Build a 1D float32 Gaussian kernel padded symmetrically to ``2 * r_pad + 1`` taps."""
    k_len = 2 * r_pad + 1
    w = np.zeros((k_len,), dtype=np.float32)
    if sigma < 1e-4:
        w[r_pad] = 1.0
        return w
    r_i = min(r_pad, max(1, int(np.ceil(3.0 * float(sigma)))))
    xs_i = np.arange(-r_i, r_i + 1, dtype=np.float64)
    kw = np.exp(-0.5 * (xs_i / max(float(sigma), 1e-4)) ** 2)
    kw = (kw / np.sum(kw)).astype(np.float32)
    w[r_pad - r_i : r_pad + r_i + 1] = kw
    return w


def _build_inc_blur_table(inc_sigmas: Tuple[float, ...]) -> np.ndarray:
    """Precompute padded ``(L-1, K_max)`` incremental 1D Gaussian blur weights on host."""
    r_max = max(1, int(np.ceil(3.0 * max(inc_sigmas))))
    k_max = 2 * r_max + 1
    w_table = np.zeros((len(inc_sigmas), k_max), dtype=np.float32)
    for idx_s, s_inc in enumerate(inc_sigmas):
        r_i = max(1, int(np.ceil(3.0 * float(s_inc))))
        xs_i = np.arange(-r_i, r_i + 1, dtype=np.float64)
        kw = np.exp(-0.5 * (xs_i / max(float(s_inc), 1e-4)) ** 2)
        kw = (kw / np.sum(kw)).astype(np.float32)
        w_table[idx_s, r_max - r_i : r_max + r_i + 1] = kw
    return w_table


@lru_cache(maxsize=64)
def _cached_sift_blur_tables(
    sigma_base: float,
    assumed_blur: float,
    octave_resolution: int,
    upsample_2x: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cache host ``(w_init, w_table)`` blur arrays so per-image dispatch avoids host rebuilds."""
    S = int(octave_resolution)
    k = 2.0 ** (1.0 / S)
    assumed = assumed_blur * 2.0 if upsample_2x else assumed_blur
    init_sigma_diff = round(float(np.sqrt(max(sigma_base**2 - assumed**2, 1e-4))), 6)
    r_init = max(1, int(np.ceil(3.0 * init_sigma_diff)))
    w_init = _build_1d_gaussian_padded(init_sigma_diff, r_init)
    inc_sigmas = tuple(
        round(float(sigma_base * np.sqrt(max(k ** (2 * i) - k ** (2 * (i - 1)), 1e-6))), 6)
        for i in range(1, S + 3)
    )
    w_table = _build_inc_blur_table(inc_sigmas)
    return w_init, w_table


def _build_and_extract_octave_impl(
    cur_base: jnp.ndarray,
    sigma_base: float,
    peak_threshold: float,
    edge_threshold: float,
    dsp_min_scale: float,
    dsp_max_scale: float,
    w_table: jnp.ndarray,
    octave_resolution: int,
    max_candidates: int,
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Gaussian octave pyramid build + SIFT extraction + next-octave downsample."""
    def _blur_scan_step(cur_img, w_row):
        nxt = mosaic_separable_blur_2d_dynamic(cur_img, w_row)
        return nxt, nxt

    _, blurred_lvls = jax.lax.scan(_blur_scan_step, cur_base, w_table)
    gauss_stack = jnp.concatenate([cur_base[None, :, :], blurred_lvls], axis=0)
    kpts_oct, descs_oct, scores_oct, valid_oct = _extract_octave_jax(
        gauss_stack=gauss_stack,
        sigma_base=sigma_base,
        peak_threshold=peak_threshold,
        edge_threshold=edge_threshold,
        dsp_min_scale=dsp_min_scale,
        dsp_max_scale=dsp_max_scale,
        octave_resolution=octave_resolution,
        max_candidates=max_candidates,
        border_margin=border_margin,
        root_sift=root_sift,
        upright=upright,
        dsp_num_scales=dsp_num_scales,
    )
    next_base = gauss_stack[octave_resolution, ::2, ::2]
    return kpts_oct, descs_oct, scores_oct, valid_oct, next_base


@pallax_jit(
    static_argnames=(
        "octave_resolution",
        "max_candidates",
        "border_margin",
        "root_sift",
        "upright",
        "dsp_num_scales",
    ),
)
def _build_and_extract_octave_jax(
    cur_base: jnp.ndarray,
    sigma_base: float,
    peak_threshold: float,
    edge_threshold: float,
    dsp_min_scale: float,
    dsp_max_scale: float,
    w_table: jnp.ndarray,
    octave_resolution: int,
    max_candidates: int,
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fused GPU Gaussian octave pyramid build + SIFT extraction + next-octave downsample."""
    return _build_and_extract_octave_impl(
        cur_base,
        sigma_base,
        peak_threshold,
        edge_threshold,
        dsp_min_scale,
        dsp_max_scale,
        w_table,
        octave_resolution,
        max_candidates,
        border_margin,
        root_sift,
        upright,
        dsp_num_scales,
    )


def _compact_sift_octaves_impl(
    kpts_tuple: Tuple[jnp.ndarray, ...],
    descs_tuple: Tuple[jnp.ndarray, ...],
    scores_tuple: Tuple[jnp.ndarray, ...],
    valid_tuple: Tuple[jnp.ndarray, ...],
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    max_num_features: int,
    keep_mode: str,
    grid_cols: int = 16,
    grid_rows: int = 12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scale, border-filter, and Top-K / spatial-grid compact all SIFT octaves on GPU."""
    scale_s = jnp.float32(0.5) * (scale_x + scale_y)
    base_scale = jnp.asarray(first_octave_scale, dtype=jnp.float32)
    scaled_kpts = []
    for oct_idx, kp in enumerate(kpts_tuple):
        oct_scale = base_scale * jnp.float32(2.0 ** oct_idx)
        x = (kp[:, 0] + jnp.float32(0.5)) * oct_scale * scale_x
        y = (kp[:, 1] + jnp.float32(0.5)) * oct_scale * scale_y
        s = kp[:, 2] * oct_scale * scale_s
        a = kp[:, 3]
        scaled_kpts.append(jnp.stack([x, y, s, a], axis=-1))

    kpts_all = jnp.concatenate(scaled_kpts, axis=0)
    descs_all = jnp.concatenate(descs_tuple, axis=0)
    scores_all = jnp.concatenate(scores_tuple, axis=0)
    valid_all = jnp.concatenate(valid_tuple, axis=0)

    in_orig = (
        valid_all
        & jnp.all(jnp.isfinite(kpts_all), axis=-1)
        & jnp.all(jnp.isfinite(descs_all), axis=-1)
        & jnp.isfinite(scores_all)
        & (kpts_all[:, 0] >= jnp.float32(0.0))
        & (kpts_all[:, 0] <= orig_w - margin_x)
        & (kpts_all[:, 1] >= jnp.float32(0.0))
        & (kpts_all[:, 1] <= orig_h - margin_y)
    )
    n_valid = jnp.sum(in_orig, dtype=jnp.int32)
    M = int(scores_all.shape[0])
    K_out = min(M, int(max_num_features))

    if keep_mode == "spatial_grid" and M > 0:
        gc = max(1, int(grid_cols))
        gr = max(1, int(grid_rows))
        scores_safe = jnp.where(in_orig, scores_all, jnp.float32(-1e30))
        inv_w = jnp.float32(gc) / jnp.maximum(jnp.asarray(orig_w, dtype=jnp.float32), jnp.float32(1.0))
        inv_h = jnp.float32(gr) / jnp.maximum(jnp.asarray(orig_h, dtype=jnp.float32), jnp.float32(1.0))
        x_safe = jnp.where(in_orig, kpts_all[:, 0], jnp.float32(0.0))
        y_safe = jnp.where(in_orig, kpts_all[:, 1], jnp.float32(0.0))
        cx = jnp.clip(jnp.floor(x_safe * inv_w).astype(jnp.int32), jnp.int32(0), jnp.int32(gc - 1))
        cy = jnp.clip(jnp.floor(y_safe * inv_h).astype(jnp.int32), jnp.int32(0), jnp.int32(gr - 1))
        cell_id = jnp.where(in_orig, cy * jnp.int32(gc) + cx, jnp.int32(gc * gr))

        ord_cell = jnp.lexsort((-scores_safe, cell_id))
        sorted_cells = cell_id[ord_cell]
        sorted_valid = in_orig[ord_cell]
        sorted_scores = scores_safe[ord_cell]

        if M > 1:
            is_new = jnp.concatenate([jnp.array([True]), sorted_cells[1:] != sorted_cells[:-1]])
        else:
            is_new = jnp.array([True])
        idx = jnp.arange(M, dtype=jnp.int32)
        starts = jax.lax.associative_scan(jnp.maximum, jnp.where(is_new, idx, jnp.int32(0)))
        ranks = jnp.where(sorted_valid, idx - starts, jnp.int32(M + 1))

        pick_order = jnp.lexsort((-sorted_scores, sorted_cells, ranks))[:K_out]
        top_idx = ord_cell[pick_order]
    else:
        key_raw = kpts_all[:, 2] if keep_mode == "scale" else scores_all
        sort_key = jnp.where(in_orig, key_raw, jnp.float32(-1e30))
        _, top_idx = jax.lax.top_k(sort_key, K_out)

    return (
        kpts_all[top_idx].astype(jnp.float32),
        descs_all[top_idx].astype(jnp.float32),
        scores_all[top_idx].astype(jnp.float32),
        jnp.minimum(n_valid, jnp.int32(K_out)),
    )


@pallax_jit(
    static_argnames=("max_num_features", "use_scale_key", "keep_mode", "grid_cols", "grid_rows"),
)
def _compact_sift_octaves_single_jax(
    kpts_tuple: Tuple[jnp.ndarray, ...],
    descs_tuple: Tuple[jnp.ndarray, ...],
    scores_tuple: Tuple[jnp.ndarray, ...],
    valid_tuple: Tuple[jnp.ndarray, ...],
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    max_num_features: int,
    use_scale_key: bool,
    keep_mode: Optional[str] = None,
    grid_cols: int = 16,
    grid_rows: int = 12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scale, border-filter, and compact all SIFT octaves on GPU in ONE fused kernel."""
    mode = keep_mode if keep_mode is not None else ("scale" if use_scale_key else "contrast")
    return _compact_sift_octaves_impl(
        kpts_tuple,
        descs_tuple,
        scores_tuple,
        valid_tuple,
        orig_w,
        orig_h,
        scale_x,
        scale_y,
        margin_x,
        margin_y,
        first_octave_scale,
        max_num_features,
        mode,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
    )


@pallax_jit(
    static_argnames=("max_num_features", "use_scale_key", "keep_mode", "grid_cols", "grid_rows"),
)
def _compact_sift_octaves_batch_jax(
    kpts_tuple: Tuple[jnp.ndarray, ...],
    descs_tuple: Tuple[jnp.ndarray, ...],
    scores_tuple: Tuple[jnp.ndarray, ...],
    valid_tuple: Tuple[jnp.ndarray, ...],
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    max_num_features: int,
    use_scale_key: bool,
    keep_mode: Optional[str] = None,
    grid_cols: int = 16,
    grid_rows: int = 12,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched ``jax.vmap`` version of ``_compact_sift_octaves_single_jax`` across ``N`` images."""
    mode = keep_mode if keep_mode is not None else ("scale" if use_scale_key else "contrast")
    return jax.vmap(
        lambda kt, dt, st, vt, ow, oh, sx, sy, mx, my: _compact_sift_octaves_impl(
            kt,
            dt,
            st,
            vt,
            ow,
            oh,
            sx,
            sy,
            mx,
            my,
            first_octave_scale,
            max_num_features,
            mode,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
        )
    )(kpts_tuple, descs_tuple, scores_tuple, valid_tuple, orig_w, orig_h, scale_x, scale_y, margin_x, margin_y)


def _sift_octave_caps(h_in: int, w_in: int, cfg: SiftConfig) -> Tuple[int, ...]:
    """Compute exact per-octave candidate caps matching ``_enqueue_sift_octaves`` stopping rules."""
    upsample_2x = cfg.first_octave == -1
    oh = h_in * 2 if upsample_2x else h_in
    ow = w_in * 2 if upsample_2x else w_in
    max_cand_per_oct = (
        max(2048, cfg.max_num_features * 2)
        if cfg.keep_mode == "spatial_grid"
        else max(512, cfg.max_num_features)
    )
    caps: List[int] = []
    for oct_idx in range(cfg.num_octaves):
        if oh < 2 * cfg.border_margin + 8 or ow < 2 * cfg.border_margin + 8:
            break
        caps.append(max(256, max_cand_per_oct // (2 ** oct_idx)))
        oh = (oh + 1) // 2
        ow = (ow + 1) // 2
    return tuple(caps)


def _extract_sift_fused_impl(
    img: jnp.ndarray,
    sigma_base: jnp.ndarray,
    peak_threshold: jnp.ndarray,
    edge_threshold: jnp.ndarray,
    dsp_min_scale: jnp.ndarray,
    dsp_max_scale: jnp.ndarray,
    w_init: jnp.ndarray,
    w_table: jnp.ndarray,
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    upsample_2x: bool,
    octave_resolution: int,
    oct_caps: Tuple[int, ...],
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
    max_num_features: int,
    keep_mode: str,
    grid_cols: int,
    grid_rows: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-JIT base blur + all SIFT octaves + GPU compaction (eliminates 6+ Python dispatches)."""
    cur_base = _prepare_sift_base_impl(img, upsample_2x, w_init)
    kpts_list = []
    descs_list = []
    scores_list = []
    valid_list = []
    for oct_max_cand in oct_caps:
        kp_o, ds_o, sc_o, vl_o, next_base = _build_and_extract_octave_impl(
            cur_base,
            sigma_base,
            peak_threshold,
            edge_threshold,
            dsp_min_scale,
            dsp_max_scale,
            w_table,
            octave_resolution,
            oct_max_cand,
            border_margin,
            root_sift,
            upright,
            dsp_num_scales,
        )
        kpts_list.append(kp_o)
        descs_list.append(ds_o)
        scores_list.append(sc_o)
        valid_list.append(vl_o)
        cur_base = next_base
    return _compact_sift_octaves_impl(
        tuple(kpts_list),
        tuple(descs_list),
        tuple(scores_list),
        tuple(valid_list),
        orig_w,
        orig_h,
        scale_x,
        scale_y,
        margin_x,
        margin_y,
        first_octave_scale,
        max_num_features,
        keep_mode,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
    )


@pallax_jit(
    static_argnames=(
        "upsample_2x",
        "octave_resolution",
        "oct_caps",
        "border_margin",
        "root_sift",
        "upright",
        "dsp_num_scales",
        "max_num_features",
        "keep_mode",
        "grid_cols",
        "grid_rows",
    ),
)
def _extract_sift_compact_single_jax(
    img: jnp.ndarray,
    sigma_base: jnp.ndarray,
    peak_threshold: jnp.ndarray,
    edge_threshold: jnp.ndarray,
    dsp_min_scale: jnp.ndarray,
    dsp_max_scale: jnp.ndarray,
    w_init: jnp.ndarray,
    w_table: jnp.ndarray,
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    upsample_2x: bool,
    octave_resolution: int,
    oct_caps: Tuple[int, ...],
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
    max_num_features: int,
    keep_mode: str,
    grid_cols: int,
    grid_rows: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-launch fused SIFT extraction + GPU compaction for one image."""
    return _extract_sift_fused_impl(
        img,
        sigma_base,
        peak_threshold,
        edge_threshold,
        dsp_min_scale,
        dsp_max_scale,
        w_init,
        w_table,
        orig_w,
        orig_h,
        scale_x,
        scale_y,
        margin_x,
        margin_y,
        first_octave_scale,
        upsample_2x,
        octave_resolution,
        oct_caps,
        border_margin,
        root_sift,
        upright,
        dsp_num_scales,
        max_num_features,
        keep_mode,
        grid_cols,
        grid_rows,
    )


@pallax_jit(
    static_argnames=(
        "upsample_2x",
        "octave_resolution",
        "oct_caps",
        "border_margin",
        "root_sift",
        "upright",
        "dsp_num_scales",
        "max_num_features",
        "keep_mode",
        "grid_cols",
        "grid_rows",
    ),
)
def _extract_sift_compact_batch_jax(
    imgs: jnp.ndarray,
    sigma_base: jnp.ndarray,
    peak_threshold: jnp.ndarray,
    edge_threshold: jnp.ndarray,
    dsp_min_scale: jnp.ndarray,
    dsp_max_scale: jnp.ndarray,
    w_init: jnp.ndarray,
    w_table: jnp.ndarray,
    orig_w: jnp.ndarray,
    orig_h: jnp.ndarray,
    scale_x: jnp.ndarray,
    scale_y: jnp.ndarray,
    margin_x: jnp.ndarray,
    margin_y: jnp.ndarray,
    first_octave_scale: jnp.ndarray,
    upsample_2x: bool,
    octave_resolution: int,
    oct_caps: Tuple[int, ...],
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
    max_num_features: int,
    keep_mode: str,
    grid_cols: int,
    grid_rows: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Single-launch ``jax.vmap`` fused SIFT extraction + GPU compaction across ``N`` images."""
    return jax.vmap(
        lambda im, ow, oh, sx, sy, mx, my: _extract_sift_fused_impl(
            im,
            sigma_base,
            peak_threshold,
            edge_threshold,
            dsp_min_scale,
            dsp_max_scale,
            w_init,
            w_table,
            ow,
            oh,
            sx,
            sy,
            mx,
            my,
            first_octave_scale,
            upsample_2x,
            octave_resolution,
            oct_caps,
            border_margin,
            root_sift,
            upright,
            dsp_num_scales,
            max_num_features,
            keep_mode,
            grid_cols,
            grid_rows,
        )
    )(imgs, orig_w, orig_h, scale_x, scale_y, margin_x, margin_y)


@pallax_jit(static_argnames=("pad_h", "pad_w"))
def _sanitize_and_pad_gray_jax(img: jnp.ndarray, pad_h: int, pad_w: int) -> jnp.ndarray:
    """On-device float32 NaN sanitization + optional edge bucket padding (2D or 3D batch)."""
    x = jnp.nan_to_num(img.astype(jnp.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if pad_h > 0 or pad_w > 0:
        if x.ndim == 2:
            x = jnp.pad(x, ((0, pad_h), (0, pad_w)), mode="edge")
        else:
            x = jnp.pad(x, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    return x


def _use_sift_gpu_pad() -> bool:
    try:
        return jax.devices()[0].platform == "gpu"
    except Exception:
        return False


def _sift_pad_bucket_dim(size: int, align: int = 64) -> int:
    """Round image dimension up to a shared multiple so nearby resolutions reuse compiled kernels."""
    return ((int(size) + align - 1) // align) * align


def enqueue_sift_from_gray(
    gray: np.ndarray | jax.Array,
    config: SiftConfig | None = None,
    orig_size: Tuple[int, int] | None = None,
    mask: Optional[np.ndarray] = None,
):
    """Asynchronously enqueue all SIFT octaves for one image onto GPU without host sync.

    Accepts either host ``np.ndarray`` or device-resident ``jax.Array`` (zero D2H round-trip).
    On GPU, edge-pads dimensions to a 64-px bucket so slightly different resolutions
    (e.g. 779x519 vs 780x520) share one compiled XLA/Mosaic binary while filtering out
    any keypoints detected inside the padded border region.
    """
    cfg = config or SiftConfig()
    is_jax = isinstance(gray, jax.Array)
    if is_jax:
        ndim = int(gray.ndim)
        shape = tuple(int(s) for s in gray.shape)
    else:
        gray_arr = np.asarray(gray, dtype=np.float32)
        ndim = int(gray_arr.ndim)
        shape = tuple(int(s) for s in gray_arr.shape)

    if ndim != 2 or shape[0] <= 0 or shape[1] <= 0:
        orig_w, orig_h = orig_size if orig_size is not None else (
            shape[1] if ndim >= 2 else 0,
            shape[0] if ndim >= 1 else 0,
        )
        return ("empty", int(orig_w), int(orig_h))

    h_in, w_in = shape[0], shape[1]
    orig_w, orig_h = orig_size if orig_size is not None else (w_in, h_in)
    scale_x = orig_w / float(w_in)
    scale_y = orig_h / float(h_in)

    use_pad = _use_sift_gpu_pad()
    h_pad = _sift_pad_bucket_dim(h_in, align=64) if use_pad else h_in
    w_pad = _sift_pad_bucket_dim(w_in, align=64) if use_pad else w_in

    if is_jax:
        img = _sanitize_and_pad_gray_jax(gray, h_pad - h_in, w_pad - w_in)
    else:
        if not (np.isfinite(float(gray_arr.min())) and np.isfinite(float(gray_arr.max()))):
            gray_arr = np.nan_to_num(gray_arr, nan=0.0, posinf=1.0, neginf=0.0)
        if h_pad != h_in or w_pad != w_in:
            gray_in = np.empty((h_pad, w_pad), dtype=np.float32)
            gray_in[:h_in, :w_in] = gray_arr
            if w_pad > w_in:
                gray_in[:h_in, w_in:] = gray_arr[:, -1:]
            if h_pad > h_in:
                gray_in[h_in:, :] = gray_in[h_in - 1 : h_in, :]
        else:
            gray_in = gray_arr
        img = jnp.asarray(gray_in, dtype=jnp.float32)

    keep_mode = str(getattr(cfg, "keep_mode", "contrast")).lower()
    oct_caps = _sift_octave_caps(h_pad, w_pad, cfg)
    if mask is None and keep_mode in ("contrast", "scale", "spatial_grid") and oct_caps:
        upsample_2x = cfg.first_octave == -1
        w_init_np, w_table_np = _cached_sift_blur_tables(
            float(cfg.sigma_base), float(cfg.assumed_blur), int(cfg.octave_resolution), upsample_2x
        )
        margin_mult = 0.5 if upsample_2x else 1.0
        dsp_scales = max(2, int(cfg.dsp_num_scales)) if cfg.domain_size_pooling else 1
        compact = _extract_sift_compact_single_jax(
            img,
            np.float32(cfg.sigma_base),
            np.float32(cfg.peak_threshold),
            np.float32(cfg.edge_threshold),
            np.float32(cfg.dsp_min_scale),
            np.float32(cfg.dsp_max_scale),
            w_init_np,
            w_table_np,
            np.float32(orig_w),
            np.float32(orig_h),
            np.float32(scale_x),
            np.float32(scale_y),
            np.float32(float(cfg.border_margin) * scale_x * margin_mult),
            np.float32(float(cfg.border_margin) * scale_y * margin_mult),
            np.float32(2.0 ** int(cfg.first_octave)),
            upsample_2x,
            int(cfg.octave_resolution),
            oct_caps,
            int(cfg.border_margin),
            bool(cfg.root_sift),
            bool(cfg.upright),
            dsp_scales,
            int(cfg.max_num_features),
            keep_mode,
            int(getattr(cfg, "spatial_grid_cols", 16)),
            int(getattr(cfg, "spatial_grid_rows", 12)),
        )
        return ("compact", compact, orig_w, orig_h)

    pending_octaves = _enqueue_sift_octaves(img, cfg)
    return pending_octaves, cfg, orig_w, orig_h, scale_x, scale_y, mask


def _select_keypoints_spatial_grid(
    kpts: np.ndarray,
    scores: np.ndarray,
    orig_w: int,
    orig_h: int,
    max_num_features: int,
    grid_cols: int = 16,
    grid_rows: int = 12,
) -> np.ndarray:
    """Balanced round-robin spatial grid quota so low-contrast walls aren't starved by sharp edges."""
    n = int(kpts.shape[0])
    if n <= max_num_features:
        return np.arange(n, dtype=np.int32)
    gc = max(1, int(grid_cols))
    gr = max(1, int(grid_rows))
    cx = np.clip((kpts[:, 0] * (gc / float(max(orig_w, 1)))).astype(np.int32), 0, gc - 1)
    cy = np.clip((kpts[:, 1] * (gr / float(max(orig_h, 1)))).astype(np.int32), 0, gr - 1)
    cell_id = cy * gc + cx

    ord_cell = np.lexsort((-scores, cell_id))
    sorted_cells = cell_id[ord_cell]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = sorted_cells[1:] != sorted_cells[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, n))
    ranks = np.arange(n, dtype=np.int32) - np.repeat(starts, counts)

    # Pick lowest within-cell rank first (round-robin across occupied cells), breaking ties by cell/score
    pick_order = np.lexsort((-scores[ord_cell], sorted_cells, ranks))
    chosen = ord_cell[pick_order[:max_num_features]]
    return np.asarray(chosen, dtype=np.int32)


def keypoints_in_mask(kpts: np.ndarray, mask: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
    if kpts.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    mask_arr = np.asarray(mask)
    if mask_arr.ndim < 2 or mask_arr.shape[0] == 0 or mask_arr.shape[1] == 0:
        return np.zeros((kpts.shape[0],), dtype=bool)
    mask_2d = np.any(mask_arr > 0, axis=-1) if mask_arr.ndim >= 3 else (mask_arr > 0)
    mh, mw = mask_2d.shape[:2]
    finite_xy = np.isfinite(kpts[:, 0]) & np.isfinite(kpts[:, 1])
    x_safe = np.where(finite_xy, kpts[:, 0], 0.0)
    y_safe = np.where(finite_xy, kpts[:, 1], 0.0)
    mx = np.clip(np.round(x_safe * mw / max(orig_w, 1)).astype(np.int32), 0, mw - 1)
    my = np.clip(np.round(y_safe * mh / max(orig_h, 1)).astype(np.int32), 0, mh - 1)
    return finite_xy & mask_2d[my, mx]


def finalize_sift_from_pending(state) -> ImageFeatures:
    """Read back asynchronously queued SIFT octave futures and finalize keypoints."""
    if isinstance(state, tuple) and len(state) == 3 and state[0] == "empty":
        _, orig_w, orig_h = state
        return ImageFeatures(
            keypoints=np.zeros((0, 4), dtype=np.float32),
            descriptors=np.zeros((0, 128), dtype=np.float32),
            responses=np.zeros((0,), dtype=np.float32),
            width=orig_w,
            height=orig_h,
        )

    if isinstance(state, tuple) and len(state) == 4 and state[0] == "compact":
        _, compact, orig_w, orig_h = state
        kpts_np, descs_np, scores_np, n_valid_np = jax.device_get(compact)
        n_keep = int(n_valid_np)
        if n_keep <= 0:
            return ImageFeatures(
                keypoints=np.zeros((0, 4), dtype=np.float32),
                descriptors=np.zeros((0, 128), dtype=np.float32),
                responses=np.zeros((0,), dtype=np.float32),
                width=orig_w,
                height=orig_h,
            )
        kp_c = np.ascontiguousarray(kpts_np[:n_keep], dtype=np.float32)
        ds_c = np.ascontiguousarray(descs_np[:n_keep], dtype=np.float32)
        sc_c = np.ascontiguousarray(scores_np[:n_keep], dtype=np.float32)
        if not (
            np.isfinite(float(kp_c.min()))
            and np.isfinite(float(kp_c.max()))
            and np.isfinite(float(ds_c.min()))
            and np.isfinite(float(ds_c.max()))
            and np.isfinite(float(sc_c.min()))
            and np.isfinite(float(sc_c.max()))
        ):
            fin = np.all(np.isfinite(kp_c), axis=-1) & np.all(np.isfinite(ds_c), axis=-1) & np.isfinite(sc_c)
            kp_c, ds_c, sc_c = kp_c[fin], ds_c[fin], sc_c[fin]
        return ImageFeatures(
            keypoints=kp_c,
            descriptors=ds_c,
            responses=sc_c,
            width=orig_w,
            height=orig_h,
        )

    pending_octaves, cfg, orig_w, orig_h, scale_x, scale_y, mask = state
    all_kpts: List[np.ndarray] = []
    all_descs: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []

    host_octs = jax.device_get(
        [(kpts_oct, descs_oct, scores_oct, valid_oct) for _oi, kpts_oct, descs_oct, scores_oct, valid_oct in pending_octaves]
    )
    for (oct_idx, *_), (kpts_oct, descs_oct, scores_oct, valid_oct) in zip(pending_octaves, host_octs):
        valid_np = np.asarray(valid_oct, dtype=bool)
        if np.any(valid_np):
            kp = np.array(kpts_oct, copy=True)[valid_np]
            ds = np.asarray(descs_oct)[valid_np]
            sc = np.asarray(scores_oct)[valid_np]

            oct_scale = 2.0 ** (oct_idx + cfg.first_octave)
            kp[:, 0] = (kp[:, 0] + 0.5) * oct_scale * scale_x
            kp[:, 1] = (kp[:, 1] + 0.5) * oct_scale * scale_y
            kp[:, 2] = kp[:, 2] * oct_scale * 0.5 * (scale_x + scale_y)

            all_kpts.append(kp.astype(np.float32))
            all_descs.append(ds.astype(np.float32))
            all_scores.append(sc.astype(np.float32))

    if not all_kpts:
        return ImageFeatures(
            keypoints=np.zeros((0, 4), dtype=np.float32),
            descriptors=np.zeros((0, 128), dtype=np.float32),
            responses=np.zeros((0,), dtype=np.float32),
            width=orig_w,
            height=orig_h,
        )

    kpts = np.concatenate(all_kpts, axis=0)
    descs = np.concatenate(all_descs, axis=0)
    scores = np.concatenate(all_scores, axis=0)

    # Reject non-finite features and keypoints detected inside bucket-padded border margins
    if kpts.shape[0] > 0:
        margin_x = float(cfg.border_margin) * scale_x * (0.5 if cfg.first_octave == -1 else 1.0)
        margin_y = float(cfg.border_margin) * scale_y * (0.5 if cfg.first_octave == -1 else 1.0)
        in_orig = (
            np.all(np.isfinite(kpts), axis=-1)
            & np.all(np.isfinite(descs), axis=-1)
            & np.isfinite(scores)
            & (kpts[:, 0] >= 0.0)
            & (kpts[:, 0] <= float(orig_w) - margin_x)
            & (kpts[:, 1] >= 0.0)
            & (kpts[:, 1] <= float(orig_h) - margin_y)
        )
        if not np.all(in_orig):
            kpts, descs, scores = kpts[in_orig], descs[in_orig], scores[in_orig]

    # Optional binary mask filtering (COLMAP mask_path: non-zero pixels kept)
    if mask is not None and kpts.shape[0] > 0:
        keep = keypoints_in_mask(kpts, mask, orig_w, orig_h)
        kpts, descs, scores = kpts[keep], descs[keep], scores[keep]

    if kpts.shape[0] > cfg.max_num_features:
        keep_mode = str(getattr(cfg, "keep_mode", "contrast")).lower()
        if keep_mode == "spatial_grid":
            order = _select_keypoints_spatial_grid(
                kpts,
                scores,
                orig_w,
                orig_h,
                cfg.max_num_features,
                grid_cols=int(getattr(cfg, "spatial_grid_cols", 16)),
                grid_rows=int(getattr(cfg, "spatial_grid_rows", 12)),
            )
        elif keep_mode == "scale":
            order = np.argsort(-kpts[:, 2])[: cfg.max_num_features]
        else:
            order = np.argsort(-scores)[: cfg.max_num_features]
        kpts = kpts[order]
        descs = descs[order]
        scores = scores[order]

    return ImageFeatures(
        keypoints=kpts,
        descriptors=descs,
        responses=scores,
        width=orig_w,
        height=orig_h,
    )


class SiftQueue:
    """Overlap single-image GPU SIFT dispatch with host readback (4-slot async pipeline)."""

    def __init__(self, config: SiftConfig, emit: Callable[[int, ImageFeatures], None]):
        self.config = config
        self.emit = emit
        self._pending = deque()

    def submit(self, image_id: int, gray: np.ndarray, orig_size: Tuple[int, int], mask=None) -> None:
        state = enqueue_sift_from_gray(gray, self.config, orig_size, mask)
        self._pending.append((image_id, state))
        if len(self._pending) >= 4:
            self._collect_one()

    def _collect_one(self) -> None:
        image_id, state = self._pending.popleft()
        self.emit(image_id, finalize_sift_from_pending(state))

    def flush(self) -> None:
        while self._pending:
            self._collect_one()


def extract_sift_from_gray(
    gray: np.ndarray,
    config: SiftConfig | None = None,
    orig_size: Tuple[int, int] | None = None,
    mask: Optional[np.ndarray] = None,
) -> ImageFeatures:
    """Extract SIFT / RootSIFT / DSP-SIFT features from a float32 ``[0, 1]`` grayscale image on GPU."""
    return finalize_sift_from_pending(
        enqueue_sift_from_gray(gray, config=config, orig_size=orig_size, mask=mask)
    )


@pallax_jit(static_argnames=("upsample_2x",))
def _prepare_sift_base_batch_jax(
    imgs: jnp.ndarray,
    upsample_2x: bool,
    w_init: jnp.ndarray,
) -> jnp.ndarray:
    """Batched ``jax.vmap`` SIFT base-octave preparation across ``(N, H, W)`` images."""
    return jax.vmap(lambda im: _prepare_sift_base_impl(im, upsample_2x, w_init))(imgs)


@pallax_jit(
    static_argnames=(
        "octave_resolution",
        "max_candidates",
        "border_margin",
        "root_sift",
        "upright",
        "dsp_num_scales",
    ),
)
def _build_and_extract_octave_batch_jax(
    cur_bases: jnp.ndarray,
    sigma_base: float,
    peak_threshold: float,
    edge_threshold: float,
    dsp_min_scale: float,
    dsp_max_scale: float,
    w_table: jnp.ndarray,
    octave_resolution: int,
    max_candidates: int,
    border_margin: int,
    root_sift: bool,
    upright: bool,
    dsp_num_scales: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Batched ``jax.vmap`` GPU SIFT octave builder + extractor (single dispatch for N images!)."""
    return jax.vmap(
        lambda b: _build_and_extract_octave_impl(
            b,
            sigma_base,
            peak_threshold,
            edge_threshold,
            dsp_min_scale,
            dsp_max_scale,
            w_table,
            octave_resolution,
            max_candidates,
            border_margin,
            root_sift,
            upright,
            dsp_num_scales,
        )
    )(cur_bases)


def _enqueue_sift_octaves(img: jnp.ndarray, cfg: SiftConfig):
    """Use identical scale-space parameters and stopping rules for single and batched SIFT."""
    S = int(cfg.octave_resolution)
    upsample_2x = cfg.first_octave == -1
    w_init_np, w_table_np = _cached_sift_blur_tables(
        float(cfg.sigma_base), float(cfg.assumed_blur), S, upsample_2x
    )
    img_sh = getattr(img, "sharding", None)
    if img_sh is not None and hasattr(img_sh, "mesh"):
        from jax.sharding import NamedSharding, PartitionSpec

        w_init_j, w_table_j = jax.device_put(
            (w_init_np, w_table_np), NamedSharding(img_sh.mesh, PartitionSpec())
        )
    else:
        w_init_j, w_table_j = jax.device_put((w_init_np, w_table_np))

    prepare = _prepare_sift_base_batch_jax if img.ndim == 3 else _prepare_sift_base_jax
    extract = _build_and_extract_octave_batch_jax if img.ndim == 3 else _build_and_extract_octave_jax
    cur_base = prepare(img, upsample_2x, w_init_j)
    max_cand_per_oct = (
        max(2048, cfg.max_num_features * 2)
        if cfg.keep_mode == "spatial_grid"
        else max(512, cfg.max_num_features)
    )
    dsp_scales = max(2, int(cfg.dsp_num_scales)) if cfg.domain_size_pooling else 1

    pending_octaves = []
    for oct_idx in range(cfg.num_octaves):
        oh, ow = cur_base.shape[-2:]
        if oh < 2 * cfg.border_margin + 8 or ow < 2 * cfg.border_margin + 8:
            break
        oct_max_cand = max(256, max_cand_per_oct // (2 ** oct_idx))
        kpts_oct, descs_oct, scores_oct, valid_oct, next_base = extract(
            cur_base,
            float(cfg.sigma_base),
            float(cfg.peak_threshold),
            float(cfg.edge_threshold),
            float(cfg.dsp_min_scale),
            float(cfg.dsp_max_scale),
            w_table_j,
            S,
            oct_max_cand,
            cfg.border_margin,
            cfg.root_sift,
            cfg.upright,
            dsp_scales,
        )
        pending_octaves.append((oct_idx, kpts_oct, descs_oct, scores_oct, valid_oct))
        cur_base = next_base
    return pending_octaves


def extract_sift_batch_gpu(
    grays: Sequence[np.ndarray | jax.Array] | jax.Array,
    config: SiftConfig | None = None,
    orig_sizes: Optional[List[Tuple[int, int]]] = None,
    masks: Optional[List[Optional[np.ndarray]]] = None,
    sharding=None,
) -> List[ImageFeatures]:
    """Extract SIFT/DSP-SIFT across a batch of same-resolution images in ONE ``jax.vmap`` GPU pipeline.

    Accepts either a sequence of host/device 2D grayscale images or a device-resident 3D
    ``jax.Array`` of shape ``(N, H, W)`` (zero D2H round-trip). Optionally accepts a JAX
    ``NamedSharding`` (from ``pallax.kernels.distributed``) for SPMD multi-GPU sharding.
    """
    cfg = config or SiftConfig()
    is_batched_jax = isinstance(grays, jax.Array)
    if is_batched_jax:
        if grays.ndim != 3 or int(grays.shape[0]) == 0:
            if grays.ndim == 2:
                return [
                    extract_sift_from_gray(
                        grays,
                        config=cfg,
                        orig_size=orig_sizes[0] if orig_sizes else None,
                        mask=masks[0] if masks else None,
                    )
                ]
            return []
        N, h_in, w_in = int(grays.shape[0]), int(grays.shape[1]), int(grays.shape[2])
        if h_in <= 0 or w_in <= 0:
            sizes_empty = orig_sizes if orig_sizes is not None else [(w_in, h_in)] * N
            return [
                ImageFeatures(
                    keypoints=np.zeros((0, 4), dtype=np.float32),
                    descriptors=np.zeros((0, 128), dtype=np.float32),
                    responses=np.zeros((0,), dtype=np.float32),
                    width=int(ow),
                    height=int(oh),
                )
                for ow, oh in sizes_empty
            ]
        sizes = orig_sizes if orig_sizes is not None else [(w_in, h_in)] * N
        mask_list = masks if masks is not None else [None] * N
        use_pad = _use_sift_gpu_pad()
        h_pad = _sift_pad_bucket_dim(h_in, align=64) if use_pad else h_in
        w_pad = _sift_pad_bucket_dim(w_in, align=64) if use_pad else w_in
        imgs_j = _sanitize_and_pad_gray_jax(grays, h_pad - h_in, w_pad - w_in)
        if sharding is not None:
            n_dev = len(sharding.mesh.devices.flat)
            rem = N % n_dev
            if rem != 0:
                imgs_j = jnp.concatenate([imgs_j, jnp.repeat(imgs_j[-1:], n_dev - rem, axis=0)], axis=0)
            imgs_j = jax.device_put(imgs_j, sharding)
    else:
        if not grays:
            return []
        N = len(grays)
        mask_list = masks if masks is not None else [None] * N
        all_jax = all(isinstance(g, jax.Array) for g in grays)
        if all_jax:
            shapes = [tuple(int(s) for s in g.shape) for g in grays]
            first_shape = shapes[0]
            sizes = (
                orig_sizes
                if orig_sizes is not None
                else [(sh[1] if len(sh) >= 2 else 0, sh[0] if len(sh) >= 1 else 0) for sh in shapes]
            )
            if (
                len(first_shape) != 2
                or first_shape[0] <= 0
                or first_shape[1] <= 0
                or any(sh != first_shape for sh in shapes)
            ):
                return [
                    extract_sift_from_gray(g, config=cfg, orig_size=sz, mask=mk)
                    for g, sz, mk in zip(grays, sizes, mask_list)
                ]
            h_in, w_in = first_shape
            use_pad = _use_sift_gpu_pad()
            h_pad = _sift_pad_bucket_dim(h_in, align=64) if use_pad else h_in
            w_pad = _sift_pad_bucket_dim(w_in, align=64) if use_pad else w_in
            imgs_j = _sanitize_and_pad_gray_jax(jnp.stack(grays, axis=0), h_pad - h_in, w_pad - w_in)
            if sharding is not None:
                n_dev = len(sharding.mesh.devices.flat)
                rem = N % n_dev
                if rem != 0:
                    imgs_j = jnp.concatenate([imgs_j, jnp.repeat(imgs_j[-1:], n_dev - rem, axis=0)], axis=0)
                imgs_j = jax.device_put(imgs_j, sharding)
        else:
            np_grays = [np.asarray(g, dtype=np.float32) for g in grays]
            first_shape = np_grays[0].shape
            sizes = (
                orig_sizes
                if orig_sizes is not None
                else [
                    (
                        int(g.shape[1]) if g.ndim >= 2 else 0,
                        int(g.shape[0]) if g.ndim >= 1 else 0,
                    )
                    for g in np_grays
                ]
            )
            if (
                len(first_shape) != 2
                or first_shape[0] <= 0
                or first_shape[1] <= 0
                or any(g.shape != first_shape for g in np_grays)
            ):
                return [
                    extract_sift_from_gray(g, config=cfg, orig_size=sz, mask=mk)
                    for g, sz, mk in zip(np_grays, sizes, mask_list)
                ]
            h_in, w_in = int(first_shape[0]), int(first_shape[1])
            arr = np.stack(np_grays, axis=0)
            if not (np.isfinite(float(arr.min())) and np.isfinite(float(arr.max()))):
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
            use_pad = _use_sift_gpu_pad()
            h_pad = _sift_pad_bucket_dim(h_in, align=64) if use_pad else h_in
            w_pad = _sift_pad_bucket_dim(w_in, align=64) if use_pad else w_in
            if h_pad != h_in or w_pad != w_in:
                padded = np.empty((arr.shape[0], h_pad, w_pad), dtype=np.float32)
                padded[:, :h_in, :w_in] = arr
                if w_pad > w_in:
                    padded[:, :h_in, w_in:] = arr[:, :, -1:]
                if h_pad > h_in:
                    padded[:, h_in:, :] = padded[:, h_in - 1 : h_in, :]
                arr = padded
            if sharding is not None:
                n_dev = len(sharding.mesh.devices.flat)
                rem = N % n_dev
                if rem != 0:
                    pad_n = n_dev - rem
                    arr = np.concatenate([arr, np.repeat(arr[-1:], pad_n, axis=0)], axis=0)
                imgs_j = jax.device_put(arr, sharding)
            else:
                imgs_j = jnp.asarray(arr, dtype=jnp.float32)

    keep_mode = str(getattr(cfg, "keep_mode", "contrast")).lower()
    oct_caps = _sift_octave_caps(h_pad, w_pad, cfg)
    if all(m is None for m in mask_list) and keep_mode in ("contrast", "scale", "spatial_grid") and oct_caps:
        N_pad = int(imgs_j.shape[0])
        ow_arr = np.array([sizes[min(i, N - 1)][0] for i in range(N_pad)], dtype=np.float32)
        oh_arr = np.array([sizes[min(i, N - 1)][1] for i in range(N_pad)], dtype=np.float32)
        sx_arr = ow_arr / np.float32(w_in)
        sy_arr = oh_arr / np.float32(h_in)
        upsample_2x = cfg.first_octave == -1
        margin_mult = np.float32(0.5 if upsample_2x else 1.0)
        mx_arr = np.float32(cfg.border_margin) * sx_arr * margin_mult
        my_arr = np.float32(cfg.border_margin) * sy_arr * margin_mult
        w_init_np, w_table_np = _cached_sift_blur_tables(
            float(cfg.sigma_base), float(cfg.assumed_blur), int(cfg.octave_resolution), upsample_2x
        )
        if sharding is not None:
            from jax.sharding import NamedSharding, PartitionSpec

            rep = NamedSharding(sharding.mesh, PartitionSpec())
            ow_j, oh_j, sx_j, sy_j, mx_j, my_j = jax.device_put(
                (ow_arr, oh_arr, sx_arr, sy_arr, mx_arr, my_arr), sharding
            )
            w_init_j, w_table_j = jax.device_put((w_init_np, w_table_np), rep)
        else:
            ow_j, oh_j, sx_j, sy_j, mx_j, my_j, w_init_j, w_table_j = jax.device_put(
                (ow_arr, oh_arr, sx_arr, sy_arr, mx_arr, my_arr, w_init_np, w_table_np)
            )
        dsp_scales = max(2, int(cfg.dsp_num_scales)) if cfg.domain_size_pooling else 1
        k_b, d_b, s_b, n_b = jax.device_get(
            _extract_sift_compact_batch_jax(
                imgs_j,
                np.float32(cfg.sigma_base),
                np.float32(cfg.peak_threshold),
                np.float32(cfg.edge_threshold),
                np.float32(cfg.dsp_min_scale),
                np.float32(cfg.dsp_max_scale),
                w_init_j,
                w_table_j,
                ow_j,
                oh_j,
                sx_j,
                sy_j,
                mx_j,
                my_j,
                np.float32(2.0 ** int(cfg.first_octave)),
                upsample_2x,
                int(cfg.octave_resolution),
                oct_caps,
                int(cfg.border_margin),
                bool(cfg.root_sift),
                bool(cfg.upright),
                dsp_scales,
                int(cfg.max_num_features),
                keep_mode,
                int(getattr(cfg, "spatial_grid_cols", 16)),
                int(getattr(cfg, "spatial_grid_rows", 12)),
            )
        )
        out_c: List[ImageFeatures] = []
        for i in range(N):
            orig_w, orig_h = sizes[i]
            n_keep = int(n_b[i])
            if n_keep <= 0:
                out_c.append(
                    ImageFeatures(
                        keypoints=np.zeros((0, 4), dtype=np.float32),
                        descriptors=np.zeros((0, 128), dtype=np.float32),
                        responses=np.zeros((0,), dtype=np.float32),
                        width=orig_w,
                        height=orig_h,
                    )
                )
            else:
                out_c.append(
                    ImageFeatures(
                        keypoints=np.ascontiguousarray(k_b[i, :n_keep], dtype=np.float32),
                        descriptors=np.ascontiguousarray(d_b[i, :n_keep], dtype=np.float32),
                        responses=np.ascontiguousarray(s_b[i, :n_keep], dtype=np.float32),
                        width=orig_w,
                        height=orig_h,
                    )
                )
        return out_c

    oct_results = _enqueue_sift_octaves(imgs_j, cfg)
    oct_host = jax.device_get([(k_b, d_b, s_b, v_b) for _oi, k_b, d_b, s_b, v_b in oct_results])
    oct_np = [
        (
            oct_results[idx][0],
            np.array(k_b, copy=True)[:N],
            np.asarray(d_b)[:N],
            np.asarray(s_b)[:N],
            np.asarray(v_b, dtype=bool)[:N],
        )
        for idx, (k_b, d_b, s_b, v_b) in enumerate(oct_host)
    ]

    out: List[ImageFeatures] = []
    for i in range(N):
        orig_w, orig_h = sizes[i]
        scale_x = orig_w / float(w_in)
        scale_y = orig_h / float(h_in)
        pending_i = [(oi, kb[i], db[i], sb[i], vb[i]) for oi, kb, db, sb, vb in oct_np]
        out.append(
            finalize_sift_from_pending((pending_i, cfg, orig_w, orig_h, scale_x, scale_y, mask_list[i]))
        )
    return out


def extract_sift_from_file(
    image_path: str,
    config: SiftConfig | None = None,
    mask_path: Optional[str] = None,
) -> ImageFeatures:
    """Load an image file (and optional binary mask) and extract SIFT/DSP-SIFT features on GPU."""
    cfg = config or SiftConfig()
    gray, _rgb, orig_w, orig_h, _sx, _sy = load_image_gray_rgb(
        image_path, max_image_size=cfg.max_image_size
    )
    mask_arr: Optional[np.ndarray] = None
    if mask_path is not None:
        mask_arr = decode_mask_opencv(mask_path)
    return extract_sift_from_gray(gray, config=cfg, orig_size=(orig_w, orig_h), mask=mask_arr)

"""Flax NNX pretrained SuperPoint keypoint & descriptor extractor.

Implements the 4-stage VGG encoder, 65-channel dustbin keypoint decoder,
8x8 pixel shuffle + 2-pass NMS, and coarse descriptor head as a composable
``flax.nnx.Module`` (:class:`SuperPoint`) with FP16 Tensor Core acceleration.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.kernels.buckets import bucket_size
from pallax.config import SuperPointLightGlueConfig
from pallax.features.sift import ImageFeatures, keypoints_in_mask
from pallax.nn.checkpoints import download_hf_safetensors_model, load_model_dir_tensors
from pallax.nn.ops import (
    TCConv2d,
    fast_nnx_split,
    gpu_fp16_tc_available,
    grid_sample_hwc_zero,
    is_jax_array,
    iter_async_device_get,
    iter_padded_chunks,
    l2_normalize,
    max_pool_2x2_nhwc,
    nnx_apply_jit,
    nnx_call,
    normalize_float_unit_range_host,
    rgb_to_gray_jax,
    simple_nms_2d,
    stage_module_to_device,
)

try:
    import cv2  # type: ignore

    _HAS_OPENCV = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAS_OPENCV = False


def sample_superpoint_descriptors(
    kpts_xy: jax.Array,   # (N, 2) float32 [x, y] in resized image pixels
    desc_map: jax.Array,  # (H_c, W_c, D) float32 L2-normalized coarse descriptor map
    scale: int = 8,
) -> jax.Array:
    """Exact HuggingFace ``SuperPointDescriptorDecoder._sample_descriptors`` (``align_corners=True``)."""
    h_c, w_c, _d = desc_map.shape
    s = float(scale)
    u_scale = float(w_c - 1) if w_c > 1 else 0.0
    v_scale = float(h_c - 1) if h_c > 1 else 0.0
    u = ((kpts_xy[:, 0].astype(jnp.float32) - jnp.float32(s * 0.5 - 0.5)) / jnp.float32(max(w_c * s - s * 0.5 - 0.5, 1.0))) * jnp.float32(u_scale)
    v = ((kpts_xy[:, 1].astype(jnp.float32) - jnp.float32(s * 0.5 - 0.5)) / jnp.float32(max(h_c * s - s * 0.5 - 0.5, 1.0))) * jnp.float32(v_scale)
    d = grid_sample_hwc_zero(desc_map.astype(jnp.float32), u, v)
    return l2_normalize(d, axis=-1, eps=1e-12)


_sample_superpoint_s8 = partial(sample_superpoint_descriptors, scale=8)
_sample_superpoint_jit = jax.jit(_sample_superpoint_s8)
_sample_superpoint_batch_jit = jax.jit(jax.vmap(_sample_superpoint_s8, in_axes=(0, 0)))


@partial(jax.jit, static_argnames=("th", "tw"))
def _preprocess_gray_for_superpoint_jax(img: jax.Array, th: int, tw: int) -> jax.Array:
    """On-device grayscale conversion, sanitization, and resize to ``(th, tw)`` float32 ``[0, 1]``."""
    g = rgb_to_gray_jax(img, owner="SuperPoint")
    h0, w0 = int(g.shape[0]), int(g.shape[1])
    if th != h0 or tw != w0:
        g = jax.image.resize(g, (th, tw), method="linear", antialias=(th < h0 or tw < w0))
        g = jnp.clip(g, jnp.float32(0.0), jnp.float32(1.0))
    return g


@partial(jax.jit, static_argnames=("graphdef", "border", "max_k", "subpixel_refine"))
def _superpoint_extract_fused_jit(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    gray_bhw: jax.Array,
    keypoint_threshold: jax.Array,
    *,
    border: int,
    max_k: int,
    subpixel_refine: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-kernel SuperPoint forward + border removal + top-K + subpixel + descriptor sampling."""
    model = nnx.merge(graphdef, state)
    nms_sc, raw_sc, dm = model.forward_with_raw_scores(gray_bhw)
    B, H, W = nms_sc.shape
    b = max(0, int(border))
    if b > 0:
        ym = (jnp.arange(H, dtype=jnp.int32) >= jnp.int32(b)) & (
            jnp.arange(H, dtype=jnp.int32) < jnp.int32(H - b)
        )
        xm = (jnp.arange(W, dtype=jnp.int32) >= jnp.int32(b)) & (
            jnp.arange(W, dtype=jnp.int32) < jnp.int32(W - b)
        )
        sc = jnp.where(ym[None, :, None] & xm[None, None, :], nms_sc, jnp.float32(0.0))
    else:
        sc = nms_sc

    valid_map = sc > keypoint_threshold.astype(jnp.float32)
    masked_sc = jnp.where(valid_map, sc, jnp.float32(-jnp.inf))
    k_eff = min(max(1, int(max_k)), H * W)
    top_vals, top_flat = jax.lax.top_k(masked_sc.reshape(B, H * W), k_eff)
    top_valid = jnp.isfinite(top_vals)
    ys = (top_flat // jnp.int32(W)).astype(jnp.int32)
    xs = (top_flat % jnp.int32(W)).astype(jnp.int32)

    if subpixel_refine:
        b_idx = jnp.arange(B, dtype=jnp.int32)[:, None]
        ok = (ys > 0) & (ys < H - 1) & (xs > 0) & (xs < W - 1)
        yi = jnp.clip(ys, 1, max(H - 2, 0))
        xi = jnp.clip(xs, 1, max(W - 2, 0))
        c = raw_sc[b_idx, yi, xi]
        xl = raw_sc[b_idx, yi, jnp.clip(xi - 1, 0, W - 1)]
        xr = raw_sc[b_idx, yi, jnp.clip(xi + 1, 0, W - 1)]
        yu = raw_sc[b_idx, jnp.clip(yi - 1, 0, H - 1), xi]
        yd = raw_sc[b_idx, jnp.clip(yi + 1, 0, H - 1), xi]
        dx_d = xl - jnp.float32(2.0) * c + xr
        dy_d = yu - jnp.float32(2.0) * c + yd
        dx_ok = dx_d < jnp.float32(-1e-9)
        dy_ok = dy_d < jnp.float32(-1e-9)
        dx = jnp.where(
            dx_ok,
            jnp.float32(0.5) * (xl - xr) / jnp.where(dx_ok, dx_d, jnp.float32(-1.0)),
            jnp.float32(0.0),
        )
        dy = jnp.where(
            dy_ok,
            jnp.float32(0.5) * (yu - yd) / jnp.where(dy_ok, dy_d, jnp.float32(-1.0)),
            jnp.float32(0.0),
        )
        xf = jnp.where(
            ok,
            xs.astype(jnp.float32) + jnp.clip(dx, jnp.float32(-0.5), jnp.float32(0.5)),
            xs.astype(jnp.float32),
        )
        yf = jnp.where(
            ok,
            ys.astype(jnp.float32) + jnp.clip(dy, jnp.float32(-0.5), jnp.float32(0.5)),
            ys.astype(jnp.float32),
        )
    else:
        xf = xs.astype(jnp.float32)
        yf = ys.astype(jnp.float32)

    kpts_xy = jnp.stack([xf, yf], axis=-1)
    descs = jax.vmap(_sample_superpoint_s8, in_axes=(0, 0))(kpts_xy, dm)
    safe_vals = jnp.where(top_valid, top_vals, jnp.float32(0.0))
    return kpts_xy, safe_vals, top_valid, descs


class SuperPointConvBlock(nnx.Module):
    """Two-layer 3x3 SAME ReLU conv block used in the SuperPoint VGG encoder."""

    def __init__(self, conv_a: TCConv2d, conv_b: TCConv2d) -> None:
        self.conv_a = conv_a
        self.conv_b = conv_b

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.nn.relu(self.conv_b(jax.nn.relu(self.conv_a(x))))


class SuperPoint(nnx.Module):
    """Flax NNX SuperPoint keypoint heatmap and coarse descriptor network."""

    def __init__(
        self,
        encoder: Sequence[SuperPointConvBlock],
        score_a: TCConv2d,
        score_b: TCConv2d,
        desc_a: TCConv2d,
        desc_b: TCConv2d,
        *,
        nms_radius: int = 4,
    ) -> None:
        self.encoder = nnx.List(encoder)
        self.score_a = score_a
        self.score_b = score_b
        self.desc_a = desc_a
        self.desc_b = desc_b
        self.nms_radius = int(nms_radius)

    def forward_with_raw_scores(self, gray_bhw: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Return ``(nms_scores (B, H, W), raw_scores (B, H, W), coarse_desc_map (B, H/8, W/8, D))``."""
        x = gray_bhw[:, :, :, None].astype(jnp.float32)
        for i, block in enumerate(self.encoder):
            x = block(x)
            if i < 3:
                x = max_pool_2x2_nhwc(x)

        sc = self.score_b(jax.nn.relu(self.score_a(x)))
        sc = jax.nn.softmax(sc.astype(jnp.float32), axis=-1)[:, :, :, :-1]
        B, hc, wc, _ = sc.shape
        raw_sc = jnp.transpose(sc.reshape(B, hc, wc, 8, 8), (0, 1, 3, 2, 4)).reshape(B, hc * 8, wc * 8)
        nms_sc = simple_nms_2d(raw_sc, self.nms_radius)

        dm = l2_normalize(self.desc_b(jax.nn.relu(self.desc_a(x))).astype(jnp.float32), axis=-1, eps=1e-12)
        return nms_sc, raw_sc, dm

    def __call__(self, gray_bhw: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Return ``(scores (B, H, W), coarse_desc_map (B, H/8, W/8, D))``."""
        nms_sc, _raw_sc, dm = self.forward_with_raw_scores(gray_bhw)
        return nms_sc, dm

    @classmethod
    def from_state_dict(
        cls,
        tensors: Dict[str, np.ndarray],
        *,
        nms_radius: int = 4,
        use_fp16_tc: bool = False,
    ) -> "SuperPoint":
        prefix = "keypoint_detector." if "keypoint_detector.encoder.conv_blocks.0.conv_a.weight" in tensors else ""

        def _conv(name: str) -> TCConv2d:
            return TCConv2d.from_pytorch(
                tensors[f"{prefix}{name}.weight"],
                tensors[f"{prefix}{name}.bias"],
                pad="SAME",
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )

        encoder = [
            SuperPointConvBlock(
                _conv(f"encoder.conv_blocks.{i}.conv_a"),
                _conv(f"encoder.conv_blocks.{i}.conv_b"),
            )
            for i in range(4)
        ]
        model = cls(
            encoder=encoder,
            score_a=_conv("keypoint_decoder.conv_score_a"),
            score_b=_conv("keypoint_decoder.conv_score_b"),
            desc_a=_conv("descriptor_decoder.conv_descriptor_a"),
            desc_b=_conv("descriptor_decoder.conv_descriptor_b"),
            nms_radius=nms_radius,
        )
        return stage_module_to_device(model)


def _superpoint_target_hw(h0: int, w0: int, max_image_size: int) -> Tuple[int, int]:
    scale = min(1.0, float(max_image_size) / float(max(h0, w0))) if max_image_size > 0 else 1.0
    tw = max(8, (int(round(w0 * scale)) // 8) * 8)
    th = max(8, (int(round(h0 * scale)) // 8) * 8)
    return th, tw


def _preprocess_gray_for_superpoint(img: np.ndarray, max_image_size: int = 1600) -> Tuple[np.ndarray, float, float]:
    """Resize preserving aspect ratio to multiples of 8 -> ``(H_r, W_r)`` float32 in ``[0, 1]``."""
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3) or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D or 3D image for SuperPoint, got shape {arr.shape}")
    orig_dtype = arr.dtype
    is_uint8 = orig_dtype == np.uint8
    if arr.ndim == 3:
        if arr.shape[2] == 1:
            gray = arr[:, :, 0]
        else:
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.shape[2] != 3:
                raise ValueError(f"Unsupported channel count {arr.shape[2]} for SuperPoint")
            if _HAS_OPENCV and is_uint8:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                af = arr.astype(np.float32, copy=False)
                gray = 0.299 * af[:, :, 0] + 0.587 * af[:, :, 1] + 0.114 * af[:, :, 2]
    else:
        gray = arr

    h0, w0 = int(gray.shape[0]), int(gray.shape[1])
    scale = min(1.0, float(max_image_size) / float(max(h0, w0))) if max_image_size > 0 else 1.0
    th, tw = _superpoint_target_hw(h0, w0, max_image_size)

    g_f32 = normalize_float_unit_range_host(gray, orig_dtype)
    if tw != w0 or th != h0:
        if _HAS_OPENCV:
            g_f32 = cv2.resize(g_f32, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        else:
            g_u8 = np.clip(np.round(g_f32 * 255.0), 0, 255).astype(np.uint8)
            g_f32 = np.asarray(Image.fromarray(g_u8).resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    return np.ascontiguousarray(g_f32, dtype=np.float32), float(w0) / float(tw), float(h0) / float(th)


def _subpixel_refine_parabolic(scores: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Optional 3x3 parabolic subpixel peak refinement on dense keypoint heatmap."""
    h, w = scores.shape
    ok = (ys > 0) & (ys < h - 1) & (xs > 0) & (xs < w - 1)
    xf, yf = xs.astype(np.float32).copy(), ys.astype(np.float32).copy()
    if not np.any(ok):
        return xf, yf
    yi, xi = ys[ok], xs[ok]
    c = scores[yi, xi]
    xl, xr = scores[yi, xi - 1], scores[yi, xi + 1]
    yu, yd = scores[yi - 1, xi], scores[yi + 1, xi]
    dx_d, dy_d = xl - 2.0 * c + xr, yu - 2.0 * c + yd
    dx_ok = dx_d < -1e-9
    dy_ok = dy_d < -1e-9
    dx = np.where(dx_ok, 0.5 * (xl - xr) / np.where(dx_ok, dx_d, -1.0), 0.0)
    dy = np.where(dy_ok, 0.5 * (yu - yd) / np.where(dy_ok, dy_d, -1.0), 0.0)
    xf[ok] = xi.astype(np.float32) + np.clip(dx, -0.5, 0.5)
    yf[ok] = yi.astype(np.float32) + np.clip(dy, -0.5, 0.5)
    return xf, yf


class SuperPointJAX:
    """High-level inference extractor wrapping Flax NNX :class:`SuperPoint`."""

    def __init__(
        self,
        config: Optional[SuperPointLightGlueConfig] = None,
        *,
        model_dir: Optional[str | Path] = None,
        tensors: Optional[Dict[str, np.ndarray]] = None,
        model: Optional[SuperPoint] = None,
    ) -> None:
        self.cfg = config or SuperPointLightGlueConfig(enabled=True)
        if model is not None:
            self.model = model
            self.use_fp16_tc = bool(getattr(model.score_a, "use_fp16_tc", False))
        else:
            self.use_fp16_tc = bool(self.cfg.use_fp16_tc and gpu_fp16_tc_available())
            if tensors is None:
                if model_dir is not None:
                    tensors = load_model_dir_tensors(Path(model_dir))
                else:
                    _hf_cfg, mdir = download_hf_safetensors_model(
                        self.cfg.model_name, cache_dir=self.cfg.cache_dir, hf_token=self.cfg.hf_token
                    )
                    tensors = load_model_dir_tensors(mdir)
            self.model = SuperPoint.from_state_dict(
                tensors, nms_radius=int(self.cfg.nms_radius), use_fp16_tc=self.use_fp16_tc
            )

    @property
    def _state(self):
        return nnx.state(self.model)

    def _forward_jit(self, state: nnx.State, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
        return nnx_apply_jit(nnx.graphdef(self.model), state, x)

    def _forward_raw_jit(self, state: nnx.State, x: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        return nnx_apply_jit(nnx.graphdef(self.model), state, x, method_name="forward_with_raw_scores")

    def _select_keypoints_cpu(
        self,
        score_map: np.ndarray,
        sx: float,
        sy: float,
        orig_w: int,
        orig_h: int,
        mask: Optional[np.ndarray] = None,
        raw_score_map: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sc = score_map.copy()
        b = max(0, int(self.cfg.border_removal_distance))
        if b > 0:
            sc[:b, :] = 0.0
            sc[-b:, :] = 0.0
            sc[:, :b] = 0.0
            sc[:, -b:] = 0.0

        ys, xs = np.nonzero(sc > float(self.cfg.keypoint_threshold))
        if ys.size == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        vals = sc[ys, xs].astype(np.float32)

        if mask is not None and mask.size > 0:
            cand_xy = np.stack([xs.astype(np.float32) * float(sx), ys.astype(np.float32) * float(sy)], axis=-1)
            keep_m = keypoints_in_mask(cand_xy, mask, orig_w, orig_h)
            ys, xs, vals = ys[keep_m], xs[keep_m], vals[keep_m]
            if ys.size == 0:
                return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        max_k = int(self.cfg.max_num_keypoints)
        if max_k > 0 and ys.size > max_k:
            top = np.argpartition(-vals, max_k)[:max_k]
            top = top[np.argsort(-vals[top])]
            ys, xs, vals = ys[top], xs[top], vals[top]
        else:
            order = np.argsort(-vals)
            ys, xs, vals = ys[order], xs[order], vals[order]

        refine_src = raw_score_map if raw_score_map is not None else score_map
        xf, yf = (
            _subpixel_refine_parabolic(refine_src, ys, xs)
            if self.cfg.subpixel_refine
            else (xs.astype(np.float32), ys.astype(np.float32))
        )
        kpts_resized = np.stack([xf, yf], axis=-1).astype(np.float32)
        kpts_orig = np.stack(
            [
                xf * float(sx),
                yf * float(sy),
                np.full((xf.shape[0],), float(0.5 * (sx + sy)), dtype=np.float32),
                np.zeros((xf.shape[0],), dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        return kpts_resized, kpts_orig, vals

    def _finalize_one(
        self,
        score_map: np.ndarray,
        desc_map_j: jnp.ndarray,
        sx: float,
        sy: float,
        orig_w: int,
        orig_h: int,
        mask: Optional[np.ndarray] = None,
        raw_score_map: Optional[np.ndarray] = None,
    ) -> ImageFeatures:
        desc_dim = int(desc_map_j.shape[-1])
        kpts_resized, kpts_orig, vals = self._select_keypoints_cpu(
            score_map, sx, sy, orig_w, orig_h, mask=mask, raw_score_map=raw_score_map
        )
        n_k = int(kpts_resized.shape[0])
        if n_k == 0:
            return ImageFeatures(
                keypoints=np.zeros((0, 4), dtype=np.float32),
                descriptors=np.zeros((0, desc_dim), dtype=np.float32),
                responses=np.zeros((0,), dtype=np.float32),
                width=int(orig_w),
                height=int(orig_h),
            )
        b_k = bucket_size(n_k, min_bucket=256)
        k_pad = np.zeros((b_k, 2), dtype=np.float32)
        k_pad[:n_k] = kpts_resized
        descs_h = jax.device_get(_sample_superpoint_jit(jax.device_put(k_pad), desc_map_j))
        descs = np.asarray(descs_h, dtype=np.float32)[:n_k]
        return ImageFeatures(keypoints=kpts_orig, descriptors=descs, responses=vals, width=int(orig_w), height=int(orig_h))

    def forward_preprocessed(self, gray_bhw: np.ndarray | jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.asarray(gray_bhw, dtype=jnp.float32)
        if x.ndim == 2:
            x = x[None, :, :]
        return nnx_call(self.model, x)

    def _preprocess_one_any(self, img: np.ndarray | jax.Array) -> Tuple[np.ndarray | jax.Array, int, int]:
        if is_jax_array(img):
            if img.size == 0 or img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
                raise ValueError(f"Expected non-empty 2D or 3D image for SuperPoint, got shape {img.shape}")
            h0, w0 = int(img.shape[0]), int(img.shape[1])
            th, tw = _superpoint_target_hw(h0, w0, self.cfg.max_image_size)
            return _preprocess_gray_for_superpoint_jax(img, th, tw), th, tw
        g_pre, _sx, _sy = _preprocess_gray_for_superpoint(img, max_image_size=self.cfg.max_image_size)
        return g_pre, int(g_pre.shape[0]), int(g_pre.shape[1])

    def extract(
        self,
        img: np.ndarray | jax.Array,
        *,
        orig_size: Optional[Tuple[int, int]] = None,
        mask: Optional[np.ndarray] = None,
    ) -> ImageFeatures:
        return self.extract_batch(
            [img],
            orig_sizes=[orig_size] if orig_size is not None else None,
            masks=[mask] if mask is not None else None,
            batch_size=1,
        )[0]

    def extract_batch(
        self,
        imgs: Sequence[np.ndarray | jax.Array],
        *,
        orig_sizes: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        batch_size: int = 4,
    ) -> List[ImageFeatures]:
        """Extract SuperPoint features with fused GPU selection/sampling and 2-deep async pipelining."""
        if not imgs:
            return []
        bs = max(1, int(batch_size))
        desc_dim = int(self.model.desc_b.kernel[...].shape[-1])
        groups: Dict[Tuple[int, int], List[Tuple[int, np.ndarray | jax.Array, float, float, int, int, Optional[np.ndarray]]]] = {}
        for idx, im in enumerate(imgs):
            osize = orig_sizes[idx] if orig_sizes is not None else None
            ow, oh = (int(osize[0]), int(osize[1])) if osize is not None else (int(im.shape[1]), int(im.shape[0]))
            mk = masks[idx] if masks is not None else None
            g_pre, th, tw = self._preprocess_one_any(im)
            groups.setdefault((th, tw), []).append(
                (idx, g_pre, float(ow) / float(tw), float(oh) / float(th), ow, oh, mk)
            )

        out: List[Optional[ImageFeatures]] = [None] * len(imgs)
        max_k_cfg = int(self.cfg.max_num_keypoints)
        if max_k_cfg == 0:
            for items in groups.values():
                for orig_idx, _gp, _sx, _sy, ow, oh, _mk in items:
                    out[orig_idx] = ImageFeatures(
                        keypoints=np.zeros((0, 4), dtype=np.float32),
                        descriptors=np.zeros((0, desc_dim), dtype=np.float32),
                        responses=np.zeros((0,), dtype=np.float32),
                        width=int(ow),
                        height=int(oh),
                    )
            return [o for o in out if o is not None]

        graphdef, state = fast_nnx_split(self.model)
        has_any_mask = masks is not None and any(m is not None and m.size > 0 for m in masks)
        use_fused_gpu = (not has_any_mask) and max_k_cfg > 0

        def _stack_chunk(pad_items: Sequence[Tuple[int, np.ndarray | jax.Array, float, float, int, int, Optional[np.ndarray]]]) -> jax.Array:
            if any(is_jax_array(it[1]) for it in pad_items):
                return jnp.stack([jnp.asarray(it[1], dtype=jnp.float32) for it in pad_items], axis=0)
            return jax.device_put(np.stack([it[1] for it in pad_items], axis=0))

        if use_fused_gpu:
            th_arr = np.float32(self.cfg.keypoint_threshold)
            border = max(0, int(self.cfg.border_removal_distance))
            subpix = bool(self.cfg.subpixel_refine)

            def _enqueue_fused():
                for _hw, items in groups.items():
                    for chunk, pad_items, real_n in iter_padded_chunks(items, bs):
                        x_j = _stack_chunk(pad_items)
                        dev_out = _superpoint_extract_fused_jit(
                            graphdef,
                            state,
                            x_j,
                            th_arr,
                            border=border,
                            max_k=max_k_cfg,
                            subpixel_refine=subpix,
                        )
                        yield (chunk, real_n), dev_out

            for (chunk, real_n), host_out in iter_async_device_get(_enqueue_fused(), prefetch=2):
                kpts_np_b = np.asarray(host_out[0], dtype=np.float32)[:real_n]
                vals_np_b = np.asarray(host_out[1], dtype=np.float32)[:real_n]
                valid_np_b = np.asarray(host_out[2], dtype=bool)[:real_n]
                descs_np_b = np.asarray(host_out[3], dtype=np.float32)[:real_n]
                for k, (orig_idx, _gp, sx, sy, ow, oh, _mk) in enumerate(chunk):
                    v_mask = valid_np_b[k]
                    nk = int(np.sum(v_mask))
                    if nk == 0:
                        out[orig_idx] = ImageFeatures(
                            keypoints=np.zeros((0, 4), dtype=np.float32),
                            descriptors=np.zeros((0, desc_dim), dtype=np.float32),
                            responses=np.zeros((0,), dtype=np.float32),
                            width=int(ow),
                            height=int(oh),
                        )
                        continue
                    xy = kpts_np_b[k, v_mask]
                    kpts_orig = np.stack(
                        [
                            xy[:, 0] * float(sx),
                            xy[:, 1] * float(sy),
                            np.full((nk,), float(0.5 * (sx + sy)), dtype=np.float32),
                            np.zeros((nk,), dtype=np.float32),
                        ],
                        axis=-1,
                    ).astype(np.float32)
                    out[orig_idx] = ImageFeatures(
                        keypoints=kpts_orig,
                        descriptors=np.ascontiguousarray(descs_np_b[k, v_mask], dtype=np.float32),
                        responses=np.ascontiguousarray(vals_np_b[k, v_mask], dtype=np.float32),
                        width=int(ow),
                        height=int(oh),
                    )
            return [o for o in out if o is not None]

        # Masked or unbounded-keypoint fallback path
        for _hw, items in groups.items():
            for chunk, pad_items, real_n in iter_padded_chunks(items, bs):
                eff_bs = len(pad_items)
                x_j = _stack_chunk(pad_items)
                if self.cfg.subpixel_refine:
                    sc_b, raw_b, dm_b = nnx_apply_jit(graphdef, state, x_j, method_name="forward_with_raw_scores")
                    sc_h, raw_h = jax.device_get((sc_b, raw_b))
                    sc_np = np.asarray(sc_h, dtype=np.float32)[:real_n]
                    raw_np = np.asarray(raw_h, dtype=np.float32)[:real_n]
                else:
                    sc_b, dm_b = nnx_apply_jit(graphdef, state, x_j)
                    sc_h = jax.device_get(sc_b)
                    sc_np = np.asarray(sc_h, dtype=np.float32)[:real_n]
                    raw_np = None
                sels = [
                    self._select_keypoints_cpu(
                        sc_np[k], sx, sy, ow, oh, mask=mk, raw_score_map=(raw_np[k] if raw_np is not None else None)
                    )
                    for k, (_orig_idx, _gp, sx, sy, ow, oh, mk) in enumerate(chunk)
                ]
                max_k = max((int(s[0].shape[0]) for s in sels), default=0)
                if max_k == 0:
                    for orig_idx, _gp, _sx, _sy, ow, oh, _mk in chunk:
                        out[orig_idx] = ImageFeatures(
                            keypoints=np.zeros((0, 4), dtype=np.float32),
                            descriptors=np.zeros((0, desc_dim), dtype=np.float32),
                            responses=np.zeros((0,), dtype=np.float32),
                            width=int(ow),
                            height=int(oh),
                        )
                    continue
                b_k = bucket_size(max_k, min_bucket=256)
                k_pad_b = np.zeros((eff_bs, b_k, 2), dtype=np.float32)
                for k, (k_res, _k_orig, _vals) in enumerate(sels):
                    nk = int(k_res.shape[0])
                    if nk > 0:
                        k_pad_b[k, :nk] = k_res
                desc_b_h = jax.device_get(_sample_superpoint_batch_jit(jax.device_put(k_pad_b), dm_b))
                desc_b_np = np.asarray(desc_b_h, dtype=np.float32)[:real_n]
                for k, (orig_idx, _gp, _sx, _sy, ow, oh, _mk) in enumerate(chunk):
                    _k_res, k_orig, vals = sels[k]
                    nk = int(k_orig.shape[0])
                    out[orig_idx] = ImageFeatures(
                        keypoints=k_orig if nk > 0 else np.zeros((0, 4), dtype=np.float32),
                        descriptors=desc_b_np[k, :nk] if nk > 0 else np.zeros((0, desc_dim), dtype=np.float32),
                        responses=vals if nk > 0 else np.zeros((0,), dtype=np.float32),
                        width=int(ow),
                        height=int(oh),
                    )
        return [o for o in out if o is not None]


SuperPointExtractor = SuperPointJAX

__all__ = [
    "SuperPoint",
    "SuperPointConvBlock",
    "SuperPointExtractor",
    "SuperPointJAX",
    "sample_superpoint_descriptors",
]

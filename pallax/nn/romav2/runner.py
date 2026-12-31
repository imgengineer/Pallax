"""High-level batched inference runner & on-device correspondence sampling for RoMa v2."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import RoMaV2Config
from pallax.nn.checkpoints import default_cache_dir, download_cached_file, load_pytorch_checkpoint_numpy
from pallax.nn.ops import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    fast_nnx_split,
    gpu_fp16_tc_available,
    is_jax_array,
    iter_async_device_get,
    iter_padded_chunks,
    normalize_float_unit_range_jax,
    normalize_rgb_host,
    normalize_rgb_jax,
    preprocess_rgb_batch_imagenet_jax,
    select_spatial_grid_topk_jax,
)
from pallax.nn.romav2.modules import RoMaV2
from pallax.nn.romav2.spec import (
    ROMAV2_CHECKPOINT_URL,
    ROMAV2_SETTINGS,
    bhwc_grid_sample_zero_jax,
)


@dataclass
class RoMaV2CachedImage:
    """Cached per-image DINOv3 + VGG19_BN features (computed ONCE per image for O(N) encoding)."""

    f0: np.ndarray            # (Hp, Wp, D) float16/float32
    f1: np.ndarray            # (Hp, Wp, D) float16/float32
    global_desc: np.ndarray   # (2*D,) float32 L2-normalized DINOv3 global retrieval vector
    v1_lr: np.ndarray         # (H_lr, W_lr, 64)
    v2_lr: np.ndarray         # (H_lr/2, W_lr/2, 128)
    v4_lr: np.ndarray         # (H_lr/4, W_lr/4, 256)
    orig_w: int
    orig_h: int
    v1_hr: Optional[np.ndarray] = None
    v2_hr: Optional[np.ndarray] = None
    v4_hr: Optional[np.ndarray] = None
    dev_entry: Optional[Tuple[jax.Array, ...]] = None


def _preprocess_rgb_batch_nhwc_gpu(rgb_bhwc: jax.Array, H_out: int, W_out: int) -> jax.Array:
    """On-GPU uint8/float -> float32 [0,1] -> bicubic antialias resize -> ImageNet normalize."""
    return preprocess_rgb_batch_imagenet_jax(rgb_bhwc, H_out, W_out)


def _preprocess_rgb_inline(rgb_bhwc: jax.Array, out_h: int, out_w: int) -> jax.Array:
    """Inline (non-nested-JIT) image normalization + bicubic resize + ImageNet standardization."""
    arr = normalize_float_unit_range_jax(rgb_bhwc)
    B = arr.shape[0]
    if arr.shape[1] != out_h or arr.shape[2] != out_w:
        arr = jax.image.resize(arr, (B, out_h, out_w, 3), method="bicubic", antialias=True)
        arr = jnp.clip(arr, jnp.float32(0.0), jnp.float32(1.0))
    mean = jnp.asarray(IMAGENET_MEAN, dtype=jnp.float32)[None, None, None, :]
    std = jnp.asarray(IMAGENET_STD, dtype=jnp.float32)[None, None, None, :]
    return (arr - mean) / std


def _prepare_rgb_host_for_gpu(rgb_uint8_or_f32: np.ndarray) -> np.ndarray:
    """Keep uint8 RGB compact for 4x smaller H2D transfer; normalize non-uint8/gray/RGBA cleanly."""
    return normalize_rgb_host(rgb_uint8_or_f32, owner="RoMaV2", keep_uint8=True)


def _prepare_rgb_any_for_gpu(rgb: np.ndarray | jax.Array) -> jax.Array:
    """Normalize host NumPy or on-device ``jax.Array`` to a batched ``(1, H, W, 3)`` device array."""
    if is_jax_array(rgb):
        return normalize_rgb_jax(rgb, owner="RoMaV2", keep_uint8=True)[None]
    return jax.device_put(_prepare_rgb_host_for_gpu(rgb)[None])


def _bicubic_resize_imagenet_nhwc(
    rgb_uint8_or_f32: np.ndarray | jax.Array, H_out: int, W_out: int
) -> jnp.ndarray:
    """Exact ``PIL.Image.BICUBIC`` (antialias=True) resize + ImageNet normalization (on GPU)."""
    return _preprocess_rgb_batch_nhwc_gpu(_prepare_rgb_any_for_gpu(rgb_uint8_or_f32), int(H_out), int(W_out))


@partial(jax.jit, static_argnames=("dino_gd", "vgg_gd", "out_h", "out_w", "store_fp16", "is_preproc"))
def _romav2_encode_lr_jit(
    dino_gd: nnx.GraphDef,
    dino_st: nnx.State,
    vgg_gd: nnx.GraphDef,
    vgg_st: nnx.State,
    img_in: jax.Array,
    *,
    out_h: int,
    out_w: int,
    store_fp16: bool,
    is_preproc: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-kernel fused preprocess + DINOv3 + VGG19_BN + target-dtype cast (splits only DINO+VGG)."""
    img_lr = img_in if is_preproc else _preprocess_rgb_inline(img_in, out_h, out_w)
    f0, f1, gdesc = nnx.merge(dino_gd, dino_st)(img_lr)
    v1, v2, v4 = nnx.merge(vgg_gd, vgg_st)(img_lr)
    dt = jnp.float16 if store_fp16 else jnp.float32
    return (
        f0.astype(dt),
        f1.astype(dt),
        gdesc.astype(jnp.float32),
        v1.astype(dt),
        v2.astype(dt),
        v4.astype(dt),
    )


@partial(jax.jit, static_argnames=("vgg_gd", "out_h", "out_w", "store_fp16", "is_preproc"))
def _romav2_encode_hr_jit(
    vgg_gd: nnx.GraphDef,
    vgg_st: nnx.State,
    img_in: jax.Array,
    *,
    out_h: int,
    out_w: int,
    store_fp16: bool,
    is_preproc: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Single-kernel fused HR preprocess + VGG19_BN + target-dtype cast (splits only VGG)."""
    img_hr = img_in if is_preproc else _preprocess_rgb_inline(img_in, out_h, out_w)
    h1, h2, h4 = nnx.merge(vgg_gd, vgg_st)(img_hr)
    dt = jnp.float16 if store_fp16 else jnp.float32
    return h1.astype(dt), h2.astype(dt), h4.astype(dt)


@partial(jax.jit, static_argnames=("matcher_gd", "ref_gd", "bidirectional", "include_coarse"))
def _romav2_match_lr_jit(
    matcher_gd: nnx.GraphDef,
    matcher_st: nnx.State,
    ref_gd: nnx.GraphDef,
    ref_st: nnx.State,
    f0_A: jax.Array,
    f1_A: jax.Array,
    f0_B: jax.Array,
    f1_B: jax.Array,
    v4_A: jax.Array,
    v2_A: jax.Array,
    v1_A: jax.Array,
    v4_B: jax.Array,
    v2_B: jax.Array,
    v1_B: jax.Array,
    *,
    bidirectional: bool,
    include_coarse: bool,
) -> Tuple[Any, ...]:
    """Single-kernel fused MatchTransformer + DPT + LR ConvRefiner pyramid + sigmoid overlap."""
    matcher = nnx.merge(matcher_gd, matcher_st)
    refiner = nnx.merge(ref_gd, ref_st)
    cw_ab, cc_ab, cw_ba, cc_ba = matcher(f0_A, f1_A, f0_B, f1_B, bidir=bidirectional)
    w_ab, c_ab = refiner(cw_ab, cc_ab, v4_A, v2_A, v1_A, v4_B, v2_B, v1_B, zero_out_precision_at_4=False)
    ov_ab = jax.nn.sigmoid(c_ab[..., 0].astype(jnp.float32))
    if bidirectional:
        assert cw_ba is not None and cc_ba is not None
        w_ba, c_ba = refiner(cw_ba, cc_ba, v4_B, v2_B, v1_B, v4_A, v2_A, v1_A, zero_out_precision_at_4=False)
        ov_ba = jax.nn.sigmoid(c_ba[..., 0].astype(jnp.float32))
    else:
        w_ba = c_ba = ov_ba = None
    if include_coarse:
        return w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab
    return w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba


@partial(jax.jit, static_argnames=("ref_gd", "bidirectional"))
def _romav2_refine_hr_jit(
    ref_gd: nnx.GraphDef,
    ref_st: nnx.State,
    w_ab: jax.Array,
    c_ab: jax.Array,
    w_ba: Optional[jax.Array],
    c_ba: Optional[jax.Array],
    h4_A: jax.Array,
    h2_A: jax.Array,
    h1_A: jax.Array,
    h4_B: jax.Array,
    h2_B: jax.Array,
    h1_B: jax.Array,
    *,
    bidirectional: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array], Optional[jax.Array]]:
    """Single-kernel fused HR ConvRefiner pyramid (AB + optional BA) with precision reset at scale 4."""
    refiner = nnx.merge(ref_gd, ref_st)
    w_ab_hr, c_ab_hr = refiner(w_ab, c_ab, h4_A, h2_A, h1_A, h4_B, h2_B, h1_B, zero_out_precision_at_4=True)
    ov_ab_hr = jax.nn.sigmoid(c_ab_hr[..., 0].astype(jnp.float32))
    if bidirectional:
        assert w_ba is not None and c_ba is not None
        w_ba_hr, c_ba_hr = refiner(w_ba, c_ba, h4_B, h2_B, h1_B, h4_A, h2_A, h1_A, zero_out_precision_at_4=True)
        ov_ba_hr = jax.nn.sigmoid(c_ba_hr[..., 0].astype(jnp.float32))
        return w_ab_hr, c_ab_hr, ov_ab_hr, w_ba_hr, c_ba_hr, ov_ba_hr
    return w_ab_hr, c_ab_hr, ov_ab_hr, None, None, None


@jax.jit
def _concat_cached_lr_pair_chunk_jit(
    items_a: Tuple[Tuple[jax.Array, ...], ...],
    items_b: Tuple[Tuple[jax.Array, ...], ...],
) -> Tuple[jax.Array, ...]:
    """Single-kernel concat of B cached ``(1, ...)`` device tuples along axis 0."""
    return tuple(jnp.concatenate([it[i] for it in items_a], axis=0) for i in range(5)) + tuple(
        jnp.concatenate([it[i] for it in items_b], axis=0) for i in range(5)
    )


@jax.jit
def _concat_cached_hr_pair_chunk_jit(
    items_a: Tuple[Tuple[jax.Array, ...], ...],
    items_b: Tuple[Tuple[jax.Array, ...], ...],
) -> Tuple[jax.Array, ...]:
    """Single-kernel concat of B cached ``(1, ...)`` HR device tuples along axis 0."""
    return tuple(jnp.concatenate([it[i] for it in items_a], axis=0) for i in (5, 6, 7)) + tuple(
        jnp.concatenate([it[i] for it in items_b], axis=0) for i in (5, 6, 7)
    )


@partial(jax.jit, static_argnames=("max_matches", "grid_cols", "grid_rows", "has_ba"))
def _sample_stratified_correspondences_batch_jit(
    warp_ab_b: jax.Array,
    ov_ab_b: jax.Array,
    warp_ba_b: Optional[jax.Array],
    owA_b: jax.Array,
    ohA_b: jax.Array,
    owB_b: jax.Array,
    ohB_b: jax.Array,
    cert_th: jax.Array,
    cycle_err_px: jax.Array,
    *,
    max_matches: int,
    grid_cols: int,
    grid_rows: int,
    has_ba: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """On-device cycle-checked spatially stratified correspondence sampling for a batch of pairs."""
    H = int(ov_ab_b.shape[1])
    W = int(ov_ab_b.shape[2])
    wf = jnp.float32(W)
    hf = jnp.float32(H)
    x_grid = (jnp.arange(W, dtype=jnp.float32) + jnp.float32(0.5)) / wf * jnp.float32(2.0) - jnp.float32(1.0)
    y_grid = (jnp.arange(H, dtype=jnp.float32) + jnp.float32(0.5)) / hf * jnp.float32(2.0) - jnp.float32(1.0)
    use_cyc = cycle_err_px > jnp.float32(0.0)

    def _one(w_ab, ov_ab, w_ba, owA, ohA, owB, ohB):
        w_ab_f = w_ab.astype(jnp.float32)
        ov_f = ov_ab.astype(jnp.float32)
        finite_ok = jnp.isfinite(ov_f) & jnp.isfinite(w_ab_f[..., 0]) & jnp.isfinite(w_ab_f[..., 1])
        margin_x = jnp.float32(1.0 / max(W, 1))
        margin_y = jnp.float32(1.0 / max(H, 1))
        in_b = (
            (jnp.abs(w_ab_f[..., 0]) <= jnp.float32(1.0) - margin_x)
            & (jnp.abs(w_ab_f[..., 1]) <= jnp.float32(1.0) - margin_y)
        )
        valid = finite_ok & in_b & (ov_f >= cert_th)
        if has_ba:
            gx = ((w_ab_f[..., 0] + jnp.float32(1.0)) * jnp.float32(0.5)) * wf - jnp.float32(0.5)
            gy = ((w_ab_f[..., 1] + jnp.float32(1.0)) * jnp.float32(0.5)) * hf - jnp.float32(0.5)
            in_remap = (
                (gx >= jnp.float32(0.0))
                & (gx <= jnp.float32(W - 1))
                & (gy >= jnp.float32(0.0))
                & (gy <= jnp.float32(H - 1))
            )
            back = bhwc_grid_sample_zero_jax(w_ba[None].astype(jnp.float32), w_ab_f[None])[0]
            err_px = jnp.hypot(
                (back[..., 0] - x_grid[None, :]) * (owA * jnp.float32(0.5)),
                (back[..., 1] - y_grid[:, None]) * (ohA * jnp.float32(0.5)),
            )
            cyc_ok = in_remap & jnp.isfinite(err_px) & (err_px <= cycle_err_px)
            valid = jnp.where(use_cyc, valid & cyc_ok, valid)

        ys, xs, confs, sel_valid = select_spatial_grid_topk_jax(
            valid,
            ov_f,
            max_k=max_matches,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
        )
        xa = (xs.astype(jnp.float32) + jnp.float32(0.5)) / wf * owA
        ya = (ys.astype(jnp.float32) + jnp.float32(0.5)) / hf * ohA
        w_sel = w_ab_f[ys, xs]
        xb = ((w_sel[:, 0] + jnp.float32(1.0)) * jnp.float32(0.5)) * owB
        yb = ((w_sel[:, 1] + jnp.float32(1.0)) * jnp.float32(0.5)) * ohB
        pts_a = jnp.stack([xa, ya], axis=-1)
        pts_b = jnp.stack([xb, yb], axis=-1)
        return pts_a, pts_b, confs, sel_valid

    in_ba = 0 if has_ba else None
    return jax.vmap(_one, in_axes=(0, 0, in_ba, 0, 0, 0, 0))(
        warp_ab_b, ov_ab_b, warp_ba_b, owA_b, ohA_b, owB_b, ohB_b
    )


class RoMaV2JAX:
    """High-level inference & caching runner wrapping Flax NNX :class:`RoMaV2`."""

    def __init__(
        self,
        config: Optional[RoMaV2Config] = None,
        *,
        state_dict: Optional[Dict[str, np.ndarray]] = None,
        model: Optional[RoMaV2] = None,
    ) -> None:
        self.cfg = config or RoMaV2Config(enabled=True)
        setting = str(self.cfg.setting).lower()
        if setting not in ROMAV2_SETTINGS:
            raise ValueError(
                f"Unknown RoMaV2 setting '{self.cfg.setting}'. Expected one of: {list(ROMAV2_SETTINGS)}"
            )
        self.setting = setting
        self.H_lr, self.W_lr, self.H_hr, self.W_hr, default_bidir = ROMAV2_SETTINGS[setting]
        self.bidirectional = bool(self.cfg.bidirectional or default_bidir)

        if model is not None:
            self.model = model
            self.spec = model.spec
            self.dims = model.spec
            self.use_fp16_tc = bool(model.use_fp16_tc)
            self.layer_idx = model.dino.layer_idx
        else:
            self.use_fp16_tc = bool(self.cfg.use_fp16_tc and gpu_fp16_tc_available())
            if state_dict is None:
                ckpt_path = (
                    Path(self.cfg.weights_path)
                    if self.cfg.weights_path is not None
                    else download_cached_file(
                        ROMAV2_CHECKPOINT_URL,
                        default_cache_dir(self.cfg.cache_dir) / "romav2.0.1.pt",
                        min_bytes=10_000_000,
                    )
                )
                state_dict = load_pytorch_checkpoint_numpy(ckpt_path)

            self.model = RoMaV2.from_state_dict(
                state_dict, bidirectional=self.bidirectional, use_fp16_tc=self.use_fp16_tc
            )
            self.spec = self.model.spec
            self.dims = self.model.spec
            self.layer_idx = self.model.dino.layer_idx

    def _default_pair_batch_size(self, has_hr: bool) -> int:
        if has_hr or max(self.H_lr, self.W_lr) >= 640:
            return 1
        return 2

    def encode_image(
        self,
        rgb: np.ndarray | jax.Array,
        orig_size: Optional[Tuple[int, int]] = None,
        *,
        store_dtype: object = np.float16,
    ) -> RoMaV2CachedImage:
        """Encode one image ONCE into cached DINOv3 + VGG19_BN features via 1 fused GPU kernel."""
        ow, oh = (int(orig_size[0]), int(orig_size[1])) if orig_size is not None else (int(rgb.shape[1]), int(rgb.shape[0]))
        store_fp16 = np.dtype(store_dtype) == np.float16
        raw_j = _prepare_rgb_any_for_gpu(rgb)
        dino_gd, dino_st = fast_nnx_split(self.model.dino)
        vgg_gd, vgg_st = fast_nnx_split(self.model.vgg)
        f0, f1, gdesc, v1, v2, v4 = _romav2_encode_lr_jit(
            dino_gd,
            dino_st,
            vgg_gd,
            vgg_st,
            raw_j,
            out_h=self.H_lr,
            out_w=self.W_lr,
            store_fp16=store_fp16,
            is_preproc=False,
        )

        has_hr = self.H_hr is not None and self.W_hr is not None
        if has_hr:
            assert self.H_hr is not None and self.W_hr is not None
            h1, h2, h4 = _romav2_encode_hr_jit(
                vgg_gd,
                vgg_st,
                raw_j,
                out_h=self.H_hr,
                out_w=self.W_hr,
                store_fp16=store_fp16,
                is_preproc=False,
            )
            f0_h, f1_h, g_h, v1_h, v2_h, v4_h, h1_h, h2_h, h4_h = jax.device_get(
                (f0, f1, gdesc, v1, v2, v4, h1, h2, h4)
            )
            v1_hr = np.asarray(h1_h, dtype=store_dtype)[0]
            v2_hr = np.asarray(h2_h, dtype=store_dtype)[0]
            v4_hr = np.asarray(h4_h, dtype=store_dtype)[0]
        else:
            f0_h, f1_h, g_h, v1_h, v2_h, v4_h = jax.device_get((f0, f1, gdesc, v1, v2, v4))
            v1_hr = v2_hr = v4_hr = None

        return RoMaV2CachedImage(
            f0=np.asarray(f0_h, dtype=store_dtype)[0],
            f1=np.asarray(f1_h, dtype=store_dtype)[0],
            global_desc=np.asarray(g_h, dtype=np.float32)[0],
            v1_lr=np.asarray(v1_h, dtype=store_dtype)[0],
            v2_lr=np.asarray(v2_h, dtype=store_dtype)[0],
            v4_lr=np.asarray(v4_h, dtype=store_dtype)[0],
            orig_w=ow,
            orig_h=oh,
            v1_hr=v1_hr,
            v2_hr=v2_hr,
            v4_hr=v4_hr,
        )

    def match_from_cached(
        self,
        img_a: RoMaV2CachedImage,
        img_b: RoMaV2CachedImage,
        *,
        bidirectional: Optional[bool] = None,
        include_coarse: bool = True,
    ) -> Dict[str, Optional[np.ndarray]]:
        """Run fused MatchTransformer + DPT + progressive ConvRefiners on cached features."""
        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)
        matcher_gd, matcher_st = fast_nnx_split(self.model.matcher)
        ref_gd, ref_st = fast_nnx_split(self.model.refiner_pyramid)

        f0A, f1A, f0B, f1B, v4A, v2A, v1A, v4B, v2B, v1B = jax.device_put(
            (
                img_a.f0[None], img_a.f1[None], img_b.f0[None], img_b.f1[None],
                img_a.v4_lr[None], img_a.v2_lr[None], img_a.v1_lr[None],
                img_b.v4_lr[None], img_b.v2_lr[None], img_b.v1_lr[None],
            )
        )
        lr_res = _romav2_match_lr_jit(
            matcher_gd,
            matcher_st,
            ref_gd,
            ref_st,
            f0A, f1A, f0B, f1B,
            v4A, v2A, v1A, v4B, v2B, v1B,
            bidirectional=bidir,
            include_coarse=include_coarse,
        )
        if include_coarse:
            w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab = lr_res
        else:
            w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba = lr_res
            cw_ab = cc_ab = None

        use_hr = (
            self.H_hr is not None
            and self.W_hr is not None
            and img_a.v1_hr is not None
            and img_a.v2_hr is not None
            and img_a.v4_hr is not None
            and img_b.v1_hr is not None
            and img_b.v2_hr is not None
            and img_b.v4_hr is not None
        )
        if use_hr:
            assert img_a.v4_hr is not None and img_a.v2_hr is not None and img_a.v1_hr is not None
            assert img_b.v4_hr is not None and img_b.v2_hr is not None and img_b.v1_hr is not None
            h4A, h2A, h1A, h4B, h2B, h1B = jax.device_put(
                (
                    img_a.v4_hr[None], img_a.v2_hr[None], img_a.v1_hr[None],
                    img_b.v4_hr[None], img_b.v2_hr[None], img_b.v1_hr[None],
                )
            )
            w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba = _romav2_refine_hr_jit(
                ref_gd,
                ref_st,
                w_ab, c_ab, w_ba, c_ba,
                h4A, h2A, h1A, h4B, h2B, h1B,
                bidirectional=bidir,
            )

        fetch: List[Any] = [w_ab, c_ab, ov_ab]
        if bidir:
            fetch.extend([w_ba, c_ba, ov_ba])
        if include_coarse:
            fetch.extend([cw_ab, cc_ab])
        fetched = jax.device_get(tuple(fetch))
        pos = 0
        w_ab_np = np.asarray(fetched[pos], dtype=np.float32)[0]
        c_ab_np = np.asarray(fetched[pos + 1], dtype=np.float32)[0]
        ov_ab_np = np.asarray(fetched[pos + 2], dtype=np.float32)[0]
        pos += 3
        if bidir:
            w_ba_np: Optional[np.ndarray] = np.asarray(fetched[pos], dtype=np.float32)[0]
            c_ba_np: Optional[np.ndarray] = np.asarray(fetched[pos + 1], dtype=np.float32)[0]
            ov_ba_np: Optional[np.ndarray] = np.asarray(fetched[pos + 2], dtype=np.float32)[0]
            pos += 3
        else:
            w_ba_np = c_ba_np = ov_ba_np = None

        out: Dict[str, Optional[np.ndarray]] = {
            "warp_AB": w_ab_np,
            "overlap_AB": ov_ab_np,
            "confidence_AB": c_ab_np,
            "warp_BA": w_ba_np,
            "overlap_BA": ov_ba_np,
            "confidence_BA": c_ba_np,
        }
        if include_coarse:
            out["coarse_warp_AB"] = np.asarray(fetched[pos], dtype=np.float32)[0]
            out["coarse_conf_AB"] = np.asarray(fetched[pos + 1], dtype=np.float32)[0]
        return out

    def match(
        self,
        rgb_a: np.ndarray | jax.Array,
        rgb_b: np.ndarray | jax.Array,
        *,
        bidirectional: Optional[bool] = None,
    ) -> Dict[str, Optional[np.ndarray]]:
        """End-to-end on-device pair matching with zero intermediate VGG D2H/H2D round-trips."""
        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)
        dino_gd, dino_st = fast_nnx_split(self.model.dino)
        vgg_gd, vgg_st = fast_nnx_split(self.model.vgg)
        matcher_gd, matcher_st = fast_nnx_split(self.model.matcher)
        ref_gd, ref_st = fast_nnx_split(self.model.refiner_pyramid)

        raw_a = _prepare_rgb_any_for_gpu(rgb_a)
        raw_b = _prepare_rgb_any_for_gpu(rgb_b)
        if raw_a.shape == raw_b.shape and raw_a.dtype == raw_b.dtype:
            f0, f1, _g, v1, v2, v4 = _romav2_encode_lr_jit(
                dino_gd,
                dino_st,
                vgg_gd,
                vgg_st,
                jnp.concatenate([raw_a, raw_b], axis=0),
                out_h=self.H_lr,
                out_w=self.W_lr,
                store_fp16=False,
                is_preproc=False,
            )
            f0A, f1A, v1A, v2A, v4A = f0[0:1], f1[0:1], v1[0:1], v2[0:1], v4[0:1]
            f0B, f1B, v1B, v2B, v4B = f0[1:2], f1[1:2], v1[1:2], v2[1:2], v4[1:2]
        else:
            img_a_lr = _preprocess_rgb_batch_nhwc_gpu(raw_a, self.H_lr, self.W_lr)
            img_b_lr = _preprocess_rgb_batch_nhwc_gpu(raw_b, self.H_lr, self.W_lr)
            f0, f1, _g, v1, v2, v4 = _romav2_encode_lr_jit(
                dino_gd,
                dino_st,
                vgg_gd,
                vgg_st,
                jnp.concatenate([img_a_lr, img_b_lr], axis=0),
                out_h=self.H_lr,
                out_w=self.W_lr,
                store_fp16=False,
                is_preproc=True,
            )
            f0A, f1A, v1A, v2A, v4A = f0[0:1], f1[0:1], v1[0:1], v2[0:1], v4[0:1]
            f0B, f1B, v1B, v2B, v4B = f0[1:2], f1[1:2], v1[1:2], v2[1:2], v4[1:2]

        w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab = _romav2_match_lr_jit(
            matcher_gd,
            matcher_st,
            ref_gd,
            ref_st,
            f0A, f1A, f0B, f1B,
            v4A, v2A, v1A, v4B, v2B, v1B,
            bidirectional=bidir,
            include_coarse=True,
        )

        if self.H_hr is not None and self.W_hr is not None:
            if raw_a.shape == raw_b.shape and raw_a.dtype == raw_b.dtype:
                h1, h2, h4 = _romav2_encode_hr_jit(
                    vgg_gd,
                    vgg_st,
                    jnp.concatenate([raw_a, raw_b], axis=0),
                    out_h=self.H_hr,
                    out_w=self.W_hr,
                    store_fp16=False,
                    is_preproc=False,
                )
            else:
                img_a_hr = _preprocess_rgb_batch_nhwc_gpu(raw_a, self.H_hr, self.W_hr)
                img_b_hr = _preprocess_rgb_batch_nhwc_gpu(raw_b, self.H_hr, self.W_hr)
                h1, h2, h4 = _romav2_encode_hr_jit(
                    vgg_gd,
                    vgg_st,
                    jnp.concatenate([img_a_hr, img_b_hr], axis=0),
                    out_h=self.H_hr,
                    out_w=self.W_hr,
                    store_fp16=False,
                    is_preproc=True,
                )
            w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba = _romav2_refine_hr_jit(
                ref_gd,
                ref_st,
                w_ab, c_ab, w_ba, c_ba,
                h4[0:1], h2[0:1], h1[0:1], h4[1:2], h2[1:2], h1[1:2],
                bidirectional=bidir,
            )

        if bidir:
            w_ab_h, c_ab_h, ov_ab_h, w_ba_h, c_ba_h, ov_ba_h, cw_h, cc_h = jax.device_get(
                (w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab)
            )
            w_ba_np: Optional[np.ndarray] = np.asarray(w_ba_h, dtype=np.float32)[0]
            c_ba_np: Optional[np.ndarray] = np.asarray(c_ba_h, dtype=np.float32)[0]
            ov_ba_np: Optional[np.ndarray] = np.asarray(ov_ba_h, dtype=np.float32)[0]
        else:
            w_ab_h, c_ab_h, ov_ab_h, cw_h, cc_h = jax.device_get((w_ab, c_ab, ov_ab, cw_ab, cc_ab))
            w_ba_np = c_ba_np = ov_ba_np = None

        return {
            "coarse_warp_AB": np.asarray(cw_h, dtype=np.float32)[0],
            "coarse_conf_AB": np.asarray(cc_h, dtype=np.float32)[0],
            "warp_AB": np.asarray(w_ab_h, dtype=np.float32)[0],
            "overlap_AB": np.asarray(ov_ab_h, dtype=np.float32)[0],
            "confidence_AB": np.asarray(c_ab_h, dtype=np.float32)[0],
            "warp_BA": w_ba_np,
            "overlap_BA": ov_ba_np,
            "confidence_BA": c_ba_np,
        }

    def encode_images_batch(
        self,
        rgbs: Sequence[np.ndarray | jax.Array],
        orig_sizes: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        *,
        batch_size: Optional[int] = None,
        store_dtype: object = np.float16,
        keep_on_device: bool = False,
    ) -> List[RoMaV2CachedImage]:
        """Batched GPU encoding with fused preprocess+DINO+VGG+cast, 2-deep async D2H, or GPU-resident cache."""
        n = len(rgbs)
        if n == 0:
            return []
        has_hr = self.H_hr is not None and self.W_hr is not None
        store_fp16 = np.dtype(store_dtype) == np.float16
        if batch_size is None:
            bs = 1 if (has_hr or max(self.H_lr, self.W_lr) >= 800) else (2 if max(self.H_lr, self.W_lr) >= 640 else 4)
        else:
            bs = max(1, int(batch_size))

        dino_gd, dino_st = fast_nnx_split(self.model.dino)
        vgg_gd, vgg_st = fast_nnx_split(self.model.vgg)

        def _prep_chunk(padded_idx: Sequence[int]) -> Tuple[jax.Array, Optional[jax.Array], bool]:
            raw_list = [
                normalize_rgb_jax(rgbs[i], owner="RoMaV2", keep_uint8=True)
                if is_jax_array(rgbs[i])
                else _prepare_rgb_host_for_gpu(rgbs[i])
                for i in padded_idx
            ]
            shapes_match = (
                len({(im.shape, str(im.dtype)) for im in raw_list}) == 1
                and (all(is_jax_array(im) for im in raw_list) or not any(is_jax_array(im) for im in raw_list))
            )
            if shapes_match:
                raw_b = (
                    jnp.stack(raw_list, axis=0)
                    if is_jax_array(raw_list[0])
                    else jax.device_put(np.stack(raw_list, axis=0))
                )
                return raw_b, raw_b if has_hr else None, False

            raw_js = [im[None] if is_jax_array(im) else jax.device_put(im[None]) for im in raw_list]
            img_lr = jnp.concatenate(
                [_preprocess_rgb_batch_nhwc_gpu(rj, self.H_lr, self.W_lr) for rj in raw_js], axis=0
            )
            img_hr = (
                jnp.concatenate(
                    [_preprocess_rgb_batch_nhwc_gpu(rj, self.H_hr, self.W_hr) for rj in raw_js], axis=0
                )
                if (has_hr and self.H_hr is not None and self.W_hr is not None)
                else None
            )
            return img_lr, img_hr, True

        if keep_on_device:
            # Zero-feature-D2H fast path: keep (f0, f1, v4, v2, v1[, h4, h2, h1]) resident on GPU
            # and asynchronously fetch ONLY the tiny (B, 2*D) global retrieval descriptor!
            def _enqueue_dev():
                for chunk_idx, padded_idx, real_n in iter_padded_chunks(list(range(n)), bs):
                    img_lr_in, img_hr_in, is_preproc = _prep_chunk(padded_idx)
                    lr_out = _romav2_encode_lr_jit(
                        dino_gd,
                        dino_st,
                        vgg_gd,
                        vgg_st,
                        img_lr_in,
                        out_h=self.H_lr,
                        out_w=self.W_lr,
                        store_fp16=store_fp16,
                        is_preproc=is_preproc,
                    )
                    if has_hr and img_hr_in is not None and self.H_hr is not None and self.W_hr is not None:
                        hr_out = _romav2_encode_hr_jit(
                            vgg_gd,
                            vgg_st,
                            img_hr_in,
                            out_h=self.H_hr,
                            out_w=self.W_hr,
                            store_fp16=store_fp16,
                            is_preproc=is_preproc,
                        )
                    else:
                        hr_out = None
                    yield (chunk_idx, real_n, lr_out, hr_out), lr_out[2]

            empty_f = np.empty((0,), dtype=store_dtype)
            out_dev: List[RoMaV2CachedImage] = []
            for (chunk_idx, real_n, lr_out, hr_out), g_h in iter_async_device_get(_enqueue_dev(), prefetch=2):
                g_np = np.asarray(g_h, dtype=np.float32)[:real_n]
                f0_d, f1_d, _g_d, v1_d, v2_d, v4_d = lr_out
                for k, orig_idx in enumerate(chunk_idx):
                    osize = orig_sizes[orig_idx] if orig_sizes is not None else None
                    ow, oh = (
                        (int(osize[0]), int(osize[1]))
                        if osize is not None
                        else (int(rgbs[orig_idx].shape[1]), int(rgbs[orig_idx].shape[0]))
                    )
                    if hr_out is not None:
                        h1_d, h2_d, h4_d = hr_out
                        dev_tuple: Tuple[jax.Array, ...] = (
                            f0_d[k : k + 1], f1_d[k : k + 1],
                            v4_d[k : k + 1], v2_d[k : k + 1], v1_d[k : k + 1],
                            h4_d[k : k + 1], h2_d[k : k + 1], h1_d[k : k + 1],
                        )
                    else:
                        dev_tuple = (
                            f0_d[k : k + 1], f1_d[k : k + 1],
                            v4_d[k : k + 1], v2_d[k : k + 1], v1_d[k : k + 1],
                        )
                    out_dev.append(
                        RoMaV2CachedImage(
                            f0=empty_f,
                            f1=empty_f,
                            global_desc=g_np[k],
                            v1_lr=empty_f,
                            v2_lr=empty_f,
                            v4_lr=empty_f,
                            orig_w=ow,
                            orig_h=oh,
                            v1_hr=empty_f if hr_out is not None else None,
                            v2_hr=empty_f if hr_out is not None else None,
                            v4_hr=empty_f if hr_out is not None else None,
                            dev_entry=dev_tuple,
                        )
                    )
            return out_dev

        def _enqueue_encode():
            for chunk_idx, padded_idx, real_n in iter_padded_chunks(list(range(n)), bs):
                img_lr_in, img_hr_in, is_preproc = _prep_chunk(padded_idx)
                lr_out = _romav2_encode_lr_jit(
                    dino_gd,
                    dino_st,
                    vgg_gd,
                    vgg_st,
                    img_lr_in,
                    out_h=self.H_lr,
                    out_w=self.W_lr,
                    store_fp16=store_fp16,
                    is_preproc=is_preproc,
                )
                if has_hr and img_hr_in is not None and self.H_hr is not None and self.W_hr is not None:
                    hr_out = _romav2_encode_hr_jit(
                        vgg_gd,
                        vgg_st,
                        img_hr_in,
                        out_h=self.H_hr,
                        out_w=self.W_hr,
                        store_fp16=store_fp16,
                        is_preproc=is_preproc,
                    )
                    yield (chunk_idx, real_n), (lr_out, hr_out)
                else:
                    yield (chunk_idx, real_n), (lr_out, None)

        out: List[RoMaV2CachedImage] = []
        for (chunk_idx, real_n), (lr_h, hr_h) in iter_async_device_get(_enqueue_encode(), prefetch=2):
            f0_np = np.asarray(lr_h[0], dtype=store_dtype)[:real_n]
            f1_np = np.asarray(lr_h[1], dtype=store_dtype)[:real_n]
            g_np = np.asarray(lr_h[2], dtype=np.float32)[:real_n]
            v1_np = np.asarray(lr_h[3], dtype=store_dtype)[:real_n]
            v2_np = np.asarray(lr_h[4], dtype=store_dtype)[:real_n]
            v4_np = np.asarray(lr_h[5], dtype=store_dtype)[:real_n]
            if hr_h is not None:
                h1_np = np.asarray(hr_h[0], dtype=store_dtype)[:real_n]
                h2_np = np.asarray(hr_h[1], dtype=store_dtype)[:real_n]
                h4_np = np.asarray(hr_h[2], dtype=store_dtype)[:real_n]
            else:
                h1_np = h2_np = h4_np = None

            for k, orig_idx in enumerate(chunk_idx):
                osize = orig_sizes[orig_idx] if orig_sizes is not None else None
                ow, oh = (
                    (int(osize[0]), int(osize[1]))
                    if osize is not None
                    else (int(rgbs[orig_idx].shape[1]), int(rgbs[orig_idx].shape[0]))
                )
                out.append(
                    RoMaV2CachedImage(
                        f0=f0_np[k],
                        f1=f1_np[k],
                        global_desc=g_np[k],
                        v1_lr=v1_np[k],
                        v2_lr=v2_np[k],
                        v4_lr=v4_np[k],
                        orig_w=ow,
                        orig_h=oh,
                        v1_hr=h1_np[k] if h1_np is not None else None,
                        v2_hr=h2_np[k] if h2_np is not None else None,
                        v4_hr=h4_np[k] if h4_np is not None else None,
                    )
                )
        return out

    def _run_cached_pair_chunks(
        self,
        pairs_cached: Sequence[Tuple[RoMaV2CachedImage, RoMaV2CachedImage]],
        *,
        batch_size: Optional[int],
        bidirectional: bool,
        include_coarse: bool,
        max_gpu_cache_bytes: int,
    ) -> Iterator[Tuple[int, Sequence[Tuple[RoMaV2CachedImage, RoMaV2CachedImage]], Tuple[Any, ...]]]:
        """Yield ``(real_n, chunk, (w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab))`` on device."""
        has_hr = (
            self.H_hr is not None
            and self.W_hr is not None
            and all(
                (a.dev_entry is not None and len(a.dev_entry) >= 8)
                or (a.v1_hr is not None and a.v2_hr is not None and a.v4_hr is not None)
                for a, _ in pairs_cached
            )
            and all(
                (b.dev_entry is not None and len(b.dev_entry) >= 8)
                or (b.v1_hr is not None and b.v2_hr is not None and b.v4_hr is not None)
                for _, b in pairs_cached
            )
        )
        bs = max(1, int(batch_size)) if batch_size is not None else self._default_pair_batch_size(has_hr)

        sample_a = pairs_cached[0][0]
        if sample_a.dev_entry is not None:
            item_bytes = sum(int(a.size) * int(a.dtype.itemsize) for a in sample_a.dev_entry)
        else:
            item_bytes = sum(
                arr.nbytes
                for arr in (
                    sample_a.f0, sample_a.f1, sample_a.v1_lr, sample_a.v2_lr, sample_a.v4_lr,
                    sample_a.v1_hr, sample_a.v2_hr, sample_a.v4_hr,
                )
                if arr is not None
            )
        max_entries = max(2 * bs, int(max_gpu_cache_bytes) // max(1, item_bytes))
        dev_cache: "OrderedDict[int, Tuple[jax.Array, ...]]" = OrderedDict()

        def _get_dev(img: RoMaV2CachedImage) -> Tuple[jax.Array, ...]:
            if img.dev_entry is not None:
                return img.dev_entry
            key = id(img)
            hit = dev_cache.get(key)
            if hit is not None:
                dev_cache.move_to_end(key)
                return hit
            # Upload batched (1, ...) NumPy views so B=1 chunks need 0 reshape ops on GPU
            if has_hr:
                assert img.v1_hr is not None and img.v2_hr is not None and img.v4_hr is not None
                entry = jax.device_put(
                    (
                        img.f0[None], img.f1[None], img.v4_lr[None], img.v2_lr[None], img.v1_lr[None],
                        img.v4_hr[None], img.v2_hr[None], img.v1_hr[None],
                    )
                )
            else:
                entry = jax.device_put(
                    (img.f0[None], img.f1[None], img.v4_lr[None], img.v2_lr[None], img.v1_lr[None])
                )
            dev_cache[key] = entry
            while len(dev_cache) > max_entries:
                dev_cache.popitem(last=False)
            return entry

        matcher_gd, matcher_st = fast_nnx_split(self.model.matcher)
        ref_gd, ref_st = fast_nnx_split(self.model.refiner_pyramid)
        try:
            for chunk, padded, real_n in iter_padded_chunks(pairs_cached, bs):
                gA = tuple(_get_dev(a) for a, _b in padded)
                gB = tuple(_get_dev(b) for _a, b in padded)
                if len(gA) == 1:
                    f0A, f1A, v4A, v2A, v1A = gA[0][:5]
                    f0B, f1B, v4B, v2B, v1B = gB[0][:5]
                else:
                    f0A, f1A, v4A, v2A, v1A, f0B, f1B, v4B, v2B, v1B = _concat_cached_lr_pair_chunk_jit(gA, gB)

                lr_res = _romav2_match_lr_jit(
                    matcher_gd,
                    matcher_st,
                    ref_gd,
                    ref_st,
                    f0A, f1A, f0B, f1B,
                    v4A, v2A, v1A, v4B, v2B, v1B,
                    bidirectional=bidirectional,
                    include_coarse=include_coarse,
                )
                if include_coarse:
                    w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab = lr_res
                else:
                    w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba = lr_res
                    cw_ab = cc_ab = None

                if has_hr:
                    if len(gA) == 1:
                        h4A, h2A, h1A = gA[0][5:8]
                        h4B, h2B, h1B = gB[0][5:8]
                    else:
                        h4A, h2A, h1A, h4B, h2B, h1B = _concat_cached_hr_pair_chunk_jit(gA, gB)
                    w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba = _romav2_refine_hr_jit(
                        ref_gd,
                        ref_st,
                        w_ab, c_ab, w_ba, c_ba,
                        h4A, h2A, h1A, h4B, h2B, h1B,
                        bidirectional=bidirectional,
                    )
                yield real_n, chunk, (w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab)
        finally:
            dev_cache.clear()

    def iter_match_pairs_from_cached_batch(
        self,
        pairs_cached: Sequence[Tuple[RoMaV2CachedImage, RoMaV2CachedImage]],
        *,
        batch_size: Optional[int] = None,
        bidirectional: Optional[bool] = None,
        max_gpu_cache_bytes: int = 1024 * 1024 * 1024,
        include_coarse: bool = True,
    ) -> Iterator[Dict[str, Optional[np.ndarray]]]:
        """Streaming batched pair matcher with fused LR/HR JITs, bounded LRU cache & 2-deep pipelining."""
        if not pairs_cached:
            return
        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)

        def _enqueue():
            for real_n, _chunk, res in self._run_cached_pair_chunks(
                pairs_cached,
                batch_size=batch_size,
                bidirectional=bidir,
                include_coarse=include_coarse,
                max_gpu_cache_bytes=max_gpu_cache_bytes,
            ):
                w_ab, c_ab, ov_ab, w_ba, c_ba, ov_ba, cw_ab, cc_ab = res
                fetch = [w_ab, c_ab, ov_ab]
                if bidir:
                    fetch.extend([w_ba, c_ba, ov_ba])
                if include_coarse:
                    fetch.extend([cw_ab, cc_ab])
                yield real_n, tuple(fetch)

        for real_n, fetched in iter_async_device_get(_enqueue(), prefetch=2):
            pos = 0
            w_ab_np = np.asarray(fetched[pos], dtype=np.float32)[:real_n]
            c_ab_np = np.asarray(fetched[pos + 1], dtype=np.float32)[:real_n]
            ov_ab_np = np.asarray(fetched[pos + 2], dtype=np.float32)[:real_n]
            pos += 3
            if bidir:
                w_ba_np = np.asarray(fetched[pos], dtype=np.float32)[:real_n]
                c_ba_np = np.asarray(fetched[pos + 1], dtype=np.float32)[:real_n]
                ov_ba_np = np.asarray(fetched[pos + 2], dtype=np.float32)[:real_n]
                pos += 3
            else:
                w_ba_np = c_ba_np = ov_ba_np = None
            if include_coarse:
                cw_np = np.asarray(fetched[pos], dtype=np.float32)[:real_n]
                cc_np = np.asarray(fetched[pos + 1], dtype=np.float32)[:real_n]
            else:
                cw_np = cc_np = None

            for k in range(real_n):
                entry: Dict[str, Optional[np.ndarray]] = {
                    "warp_AB": w_ab_np[k],
                    "overlap_AB": ov_ab_np[k],
                    "confidence_AB": c_ab_np[k],
                    "warp_BA": w_ba_np[k] if w_ba_np is not None else None,
                    "overlap_BA": ov_ba_np[k] if ov_ba_np is not None else None,
                    "confidence_BA": c_ba_np[k] if c_ba_np is not None else None,
                }
                if include_coarse and cw_np is not None and cc_np is not None:
                    entry["coarse_warp_AB"] = cw_np[k]
                    entry["coarse_conf_AB"] = cc_np[k]
                yield entry

    def iter_sample_pairs_from_cached_batch(
        self,
        pairs_cached: Sequence[Tuple[RoMaV2CachedImage, RoMaV2CachedImage]],
        *,
        cert_threshold: float = 0.25,
        cycle_error_px: float = 2.0,
        max_matches: int = 2048,
        grid_cols: int = 32,
        grid_rows: int = 24,
        batch_size: Optional[int] = None,
        bidirectional: Optional[bool] = None,
        max_gpu_cache_bytes: int = 1024 * 1024 * 1024,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Match + sample sparse stratified correspondences 100% on GPU (>500x less PCIe D2H)."""
        if not pairs_cached:
            return
        max_m = max(0, int(max_matches))
        if max_m == 0:
            for _ in pairs_cached:
                yield np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            return

        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)
        cert_th = np.float32(cert_threshold)
        cyc_px = np.float32(cycle_error_px)
        g_cols = max(1, int(grid_cols))
        g_rows = max(1, int(grid_rows))

        def _enqueue():
            for real_n, chunk, res in self._run_cached_pair_chunks(
                pairs_cached,
                batch_size=batch_size,
                bidirectional=bidir,
                include_coarse=False,
                max_gpu_cache_bytes=max_gpu_cache_bytes,
            ):
                w_ab, _c_ab, ov_ab, w_ba, _c_ba, _ov_ba, _cw, _cc = res
                eff_bs = int(w_ab.shape[0])
                padded_chunk = list(chunk) + [chunk[-1]] * (eff_bs - real_n) if real_n < eff_bs else list(chunk)
                owA = np.asarray([float(a.orig_w) for a, _b in padded_chunk], dtype=np.float32)
                ohA = np.asarray([float(a.orig_h) for a, _b in padded_chunk], dtype=np.float32)
                owB = np.asarray([float(b.orig_w) for _a, b in padded_chunk], dtype=np.float32)
                ohB = np.asarray([float(b.orig_h) for _a, b in padded_chunk], dtype=np.float32)
                owA_j, ohA_j, owB_j, ohB_j = jax.device_put((owA, ohA, owB, ohB))
                dev_corrs = _sample_stratified_correspondences_batch_jit(
                    w_ab,
                    ov_ab,
                    w_ba if bidir else None,
                    owA_j,
                    ohA_j,
                    owB_j,
                    ohB_j,
                    cert_th,
                    cyc_px,
                    max_matches=max_m,
                    grid_cols=g_cols,
                    grid_rows=g_rows,
                    has_ba=bidir,
                )
                yield real_n, dev_corrs

        for real_n, host_corrs in iter_async_device_get(_enqueue(), prefetch=2):
            pts_a_b = np.asarray(host_corrs[0], dtype=np.float32)[:real_n]
            pts_b_b = np.asarray(host_corrs[1], dtype=np.float32)[:real_n]
            confs_b = np.asarray(host_corrs[2], dtype=np.float32)[:real_n]
            valid_b = np.asarray(host_corrs[3], dtype=bool)[:real_n]
            for k in range(real_n):
                vm = valid_b[k]
                if not np.any(vm):
                    yield (
                        np.zeros((0, 2), dtype=np.float32),
                        np.zeros((0, 2), dtype=np.float32),
                        np.zeros((0,), dtype=np.float32),
                    )
                else:
                    yield (
                        np.ascontiguousarray(pts_a_b[k, vm], dtype=np.float32),
                        np.ascontiguousarray(pts_b_b[k, vm], dtype=np.float32),
                        np.ascontiguousarray(confs_b[k, vm], dtype=np.float32),
                    )

    def match_pairs_from_cached_batch(
        self,
        pairs_cached: Sequence[Tuple[RoMaV2CachedImage, RoMaV2CachedImage]],
        *,
        batch_size: Optional[int] = None,
        bidirectional: Optional[bool] = None,
        max_gpu_cache_bytes: int = 1024 * 1024 * 1024,
        include_coarse: bool = True,
    ) -> List[Dict[str, Optional[np.ndarray]]]:
        """Batched pair matching over cached image features with bounded GPU LRU cache."""
        return list(
            self.iter_match_pairs_from_cached_batch(
                pairs_cached,
                batch_size=batch_size,
                bidirectional=bidirectional,
                max_gpu_cache_bytes=max_gpu_cache_bytes,
                include_coarse=include_coarse,
            )
        )


__all__ = [
    "RoMaV2CachedImage",
    "RoMaV2JAX",
    "_bicubic_resize_imagenet_nhwc",
    "_prepare_rgb_host_for_gpu",
    "_preprocess_rgb_batch_nhwc_gpu",
]

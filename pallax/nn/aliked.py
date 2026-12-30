"""Flax NNX pretrained ALIKED (t16 / n16 / n16rot / n32) local feature extractor.

Implements ALIKED's multi-scale folded-BN + Deformable Conv (DCN) ResNet encoder,
align-corners feature aggregation, score head, Differentiable Keypoint Detection
(DKD), and Sparse Deformable Descriptor Head (SDDH) as composable
``flax.nnx.Module`` blocks.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size
from pallax.config import ALIKEDLightGlueConfig
from pallax.features.sift import ImageFeatures, keypoints_in_mask
from pallax.nn.checkpoints import default_cache_dir, download_cached_file, load_pytorch_checkpoint_numpy
from pallax.nn.ops import (
    DeformConv2d,
    TCConv2d,
    avg_pool2d_nhwc,
    bilinear_resize_nhwc,
    deform_conv2d_nchw as deform_conv2d_nchw,
    deform_conv2d_nhwc as deform_conv2d_nhwc,
    fast_nnx_split,
    fold_bn_conv,
    gpu_fp16_tc_available,
    grid_sample_hwc_zero,
    is_jax_array,
    iter_async_device_get,
    iter_padded_chunks,
    l2_normalize,
    nnx_apply_jit,
    nnx_call,
    normalize_float_unit_range_jax,
    normalize_rgb_host,
    normalize_rgb_jax,
    oihw_to_hwio_np,
    pad_edge_div_nhwc,
    select_spatial_grid_topk_jax,
    simple_nms_2d,
    stage_module_to_device,
    weight_np_dtype,
)

ALIKED_MODEL_URLS: Dict[str, str] = {
    "aliked-t16": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-t16.pth",
    "aliked-n16": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth",
    "aliked-n16rot": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16rot.pth",
    "aliked-n32": "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n32.pth",
}

ALIKED_SPECS: Dict[str, Tuple[int, int, int, int, int, int, int]] = {
    # (c1, c2, c3, c4, dim, K, M)
    "aliked-t16": (8, 16, 32, 64, 64, 3, 16),
    "aliked-n16": (16, 32, 64, 128, 128, 3, 16),
    "aliked-n16rot": (16, 32, 64, 128, 128, 3, 16),
    "aliked-n32": (16, 32, 64, 128, 128, 3, 32),
}


@partial(jax.jit, static_argnames=("nms_radius",))
def _aliked_nms_jit(scores: jax.Array, nms_radius: int) -> jax.Array:
    return simple_nms_2d(scores, nms_radius)


def _aliked_sddh_one(
    feat_hwc: jax.Array,
    score_hw: jax.Array,
    desc_state: nnx.State,
    ys_i: jax.Array,
    xs_i: jax.Array,
    *,
    desc_graphdef: nnx.GraphDef,
    subpixel: bool,
    nms_radius: int,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    return nnx.merge(desc_graphdef, desc_state)(
        feat_hwc, score_hw, ys_i, xs_i, subpixel=subpixel, nms_radius=nms_radius
    )


@partial(jax.jit, static_argnames=("desc_graphdef", "subpixel", "nms_radius"))
def _aliked_sddh_batch_jit(
    desc_graphdef: nnx.GraphDef,
    desc_state: nnx.State,
    feat_bhwc: jax.Array,
    score_bhw: jax.Array,
    ys_bi: jax.Array,
    xs_bi: jax.Array,
    *,
    subpixel: bool,
    nms_radius: int,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    fn = partial(_aliked_sddh_one, desc_graphdef=desc_graphdef, subpixel=subpixel, nms_radius=nms_radius)
    return jax.vmap(fn, in_axes=(0, 0, None, 0, 0))(feat_bhwc, score_bhw, desc_state, ys_bi, xs_bi)


@partial(jax.jit, static_argnames=("th", "tw"))
def _preprocess_rgb_aliked_jax(img: jax.Array, th: int, tw: int) -> jax.Array:
    """On-device RGB normalization and optional downscale for ALIKED."""
    h0, w0 = int(img.shape[0]), int(img.shape[1])
    if th == h0 and tw == w0:
        return normalize_rgb_jax(img, owner="ALIKED", keep_uint8=True)
    arr = normalize_float_unit_range_jax(normalize_rgb_jax(img, owner="ALIKED", keep_uint8=False))
    arr = jax.image.resize(arr, (th, tw, 3), method="linear", antialias=(th < h0 or tw < w0))
    return jnp.clip(arr, jnp.float32(0.0), jnp.float32(1.0))


@partial(jax.jit, static_argnames=("dense_graphdef", "nms_radius"))
def _aliked_dense_nms_unpad_jit(
    dense_graphdef: nnx.GraphDef,
    dense_state: nnx.State,
    img_bhwc: jax.Array,
    *,
    nms_radius: int,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Fused on-device div-32 edge pad -> ALIKED dense encoder -> 2-pass NMS -> unpad."""
    x_pad, (pt, pb, pl, pr) = pad_edge_div_nhwc(img_bhwc, div_by=32)
    feat_b, score_b = nnx.merge(dense_graphdef, dense_state)(x_pad)
    nms_b = simple_nms_2d(score_b, nms_radius)
    H_p, W_p = feat_b.shape[1], feat_b.shape[2]
    y_end = H_p - pb if pb > 0 else H_p
    x_end = W_p - pr if pr > 0 else W_p
    return (
        feat_b[:, pt:y_end, pl:x_end, :],
        score_b[:, pt:y_end, pl:x_end, 0],
        nms_b[:, pt:y_end, pl:x_end, 0],
    )


@partial(
    jax.jit,
    static_argnames=(
        "model_graphdef",
        "nms_radius",
        "max_kpts",
        "keep_spatial_grid",
        "grid_cols",
        "grid_rows",
        "subpixel",
    ),
)
def _aliked_extract_fused_jit(
    model_graphdef: nnx.GraphDef,
    model_state: nnx.State,
    img_bhwc: jax.Array,
    detection_threshold: jax.Array,
    *,
    nms_radius: int,
    max_kpts: int,
    keep_spatial_grid: bool,
    grid_cols: int,
    grid_rows: int,
    subpixel: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-kernel ALIKED pad + encoder + NMS + unpad + keypoint selection + SDDH descriptors."""
    model = nnx.merge(model_graphdef, model_state)
    x_pad, (pt, pb, pl, pr) = pad_edge_div_nhwc(img_bhwc, div_by=32)
    feat_b, score_b = model(x_pad)
    nms_b = simple_nms_2d(score_b, nms_radius)

    H_p, W_p = feat_b.shape[1], feat_b.shape[2]
    y_end = H_p - pb if pb > 0 else H_p
    x_end = W_p - pr if pr > 0 else W_p
    feat_un = feat_b[:, pt:y_end, pl:x_end, :]
    score_un = score_b[:, pt:y_end, pl:x_end, 0]
    nms_un = nms_b[:, pt:y_end, pl:x_end, 0]

    B, H, W = score_un.shape
    r = max(0, int(nms_radius))
    if r > 0:
        if H > 2 * r and W > 2 * r:
            ym = (jnp.arange(H, dtype=jnp.int32) >= jnp.int32(r)) & (
                jnp.arange(H, dtype=jnp.int32) < jnp.int32(H - r)
            )
            xm = (jnp.arange(W, dtype=jnp.int32) >= jnp.int32(r)) & (
                jnp.arange(W, dtype=jnp.int32) < jnp.int32(W - r)
            )
            nms_clean = jnp.where(ym[None, :, None] & xm[None, None, :], nms_un, jnp.float32(0.0))
        else:
            nms_clean = jnp.zeros_like(nms_un)
    else:
        nms_clean = nms_un

    th_f = detection_threshold.astype(jnp.float32)
    sc_mean = jnp.mean(score_un, axis=(1, 2), keepdims=True)
    valid_mean = nms_clean > sc_mean
    valid_th = nms_clean > th_f
    use_th = (th_f > jnp.float32(0.0)) & jnp.any(valid_th, axis=(1, 2), keepdims=True)
    valid_map = jnp.where(use_th, valid_th, valid_mean)

    if keep_spatial_grid:
        ys_b, xs_b, _sc_b, valid_b = jax.vmap(
            partial(
                select_spatial_grid_topk_jax,
                max_k=max_kpts,
                grid_cols=grid_cols,
                grid_rows=grid_rows,
                sort_by_score_if_under_cap=True,
            )
        )(valid_map, score_un)
    else:
        cand_sc = jnp.where(valid_map, score_un, jnp.float32(-jnp.inf))
        k_eff = min(max(1, int(max_kpts)), H * W)
        top_vals, top_flat = jax.lax.top_k(cand_sc.reshape(B, H * W), k_eff)
        valid_b = jnp.isfinite(top_vals)
        ys_b = (top_flat // jnp.int32(W)).astype(jnp.int32)
        xs_b = (top_flat % jnp.int32(W)).astype(jnp.int32)

    def _sddh_one(f_hwc: jax.Array, s_hw: jax.Array, ys_i: jax.Array, xs_i: jax.Array):
        return model.desc_head(f_hwc, s_hw, ys_i, xs_i, subpixel=subpixel, nms_radius=nms_radius)

    kpt_b, sc_kpt_b, desc_b = jax.vmap(_sddh_one, in_axes=(0, 0, 0, 0))(feat_un, score_un, ys_b, xs_b)
    return kpt_b, sc_kpt_b, desc_b, valid_b


class ALIKEDConvBlock(nnx.Module):
    """ALIKED stage-1 two-conv SELU block with folded eval BatchNorm."""

    def __init__(self, conv1: TCConv2d, conv2: TCConv2d) -> None:
        self.conv1 = conv1
        self.conv2 = conv2

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.nn.selu(self.conv2(jax.nn.selu(self.conv1(x))))


class ALIKEDResBlock(nnx.Module):
    """ALIKED stage-2 residual block with 1x1 downsample shortcut."""

    def __init__(self, conv1: TCConv2d, conv2: TCConv2d, downsample: TCConv2d) -> None:
        self.conv1 = conv1
        self.conv2 = conv2
        self.downsample = downsample

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.nn.selu(self.conv2(jax.nn.selu(self.conv1(x))) + self.downsample(x))


class ALIKEDDCNResBlock(nnx.Module):
    """ALIKED stage-3/4 deformable-convolution residual block."""

    def __init__(self, dcn1: DeformConv2d, dcn2: DeformConv2d, downsample: TCConv2d) -> None:
        self.dcn1 = dcn1
        self.dcn2 = dcn2
        self.downsample = downsample

    def __call__(self, x: jax.Array) -> jax.Array:
        return jax.nn.selu(self.dcn2(jax.nn.selu(self.dcn1(x))) + self.downsample(x))


class ALIKEDSDDH(nnx.Module):
    """ALIKED Sparse Deformable Descriptor Head (DKD soft-argmax + deformable sampling)."""

    def __init__(
        self,
        off0: TCConv2d,
        off2: TCConv2d,
        sf_conv: TCConv2d,
        agg_weights: object,
    ) -> None:
        self.off0 = off0
        self.off2 = off2
        self.sf_conv = sf_conv
        self.agg_weights = nnx.Param(agg_weights)

    def __call__(
        self,
        feat_hwc: jax.Array,
        score_hw: jax.Array,
        ys_idx: jax.Array,
        xs_idx: jax.Array,
        *,
        subpixel: bool = True,
        nms_radius: int = 2,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        H, W, _C = feat_hwc.shape
        N = ys_idx.shape[0]
        wh = jnp.asarray([float(W - 1), float(H - 1)], dtype=jnp.float32)

        if subpixel:
            r = max(0, int(nms_radius))
            s_pad = jnp.pad(score_hw, ((r, r), (r, r)), mode="constant", constant_values=0.0)
            offs = jnp.arange(-r, r + 1, dtype=jnp.int32)
            gy, gx = jnp.meshgrid(offs, offs, indexing="ij")
            dy_flat, dx_flat = gy.reshape(-1), gx.reshape(-1)
            patch_scores = s_pad[ys_idx[:, None] + r + dy_flat[None, :], xs_idx[:, None] + r + dx_flat[None, :]]
            x_exp = jnp.exp((patch_scores - jnp.max(patch_scores, axis=1, keepdims=True)) / jnp.float32(0.1))
            hw_grid = jnp.stack([dx_flat, dy_flat], axis=-1).astype(jnp.float32)
            xy_res = jnp.matmul(x_exp, hw_grid) / jnp.maximum(jnp.sum(x_exp, axis=1, keepdims=True), jnp.float32(1e-12))
            kpt_wh = jnp.stack([xs_idx.astype(jnp.float32), ys_idx.astype(jnp.float32)], axis=-1) + xy_res
        else:
            kpt_wh = jnp.stack([xs_idx.astype(jnp.float32), ys_idx.astype(jnp.float32)], axis=-1)

        kpt_wh = jnp.clip(kpt_wh, jnp.float32(0.0), wh[None, :])
        kpt_scores = grid_sample_hwc_zero(score_hw[..., None], kpt_wh[:, 0], kpt_wh[:, 1])[..., 0]

        kpt_long = jnp.trunc(kpt_wh).astype(jnp.int32)
        corner_x = jnp.clip(kpt_long[:, 0] - 1, 0, max(0, W - 3))
        corner_y = jnp.clip(kpt_long[:, 1] - 1, 0, max(0, H - 3))
        po = jnp.arange(3, dtype=jnp.int32)
        py_g, px_g = jnp.meshgrid(po, po, indexing="ij")
        patches = feat_hwc[corner_y[:, None, None] + py_g[None], corner_x[:, None, None] + px_g[None]]

        off = self.off2(jax.nn.selu(self.off0(patches)))[:, 0, 0, :]
        max_off = jnp.float32(max(H, W) / 4.0)
        off = jnp.clip(off, -max_off, max_off)
        M = off.shape[1] // 2
        off_m2 = jnp.transpose(off.reshape(N, 2, M), (0, 2, 1))

        sample_pos = kpt_wh[:, None, :] + off_m2
        sampled = grid_sample_hwc_zero(feat_hwc, sample_pos[:, :, 0], sample_pos[:, :, 1])[:, :, None, :]
        sampled = jax.nn.selu(self.sf_conv(sampled))[:, :, 0, :]
        descs = jnp.einsum("npc,pcd->nd", sampled, self.agg_weights[...])
        descs = l2_normalize(descs, axis=1, eps=1e-12)
        return kpt_wh, kpt_scores, descs


class ALIKED(nnx.Module):
    """Flax NNX ALIKED dense encoder, multi-scale aggregator, score head, and SDDH."""

    def __init__(
        self,
        block1: ALIKEDConvBlock,
        block2: ALIKEDResBlock,
        block3: ALIKEDDCNResBlock,
        block4: ALIKEDDCNResBlock,
        agg_convs: Sequence[TCConv2d],
        score_head: Sequence[TCConv2d],
        desc_head: ALIKEDSDDH,
    ) -> None:
        self.block1 = block1
        self.block2 = block2
        self.block3 = block3
        self.block4 = block4
        self.agg_convs = nnx.List(agg_convs)
        self.score_head = nnx.List(score_head)
        self.desc_head = desc_head

    def __call__(self, img_bhwc: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Return ``(feature_map [B, H, W, D], score_map [B, H, W, 1])`` on div-32 padded NHWC input."""
        if img_bhwc.shape[1] < 32 or img_bhwc.shape[2] < 32:
            raise ValueError(
                f"ALIKED requires H >= 32 and W >= 32, got shape {tuple(img_bhwc.shape)}"
            )
        x = (
            img_bhwc.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
            if img_bhwc.dtype == jnp.uint8
            else img_bhwc.astype(jnp.float32)
        )
        x1 = self.block1(x)
        x2 = self.block2(avg_pool2d_nhwc(x1, 2))
        x3 = self.block3(avg_pool2d_nhwc(x2, 4))
        x4 = self.block4(avg_pool2d_nhwc(x3, 4))

        H_full, W_full = x1.shape[1], x1.shape[2]
        a1 = jax.nn.selu(self.agg_convs[0](x1))
        a2 = bilinear_resize_nhwc(jax.nn.selu(self.agg_convs[1](x2)), H_full, W_full, align_corners=True)
        a3 = bilinear_resize_nhwc(jax.nn.selu(self.agg_convs[2](x3)), H_full, W_full, align_corners=True)
        a4 = bilinear_resize_nhwc(jax.nn.selu(self.agg_convs[3](x4)), H_full, W_full, align_corners=True)
        feat = jnp.concatenate([a1, a2, a3, a4], axis=-1)

        s = feat
        for layer in self.score_head[:-1]:
            s = jax.nn.selu(layer(s))
        score_map = jax.nn.sigmoid(self.score_head[-1](s))

        feat_map = l2_normalize(feat, axis=-1, eps=1e-12)
        return feat_map, score_map

    @classmethod
    def from_state_dict(cls, sd: Dict[str, np.ndarray], *, use_fp16_tc: bool = False) -> "ALIKED":
        """Build Flax NNX ``ALIKED`` from official ``Shiaoming/ALIKED`` PyTorch state_dict."""
        w_np_dt = weight_np_dtype(use_fp16_tc)

        def _folded(conv_key: str, bn_key: str, pad: int = 1) -> TCConv2d:
            return TCConv2d.from_folded_bn(
                sd[f"{conv_key}.weight"],
                sd.get(f"{conv_key}.bias"),
                sd[f"{bn_key}.weight"],
                sd[f"{bn_key}.bias"],
                sd[f"{bn_key}.running_mean"],
                sd[f"{bn_key}.running_var"],
                eps=1e-5,
                pad=pad,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )

        def _dcn(b_idx: int, c_idx: int) -> DeformConv2d:
            pfx = f"block{b_idx}.conv{c_idx}"
            off_conv = TCConv2d.from_pytorch(
                sd[f"{pfx}.offset_conv.weight"],
                sd[f"{pfx}.offset_conv.bias"],
                pad=1,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )
            wf, bf = fold_bn_conv(
                sd[f"{pfx}.regular_conv.weight"],
                sd.get(f"{pfx}.regular_conv.bias"),
                sd[f"block{b_idx}.bn{c_idx}.weight"],
                sd[f"block{b_idx}.bn{c_idx}.bias"],
                sd[f"block{b_idx}.bn{c_idx}.running_mean"],
                sd[f"block{b_idx}.bn{c_idx}.running_var"],
                eps=1e-5,
            )
            return DeformConv2d(
                off_conv,
                oihw_to_hwio_np(wf, dtype=w_np_dt),
                np.ascontiguousarray(bf, dtype=np.float32),
                padding=1,
                use_fp16_tc=use_fp16_tc,
            )

        block1 = ALIKEDConvBlock(_folded("block1.conv1", "block1.bn1"), _folded("block1.conv2", "block1.bn2"))
        block2 = ALIKEDResBlock(
            _folded("block2.conv1", "block2.bn1"),
            _folded("block2.conv2", "block2.bn2"),
            TCConv2d.from_pytorch(
                sd["block2.downsample.weight"],
                sd["block2.downsample.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
        )
        block3 = ALIKEDDCNResBlock(
            _dcn(3, 1),
            _dcn(3, 2),
            TCConv2d.from_pytorch(
                sd["block3.downsample.weight"],
                sd["block3.downsample.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
        )
        block4 = ALIKEDDCNResBlock(
            _dcn(4, 1),
            _dcn(4, 2),
            TCConv2d.from_pytorch(
                sd["block4.downsample.weight"],
                sd["block4.downsample.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
        )
        agg_convs = [
            TCConv2d.from_pytorch(
                sd[f"conv{i}.weight"],
                sd.get(f"conv{i}.bias"),
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )
            for i in (1, 2, 3, 4)
        ]
        score_head = [
            TCConv2d.from_pytorch(
                sd[f"score_head.{l_idx}.weight"],
                sd.get(f"score_head.{l_idx}.bias"),
                pad=0 if s_idx == 0 else 1,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )
            for s_idx, l_idx in enumerate((0, 2, 4, 6))
        ]
        desc_head = ALIKEDSDDH(
            off0=TCConv2d.from_pytorch(
                sd["desc_head.offset_conv.0.weight"],
                sd["desc_head.offset_conv.0.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            off2=TCConv2d.from_pytorch(
                sd["desc_head.offset_conv.2.weight"],
                sd["desc_head.offset_conv.2.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            sf_conv=TCConv2d.from_pytorch(
                sd["desc_head.sf_conv.weight"],
                None,
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            agg_weights=np.ascontiguousarray(sd["desc_head.agg_weights"], dtype=np.float32),
        )
        return stage_module_to_device(cls(block1, block2, block3, block4, agg_convs, score_head, desc_head))


def _pad_replicate_div32(img_bhwc: np.ndarray, div_by: int = 32) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    H, W = img_bhwc.shape[1], img_bhwc.shape[2]
    pad_ht = (((H // div_by) + 1) * div_by - H) % div_by
    pad_wd = (((W // div_by) + 1) * div_by - W) % div_by
    pl, pr = pad_wd // 2, pad_wd - pad_wd // 2
    pt, pb = pad_ht // 2, pad_ht - pad_ht // 2
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return img_bhwc, (0, 0, 0, 0)
    return np.pad(img_bhwc, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="edge"), (pt, pb, pl, pr)


def _aliked_target_hw(h: int, w: int, max_image_size: int) -> Tuple[int, int]:
    if max_image_size > 0 and max(h, w) > max_image_size:
        scale = float(max_image_size) / float(max(h, w))
        return max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    return h, w


def _preprocess_rgb_aliked(rgb: np.ndarray, max_image_size: int) -> Tuple[np.ndarray, float, float]:
    work = normalize_rgb_host(rgb, owner="ALIKED", keep_uint8=True)
    H, W = work.shape[:2]
    Hr, Wr = _aliked_target_hw(H, W, max_image_size)
    if Hr != H or Wr != W:
        rgb_r = cv2.resize(work, (Wr, Hr), interpolation=cv2.INTER_AREA)
    else:
        rgb_r = work
    arr = np.ascontiguousarray(rgb_r)
    return arr, float(W) / float(Wr), float(H) / float(Hr)


def _select_spatial_grid_indices(
    ys: np.ndarray, xs: np.ndarray, scores: np.ndarray, height: int, width: int, max_kpts: int, grid_cols: int, grid_rows: int
) -> np.ndarray:
    n = int(xs.size)
    if n == 0 or max_kpts <= 0:
        return np.zeros((0,), dtype=np.int32)
    if n <= max_kpts:
        return np.argsort(-scores, kind="mergesort").astype(np.int32)
    cols, rows = max(1, int(grid_cols)), max(1, int(grid_rows))
    cx = np.clip((xs * cols) // max(1, width), 0, cols - 1).astype(np.int32)
    cy = np.clip((ys * rows) // max(1, height), 0, rows - 1).astype(np.int32)
    cell_ids = cy * cols + cx
    ord_cell = np.lexsort((-scores, cell_ids))
    c_sorted = cell_ids[ord_cell]
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = c_sorted[1:] != c_sorted[:-1]
    starts = np.nonzero(is_new)[0]
    counts = np.diff(np.append(starts, n))
    rank_in_cell = np.arange(n, dtype=np.int32) - np.repeat(starts, counts)
    ord_rr = np.lexsort((-scores[ord_cell], rank_in_cell))
    return ord_cell[ord_rr[: int(max_kpts)]].astype(np.int32)


class ALIKEDPretrainedJAX:
    """High-level inference extractor wrapping Flax NNX :class:`ALIKED`."""

    def __init__(
        self,
        config: Optional[ALIKEDLightGlueConfig] = None,
        *,
        state_dict: Optional[Dict[str, np.ndarray]] = None,
        use_fp16_tc: Optional[bool] = None,
        model: Optional[ALIKED] = None,
    ) -> None:
        self.cfg = config or ALIKEDLightGlueConfig(enabled=True)
        model_name = str(self.cfg.model_name).lower()
        if model_name not in ALIKED_SPECS:
            raise ValueError(f"Unknown ALIKED model '{self.cfg.model_name}'. Expected one of: {list(ALIKED_SPECS)}")
        self.model_name = model_name
        self.spec = ALIKED_SPECS[model_name]

        if model is not None:
            self.model = model
            self.use_fp16_tc = bool(getattr(model.block1.conv1, "use_fp16_tc", False))
        else:
            eff_fp16 = self.cfg.use_fp16_tc if use_fp16_tc is None else bool(use_fp16_tc)
            self.use_fp16_tc = bool(eff_fp16 and gpu_fp16_tc_available())
            if state_dict is None:
                ckpt_path = (
                    Path(self.cfg.weights_path)
                    if self.cfg.weights_path is not None
                    else download_cached_file(
                        ALIKED_MODEL_URLS[model_name],
                        default_cache_dir(self.cfg.cache_dir) / f"{model_name}.pth",
                        min_bytes=200_000,
                    )
                )
                state_dict = load_pytorch_checkpoint_numpy(ckpt_path)
            self.model = ALIKED.from_state_dict(state_dict, use_fp16_tc=self.use_fp16_tc)

    @property
    def _state(self):
        return nnx.state(self.model)

    def _dense_jit(self, state: nnx.State, img_bhwc: jax.Array) -> Tuple[jax.Array, jax.Array]:
        return nnx_apply_jit(nnx.graphdef(self.model), state, img_bhwc)

    def forward_dense_padded(self, img_bchw: np.ndarray | jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Run dense encoder + score head on a div-32 padded ``(B, 3, H, W)`` image (returns NCHW)."""
        x_nhwc = jnp.transpose(jnp.asarray(img_bchw, dtype=jnp.float32), (0, 2, 3, 1))
        feat_bhwc, score_bhw1 = nnx_call(self.model, x_nhwc)
        return jnp.transpose(feat_bhwc, (0, 3, 1, 2)), jnp.transpose(score_bhw1, (0, 3, 1, 2))

    def _select_candidates_cpu(
        self,
        nms_hw: np.ndarray,
        sc_hw: np.ndarray,
        *,
        mask: Optional[np.ndarray] = None,
        sx: float = 1.0,
        sy: float = 1.0,
        orig_w: int = 0,
        orig_h: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        max_kpts = int(self.cfg.max_num_keypoints)
        if max_kpts <= 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

        H, W = sc_hw.shape
        nms_np = nms_hw.copy()
        r = max(0, int(self.cfg.nms_radius))
        if r > 0:
            if H > 2 * r and W > 2 * r:
                nms_np[:r, :] = 0.0
                nms_np[H - r :, :] = 0.0
                nms_np[:, :r] = 0.0
                nms_np[:, W - r :] = 0.0
            else:
                nms_np[:] = 0.0

        th = float(self.cfg.detection_threshold)
        if th > 0.0:
            ys, xs = np.nonzero(nms_np > th)
            if ys.size == 0:
                ys, xs = np.nonzero(nms_np > float(sc_hw.mean()))
        else:
            ys, xs = np.nonzero(nms_np > float(sc_hw.mean()))

        if ys.size == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

        if mask is not None and mask.size > 0:
            ow_eff = orig_w if orig_w > 0 else W
            oh_eff = orig_h if orig_h > 0 else H
            cand_xy = np.stack([xs.astype(np.float32) * float(sx), ys.astype(np.float32) * float(sy)], axis=-1)
            keep_m = keypoints_in_mask(cand_xy, mask, ow_eff, oh_eff)
            ys, xs = ys[keep_m], xs[keep_m]
            if ys.size == 0:
                return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32)

        cand_scores = sc_hw[ys, xs]
        if self.cfg.keep_mode == "spatial_grid":
            sel = _select_spatial_grid_indices(
                ys, xs, cand_scores, H, W, max_kpts, self.cfg.spatial_grid_cols, self.cfg.spatial_grid_rows
            )
        elif ys.size > max_kpts:
            sel = np.argpartition(-cand_scores, max_kpts)[:max_kpts]
            sel = sel[np.argsort(-cand_scores[sel])]
        else:
            sel = np.argsort(-cand_scores)
        return ys[sel].astype(np.int32), xs[sel].astype(np.int32)

    def _preprocess_one_any(
        self, rgb: np.ndarray | jax.Array
    ) -> Tuple[np.ndarray | jax.Array, float, float, int, int, str]:
        if is_jax_array(rgb):
            if rgb.size == 0 or rgb.ndim not in (2, 3) or rgb.shape[0] == 0 or rgb.shape[1] == 0:
                raise ValueError(f"Expected non-empty 2D or 3D image for ALIKED, got shape {rgb.shape}")
            H, W = int(rgb.shape[0]), int(rgb.shape[1])
            Hr, Wr = _aliked_target_hw(H, W, self.cfg.max_image_size)
            arr = _preprocess_rgb_aliked_jax(rgb, Hr, Wr)
            return arr, float(W) / float(Wr), float(H) / float(Hr), Hr, Wr, str(arr.dtype)
        arr_np, sx_r, sy_r = _preprocess_rgb_aliked(rgb, self.cfg.max_image_size)
        return arr_np, sx_r, sy_r, int(arr_np.shape[0]), int(arr_np.shape[1]), str(arr_np.dtype)

    def extract(
        self,
        rgb: np.ndarray | jax.Array,
        orig_size: Optional[Tuple[int, int]] = None,
        *,
        mask: Optional[np.ndarray] = None,
    ) -> ImageFeatures:
        return self.extract_batch(
            [rgb],
            orig_sizes=[orig_size] if orig_size is not None else None,
            masks=[mask] if mask is not None else None,
            batch_size=1,
        )[0]

    def extract_batch(
        self,
        rgbs: Sequence[np.ndarray | jax.Array],
        orig_sizes: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        *,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        batch_size: int = 4,
    ) -> List[ImageFeatures]:
        """Extract ALIKED features with fused on-device pad/NMS/selection/SDDH and 2-deep pipelining."""
        n = len(rgbs)
        if n == 0:
            return []
        groups: Dict[Tuple[int, int, str], List[Tuple[int, np.ndarray | jax.Array, float, float, int, int]]] = {}
        for idx, rgb in enumerate(rgbs):
            oh, ow = (
                (int(orig_sizes[idx][1]), int(orig_sizes[idx][0]))
                if (orig_sizes and orig_sizes[idx])
                else (int(rgb.shape[0]), int(rgb.shape[1]))
            )
            arr, sx_r, sy_r, Hr, Wr, dt_str = self._preprocess_one_any(rgb)
            sx = sx_r * (float(ow) / float(max(1, int(rgb.shape[1]))))
            sy = sy_r * (float(oh) / float(max(1, int(rgb.shape[0]))))
            groups.setdefault((Hr, Wr, dt_str), []).append((idx, arr, sx, sy, ow, oh))

        dim = int(self.model.desc_head.agg_weights[...].shape[-1])
        out: List[Optional[ImageFeatures]] = [None] * n
        max_kpts = int(self.cfg.max_num_keypoints)
        if max_kpts <= 0:
            for items in groups.values():
                for orig_idx, _arr, _sx, _sy, ow, oh in items:
                    out[orig_idx] = ImageFeatures(
                        keypoints=np.zeros((0, 4), dtype=np.float32),
                        descriptors=np.zeros((0, dim), dtype=np.float32),
                        responses=np.zeros((0,), dtype=np.float32),
                        width=int(ow),
                        height=int(oh),
                    )
            return [o for o in out if o is not None]

        bs = max(1, int(batch_size))
        subpixel = bool(self.cfg.subpixel)
        nms_radius = max(0, int(self.cfg.nms_radius))
        dense_gd, dense_st = fast_nnx_split(self.model)
        has_any_mask = masks is not None and any(m is not None and m.size > 0 for m in masks)

        def _stack_chunk(
            pad_chunk: Sequence[Tuple[int, np.ndarray | jax.Array, float, float, int, int]]
        ) -> jax.Array:
            if any(is_jax_array(c[1]) for c in pad_chunk):
                return jnp.stack([jnp.asarray(c[1]) for c in pad_chunk], axis=0)
            return jax.device_put(np.stack([c[1] for c in pad_chunk], axis=0))

        if not has_any_mask:
            th_arr = np.float32(self.cfg.detection_threshold)
            keep_sg = self.cfg.keep_mode == "spatial_grid"
            grid_cols = max(1, int(self.cfg.spatial_grid_cols))
            grid_rows = max(1, int(self.cfg.spatial_grid_rows))

            def _enqueue_fused():
                for _hw, items in groups.items():
                    for chunk, pad_chunk, real_n in iter_padded_chunks(items, bs):
                        x_j = _stack_chunk(pad_chunk)
                        dev_out = _aliked_extract_fused_jit(
                            dense_gd,
                            dense_st,
                            x_j,
                            th_arr,
                            nms_radius=nms_radius,
                            max_kpts=max_kpts,
                            keep_spatial_grid=keep_sg,
                            grid_cols=grid_cols,
                            grid_rows=grid_rows,
                            subpixel=subpixel,
                        )
                        yield (chunk, real_n), dev_out

            for (chunk, real_n), host_out in iter_async_device_get(_enqueue_fused(), prefetch=2):
                kpt_np_b = np.asarray(host_out[0], dtype=np.float32)[:real_n]
                sc_kpt_np_b = np.asarray(host_out[1], dtype=np.float32)[:real_n]
                desc_np_b = np.asarray(host_out[2], dtype=np.float32)[:real_n]
                valid_np_b = np.asarray(host_out[3], dtype=bool)[:real_n]
                for k, (orig_idx, _arr, sx, sy, ow, oh) in enumerate(chunk):
                    v_mask = valid_np_b[k]
                    nk = int(np.sum(v_mask))
                    if nk == 0:
                        out[orig_idx] = ImageFeatures(
                            keypoints=np.zeros((0, 4), dtype=np.float32),
                            descriptors=np.zeros((0, dim), dtype=np.float32),
                            responses=np.zeros((0,), dtype=np.float32),
                            width=int(ow),
                            height=int(oh),
                        )
                        continue
                    xy = kpt_np_b[k, v_mask]
                    kpt_out = np.zeros((nk, 4), dtype=np.float32)
                    kpt_out[:, 0] = xy[:, 0] * float(sx)
                    kpt_out[:, 1] = xy[:, 1] * float(sy)
                    kpt_out[:, 2] = 1.0
                    kpt_out[:, 3] = 0.0
                    out[orig_idx] = ImageFeatures(
                        keypoints=kpt_out,
                        descriptors=np.ascontiguousarray(desc_np_b[k, v_mask], dtype=np.float32),
                        responses=np.ascontiguousarray(sc_kpt_np_b[k, v_mask], dtype=np.float32),
                        width=int(ow),
                        height=int(oh),
                    )
            return [o for o in out if o is not None]

        # Masked fallback path (still uses fused pad+dense+NMS+unpad JIT!)
        desc_gd, desc_st = fast_nnx_split(self.model.desc_head)
        for _hw, items in groups.items():
            for chunk, pad_chunk, real_n in iter_padded_chunks(items, bs):
                eff_bs = len(pad_chunk)
                x_j = _stack_chunk(pad_chunk)
                feat_un, score_un, nms_un = _aliked_dense_nms_unpad_jit(
                    dense_gd, dense_st, x_j, nms_radius=nms_radius
                )
                nms_h, sc_h = jax.device_get((nms_un, score_un))
                nms_np_b = np.asarray(nms_h, dtype=np.float32)[:real_n]
                sc_np_b = np.asarray(sc_h, dtype=np.float32)[:real_n]
                sels = [
                    self._select_candidates_cpu(
                        nms_np_b[k],
                        sc_np_b[k],
                        mask=(masks[orig_idx] if masks is not None else None),
                        sx=sx,
                        sy=sy,
                        orig_w=ow,
                        orig_h=oh,
                    )
                    for k, (orig_idx, _arr, sx, sy, ow, oh) in enumerate(chunk)
                ]
                max_n = max((int(y_s.size) for y_s, _x_s in sels), default=0)

                if max_n == 0:
                    for orig_idx, _arr, _sx, _sy, ow, oh in chunk:
                        out[orig_idx] = ImageFeatures(
                            keypoints=np.zeros((0, 4), dtype=np.float32),
                            descriptors=np.zeros((0, dim), dtype=np.float32),
                            responses=np.zeros((0,), dtype=np.float32),
                            width=int(ow),
                            height=int(oh),
                        )
                    continue

                b_n = bucket_size(max_n, min_bucket=256)
                ys_pad_b = np.zeros((eff_bs, b_n), dtype=np.int32)
                xs_pad_b = np.zeros((eff_bs, b_n), dtype=np.int32)
                counts = []
                for k, (y_s, x_s) in enumerate(sels):
                    nk = int(y_s.size)
                    counts.append(nk)
                    if nk > 0:
                        ys_pad_b[k, :nk] = y_s
                        xs_pad_b[k, :nk] = x_s

                ys_j, xs_j = jax.device_put((ys_pad_b, xs_pad_b))
                kpt_b, sc_kpt_b, desc_b = _aliked_sddh_batch_jit(
                    desc_gd, desc_st, feat_un, score_un, ys_j, xs_j, subpixel=subpixel, nms_radius=nms_radius
                )
                kpt_h, sc_kpt_h, desc_h = jax.device_get((kpt_b, sc_kpt_b, desc_b))
                kpt_np_b = np.asarray(kpt_h, dtype=np.float32)[:real_n]
                sc_kpt_np_b = np.asarray(sc_kpt_h, dtype=np.float32)[:real_n]
                desc_np_b = np.asarray(desc_h, dtype=np.float32)[:real_n]

                for k, (orig_idx, _arr, sx, sy, ow, oh) in enumerate(chunk):
                    nk = counts[k]
                    if nk == 0:
                        out[orig_idx] = ImageFeatures(
                            keypoints=np.zeros((0, 4), dtype=np.float32),
                            descriptors=np.zeros((0, dim), dtype=np.float32),
                            responses=np.zeros((0,), dtype=np.float32),
                            width=int(ow),
                            height=int(oh),
                        )
                        continue
                    kpt_out = np.zeros((nk, 4), dtype=np.float32)
                    kpt_out[:, 0] = kpt_np_b[k, :nk, 0] * float(sx)
                    kpt_out[:, 1] = kpt_np_b[k, :nk, 1] * float(sy)
                    kpt_out[:, 2] = 1.0
                    kpt_out[:, 3] = 0.0
                    desc, scores = desc_np_b[k, :nk], sc_kpt_np_b[k, :nk]
                    if masks is not None and masks[orig_idx] is not None:
                        keep = keypoints_in_mask(kpt_out, masks[orig_idx], ow, oh)
                        kpt_out, desc, scores = kpt_out[keep], desc[keep], scores[keep]
                    out[orig_idx] = ImageFeatures(
                        keypoints=kpt_out, descriptors=desc, responses=scores, width=int(ow), height=int(oh)
                    )
        return [o for o in out if o is not None]


ALIKEDExtractor = ALIKEDPretrainedJAX

__all__ = [
    "ALIKED",
    "ALIKEDConvBlock",
    "ALIKEDDCNResBlock",
    "ALIKEDExtractor",
    "ALIKEDPretrainedJAX",
    "ALIKEDResBlock",
    "ALIKEDSDDH",
    "ALIKED_MODEL_URLS",
    "ALIKED_SPECS",
    "deform_conv2d_nchw",
    "deform_conv2d_nhwc",
]

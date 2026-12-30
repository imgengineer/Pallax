"""RoMa v2 architecture specification, checkpoint packing, RoPE & local correlation primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic import mosaic_local_correlation_nhwc
from pallax.nn.ops import (
    ViTBlockStack,
    build_axial_rope_2d,
    compute_dino_global_descriptor,
    conv2d_nhwc,
    grid_sample_nhwc_zero as bhwc_grid_sample_zero_jax,
    layer_norm_f32,
    oihw_to_hwio_np,
    weight_np_dtype,
)

ROMAV2_CHECKPOINT_URL = (
    "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt"
)

ROMAV2_SETTINGS: Dict[str, Tuple[int, int, Optional[int], Optional[int], bool]] = {
    # (H_lr, W_lr, H_hr, W_hr, default_bidirectional)
    "turbo": (320, 320, None, None, False),
    "fast": (512, 512, None, None, False),
    "base": (640, 640, None, None, False),
    "fast_bidir": (512, 512, None, None, True),
    "mega1500": (800, 800, 1024, 1024, True),
    "precise": (800, 800, 1280, 1280, True),
}


def _build_axial_rope_sincos(H: int, W: int, periods: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact ``RopePositionEmbedding`` with ``normalize_coords='separate'`` at eval time."""
    return build_axial_rope_2d(H, W, periods=periods)


def _get_normalized_grid_jax(B: int, H: int, W: int) -> jnp.ndarray:
    """Exact ``romav2.geometry.get_normalized_grid`` (``(B, H, W, 2)`` in ``(x, y)`` order)."""
    ys = jnp.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=jnp.float32) if H > 1 else jnp.zeros((1,), dtype=jnp.float32)
    xs = jnp.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=jnp.float32) if W > 1 else jnp.zeros((1,), dtype=jnp.float32)
    gy, gx = jnp.meshgrid(ys, xs, indexing="ij")
    grid = jnp.stack([gx, gy], axis=-1)[None]
    return jnp.broadcast_to(grid, (B, H, W, 2))


def local_correlation_scan_jax(
    f0_bhwc: jnp.ndarray,
    f1_bhwc: jnp.ndarray,
    warp_bhw2: jnp.ndarray,
    local_radius: int,
    *,
    nhwc: bool = False,
) -> jnp.ndarray:
    """Memory-fused exact ``romav2.local_correlation`` (Mosaic GPU + factorized XLA fallback).

    Returns ``(B, K, H, W)`` by default (or ``(B, H, W, K)`` when ``nhwc=True``) without
    allocating a ``(B, H, W, K, C)`` tensor in VRAM.
    """
    return mosaic_local_correlation_nhwc(
        f0_bhwc, f1_bhwc, warp_bhw2, local_radius, nhwc=nhwc
    )


@dataclass(frozen=True)
class RoMaV2ArchSpec:
    """Immutable, hashable architecture specification inferred from a RoMa v2 checkpoint."""

    dino_depth: int
    dino_dim: int
    dino_patch: int
    dino_heads: int
    dino_n_reg: int
    mv_depth: int
    mv_dim: int
    mv_heads: int
    ref_hidden: Tuple[Tuple[int, int], ...]
    has_mv_ls: bool
    has_dino_ls: bool
    dpt_features: int
    dpt_out_channels: Tuple[int, ...]

    def ref_hidden_for(self, scale: int) -> int:
        for s, cnt in self.ref_hidden:
            if s == scale:
                return cnt
        raise KeyError(scale)

    def __getitem__(self, key: str) -> object:
        if key == "ref_hidden":
            return dict(self.ref_hidden)
        return getattr(self, key)


def _infer_romav2_dims(sd: Dict[str, np.ndarray]) -> RoMaV2ArchSpec:
    """Infer architecture dimensions directly from state_dict keys (supports real & mini tests)."""
    dino_depth = 0
    while f"f.blocks.{dino_depth}.norm1.weight" in sd:
        dino_depth += 1
    mv_depth = 0
    while f"matcher.mv_vit.blocks.{mv_depth}.norm1.weight" in sd:
        mv_depth += 1

    dino_dim = int(sd["f.cls_token"].shape[-1])
    dino_patch = int(sd["f.patch_embed.proj.weight"].shape[-1])
    dino_periods = int(sd["f.rope_embed.periods"].shape[0])
    dino_head_dim = dino_periods * 4
    dino_heads = dino_dim // dino_head_dim
    dino_n_reg = int(sd["f.storage_tokens"].shape[1]) if "f.storage_tokens" in sd else 0

    mv_dim = int(sd["matcher.mv_vit.norm.weight"].shape[0])
    mv_periods = int(sd["matcher.mv_vit.rope_embed.periods"].shape[0])
    mv_head_dim = mv_periods * 4
    mv_heads = mv_dim // mv_head_dim

    ref_hidden: Dict[int, int] = {}
    for ps in (4, 2, 1):
        cnt = 0
        while f"refiners.{ps}.hidden_blocks.{cnt}.conv_depthwise.weight" in sd:
            cnt += 1
        ref_hidden[ps] = cnt

    has_mv_ls = "matcher.mv_vit.blocks.0.ls1.gamma" in sd
    has_dino_ls = "f.blocks.0.ls1.gamma" in sd
    dpt_features = int(sd["matcher.head.scratch.layer1_rn.weight"].shape[0])
    dpt_out_channels = tuple(int(sd[f"matcher.head.projects.{i}.weight"].shape[0]) for i in range(4))

    return RoMaV2ArchSpec(
        dino_depth=dino_depth,
        dino_dim=dino_dim,
        dino_patch=dino_patch,
        dino_heads=dino_heads,
        dino_n_reg=dino_n_reg,
        mv_depth=mv_depth,
        mv_dim=mv_dim,
        mv_heads=mv_heads,
        ref_hidden=tuple((ps, ref_hidden[ps]) for ps in (4, 2, 1)),
        has_mv_ls=has_mv_ls,
        has_dino_ls=has_dino_ls,
        dpt_features=dpt_features,
        dpt_out_channels=dpt_out_channels,
    )


def _pack_vit_block_stack(
    sd: Dict[str, np.ndarray],
    prefix: str,
    depth: int,
    dim: int,
    num_heads: int,
    *,
    use_fp16_tc: bool = False,
    has_layerscale: bool = True,
    masked_k_bias: bool = False,
    device_put: bool = True,
) -> Dict[str, Any]:
    """Pack a stack of ViT blocks into contiguous ``(L, ...)`` arrays directly in target dtype."""
    _ = num_heads
    zeros_c = np.zeros((dim,), dtype=np.float32)
    ones_c = np.ones((dim,), dtype=np.float32)
    n1_w, n1_b, n2_w, n2_b = [], [], [], []
    q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b = [], [], [], [], [], [], [], []
    fc1_w, fc1_b, fc2_w, fc2_b, ls1, ls2 = [], [], [], [], [], []

    for i in range(depth):
        p = f"{prefix}.{i}"
        n1_w.append(sd[f"{p}.norm1.weight"].astype(np.float32, copy=False))
        n1_b.append(sd[f"{p}.norm1.bias"].astype(np.float32, copy=False))
        n2_w.append(sd[f"{p}.norm2.weight"].astype(np.float32, copy=False))
        n2_b.append(sd[f"{p}.norm2.bias"].astype(np.float32, copy=False))

        wqkv = sd[f"{p}.attn.qkv.weight"].astype(np.float32, copy=False)
        wq, wk, wv = np.split(wqkv, 3, axis=0)
        q_w.append(wq.T)
        k_w.append(wk.T)
        v_w.append(wv.T)

        if f"{p}.attn.qkv.bias" in sd:
            bqkv = sd[f"{p}.attn.qkv.bias"].astype(np.float32, copy=False)
            bq, bk, bv = np.split(bqkv, 3, axis=0)
            # LinearKMaskedBias zeroes K bias at forward time when bias_mask is present.
            if masked_k_bias and f"{p}.attn.qkv.bias_mask" in sd:
                bk = zeros_c
        else:
            bq, bk, bv = zeros_c, zeros_c, zeros_c
        q_b.append(bq)
        k_b.append(bk)
        v_b.append(bv)

        o_w.append(sd[f"{p}.attn.proj.weight"].astype(np.float32, copy=False).T)
        o_b.append(sd[f"{p}.attn.proj.bias"].astype(np.float32, copy=False) if f"{p}.attn.proj.bias" in sd else zeros_c)

        w1 = sd[f"{p}.mlp.fc1.weight"].astype(np.float32, copy=False).T
        fc1_w.append(w1)
        fc1_b.append(
            sd[f"{p}.mlp.fc1.bias"].astype(np.float32, copy=False)
            if f"{p}.mlp.fc1.bias" in sd
            else np.zeros((w1.shape[1],), dtype=np.float32)
        )
        fc2_w.append(sd[f"{p}.mlp.fc2.weight"].astype(np.float32, copy=False).T)
        fc2_b.append(sd[f"{p}.mlp.fc2.bias"].astype(np.float32, copy=False) if f"{p}.mlp.fc2.bias" in sd else zeros_c)

        ls1.append(sd[f"{p}.ls1.gamma"].astype(np.float32, copy=False) if (has_layerscale and f"{p}.ls1.gamma" in sd) else ones_c)
        ls2.append(sd[f"{p}.ls2.gamma"].astype(np.float32, copy=False) if (has_layerscale and f"{p}.ls2.gamma" in sd) else ones_c)

    w_np_dt = weight_np_dtype(use_fp16_tc)
    layers_np: Dict[str, np.ndarray] = {
        "n1_w": np.stack(n1_w, axis=0).astype(np.float32, copy=False),
        "n1_b": np.stack(n1_b, axis=0).astype(np.float32, copy=False),
        "n2_w": np.stack(n2_w, axis=0).astype(np.float32, copy=False),
        "n2_b": np.stack(n2_b, axis=0).astype(np.float32, copy=False),
        "q_w": np.stack(q_w, axis=0).astype(w_np_dt, copy=False),
        "q_b": np.stack(q_b, axis=0).astype(np.float32, copy=False),
        "k_w": np.stack(k_w, axis=0).astype(w_np_dt, copy=False),
        "k_b": np.stack(k_b, axis=0).astype(np.float32, copy=False),
        "v_w": np.stack(v_w, axis=0).astype(w_np_dt, copy=False),
        "v_b": np.stack(v_b, axis=0).astype(np.float32, copy=False),
        "o_w": np.stack(o_w, axis=0).astype(w_np_dt, copy=False),
        "o_b": np.stack(o_b, axis=0).astype(np.float32, copy=False),
        "fc1_w": np.stack(fc1_w, axis=0).astype(w_np_dt, copy=False),
        "fc1_b": np.stack(fc1_b, axis=0).astype(np.float32, copy=False),
        "fc2_w": np.stack(fc2_w, axis=0).astype(w_np_dt, copy=False),
        "fc2_b": np.stack(fc2_b, axis=0).astype(np.float32, copy=False),
        "ls1": np.stack(ls1, axis=0).astype(np.float32, copy=False),
        "ls2": np.stack(ls2, axis=0).astype(np.float32, copy=False),
    }
    return jax.device_put(layers_np) if device_put else layers_np


def _pack_dino_params(
    sd: Dict[str, np.ndarray],
    dims: RoMaV2ArchSpec,
    *,
    use_fp16_tc: bool = False,
) -> Dict[str, object]:
    """Pack RoMa v2 DINOv3 ViT weights into a flat JAX param dict (pre-cast to FP16 when enabled)."""
    w_np_dt = weight_np_dtype(use_fp16_tc)
    D = int(dims.dino_dim)
    layers_np = _pack_vit_block_stack(
        sd,
        "f.blocks",
        int(dims.dino_depth),
        D,
        int(dims.dino_heads),
        use_fp16_tc=use_fp16_tc,
        has_layerscale=bool(dims.has_dino_ls),
        masked_k_bias=True,
        device_put=False,
    )
    packed_np: Dict[str, Any] = {
        "patch_w": oihw_to_hwio_np(sd["f.patch_embed.proj.weight"], dtype=w_np_dt),
        "patch_b": np.ascontiguousarray(sd["f.patch_embed.proj.bias"], dtype=np.float32),
        "cls_tok": np.ascontiguousarray(sd["f.cls_token"], dtype=np.float32),
        "storage_tok": (
            np.ascontiguousarray(sd["f.storage_tokens"], dtype=np.float32)
            if int(dims.dino_n_reg) > 0
            else None
        ),
        "rope_periods": np.ascontiguousarray(sd["f.rope_embed.periods"], dtype=np.float32),
        "norm_w": np.ascontiguousarray(sd["f.norm.weight"], dtype=np.float32),
        "norm_b": np.ascontiguousarray(sd["f.norm.bias"], dtype=np.float32),
        "layers": layers_np,
    }
    return jax.device_put(packed_np)


def _dinov3_backbone_forward(
    img_nhwc: jnp.ndarray,
    params: Dict[str, Any],
    *,
    num_heads: int,
    patch_size: int = 16,
    layer_idx: Tuple[int, int] = (11, 17),
    use_fp16_tc: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compat adapter delegating packed-dict DINOv3 forward to :class:`ViTBlockStack`."""
    B, H, W, _ = img_nhwc.shape
    Hp, Wp = H // patch_size, W // patch_size
    patches = conv2d_nhwc(
        img_nhwc, params["patch_w"], params["patch_b"], pad="VALID", stride=patch_size, use_fp16_tc=use_fp16_tc
    )
    D = patches.shape[-1]
    tokens = patches.reshape(B, Hp * Wp, D)
    cls_tok = jnp.broadcast_to(params["cls_tok"], (B, 1, D))
    st = params["storage_tok"]
    if st is not None:
        reg_tok = jnp.broadcast_to(st, (B, st.shape[1], D))
        x = jnp.concatenate([cls_tok, reg_tok, tokens], axis=1)
        prefix = 1 + int(st.shape[1])
    else:
        x = jnp.concatenate([cls_tok, tokens], axis=1)
        prefix = 1

    sin, cos = _build_axial_rope_sincos(Hp, Wp, params["rope_periods"])
    blocks = ViTBlockStack(
        params["layers"],
        num_heads=num_heads,
        layer_norm_eps=1e-5,
        use_gated_mlp=False,
        use_fp16_tc=use_fp16_tc,
    )
    h_last, h_l0, h_l1 = blocks.scan_capture_two(
        x,
        layer_idx,
        prefix=prefix,
        rope_sin=sin[None, :, None, :],
        rope_cos=cos[None, :, None, :],
    )

    nw, nb = params["norm_w"], params["norm_b"]
    f0 = layer_norm_f32(h_l0[:, prefix:, :], nw, nb, 1e-5).reshape(B, Hp, Wp, D)
    f1 = layer_norm_f32(h_l1[:, prefix:, :], nw, nb, 1e-5).reshape(B, Hp, Wp, D)
    h_last_n = layer_norm_f32(h_last, nw, nb, 1e-5)
    global_desc = compute_dino_global_descriptor(h_last_n[:, 0, :], h_last_n[:, prefix:, :])
    return f0, f1, global_desc


__all__ = [
    "ROMAV2_CHECKPOINT_URL",
    "ROMAV2_SETTINGS",
    "RoMaV2ArchSpec",
    "_build_axial_rope_sincos",
    "_dinov3_backbone_forward",
    "_get_normalized_grid_jax",
    "_infer_romav2_dims",
    "_pack_dino_params",
    "_pack_vit_block_stack",
    "bhwc_grid_sample_zero_jax",
    "local_correlation_scan_jax",
]

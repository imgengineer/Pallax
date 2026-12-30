"""Flax NNX DINOv2 & DINOv3 Vision Transformer backbone, global retriever, and hybrid local extractor.

Implements DINOv2, DINOv2-with-registers, and DINOv3 as a genuine ``flax.nnx.Module``
(``DINOBackbone``) with single-compiled ``jax.lax.scan`` Transformer blocks, FP16
Tensor Core matmuls/attention, exact FP32 LayerNorm & 2D axial box RoPE, and
zero-PyTorch safetensors weight loading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.config import DINOConfig
from pallax.features.sift import ImageFeatures, keypoints_in_mask
from pallax.nn.checkpoints import (
    download_hf_safetensors_model,
    load_model_dir_tensors,
    load_safetensors_numpy as load_safetensors_numpy,
    save_safetensors_numpy as save_safetensors_numpy,
)
from pallax.nn.ops import (
    IMAGENET_MEAN as IMAGENET_MEAN,
    IMAGENET_STD as IMAGENET_STD,
    LayerNormF32,
    TCConv2d,
    ViTBlockStack,
    build_axial_rope_2d,
    compute_dino_global_descriptor,
    fast_nnx_split,
    gpu_fp16_tc_available,
    is_jax_array,
    iter_async_device_get,
    iter_padded_chunks,
    nnx_apply_jit,
    nnx_call,
    normalize_rgb_host,
    normalize_rgb_jax,
    preprocess_rgb_batch_imagenet_jax,
    stage_module_to_device,
    weight_np_dtype,
)

try:
    import cv2  # type: ignore

    _HAS_OPENCV = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAS_OPENCV = False

DINO_MODEL_PRESETS: Dict[str, str] = {
    "dinov3-vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3-vith16plus": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    "dinov2-vits14": "facebook/dinov2-with-registers-small",
    "dinov2-vits14-reg": "facebook/dinov2-with-registers-small",
    "dinov2-vitb14": "facebook/dinov2-with-registers-base",
    "dinov2-vitb14-reg": "facebook/dinov2-with-registers-base",
    "dinov2-vitl14": "facebook/dinov2-with-registers-large",
    "dinov2-vitl14-reg": "facebook/dinov2-with-registers-large",
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
}


def resolve_dino_repo_id(model_name: str) -> str:
    """Resolve a preset alias (e.g. ``'dinov3-vits16'``) to its HuggingFace repo ID."""
    return DINO_MODEL_PRESETS.get(model_name, model_name)


def download_hf_dino_model(
    model_name: str,
    cache_dir: Optional[str | Path] = None,
    hf_token: Optional[str] = None,
) -> Tuple[dict, Path]:
    """Resolve and cache a DINOv2/DINOv3 model directory containing ``config.json`` + safetensors."""
    return download_hf_safetensors_model(
        model_name,
        cache_dir=cache_dir,
        hf_token=hf_token,
        repo_resolver=resolve_dino_repo_id,
        user_agent="pallax-dino/1.0",
    )


@dataclass(frozen=True)
class DINOArchSpec:
    """Architecture metadata extracted from HuggingFace ``config.json``."""

    family: str  # "dinov2" or "dinov3"
    patch_size: int
    hidden_size: int
    num_heads: int
    num_layers: int
    num_register_tokens: int
    layer_norm_eps: float
    rope_theta: float
    use_gated_mlp: bool
    pos_grid_size: int  # DINOv2 base patch grid side length (0 for DINOv3)


def _parse_dino_arch(cfg: dict, tensors: Dict[str, np.ndarray]) -> DINOArchSpec:
    model_type = str(cfg.get("model_type", "")).lower()
    if model_type == "dinov3_vit" or "dinov3" in " ".join(cfg.get("architectures", [])).lower():
        family = "dinov3"
        patch_size = int(cfg.get("patch_size", 16))
        eps = float(cfg.get("layer_norm_eps", 1e-5))
        use_gated = bool(cfg.get("use_gated_mlp", False))
        pos_grid = 0
    elif model_type in ("dinov2", "dinov2_with_registers") or "dinov2" in " ".join(
        cfg.get("architectures", [])
    ).lower():
        family = "dinov2"
        patch_size = int(cfg.get("patch_size", 14))
        eps = float(cfg.get("layer_norm_eps", 1e-6))
        use_gated = bool(cfg.get("use_swiglu_ffn", False))
        if "embeddings.position_embeddings" not in tensors:
            raise ValueError("DINOv2 checkpoint is missing embeddings.position_embeddings")
        n_pos = int(tensors["embeddings.position_embeddings"].shape[1]) - 1
        pos_grid = int(round(np.sqrt(n_pos)))
        if pos_grid * pos_grid != n_pos:
            raise ValueError(f"Non-square DINOv2 position_embeddings count: {n_pos}")
    else:
        raise ValueError(f"Unsupported DINO model_type: '{model_type}'")

    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_layers = int(cfg["num_hidden_layers"])
    num_reg = int(cfg.get("num_register_tokens", 0))
    if family == "dinov2" and "embeddings.register_tokens" not in tensors:
        num_reg = 0
    rope_theta = float(cfg.get("rope_theta", 100.0))

    if hidden_size % num_heads != 0:
        raise ValueError(f"hidden_size {hidden_size} not divisible by num_heads {num_heads}")
    if family == "dinov3" and (hidden_size // num_heads) % 4 != 0:
        raise ValueError(f"DINOv3 head_dim {hidden_size // num_heads} must be divisible by 4 for 2D RoPE")

    return DINOArchSpec(
        family=family,
        patch_size=patch_size,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        num_register_tokens=num_reg,
        layer_norm_eps=eps,
        rope_theta=rope_theta,
        use_gated_mlp=use_gated,
        pos_grid_size=pos_grid,
    )


def _get_or_default(tensors: Dict[str, np.ndarray], key: str, default: np.ndarray) -> np.ndarray:
    arr = tensors.get(key)
    return default if arr is None else arr.astype(np.float32, copy=False)


def _interpolate_dinov2_pos_emb(
    pos_emb: jnp.ndarray, g_base: int, h_p: int, w_p: int
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Bicubic-interpolate DINOv2 absolute positional embeddings to ``(h_p, w_p)``."""
    cls_pos = pos_emb[:, :1, :]
    c = pos_emb.shape[-1]
    patch_pos = pos_emb[:, 1:, :].reshape(1, g_base, g_base, c)
    if h_p != g_base or w_p != g_base:
        patch_pos = jax.image.resize(patch_pos, (1, h_p, w_p, c), method="bicubic", antialias=True)
    return cls_pos, patch_pos.reshape(1, h_p * w_p, c)


class DINOTransformerStack(ViTBlockStack):
    """Scanned stack of ``L`` DINOv2 / DINOv3 Transformer blocks stored as ``nnx.Param`` tensors."""


class DINOBackbone(nnx.Module):
    """Flax NNX Vision Transformer supporting DINOv2, DINOv2-reg, and DINOv3 checkpoints."""

    def __init__(
        self,
        spec: DINOArchSpec,
        patch_embed: TCConv2d,
        cls_token: jax.Array,
        register_tokens: Optional[jax.Array],
        pos_embed: Optional[jax.Array],
        blocks: DINOTransformerStack,
        norm: LayerNormF32,
        *,
        use_fp16_tc: bool = False,
    ) -> None:
        self.spec = spec
        self.patch_embed = patch_embed
        self.cls_token = nnx.Param(cls_token)
        self.register_tokens = nnx.Param(register_tokens) if register_tokens is not None else None
        self.pos_embed = nnx.Param(pos_embed) if pos_embed is not None else None
        self.blocks = blocks
        self.norm = norm
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, images_nhwc: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Forward pass returning ``(cls_token (B,C), patch_map (B,Hp,Wp,C), global_desc (B,2C))``."""
        B, H, W, _ = images_nhwc.shape
        ps = self.spec.patch_size
        h_p, w_p = H // ps, W // ps
        C = self.spec.hidden_size
        head_dim = C // self.spec.num_heads
        n_reg = (
            self.spec.num_register_tokens
            if (self.register_tokens is not None and self.spec.num_register_tokens > 0)
            else 0
        )
        prefix = 1 + n_reg

        patches = self.patch_embed(images_nhwc).reshape(B, h_p * w_p, C)
        cls_tok = jnp.broadcast_to(self.cls_token[...], (B, 1, C))

        if self.spec.family == "dinov2" and self.pos_embed is not None:
            cls_pos, patch_pos = _interpolate_dinov2_pos_emb(
                self.pos_embed[...], self.spec.pos_grid_size, h_p, w_p
            )
            cls_tok = cls_tok + cls_pos
            patches = patches + patch_pos

        if n_reg > 0:
            regs = jnp.broadcast_to(self.register_tokens[...], (B, n_reg, C))
            x = jnp.concatenate([cls_tok, regs, patches], axis=1)
        else:
            x = jnp.concatenate([cls_tok, patches], axis=1)

        if self.spec.family == "dinov3":
            rope_sin, rope_cos = build_axial_rope_2d(
                h_p, w_p, head_dim=head_dim, rope_theta=self.spec.rope_theta
            )
            rope_sin = rope_sin[None, :, None, :]
            rope_cos = rope_cos[None, :, None, :]
        else:
            rope_sin, rope_cos = None, None

        x = self.blocks(x, prefix=prefix, rope_sin=rope_sin, rope_cos=rope_cos)
        x = self.norm(x)

        cls_out = x[:, 0, :]
        patch_map = x[:, prefix:, :].reshape(B, h_p, w_p, C)
        global_desc = compute_dino_global_descriptor(cls_out, patch_map)
        return cls_out, patch_map, global_desc

    @classmethod
    def from_state_dict(
        cls,
        spec: DINOArchSpec,
        tensors: Dict[str, np.ndarray],
        *,
        use_fp16_tc: bool = False,
        remat: bool = False,
    ) -> "DINOBackbone":
        """Build a Flax NNX ``DINOBackbone`` directly from HuggingFace safetensors NumPy dict."""
        C = spec.hidden_size
        L = spec.num_layers
        zeros_c = np.zeros((C,), dtype=np.float32)
        ones_c = np.ones((C,), dtype=np.float32)

        if spec.family == "dinov3":
            pw = tensors["embeddings.patch_embeddings.weight"].astype(np.float32, copy=False)
            pb = _get_or_default(tensors, "embeddings.patch_embeddings.bias", zeros_c)
            final_nw = tensors["norm.weight"].astype(np.float32, copy=False)
            final_nb = tensors["norm.bias"].astype(np.float32, copy=False)
            pos_emb = None
        else:
            pw = tensors["embeddings.patch_embeddings.projection.weight"].astype(np.float32, copy=False)
            pb = _get_or_default(tensors, "embeddings.patch_embeddings.projection.bias", zeros_c)
            final_nw = tensors["layernorm.weight"].astype(np.float32, copy=False)
            final_nb = tensors["layernorm.bias"].astype(np.float32, copy=False)
            pos_emb = np.ascontiguousarray(tensors["embeddings.position_embeddings"], dtype=np.float32)

        patch_embed = TCConv2d.from_pytorch(
            pw, pb, pad="VALID", stride=spec.patch_size, use_fp16_tc=use_fp16_tc, device_put=False
        )
        cls_tok = np.ascontiguousarray(tensors["embeddings.cls_token"], dtype=np.float32)
        reg_tok = (
            np.ascontiguousarray(tensors["embeddings.register_tokens"], dtype=np.float32)
            if spec.num_register_tokens > 0
            else None
        )

        n1_w, n1_b, n2_w, n2_b = [], [], [], []
        q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b = [], [], [], [], [], [], [], []
        ls1, ls2 = [], []
        fc1_w, fc1_b, gate_w, gate_b, fc2_w, fc2_b = [], [], [], [], [], []

        for i in range(L):
            if spec.family == "dinov3":
                pfx = f"layer.{i}"
                n1_w.append(tensors[f"{pfx}.norm1.weight"].astype(np.float32))
                n1_b.append(tensors[f"{pfx}.norm1.bias"].astype(np.float32))
                n2_w.append(tensors[f"{pfx}.norm2.weight"].astype(np.float32))
                n2_b.append(tensors[f"{pfx}.norm2.bias"].astype(np.float32))

                q_w.append(tensors[f"{pfx}.attention.q_proj.weight"].astype(np.float32).T)
                q_b.append(_get_or_default(tensors, f"{pfx}.attention.q_proj.bias", zeros_c))
                k_w.append(tensors[f"{pfx}.attention.k_proj.weight"].astype(np.float32).T)
                k_b.append(_get_or_default(tensors, f"{pfx}.attention.k_proj.bias", zeros_c))
                v_w.append(tensors[f"{pfx}.attention.v_proj.weight"].astype(np.float32).T)
                v_b.append(_get_or_default(tensors, f"{pfx}.attention.v_proj.bias", zeros_c))
                o_w.append(tensors[f"{pfx}.attention.o_proj.weight"].astype(np.float32).T)
                o_b.append(_get_or_default(tensors, f"{pfx}.attention.o_proj.bias", zeros_c))

                ls1.append(_get_or_default(tensors, f"{pfx}.layer_scale1.lambda1", ones_c))
                ls2.append(_get_or_default(tensors, f"{pfx}.layer_scale2.lambda1", ones_c))

                up_w_i = tensors[f"{pfx}.mlp.up_proj.weight"].astype(np.float32).T
                zeros_h = np.zeros((up_w_i.shape[1],), dtype=np.float32)
                fc1_w.append(up_w_i)
                fc1_b.append(_get_or_default(tensors, f"{pfx}.mlp.up_proj.bias", zeros_h))
                if spec.use_gated_mlp:
                    gate_w.append(tensors[f"{pfx}.mlp.gate_proj.weight"].astype(np.float32).T)
                    gate_b.append(_get_or_default(tensors, f"{pfx}.mlp.gate_proj.bias", zeros_h))
                fc2_w.append(tensors[f"{pfx}.mlp.down_proj.weight"].astype(np.float32).T)
                fc2_b.append(_get_or_default(tensors, f"{pfx}.mlp.down_proj.bias", zeros_c))
            else:
                pfx = f"encoder.layer.{i}"
                n1_w.append(tensors[f"{pfx}.norm1.weight"].astype(np.float32))
                n1_b.append(tensors[f"{pfx}.norm1.bias"].astype(np.float32))
                n2_w.append(tensors[f"{pfx}.norm2.weight"].astype(np.float32))
                n2_b.append(tensors[f"{pfx}.norm2.bias"].astype(np.float32))

                q_w.append(tensors[f"{pfx}.attention.attention.query.weight"].astype(np.float32).T)
                q_b.append(_get_or_default(tensors, f"{pfx}.attention.attention.query.bias", zeros_c))
                k_w.append(tensors[f"{pfx}.attention.attention.key.weight"].astype(np.float32).T)
                k_b.append(_get_or_default(tensors, f"{pfx}.attention.attention.key.bias", zeros_c))
                v_w.append(tensors[f"{pfx}.attention.attention.value.weight"].astype(np.float32).T)
                v_b.append(_get_or_default(tensors, f"{pfx}.attention.attention.value.bias", zeros_c))
                o_w.append(tensors[f"{pfx}.attention.output.dense.weight"].astype(np.float32).T)
                o_b.append(_get_or_default(tensors, f"{pfx}.attention.output.dense.bias", zeros_c))

                ls1.append(_get_or_default(tensors, f"{pfx}.layer_scale1.lambda1", ones_c))
                ls2.append(_get_or_default(tensors, f"{pfx}.layer_scale2.lambda1", ones_c))

                if spec.use_gated_mlp:
                    w_in = tensors[f"{pfx}.mlp.weights_in.weight"].astype(np.float32)
                    mid = w_in.shape[0] // 2
                    b_in = _get_or_default(
                        tensors, f"{pfx}.mlp.weights_in.bias", np.zeros((w_in.shape[0],), dtype=np.float32)
                    )
                    gate_w.append(w_in[:mid].T)
                    gate_b.append(b_in[:mid])
                    fc1_w.append(w_in[mid:].T)
                    fc1_b.append(b_in[mid:])
                    fc2_w.append(tensors[f"{pfx}.mlp.weights_out.weight"].astype(np.float32).T)
                    fc2_b.append(_get_or_default(tensors, f"{pfx}.mlp.weights_out.bias", zeros_c))
                else:
                    w1 = tensors[f"{pfx}.mlp.fc1.weight"].astype(np.float32).T
                    zeros_h = np.zeros((w1.shape[1],), dtype=np.float32)
                    fc1_w.append(w1)
                    fc1_b.append(_get_or_default(tensors, f"{pfx}.mlp.fc1.bias", zeros_h))
                    fc2_w.append(tensors[f"{pfx}.mlp.fc2.weight"].astype(np.float32).T)
                    fc2_b.append(_get_or_default(tensors, f"{pfx}.mlp.fc2.bias", zeros_c))

        w_np_dt = weight_np_dtype(use_fp16_tc)
        layers: Dict[str, np.ndarray] = {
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
            "ls1": np.stack(ls1, axis=0).astype(np.float32, copy=False),
            "ls2": np.stack(ls2, axis=0).astype(np.float32, copy=False),
            "fc1_w": np.stack(fc1_w, axis=0).astype(w_np_dt, copy=False),
            "fc1_b": np.stack(fc1_b, axis=0).astype(np.float32, copy=False),
            "fc2_w": np.stack(fc2_w, axis=0).astype(w_np_dt, copy=False),
            "fc2_b": np.stack(fc2_b, axis=0).astype(np.float32, copy=False),
        }
        if spec.use_gated_mlp:
            layers["gate_w"] = np.stack(gate_w, axis=0).astype(w_np_dt, copy=False)
            layers["gate_b"] = np.stack(gate_b, axis=0).astype(np.float32, copy=False)

        blocks = DINOTransformerStack(
            layers,
            num_heads=spec.num_heads,
            layer_norm_eps=spec.layer_norm_eps,
            use_gated_mlp=spec.use_gated_mlp,
            use_fp16_tc=use_fp16_tc,
            remat=remat,
        )
        norm = LayerNormF32.from_pytorch(final_nw, final_nb, eps=spec.layer_norm_eps, device_put=False)
        model = cls(spec, patch_embed, cls_tok, reg_tok, pos_emb, blocks, norm, use_fp16_tc=use_fp16_tc)
        return stage_module_to_device(model)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "dinov3-vits16",
        *,
        cache_dir: Optional[str | Path] = None,
        hf_token: Optional[str] = None,
        use_fp16_tc: bool = True,
        remat: bool = False,
    ) -> "DINOBackbone":
        hf_cfg, model_dir = download_hf_dino_model(model_name, cache_dir=cache_dir, hf_token=hf_token)
        tensors = load_model_dir_tensors(model_dir)
        spec = _parse_dino_arch(hf_cfg, tensors)
        eff_fp16 = bool(use_fp16_tc and gpu_fp16_tc_available())
        return cls.from_state_dict(spec, tensors, use_fp16_tc=eff_fp16, remat=remat)


def _round_to_patch_multiple(size: int, patch_size: int) -> int:
    return max(patch_size, int(round(size / float(patch_size))) * patch_size)


def _dino_target_hw(h: int, w: int, max_image_size: int, patch_size: int) -> Tuple[int, int]:
    scale = min(1.0, float(max_image_size) / float(max(h, w))) if max_image_size > 0 else 1.0
    tw = _round_to_patch_multiple(max(patch_size, int(round(w * scale))), patch_size)
    th = _round_to_patch_multiple(max(patch_size, int(round(h * scale))), patch_size)
    if max_image_size > 0 and max(tw, th) > max_image_size:
        cap = (max_image_size // patch_size) * patch_size
        if cap >= patch_size:
            if tw >= th:
                tw = cap
                th = min(_round_to_patch_multiple(int(round(h * (tw / float(w)))), patch_size), cap)
            else:
                th = cap
                tw = min(_round_to_patch_multiple(int(round(w * (th / float(h)))), patch_size), cap)
    return th, tw


def preprocess_rgb_for_dino(
    rgb: np.ndarray,
    max_image_size: int = 512,
    patch_size: int = 16,
) -> np.ndarray:
    """Aspect-ratio preserving resize to patch-aligned ``(H_r, W_r, 3)`` ImageNet-normalized float32."""
    work = normalize_rgb_host(rgb, owner="DINO", keep_uint8=True)
    is_uint8 = work.dtype == np.uint8
    h, w = int(work.shape[0]), int(work.shape[1])
    th, tw = _dino_target_hw(h, w, max_image_size, patch_size)

    if tw != w or th != h:
        if _HAS_OPENCV:
            work = cv2.resize(work, (tw, th), interpolation=cv2.INTER_CUBIC)
        else:
            if is_uint8:
                u8 = work
            else:
                u8 = np.clip(np.round(work * 255.0), 0, 255).astype(np.uint8)
            work = np.asarray(Image.fromarray(u8).resize((tw, th), Image.BICUBIC))
            is_uint8 = True
    out = work.astype(np.float32)
    if is_uint8:
        out = out * np.float32(1.0 / 255.0)
    out = np.clip(out, 0.0, 1.0)
    out = (out - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
    return np.ascontiguousarray(out, dtype=np.float32)


def _preprocess_rgb_for_dino_jax(
    rgb: jax.Array,
    max_image_size: int = 512,
    patch_size: int = 16,
) -> jax.Array:
    """On-device aspect-ratio preserving resize & ImageNet normalization for ``jax.Array`` inputs."""
    work = normalize_rgb_jax(rgb, owner="DINO", keep_uint8=True)
    h, w = int(work.shape[0]), int(work.shape[1])
    th, tw = _dino_target_hw(h, w, max_image_size, patch_size)
    return preprocess_rgb_batch_imagenet_jax(work[None], th, tw)[0]


class DINOBackboneJAX:
    """High-level inference wrapper around Flax NNX :class:`DINOBackbone`."""

    def __init__(
        self,
        model_name: str = "dinov3-vits16",
        *,
        cache_dir: Optional[str | Path] = None,
        hf_token: Optional[str] = None,
        use_fp16_tc: bool = True,
        model: Optional[DINOBackbone] = None,
    ) -> None:
        self.model_name = model_name
        if model is not None:
            self.model = model
            self.spec = model.spec
            self.use_fp16_tc = model.use_fp16_tc
            self.hf_cfg: dict = {}
            self.model_dir: Optional[Path] = None
        else:
            self.hf_cfg, self.model_dir = download_hf_dino_model(
                model_name, cache_dir=cache_dir, hf_token=hf_token
            )
            tensors = load_model_dir_tensors(self.model_dir)
            self.spec = _parse_dino_arch(self.hf_cfg, tensors)
            self.use_fp16_tc = bool(use_fp16_tc and gpu_fp16_tc_available())
            self.model = DINOBackbone.from_state_dict(self.spec, tensors, use_fp16_tc=self.use_fp16_tc)

    @property
    def _state(self):
        return nnx.state(self.model)

    def _forward_jit(
        self, state: nnx.State, x: jax.Array
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        return nnx_apply_jit(nnx.graphdef(self.model), state, x)

    @property
    def patch_size(self) -> int:
        return self.spec.patch_size

    @property
    def hidden_size(self) -> int:
        return self.spec.hidden_size

    @property
    def family(self) -> str:
        return self.spec.family

    def forward_preprocessed(
        self, batch_nhwc: np.ndarray | jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Run JIT-compiled Flax NNX ViT forward pass on preprocessed ``(B, H, W, 3)`` array."""
        x = jnp.asarray(batch_nhwc, dtype=jnp.float32)
        if x.ndim == 3:
            x = x[None, :, :, :]
        return nnx_call(self.model, x)

    def _preprocess_one_any(self, rgb: np.ndarray | jax.Array, max_image_size: int) -> np.ndarray | jax.Array:
        if is_jax_array(rgb):
            return _preprocess_rgb_for_dino_jax(rgb, max_image_size=max_image_size, patch_size=self.spec.patch_size)
        return preprocess_rgb_for_dino(rgb, max_image_size=max_image_size, patch_size=self.spec.patch_size)

    def extract_single(
        self, rgb: np.ndarray | jax.Array, max_image_size: int = 512
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(cls_token (C,), patch_map (H_p, W_p, C), global_desc (2C,))`` for one RGB image."""
        img_pre = self._preprocess_one_any(rgb, max_image_size)
        x_j = img_pre[None] if is_jax_array(img_pre) else jax.device_put(img_pre[None])
        cls_j, pm_j, g_j = nnx_call(self.model, x_j)
        cls_h, pm_h, g_h = jax.device_get((cls_j, pm_j, g_j))
        return np.asarray(cls_h, dtype=np.float32)[0], np.asarray(pm_h, dtype=np.float32)[0], np.asarray(g_h, dtype=np.float32)[0]

    def _run_grouped_batches(
        self,
        rgb_list: Sequence[np.ndarray | jax.Array],
        *,
        max_image_size: int,
        batch_size: int,
        global_only: bool,
    ) -> List[Any]:
        if not rgb_list:
            return []
        bs = max(1, int(batch_size))
        groups: Dict[Tuple[int, int], List[Tuple[int, np.ndarray | jax.Array]]] = {}
        for idx, rgb in enumerate(rgb_list):
            pre = self._preprocess_one_any(rgb, max_image_size)
            groups.setdefault((int(pre.shape[0]), int(pre.shape[1])), []).append((idx, pre))

        outputs: List[Any] = [None] * len(rgb_list)
        graphdef, state = fast_nnx_split(self.model)

        def _enqueue():
            for _hw, items in groups.items():
                for chunk, padded, k_real in iter_padded_chunks(items, bs):
                    if any(is_jax_array(it[1]) for it in padded):
                        x_j = jnp.stack([jnp.asarray(it[1], dtype=jnp.float32) for it in padded], axis=0)
                    else:
                        x_j = jax.device_put(np.stack([it[1] for it in padded], axis=0))
                    cls_j, pm_j, g_j = nnx_apply_jit(graphdef, state, x_j)
                    dev_payload = g_j if global_only else (cls_j, pm_j, g_j)
                    yield (chunk, k_real), dev_payload

        for (chunk, k_real), host_payload in iter_async_device_get(_enqueue(), prefetch=2):
            if global_only:
                g_np = np.asarray(host_payload, dtype=np.float32)[:k_real]
                for k, (orig_idx, _pre) in enumerate(chunk):
                    outputs[orig_idx] = g_np[k]
            else:
                cls_h, pm_h, g_h = host_payload
                cls_np = np.asarray(cls_h, dtype=np.float32)[:k_real]
                pm_np = np.asarray(pm_h, dtype=np.float32)[:k_real]
                g_np = np.asarray(g_h, dtype=np.float32)[:k_real]
                for k, (orig_idx, _pre) in enumerate(chunk):
                    outputs[orig_idx] = (cls_np[k], pm_np[k], g_np[k])
        return [o for o in outputs if o is not None]

    def extract_global_batch(
        self,
        rgb_list: Sequence[np.ndarray | jax.Array],
        *,
        max_image_size: int = 512,
        batch_size: int = 4,
    ) -> List[np.ndarray]:
        """Batched GPU ViT inference transferring only ``global_desc (2C,)`` to host (skips patch-map D2H)."""
        return self._run_grouped_batches(
            rgb_list, max_image_size=max_image_size, batch_size=batch_size, global_only=True
        )

    def extract_backbone_batch(
        self,
        rgb_list: Sequence[np.ndarray | jax.Array],
        *,
        max_image_size: int = 512,
        batch_size: int = 4,
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Group images by resized ``(H_r, W_r)`` and execute batched GPU ViT inference with 2-deep pipelining."""
        return self._run_grouped_batches(
            rgb_list, max_image_size=max_image_size, batch_size=batch_size, global_only=False
        )


# ---------------------------------------------------------------------------
# Subpixel Bilinear Patch Sampling, Spatial NMS, PCA & Hybrid Extraction
# ---------------------------------------------------------------------------


def _l2_normalize_np(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size == 0:
        return a
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def _spatial_nms_keypoints(kpts: np.ndarray, responses: np.ndarray, radius_px: float) -> np.ndarray:
    """Greedy response-ordered spatial NMS returning kept indices."""
    n = int(kpts.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    xy = np.asarray(kpts, dtype=np.float32)[:, :2]
    resp = np.asarray(responses, dtype=np.float32)
    finite = np.all(np.isfinite(xy), axis=-1) & np.isfinite(resp)
    if radius_px <= 0.0:
        return np.nonzero(finite)[0].astype(np.int32)
    valid_idx = np.nonzero(finite)[0]
    if valid_idx.size == 0:
        return np.zeros((0,), dtype=np.int32)
    order = valid_idx[np.argsort(-resp[valid_idx])]
    r2 = float(radius_px * radius_px)
    cell = max(float(radius_px), 1.0)
    grid: Dict[Tuple[int, int], List[int]] = {}
    keep: List[int] = []
    for idx in order.tolist():
        x, y = float(xy[idx, 0]), float(xy[idx, 1])
        gx, gy = int(np.floor(x / cell)), int(np.floor(y / cell))
        suppressed = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for prev in grid.get((gx + dx, gy + dy), ()):
                    ddx = x - float(xy[prev, 0])
                    ddy = y - float(xy[prev, 1])
                    if ddx * ddx + ddy * ddy < r2:
                        suppressed = True
                        break
                if suppressed:
                    break
            if suppressed:
                break
        if not suppressed:
            keep.append(int(idx))
            grid.setdefault((gx, gy), []).append(int(idx))
    return np.asarray(sorted(keep), dtype=np.int32)


def _bilinear_resize_hwc_np(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Separable NumPy bilinear resize matching ``jax.image.resize(..., method='bilinear', antialias=False)``."""
    h, w = arr.shape[:2]
    arr_f = np.asarray(arr, dtype=np.float32)
    if out_h == h and out_w == w:
        return arr_f
    y = np.clip(
        (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * (np.float32(h) / np.float32(out_h)) - np.float32(0.5),
        0.0,
        float(max(h - 1, 0)),
    )
    y0 = np.floor(y).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    wy = (y - y0.astype(np.float32))[:, None, None]
    tmp = arr_f[y0] * (np.float32(1.0) - wy) + arr_f[y1] * wy

    x = np.clip(
        (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * (np.float32(w) / np.float32(out_w)) - np.float32(0.5),
        0.0,
        float(max(w - 1, 0)),
    )
    x0 = np.floor(x).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    wx = (x - x0.astype(np.float32))[None, :, None]
    return (tmp[:, x0] * (np.float32(1.0) - wx) + tmp[:, x1] * wx).astype(np.float32, copy=False)


def _extract_dense_grid_features(
    patch_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    *,
    max_keypoints: int = 2048,
    patch_size: int = 16,
    mask: Optional[np.ndarray] = None,
) -> ImageFeatures:
    """Extract local-saliency grid keypoints + unit-L2 DINO descriptors without SIFT/ALIKED."""
    h_p, w_p, c = patch_map.shape
    max_k = int(max_keypoints)
    if max_k <= 0:
        return ImageFeatures(
            keypoints=np.zeros((0, 4), dtype=np.float32),
            descriptors=np.zeros((0, c), dtype=np.float32),
            responses=np.zeros((0,), dtype=np.float32),
            width=int(orig_w),
            height=int(orig_h),
        )
    if max_k > h_p * w_p:
        gh, gw = h_p * 2, w_p * 2
        pm_np = _bilinear_resize_hwc_np(patch_map, gh, gw)
    else:
        gh, gw = h_p, w_p
        pm_np = np.asarray(patch_map, dtype=np.float32)

    pm_pad = np.pad(pm_np, ((1, 1), (1, 1), (0, 0)), mode="edge")
    nbr_mean = (
        pm_pad[:-2, :-2] + pm_pad[:-2, 1:-1] + pm_pad[:-2, 2:]
        + pm_pad[1:-1, :-2] + pm_pad[1:-1, 1:-1] + pm_pad[1:-1, 2:]
        + pm_pad[2:, :-2] + pm_pad[2:, 1:-1] + pm_pad[2:, 2:]
    ) / np.float32(9.0)
    sal = np.linalg.norm(pm_np - nbr_mean, axis=-1).astype(np.float32, copy=False)

    yy, xx = np.meshgrid(np.arange(gh, dtype=np.float32), np.arange(gw, dtype=np.float32), indexing="ij")
    flat_x = ((xx + 0.5) * (float(orig_w) / float(gw))).reshape(-1)
    flat_y = ((yy + 0.5) * (float(orig_h) / float(gh))).reshape(-1)
    flat_s = sal.reshape(-1).astype(np.float32)
    flat_d = pm_np.reshape(-1, c).astype(np.float32)

    if mask is not None and mask.size > 0:
        valid = keypoints_in_mask(np.stack([flat_x, flat_y], axis=-1), mask, orig_w, orig_h)
    else:
        valid = np.ones((flat_x.shape[0],), dtype=bool)

    cand_idx = np.nonzero(valid)[0]
    if cand_idx.size == 0:
        return ImageFeatures(
            keypoints=np.zeros((0, 4), dtype=np.float32),
            descriptors=np.zeros((0, c), dtype=np.float32),
            responses=np.zeros((0,), dtype=np.float32),
            width=int(orig_w),
            height=int(orig_h),
        )
    if cand_idx.size > max_k:
        top = np.argpartition(-flat_s[cand_idx], max_k)[:max_k]
        sel = cand_idx[top]
        sel = sel[np.argsort(-flat_s[sel])]
    else:
        sel = cand_idx[np.argsort(-flat_s[cand_idx])]

    scale_val = float(patch_size) * (float(orig_w) / float(max(w_p * patch_size, 1)))
    kpts = np.stack(
        [
            flat_x[sel],
            flat_y[sel],
            np.full((sel.shape[0],), scale_val, dtype=np.float32),
            np.zeros((sel.shape[0],), dtype=np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    return ImageFeatures(
        keypoints=kpts,
        descriptors=_l2_normalize_np(flat_d[sel]),
        responses=flat_s[sel],
        width=int(orig_w),
        height=int(orig_h),
    )


def _deterministic_ortho_projection(in_dim: int, out_dim: int, seed: int = 202501) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return q[:, :out_dim].astype(np.float32)


@jax.jit
def _pca_eigh_jit(cov: jax.Array) -> jax.Array:
    """Compiled symmetric eigendecomposition for fixed descriptor-dimension covariance matrices."""
    _vals, vecs = jnp.linalg.eigh(cov)
    return vecs


def project_descriptors_pca(
    features: Dict[int, ImageFeatures],
    pca_dim: int,
    *,
    max_samples: int = 16384,
) -> Dict[int, ImageFeatures]:
    """Deterministically project collection descriptors to ``pca_dim`` via GPU SVD + L2 norm."""
    if pca_dim <= 0 or not features:
        return features
    sorted_iids = sorted(features.keys())
    non_empty = [features[iid].descriptors for iid in sorted_iids if features[iid].descriptors.shape[0] > 0]
    if not non_empty:
        in_dim = int(features[sorted_iids[0]].descriptors.shape[1])
        if pca_dim >= in_dim:
            return features
        return {
            iid: ImageFeatures(
                keypoints=feat.keypoints,
                descriptors=np.zeros((0, pca_dim), dtype=np.float32),
                responses=feat.responses,
                width=feat.width,
                height=feat.height,
            )
            for iid, feat in features.items()
        }
    in_dim = int(non_empty[0].shape[1])
    if pca_dim >= in_dim:
        return features

    total_rows = sum(int(d.shape[0]) for d in non_empty)
    eff_max_samples = max(0, int(max_samples))
    if min(total_rows, eff_max_samples) < pca_dim + 1:
        proj = _deterministic_ortho_projection(in_dim, pca_dim)
        mean = np.zeros((in_dim,), dtype=np.float32)
    else:
        if total_rows > eff_max_samples:
            sample_parts = []
            for d in non_empty:
                n_i = int(d.shape[0])
                take_i = max(1, int(round(eff_max_samples * (n_i / total_rows))))
                step_i = max(1, n_i // take_i)
                sample_parts.append(d[::step_i][:take_i].astype(np.float32, copy=False))
            sample = np.concatenate(sample_parts, axis=0)[:eff_max_samples]
        else:
            sample = np.concatenate([d.astype(np.float32, copy=False) for d in non_empty], axis=0)
        if sample.shape[0] < pca_dim + 1:
            proj = _deterministic_ortho_projection(in_dim, pca_dim)
            mean = np.zeros((in_dim,), dtype=np.float32)
        else:
            mean = np.mean(sample, axis=0).astype(np.float32)
            diff = (sample - mean[None, :]).astype(np.float32, copy=False)
            cov_np = (diff.T @ diff) / np.float32(max(sample.shape[0] - 1, 1))
            vecs = _pca_eigh_jit(jax.device_put(cov_np))
            top_vecs = np.asarray(jax.device_get(vecs), dtype=np.float32)[:, -pca_dim:][:, ::-1].copy()
            for j in range(top_vecs.shape[1]):
                k = int(np.argmax(np.abs(top_vecs[:, j])))
                if top_vecs[k, j] < 0.0:
                    top_vecs[:, j] = -top_vecs[:, j]
            proj = np.ascontiguousarray(top_vecs, dtype=np.float32)

    out: Dict[int, ImageFeatures] = {}
    for iid in sorted_iids:
        feat = features[iid]
        if feat.descriptors.shape[0] == 0:
            out[iid] = ImageFeatures(
                keypoints=feat.keypoints,
                descriptors=np.zeros((0, pca_dim), dtype=np.float32),
                responses=feat.responses,
                width=feat.width,
                height=feat.height,
            )
            continue
        d_np = _l2_normalize_np((feat.descriptors.astype(np.float32, copy=False) - mean[None, :]) @ proj)
        out[iid] = ImageFeatures(
            keypoints=feat.keypoints,
            descriptors=d_np,
            responses=feat.responses,
            width=feat.width,
            height=feat.height,
        )
    return out


def _sample_patch_map_bilinear_np(
    patch_map: np.ndarray, kpts_xy: np.ndarray, orig_w: float, orig_h: float
) -> np.ndarray:
    """Vectorized NumPy bilinear sampling of ``patch_map`` at pixel coordinates."""
    h_p, w_p, _c = patch_map.shape
    xy = np.asarray(kpts_xy, dtype=np.float32)
    u = np.clip(xy[:, 0] * (np.float32(w_p) / max(np.float32(orig_w), np.float32(1.0))) - np.float32(0.5), 0.0, float(max(w_p - 1, 0)))
    v = np.clip(xy[:, 1] * (np.float32(h_p) / max(np.float32(orig_h), np.float32(1.0))) - np.float32(0.5), 0.0, float(max(h_p - 1, 0)))
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, w_p - 1)
    y1 = np.minimum(y0 + 1, h_p - 1)
    wx = (u - x0.astype(np.float32))[:, None]
    wy = (v - y0.astype(np.float32))[:, None]
    pm = np.asarray(patch_map, dtype=np.float32)
    sampled = (
        (1.0 - wy) * (1.0 - wx) * pm[y0, x0]
        + (1.0 - wy) * wx * pm[y0, x1]
        + wy * (1.0 - wx) * pm[y1, x0]
        + wy * wx * pm[y1, x1]
    )
    return _l2_normalize_np(sampled)


def _fuse_or_replace_features(
    base_feat: Optional[ImageFeatures],
    patch_map: np.ndarray,
    orig_w: int,
    orig_h: int,
    config: DINOConfig,
    *,
    patch_size: int,
    mask: Optional[np.ndarray] = None,
) -> ImageFeatures:
    mode = str(config.mode).lower()
    if mode not in ("retrieval", "hybrid", "dino_only", "dense_grid"):
        raise ValueError(
            f"Unsupported DINO mode '{mode}'. Choose from 'retrieval', 'hybrid', 'dino_only', 'dense_grid'."
        )
    if mode == "dense_grid":
        return _extract_dense_grid_features(
            patch_map,
            orig_w,
            orig_h,
            max_keypoints=int(config.dense_grid_max_keypoints),
            patch_size=patch_size,
            mask=mask,
        )
    if base_feat is None:
        raise ValueError(f"base_features required for DINO mode='{mode}'")
    if mode == "retrieval":
        return base_feat
    if base_feat.keypoints.shape[0] == 0:
        dino_dim = int(patch_map.shape[-1])
        out_dim = dino_dim if mode == "dino_only" else int(base_feat.descriptors.shape[1]) + dino_dim
        return ImageFeatures(
            keypoints=base_feat.keypoints,
            descriptors=np.zeros((0, out_dim), dtype=np.float32),
            responses=base_feat.responses,
            width=int(orig_w),
            height=int(orig_h),
        )

    kpts, resps, local_d = base_feat.keypoints, base_feat.responses, base_feat.descriptors
    if mode == "dino_only" and config.dino_only_nms_radius_px > 0.0:
        keep = _spatial_nms_keypoints(kpts, resps, float(config.dino_only_nms_radius_px))
        kpts, resps, local_d = kpts[keep], resps[keep], local_d[keep]

    dino_d = _sample_patch_map_bilinear_np(patch_map, kpts[:, :2], float(orig_w), float(orig_h))
    if mode == "dino_only":
        out_d = dino_d
    else:
        w = float(np.clip(config.dino_weight, 0.0, 1.0))
        local_n = _l2_normalize_np(local_d)
        out_d = _l2_normalize_np(
            np.concatenate([np.sqrt(max(1.0 - w, 0.0)) * local_n, np.sqrt(w) * dino_d], axis=-1)
        )
    return ImageFeatures(keypoints=kpts, descriptors=out_d, responses=resps, width=int(orig_w), height=int(orig_h))


class DINOFeatureExtractorJAX:
    """High-level extractor combining Flax NNX :class:`DINOBackboneJAX` with local descriptor fusion."""

    def __init__(self, config: Optional[DINOConfig] = None, *, backbone: Optional[DINOBackboneJAX] = None) -> None:
        self.config = config or DINOConfig(enabled=True)
        self.backbone = backbone or DINOBackboneJAX(
            self.config.model_name,
            cache_dir=self.config.cache_dir,
            hf_token=self.config.hf_token,
            use_fp16_tc=self.config.use_fp16_tc,
        )

    def extract_single(
        self,
        rgb: np.ndarray,
        base_features: Optional[ImageFeatures] = None,
        *,
        orig_size: Optional[Tuple[int, int]] = None,
        mask: Optional[np.ndarray] = None,
        apply_pca: bool = True,
    ) -> Tuple[ImageFeatures, np.ndarray]:
        orig_w, orig_h = (
            (int(orig_size[0]), int(orig_size[1]))
            if orig_size is not None
            else (int(rgb.shape[1]), int(rgb.shape[0]))
        )
        _cls, patch_map, global_desc = self.backbone.extract_single(rgb, max_image_size=self.config.max_image_size)
        feat = _fuse_or_replace_features(
            base_features, patch_map, orig_w, orig_h, self.config, patch_size=self.backbone.patch_size, mask=mask
        )
        pca_dim = int(self.config.pca_dim) if self.config.pca_dim is not None else 0
        if (
            apply_pca
            and str(self.config.mode).lower() != "retrieval"
            and 0 < pca_dim < int(feat.descriptors.shape[1])
        ):
            if feat.descriptors.shape[0] == 0:
                descs_p = np.zeros((0, pca_dim), dtype=np.float32)
            else:
                proj = _deterministic_ortho_projection(int(feat.descriptors.shape[1]), pca_dim)
                descs_p = _l2_normalize_np(feat.descriptors @ proj)
            feat = ImageFeatures(
                keypoints=feat.keypoints,
                descriptors=descs_p,
                responses=feat.responses,
                width=feat.width,
                height=feat.height,
            )
        return feat, _l2_normalize_np(global_desc)


class DINORetrieverJAX:
    """Deterministic global image retrieval using DINOv2 / DINOv3 ``[CLS] + mean patch`` vectors."""

    def __init__(self, config: Optional[DINOConfig] = None, *, backbone: Optional[DINOBackboneJAX] = None) -> None:
        self.config = config or DINOConfig(enabled=True, mode="retrieval")
        self.backbone = backbone or DINOBackboneJAX(
            self.config.model_name,
            cache_dir=self.config.cache_dir,
            hf_token=self.config.hf_token,
            use_fp16_tc=self.config.use_fp16_tc,
        )

    def compute_global_descriptors(self, rgb_dict: Dict[int, np.ndarray | jax.Array]) -> Dict[int, np.ndarray]:
        iids = sorted(rgb_dict.keys())
        if not iids:
            return {}
        g_vecs = self.backbone.extract_global_batch(
            [rgb_dict[i] for i in iids],
            max_image_size=self.config.max_image_size,
            batch_size=self.config.batch_size,
        )
        return {iid: _l2_normalize_np(g_vec) for iid, g_vec in zip(iids, g_vecs)}

    def retrieve_pairs(
        self, rgb_dict: Dict[int, np.ndarray | jax.Array], num_neighbors: Optional[int] = None
    ) -> List[Tuple[int, int]]:
        from pallax.features.matching import retrieve_pairs_from_global_descriptors

        k = int(self.config.retrieval_num_neighbors if num_neighbors is None else num_neighbors)
        return retrieve_pairs_from_global_descriptors(self.compute_global_descriptors(rgb_dict), num_neighbors=k)

    def retrieve_query(
        self,
        query_rgb: np.ndarray | jax.Array,
        database_global_descriptors: Dict[int, np.ndarray],
        num_neighbors: int = 20,
        exclude_image_id: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        if not database_global_descriptors or int(num_neighbors) <= 0:
            return []
        q_vec = self.backbone.extract_global_batch(
            [query_rgb], max_image_size=self.config.max_image_size, batch_size=1
        )[0]
        q_n = _l2_normalize_np(q_vec)
        ids = sorted(database_global_descriptors.keys())
        mat = np.stack([_l2_normalize_np(database_global_descriptors[i]) for i in ids], axis=0)
        sim = (mat @ q_n).astype(np.float32, copy=False)
        if exclude_image_id is not None and exclude_image_id in ids:
            sim[ids.index(exclude_image_id)] = -2.0
        k = max(0, min(int(num_neighbors), len(ids)))
        order = np.argsort(-sim)[:k]
        return [(ids[int(idx)], float(sim[idx])) for idx in order if sim[idx] > -1.5]


def extract_dino_features_collection(
    rgb_map: Dict[int, np.ndarray | jax.Array],
    orig_sizes: Dict[int, Tuple[int, int]],
    *,
    base_features: Optional[Dict[int, ImageFeatures]] = None,
    config: Optional[DINOConfig] = None,
    masks: Optional[Dict[int, Optional[np.ndarray]]] = None,
    backbone: Optional[DINOBackboneJAX] = None,
) -> Tuple[Dict[int, ImageFeatures], Dict[int, np.ndarray]]:
    """Run one batched GPU DINOv2/v3 pass for the entire collection."""
    iids = sorted(rgb_map.keys())
    if not iids:
        return {}, {}
    cfg = config or DINOConfig(enabled=True)
    mode = str(cfg.mode).lower()
    if mode not in ("retrieval", "hybrid", "dino_only", "dense_grid"):
        raise ValueError(
            f"Unsupported DINO mode '{mode}'. Choose from 'retrieval', 'hybrid', 'dino_only', 'dense_grid'."
        )
    bb = backbone or DINOBackboneJAX(
        cfg.model_name, cache_dir=cfg.cache_dir, hf_token=cfg.hf_token, use_fp16_tc=cfg.use_fp16_tc
    )
    if mode == "retrieval":
        if base_features is None or any(base_features.get(iid) is None for iid in iids):
            raise ValueError("base_features required for DINO mode='retrieval'")
        g_vecs = bb.extract_global_batch(
            [rgb_map[i] for i in iids], max_image_size=cfg.max_image_size, batch_size=cfg.batch_size
        )
        global_descs = {iid: _l2_normalize_np(g_vec) for iid, g_vec in zip(iids, g_vecs)}
        out_feats = {iid: base_features[iid] for iid in iids}
        return out_feats, global_descs

    outputs = bb.extract_backbone_batch(
        [rgb_map[i] for i in iids], max_image_size=cfg.max_image_size, batch_size=cfg.batch_size
    )
    global_descs = {}
    out_feats = {}
    for iid, (_cls, patch_map, g_vec) in zip(iids, outputs):
        global_descs[iid] = _l2_normalize_np(g_vec)
        orig_w, orig_h = orig_sizes[iid]
        out_feats[iid] = _fuse_or_replace_features(
            base_features.get(iid) if base_features is not None else None,
            patch_map,
            int(orig_w),
            int(orig_h),
            cfg,
            patch_size=bb.patch_size,
            mask=masks.get(iid) if masks is not None else None,
        )
    if cfg.pca_dim is not None and int(cfg.pca_dim) > 0:
        out_feats = project_descriptors_pca(out_feats, int(cfg.pca_dim))
    return out_feats, global_descs


__all__ = [
    "DINOArchSpec",
    "DINOBackbone",
    "DINOBackboneJAX",
    "DINOFeatureExtractorJAX",
    "DINORetrieverJAX",
    "DINOTransformerStack",
    "DINO_MODEL_PRESETS",
    "download_hf_dino_model",
    "extract_dino_features_collection",
    "load_safetensors_numpy",
    "preprocess_rgb_for_dino",
    "project_descriptors_pca",
    "resolve_dino_repo_id",
    "save_safetensors_numpy",
]

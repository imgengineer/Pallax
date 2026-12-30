"""Flax NNX pretrained LightGlue matcher for SuperPoint, ALIKED, SIFT, and DISK.

Implements LightGlue's learned 2D sinusoidal positional projector, interleaved
RoPE self-attention, bidirectional cross-attention, concat MLP blocks, adaptive
``token_confidence`` early-exit loop, and log double-softmax match assignment
head as a composable ``flax.nnx.Module`` (:class:`LightGlue`).
"""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size
from pallax.config import SuperPointLightGlueConfig
from pallax.features.sift import ImageFeatures
from pallax.nn.checkpoints import (
    default_cache_dir,
    download_cached_file,
    download_hf_safetensors_model,
    load_model_dir_tensors,
    load_pytorch_checkpoint_numpy,
)
from pallax.nn.ops import (
    TCLinear,
    fast_nnx_split,
    gpu_fp16_tc_available,
    is_jax_array,
    iter_async_device_get,
    layer_norm_f32,
    nnx_apply_jit,
    nnx_call,
    rotate_half_interleaved,
    stage_module_to_device,
    tc_matmul,
    weight_np_dtype,
)
from pallax.kernels.runtime import fused_dot_product_attention

LIGHTGLUE_PTH_URLS: Dict[str, str] = {
    "superpoint": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth",
    "aliked": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth",
    "sift": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth",
    "disk": "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth",
}

LIGHTGLUE_FEATURE_SPECS: Dict[str, Tuple[int, bool]] = {
    # (input_dim, add_scale_ori)
    "superpoint": (256, False),
    "aliked": (128, False),
    "sift": (128, True),
    "disk": (128, False),
}

_ATTN_LAYER_RE = re.compile(r"\b(self_attn|cross_attn)\.(\d+)\.")


def _find_token_confidence_weights(
    tensors: Dict[str, np.ndarray], layer_idx: int
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    for pfx in (
        f"token_confidence.{layer_idx}.token.0",
        f"token_confidence.{layer_idx}.token",
        f"token_confidence_layers.{layer_idx}.token.0",
        f"token_confidence_layers.{layer_idx}.token",
    ):
        wk, bk = f"{pfx}.weight", f"{pfx}.bias"
        if wk in tensors and bk in tensors:
            return tensors[wk].astype(np.float32).T, tensors[bk].astype(np.float32)
    return None


def _lightglue_confidence_thresholds(num_layers: int) -> jnp.ndarray:
    idx = jnp.arange(max(1, num_layers - 1), dtype=jnp.float32)
    return jnp.clip(
        jnp.float32(0.8) + jnp.float32(0.1) * jnp.exp(jnp.float32(-4.0) * idx / jnp.float32(max(1, num_layers))),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )


def _stage_lg_arr(arr: Optional[np.ndarray], *, dtype: np.dtype, on_host: bool) -> Any:
    if arr is None:
        return None
    out_np = np.ascontiguousarray(arr, dtype=dtype)
    return out_np if on_host else jax.device_put(out_np)


def _extract_lightglue_weights_from_pth(
    tensors: Dict[str, np.ndarray],
    *,
    num_layers: int = 9,
    use_fp16_tc: bool = False,
    on_host: bool = False,
) -> Tuple[int, int, int, bool, int, Dict[str, object]]:
    norm: Dict[str, np.ndarray] = {}
    for k, v in tensors.items():
        nk = _ATTN_LAYER_RE.sub(r"transformers.\2.\1.", k)
        norm[nk] = v

    detected_layers = 0
    while f"transformers.{detected_layers}.self_attn.Wqkv.weight" in norm:
        detected_layers += 1
    if detected_layers > 0:
        num_layers = detected_layers

    w_dt = weight_np_dtype(use_fp16_tc)
    f32 = np.dtype(np.float32)

    pos_raw = norm["posenc.Wr.weight"].astype(np.float32, copy=False)
    add_scale_ori = int(pos_raw.shape[1]) == 4
    pos_w = _stage_lg_arr(pos_raw.T, dtype=f32, on_host=on_host)

    has_in_proj = "input_proj.weight" in norm
    in_proj_w = _stage_lg_arr(norm["input_proj.weight"].T, dtype=w_dt, on_host=on_host) if has_in_proj else None
    in_proj_b = _stage_lg_arr(norm["input_proj.bias"], dtype=f32, on_host=on_host) if has_in_proj else None
    if has_in_proj:
        hidden_size = int(norm["input_proj.weight"].shape[0])
        input_dim = int(norm["input_proj.weight"].shape[1])
    else:
        hidden_size = int(norm["transformers.0.self_attn.out_proj.weight"].shape[0])
        input_dim = hidden_size

    head_dim = int(pos_raw.shape[0]) * 2
    num_heads = max(1, hidden_size // head_dim)

    layer_keys: Dict[str, List[np.ndarray]] = {
        k: []
        for k in (
            "sq_w", "sq_b", "sk_w", "sk_b", "sv_w", "sv_b", "so_w", "so_b",
            "s_fc1_w", "s_fc1_b", "s_ln_w", "s_ln_b", "s_fc2_w", "s_fc2_b",
            "cq_w", "cq_b", "ck_w", "ck_b", "cv_w", "cv_b", "co_w", "co_b",
            "c_fc1_w", "c_fc1_b", "c_ln_w", "c_ln_b", "c_fc2_w", "c_fc2_b",
        )
    }
    for i in range(num_layers):
        sp = f"transformers.{i}.self_attn"
        wqkv_r = norm[f"{sp}.Wqkv.weight"].astype(np.float32, copy=False).reshape(num_heads, head_dim, 3, hidden_size)
        bqkv_r = norm[f"{sp}.Wqkv.bias"].astype(np.float32, copy=False).reshape(num_heads, head_dim, 3)
        layer_keys["sq_w"].append(wqkv_r[:, :, 0, :].reshape(hidden_size, hidden_size).T)
        layer_keys["sq_b"].append(bqkv_r[:, :, 0].reshape(hidden_size))
        layer_keys["sk_w"].append(wqkv_r[:, :, 1, :].reshape(hidden_size, hidden_size).T)
        layer_keys["sk_b"].append(bqkv_r[:, :, 1].reshape(hidden_size))
        layer_keys["sv_w"].append(wqkv_r[:, :, 2, :].reshape(hidden_size, hidden_size).T)
        layer_keys["sv_b"].append(bqkv_r[:, :, 2].reshape(hidden_size))
        layer_keys["so_w"].append(norm[f"{sp}.out_proj.weight"].astype(np.float32, copy=False).T)
        layer_keys["so_b"].append(norm[f"{sp}.out_proj.bias"].astype(np.float32, copy=False))

        cp = f"transformers.{i}.cross_attn"
        wqk = norm[f"{cp}.to_qk.weight"].astype(np.float32, copy=False)
        bqk = norm[f"{cp}.to_qk.bias"].astype(np.float32, copy=False)
        if wqk.shape[0] == hidden_size:
            cwq = cwk = wqk
            cbq = cbk = bqk
        else:
            cwq, cwk = np.split(wqk, 2, axis=0)
            cbq, cbk = np.split(bqk, 2, axis=0)
        layer_keys["cq_w"].append(cwq.T)
        layer_keys["cq_b"].append(cbq)
        layer_keys["ck_w"].append(cwk.T)
        layer_keys["ck_b"].append(cbk)
        layer_keys["cv_w"].append(norm[f"{cp}.to_v.weight"].astype(np.float32, copy=False).T)
        layer_keys["cv_b"].append(norm[f"{cp}.to_v.bias"].astype(np.float32, copy=False))
        layer_keys["co_w"].append(norm[f"{cp}.to_out.weight"].astype(np.float32, copy=False).T)
        layer_keys["co_b"].append(norm[f"{cp}.to_out.bias"].astype(np.float32, copy=False))

        for s_tag, pfx in (("s", sp), ("c", cp)):
            layer_keys[f"{s_tag}_fc1_w"].append(norm[f"{pfx}.ffn.0.weight"].astype(np.float32, copy=False).T)
            layer_keys[f"{s_tag}_fc1_b"].append(norm[f"{pfx}.ffn.0.bias"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_ln_w"].append(norm[f"{pfx}.ffn.1.weight"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_ln_b"].append(norm[f"{pfx}.ffn.1.bias"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_fc2_w"].append(norm[f"{pfx}.ffn.3.weight"].astype(np.float32, copy=False).T)
            layer_keys[f"{s_tag}_fc2_b"].append(norm[f"{pfx}.ffn.3.bias"].astype(np.float32, copy=False))

    last = num_layers - 1
    mp = f"log_assignment.{last}"
    has_all_assign = num_layers >= 2 and all(
        f"log_assignment.{i}.final_proj.weight" in norm
        and f"log_assignment.{i}.final_proj.bias" in norm
        and f"log_assignment.{i}.matchability.weight" in norm
        and f"log_assignment.{i}.matchability.bias" in norm
        for i in range(num_layers)
    )
    conf_pairs = [_find_token_confidence_weights(norm, i) for i in range(max(0, num_layers - 1))]
    has_early_stop = has_all_assign and len(conf_pairs) == num_layers - 1 and all(c is not None for c in conf_pairs)

    layers_packed = {
        k: _stage_lg_arr(
            np.stack(v, axis=0),
            dtype=(w_dt if (k.endswith("_w") and k not in ("s_ln_w", "c_ln_w")) else f32),
            on_host=on_host,
        )
        for k, v in layer_keys.items()
    }
    params: Dict[str, object] = {
        "pos_w": pos_w,
        "in_proj_w": in_proj_w,
        "in_proj_b": in_proj_b,
        "final_proj_w": _stage_lg_arr(norm[f"{mp}.final_proj.weight"].T, dtype=w_dt, on_host=on_host),
        "final_proj_b": _stage_lg_arr(norm[f"{mp}.final_proj.bias"], dtype=f32, on_host=on_host),
        "match_w": _stage_lg_arr(norm[f"{mp}.matchability.weight"].T, dtype=w_dt, on_host=on_host),
        "match_b": _stage_lg_arr(norm[f"{mp}.matchability.bias"], dtype=f32, on_host=on_host),
        "all_final_proj_w": (
            _stage_lg_arr(
                np.stack([norm[f"log_assignment.{i}.final_proj.weight"].T for i in range(num_layers)], axis=0),
                dtype=w_dt,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_final_proj_b": (
            _stage_lg_arr(
                np.stack([norm[f"log_assignment.{i}.final_proj.bias"] for i in range(num_layers)], axis=0),
                dtype=f32,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_match_w": (
            _stage_lg_arr(
                np.stack([norm[f"log_assignment.{i}.matchability.weight"].T for i in range(num_layers)], axis=0),
                dtype=w_dt,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_match_b": (
            _stage_lg_arr(
                np.stack([norm[f"log_assignment.{i}.matchability.bias"] for i in range(num_layers)], axis=0),
                dtype=f32,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "conf_w": (
            _stage_lg_arr(
                np.stack([c[0] for c in conf_pairs if c is not None], axis=0), dtype=w_dt, on_host=on_host
            )
            if has_early_stop else None
        ),
        "conf_b": (
            _stage_lg_arr(
                np.stack([c[1] for c in conf_pairs if c is not None], axis=0), dtype=f32, on_host=on_host
            )
            if has_early_stop else None
        ),
        "layers": layers_packed,
    }
    return num_layers, num_heads, hidden_size, add_scale_ori, input_dim, params


def _extract_lightglue_weights(
    hf_cfg: dict,
    tensors: Dict[str, np.ndarray],
    *,
    use_fp16_tc: bool = False,
    on_host: bool = False,
) -> Tuple[int, int, int, Dict[str, object]]:
    num_layers = int(hf_cfg.get("num_hidden_layers", 9))
    num_heads = int(hf_cfg.get("num_attention_heads", 4))
    hidden_size = int(hf_cfg.get("hidden_size", 256))

    w_dt = weight_np_dtype(use_fp16_tc)
    f32 = np.dtype(np.float32)

    pos_w = _stage_lg_arr(tensors["positional_encoder.projector.weight"].T, dtype=f32, on_host=on_host)
    has_in_proj = "input_projection.weight" in tensors
    in_proj_w = _stage_lg_arr(tensors["input_projection.weight"].T, dtype=w_dt, on_host=on_host) if has_in_proj else None
    in_proj_b = _stage_lg_arr(tensors["input_projection.bias"], dtype=f32, on_host=on_host) if has_in_proj else None

    layer_keys: Dict[str, List[np.ndarray]] = {
        k: []
        for k in (
            "sq_w", "sq_b", "sk_w", "sk_b", "sv_w", "sv_b", "so_w", "so_b",
            "s_fc1_w", "s_fc1_b", "s_ln_w", "s_ln_b", "s_fc2_w", "s_fc2_b",
            "cq_w", "cq_b", "ck_w", "ck_b", "cv_w", "cv_b", "co_w", "co_b",
            "c_fc1_w", "c_fc1_b", "c_ln_w", "c_ln_b", "c_fc2_w", "c_fc2_b",
        )
    }
    for i in range(num_layers):
        p = f"transformer_layers.{i}"
        for s_tag, attr in (("s", "self_attention"), ("c", "cross_attention")):
            for qkvo in ("q", "k", "v", "o"):
                layer_keys[f"{s_tag}{qkvo}_w"].append(tensors[f"{p}.{attr}.{qkvo}_proj.weight"].astype(np.float32, copy=False).T)
                layer_keys[f"{s_tag}{qkvo}_b"].append(tensors[f"{p}.{attr}.{qkvo}_proj.bias"].astype(np.float32, copy=False))
        for s_tag, attr in (("s", "self_mlp"), ("c", "cross_mlp")):
            layer_keys[f"{s_tag}_fc1_w"].append(tensors[f"{p}.{attr}.fc1.weight"].astype(np.float32, copy=False).T)
            layer_keys[f"{s_tag}_fc1_b"].append(tensors[f"{p}.{attr}.fc1.bias"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_ln_w"].append(tensors[f"{p}.{attr}.layer_norm.weight"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_ln_b"].append(tensors[f"{p}.{attr}.layer_norm.bias"].astype(np.float32, copy=False))
            layer_keys[f"{s_tag}_fc2_w"].append(tensors[f"{p}.{attr}.fc2.weight"].astype(np.float32, copy=False).T)
            layer_keys[f"{s_tag}_fc2_b"].append(tensors[f"{p}.{attr}.fc2.bias"].astype(np.float32, copy=False))

    last = num_layers - 1
    mp = f"match_assignment_layers.{last}"
    has_all_assign = num_layers >= 2 and all(
        f"match_assignment_layers.{i}.final_projection.weight" in tensors
        and f"match_assignment_layers.{i}.final_projection.bias" in tensors
        and f"match_assignment_layers.{i}.matchability.weight" in tensors
        and f"match_assignment_layers.{i}.matchability.bias" in tensors
        for i in range(num_layers)
    )
    conf_pairs = [_find_token_confidence_weights(tensors, i) for i in range(max(0, num_layers - 1))]
    has_early_stop = has_all_assign and len(conf_pairs) == num_layers - 1 and all(c is not None for c in conf_pairs)

    layers_packed = {
        k: _stage_lg_arr(
            np.stack(v, axis=0),
            dtype=(w_dt if (k.endswith("_w") and k not in ("s_ln_w", "c_ln_w")) else f32),
            on_host=on_host,
        )
        for k, v in layer_keys.items()
    }
    params: Dict[str, object] = {
        "pos_w": pos_w,
        "in_proj_w": in_proj_w,
        "in_proj_b": in_proj_b,
        "final_proj_w": _stage_lg_arr(tensors[f"{mp}.final_projection.weight"].T, dtype=w_dt, on_host=on_host),
        "final_proj_b": _stage_lg_arr(tensors[f"{mp}.final_projection.bias"], dtype=f32, on_host=on_host),
        "match_w": _stage_lg_arr(tensors[f"{mp}.matchability.weight"].T, dtype=w_dt, on_host=on_host),
        "match_b": _stage_lg_arr(tensors[f"{mp}.matchability.bias"], dtype=f32, on_host=on_host),
        "all_final_proj_w": (
            _stage_lg_arr(
                np.stack([tensors[f"match_assignment_layers.{i}.final_projection.weight"].T for i in range(num_layers)], axis=0),
                dtype=w_dt,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_final_proj_b": (
            _stage_lg_arr(
                np.stack([tensors[f"match_assignment_layers.{i}.final_projection.bias"] for i in range(num_layers)], axis=0),
                dtype=f32,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_match_w": (
            _stage_lg_arr(
                np.stack([tensors[f"match_assignment_layers.{i}.matchability.weight"].T for i in range(num_layers)], axis=0),
                dtype=w_dt,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "all_match_b": (
            _stage_lg_arr(
                np.stack([tensors[f"match_assignment_layers.{i}.matchability.bias"] for i in range(num_layers)], axis=0),
                dtype=f32,
                on_host=on_host,
            )
            if has_early_stop else None
        ),
        "conf_w": (
            _stage_lg_arr(
                np.stack([c[0] for c in conf_pairs if c is not None], axis=0), dtype=w_dt, on_host=on_host
            )
            if has_early_stop else None
        ),
        "conf_b": (
            _stage_lg_arr(
                np.stack([c[1] for c in conf_pairs if c is not None], axis=0), dtype=f32, on_host=on_host
            )
            if has_early_stop else None
        ),
        "layers": layers_packed,
    }
    return num_layers, num_heads, hidden_size, params


def _cast_weight_arr(arr: Optional[Any], *, use_fp16_tc: bool) -> Optional[Any]:
    if arr is None:
        return None
    if use_fp16_tc:
        if isinstance(arr, np.ndarray):
            return arr if arr.dtype == np.float16 else np.ascontiguousarray(arr, dtype=np.float16)
        return arr if arr.dtype == jnp.float16 else arr.astype(jnp.float16)
    return arr


class LightGlueLayerStack(nnx.Module):
    """Stacked ``L``-layer LightGlue Self-Attention + Cross-Attention + MLP ``nnx.Param`` container."""

    def __init__(self, layers: Dict[str, Any], *, use_fp16_tc: bool = False) -> None:
        self._keys = tuple(sorted(layers.keys()))
        for k, v in layers.items():
            val = (
                _cast_weight_arr(v, use_fp16_tc=True)
                if (use_fp16_tc and k.endswith("_w") and k not in ("s_ln_w", "c_ln_w"))
                else v
            )
            setattr(self, k, nnx.Param(val))

    def as_dict(self) -> Dict[str, jax.Array]:
        return {k: getattr(self, k)[...] for k in self._keys}


class LightGlue(nnx.Module):
    """Flax NNX LightGlue Transformer matcher with optional per-layer early exit."""

    def __init__(
        self,
        params: Dict[str, object],
        *,
        num_layers: int,
        num_heads: int,
        hidden_size: int,
        use_fp16_tc: bool = False,
        use_early_stop: bool = False,
        depth_confidence: float = 0.95,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.hidden_size = int(hidden_size)
        self.use_fp16_tc = bool(use_fp16_tc)
        self.use_early_stop = bool(use_early_stop)
        self.depth_confidence = float(depth_confidence)

        def _w(arr: Optional[Any]) -> Optional[Any]:
            return _cast_weight_arr(arr, use_fp16_tc=use_fp16_tc)

        self.pos_w = nnx.Param(params["pos_w"])
        self.in_proj = (
            TCLinear(_w(params["in_proj_w"]), params["in_proj_b"], use_fp16_tc=use_fp16_tc)
            if params["in_proj_w"] is not None
            else None
        )
        self.layers = LightGlueLayerStack(params["layers"], use_fp16_tc=use_fp16_tc)
        self.final_proj_w = nnx.Param(_w(params["final_proj_w"]))
        self.final_proj_b = nnx.Param(params["final_proj_b"])
        self.match_w = nnx.Param(_w(params["match_w"]))
        self.match_b = nnx.Param(params["match_b"])

        has_es = params.get("conf_w") is not None
        self.all_final_proj_w = nnx.Param(_w(params["all_final_proj_w"])) if has_es else None
        self.all_final_proj_b = nnx.Param(params["all_final_proj_b"]) if has_es else None
        self.all_match_w = nnx.Param(_w(params["all_match_w"])) if has_es else None
        self.all_match_b = nnx.Param(params["all_match_b"]) if has_es else None
        self.conf_w = nnx.Param(_w(params["conf_w"])) if has_es else None
        self.conf_b = nnx.Param(params["conf_b"]) if has_es else None

        # Single batched device_put if any params were staged on host as NumPy arrays
        if any(isinstance(leaf, np.ndarray) for leaf in jax.tree_util.tree_leaves(nnx.state(self))):
            stage_module_to_device(self)

    def forward_with_exit(
        self,
        kpts0: jax.Array,
        kpts1: jax.Array,
        desc0: jax.Array,
        desc1: jax.Array,
        mask0: jax.Array,
        mask1: jax.Array,
        *,
        early_stop: Optional[bool] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        """Return ``(log_assignment (N+1, N+1), exit_layer_idx)``."""
        N = desc0.shape[0]
        if N == 0:
            return jnp.zeros((1, 1), dtype=jnp.float32), jnp.int32(0)
        head_dim = self.hidden_size // self.num_heads
        use_fp16 = self.use_fp16_tc

        kpts = jnp.stack([kpts0, kpts1], axis=0)
        descs = jnp.stack([desc0, desc1], axis=0).astype(jnp.float32)
        masks = jnp.stack([mask0, mask1], axis=0)

        if self.in_proj is not None:
            descs = self.in_proj(descs)

        proj = jnp.matmul(
            kpts.astype(jnp.float32), self.pos_w[...], precision=jax.lax.Precision.HIGHEST
        )
        emb = jnp.repeat(proj, 2, axis=-1)
        cos = jnp.cos(emb)[:, :, None, :]
        sin = jnp.sin(emb)[:, :, None, :]

        # Hoist loop-invariant key-presence guards out of the L-layer self/cross-attention loop
        self_mask = masks[:, None, None, :]
        self_has_keys = jnp.any(self_mask, axis=-1, keepdims=True)
        self_safe_mask = self_mask.at[:, :, :, 0].set(self_mask[:, :, :, 0] | (~self_has_keys[:, :, :, 0]))
        cross_has_keys = self_has_keys[::-1]
        cross_safe_mask = self_safe_mask[::-1]
        layer_dict = self.layers.as_dict()

        def attn_block(x, kv_src, safe_mask, has_keys, lw, tag: str, use_rope: bool):
            q = (tc_matmul(x, lw[f"{tag}q_w"], use_fp16) + lw[f"{tag}q_b"]).reshape(2, N, self.num_heads, head_dim)
            k = (tc_matmul(kv_src, lw[f"{tag}k_w"], use_fp16) + lw[f"{tag}k_b"]).reshape(2, N, self.num_heads, head_dim)
            v = (tc_matmul(kv_src, lw[f"{tag}v_w"], use_fp16) + lw[f"{tag}v_b"]).reshape(2, N, self.num_heads, head_dim)
            if use_rope:
                qf, kf = q.astype(jnp.float32), k.astype(jnp.float32)
                q = qf * cos + rotate_half_interleaved(qf) * sin
                k = kf * cos + rotate_half_interleaved(kf) * sin
            out = fused_dot_product_attention(q, k, v, mask=safe_mask, use_fp16=use_fp16).reshape(2, N, self.hidden_size)
            out = jnp.where(has_keys[:, 0, :, :], out, jnp.zeros_like(out))
            return tc_matmul(out, lw[f"{tag}o_w"], use_fp16) + lw[f"{tag}o_b"]

        def mlp_block(x, attn_out, lw, tag: str):
            cat = jnp.concatenate([x, attn_out], axis=-1)
            h = tc_matmul(cat, lw[f"{tag}_fc1_w"], use_fp16) + lw[f"{tag}_fc1_b"]
            h = jax.nn.gelu(layer_norm_f32(h, lw[f"{tag}_ln_w"], lw[f"{tag}_ln_b"], 1e-5), approximate=False)
            return tc_matmul(h, lw[f"{tag}_fc2_w"], use_fp16) + lw[f"{tag}_fc2_b"]

        def layer_fn(h, lw):
            sa = attn_block(h, h, self_safe_mask, self_has_keys, lw, "s", use_rope=True)
            h_s = h + mlp_block(h, sa, lw, "s")
            ca = attn_block(h_s, h_s[::-1], cross_safe_mask, cross_has_keys, lw, "c", use_rope=False)
            return h_s + mlp_block(h_s, ca, lw, "c"), None

        do_early_stop = (
            (self.use_early_stop if early_stop is None else bool(early_stop))
            and self.conf_w is not None
            and self.conf_b is not None
            and self.num_layers >= 2
        )
        if do_early_stop:
            conf_thresholds = _lightglue_confidence_thresholds(self.num_layers)
            valid_count = jnp.maximum(jnp.sum(masks.astype(jnp.float32)), jnp.float32(1.0))
            depth_th = jnp.float32(self.depth_confidence)
            last_idx = jnp.int32(self.num_layers - 1)
            last_conf_idx = jnp.int32(self.num_layers - 2)
            conf_w = self.conf_w[...]
            conf_b = self.conf_b[...]

            def cond_fn(st):
                return (st[0] < self.num_layers) & (~st[3])

            def body_fn(st):
                layer_i, exit_l, h_cur, _stopped = st
                lw = jax.tree.map(lambda a: a[layer_i], layer_dict)
                h_next, _ = layer_fn(h_cur, lw)
                ci = jnp.minimum(layer_i, last_conf_idx)
                conf = jax.nn.sigmoid((tc_matmul(h_next, conf_w[ci], use_fp16) + conf_b[ci]).astype(jnp.float32))[..., 0]
                ratio = jnp.sum(jnp.where(masks & (conf >= conf_thresholds[ci]), jnp.float32(1.0), jnp.float32(0.0))) / valid_count
                should_stop = (layer_i < last_idx) & (ratio > depth_th)
                return (layer_i + 1, jnp.where(should_stop, layer_i, exit_l), h_next, should_stop)

            _, exit_layer, h_final, _ = jax.lax.while_loop(
                cond_fn, body_fn, (jnp.int32(0), last_idx, descs, jnp.bool_(False))
            )
            assert self.all_final_proj_w is not None and self.all_final_proj_b is not None
            assert self.all_match_w is not None and self.all_match_b is not None
            fp_w = self.all_final_proj_w[...][exit_layer]
            fp_b = self.all_final_proj_b[...][exit_layer]
            mw = self.all_match_w[...][exit_layer]
            mb = self.all_match_b[...][exit_layer]
        else:
            h_final, _ = jax.lax.scan(layer_fn, descs, layer_dict)
            exit_layer = jnp.int32(self.num_layers - 1)
            fp_w, fp_b = self.final_proj_w[...], self.final_proj_b[...]
            mw, mb = self.match_w[...], self.match_b[...]

        m_desc = (tc_matmul(h_final, fp_w, use_fp16) + fp_b).astype(jnp.float32) / jnp.float32(float(self.hidden_size) ** 0.25)
        sim = tc_matmul(m_desc[0], m_desc[1].T, use_fp16).astype(jnp.float32)
        sim_masked = jnp.where(mask0[:, None] & mask1[None, :], sim, jnp.float32(-1e9))

        matchability = (tc_matmul(h_final, mw, use_fp16) + mb).astype(jnp.float32)
        m0, m1 = matchability[0, :, 0], matchability[1, :, 0]

        ls0 = jax.nn.log_softmax(sim_masked, axis=1)
        ls1 = jax.nn.log_softmax(sim_masked, axis=0)
        cert = jax.nn.log_sigmoid(m0)[:, None] + jax.nn.log_sigmoid(m1)[None, :]
        log_assign = jnp.zeros((N + 1, N + 1), dtype=jnp.float32)
        log_assign = log_assign.at[:N, :N].set(ls0 + ls1 + cert)
        log_assign = log_assign.at[:N, N].set(jax.nn.log_sigmoid(-m0))
        log_assign = log_assign.at[N, :N].set(jax.nn.log_sigmoid(-m1))
        return log_assign, exit_layer

    def __call__(
        self,
        kpts0: jax.Array,
        kpts1: jax.Array,
        desc0: jax.Array,
        desc1: jax.Array,
        mask0: jax.Array,
        mask1: jax.Array,
        *,
        early_stop: Optional[bool] = None,
    ) -> jax.Array:
        log_assign, _ = self.forward_with_exit(kpts0, kpts1, desc0, desc1, mask0, mask1, early_stop=early_stop)
        return log_assign


def extract_mutual_matches_jax(
    log_assign: jnp.ndarray, mask0: jnp.ndarray, mask1: jnp.ndarray, filter_threshold: float
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Extract mutual top-1 matches above ``filter_threshold`` from ``log_assign (N+1, N+1)``."""
    N = mask0.shape[0]
    if N == 0:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=bool)
    scores = jnp.where(mask0[:, None] & mask1[None, :], log_assign[:N, :N], jnp.float32(-1e9))
    max0 = jnp.argmax(scores, axis=1)
    max1 = jnp.argmax(scores, axis=0)
    idx0 = jnp.arange(N, dtype=jnp.int32)
    mutual = (max1[max0] == idx0) & mask0 & mask1[max0]
    keep = mutual & (jnp.exp(scores[idx0, max0]) >= jnp.float32(filter_threshold))
    return max0, keep


def _extract_mutual_matches_with_scores_jax(
    log_assign: jnp.ndarray, mask0: jnp.ndarray, mask1: jnp.ndarray, filter_threshold: jax.Array
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Extract ``(indices (N, 2), probs (N,), keep (N,))`` on-device for ``MatchSet`` construction."""
    N = mask0.shape[0]
    if N == 0:
        return (
            jnp.zeros((0, 2), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.float32),
            jnp.zeros((0,), dtype=bool),
        )
    scores = jnp.where(mask0[:, None] & mask1[None, :], log_assign[:N, :N], jnp.float32(-1e9))
    max0 = jnp.argmax(scores, axis=1).astype(jnp.int32)
    max1 = jnp.argmax(scores, axis=0).astype(jnp.int32)
    idx0 = jnp.arange(N, dtype=jnp.int32)
    mutual = (max1[max0] == idx0) & mask0 & mask1[max0]
    probs = jnp.exp(scores[idx0, max0])
    keep = mutual & (probs >= filter_threshold.astype(jnp.float32))
    indices = jnp.stack([idx0, max0], axis=-1)
    return indices, jnp.where(keep, probs, jnp.float32(0.0)), keep


@partial(jax.jit, static_argnames=("bucket_n", "add_scale_ori"))
def _prepare_feature_set_jax(
    kpts: jax.Array,
    descs: jax.Array,
    valid_mask: jax.Array,
    width: jax.Array,
    height: jax.Array,
    sift_scale_ref_size: jax.Array,
    *,
    bucket_n: int,
    add_scale_ori: bool,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Normalize and pad an on-device ``FeatureSet`` to ``bucket_n`` with zero host round-trips."""
    n = int(kpts.shape[0])
    w_f = width.astype(jnp.float32)
    h_f = height.astype(jnp.float32)
    shift_x = w_f * jnp.float32(0.5)
    shift_y = h_f * jnp.float32(0.5)
    scale = jnp.maximum(jnp.maximum(w_f, h_f) * jnp.float32(0.5), jnp.float32(1.0))
    xy = kpts[:, :2].astype(jnp.float32)
    kn = jnp.stack([(xy[:, 0] - shift_x) / scale, (xy[:, 1] - shift_y) / scale], axis=-1)
    if add_scale_ori:
        max_hw = jnp.maximum(jnp.maximum(w_f, h_f), jnp.float32(1.0))
        if int(kpts.shape[1]) >= 4:
            scales = kpts[:, 2].astype(jnp.float32) * (sift_scale_ref_size.astype(jnp.float32) / max_hw)
            oris = kpts[:, 3].astype(jnp.float32)
        else:
            scales = jnp.ones((n,), dtype=jnp.float32)
            oris = jnp.zeros((n,), dtype=jnp.float32)
        k_norm = jnp.concatenate([kn, scales[:, None], oris[:, None]], axis=-1)
    else:
        k_norm = kn

    d_f = descs.astype(jnp.float32)
    m_b = valid_mask.astype(bool)
    pad = int(bucket_n) - n
    if pad > 0:
        k_norm = jnp.pad(k_norm, ((0, pad), (0, 0)), constant_values=jnp.float32(0.0))
        d_f = jnp.pad(d_f, ((0, pad), (0, 0)), constant_values=jnp.float32(0.0))
        m_b = jnp.pad(m_b, ((0, pad),), constant_values=False)
    return k_norm, d_f, m_b


@partial(jax.jit, static_argnames=("graphdef",))
def _lightglue_match_jit(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    k0: jax.Array,
    k1: jax.Array,
    d0: jax.Array,
    d1: jax.Array,
    m0: jax.Array,
    m1: jax.Array,
    th: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    la = nnx.merge(graphdef, state)(k0, k1, d0, d1, m0, m1)
    return extract_mutual_matches_jax(la, m0, m1, th)


@partial(jax.jit, static_argnames=("graphdef",))
def _lightglue_match_scores_jit(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    k0: jax.Array,
    k1: jax.Array,
    d0: jax.Array,
    d1: jax.Array,
    m0: jax.Array,
    m1: jax.Array,
    th: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    la = nnx.merge(graphdef, state)(k0, k1, d0, d1, m0, m1)
    return _extract_mutual_matches_with_scores_jax(la, m0, m1, th)


@jax.jit
def _gather_pair_batch_jit(
    k_tab: jax.Array,
    d_tab: jax.Array,
    m_tab: jax.Array,
    idx0_b: jax.Array,
    idx1_b: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-kernel gather of batched pair tensors from a contiguous bucket device table."""
    return k_tab[idx0_b], k_tab[idx1_b], d_tab[idx0_b], d_tab[idx1_b], m_tab[idx0_b], m_tab[idx1_b]


@partial(jax.jit, static_argnames=("graphdef",))
def _lightglue_match_batch_jit(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    k0_b: jax.Array,
    k1_b: jax.Array,
    d0_b: jax.Array,
    d1_b: jax.Array,
    m0_b: jax.Array,
    m1_b: jax.Array,
    th: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    model = nnx.merge(graphdef, state)

    def _one(k0, k1, d0, d1, m0, m1):
        la = model(k0, k1, d0, d1, m0, m1)
        return extract_mutual_matches_jax(la, m0, m1, th)

    return jax.vmap(_one, in_axes=(0, 0, 0, 0, 0, 0))(k0_b, k1_b, d0_b, d1_b, m0_b, m1_b)


def _is_feature_set(feat: Any) -> bool:
    return hasattr(feat, "valid_mask") and is_jax_array(feat.keypoints)


class PretrainedLightGlueJAX:
    """High-level bucketed batched matcher wrapping Flax NNX :class:`LightGlue`."""

    def __init__(
        self,
        config: Optional[SuperPointLightGlueConfig] = None,
        *,
        features: str = "superpoint",
        model_dir: Optional[str | Path] = None,
        weights_path: Optional[str | Path] = None,
        hf_cfg: Optional[dict] = None,
        tensors: Optional[Dict[str, np.ndarray]] = None,
        model: Optional[LightGlue] = None,
        filter_threshold: Optional[float] = None,
        depth_confidence: Optional[float] = None,
        use_fp16_tc: Optional[bool] = None,
        cache_dir: Optional[str | Path] = None,
        sift_scale_ref_size: float = 1024.0,
    ) -> None:
        self.cfg = config or SuperPointLightGlueConfig(enabled=True)
        feat_kind = str(features).lower()
        if feat_kind not in LIGHTGLUE_FEATURE_SPECS:
            raise ValueError(
                f"Unsupported LightGlue features '{features}'. Expected one of: {list(LIGHTGLUE_FEATURE_SPECS)}"
            )
        self.features_type = feat_kind
        self.sift_scale_ref_size = float(sift_scale_ref_size)
        self.filter_threshold = float(self.cfg.filter_threshold if filter_threshold is None else filter_threshold)
        self.depth_confidence = float(
            getattr(self.cfg, "depth_confidence", 0.95) if depth_confidence is None else depth_confidence
        )
        eff_fp16 = self.cfg.use_fp16_tc if use_fp16_tc is None else bool(use_fp16_tc)
        eff_cache = self.cfg.cache_dir if cache_dir is None else str(cache_dir)

        self.add_scale_ori = False
        self.input_dim = LIGHTGLUE_FEATURE_SPECS[feat_kind][0]

        if model is not None:
            self.model = model
            self.num_layers = int(model.num_layers)
            self.num_heads = int(model.num_heads)
            self.hidden_size = int(model.hidden_size)
            self.use_fp16_tc = bool(model.use_fp16_tc)
            self.add_scale_ori = int(model.pos_w[...].shape[0]) == 4
            self.input_dim = (
                int(model.in_proj.kernel[...].shape[0]) if model.in_proj is not None else int(self.hidden_size)
            )
            self.has_early_stop = bool(model.conf_w is not None and self.num_layers >= 2)
            self.use_early_stop = bool(model.use_early_stop and self.has_early_stop)
        else:
            self.use_fp16_tc = bool(eff_fp16 and gpu_fp16_tc_available())
            if tensors is not None and any(k.startswith("posenc.") for k in tensors):
                self.num_layers, self.num_heads, self.hidden_size, self.add_scale_ori, self.input_dim, raw_params = (
                    _extract_lightglue_weights_from_pth(tensors, use_fp16_tc=self.use_fp16_tc, on_host=True)
                )
            elif weights_path is not None or (
                tensors is None and hf_cfg is None and model_dir is None and feat_kind != "superpoint"
            ):
                ckpt = (
                    Path(weights_path)
                    if weights_path is not None
                    else download_cached_file(
                        LIGHTGLUE_PTH_URLS[feat_kind],
                        default_cache_dir(eff_cache) / f"{feat_kind}_lightglue.pth",
                        min_bytes=1_000_000,
                    )
                )
                self.num_layers, self.num_heads, self.hidden_size, self.add_scale_ori, self.input_dim, raw_params = (
                    _extract_lightglue_weights_from_pth(
                        load_pytorch_checkpoint_numpy(ckpt), use_fp16_tc=self.use_fp16_tc, on_host=True
                    )
                )
            else:
                if tensors is None or hf_cfg is None:
                    if model_dir is not None:
                        md = Path(model_dir)
                        if hf_cfg is None:
                            hf_cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
                        if tensors is None:
                            tensors = load_model_dir_tensors(md)
                    elif tensors is not None and hf_cfg is None:
                        raise ValueError(
                            "HuggingFace-format LightGlue tensors require hf_cfg or model_dir to be provided"
                        )
                    else:
                        dl_cfg, md = download_hf_safetensors_model(
                            self.cfg.model_name, cache_dir=eff_cache, hf_token=self.cfg.hf_token
                        )
                        if hf_cfg is None:
                            hf_cfg = dl_cfg
                        if tensors is None:
                            tensors = load_model_dir_tensors(md)
                self.num_layers, self.num_heads, self.hidden_size, raw_params = _extract_lightglue_weights(
                    hf_cfg, tensors, use_fp16_tc=self.use_fp16_tc, on_host=True
                )
                self.input_dim = int(raw_params["in_proj_w"].shape[0]) if raw_params["in_proj_w"] is not None else int(self.hidden_size)
                self.add_scale_ori = int(raw_params["pos_w"].shape[0]) == 4

            self.has_early_stop = bool(raw_params.get("conf_w") is not None and self.num_layers >= 2)
            self.use_early_stop = bool(self.has_early_stop and 0.0 < self.depth_confidence < 1.0)
            self.model = LightGlue(
                raw_params,
                num_layers=self.num_layers,
                num_heads=self.num_heads,
                hidden_size=self.hidden_size,
                use_fp16_tc=self.use_fp16_tc,
                use_early_stop=self.use_early_stop,
                depth_confidence=self.depth_confidence,
            )

    @property
    def _state(self):
        return nnx.state(self.model)

    def _forward_jit(
        self, state: nnx.State, k0: jax.Array, k1: jax.Array, d0: jax.Array, d1: jax.Array, m0: jax.Array, m1: jax.Array
    ) -> jax.Array:
        return nnx_apply_jit(nnx.graphdef(self.model), state, k0, k1, d0, d1, m0, m1)

    def _forward_with_exit_jit(
        self, state: nnx.State, k0: jax.Array, k1: jax.Array, d0: jax.Array, d1: jax.Array, m0: jax.Array, m1: jax.Array
    ) -> Tuple[jax.Array, jax.Array]:
        return nnx_apply_jit(
            nnx.graphdef(self.model), state, k0, k1, d0, d1, m0, m1, method_name="forward_with_exit"
        )

    def _match_jit(
        self,
        state: nnx.State,
        k0: jax.Array,
        k1: jax.Array,
        d0: jax.Array,
        d1: jax.Array,
        m0: jax.Array,
        m1: jax.Array,
        th: float,
    ) -> Tuple[jax.Array, jax.Array]:
        return _lightglue_match_jit(nnx.graphdef(self.model), state, k0, k1, d0, d1, m0, m1, np.float32(th))

    def _prepare_raw_one(self, feat: ImageFeatures) -> Tuple[np.ndarray, np.ndarray, int]:
        n = int(feat.keypoints.shape[0])
        dim = int(feat.descriptors.shape[1]) if feat.descriptors.ndim == 2 else self.input_dim
        pos_dim = 4 if self.add_scale_ori else 2
        if n == 0:
            return np.zeros((0, pos_dim), dtype=np.float32), np.zeros((0, dim), dtype=np.float32), 0
        xy = feat.keypoints[:, :2].astype(np.float32, copy=False)
        shift_x = np.float32(float(feat.width) * 0.5)
        shift_y = np.float32(float(feat.height) * 0.5)
        scale = np.float32(max(float(feat.width), float(feat.height)) * 0.5)
        if scale < np.float32(1.0):
            scale = np.float32(1.0)
        kn = np.stack([(xy[:, 0] - shift_x) / scale, (xy[:, 1] - shift_y) / scale], axis=-1)
        if self.add_scale_ori:
            max_hw = max(float(feat.width), float(feat.height), 1.0)
            if feat.keypoints.shape[1] >= 4:
                scales = feat.keypoints[:, 2].astype(np.float32) * (self.sift_scale_ref_size / max_hw)
                oris = feat.keypoints[:, 3].astype(np.float32)
            else:
                scales = np.ones((n,), dtype=np.float32)
                oris = np.zeros((n,), dtype=np.float32)
            k_raw = np.concatenate([kn, scales[:, None], oris[:, None]], axis=-1).astype(np.float32)
        else:
            k_raw = kn
        return k_raw, feat.descriptors.astype(np.float32, copy=False), n

    def _pad_raw_to_gpu(
        self, raw_k: np.ndarray, raw_d: np.ndarray, n: int, bucket_n: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
        if bucket_n < n:
            raise ValueError(f"bucket_n ({bucket_n}) must be >= number of keypoints ({n})")
        dim = int(raw_d.shape[1]) if raw_d.ndim == 2 else self.input_dim
        pos_dim = 4 if self.add_scale_ori else 2
        k_pad = np.zeros((bucket_n, pos_dim), dtype=np.float32)
        d_pad = np.zeros((bucket_n, dim), dtype=np.float32)
        m_pad = np.zeros((bucket_n,), dtype=bool)
        if n > 0:
            k_pad[:n] = raw_k[:n]
            d_pad[:n] = raw_d[:n]
            m_pad[:n] = True
        k_j, d_j, m_j = jax.device_put((k_pad, d_pad, m_pad))
        return k_j, d_j, m_j, n

    def _prepare_one(
        self, feat: Any, bucket_n: int
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]:
        if _is_feature_set(feat):
            n = int(feat.keypoints.shape[0])
            if bucket_n < n:
                raise ValueError(f"bucket_n ({bucket_n}) must be >= number of keypoints ({n})")
            k_j, d_j, m_j = _prepare_feature_set_jax(
                feat.keypoints,
                feat.descriptors,
                feat.valid_mask,
                np.float32(feat.width),
                np.float32(feat.height),
                np.float32(self.sift_scale_ref_size),
                bucket_n=int(bucket_n),
                add_scale_ori=self.add_scale_ori,
            )
            return k_j, d_j, m_j, n
        return self._pad_raw_to_gpu(*self._prepare_raw_one(feat), bucket_n)

    def match_assignment(
        self, feat0: Any, feat1: Any, *, bucket_n: Optional[int] = None, return_exit_layer: bool = False
    ):
        n_max = max(int(feat0.keypoints.shape[0]), int(feat1.keypoints.shape[0]))
        if bucket_n is not None and int(bucket_n) < n_max:
            raise ValueError(f"bucket_n ({bucket_n}) must be >= max keypoints ({n_max})")
        b = int(bucket_n) if bucket_n is not None else max(1, n_max)
        k0, d0, m0, _ = self._prepare_one(feat0, b)
        k1, d1, m1, _ = self._prepare_one(feat1, b)
        if return_exit_layer:
            la, exit_l = nnx_call(self.model, k0, k1, d0, d1, m0, m1, method_name="forward_with_exit")
            return la, int(exit_l)
        return nnx_call(self.model, k0, k1, d0, d1, m0, m1)

    def match_feature_sets_jax(
        self,
        feat0: Any,
        feat1: Any,
        *,
        filter_threshold: Optional[float] = None,
        bucket_n: Optional[int] = None,
    ):
        """Pure on-device matching for ``FeatureSet`` PyTrees returning a ``MatchSet`` (zero host sync)."""
        from pallax.types import MatchSet

        n0, n1 = int(feat0.keypoints.shape[0]), int(feat1.keypoints.shape[0])
        if n0 == 0 or n1 == 0:
            return MatchSet(
                indices=jnp.zeros((0, 2), dtype=jnp.int32),
                scores=jnp.zeros((0,), dtype=jnp.float32),
                valid_mask=jnp.zeros((0,), dtype=bool),
            )
        b = int(bucket_n) if bucket_n is not None else bucket_size(max(n0, n1), min_bucket=256)
        k0, d0, m0, _ = self._prepare_one(feat0, b)
        k1, d1, m1, _ = self._prepare_one(feat1, b)
        th = np.float32(self.filter_threshold if filter_threshold is None else filter_threshold)
        graphdef, state = fast_nnx_split(self.model)
        indices, scores, keep = _lightglue_match_scores_jit(graphdef, state, k0, k1, d0, d1, m0, m1, th)
        return MatchSet(indices=indices[:n0], scores=scores[:n0], valid_mask=keep[:n0])

    def match(self, feat0: Any, feat1: Any, *, filter_threshold: Optional[float] = None) -> np.ndarray:
        n0, n1 = int(feat0.keypoints.shape[0]), int(feat1.keypoints.shape[0])
        if n0 == 0 or n1 == 0:
            return np.zeros((0, 2), dtype=np.int32)
        b = bucket_size(max(n0, n1), min_bucket=256)
        k0, d0, m0, _ = self._prepare_one(feat0, b)
        k1, d1, m1, _ = self._prepare_one(feat1, b)
        th = np.float32(self.filter_threshold if filter_threshold is None else filter_threshold)
        graphdef, state = fast_nnx_split(self.model)
        max0, keep = _lightglue_match_jit(graphdef, state, k0, k1, d0, d1, m0, m1, th)
        keep_h, max0_h = jax.device_get((keep, max0))
        keep_np = np.asarray(keep_h, dtype=bool)[:n0]
        idx0 = np.nonzero(keep_np)[0].astype(np.int32)
        if idx0.size == 0:
            return np.zeros((0, 2), dtype=np.int32)
        idx1 = np.asarray(max0_h, dtype=np.int32)[:n0][keep_np]
        return np.stack([idx0, idx1], axis=-1)

    def match_pairs_gpu(
        self,
        features: Dict[int, Any],
        pairs: Sequence[Tuple[int, int]],
        *,
        min_num_matches: int = 15,
        filter_threshold: Optional[float] = None,
        batch_size: int = 8,
        max_gpu_cache_bytes: int = 512 * 1024 * 1024,
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """Length-bucketed batched ``jax.vmap`` LightGlue dispatch with contiguous device tables & 2-deep pipelining."""
        if not pairs or not features:
            return {}
        valid_pairs = [
            (i, j)
            for i, j in pairs
            if i in features
            and j in features
            and int(features[i].keypoints.shape[0]) > 0
            and int(features[j].keypoints.shape[0]) > 0
        ]
        if not valid_pairs:
            return {}

        th = np.float32(self.filter_threshold if filter_threshold is None else filter_threshold)
        used_ids = sorted({i for i, _j in valid_pairs} | {j for _i, j in valid_pairs})
        feat_len = {iid: int(features[iid].keypoints.shape[0]) for iid in used_ids}
        is_dev_feat = {iid: _is_feature_set(features[iid]) for iid in used_ids}
        raw_cache: Dict[int, Tuple[np.ndarray, np.ndarray, int]] = {
            iid: self._prepare_raw_one(features[iid]) for iid in used_ids if not is_dev_feat[iid]
        }

        pair_buckets: Dict[int, List[Tuple[int, int]]] = {}
        for i, j in valid_pairs:
            pair_buckets.setdefault(bucket_size(max(feat_len[i], feat_len[j]), min_bucket=256), []).append((i, j))

        for b in sorted(pair_buckets.keys()):
            if len(pair_buckets[b]) == 1 and (2 * b) in pair_buckets and len(pair_buckets[2 * b]) >= 2:
                pair_buckets[2 * b].extend(pair_buckets.pop(b))

        out: Dict[Tuple[int, int], np.ndarray] = {}
        min_m = int(min_num_matches)
        bs_cap = max(1, int(batch_size))
        pos_dim = 4 if self.add_scale_ori else 2
        graphdef, state = fast_nnx_split(self.model)

        def _enqueue_indexed(pairs_b, batch_sz, slot_map, k_tab_j, d_tab_j, m_tab_j):
            for start in range(0, len(pairs_b), batch_sz):
                chunk = pairs_b[start : start + batch_sz]
                padded = chunk + [chunk[-1]] * (batch_sz - len(chunk)) if len(chunk) < batch_sz else chunk
                idx0 = np.asarray([slot_map[i] for i, _j in padded], dtype=np.int32)
                idx1 = np.asarray([slot_map[j] for _i, j in padded], dtype=np.int32)
                idx0_j, idx1_j = jax.device_put((idx0, idx1))
                k0_b, k1_b, d0_b, d1_b, m0_b, m1_b = _gather_pair_batch_jit(
                    k_tab_j, d_tab_j, m_tab_j, idx0_j, idx1_j
                )
                max0_b, keep_b = _lightglue_match_batch_jit(
                    graphdef, state, k0_b, k1_b, d0_b, d1_b, m0_b, m1_b, th
                )
                yield chunk, (keep_b, max0_b)

        def _enqueue_lru(pairs_b, batch_sz, get_gpu_fn):
            for start in range(0, len(pairs_b), batch_sz):
                chunk = pairs_b[start : start + batch_sz]
                padded = chunk + [chunk[-1]] * (batch_sz - len(chunk)) if len(chunk) < batch_sz else chunk
                g0 = [get_gpu_fn(i) for i, _j in padded]
                g1 = [get_gpu_fn(j) for _i, j in padded]
                k0_b = jnp.stack([g[0] for g in g0], axis=0)
                d0_b = jnp.stack([g[1] for g in g0], axis=0)
                m0_b = jnp.stack([g[2] for g in g0], axis=0)
                k1_b = jnp.stack([g[0] for g in g1], axis=0)
                d1_b = jnp.stack([g[1] for g in g1], axis=0)
                m1_b = jnp.stack([g[2] for g in g1], axis=0)
                max0_b, keep_b = _lightglue_match_batch_jit(
                    graphdef, state, k0_b, k1_b, d0_b, d1_b, m0_b, m1_b, th
                )
                yield chunk, (keep_b, max0_b)

        def _consume_drained(enqueued_iter) -> None:
            for chunk, (keep_h, max0_h) in iter_async_device_get(enqueued_iter, prefetch=2):
                real_len = len(chunk)
                keep_np_b = np.asarray(keep_h, dtype=bool)[:real_len]
                max0_np_b = np.asarray(max0_h, dtype=np.int32)[:real_len]
                for idx_p, (i, j) in enumerate(chunk):
                    n0 = feat_len[i]
                    keep_np = keep_np_b[idx_p, :n0]
                    idx0_arr = np.nonzero(keep_np)[0].astype(np.int32)
                    if idx0_arr.shape[0] >= min_m:
                        idx1_arr = max0_np_b[idx_p, :n0][keep_np]
                        out[(i, j)] = np.stack([idx0_arr, idx1_arr], axis=-1)

        for b in sorted(pair_buckets.keys()):
            b_pairs = pair_buckets[b]
            bs = 1 if len(b_pairs) == 1 else bs_cap
            u_ids = sorted({i for i, _j in b_pairs} | {j for _i, j in b_pairs})
            sample_f = features[u_ids[0]]
            sample_dim = int(sample_f.descriptors.shape[1]) if sample_f.descriptors.ndim == 2 else self.input_dim
            item_bytes = max(1, b * ((pos_dim + sample_dim) * 4 + 1))
            max_entries = max(2 * bs, int(max_gpu_cache_bytes) // item_bytes)

            if len(u_ids) <= max_entries and not any(is_dev_feat[iid] for iid in u_ids):
                u_pad = bucket_size(len(u_ids), min_bucket=16)
                id_to_slot = {iid: slot for slot, iid in enumerate(u_ids)}
                k_tab = np.zeros((u_pad, b, pos_dim), dtype=np.float32)
                d_tab = np.zeros((u_pad, b, sample_dim), dtype=np.float32)
                m_tab = np.zeros((u_pad, b), dtype=bool)
                for slot, iid in enumerate(u_ids):
                    rk, rd, n_i = raw_cache[iid]
                    if n_i > 0:
                        k_tab[slot, :n_i] = rk[:n_i]
                        d_tab[slot, :n_i] = rd[:n_i]
                        m_tab[slot, :n_i] = True
                k_tab_j, d_tab_j, m_tab_j = jax.device_put((k_tab, d_tab, m_tab))
                _consume_drained(_enqueue_indexed(b_pairs, bs, id_to_slot, k_tab_j, d_tab_j, m_tab_j))
                del k_tab_j, d_tab_j, m_tab_j
                continue

            gpu_cache_b: "OrderedDict[int, Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, int]]" = OrderedDict()

            def _get_gpu(iid: int, _b: int = b, _cap: int = max_entries, _cache=gpu_cache_b):
                entry = _cache.get(iid)
                if entry is not None:
                    _cache.move_to_end(iid)
                    return entry
                entry = (
                    self._prepare_one(features[iid], _b)
                    if is_dev_feat[iid]
                    else self._pad_raw_to_gpu(*raw_cache[iid], _b)
                )
                _cache[iid] = entry
                while len(_cache) > _cap:
                    _cache.popitem(last=False)
                return entry

            _consume_drained(_enqueue_lru(b_pairs, bs, _get_gpu))
            gpu_cache_b.clear()
        return out


LightGlueMatcher = PretrainedLightGlueJAX

__all__ = [
    "LIGHTGLUE_FEATURE_SPECS",
    "LIGHTGLUE_PTH_URLS",
    "LightGlue",
    "LightGlueLayerStack",
    "LightGlueMatcher",
    "PretrainedLightGlueJAX",
    "extract_mutual_matches_jax",
]

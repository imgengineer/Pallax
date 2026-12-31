"""Shared Flax NNX layers and JAX tensor primitives for neural vision backbones.

Consolidates FP16 Tensor Core matmul/conv, eval-mode BatchNorm folding,
deformable 2D convolution, exact FP32 LayerNorm, 2D axial & interleaved RoPE,
align-corners bilinear resizing/grid sampling, and 2-pass spatial NMS into
one clean module shared across DINO, SuperPoint, ALIKED, LightGlue, and RoMaV2.
"""

from __future__ import annotations

from collections import deque
import dataclasses
from functools import partial
from typing import Any, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence, Tuple, TypeVar, runtime_checkable
import weakref

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.runtime import fused_dot_product_attention, is_gpu_backend

_T = TypeVar("_T")
_M = TypeVar("_M", bound=nnx.Module)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_MISSING = object()
_FAST_SPLIT_CACHE: "weakref.WeakKeyDictionary[nnx.Module, Tuple[Any, ...]]" = weakref.WeakKeyDictionary()


# ---------------------------------------------------------------------------
# Functional JAX / Tensor Core Primitives & Shared NNX Dispatch
# ---------------------------------------------------------------------------


def gpu_fp16_tc_available() -> bool:
    """Return True when the primary JAX device is a GPU capable of FP16 Tensor Cores."""
    return is_gpu_backend()


def gpu_bf16_tc_available() -> bool:
    """Return True when the primary JAX device supports native hardware BF16 Tensor Cores (sm_80+)."""
    if not is_gpu_backend():
        return False
    from pallax.kernels.mosaic.runtime import get_gpu_compute_capability

    cc = get_gpu_compute_capability()
    return cc is not None and cc >= (8, 0)


def resolve_tc_dtype(
    use_fp16_tc: bool,
    *,
    prefer_bf16: Optional[bool] = None,
) -> jnp.dtype:
    """Resolve Tensor Core compute dtype: BF16 on Ampere/Hopper/Blackwell (sm_80+), FP16 on Turing, FP32 on CPU.

    Honors ``PALLAX_NN_DTYPE`` (``"auto"``, ``"bf16"``, ``"fp16"``, ``"fp32"``) when set.
    """
    import os

    if not use_fp16_tc:
        return jnp.float32
    env = os.environ.get("PALLAX_NN_DTYPE", "").strip().lower()
    if env == "fp32":
        return jnp.float32
    if env == "fp16":
        return jnp.float16
    if env == "bf16":
        return jnp.bfloat16 if gpu_bf16_tc_available() else jnp.float16
    want_bf16 = gpu_bf16_tc_available() if prefer_bf16 is None else (bool(prefer_bf16) and gpu_bf16_tc_available())
    return jnp.bfloat16 if want_bf16 else jnp.float16


def weight_np_dtype(use_fp16_tc: bool, *, prefer_bf16: Optional[bool] = None) -> np.dtype:
    """Return host NumPy/ml_dtypes storage dtype matching ``use_fp16_tc`` and architecture."""
    dt = resolve_tc_dtype(use_fp16_tc, prefer_bf16=prefer_bf16)
    if dt == jnp.bfloat16:
        return np.dtype(jnp.bfloat16)
    return np.dtype(np.float16 if dt == jnp.float16 else np.float32)


def weight_jax_dtype(use_fp16_tc: bool, *, prefer_bf16: Optional[bool] = None) -> jnp.dtype:
    """Return JAX storage dtype matching ``use_fp16_tc`` and architecture (BF16 on sm_80+, FP16 on sm_75)."""
    return resolve_tc_dtype(use_fp16_tc, prefer_bf16=prefer_bf16)


def is_jax_array(x: Any) -> bool:
    """Return True if ``x`` is a ``jax.Array`` already resident on a JAX device."""
    return isinstance(x, jax.Array)


def _is_safe_immutable_static(val: Any) -> bool:
    """Return True if ``val`` is an immutable primitive, nested primitive tuple, or frozen dataclass."""
    if val is None or isinstance(val, (bool, int, str, bytes)):
        return True
    if isinstance(val, float):
        return val == val
    if isinstance(val, (tuple, frozenset)):
        return all(_is_safe_immutable_static(e) for e in val)
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        params = getattr(val, "__dataclass_params__", None)
        return bool(params is not None and getattr(params, "frozen", False))
    return False


def _build_fast_split_entry(
    module: nnx.Module,
    graphdef: nnx.GraphDef,
    state: nnx.State,
) -> Optional[Tuple[Any, ...]]:
    """Build a structural cache entry mapping ``state`` PyTree leaves back to live ``nnx.Variable``s."""
    try:
        path_leaves, treedef = jax.tree_util.tree_flatten_with_path(state)
    except Exception:
        return None

    edges: List[Tuple[Any, Any, bool, Any]] = []
    seen_edges: set[Tuple[int, Any, bool]] = set()
    visited_mods: Dict[int, nnx.Module] = {id(module): module}
    visited_containers: Dict[int, Any] = {}
    leaf_vars: List[nnx.Variable] = []

    for path, leaf in path_leaves:
        cur: Any = module
        for pe in path:
            if isinstance(cur, nnx.Variable):
                break
            if hasattr(pe, "key"):
                k = pe.key
            elif hasattr(pe, "idx"):
                k = pe.idx
            elif hasattr(pe, "name"):
                k = pe.name
            else:
                return None

            if isinstance(cur, (dict, nnx.Dict)):
                if k not in cur:
                    return None
                nxt = cur[k]
                is_item = True
                key_use: Any = k
                visited_containers[id(cur)] = cur
            elif isinstance(cur, (list, tuple, nnx.List)):
                if isinstance(k, int):
                    idx = k
                elif isinstance(k, str) and k.isdigit():
                    idx = int(k)
                else:
                    return None
                if idx < 0 or idx >= len(cur):
                    return None
                nxt = cur[idx]
                is_item = True
                key_use = idx
                visited_containers[id(cur)] = cur
            elif isinstance(k, str) and hasattr(cur, k):
                nxt = getattr(cur, k)
                is_item = False
                key_use = k
            else:
                return None

            ek = (id(cur), key_use, is_item)
            if ek not in seen_edges:
                seen_edges.add(ek)
                edges.append((cur, key_use, is_item, nxt))
            if isinstance(nxt, nnx.Module):
                visited_mods[id(nxt)] = nxt
            cur = nxt

        if not isinstance(cur, nnx.Variable) or cur[...] is not leaf:
            return None
        leaf_vars.append(cur)

    mod_lens: List[Tuple[nnx.Module, int]] = []
    static_checks: List[Tuple[nnx.Module, str, type, Any]] = []
    for m in visited_mods.values():
        d = m.__dict__
        mod_lens.append((m, len(d)))
        for attr, val in d.items():
            if attr.startswith(("_nnx", "_object__", "_pytree__", "_graph__")):
                continue
            if isinstance(val, (nnx.Variable, nnx.Module, nnx.List, nnx.Dict)):
                if (id(m), attr, False) not in seen_edges:
                    return None
                continue
            if _is_safe_immutable_static(val):
                static_checks.append((m, attr, type(val), val))
            else:
                return None

    container_lens = tuple((c, len(c)) for c in visited_containers.values())
    return (
        graphdef,
        treedef,
        tuple(edges),
        tuple(mod_lens),
        container_lens,
        tuple(static_checks),
        tuple(leaf_vars),
    )


def fast_nnx_split(module: nnx.Module) -> Tuple[nnx.GraphDef, nnx.State]:
    """Mutation-safe fast ``nnx.split`` reusing cached ``GraphDef`` while reading live ``Variable[...]`` values.

    Preserves 100% live visibility of in-place ``nnx.Optimizer.update`` / ``nnx.update`` mutations
    and automatically invalidates on any structural or static-attribute change.
    """
    entry = _FAST_SPLIT_CACHE.get(module)
    if entry is not None:
        graphdef, treedef, edges, mod_lens, container_lens, static_checks, leaf_vars = entry
        valid = True
        for m, n_attrs in mod_lens:
            if len(m.__dict__) != n_attrs:
                valid = False
                break
        if valid:
            for c, n_items in container_lens:
                if len(c) != n_items:
                    valid = False
                    break
        if valid:
            for parent, key, is_item, expected in edges:
                cur = parent[key] if is_item else getattr(parent, key, _MISSING)
                if cur is not expected:
                    valid = False
                    break
        if valid:
            for m, attr, orig_type, orig_val in static_checks:
                cur_val = getattr(m, attr, _MISSING)
                if type(cur_val) is not orig_type or cur_val != orig_val:
                    valid = False
                    break
        if valid:
            return graphdef, jax.tree_util.tree_unflatten(treedef, [v[...] for v in leaf_vars])

    graphdef, state = nnx.split(module)
    built = _build_fast_split_entry(module, graphdef, state)
    if built is not None:
        _FAST_SPLIT_CACHE[module] = built
    return graphdef, state


@partial(jax.jit, static_argnames=("graphdef", "method_name", "static_kwargs"))
def nnx_apply_jit(
    graphdef: nnx.GraphDef,
    state: nnx.State,
    *args: Any,
    method_name: Optional[str] = None,
    static_kwargs: Tuple[Tuple[str, Any], ...] = (),
) -> Any:
    """Module-level XLA-shared Flax NNX dispatcher (avoids per-instance JIT closures & stale GraphDefs)."""
    module = nnx.merge(graphdef, state)
    fn = module if method_name is None else getattr(module, method_name)
    if static_kwargs:
        return fn(*args, **dict(static_kwargs))
    return fn(*args)


def nnx_call(
    module: nnx.Module,
    *args: Any,
    method_name: Optional[str] = None,
    static_kwargs: Tuple[Tuple[str, Any], ...] = (),
) -> Any:
    """Split ``module`` live and invoke :func:`nnx_apply_jit` with cross-instance XLA cache sharing."""
    graphdef, state = fast_nnx_split(module)
    return nnx_apply_jit(graphdef, state, *args, method_name=method_name, static_kwargs=static_kwargs)


def stage_module_to_device(module: _M) -> _M:
    """Transfer all staged NumPy parameters/buffers in ``module`` to device in one batched ``device_put``."""
    nnx.update(module, jax.device_put(nnx.state(module)))
    return module


def normalize_float_unit_range_host(arr: np.ndarray, orig_dtype: np.dtype) -> np.ndarray:
    """Sanitize non-finite values and normalize uint8/uint16/float images into float32 ``[0, 1]``."""
    work = arr.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(work))):
        work = np.nan_to_num(work, nan=0.0, posinf=0.0, neginf=0.0)
    if orig_dtype == np.uint16:
        work = work * np.float32(1.0 / 65535.0)
    elif orig_dtype == np.uint8:
        work = work * np.float32(1.0 / 255.0)
    elif work.size > 0:
        w_max = float(work.max())
        if w_max > 255.5:
            work = work * np.float32(1.0 / 65535.0)
        elif w_max > 1.5:
            work = work * np.float32(1.0 / 255.0)
    return np.clip(work, 0.0, 1.0).astype(np.float32, copy=False)


def normalize_rgb_host(
    img: np.ndarray,
    *,
    owner: str = "model",
    keep_uint8: bool = True,
) -> np.ndarray:
    """Validate and convert 2D/3D (gray/RGB/RGBA) host images to 3-channel uint8 or float32 ``[0, 1]``."""
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3) or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D or 3D image for {owner}, got shape {arr.shape}")
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] != 3:
        raise ValueError(f"Unsupported channel count {arr.shape[2]} for {owner}")
    if keep_uint8 and arr.dtype == np.uint8:
        return arr
    return normalize_float_unit_range_host(arr, arr.dtype)


def normalize_float_unit_range_jax(arr: jax.Array) -> jax.Array:
    """Branchless on-device sanitization & normalization of uint8/uint16/float images into float32 ``[0, 1]``."""
    if arr.dtype == jnp.uint8:
        return arr.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    if arr.dtype == jnp.uint16:
        return arr.astype(jnp.float32) * jnp.float32(1.0 / 65535.0)
    work = jnp.nan_to_num(arr.astype(jnp.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if work.size > 0:
        w_max = jnp.max(work)
        scale = jnp.where(
            w_max > jnp.float32(255.5),
            jnp.float32(1.0 / 65535.0),
            jnp.where(w_max > jnp.float32(1.5), jnp.float32(1.0 / 255.0), jnp.float32(1.0)),
        )
        work = work * scale
    return jnp.clip(work, jnp.float32(0.0), jnp.float32(1.0))


def normalize_rgb_jax(
    img: jax.Array,
    *,
    owner: str = "model",
    keep_uint8: bool = True,
) -> jax.Array:
    """Validate and convert an on-device 2D/3D ``jax.Array`` to 3-channel uint8 or float32 ``[0, 1]``."""
    if img.size == 0 or img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D or 3D image for {owner}, got shape {img.shape}")
    if img.ndim == 2:
        arr = jnp.repeat(img[:, :, None], 3, axis=-1)
    elif img.shape[2] == 1:
        arr = jnp.repeat(img, 3, axis=-1)
    elif img.shape[2] == 4:
        arr = img[:, :, :3]
    elif img.shape[2] == 3:
        arr = img
    else:
        raise ValueError(f"Unsupported channel count {img.shape[2]} for {owner}")
    if keep_uint8 and arr.dtype == jnp.uint8:
        return arr
    return normalize_float_unit_range_jax(arr)


def rgb_to_gray_jax(img: jax.Array, *, owner: str = "model") -> jax.Array:
    """Convert an on-device 2D/3D ``jax.Array`` image to float32 grayscale ``(H, W)`` in ``[0, 1]``."""
    if img.size == 0 or img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D or 3D image for {owner}, got shape {img.shape}")
    if img.ndim == 2:
        return normalize_float_unit_range_jax(img)
    if img.shape[2] == 1:
        return normalize_float_unit_range_jax(img[:, :, 0])
    if img.shape[2] in (3, 4):
        rgb = normalize_float_unit_range_jax(img[:, :, :3])
        return (
            jnp.float32(0.299) * rgb[:, :, 0]
            + jnp.float32(0.587) * rgb[:, :, 1]
            + jnp.float32(0.114) * rgb[:, :, 2]
        )
    raise ValueError(f"Unsupported channel count {img.shape[2]} for {owner}")


@partial(jax.jit, static_argnames=("out_h", "out_w"))
def preprocess_rgb_batch_imagenet_jax(
    rgb_bhwc: jax.Array,
    out_h: int,
    out_w: int,
) -> jax.Array:
    """On-device unit-range normalization, bicubic-antialias resize, and ImageNet standardization."""
    arr = normalize_float_unit_range_jax(rgb_bhwc)
    B = arr.shape[0]
    if arr.shape[1] != out_h or arr.shape[2] != out_w:
        arr = jax.image.resize(arr, (B, out_h, out_w, 3), method="bicubic", antialias=True)
        arr = jnp.clip(arr, jnp.float32(0.0), jnp.float32(1.0))
    mean = jnp.asarray(IMAGENET_MEAN, dtype=jnp.float32)[None, None, None, :]
    std = jnp.asarray(IMAGENET_STD, dtype=jnp.float32)[None, None, None, :]
    return (arr - mean) / std


def pad_edge_div_nhwc(x: jax.Array, div_by: int = 32) -> Tuple[jax.Array, Tuple[int, int, int, int]]:
    """Edge-pad an NHWC tensor on-device to spatial multiples of ``div_by``."""
    H, W = int(x.shape[1]), int(x.shape[2])
    pad_ht = (((H // div_by) + 1) * div_by - H) % div_by
    pad_wd = (((W // div_by) + 1) * div_by - W) % div_by
    pl, pr = pad_wd // 2, pad_wd - pad_wd // 2
    pt, pb = pad_ht // 2, pad_ht - pad_ht // 2
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return x, (0, 0, 0, 0)
    return jnp.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="edge"), (pt, pb, pl, pr)


def compute_dino_global_descriptor(cls_out: jax.Array, patch_tokens: jax.Array) -> jax.Array:
    """Build unit-L2 ``[CLS || mean(patch)]`` retrieval descriptor from ``(B, C)`` and patch map/tokens."""
    cls_n = l2_normalize(cls_out, axis=-1, eps=1e-12)
    mean_p = jnp.mean(patch_tokens, axis=(1, 2)) if patch_tokens.ndim == 4 else jnp.mean(patch_tokens, axis=1)
    mean_p_n = l2_normalize(mean_p, axis=-1, eps=1e-12)
    return l2_normalize(jnp.concatenate([cls_n, mean_p_n], axis=-1), axis=-1, eps=1e-12)


def select_spatial_grid_topk_jax(
    valid_hw: jax.Array,
    score_hw: jax.Array,
    *,
    max_k: int,
    grid_cols: int,
    grid_rows: int,
    sort_by_score_if_under_cap: bool = False,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX round-robin spatially stratified top-K selection over a 2D ``(H, W)`` score map.

    Returns ``(ys [K], xs [K], scores [K], valid [K])`` matching the vectorized NumPy
    round-robin cell-rank selection without pulling dense ``(H, W)`` maps to host.
    """
    H, W = int(score_hw.shape[0]), int(score_hw.shape[1])
    N = H * W
    k_eff = min(max(0, int(max_k)), N)
    if k_eff == 0:
        return (
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.float32),
            jnp.zeros((0,), dtype=bool),
        )
    cols = max(1, int(grid_cols))
    rows = max(1, int(grid_rows))
    cols_i = jnp.int32(cols)
    rows_i = jnp.int32(rows)
    yy = jnp.arange(H, dtype=jnp.int32)[:, None]
    xx = jnp.arange(W, dtype=jnp.int32)[None, :]
    cx = jnp.clip((xx * cols_i) // jnp.int32(max(1, W)), jnp.int32(0), jnp.int32(cols - 1))
    cy = jnp.clip((yy * rows_i) // jnp.int32(max(1, H)), jnp.int32(0), jnp.int32(rows - 1))
    cell_id = jnp.broadcast_to(cy * cols_i + cx, (H, W)).reshape(N)

    sc_f = score_hw.reshape(N).astype(jnp.float32)
    valid_f = valid_hw.reshape(N) & jnp.isfinite(sc_f)
    sentinel_cell = jnp.int32(cols * rows)
    cell_key = jnp.where(valid_f, cell_id, sentinel_cell)
    neg_sc = jnp.where(valid_f, -sc_f, jnp.float32(jnp.inf))
    idx_flat = jnp.arange(N, dtype=jnp.int32)

    c_s, nsc_s, idx_s = jax.lax.sort((cell_key, neg_sc, idx_flat), num_keys=2, is_stable=True)
    pos = jnp.arange(N, dtype=jnp.int32)
    is_new = jnp.concatenate([jnp.ones((1,), dtype=bool), c_s[1:] != c_s[:-1]], axis=0)
    cell_start = jax.lax.associative_scan(jnp.maximum, jnp.where(is_new, pos, jnp.int32(-1)))
    valid_s = jnp.isfinite(nsc_s)
    rank = jnp.where(valid_s, pos - cell_start, jnp.int32(N))

    if sort_by_score_if_under_cap:
        under_cap = jnp.sum(valid_f.astype(jnp.int32)) <= jnp.int32(k_eff)
        eff_rank = jnp.where(under_cap, jnp.where(valid_s, jnp.int32(0), jnp.int32(N)), rank)
        tie_key = jnp.where(under_cap, idx_s, pos)
        _r_s, nsc2_s, _t_s, idx2_s = jax.lax.sort((eff_rank, nsc_s, tie_key, idx_s), num_keys=3, is_stable=True)
    else:
        _r_s, nsc2_s, idx2_s = jax.lax.sort((rank, nsc_s, idx_s), num_keys=2, is_stable=True)
    sel_flat = idx2_s[:k_eff]
    sel_nsc = nsc2_s[:k_eff]
    sel_valid = jnp.isfinite(sel_nsc)
    sel_scores = jnp.where(sel_valid, -sel_nsc, jnp.float32(0.0))
    ys = sel_flat // jnp.int32(W)
    xs = sel_flat % jnp.int32(W)
    return ys, xs, sel_scores, sel_valid


def iter_padded_chunks(items: Sequence[_T], batch_size: int) -> Iterator[Tuple[List[_T], List[_T], int]]:
    """Yield ``(real_chunk, padded_chunk, real_n)`` with fixed effective batch size to avoid tail recompiles."""
    n = len(items)
    if n == 0:
        return
    bs = max(1, int(batch_size))
    eff_bs = bs if n > bs else n
    for start in range(0, n, eff_bs):
        chunk = list(items[start : start + eff_bs])
        real_n = len(chunk)
        padded = chunk + [chunk[-1]] * (eff_bs - real_n) if real_n < eff_bs else chunk
        yield chunk, padded, real_n


def iter_async_device_get(
    enqueued: Iterable[Tuple[_T, Any]],
    *,
    prefetch: int = 2,
) -> Iterator[Tuple[_T, Any]]:
    """Double-buffered async D2H drain overlapping chunk ``k+1`` GPU execution with chunk ``k`` CPU work."""
    depth = max(1, int(prefetch))
    buf: deque[Tuple[_T, Any]] = deque()
    for meta, dev_tree in enqueued:
        buf.append((meta, dev_tree))
        if len(buf) >= depth:
            old_meta, old_dev = buf.popleft()
            yield old_meta, jax.device_get(old_dev)
    while buf:
        old_meta, old_dev = buf.popleft()
        yield old_meta, jax.device_get(old_dev)


def tc_matmul(a: jnp.ndarray, b: jnp.ndarray, use_fp16_tc: bool) -> jnp.ndarray:
    """Tensor Core matmul with FP32 accumulation (native BF16 on sm_80+, FP16 on sm_75)."""
    if use_fp16_tc:
        dt = b.dtype if b.dtype in (jnp.bfloat16, jnp.float16) else resolve_tc_dtype(True)
        a_h = a if a.dtype == dt else a.astype(dt)
        b_h = b if b.dtype == dt else b.astype(dt)
        return jnp.matmul(a_h, b_h, preferred_element_type=jnp.float32)
    return jnp.matmul(
        a.astype(jnp.float32), b.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
    )


def fold_bn_conv(
    w_oihw: np.ndarray,
    b: Optional[np.ndarray],
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode ``BatchNorm2d`` into a preceding ``Conv2d`` in float32 (returns NumPy)."""
    w_f = w_oihw.astype(np.float32)
    b_f = np.zeros((w_f.shape[0],), dtype=np.float32) if b is None else b.astype(np.float32)
    scale = bn_w.astype(np.float32) / np.sqrt(bn_var.astype(np.float32) + np.float32(eps))
    w_folded = w_f * scale[:, None, None, None]
    b_folded = (b_f - bn_mean.astype(np.float32)) * scale + bn_b.astype(np.float32)
    return w_folded, b_folded


def oihw_to_hwio_np(w_oihw: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    """Transpose PyTorch ``(O, I, H, W)`` conv weights to contiguous NumPy ``(H, W, I, O)``."""
    return np.ascontiguousarray(np.transpose(w_oihw, (2, 3, 1, 0)), dtype=dtype)


def linear_oi_to_io_np(w_oi: np.ndarray, *, use_fp16_tc: bool = False) -> np.ndarray:
    """Transpose PyTorch ``(O, I)`` linear weights to contiguous NumPy ``(I, O)`` in target dtype."""
    return np.ascontiguousarray(w_oi.T, dtype=weight_np_dtype(use_fp16_tc))


def iohw_to_ihwo_np(w_iohw: np.ndarray, *, use_fp16_tc: bool = False) -> np.ndarray:
    """Transpose PyTorch ``(I, O, H, W)`` ConvTranspose weights to contiguous NumPy ``(I, H, W, O)``."""
    return np.ascontiguousarray(np.transpose(w_iohw, (0, 2, 3, 1)), dtype=weight_np_dtype(use_fp16_tc))


def oihw_to_hwio(w_oihw: np.ndarray, *, use_fp16_tc: bool = False) -> jnp.ndarray:
    """Transpose PyTorch ``(O, I, H, W)`` conv weights to JAX ``(H, W, I, O)`` directly in target dtype."""
    return jax.device_put(oihw_to_hwio_np(w_oihw, dtype=weight_np_dtype(use_fp16_tc)))


def conv2d_nhwc(
    x: jnp.ndarray,
    w_hwio: jnp.ndarray,
    b: Optional[jnp.ndarray] = None,
    *,
    pad: int | str = 1,
    stride: int = 1,
    groups: int = 1,
    use_fp16_tc: bool = False,
) -> jnp.ndarray:
    """NHWC 2D convolution supporting integer/string padding, groups, and BF16/FP16 Tensor Cores."""
    if isinstance(pad, str):
        padding: str | Tuple[Tuple[int, int], Tuple[int, int]] = pad
    else:
        padding = ((pad, pad), (pad, pad)) if pad > 0 else ((0, 0), (0, 0))
    if use_fp16_tc:
        dt = w_hwio.dtype if w_hwio.dtype in (jnp.bfloat16, jnp.float16) else resolve_tc_dtype(True)
        x_in = x if x.dtype == dt else x.astype(dt)
        w_in = w_hwio if w_hwio.dtype == dt else w_hwio.astype(dt)
        y = jax.lax.conv_general_dilated(
            x_in,
            w_in,
            window_strides=(stride, stride),
            padding=padding,
            feature_group_count=groups,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            preferred_element_type=jnp.float32,
        )
    else:
        y = jax.lax.conv_general_dilated(
            x.astype(jnp.float32),
            w_hwio.astype(jnp.float32),
            window_strides=(stride, stride),
            padding=padding,
            feature_group_count=groups,
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            precision=jax.lax.Precision.HIGHEST,
        )
    if b is not None:
        y = y + b.astype(jnp.float32)[None, None, None, :]
    return y


def conv_transpose_exact_nhwc(
    x_nhwc: jnp.ndarray,
    w_ihwo: jnp.ndarray,
    b: Optional[jnp.ndarray],
    k: int,
    *,
    use_fp16_tc: bool = False,
) -> jnp.ndarray:
    """Exact ``ConvTranspose2d(kernel=k, stride=k, pad=0)`` on NHWC via a compact 2D GEMM."""
    B, H, W, C_in = x_nhwc.shape
    C_out = w_ihwo.shape[-1]
    x_mat = x_nhwc.reshape(B * H * W, C_in)
    w_mat = w_ihwo.reshape(C_in, k * k * C_out)
    y = tc_matmul(x_mat, w_mat, use_fp16_tc).reshape(B, H, W, k, k, C_out)
    y = jnp.transpose(y, (0, 1, 3, 2, 4, 5)).reshape(B, H * k, W * k, C_out)
    if b is not None:
        y = y + b.astype(jnp.float32)[None, None, None, :]
    return y


def l2_normalize(
    x: jnp.ndarray,
    *,
    axis: int = -1,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Autodiff-safe L2 normalization using ``rsqrt(max(sum(x^2), eps^2))`` (zero-vector NaN-free)."""
    xf = x.astype(jnp.float32) if x.dtype not in (jnp.float32, jnp.float64) else x
    eps_sq = jnp.asarray(eps * eps, dtype=xf.dtype)
    sq_sum = jnp.sum(xf * xf, axis=axis, keepdims=True)
    return xf * jax.lax.rsqrt(jnp.maximum(sq_sum, eps_sq))


def layer_norm_f32(
    x: jnp.ndarray,
    w: jnp.ndarray,
    b: jnp.ndarray,
    eps: float = 1e-5,
) -> jnp.ndarray:
    """Exact FP32 LayerNorm over the last axis."""
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean((xf - mu) ** 2, axis=-1, keepdims=True)
    return (xf - mu) * jax.lax.rsqrt(var + jnp.float32(eps)) * w.astype(jnp.float32) + b.astype(jnp.float32)


def max_pool_2x2_nhwc(x: jnp.ndarray) -> jnp.ndarray:
    """Differentiable valid 2x2 stride-2 spatial max pooling on NHWC tensors."""
    B, H, W, C = x.shape
    if H < 2 or W < 2:
        raise ValueError(f"max_pool_2x2_nhwc requires H >= 2 and W >= 2, got {(H, W)}")
    h2, w2 = H // 2, W // 2
    return jnp.max(x[:, : h2 * 2, : w2 * 2, :].reshape(B, h2, 2, w2, 2, C), axis=(2, 4))


def avg_pool2d_nhwc(x: jnp.ndarray, k: int) -> jnp.ndarray:
    """Differentiable valid kxk stride-k average pooling on NHWC tensors."""
    B, H, W, C = x.shape
    if k <= 0:
        raise ValueError(f"avg_pool2d_nhwc requires k > 0, got {k}")
    if H < k or W < k:
        raise ValueError(f"avg_pool2d_nhwc requires H >= {k} and W >= {k}, got {(H, W)}")
    hk, wk = H // k, W // k
    return jnp.mean(x[:, : hk * k, : wk * k, :].reshape(B, hk, k, wk, k, C), axis=(2, 4))


def simple_nms_2d(scores: jnp.ndarray, nms_radius: int) -> jnp.ndarray:
    """Exact 2-iteration ``simple_nms`` supporting both ``(B, H, W)`` and ``(B, H, W, 1)``."""
    if nms_radius <= 0:
        return scores
    squeeze_last = scores.ndim == 3
    s4 = scores[:, :, :, None] if squeeze_last else scores
    s4_ng = jax.lax.stop_gradient(s4)
    p = int(nms_radius)
    k = 2 * p + 1

    def max_pool(x: jnp.ndarray) -> jnp.ndarray:
        return jax.lax.reduce_window(
            x,
            init_value=jnp.asarray(-jnp.inf, dtype=x.dtype),
            computation=jax.lax.max,
            window_dimensions=(1, k, k, 1),
            window_strides=(1, 1, 1, 1),
            padding=((0, 0), (p, p), (p, p), (0, 0)),
        )

    zeros_ng = jnp.zeros_like(s4_ng)
    max_mask = s4_ng == max_pool(s4_ng)
    for _ in range(2):
        supp_mask = max_pool(max_mask.astype(jnp.float32)) > 0.0
        supp_scores = jnp.where(supp_mask, zeros_ng, s4_ng)
        new_max = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max & (~supp_mask))
    out = jnp.where(max_mask, s4, jnp.zeros_like(s4))
    return out[:, :, :, 0] if squeeze_last else out


# ---------------------------------------------------------------------------
# Bilinear Resize, Grid Sample & Deformable Convolution
# ---------------------------------------------------------------------------


def bilinear_resize_nhwc(
    x: jnp.ndarray,
    out_h: int,
    out_w: int,
    *,
    align_corners: bool = False,
) -> jnp.ndarray:
    """Exact PyTorch ``F.interpolate(..., mode='bilinear', align_corners=...)`` on NHWC (separable)."""
    _B, H, W, _C = x.shape
    if H <= 0 or W <= 0 or out_h <= 0 or out_w <= 0:
        raise ValueError(
            f"bilinear_resize_nhwc requires positive input/output dims, got ({H}, {W}) -> ({out_h}, {out_w})"
        )
    xf = x.astype(jnp.float32) if x.dtype != jnp.float32 else x
    if H == out_h and W == out_w:
        return xf
    if align_corners:
        ys = jnp.linspace(0.0, float(H - 1), out_h, dtype=jnp.float32) if out_h > 1 else jnp.zeros((1,), dtype=jnp.float32)
        xs = jnp.linspace(0.0, float(W - 1), out_w, dtype=jnp.float32) if out_w > 1 else jnp.zeros((1,), dtype=jnp.float32)
    else:
        ys = jnp.clip((jnp.arange(out_h, dtype=jnp.float32) + 0.5) * (float(H) / float(out_h)) - 0.5, 0.0, float(max(H - 1, 0)))
        xs = jnp.clip((jnp.arange(out_w, dtype=jnp.float32) + 0.5) * (float(W) / float(out_w)) - 0.5, 0.0, float(max(W - 1, 0)))
    y0 = jnp.floor(ys).astype(jnp.int32)
    x0 = jnp.floor(xs).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, H - 1)
    x1 = jnp.minimum(x0 + 1, W - 1)
    wy = (ys - y0.astype(jnp.float32))[None, :, None, None]
    wx = (xs - x0.astype(jnp.float32))[None, None, :, None]
    # Separable 1D-then-1D interpolation along whichever axis creates the smaller intermediate
    if out_h * W <= H * out_w:
        tmp = (jnp.float32(1.0) - wy) * xf[:, y0, :, :] + wy * xf[:, y1, :, :]
        return (jnp.float32(1.0) - wx) * tmp[:, :, x0, :] + wx * tmp[:, :, x1, :]
    tmp = (jnp.float32(1.0) - wx) * xf[:, :, x0, :] + wx * xf[:, :, x1, :]
    return (jnp.float32(1.0) - wy) * tmp[:, y0, :, :] + wy * tmp[:, y1, :, :]


def bilinear_zero_indices_and_weights(
    px: jnp.ndarray,
    py: jnp.ndarray,
    H: int,
    W: int,
) -> Tuple[
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
    jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray,
]:
    """Compute clipped corner indices and zero-padded bilinear weights (trailing channel axis)."""
    # Clamp coordinates to [-2, W+1] / [-2, H+1] in float32 before floor/int32 cast
    # to avoid int32 overflow and 0*inf NaN gradients while preserving exact OOB=0 weights.
    px_f = jnp.clip(px.astype(jnp.float32), jnp.float32(-2.0), jnp.float32(W + 1))
    py_f = jnp.clip(py.astype(jnp.float32), jnp.float32(-2.0), jnp.float32(H + 1))
    y0 = jnp.floor(py_f).astype(jnp.int32)
    x0 = jnp.floor(px_f).astype(jnp.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    ly = py_f - y0.astype(jnp.float32)
    lx = px_f - x0.astype(jnp.float32)
    hy = jnp.float32(1.0) - ly
    hx = jnp.float32(1.0) - lx

    y0c = jnp.clip(y0, 0, H - 1)
    y1c = jnp.clip(y1, 0, H - 1)
    x0c = jnp.clip(x0, 0, W - 1)
    x1c = jnp.clip(x1, 0, W - 1)

    m_y0 = (y0 >= 0) & (y0 < H)
    m_y1 = (y1 >= 0) & (y1 < H)
    m_x0 = (x0 >= 0) & (x0 < W)
    m_x1 = (x1 >= 0) & (x1 < W)

    w00 = jnp.where(m_y0 & m_x0, hy * hx, jnp.float32(0.0))[..., None]
    w01 = jnp.where(m_y0 & m_x1, hy * lx, jnp.float32(0.0))[..., None]
    w10 = jnp.where(m_y1 & m_x0, ly * hx, jnp.float32(0.0))[..., None]
    w11 = jnp.where(m_y1 & m_x1, ly * lx, jnp.float32(0.0))[..., None]
    return y0c, y1c, x0c, x1c, w00, w01, w10, w11


def grid_sample_hwc_zero(
    x: jnp.ndarray,   # (H, W, C)
    px: jnp.ndarray,  # (...) pixel x in [0, W-1]
    py: jnp.ndarray,  # (...) pixel y in [0, H-1]
) -> jnp.ndarray:
    """Exact ``F.grid_sample(..., mode='bilinear', padding_mode='zeros', align_corners=True)`` on HWC."""
    H, W, _C = x.shape
    y0c, y1c, x0c, x1c, w00, w01, w10, w11 = bilinear_zero_indices_and_weights(px, py, H, W)
    return x[y0c, x0c] * w00 + x[y0c, x1c] * w01 + x[y1c, x0c] * w10 + x[y1c, x1c] * w11


def grid_sample_nhwc_zero(
    x_bhwc: jnp.ndarray,    # (B, H, W, C)
    grid_bhw2: jnp.ndarray,  # (B, Ho, Wo, 2) in [-1, 1] (x, y)
) -> jnp.ndarray:
    """Exact PyTorch ``F.grid_sample(mode='bilinear', padding_mode='zeros', align_corners=False)``."""
    B, H, W, _C = x_bhwc.shape
    px = (grid_bhw2[..., 0].astype(jnp.float32) + jnp.float32(1.0)) * (jnp.float32(W) * jnp.float32(0.5)) - jnp.float32(0.5)
    py = (grid_bhw2[..., 1].astype(jnp.float32) + jnp.float32(1.0)) * (jnp.float32(H) * jnp.float32(0.5)) - jnp.float32(0.5)
    y0c, y1c, x0c, x1c, w00, w01, w10, w11 = bilinear_zero_indices_and_weights(px, py, H, W)
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None, None]
    return (
        x_bhwc[b_idx, y0c, x0c] * w00
        + x_bhwc[b_idx, y0c, x1c] * w01
        + x_bhwc[b_idx, y1c, x0c] * w10
        + x_bhwc[b_idx, y1c, x1c] * w11
    )


def deform_conv2d_nhwc(
    x: jnp.ndarray,       # (B, H, W, C_in)
    offset: jnp.ndarray,  # (B, H_out, W_out, 2*9) in (dy_0, dx_0, dy_1, dx_1, ...) order
    weight: jnp.ndarray,  # (3, 3, C_in, C_out)
    bias: Optional[jnp.ndarray] = None,
    *,
    padding: int = 1,
    use_fp16_tc: bool = False,
) -> jnp.ndarray:
    """Exact pure-JAX ``torchvision.ops.deform_conv2d`` (3x3, stride=1, dilation=1) in native NHWC."""
    B, H, W, _C_in = x.shape
    H_out, W_out = offset.shape[1], offset.shape[2]
    C_out = weight.shape[3]
    kh_grid = jnp.arange(H_out, dtype=jnp.float32)[None, :, None]
    kw_grid = jnp.arange(W_out, dtype=jnp.float32)[None, None, :]
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None, None]
    x_f = x if (use_fp16_tc and x.dtype == jnp.float16) else x.astype(jnp.float32)

    acc = jnp.zeros((B, H_out, W_out, C_out), dtype=jnp.float32)
    for idx in range(9):
        i = idx // 3
        j = idx % 3
        dy = offset[:, :, :, 2 * idx].astype(jnp.float32)
        dx = offset[:, :, :, 2 * idx + 1].astype(jnp.float32)
        py = kh_grid + jnp.float32(i - padding) + dy
        px = kw_grid + jnp.float32(j - padding) + dx
        y0c, y1c, x0c, x1c, w00, w01, w10, w11 = bilinear_zero_indices_and_weights(px, py, H, W)
        sampled = (
            x_f[b_idx, y0c, x0c].astype(jnp.float32) * w00
            + x_f[b_idx, y0c, x1c].astype(jnp.float32) * w01
            + x_f[b_idx, y1c, x0c].astype(jnp.float32) * w10
            + x_f[b_idx, y1c, x1c].astype(jnp.float32) * w11
        )
        acc = acc + tc_matmul(sampled, weight[i, j], use_fp16_tc)

    if bias is not None:
        acc = acc + bias.astype(jnp.float32)[None, None, None, :]
    return acc


def deform_conv2d_nchw(
    x: jnp.ndarray,
    offset: jnp.ndarray,
    weight: jnp.ndarray,
    bias: Optional[jnp.ndarray] = None,
    *,
    padding: int = 1,
) -> jnp.ndarray:
    """Exact ``torchvision.ops.deform_conv2d`` wrapper for NCHW tensors."""
    y = deform_conv2d_nhwc(
        jnp.transpose(x, (0, 2, 3, 1)),
        jnp.transpose(offset, (0, 2, 3, 1)),
        jnp.transpose(weight, (2, 3, 1, 0)),
        bias,
        padding=padding,
        use_fp16_tc=False,
    )
    return jnp.transpose(y, (0, 3, 1, 2))


# ---------------------------------------------------------------------------
# Unified 2D Rotary Positional Encoding (RoPE)
# ---------------------------------------------------------------------------


def rotate_half_split(x: jnp.ndarray) -> jnp.ndarray:
    """Split-half RoPE rotation ``[-x2, x1]`` (DINOv3 & RoMaV2 MatchTransformer)."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def rotate_half_interleaved(x: jnp.ndarray) -> jnp.ndarray:
    """Interleaved 2D RoPE rotation ``[-x1, x0, -x3, x2, ...]`` (LightGlue)."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return jnp.stack([-x2, x1], axis=-1).reshape(x.shape)


def build_axial_rope_2d(
    h_p: int,
    w_p: int,
    *,
    periods: Optional[jnp.ndarray] = None,
    head_dim: Optional[int] = None,
    rope_theta: float = 100.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact 2D axial box RoPE ``(sin, cos)`` of shape ``(h_p * w_p, head_dim)``."""
    if h_p <= 0 or w_p <= 0:
        raise ValueError(f"build_axial_rope_2d requires h_p > 0 and w_p > 0, got ({h_p}, {w_p})")
    ch = (jnp.arange(h_p, dtype=jnp.float32) + 0.5) / jnp.float32(h_p)
    cw = (jnp.arange(w_p, dtype=jnp.float32) + 0.5) / jnp.float32(w_p)
    gh, gw = jnp.meshgrid(ch, cw, indexing="ij")
    coords = jnp.float32(2.0) * jnp.stack([gh, gw], axis=-1).reshape(h_p * w_p, 2) - jnp.float32(1.0)
    if periods is None:
        if head_dim is None or head_dim <= 0 or head_dim % 4 != 0:
            raise ValueError(
                f"build_axial_rope_2d requires head_dim > 0 divisible by 4 when periods is None, got {head_dim}"
            )
        half_d = head_dim // 2
        periods_f32 = jnp.float32(rope_theta) ** (
            jnp.float32(2.0) * jnp.arange(head_dim // 4, dtype=jnp.float32) / jnp.float32(half_d)
        )
    else:
        periods_f32 = jnp.asarray(periods, dtype=jnp.float32)
    angles = (jnp.float32(2.0 * np.pi) * coords[:, :, None] / periods_f32[None, None, :]).reshape(h_p * w_p, -1)
    angles = jnp.concatenate([angles, angles], axis=-1)
    return jnp.sin(angles), jnp.cos(angles)


def apply_rope_split(x: jnp.ndarray, sin: jnp.ndarray, cos: jnp.ndarray) -> jnp.ndarray:
    """Apply split-half RoPE in FP32 and cast back to ``x.dtype``."""
    xf = x.astype(jnp.float32)
    return (xf * cos + rotate_half_split(xf) * sin).astype(x.dtype)


# ---------------------------------------------------------------------------
# Reusable Flax NNX Building Blocks
# ---------------------------------------------------------------------------


class ModelBuffer(nnx.Variable):
    """Non-trainable model buffer kept in ``nnx.State`` (excluded from ``nnx.Param`` updates)."""


class TCConv2d(nnx.Module):
    """Flax NNX NHWC 2D Convolution supporting FP16 Tensor Cores and zero-overhead weight loading."""

    def __init__(
        self,
        kernel: Any,
        bias: Optional[Any] = None,
        *,
        pad: int | str = 1,
        stride: int = 1,
        groups: int = 1,
        use_fp16_tc: bool = False,
    ) -> None:
        self.kernel = nnx.Param(kernel)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.pad = pad
        self.stride = int(stride)
        self.groups = int(groups)
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, x: jax.Array) -> jax.Array:
        b = self.bias[...] if self.bias is not None else None
        return conv2d_nhwc(
            x,
            self.kernel[...],
            b,
            pad=self.pad,
            stride=self.stride,
            groups=self.groups,
            use_fp16_tc=self.use_fp16_tc,
        )

    @classmethod
    def from_pytorch(
        cls,
        w_oihw: np.ndarray,
        b: Optional[np.ndarray] = None,
        *,
        pad: int | str = 1,
        stride: int = 1,
        groups: int = 1,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "TCConv2d":
        k_np = oihw_to_hwio_np(w_oihw, dtype=weight_np_dtype(use_fp16_tc))
        b_np = np.ascontiguousarray(b, dtype=np.float32) if b is not None else None
        if device_put:
            if b_np is not None:
                k, b_arr = jax.device_put((k_np, b_np))
            else:
                k, b_arr = jax.device_put(k_np), None
        else:
            k, b_arr = k_np, b_np
        return cls(k, b_arr, pad=pad, stride=stride, groups=groups, use_fp16_tc=use_fp16_tc)

    @classmethod
    def from_folded_bn(
        cls,
        w_oihw: np.ndarray,
        b: Optional[np.ndarray],
        bn_w: np.ndarray,
        bn_b: np.ndarray,
        bn_mean: np.ndarray,
        bn_var: np.ndarray,
        *,
        eps: float = 1e-5,
        pad: int | str = 1,
        stride: int = 1,
        groups: int = 1,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "TCConv2d":
        wf, bf = fold_bn_conv(w_oihw, b, bn_w, bn_b, bn_mean, bn_var, eps=eps)
        return cls.from_pytorch(
            wf,
            bf,
            pad=pad,
            stride=stride,
            groups=groups,
            use_fp16_tc=use_fp16_tc,
            device_put=device_put,
        )


class TCConvTranspose2d(nnx.Module):
    """Flax NNX exact ``ConvTranspose2d(kernel=k, stride=k, pad=0)`` on NHWC via compact 2D GEMM."""

    def __init__(
        self,
        kernel: Any,
        bias: Optional[Any] = None,
        *,
        kernel_size: int,
        use_fp16_tc: bool = False,
    ) -> None:
        self.kernel = nnx.Param(kernel)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.kernel_size = int(kernel_size)
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, x: jax.Array) -> jax.Array:
        b = self.bias[...] if self.bias is not None else None
        return conv_transpose_exact_nhwc(
            x,
            self.kernel[...],
            b,
            k=self.kernel_size,
            use_fp16_tc=self.use_fp16_tc,
        )

    @classmethod
    def from_pytorch(
        cls,
        w_iohw: np.ndarray,
        b: Optional[np.ndarray] = None,
        *,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "TCConvTranspose2d":
        k_np = iohw_to_ihwo_np(w_iohw, use_fp16_tc=use_fp16_tc)
        k_size = int(w_iohw.shape[2])
        b_np = np.ascontiguousarray(b, dtype=np.float32) if b is not None else None
        if device_put:
            if b_np is not None:
                k, b_arr = jax.device_put((k_np, b_np))
            else:
                k, b_arr = jax.device_put(k_np), None
        else:
            k, b_arr = k_np, b_np
        return cls(k, b_arr, kernel_size=k_size, use_fp16_tc=use_fp16_tc)


class TCLinear(nnx.Module):
    """Flax NNX Linear projection supporting FP16 Tensor Core matmul with FP32 accumulation."""

    def __init__(
        self,
        kernel: Any,
        bias: Optional[Any] = None,
        *,
        use_fp16_tc: bool = False,
    ) -> None:
        self.kernel = nnx.Param(kernel)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, x: jax.Array) -> jax.Array:
        y = tc_matmul(x, self.kernel[...], self.use_fp16_tc)
        if self.bias is not None:
            y = y + self.bias[...].astype(jnp.float32)
        return y

    @classmethod
    def from_pytorch(
        cls,
        w_oi: np.ndarray,
        b: Optional[np.ndarray] = None,
        *,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "TCLinear":
        k_np = linear_oi_to_io_np(w_oi, use_fp16_tc=use_fp16_tc)
        b_np = np.ascontiguousarray(b, dtype=np.float32) if b is not None else None
        if device_put:
            if b_np is not None:
                k, b_arr = jax.device_put((k_np, b_np))
            else:
                k, b_arr = jax.device_put(k_np), None
        else:
            k, b_arr = k_np, b_np
        return cls(k, b_arr, use_fp16_tc=use_fp16_tc)


class LayerNormF32(nnx.Module):
    """Flax NNX exact FP32 LayerNorm over the trailing axis."""

    def __init__(self, scale: Any, bias: Any, *, eps: float = 1e-5) -> None:
        self.scale = nnx.Param(scale)
        self.bias = nnx.Param(bias)
        self.eps = float(eps)

    def __call__(self, x: jax.Array) -> jax.Array:
        return layer_norm_f32(x, self.scale[...], self.bias[...], self.eps)

    @classmethod
    def from_pytorch(
        cls,
        w: np.ndarray,
        b: np.ndarray,
        *,
        eps: float = 1e-5,
        device_put: bool = True,
    ) -> "LayerNormF32":
        w_np = np.ascontiguousarray(w, dtype=np.float32)
        b_np = np.ascontiguousarray(b, dtype=np.float32)
        if device_put:
            w_arr, b_arr = jax.device_put((w_np, b_np))
        else:
            w_arr, b_arr = w_np, b_np
        return cls(w_arr, b_arr, eps=eps)


class DeformConv2d(nnx.Module):
    """Flax NNX 3x3 Deformable Convolution with clamped learned offset predictor."""

    def __init__(
        self,
        offset_conv: TCConv2d,
        kernel: Any,
        bias: Optional[Any] = None,
        *,
        padding: int = 1,
        use_fp16_tc: bool = False,
    ) -> None:
        self.offset_conv = offset_conv
        self.kernel = nnx.Param(kernel)
        self.bias = nnx.Param(bias) if bias is not None else None
        self.padding = int(padding)
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, x: jax.Array) -> jax.Array:
        H, W = x.shape[1], x.shape[2]
        max_off = jnp.float32(max(H, W) / 4.0)
        off = jnp.clip(self.offset_conv(x), -max_off, max_off)
        b = self.bias[...] if self.bias is not None else None
        return deform_conv2d_nhwc(
            x, off, self.kernel[...], b, padding=self.padding, use_fp16_tc=self.use_fp16_tc
        )


class DepthwiseSeparableBlockStack(nnx.Module):
    """Scanned stack of depthwise-separable ReLU conv blocks stored as stacked ``nnx.Param`` tensors."""

    def __init__(
        self,
        dw_w: Any,
        dw_b: Any,
        pw_w: Any,
        pw_b: Any,
        *,
        hidden_dim: int,
        k_pad: int,
        use_fp16_tc: bool = False,
    ) -> None:
        self.dw_w = nnx.Param(dw_w)
        self.dw_b = nnx.Param(dw_b)
        self.pw_w = nnx.Param(pw_w)
        self.pw_b = nnx.Param(pw_b)
        self.hidden_dim = int(hidden_dim)
        self.k_pad = int(k_pad)
        self.use_fp16_tc = bool(use_fp16_tc)

    def __call__(self, x: jax.Array) -> jax.Array:
        if int(self.dw_w[...].shape[0]) == 0:
            return x
        scan_dict = {
            "dw_w": self.dw_w[...],
            "dw_b": self.dw_b[...],
            "pw_w": self.pw_w[...],
            "pw_b": self.pw_b[...],
        }
        use_fp16 = self.use_fp16_tc
        hidden_dim = self.hidden_dim
        k_pad = self.k_pad

        def _step(h: jax.Array, lw: Dict[str, jax.Array]):
            y = conv2d_nhwc(h, lw["dw_w"], lw["dw_b"], pad=k_pad, groups=hidden_dim, use_fp16_tc=use_fp16)
            y = jax.nn.relu(y)
            return conv2d_nhwc(y, lw["pw_w"], lw["pw_b"], pad=0, use_fp16_tc=use_fp16), None

        out, _ = jax.lax.scan(_step, x, scan_dict)
        return out


def vit_block_forward(
    h: jax.Array,
    lw: Dict[str, jax.Array],
    *,
    num_heads: int,
    eps: float = 1e-5,
    use_gated_mlp: bool = False,
    use_fp16_tc: bool = False,
    rope_sin: Optional[jax.Array] = None,
    rope_cos: Optional[jax.Array] = None,
    rope_prefix: int = 0,
) -> jax.Array:
    """Single pre-norm ViT block with FP32 LayerNorm, optional 2D axial RoPE, LayerScale, and GELU/SwiGLU."""
    B, seq_len, C = h.shape
    head_dim = C // num_heads
    y = layer_norm_f32(h, lw["n1_w"], lw["n1_b"], eps)
    q = (tc_matmul(y, lw["q_w"], use_fp16_tc) + lw["q_b"]).reshape(B, seq_len, num_heads, head_dim)
    k = (tc_matmul(y, lw["k_w"], use_fp16_tc) + lw["k_b"]).reshape(B, seq_len, num_heads, head_dim)
    v = (tc_matmul(y, lw["v_w"], use_fp16_tc) + lw["v_b"]).reshape(B, seq_len, num_heads, head_dim)

    if rope_sin is not None and rope_cos is not None:
        if rope_prefix > 0:
            q_patch = apply_rope_split(q[:, rope_prefix:, :, :], rope_sin, rope_cos)
            k_patch = apply_rope_split(k[:, rope_prefix:, :, :], rope_sin, rope_cos)
            q = jnp.concatenate([q[:, :rope_prefix, :, :], q_patch], axis=1)
            k = jnp.concatenate([k[:, :rope_prefix, :, :], k_patch], axis=1)
        else:
            q = apply_rope_split(q, rope_sin, rope_cos)
            k = apply_rope_split(k, rope_sin, rope_cos)

    attn_out = fused_dot_product_attention(q, k, v, use_fp16=use_fp16_tc).reshape(B, seq_len, C)
    attn_out = tc_matmul(attn_out, lw["o_w"], use_fp16_tc) + lw["o_b"]
    h = h + attn_out * lw["ls1"][None, None, :]

    z = layer_norm_f32(h, lw["n2_w"], lw["n2_b"], eps)
    if use_gated_mlp:
        gate = jax.nn.silu(tc_matmul(z, lw["gate_w"], use_fp16_tc) + lw["gate_b"])
        up = tc_matmul(z, lw["fc1_w"], use_fp16_tc) + lw["fc1_b"]
        mlp_mid = gate * up
    else:
        mlp_mid = jax.nn.gelu(
            (tc_matmul(z, lw["fc1_w"], use_fp16_tc) + lw["fc1_b"]).astype(jnp.float32),
            approximate=False,
        )
    mlp_out = tc_matmul(mlp_mid, lw["fc2_w"], use_fp16_tc) + lw["fc2_b"]
    return h + mlp_out * lw["ls2"][None, None, :]


class ViTBlockStack(nnx.Module):
    """Scanned stack of ``L`` ViT Transformer blocks stored as stacked ``nnx.Param`` tensors."""

    def __init__(
        self,
        layers: Dict[str, Any],
        *,
        num_heads: int,
        layer_norm_eps: float = 1e-5,
        use_gated_mlp: bool = False,
        use_fp16_tc: bool = False,
        remat: bool = False,
    ) -> None:
        self.n1_w = nnx.Param(layers["n1_w"])
        self.n1_b = nnx.Param(layers["n1_b"])
        self.n2_w = nnx.Param(layers["n2_w"])
        self.n2_b = nnx.Param(layers["n2_b"])
        self.q_w = nnx.Param(layers["q_w"])
        self.q_b = nnx.Param(layers["q_b"])
        self.k_w = nnx.Param(layers["k_w"])
        self.k_b = nnx.Param(layers["k_b"])
        self.v_w = nnx.Param(layers["v_w"])
        self.v_b = nnx.Param(layers["v_b"])
        self.o_w = nnx.Param(layers["o_w"])
        self.o_b = nnx.Param(layers["o_b"])
        self.ls1 = nnx.Param(layers["ls1"])
        self.ls2 = nnx.Param(layers["ls2"])
        self.fc1_w = nnx.Param(layers["fc1_w"])
        self.fc1_b = nnx.Param(layers["fc1_b"])
        self.fc2_w = nnx.Param(layers["fc2_w"])
        self.fc2_b = nnx.Param(layers["fc2_b"])
        self.gate_w = nnx.Param(layers["gate_w"]) if "gate_w" in layers else None
        self.gate_b = nnx.Param(layers["gate_b"]) if "gate_b" in layers else None
        self.num_heads = int(num_heads)
        self.layer_norm_eps = float(layer_norm_eps)
        self.use_gated_mlp = bool(use_gated_mlp)
        self.use_fp16_tc = bool(use_fp16_tc)
        self.remat = bool(remat)

    def as_scan_dict(self) -> Dict[str, jax.Array]:
        scan_dict: Dict[str, jax.Array] = {
            "n1_w": self.n1_w[...], "n1_b": self.n1_b[...],
            "n2_w": self.n2_w[...], "n2_b": self.n2_b[...],
            "q_w": self.q_w[...], "q_b": self.q_b[...],
            "k_w": self.k_w[...], "k_b": self.k_b[...],
            "v_w": self.v_w[...], "v_b": self.v_b[...],
            "o_w": self.o_w[...], "o_b": self.o_b[...],
            "ls1": self.ls1[...], "ls2": self.ls2[...],
            "fc1_w": self.fc1_w[...], "fc1_b": self.fc1_b[...],
            "fc2_w": self.fc2_w[...], "fc2_b": self.fc2_b[...],
        }
        if self.use_gated_mlp and self.gate_w is not None and self.gate_b is not None:
            scan_dict["gate_w"] = self.gate_w[...]
            scan_dict["gate_b"] = self.gate_b[...]
        return scan_dict

    def __call__(
        self,
        x: jax.Array,
        *,
        prefix: int = 0,
        rope_sin: Optional[jax.Array] = None,
        rope_cos: Optional[jax.Array] = None,
    ) -> jax.Array:
        def block_fn(h: jax.Array, lw: Dict[str, jax.Array]):
            return (
                vit_block_forward(
                    h,
                    lw,
                    num_heads=self.num_heads,
                    eps=self.layer_norm_eps,
                    use_gated_mlp=self.use_gated_mlp,
                    use_fp16_tc=self.use_fp16_tc,
                    rope_sin=rope_sin,
                    rope_cos=rope_cos,
                    rope_prefix=prefix,
                ),
                None,
            )

        step_fn = jax.checkpoint(block_fn) if self.remat else block_fn
        x_out, _ = jax.lax.scan(step_fn, x, self.as_scan_dict())
        return x_out

    def scan_capture_two(
        self,
        x: jax.Array,
        layer_idx: Tuple[int, int],
        *,
        prefix: int = 0,
        rope_sin: Optional[jax.Array] = None,
        rope_cos: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Scan all layers while capturing only two intermediate states ``(h_last, h_l0, h_l1)``."""
        scan_dict = self.as_scan_dict()
        depth = int(scan_dict["n1_w"].shape[0])
        idx0 = jnp.int32(layer_idx[0])
        idx1 = jnp.int32(layer_idx[1])

        def block_fn(carry, step_in):
            h, h0_acc, h1_acc = carry
            lw, li = step_in
            h = vit_block_forward(
                h,
                lw,
                num_heads=self.num_heads,
                eps=self.layer_norm_eps,
                use_gated_mlp=self.use_gated_mlp,
                use_fp16_tc=self.use_fp16_tc,
                rope_sin=rope_sin,
                rope_cos=rope_cos,
                rope_prefix=prefix,
            )
            h0_acc = jax.lax.cond(li == idx0, lambda pair: pair[0], lambda pair: pair[1], (h, h0_acc))
            h1_acc = jax.lax.cond(li == idx1, lambda pair: pair[0], lambda pair: pair[1], (h, h1_acc))
            return (h, h0_acc, h1_acc), None

        step_fn = jax.checkpoint(block_fn) if self.remat else block_fn
        z_tokens = jnp.zeros_like(x)
        (h_last, h_l0, h_l1), _ = jax.lax.scan(
            step_fn,
            (x, z_tokens, z_tokens),
            (scan_dict, jnp.arange(depth, dtype=jnp.int32)),
        )
        return h_last, h_l0, h_l1


# ---------------------------------------------------------------------------
# Shared Structural Protocols for Feature Extractors, Matchers & Retrievers
# ---------------------------------------------------------------------------


@runtime_checkable
class LocalFeatureExtractor(Protocol):
    """Structural protocol shared by NNX local feature extractors (SuperPoint, ALIKED)."""

    def extract(self, img: Any, *, orig_size: Optional[Tuple[int, int]] = None, mask: Optional[np.ndarray] = None) -> Any:
        ...

    def extract_batch(
        self,
        imgs: Sequence[Any],
        *,
        orig_sizes: Optional[Sequence[Optional[Tuple[int, int]]]] = None,
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        batch_size: int = 4,
    ) -> List[Any]:
        ...


@runtime_checkable
class PairMatcher(Protocol):
    """Structural protocol shared by NNX sparse/learned feature matchers (LightGlue)."""

    def match(self, feat0: Any, feat1: Any, *, filter_threshold: Optional[float] = None) -> np.ndarray:
        ...

    def match_pairs_gpu(
        self,
        features: Dict[int, Any],
        pairs: Sequence[Tuple[int, int]],
        *,
        min_num_matches: int = 15,
    ) -> Dict[Tuple[int, int], np.ndarray]:
        ...


@runtime_checkable
class GlobalDescriptorExtractor(Protocol):
    """Structural protocol for global image retrieval models (DINO)."""

    def compute_global_descriptors(self, rgb_dict: Dict[int, Any]) -> Dict[int, np.ndarray]:
        ...


__all__ = [
    "DeformConv2d",
    "DepthwiseSeparableBlockStack",
    "GlobalDescriptorExtractor",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "LayerNormF32",
    "LocalFeatureExtractor",
    "ModelBuffer",
    "PairMatcher",
    "TCConv2d",
    "TCConvTranspose2d",
    "TCLinear",
    "ViTBlockStack",
    "apply_rope_split",
    "avg_pool2d_nhwc",
    "bilinear_resize_nhwc",
    "bilinear_zero_indices_and_weights",
    "build_axial_rope_2d",
    "compute_dino_global_descriptor",
    "conv2d_nhwc",
    "conv_transpose_exact_nhwc",
    "deform_conv2d_nchw",
    "deform_conv2d_nhwc",
    "fast_nnx_split",
    "fold_bn_conv",
    "gpu_fp16_tc_available",
    "grid_sample_hwc_zero",
    "grid_sample_nhwc_zero",
    "iohw_to_ihwo_np",
    "is_jax_array",
    "iter_async_device_get",
    "iter_padded_chunks",
    "l2_normalize",
    "layer_norm_f32",
    "linear_oi_to_io_np",
    "max_pool_2x2_nhwc",
    "nnx_apply_jit",
    "nnx_call",
    "normalize_float_unit_range_host",
    "normalize_float_unit_range_jax",
    "normalize_rgb_host",
    "normalize_rgb_jax",
    "oihw_to_hwio",
    "oihw_to_hwio_np",
    "pad_edge_div_nhwc",
    "preprocess_rgb_batch_imagenet_jax",
    "rgb_to_gray_jax",
    "rotate_half_interleaved",
    "rotate_half_split",
    "select_spatial_grid_topk_jax",
    "simple_nms_2d",
    "stage_module_to_device",
    "tc_matmul",
    "vit_block_forward",
    "weight_jax_dtype",
    "weight_np_dtype",
]

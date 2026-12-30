"""Mosaic GPU runtime probe, padding helpers, and sm_75-safe scalar ops."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

try:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import mosaic_gpu as plgpu

    _HAS_MOSAIC_IMPORT = hasattr(plgpu, "kernel")
except Exception:  # pragma: no cover
    pl = None
    plgpu = None
    _HAS_MOSAIC_IMPORT = False


@lru_cache(maxsize=1)
def get_gpu_compute_capability() -> Optional[Tuple[int, int]]:
    """Return NVIDIA CUDA compute capability ``(major, minor)`` or ``None`` on CPU/non-CUDA."""
    try:
        dev = jax.devices()[0]
        if dev.platform != "gpu":
            return None
        cc = getattr(dev, "compute_capability", None)
        if not cc or str(cc).startswith("gfx"):
            return None
        parts = str(cc).split(".")
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1]))
    except Exception:
        return None
    return None


@lru_cache(maxsize=1)
def has_mosaic_gpu() -> bool:
    """Return True if running on an NVIDIA CUDA GPU with Pallas Mosaic GPU enabled."""
    if not _HAS_MOSAIC_IMPORT:
        return False
    try:
        dev = jax.devices()[0]
        if dev.platform != "gpu":
            return False

        def _smoke(x_gmem, o_gmem):
            sl = pl.ds(0, 128)
            o_gmem[sl] = x_gmem[sl]

        # Ensure probe runs concretely even if first triggered inside an outer @jax.jit trace!
        with jax.ensure_compile_time_eval():
            out = jax.jit(
                lambda x: plgpu.kernel(
                    _smoke,
                    out_type=jax.ShapeDtypeStruct((128,), jnp.float32),
                    grid=(1,),
                    grid_names=("x",),
                )(x)
            )(jnp.zeros((128,), dtype=jnp.float32))
            _ = float(out[0])
        return True
    except Exception:
        return False


def get_mosaic_gpu_arch_tier() -> str:
    """Classify the active Mosaic GPU target architecture tier.

    Returns one of:
      - ``"blackwell_tcgen05"``: Datacenter Blackwell / Rubin (``sm_100a``/``sm_103a``/``sm_110``,
        supports TMA + ``plgpu.tcgen05_mma`` + ``plgpu.TMEM``).
      - ``"blackwell_sm120"``: Workstation/Consumer Blackwell such as Colab G4 RTX PRO 6000
        (``sm_120``/``sm_121``, supports TMA + ``plgpu.Barrier`` + ``plgpu.mma`` warp Tensor Cores;
        hardware does not expose ``tcgen05``/``TMEM``).
      - ``"hopper"``: Hopper (``sm_90a`` H100/H200, supports TMA + ``plgpu.wgmma`` + ``plgpu.ACC``).
      - ``"ampere_ada"``: Ampere/Ada (``sm_80``/``sm_86``/``sm_89`` A100/L4, supports ``cp.async``
        + ``plgpu.mma`` warp Tensor Cores).
      - ``"turing"``: Turing (``sm_75`` Tesla T4, register-blocked Mosaic GPU kernels).
      - ``"none"``: CPU or Mosaic GPU unavailable.
    """
    if not has_mosaic_gpu():
        return "none"
    cc = get_gpu_compute_capability()
    if cc is None:
        return "turing"
    major, _minor = cc
    if major in (10, 11):
        return "blackwell_tcgen05"
    if major >= 12:
        return "blackwell_sm120"
    if major == 9:
        return "hopper"
    if major == 8:
        return "ampere_ada"
    return "turing"


def has_tma_mosaic_gpu() -> bool:
    """Return True on Hopper (``sm_90a``) and Blackwell (``sm_100+``/``sm_120``) with TMA support."""
    return (
        get_mosaic_gpu_arch_tier() in ("hopper", "blackwell_tcgen05", "blackwell_sm120")
        and hasattr(plgpu, "copy_gmem_to_smem")
        and hasattr(plgpu, "Barrier")
    )


def has_blackwell_tcgen05() -> bool:
    """Return True on Datacenter Blackwell (``sm_100``/``sm_103``) with ``tcgen05_mma`` & ``TMEM``."""
    return (
        get_mosaic_gpu_arch_tier() == "blackwell_tcgen05"
        and hasattr(plgpu, "tcgen05_mma")
        and hasattr(plgpu, "TMEM")
    )


def has_blackwell_sm120() -> bool:
    """Return True on Workstation Blackwell (``sm_120`` / G4 RTX PRO 6000) with TMA + ``plgpu.mma``."""
    return (
        get_mosaic_gpu_arch_tier() == "blackwell_sm120"
        and hasattr(plgpu, "mma")
        and hasattr(plgpu, "copy_gmem_to_smem")
    )


def has_hopper_wgmma() -> bool:
    """Return True on Hopper (``sm_90a`` H100/H200) with TMA + ``plgpu.wgmma``."""
    return (
        get_mosaic_gpu_arch_tier() == "hopper"
        and hasattr(plgpu, "wgmma")
        and hasattr(plgpu, "ACC")
    )


def has_ampere_mma() -> bool:
    """Return True on Ampere/Ada/Blackwell-SM120 GPUs supporting warp-level ``plgpu.mma``."""
    return (
        get_mosaic_gpu_arch_tier() in ("ampere_ada", "blackwell_sm120")
        and hasattr(plgpu, "mma")
    )


def _pad_last_multiple(arr: jnp.ndarray, mult: int) -> Tuple[jnp.ndarray, int]:
    """Right-pad last axis of ``arr`` to a multiple of ``mult`` with edge replication."""
    W = arr.shape[-1]
    rem = W % mult
    if rem == 0:
        return arr, W
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, mult - rem)]
    return jnp.pad(arr, pad_spec, mode="edge"), W


def _pad_axis_multiple(arr: jnp.ndarray, axis: int, mult: int) -> Tuple[jnp.ndarray, int]:
    """Pad ``axis`` of ``arr`` to a multiple of ``mult`` with edge replication."""
    L = arr.shape[axis]
    rem = L % mult
    if rem == 0:
        return arr, L
    pad_spec = [(0, 0)] * arr.ndim
    pad_spec[axis] = (0, mult - rem)
    return jnp.pad(arr, pad_spec, mode="edge"), L


def _pad_last_zero_multiple(arr: jnp.ndarray, mult: int) -> Tuple[jnp.ndarray, int]:
    """Right-pad last axis of ``arr`` to a multiple of ``mult`` with zeros."""
    L = arr.shape[-1]
    rem = L % mult
    if rem == 0:
        return arr, L
    pad_spec = [(0, 0)] * (arr.ndim - 1) + [(0, mult - rem)]
    return jnp.pad(arr, pad_spec, mode="constant", constant_values=0), L


def _pad_zero_axis0(arr: jnp.ndarray, mult: int) -> Tuple[jnp.ndarray, int]:
    """Zero-pad axis 0 of ``arr`` to a multiple of ``mult``."""
    n = arr.shape[0]
    rem = n % mult
    if rem == 0:
        return arr, n
    pad_spec = [(0, mult - rem)] + [(0, 0)] * (arr.ndim - 1)
    return jnp.pad(arr, pad_spec, mode="constant", constant_values=0), n


def _tier_has_tensorcore_ops(tier: str) -> bool:
    """Return True if the installed ``plgpu`` exposes the Tensor Core primitives for ``tier``."""
    if plgpu is None:
        return False
    if tier == "blackwell_tcgen05":
        return hasattr(plgpu, "tcgen05_mma") and hasattr(plgpu, "TMEM")
    if tier == "blackwell_sm120":
        return hasattr(plgpu, "mma") and hasattr(plgpu, "copy_gmem_to_smem")
    if tier == "hopper":
        return hasattr(plgpu, "wgmma") and hasattr(plgpu, "ACC")
    if tier == "ampere_ada":
        return hasattr(plgpu, "mma")
    return False


def _is_ad_tracing(*arrs) -> bool:
    """Return True if any input is a JAX autodiff JVPTracer (triggers exact XLA fallback)."""
    jvp_cls = getattr(getattr(jax, "interpreters", None), "ad", None)
    jvp_tracer = getattr(jvp_cls, "JVPTracer", None)
    if jvp_tracer is None:
        return False
    return any(isinstance(a, jvp_tracer) for a in arrs if a is not None)


def _sm75_max(a, b):
    """``sm_75``-safe max via ``jnp.where`` (avoids ``sm_80+`` ``max.NaN.f32`` PTX)."""
    return jnp.where(a > b, a, b)


def _sm75_min(a, b):
    """``sm_75``-safe min via ``jnp.where`` (avoids ``sm_80+`` ``min.NaN.f32`` PTX)."""
    return jnp.where(a < b, a, b)


def _sm75_clip(x, lo, hi):
    """``sm_75``-safe clip via nested ``jnp.where`` (avoids ``clamp`` / ``max.NaN`` PTX)."""
    return jnp.where(x < lo, lo, jnp.where(x > hi, hi, x))


def _sm75_floor_i32(x):
    """``sm_75``-safe scalar/vector floor to ``int32`` (no ``floor`` primitive in Mosaic GPU)."""
    t = x.astype(jnp.int32)
    return jnp.where(x < t.astype(jnp.float32), t - jnp.int32(1), t)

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


def _mosaic_probe_sentinel_path():
    import hashlib
    import os
    from pathlib import Path

    cc = get_gpu_compute_capability()
    try:
        dev_kind = str(getattr(jax.devices()[0], "device_kind", ""))
    except Exception:
        dev_kind = ""
    sig = f"mosaic_v1|{jax.__version__}|{cc}|{dev_kind}".encode("utf-8")
    tag = hashlib.sha256(sig).hexdigest()[:16]
    xla_dir = os.environ.get("PALLAX_XLA_CACHE_DIR") or os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not xla_dir:
        try:
            cfg_dir = getattr(jax.config, "jax_compilation_cache_dir", None)
            if cfg_dir:
                xla_dir = str(cfg_dir)
        except Exception:
            xla_dir = None
    base = Path(xla_dir) if xla_dir else (Path.home() / ".cache" / "pallax_xla")
    return base / "probes" / f"mosaic_ok_{tag}.txt"


def _is_mosaic_probe_cache_enabled() -> bool:
    import os

    raw = os.environ.get("PALLAX_EXEC_CACHE")
    if raw is not None and raw.strip().lower() in ("0", "false", "off", "no"):
        return False
    return True


@lru_cache(maxsize=1)
def has_mosaic_gpu() -> bool:
    """Return True if running on an NVIDIA CUDA GPU with Pallas Mosaic GPU enabled."""
    if not _HAS_MOSAIC_IMPORT:
        return False
    try:
        dev = jax.devices()[0]
        if dev.platform != "gpu":
            return False

        if _is_mosaic_probe_cache_enabled():
            sentinel = _mosaic_probe_sentinel_path()
            if sentinel.is_file():
                return True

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
        if _is_mosaic_probe_cache_enabled():
            try:
                sentinel = _mosaic_probe_sentinel_path()
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("ok\n", encoding="utf-8")
            except OSError:
                pass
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


def _resolve_ad_tracer_types() -> Tuple[type, ...]:
    """Collect JAX forward/reverse autodiff tracer classes (``JVPTracer``, ``LinearizeTracer``)."""
    found: list[type] = []
    for mod_path in ("jax.interpreters.ad", "jax._src.interpreters.ad"):
        try:
            mod = __import__(mod_path, fromlist=["JVPTracer", "LinearizeTracer"])
        except Exception:
            continue
        for name in ("JVPTracer", "LinearizeTracer"):
            cls = getattr(mod, name, None)
            if isinstance(cls, type) and cls not in found:
                found.append(cls)
    return tuple(found)


_AD_TRACER_TYPES: Tuple[type, ...] = _resolve_ad_tracer_types()


def _is_ad_tracing(*arrs) -> bool:
    """Return True if any input is a JAX autodiff tracer (triggers exact XLA fallback)."""
    if not _AD_TRACER_TYPES:
        return False
    return any(isinstance(a, _AD_TRACER_TYPES) for a in arrs if a is not None)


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


# ---------------------------------------------------------------------------
# Lane-semantics Mosaic GPU & sm_75-verified inline PTX helpers (splatax-style)
# ---------------------------------------------------------------------------

try:
    from jax.experimental.mosaic import gpu as mgpu
    from jaxlib.mlir import ir as _mlir_ir
    from jaxlib.mlir.dialects import llvm as _mlir_llvm, vector as _mlir_vec

    _HAS_INLINE_MGPU = (
        plgpu is not None
        and hasattr(plgpu, "inline_mgpu")
        and hasattr(plgpu, "RefType")
        and hasattr(plgpu, "CompilerParams")
        and hasattr(plgpu, "LoweringSemantics")
    )
except Exception:  # pragma: no cover
    mgpu = None
    _mlir_ir = None
    _mlir_llvm = None
    _mlir_vec = None
    _HAS_INLINE_MGPU = False

if _HAS_INLINE_MGPU:
    REF_RO = plgpu.RefType(write=False)
    REF_WO = plgpu.RefType(read=False)
    REF_RW = plgpu.RefType()
    LANE_COMPILER_PARAMS = plgpu.CompilerParams(
        reduction_scratch_bytes=0,
        lowering_semantics=plgpu.LoweringSemantics.Lane,
    )
else:  # pragma: no cover
    REF_RO = None
    REF_WO = None
    REF_RW = None
    LANE_COMPILER_PARAMS = None


def has_inline_mgpu() -> bool:
    """Return True if Mosaic GPU ``LoweringSemantics.Lane`` + ``inline_mgpu`` PTX is available."""
    return _HAS_INLINE_MGPU and has_mosaic_gpu()


def inline_mgpu(*, arg_types, return_type=()):
    """``plgpu.inline_mgpu`` wrapper automatically returning ``()`` for void ``Lane`` bodies."""

    def _decorate(fn):
        def _body(ctx, *args):
            res = fn(ctx, *args)
            return () if res is None else res

        return plgpu.inline_mgpu(arg_types=arg_types, return_type=return_type)(_body)

    return _decorate


def extract_splat_scalar(fa):
    """Extract a scalar MLIR ``ir.Value`` from a ``WG_SPLAT`` FragmentedArray or 1-element vector."""
    val = fa.registers.item() if hasattr(fa, "registers") else fa
    if _mlir_ir is not None and isinstance(val.type, _mlir_ir.VectorType):
        return _mlir_vec.extract(val, static_position=[0], dynamic_position=[])
    return val


def ptx_rcp_approx(val):
    """Fast hardware approximate reciprocal ``rcp.approx.ftz.f32`` (``sm_75+`` SFU)."""
    return mgpu.utils.inline_ptx(
        "rcp.approx.ftz.f32 $0, $1;", val, result_types=_mlir_ir.F32Type.get()
    )


def ptx_rcp_nr1(val):
    """Full 24-bit FP32 reciprocal via ``rcp.approx.ftz.f32`` + 1 Newton-Raphson FMA step (``sm_75+``)."""
    return mgpu.utils.inline_ptx(
        "{ .reg .f32 r, e; rcp.approx.ftz.f32 r, $1; neg.f32 e, $1; fma.rn.f32 e, e, r, 0f3f800000; fma.rn.f32 $0, r, e, r; }",
        val,
        result_types=_mlir_ir.F32Type.get(),
    )


def ptx_rsqrt_approx(val):
    """Fast hardware approximate reciprocal square root ``rsqrt.approx.ftz.f32`` (``sm_75+`` SFU)."""
    return mgpu.utils.inline_ptx(
        "rsqrt.approx.ftz.f32 $0, $1;", val, result_types=_mlir_ir.F32Type.get()
    )


def ptx_sqrt_approx(val):
    """Fast hardware approximate square root ``sqrt.approx.f32`` (``sm_75+`` SFU)."""
    return mgpu.utils.inline_ptx(
        "sqrt.approx.f32 $0, $1;", val, result_types=_mlir_ir.F32Type.get()
    )


def ptx_ex2_approx(val):
    """Fast hardware approximate base-2 exponential ``ex2.approx.ftz.f32`` (``sm_75+`` SFU)."""
    return mgpu.utils.inline_ptx(
        "ex2.approx.ftz.f32 $0, $1;", val, result_types=_mlir_ir.F32Type.get()
    )


def ptx_abs_f32(val):
    """Hardware ``abs.f32`` (``sm_75+``)."""
    return mgpu.utils.inline_ptx("abs.f32 $0, $1;", val, result_types=_mlir_ir.F32Type.get())


def ptx_min_f32(a, b):
    """``sm_75``-safe hardware ``min.f32`` (never emits ``sm_80+`` ``min.NaN.f32``)."""
    return mgpu.utils.inline_ptx(
        "min.f32 $0, $1, $2;", a, b, result_types=_mlir_ir.F32Type.get()
    )


def ptx_max_f32(a, b):
    """``sm_75``-safe hardware ``max.f32`` (never emits ``sm_80+`` ``max.NaN.f32``)."""
    return mgpu.utils.inline_ptx(
        "max.f32 $0, $1, $2;", a, b, result_types=_mlir_ir.F32Type.get()
    )


def ptx_fma_f32(a, b, c):
    """Hardware fused multiply-add ``fma.rn.f32`` (``sm_75+``)."""
    return mgpu.utils.inline_ptx(
        "fma.rn.f32 $0, $1, $2, $3;", a, b, c, result_types=_mlir_ir.F32Type.get()
    )


def ptx_ld_global_nc_f16_as_f32(g_ir, off_i64):
    """Read-only texture-cached ``ld.global.nc.u16`` + ``cvt.f32.f16`` load from FP16 GMEM."""
    i16 = _mlir_ir.IntegerType.get_signless(16)
    f32 = _mlir_ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [off_i64],
        [-2147483648],
        i16,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    return _mlir_llvm.inline_asm(
        f32,
        [g_ptr],
        "{ .reg .b16 h; ld.global.nc.u16 h, [$1]; cvt.f32.f16 $0, h; }",
        "=f,l",
        has_side_effects=False,
    )


def ptx_ld_global_nc_f32(g_ir, off_i64):
    """Read-only texture-cached ``ld.global.nc.f32`` load from FP32 GMEM."""
    f32 = _mlir_ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [off_i64],
        [-2147483648],
        f32,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    return _mlir_llvm.inline_asm(
        f32,
        [g_ptr],
        "ld.global.nc.f32 $0, [$1];",
        "=f,l",
        has_side_effects=False,
    )


def ptx_pack_f16x2_u32(a_f16, b_f16):
    """Pack two ``f16`` values into one ``i32`` (``lo=a``, ``hi=b``) for 32-bit bank-conflict-free SMEM."""
    from jaxlib.mlir.dialects import arith as _mlir_arith

    i16 = _mlir_ir.IntegerType.get_signless(16)
    i32 = _mlir_ir.IntegerType.get_signless(32)
    a_b16 = _mlir_arith.bitcast(i16, a_f16)
    b_b16 = _mlir_arith.bitcast(i16, b_f16)
    return _mlir_llvm.inline_asm(
        i32,
        [a_b16, b_b16],
        "mov.b32 $0, {$1, $2};",
        "=r,h,h",
        has_side_effects=False,
    )


def ptx_unpack_lo_f16_as_f32(packed_i32):
    """Unpack low 16 bits of ``i32`` as FP16 and convert to FP32."""
    f32 = _mlir_ir.F32Type.get()
    return _mlir_llvm.inline_asm(
        f32,
        [packed_i32],
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h0; }",
        "=f,r",
        has_side_effects=False,
    )


def ptx_unpack_hi_f16_as_f32(packed_i32):
    """Unpack high 16 bits of ``i32`` as FP16 and convert to FP32."""
    f32 = _mlir_ir.F32Type.get()
    return _mlir_llvm.inline_asm(
        f32,
        [packed_i32],
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h1; }",
        "=f,r",
        has_side_effects=False,
    )


def ptx_ld_global_nc_f16x4_bilinear(g_ir, pix_off_i64, wx, wy):
    """Single 64-bit ``ld.global.nc.v2.u32`` load of packed ``[v00, v01, v10, v11]`` FP16 + fused bilinear FMA.

    Replaces 4 separate 16-bit ``ld.global.nc.u16`` loads and 4 address calculations with a single
    8-byte aligned read-only cache load, cutting L1/TEX LSU instruction traffic 4x on Turing/Ampere.
    """
    i64 = _mlir_ir.IntegerType.get_signless(64)
    f32 = _mlir_ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [pix_off_i64],
        [-2147483648],
        i64,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    return _mlir_llvm.inline_asm(
        f32,
        [g_ptr, wx, wy],
        "{ .reg .u32 p0, p1; .reg .b16 h0, h1, h2, h3; "
        ".reg .f32 v00, v01, v10, v11, d0, d1, top, bot; "
        "ld.global.nc.v2.u32 {p0, p1}, [$1]; "
        "mov.b32 {h0, h1}, p0; mov.b32 {h2, h3}, p1; "
        "cvt.f32.f16 v00, h0; cvt.f32.f16 v01, h1; cvt.f32.f16 v10, h2; cvt.f32.f16 v11, h3; "
        "sub.f32 d0, v01, v00; fma.rn.f32 top, $2, d0, v00; "
        "sub.f32 d1, v11, v10; fma.rn.f32 bot, $2, d1, v10; "
        "sub.f32 d0, bot, top; fma.rn.f32 $0, $3, d0, top; }",
        "=f,l,f,f",
        has_side_effects=False,
    )


def ptx_ld_global_nc_b64_pred(g_ir, pix_off_i64, pred_i1):
    """Predicated 64-bit ``@p ld.global.nc.v2.u32`` returning 0 when ``pred_i1`` is false (decoupled for MLP)."""
    from jaxlib.mlir.dialects import arith as _mlir_arith

    i32 = _mlir_ir.IntegerType.get_signless(32)
    i64 = _mlir_ir.IntegerType.get_signless(64)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [pix_off_i64],
        [-2147483648],
        i64,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    pred_i32 = _mlir_arith.extui(i32, pred_i1)
    return _mlir_llvm.inline_asm(
        i64,
        [g_ptr, pred_i32],
        "{ .reg .pred p; .reg .u32 p0, p1; "
        "mov.u32 p0, 0; mov.u32 p1, 0; "
        "setp.ne.u32 p, $2, 0; "
        "@p ld.global.nc.v2.u32 {p0, p1}, [$1]; "
        "mov.b64 $0, {p0, p1}; }",
        "=l,l,r",
        has_side_effects=False,
    )


def ptx_bilinear_from_b64(quad_i64, wx, wy):
    """Unpack packed ``[v00, v01, v10, v11]`` FP16 quad from ``b64`` and evaluate fused bilinear FMA."""
    f32 = _mlir_ir.F32Type.get()
    return _mlir_llvm.inline_asm(
        f32,
        [quad_i64, wx, wy],
        "{ .reg .u32 p0, p1; .reg .b16 h0, h1, h2, h3; "
        ".reg .f32 v00, v01, v10, v11, d0, d1, top, bot; "
        "mov.b64 {p0, p1}, $1; "
        "mov.b32 {h0, h1}, p0; mov.b32 {h2, h3}, p1; "
        "cvt.f32.f16 v00, h0; cvt.f32.f16 v01, h1; cvt.f32.f16 v10, h2; cvt.f32.f16 v11, h3; "
        "sub.f32 d0, v01, v00; fma.rn.f32 top, $2, d0, v00; "
        "sub.f32 d1, v11, v10; fma.rn.f32 bot, $2, d1, v10; "
        "sub.f32 d0, bot, top; fma.rn.f32 $0, $3, d0, top; }",
        "=f,l,f,f",
        has_side_effects=False,
    )


def ptx_plane_b64_ptr(g_ir, base_off_i64):
    """Hoist 8-byte-aligned source-plane GMEM pointer once per source view (``sm_75+``)."""
    i64 = _mlir_ir.IntegerType.get_signless(64)
    g_base = mgpu.utils.memref_ptr(g_ir)
    return _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [base_off_i64],
        [-2147483648],
        i64,
        _mlir_llvm.GEPNoWrapFlags.none,
    )


def ptx_ld_global_nc_b64_pred_ptr(plane_ptr, pix_off_i32, pred_i1):
    """Predicated 64-bit ``@p ld.global.nc.v2.u32`` from a hoisted source-plane pointer (``sm_75+``)."""
    from jaxlib.mlir.dialects import arith as _mlir_arith

    i32 = _mlir_ir.IntegerType.get_signless(32)
    i64 = _mlir_ir.IntegerType.get_signless(64)
    g_ptr = _mlir_llvm.getelementptr(
        plane_ptr.type,
        plane_ptr,
        [_mlir_arith.extsi(i64, pix_off_i32)],
        [-2147483648],
        i64,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    pred_i32 = _mlir_arith.extui(i32, pred_i1)
    return _mlir_llvm.inline_asm(
        i64,
        [g_ptr, pred_i32],
        "{ .reg .pred p; .reg .u32 p0, p1; "
        "mov.u32 p0, 0; mov.u32 p1, 0; "
        "setp.ne.u32 p, $2, 0; "
        "@p ld.global.nc.v2.u32 {p0, p1}, [$1]; "
        "mov.b64 $0, {p0, p1}; }",
        "=l,l,r",
        has_side_effects=False,
    )


def ptx_unpack_f16x2_as_f32(packed_i32):
    """Fused unpack of both FP16 halves of ``packed_i32`` into ``(lo_f32, hi_f32)`` (``sm_75+``)."""
    f32 = _mlir_ir.F32Type.get()
    res_ty = _mlir_llvm.StructType.get_literal([f32, f32])
    pair = _mlir_llvm.inline_asm(
        res_ty,
        [packed_i32],
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $2; cvt.f32.f16 $0, h0; cvt.f32.f16 $1, h1; }",
        "=f,=f,r",
        has_side_effects=False,
    )
    return (
        _mlir_llvm.extractvalue(f32, pair, [0]),
        _mlir_llvm.extractvalue(f32, pair, [1]),
    )


def ptx_shfl_bfly_f32(val_f32, offset_i32):
    """Warp butterfly shuffle ``shfl.sync.bfly.b32`` on FP32 (``sm_75+``)."""
    f32 = _mlir_ir.F32Type.get()
    return _mlir_llvm.inline_asm(
        f32,
        [val_f32, offset_i32],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=f,f,r",
        has_side_effects=False,
    )


def ptx_shfl_bfly_i32(val_i32, offset_i32):
    """Warp butterfly shuffle ``shfl.sync.bfly.b32`` on Int32 (``sm_75+``)."""
    i32 = _mlir_ir.IntegerType.get_signless(32)
    return _mlir_llvm.inline_asm(
        i32,
        [val_i32, offset_i32],
        "shfl.sync.bfly.b32 $0, $1, $2, 0x1f, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
    )


def ptx_syncthreads():
    """CTA barrier ``bar.sync 0;`` (``sm_75+``)."""
    from jaxlib.mlir.dialects import gpu as _mlir_gpu

    _mlir_gpu.barrier()


def ptx_syncwarp():
    """Full-mask warp barrier ``bar.warp.sync 0xffffffff;`` with memory fence (``sm_75+``)."""
    from jaxlib.mlir.dialects import arith as _mlir_arith, nvvm as _mlir_nvvm

    i32 = _mlir_ir.IntegerType.get_signless(32)
    _mlir_nvvm.bar_warp_sync(_mlir_arith.constant(i32, -1))


def ptx_red_shared_add_f32(smem_ir, elem_off_i32, val_f32):
    """Atomic FP32 shared-memory reduction ``red.shared.add.f32`` (``sm_75+``)."""
    f32 = _mlir_ir.F32Type.get()
    s_base = mgpu.utils.memref_ptr(smem_ir)
    s_ptr = _mlir_llvm.getelementptr(
        s_base.type,
        s_base,
        [elem_off_i32],
        [-2147483648],
        f32,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    _mlir_llvm.inline_asm(
        None,
        [s_ptr, val_f32],
        "red.shared.add.f32 [$0], $1;",
        "l,f,~{memory}",
        has_side_effects=True,
    )


def ptx_clip_f32(val_f32, lo_f32, hi_f32):
    """``sm_75``-safe hardware clip ``max.f32(lo, min.f32(hi, val))``."""
    return ptx_max_f32(lo_f32, ptx_min_f32(hi_f32, val_f32))


def ptx_warp_reduce_sum_f32(val_f32):
    """Full-warp 5-step butterfly FP32 sum reduction via ``shfl.sync.bfly.b32`` (``sm_75+``)."""
    from jaxlib.mlir.dialects import arith as _mlir_arith

    i32 = _mlir_ir.IntegerType.get_signless(32)
    acc = val_f32
    for off in (16, 8, 4, 2, 1):
        acc = _mlir_arith.addf(acc, ptx_shfl_bfly_f32(acc, _mlir_arith.constant(i32, off)))
    return acc


def ptx_ld_global_nc_v2_f32(g_ir, off_f32_i64):
    """64-bit aligned read-only ``ld.global.nc.v2.f32`` returning ``(v0, v1)`` (``sm_75+``)."""
    f32 = _mlir_ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [off_f32_i64],
        [-2147483648],
        f32,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    res_ty = _mlir_llvm.StructType.get_literal([f32, f32])
    pair = _mlir_llvm.inline_asm(
        res_ty,
        [g_ptr],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
    )
    return (
        _mlir_llvm.extractvalue(f32, pair, [0]),
        _mlir_llvm.extractvalue(f32, pair, [1]),
    )


def ptx_ld_global_nc_v4_f32(g_ir, off_f32_i64):
    """128-bit aligned read-only ``ld.global.nc.v4.f32`` returning ``(v0, v1, v2, v3)`` (``sm_75+``)."""
    f32 = _mlir_ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = _mlir_llvm.getelementptr(
        g_base.type,
        g_base,
        [off_f32_i64],
        [-2147483648],
        f32,
        _mlir_llvm.GEPNoWrapFlags.none,
    )
    res_ty = _mlir_llvm.StructType.get_literal([f32, f32, f32, f32])
    quad = _mlir_llvm.inline_asm(
        res_ty,
        [g_ptr],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
    )
    return (
        _mlir_llvm.extractvalue(f32, quad, [0]),
        _mlir_llvm.extractvalue(f32, quad, [1]),
        _mlir_llvm.extractvalue(f32, quad, [2]),
        _mlir_llvm.extractvalue(f32, quad, [3]),
    )


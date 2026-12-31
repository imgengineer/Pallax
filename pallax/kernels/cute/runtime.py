"""NVIDIA CuTe DSL (``cutlass.cute`` + ``cutlass.jax``) runtime probe, batching, and PTX helpers.

Targets NVIDIA Ampere (``sm_80``/``sm_86``), Ada (``sm_89``), Hopper (``sm_90a``),
and Blackwell (``sm_100a``/``sm_120``) GPUs via ``nvidia-cutlass-dsl`` and JAX's
FFI-backed ``cutlass.jax.cutlass_call`` bridge. Cleanly falls back to exact XLA
implementations on CPU, Turing (``sm_75``), autodiff traces, or environments where
``nvidia-cutlass-dsl`` is not installed.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Tuple

import jax
import jax.numpy as jnp

from pallax.kernels.mosaic.runtime import _is_ad_tracing, get_gpu_compute_capability

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.jax as cjax
    import cutlass.memory as cmem

    _HAS_CUTE_IMPORT = bool(cjax.is_available())
except Exception:  # pragma: no cover
    cuda = None
    cutlass = None
    cute = None
    cjax = None
    cmem = None
    _HAS_CUTE_IMPORT = False


def get_cute_dsl_version() -> Optional[str]:
    """Return the installed ``nvidia-cutlass-dsl`` version string, or ``None``."""
    if not _HAS_CUTE_IMPORT or cutlass is None:
        return None
    return str(getattr(cutlass, "__version__", "unknown"))


def batch_shape_from_tensor(tensor, base_ndim: int) -> Tuple[int, ...]:
    """Extract leading ``jax.vmap`` batch dimensions from a CuTe tensor."""
    n_batch = len(tensor.shape) - base_ndim
    if n_batch <= 0:
        return ()
    return tuple(int(s) for s in tensor.shape[:n_batch])


def batch_size_from_shape(batch_shape: Tuple[int, ...]) -> int:
    """Return the total product of leading batch dimensions (1 if unbatched)."""
    prod = 1
    for s in batch_shape:
        prod *= int(s)
    return prod


if _HAS_CUTE_IMPORT:

    @cute.kernel
    def _cute_smoke_kernel(g_in: cute.Tensor, g_out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        if tidx < g_out.shape[0]:
            g_out[tidx] = g_in[tidx]

    @cute.jit
    def _cute_smoke_launch(stream: cuda.CUstream, g_in: cute.Tensor, g_out: cute.Tensor):
        _cute_smoke_kernel(g_in, g_out).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def slice_batch_view(
        t: cute.Tensor,
        batch_idx: cutlass.Int32,
        base_ndim: cutlass.Constexpr[int],
        batch_shape: cutlass.Constexpr[tuple],
    ):
        """Return a ``base_ndim``-D view of ``t`` for flat batch index ``batch_idx``.

        Supports unbatched inputs (``len(batch_shape) == 0``) as well as 1D, 2D, and
        3D nested ``jax.vmap`` with ``vmap_method="expand_dims"``, automatically
        clamping broadcast (size-1) batch axes to index 0 at compile time.
        """
        n_batch = len(batch_shape)
        if cutlass.const_expr(n_batch == 0):
            return t
        elif cutlass.const_expr(n_batch == 1):
            b0 = cutlass.Int32(0) if cutlass.const_expr(t.shape[0] == 1) else batch_idx
            return t[(b0,) + (None,) * base_ndim]
        elif cutlass.const_expr(n_batch == 2):
            s1 = batch_shape[1]
            b0 = batch_idx // s1
            b1 = batch_idx - b0 * s1
            c0 = cutlass.Int32(0) if cutlass.const_expr(t.shape[0] == 1) else b0
            c1 = cutlass.Int32(0) if cutlass.const_expr(t.shape[1] == 1) else b1
            return t[(c0, c1) + (None,) * base_ndim]
        elif cutlass.const_expr(n_batch == 3):
            s1 = batch_shape[1]
            s2 = batch_shape[2]
            b2 = batch_idx % s2
            rem = batch_idx // s2
            b1 = rem % s1
            b0 = rem // s1
            c0 = cutlass.Int32(0) if cutlass.const_expr(t.shape[0] == 1) else b0
            c1 = cutlass.Int32(0) if cutlass.const_expr(t.shape[1] == 1) else b1
            c2 = cutlass.Int32(0) if cutlass.const_expr(t.shape[2] == 1) else b2
            return t[(c0, c1, c2) + (None,) * base_ndim]
        else:
            raise ValueError(f"CuTe DSL batch nesting depth {n_batch} > 3 is not supported")

    @cute.jit
    def ptx_rcp_approx(val: cutlass.Float32) -> cutlass.Float32:
        """Fast SFU reciprocal ``rcp.approx.ftz.f32``."""
        return cute.arch.inline_ptx(
            "rcp.approx.ftz.f32 $0, $1;",
            write_only_types=[cutlass.Float32],
            read_only_args=[val],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_rcp_nr1(val: cutlass.Float32) -> cutlass.Float32:
        """Full 24-bit FP32 reciprocal via ``rcp.approx.ftz.f32`` + 1 Newton-Raphson FMA."""
        return cute.arch.inline_ptx(
            "{ .reg .f32 r, e; rcp.approx.ftz.f32 r, $1; neg.f32 e, $1; "
            "fma.rn.f32 e, e, r, 0f3f800000; fma.rn.f32 $0, r, e, r; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[val],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_rsqrt_approx(val: cutlass.Float32) -> cutlass.Float32:
        """Fast SFU reciprocal square root ``rsqrt.approx.ftz.f32``."""
        return cute.arch.inline_ptx(
            "rsqrt.approx.ftz.f32 $0, $1;",
            write_only_types=[cutlass.Float32],
            read_only_args=[val],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_sqrt_approx(val: cutlass.Float32) -> cutlass.Float32:
        """Fast SFU square root ``sqrt.approx.f32``."""
        return cute.arch.inline_ptx(
            "sqrt.approx.f32 $0, $1;",
            write_only_types=[cutlass.Float32],
            read_only_args=[val],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ex2_approx(val: cutlass.Float32) -> cutlass.Float32:
        """Fast SFU base-2 exponential ``ex2.approx.ftz.f32``."""
        return cute.arch.inline_ptx(
            "ex2.approx.ftz.f32 $0, $1;",
            write_only_types=[cutlass.Float32],
            read_only_args=[val],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_fma_f32(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32) -> cutlass.Float32:
        """Hardware fused multiply-add ``fma.rn.f32``."""
        return cute.arch.inline_ptx(
            "fma.rn.f32 $0, $1, $2, $3;",
            write_only_types=[cutlass.Float32],
            read_only_args=[a, b, c],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_pack_f16x2_u32(a_u16: cutlass.Uint16, b_u16: cutlass.Uint16) -> cutlass.Uint32:
        """Pack two bitcast-``uint16`` FP16 values into one 32-bit word (``lo=a``, ``hi=b``)."""
        return cute.arch.inline_ptx(
            "mov.b32 $0, {$1, $2};",
            write_only_types=[cutlass.Uint32],
            read_only_args=[a_u16, b_u16],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_unpack_lo_f16_as_f32(packed: cutlass.Uint32) -> cutlass.Float32:
        """Unpack low 16 bits of ``packed`` as FP16 and convert to FP32."""
        return cute.arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h0; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[packed],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_unpack_hi_f16_as_f32(packed: cutlass.Uint32) -> cutlass.Float32:
        """Unpack high 16 bits of ``packed`` as FP16 and convert to FP32."""
        return cute.arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h1; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[packed],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_unpack_f16x2_as_f32(packed: cutlass.Uint32):
        """Fused unpack of both FP16 halves of ``packed`` into ``(lo_f32, hi_f32)``."""
        return cute.arch.inline_ptx(
            "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $2; cvt.f32.f16 $0, h0; cvt.f32.f16 $1, h1; }",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[packed],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_f16_as_f32(base_addr: cutlass.Int64, elem_off: cutlass.Int64) -> cutlass.Float32:
        """Read-only texture-cached ``ld.global.nc.u16`` + ``cvt.f32.f16``."""
        addr = base_addr + elem_off * cutlass.Int64(2)
        return cute.arch.inline_ptx(
            "{ .reg .b16 h; ld.global.nc.u16 h, [$1]; cvt.f32.f16 $0, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[addr],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_f32(base_addr: cutlass.Int64, elem_off: cutlass.Int64) -> cutlass.Float32:
        """Read-only texture-cached ``ld.global.nc.f32``."""
        addr = base_addr + elem_off * cutlass.Int64(4)
        return cute.arch.inline_ptx(
            "ld.global.nc.f32 $0, [$1];",
            write_only_types=[cutlass.Float32],
            read_only_args=[addr],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_v4_u32(base_addr: cutlass.Int64, u32_off: cutlass.Int64):
        """128-bit coalesced read-only ``ld.global.nc.v4.u32`` returning ``(w0, w1, w2, w3)``."""
        addr = base_addr + u32_off * cutlass.Int64(4)
        return cute.arch.inline_ptx(
            "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
            write_only_types=[cutlass.Uint32, cutlass.Uint32, cutlass.Uint32, cutlass.Uint32],
            read_only_args=[addr],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_mma_m16n8k16_f16_f32(
        a0: cutlass.Uint32,
        a1: cutlass.Uint32,
        a2: cutlass.Uint32,
        a3: cutlass.Uint32,
        b0: cutlass.Uint32,
        b1: cutlass.Uint32,
        c0: cutlass.Float32,
        c1: cutlass.Float32,
        c2: cutlass.Float32,
        c3: cutlass.Float32,
    ):
        """Ampere+ Tensor Core ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``."""
        return cute.arch.inline_ptx(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_f16x4_bilinear(
        base_addr: cutlass.Int64,
        quad_off: cutlass.Int64,
        wx: cutlass.Float32,
        wy: cutlass.Float32,
    ) -> cutlass.Float32:
        """Single 64-bit ``ld.global.nc.v2.u32`` of packed ``[v00, v01, v10, v11]`` FP16 + bilinear FMA."""
        addr = base_addr + quad_off * cutlass.Int64(8)
        return cute.arch.inline_ptx(
            "{ .reg .u32 p0, p1; .reg .b16 h0, h1, h2, h3; "
            ".reg .f32 v00, v01, v10, v11, d0, d1, top, bot; "
            "ld.global.nc.v2.u32 {p0, p1}, [$1]; "
            "mov.b32 {h0, h1}, p0; mov.b32 {h2, h3}, p1; "
            "cvt.f32.f16 v00, h0; cvt.f32.f16 v01, h1; cvt.f32.f16 v10, h2; cvt.f32.f16 v11, h3; "
            "sub.f32 d0, v01, v00; fma.rn.f32 top, $2, d0, v00; "
            "sub.f32 d1, v11, v10; fma.rn.f32 bot, $2, d1, v10; "
            "sub.f32 d0, bot, top; fma.rn.f32 $0, $3, d0, top; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[addr, wx, wy],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_u32x2_pred(
        base_addr: cutlass.Int64,
        quad_off: cutlass.Int64,
        pred: cutlass.Int32,
    ):
        """Predicated 64-bit ``@p ld.global.nc.v2.u32`` returning ``(p0, p1)`` (0 when ``pred == 0``)."""
        addr = base_addr + quad_off * cutlass.Int64(8)
        return cute.arch.inline_ptx(
            "{ .reg .pred p; "
            "mov.u32 $0, 0; mov.u32 $1, 0; "
            "setp.ne.u32 p, $3, 0; "
            "@p ld.global.nc.v2.u32 {$0, $1}, [$2]; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[addr, pred],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_u32x2_pred_plane(
        plane_addr: cutlass.Int64,
        pix_off_i32: cutlass.Int32,
        pred: cutlass.Int32,
    ):
        """Predicated 64-bit ``@p ld.global.nc.v2.u32`` from a hoisted source-plane byte pointer."""
        addr = plane_addr + cutlass.Int64(pix_off_i32) * cutlass.Int64(8)
        return cute.arch.inline_ptx(
            "{ .reg .pred p; "
            "mov.u32 $0, 0; mov.u32 $1, 0; "
            "setp.ne.u32 p, $3, 0; "
            "@p ld.global.nc.v2.u32 {$0, $1}, [$2]; }",
            write_only_types=[cutlass.Uint32, cutlass.Uint32],
            read_only_args=[addr, pred],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_bilinear_from_u32x2(
        p0: cutlass.Uint32,
        p1: cutlass.Uint32,
        wx: cutlass.Float32,
        wy: cutlass.Float32,
    ) -> cutlass.Float32:
        """Unpack packed ``[v00, v01, v10, v11]`` FP16 quad from ``(p0, p1)`` and evaluate bilinear FMA."""
        return cute.arch.inline_ptx(
            "{ .reg .b16 h0, h1, h2, h3; "
            ".reg .f32 v00, v01, v10, v11, d0, d1, top, bot; "
            "mov.b32 {h0, h1}, $1; mov.b32 {h2, h3}, $2; "
            "cvt.f32.f16 v00, h0; cvt.f32.f16 v01, h1; cvt.f32.f16 v10, h2; cvt.f32.f16 v11, h3; "
            "sub.f32 d0, v01, v00; fma.rn.f32 top, $3, d0, v00; "
            "sub.f32 d1, v11, v10; fma.rn.f32 bot, $3, d1, v10; "
            "sub.f32 d0, bot, top; fma.rn.f32 $0, $4, d0, top; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[p0, p1, wx, wy],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_red_shared_add_f32(
        smem_base_i32: cutlass.Int32,
        elem_idx: cutlass.Int32,
        val: cutlass.Float32,
    ):
        """Atomic FP32 shared-memory reduction ``red.shared.add.f32``."""
        addr = smem_base_i32 + elem_idx * cutlass.Int32(4)
        cute.arch.inline_ptx(
            "red.shared.add.f32 [$0], $1;",
            write_only_types=[],
            read_only_args=[addr, val],
            has_side_effects=True,
        )

    @cute.jit
    def ptx_ld_global_nc_v2_f32(base_addr: cutlass.Int64, elem_off: cutlass.Int64):
        """64-bit aligned read-only ``ld.global.nc.v2.f32`` returning ``(v0, v1)``."""
        addr = base_addr + elem_off * cutlass.Int64(4)
        return cute.arch.inline_ptx(
            "ld.global.nc.v2.f32 {$0, $1}, [$2];",
            write_only_types=[cutlass.Float32, cutlass.Float32],
            read_only_args=[addr],
            has_side_effects=False,
        )

    @cute.jit
    def ptx_ld_global_nc_v4_f32(base_addr: cutlass.Int64, elem_off: cutlass.Int64):
        """128-bit aligned read-only ``ld.global.nc.v4.f32`` returning ``(v0, v1, v2, v3)``."""
        addr = base_addr + elem_off * cutlass.Int64(4)
        return cute.arch.inline_ptx(
            "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
            write_only_types=[cutlass.Float32, cutlass.Float32, cutlass.Float32, cutlass.Float32],
            read_only_args=[addr],
            has_side_effects=False,
        )


_CUTE_ELF_MAGIC = b"PLXCUTE1"
_CUTE_CACHE_LOCK = None
_CUTE_FFI_REGISTERED = False
_CUTE_DISK_HOOK_INSTALLED = False
_CUTE_CACHE_STATS = {
    "disk_hits": 0,
    "disk_misses": 0,
    "disk_writes": 0,
    "disk_errors": 0,
}


def _get_cute_cache_dir():
    import os
    from pathlib import Path

    explicit = os.environ.get("PALLAX_CUTE_CACHE_DIR")
    if explicit:
        return Path(explicit)
    xla_dir = os.environ.get("PALLAX_XLA_CACHE_DIR") or os.environ.get("JAX_COMPILATION_CACHE_DIR")
    base = Path(xla_dir) if xla_dir else (Path.home() / ".cache" / "pallax_xla")
    return base / "cute_elf_v1"


def _is_cute_disk_cache_enabled() -> bool:
    import os

    raw = os.environ.get("PALLAX_CUTE_CACHE")
    if raw is not None and raw.strip().lower() in ("0", "false", "off", "no"):
        return False
    return True


def _cute_source_fingerprint() -> str:
    import hashlib
    from pathlib import Path

    cute_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(cute_dir.glob("*.py")):
        try:
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:24]


_CUTE_SRC_FP: Optional[str] = None


def _get_cute_src_fp() -> str:
    global _CUTE_SRC_FP
    if _CUTE_SRC_FP is None:
        _CUTE_SRC_FP = _cute_source_fingerprint()
    return _CUTE_SRC_FP


def ensure_cute_ffi_registered() -> bool:
    """Register the ``cutlass.jax`` FFI handler once without compiling any smoke kernel."""
    global _CUTE_FFI_REGISTERED
    if _CUTE_FFI_REGISTERED:
        return True
    if not _HAS_CUTE_IMPORT or cjax is None:
        return False
    try:
        if not cjax.is_ffi_registered():
            cjax.register_ffi()
        _CUTE_FFI_REGISTERED = True
        return True
    except Exception:
        return False


def _install_cute_elf_disk_cache() -> None:
    """Wrap ``cutlass.jax.compile.get_or_compile_kernel`` with a persistent disk ELF cache."""
    global _CUTE_DISK_HOOK_INSTALLED
    if _CUTE_DISK_HOOK_INSTALLED or not _HAS_CUTE_IMPORT or cjax is None:
        return
    try:
        import hashlib
        import os
        import pickle
        import threading
        import cutlass.jax.compile as cjc

        call_mod = __import__(cjax.cutlass_call.__module__, fromlist=["*"])
        orig_fn = cjc.get_or_compile_kernel
        lock = threading.Lock()

        def _spec_digest(spec, compile_key) -> str:
            cc = get_gpu_compute_capability()
            try:
                dev_kind = str(getattr(jax.devices()[0], "device_kind", ""))
            except Exception:
                dev_kind = ""
            env_flags = tuple(
                (k, os.environ.get(k, ""))
                for k in (
                    "CUTE_DSL_ARCH",
                    "CUTE_DSL_COMPILER_OPT",
                    "CUTE_DSL_DEBUG",
                    "CUTE_DSL_LINEINFO",
                    "CUTE_DSL_ENABLE_ASSERTIONS",
                    "CUTE_DSL_ENABLE_TVM_FFI",
                    "CUTE_DSL_COMPILER_BACKEND",
                )
            )
            in_sig = tuple(
                (a.idx, tuple(int(d) for d in a.shape), str(a.dtype), repr(a.spec), a.memory_space)
                for a in spec.in_args
            )
            out_sig = tuple(
                (a.idx, tuple(int(d) for d in a.shape), str(a.dtype), repr(a.spec), a.memory_space)
                for a in spec.out_args
            )
            payload = repr(
                (
                    "plx_cute_elf_v1",
                    get_cute_dsl_version(),
                    cc,
                    dev_kind,
                    compile_key,
                    in_sig,
                    out_sig,
                    spec.input_output_aliases,
                    spec.compile_options,
                    spec.use_static_tensors,
                    spec.kwargs,
                    spec.ffi_call_target,
                    spec.ffi_abi_version,
                    spec.has_side_effect,
                    env_flags,
                )
            ).encode("utf-8", errors="surrogatepass")
            return hashlib.sha256(payload).hexdigest()

        def _cached_get_or_compile_kernel(fn, spec, *, compile_key=None):
            if compile_key is None or not _is_cute_disk_cache_enabled():
                return orig_fn(fn, spec, compile_key=compile_key)

            env_str = str(sorted(os.environ.items()))
            mem_key = cjc.CompileCacheKey(compile_key=compile_key, spec=spec, environment=env_str)
            cached = cjc._CUTLASS_COMPILE_CACHE.get(mem_key)
            if cached is not None:
                return cached

            digest = _spec_digest(spec, compile_key)
            path = _get_cute_cache_dir() / digest[:2] / f"{digest}.cutecache"
            if path.is_file():
                try:
                    blob = path.read_bytes()
                    if len(blob) < len(_CUTE_ELF_MAGIC) + 32 or not blob.startswith(_CUTE_ELF_MAGIC):
                        raise ValueError("Invalid CuTe ELF cache header")
                    expected = blob[len(_CUTE_ELF_MAGIC) : len(_CUTE_ELF_MAGIC) + 32]
                    body = blob[len(_CUTE_ELF_MAGIC) + 32 :]
                    if hashlib.sha256(body).digest() != expected:
                        raise ValueError("Corrupt CuTe ELF cache checksum")
                    mod_bytes, fp_bytes, ws_reqs = pickle.loads(body)
                    if hashlib.sha256(mod_bytes).digest() != fp_bytes:
                        raise ValueError("Corrupt CuTe ELF module digest")
                    res = cjc.CompileResult(
                        module=mod_bytes,
                        fingerprint=fp_bytes,
                        spec=spec,
                        workspace_requirements=ws_reqs,
                    )
                    with cjc._compile_lock:
                        cjc._CUTLASS_COMPILE_CACHE[mem_key] = res
                    with lock:
                        _CUTE_CACHE_STATS["disk_hits"] += 1
                    return res
                except Exception:
                    with lock:
                        _CUTE_CACHE_STATS["disk_errors"] += 1
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass

            with lock:
                _CUTE_CACHE_STATS["disk_misses"] += 1
            res = orig_fn(fn, spec, compile_key=compile_key)
            try:
                body = pickle.dumps(
                    (res.module, res.fingerprint, res.workspace_requirements),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                chk = hashlib.sha256(body).digest()
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
                tmp.write_bytes(_CUTE_ELF_MAGIC + chk + body)
                os.replace(tmp, path)
                with lock:
                    _CUTE_CACHE_STATS["disk_writes"] += 1
            except Exception:
                with lock:
                    _CUTE_CACHE_STATS["disk_errors"] += 1
            return res

        cjc.get_or_compile_kernel = _cached_get_or_compile_kernel
        if hasattr(call_mod, "get_or_compile_kernel"):
            call_mod.get_or_compile_kernel = _cached_get_or_compile_kernel
        _CUTE_DISK_HOOK_INSTALLED = True
    except Exception:
        pass


def get_cute_elf_cache_stats() -> dict[str, int]:
    """Return telemetry counters for the persistent CuTe DSL ELF object disk cache."""
    return dict(_CUTE_CACHE_STATS)


def _cute_probe_sentinel_path():
    import hashlib

    cc = get_gpu_compute_capability()
    try:
        dev_kind = str(getattr(jax.devices()[0], "device_kind", ""))
    except Exception:
        dev_kind = ""
    sig = f"{get_cute_dsl_version()}|{jax.__version__}|{cc}|{dev_kind}".encode("utf-8")
    tag = hashlib.sha256(sig).hexdigest()[:16]
    return _get_cute_cache_dir() / f"probe_ok_{tag}.txt"


@lru_cache(maxsize=1)
def has_cute_dsl() -> bool:
    """Return True if running on an ``sm_80+`` NVIDIA CUDA GPU with CuTe DSL + ``cutlass.jax`` working."""
    if not _HAS_CUTE_IMPORT or cjax is None:
        return False
    cc = get_gpu_compute_capability()
    if cc is None or cc < (8, 0):
        return False
    _install_cute_elf_disk_cache()
    if _is_cute_disk_cache_enabled():
        sentinel = _cute_probe_sentinel_path()
        if sentinel.is_file() and ensure_cute_ffi_registered():
            return True
    try:
        with jax.ensure_compile_time_eval():
            out = jax.jit(
                cjax.cutlass_call(
                    _cute_smoke_launch,
                    output_shape_dtype=jax.ShapeDtypeStruct((32,), jnp.float32),
                    use_static_tensors=True,
                    allow_cuda_graph=True,
                    compile_key=("pallax_cute_smoke_v1", _get_cute_src_fp()),
                )
            )(jnp.zeros((32,), dtype=jnp.float32))
            _ = float(out[0])
        if _is_cute_disk_cache_enabled():
            try:
                sentinel = _cute_probe_sentinel_path()
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text("ok\n", encoding="utf-8")
            except OSError:
                pass
        return True
    except Exception:
        return False


def cute_call(
    launch_fn,
    *,
    output_shape_dtype,
    vmap_method: str = "expand_dims",
    allow_cuda_graph: bool = True,
    use_static_tensors: bool = True,
    compile_key=None,
    **static_kwargs,
):
    """Thin wrapper around ``cutlass.jax.cutlass_call`` with persistent disk ELF caching."""
    import inspect

    _install_cute_elf_disk_cache()
    if compile_key is None:
        raw_fn = inspect.unwrap(launch_fn)
        if getattr(raw_fn, "__closure__", None) is None:
            mod = getattr(raw_fn, "__module__", "") or ""
            qual = getattr(raw_fn, "__qualname__", getattr(raw_fn, "__name__", "")) or ""
            if "<locals>" not in qual and mod.startswith("pallax."):
                compile_key = ("pallax_cute_v1", mod, qual, _get_cute_src_fp())
    return cjax.cutlass_call(
        launch_fn,
        output_shape_dtype=output_shape_dtype,
        vmap_method=vmap_method,
        allow_cuda_graph=allow_cuda_graph,
        use_static_tensors=use_static_tensors,
        compile_key=compile_key,
        **static_kwargs,
    )


__all__ = [
    "_HAS_CUTE_IMPORT",
    "_is_ad_tracing",
    "batch_shape_from_tensor",
    "batch_size_from_shape",
    "cjax",
    "cmem",
    "cuda",
    "cute",
    "cute_call",
    "cutlass",
    "ensure_cute_ffi_registered",
    "get_cute_dsl_version",
    "get_cute_elf_cache_stats",
    "has_cute_dsl",
]

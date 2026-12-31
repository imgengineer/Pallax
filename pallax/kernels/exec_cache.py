"""Persistent cross-process compiled-executable disk cache for ``@pallax_jit``.

JAX's built-in ``jax_compilation_cache_dir`` keys entries on StableHLO MLIR, which means every
fresh Python process still has to trace Python -> Jaxpr (~8 s across a full SfM+MVS pipeline)
and lower Jaxpr -> StableHLO MLIR + Mosaic/CuTe GPU custom calls (~4-13 s) *before* hitting the
XLA cache.

This module uses :mod:`jax.experimental.serialize_executable` to cache compiled executables
(including embedded Pallas Mosaic GPU kernels and NVIDIA CuTe DSL FFI ELF cubins) directly by
their input abstract shapes/dtypes, static arguments, backend, device, and source fingerprint.
On a warm-disk hit in a new process, Python tracing, MLIR lowering, and CuTe/Mosaic lowering are
all bypassed completely (~2-6 ms load per stage).

Controls:
  - ``PALLAX_EXEC_CACHE=0|false|off|no`` disables the executable disk cache.
  - ``PALLAX_EXEC_CACHE=1|true|on|yes`` forces it on (including on CPU for testing).
  - ``PALLAX_EXEC_CACHE_DIR`` overrides the storage directory
    (default: ``<PALLAX_XLA_CACHE_DIR>/exec_v1`` or ``~/.cache/pallax_xla/exec_v1``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import pickle
import threading
from typing import Any, Optional, Tuple

import jax

_MAGIC = b"PLXEXEC1"
_LOCK = threading.Lock()
_STATS = {
    "mem_hits": 0,
    "disk_hits": 0,
    "disk_misses": 0,
    "disk_writes": 0,
    "disk_errors": 0,
}

_SOURCE_FP_CACHE: Optional[str] = None
_DEVICE_SIG_CACHE: Optional[Tuple[Any, ...]] = None


def _env_flag(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    low = raw.strip().lower()
    if low in ("0", "false", "off", "no"):
        return False
    if low in ("1", "true", "on", "yes"):
        return True
    return None


def is_exec_cache_enabled() -> bool:
    """Return True if the persistent compiled-executable disk cache is enabled."""
    if getattr(jax.config, "jax_disable_jit", False):
        return False
    override = _env_flag("PALLAX_EXEC_CACHE")
    if override is not None:
        return override
    try:
        return jax.devices()[0].platform == "gpu"
    except Exception:
        return False


def get_exec_cache_dir() -> Path:
    """Resolve the persistent executable disk cache directory."""
    explicit = os.environ.get("PALLAX_EXEC_CACHE_DIR")
    if explicit:
        return Path(explicit)
    xla_dir = os.environ.get("PALLAX_XLA_CACHE_DIR") or os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if not xla_dir:
        try:
            cfg_dir = getattr(jax.config, "jax_compilation_cache_dir", None)
            if cfg_dir:
                xla_dir = str(cfg_dir)
        except Exception:
            xla_dir = None
    base = Path(xla_dir) if xla_dir else (Path.home() / ".cache" / "pallax_xla")
    return base / "exec_v1"


def get_source_fingerprint() -> str:
    """Fast process-cached fingerprint over all ``pallax/**/*.py`` files (size + mtime_ns)."""
    global _SOURCE_FP_CACHE
    if _SOURCE_FP_CACHE is not None:
        return _SOURCE_FP_CACHE
    with _LOCK:
        if _SOURCE_FP_CACHE is not None:
            return _SOURCE_FP_CACHE
        pkg_root = Path(__file__).resolve().parent.parent
        h = hashlib.sha256()
        try:
            py_files = sorted(pkg_root.rglob("*.py"))
            for p in py_files:
                try:
                    st = p.stat()
                    rel = p.relative_to(pkg_root).as_posix()
                    h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
                except OSError:
                    continue
        except Exception:
            h.update(b"fallback")
        _SOURCE_FP_CACHE = h.hexdigest()[:24]
        return _SOURCE_FP_CACHE


def reset_source_fingerprint() -> None:
    """Clear the cached source-tree fingerprint (for tests simulating code edits)."""
    global _SOURCE_FP_CACHE
    with _LOCK:
        _SOURCE_FP_CACHE = None


def _get_device_signature() -> Tuple[Any, ...]:
    global _DEVICE_SIG_CACHE
    if _DEVICE_SIG_CACHE is not None:
        return _DEVICE_SIG_CACHE
    try:
        devs = jax.devices()
        d0 = devs[0]
        plat = str(d0.platform)
        kind = str(getattr(d0, "device_kind", ""))
        cc: Any = None
        if plat == "gpu":
            from pallax.kernels.mosaic.runtime import get_gpu_compute_capability

            cc = get_gpu_compute_capability()
        sig = (plat, kind, cc, len(devs))
    except Exception:
        sig = ("unknown", "", None, 1)
    _DEVICE_SIG_CACHE = sig
    return sig


def get_runtime_env_signature() -> Tuple[Any, ...]:
    """Return all dynamic runtime flags that can alter compiled executable semantics."""
    from pallax._version import __version__
    from pallax.kernels.backend import resolve_kernel_backend

    backend = resolve_kernel_backend()
    cute_ver: Optional[str] = None
    if backend == "cute":
        try:
            from pallax.kernels.cute.runtime import get_cute_dsl_version

            cute_ver = get_cute_dsl_version()
        except Exception:
            cute_ver = None
    return (
        __version__,
        get_source_fingerprint(),
        jax.__version__,
        backend,
        cute_ver,
        bool(jax.config.jax_enable_x64),
        str(getattr(jax.config, "jax_default_matmul_precision", None)),
        _get_device_signature(),
    )


def build_exec_cache_key(
    *,
    fn_id: str,
    compiler_options_repr: str,
    donate_repr: str,
    runtime_sig: Tuple[Any, ...],
    static_key: Any,
    dyn_treedef_repr: str,
    dyn_avals: Tuple[Tuple[Tuple[int, ...], str, bool], ...],
) -> str:
    """Compute a deterministic SHA-256 hex digest for a compiled executable cache entry."""
    payload = repr(
        (
            "plx_exec_v1",
            fn_id,
            compiler_options_repr,
            donate_repr,
            runtime_sig,
            static_key,
            dyn_treedef_repr,
            dyn_avals,
        )
    ).encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(payload).hexdigest()


def _cache_path(cache_key: str) -> Path:
    return get_exec_cache_dir() / cache_key[:2] / f"{cache_key}.plxexec"


def _ensure_backend_ffi(backend: str) -> None:
    if backend == "cute":
        try:
            from pallax.kernels.cute.runtime import ensure_cute_ffi_registered

            ensure_cute_ffi_registered()
        except Exception:
            pass


def load_cached_executable(cache_key: str, *, backend: str) -> Optional[Any]:
    """Load and deserialize a cached compiled JAX executable from disk, or return ``None``."""
    path = _cache_path(cache_key)
    if not path.is_file():
        with _LOCK:
            _STATS["disk_misses"] += 1
        return None
    try:
        blob = path.read_bytes()
        if len(blob) < len(_MAGIC) + 32 or not blob.startswith(_MAGIC):
            raise ValueError("Invalid exec cache header")
        expected_sha = blob[len(_MAGIC) : len(_MAGIC) + 32]
        body = blob[len(_MAGIC) + 32 :]
        if hashlib.sha256(body).digest() != expected_sha:
            raise ValueError("Corrupt exec cache checksum")
        raw_exec, in_tree, out_tree = pickle.loads(body)
        _ensure_backend_ffi(backend)
        from jax.experimental.serialize_executable import deserialize_and_load

        exe = deserialize_and_load(raw_exec, in_tree, out_tree)
        with _LOCK:
            _STATS["disk_hits"] += 1
        return exe
    except Exception:
        with _LOCK:
            _STATS["disk_errors"] += 1
            _STATS["disk_misses"] += 1
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def save_cached_executable(cache_key: str, compiled: Any, *, backend: str) -> bool:
    """Serialize a compiled JAX executable atomically to disk."""
    del backend
    try:
        from jax.experimental.serialize_executable import serialize

        raw_exec, in_tree, out_tree = serialize(compiled)
        body = pickle.dumps((raw_exec, in_tree, out_tree), protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256(body).digest()
        path = _cache_path(cache_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_bytes(_MAGIC + digest + body)
        os.replace(tmp, path)
        with _LOCK:
            _STATS["disk_writes"] += 1
        return True
    except Exception:
        with _LOCK:
            _STATS["disk_errors"] += 1
        return False


def record_mem_hit() -> None:
    with _LOCK:
        _STATS["mem_hits"] += 1


def get_exec_cache_stats() -> dict[str, int]:
    """Return counters for executable cache hits, misses, writes, and errors."""
    with _LOCK:
        return dict(_STATS)


def reset_exec_cache_stats() -> None:
    """Reset executable cache telemetry counters."""
    with _LOCK:
        for k in _STATS:
            _STATS[k] = 0


__all__ = [
    "build_exec_cache_key",
    "get_exec_cache_dir",
    "get_exec_cache_stats",
    "get_runtime_env_signature",
    "get_source_fingerprint",
    "is_exec_cache_enabled",
    "load_cached_executable",
    "record_mem_hit",
    "reset_exec_cache_stats",
    "reset_source_fingerprint",
    "save_cached_executable",
]

"""Persistent cross-process compiled-executable disk cache for ``@pallax_jit``.

JAX's built-in ``jax_compilation_cache_dir`` keys entries on StableHLO MLIR, which means every
fresh Python process still has to trace Python -> Jaxpr (~8 s across a full SfM+MVS pipeline)
and lower Jaxpr -> StableHLO MLIR + Mosaic/CuTe GPU custom calls (~4-13 s) *before* hitting the
XLA cache.

This module uses :mod:`jax.experimental.serialize_executable` to cache compiled executables
(including embedded Pallas Mosaic GPU kernels and NVIDIA CuTe DSL FFI ELF cubins) directly by
their input abstract shapes/dtypes, static arguments, backend, device, and source fingerprint.
On a warm-disk hit in a new process, Python tracing, MLIR lowering, and CuTe/Mosaic lowering are
all bypassed completely.

Features:
  - ``PLXEXEC2`` format with fast 16-byte ``blake2b`` checksums (~18x faster than SHA-256 on
    multi-MB payloads; backward-compatible with legacy ``PLXEXEC1`` SHA-256 files).
  - Manifest-driven concurrent background prefetching (:func:`begin_exec_cache_session` /
    :func:`end_exec_cache_session`), deserializing previously used pipeline executables across
    worker threads in parallel while Stage-1 image decoding runs (~4x faster deserialization).

Controls:
  - ``PALLAX_EXEC_CACHE=0|false|off|no`` disables the executable disk cache.
  - ``PALLAX_EXEC_CACHE=1|true|on|yes`` forces it on (including on CPU for testing).
  - ``PALLAX_EXEC_PREFETCH=0`` disables manifest-driven concurrent background prefetching.
  - ``PALLAX_EXEC_CACHE_VERIFY=0`` skips checksum verification on trusted local caches.
  - ``PALLAX_EXEC_CACHE_DIR`` overrides the storage directory
    (default: ``<PALLAX_XLA_CACHE_DIR>/exec_v1`` or ``~/.cache/pallax_xla/exec_v1``).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax

_MAGIC_V1 = b"PLXEXEC1"
_MAGIC_V2 = b"PLXEXEC2"
_LOCK = threading.Lock()
_STATS = {
    "mem_hits": 0,
    "disk_hits": 0,
    "disk_misses": 0,
    "disk_writes": 0,
    "disk_errors": 0,
    "prefetch_hits": 0,
}

_SOURCE_FP_CACHE: Optional[str] = None
_DEVICE_SIG_CACHE: Optional[Tuple[Any, ...]] = None

# Active background prefetch futures (cache_key -> Future[Optional[Compiled]])
_PREFETCH_FUTURES: Dict[str, Future[Optional[Any]]] = {}
_PREFETCH_EXECUTOR: Optional[ThreadPoolExecutor] = None
_SESSION_RECORDERS: List[List[str]] = []
_LOADED_KEYS: set[str] = set()
_PREFETCHED_PROFILES: set[Tuple[str, Tuple[Any, ...]]] = set()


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


def is_exec_prefetch_enabled() -> bool:
    """Return True if manifest-driven concurrent background prefetching is enabled."""
    if not is_exec_cache_enabled():
        return False
    override = _env_flag("PALLAX_EXEC_PREFETCH")
    if override is not None:
        return override
    return True


def _verify_checksum_enabled() -> bool:
    override = _env_flag("PALLAX_EXEC_CACHE_VERIFY")
    return True if override is None else override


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
        h = hashlib.blake2b(digest_size=12)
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
        _SOURCE_FP_CACHE = h.hexdigest()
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
    """Compute a deterministic BLAKE2b-256 hex digest for a compiled executable cache entry."""
    payload = repr(
        (
            "plx_exec_v2",
            fn_id,
            compiler_options_repr,
            donate_repr,
            runtime_sig,
            static_key,
            dyn_treedef_repr,
            dyn_avals,
        )
    ).encode("utf-8", errors="surrogatepass")
    return hashlib.blake2b(payload, digest_size=32).hexdigest()


def _cache_path(cache_key: str) -> Path:
    return get_exec_cache_dir() / cache_key[:2] / f"{cache_key}.plxexec"


def _manifest_path(profile_tag: str, runtime_sig: Tuple[Any, ...]) -> Path:
    key = hashlib.blake2b(
        repr(("plx_manifest_v1", profile_tag, runtime_sig)).encode("utf-8", errors="surrogatepass"),
        digest_size=16,
    ).hexdigest()
    return get_exec_cache_dir() / "manifests" / f"{key}.json"


def _ensure_backend_ffi(backend: str) -> None:
    if backend == "cute":
        try:
            from pallax.kernels.cute.runtime import ensure_cute_ffi_registered

            ensure_cute_ffi_registered()
        except Exception:
            pass


def _record_session_key(cache_key: str) -> None:
    if not _SESSION_RECORDERS:
        return
    with _LOCK:
        for rec in _SESSION_RECORDERS:
            rec.append(cache_key)


def _deserialize_cache_file(path: Path, *, backend: str) -> Optional[Any]:
    """Read, verify, unpickle, and deserialize a single ``.plxexec`` file."""
    blob = path.read_bytes()
    mv = memoryview(blob)
    verify = _verify_checksum_enabled()
    if len(blob) >= len(_MAGIC_V2) + 16 and blob.startswith(_MAGIC_V2):
        expected = mv[len(_MAGIC_V2) : len(_MAGIC_V2) + 16]
        body = mv[len(_MAGIC_V2) + 16 :]
        if verify and hashlib.blake2b(body, digest_size=16).digest() != expected.tobytes():
            raise ValueError("Corrupt exec cache v2 checksum")
    elif len(blob) >= len(_MAGIC_V1) + 32 and blob.startswith(_MAGIC_V1):
        expected = mv[len(_MAGIC_V1) : len(_MAGIC_V1) + 32]
        body = mv[len(_MAGIC_V1) + 32 :]
        if verify and hashlib.sha256(body).digest() != expected.tobytes():
            raise ValueError("Corrupt exec cache v1 checksum")
    else:
        raise ValueError("Invalid exec cache header")

    raw_exec, in_tree, out_tree = pickle.loads(body)
    _ensure_backend_ffi(backend)
    from jax.experimental.serialize_executable import deserialize_and_load

    return deserialize_and_load(raw_exec, in_tree, out_tree)


def _prefetch_one(cache_key: str, backend: str) -> Optional[Any]:
    path = _cache_path(cache_key)
    if not path.is_file():
        return None
    try:
        return _deserialize_cache_file(path, backend=backend)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def prefetch_exec_cache_keys(
    cache_keys: Sequence[str],
    *,
    backend: Optional[str] = None,
    max_workers: Optional[int] = None,
) -> int:
    """Submit a list of executable cache keys for concurrent background deserialization."""
    global _PREFETCH_EXECUTOR
    if not cache_keys or not is_exec_prefetch_enabled():
        return 0
    if backend is None:
        from pallax.kernels.backend import resolve_kernel_backend

        backend = resolve_kernel_backend()
    # Initialize backend devices & CuTe FFI once on caller thread before worker fan-out.
    try:
        jax.devices()
    except Exception:
        return 0
    _ensure_backend_ffi(backend)

    n_workers = max(1, min(int(max_workers or 8), len(cache_keys), os.cpu_count() or 4))
    submitted = 0
    with _LOCK:
        if _PREFETCH_EXECUTOR is None:
            _PREFETCH_EXECUTOR = ThreadPoolExecutor(
                max_workers=max(4, min(8, os.cpu_count() or 4)),
                thread_name_prefix="pallax_exec_prefetch",
            )
        pool = _PREFETCH_EXECUTOR
        for key in cache_keys:
            if not key or key in _PREFETCH_FUTURES or key in _LOADED_KEYS:
                continue
            if not _cache_path(key).is_file():
                continue
            _PREFETCH_FUTURES[key] = pool.submit(_prefetch_one, key, backend)
            submitted += 1
            if submitted >= n_workers * 8:
                break
    return submitted


def _preload_module(mod_name: str) -> None:
    try:
        __import__(mod_name)
    except Exception:
        pass


def begin_exec_cache_session(
    profile_tag: str,
    *,
    preload_modules: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    """Start recording touched cache keys and prefetch the previous run's manifest concurrently."""
    global _PREFETCH_EXECUTOR
    if not is_exec_cache_enabled():
        return None
    try:
        rt_sig = get_runtime_env_signature()
    except Exception:
        return None
    profile_key = (profile_tag, rt_sig)
    with _LOCK:
        if profile_key in _PREFETCHED_PROFILES:
            return {"already_prefetched": True}
        _PREFETCHED_PROFILES.add(profile_key)

    backend = str(rt_sig[3])
    mpath = _manifest_path(profile_tag, rt_sig)
    prev_keys: List[str] = []
    if is_exec_prefetch_enabled() and mpath.is_file():
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            if isinstance(data, list):
                prev_keys = [str(k) for k in data if isinstance(k, str)]
        except Exception:
            prev_keys = []

    rec: List[str] = []
    with _LOCK:
        _SESSION_RECORDERS.append(rec)

    if prev_keys:
        prefetch_exec_cache_keys(prev_keys, backend=backend)

    if preload_modules:
        with _LOCK:
            if _PREFETCH_EXECUTOR is None:
                _PREFETCH_EXECUTOR = ThreadPoolExecutor(
                    max_workers=max(4, min(8, os.cpu_count() or 4)),
                    thread_name_prefix="pallax_exec_prefetch",
                )
            pool = _PREFETCH_EXECUTOR
        for mod_name in preload_modules:
            if mod_name:
                pool.submit(_preload_module, str(mod_name))

    return {
        "already_prefetched": False,
        "manifest_path": mpath,
        "prev_keys": prev_keys,
        "recorded": rec,
    }


def end_exec_cache_session(session: Optional[Dict[str, Any]]) -> None:
    """Persist the ordered unique list of cache keys touched during a pipeline session."""
    if not session or session.get("already_prefetched"):
        return
    rec = session.get("recorded")
    with _LOCK:
        if rec in _SESSION_RECORDERS:
            _SESSION_RECORDERS.remove(rec)
    if not isinstance(rec, list) or not rec:
        return
    # Deduplicate while preserving execution order; never shrink a valid manifest on partial runs.
    prev_keys: List[str] = session.get("prev_keys") or []
    ordered = list(dict.fromkeys(rec))
    if prev_keys and len(ordered) < len(prev_keys):
        seen = set(ordered)
        for k in prev_keys:
            if k not in seen and _cache_path(k).is_file():
                ordered.append(k)
                seen.add(k)
    if ordered == prev_keys:
        return
    mpath: Path = session["manifest_path"]
    try:
        mpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = mpath.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(ordered), encoding="utf-8")
        os.replace(tmp, mpath)
    except OSError:
        pass


def load_cached_executable(cache_key: str, *, backend: str) -> Optional[Any]:
    """Load and deserialize a cached compiled JAX executable from disk, or return ``None``."""
    _record_session_key(cache_key)
    with _LOCK:
        fut = _PREFETCH_FUTURES.pop(cache_key, None)
    if fut is not None:
        try:
            exe = fut.result()
        except Exception:
            exe = None
        if exe is not None:
            with _LOCK:
                _STATS["disk_hits"] += 1
                _STATS["prefetch_hits"] += 1
                _LOADED_KEYS.add(cache_key)
            return exe

    path = _cache_path(cache_key)
    if not path.is_file():
        with _LOCK:
            _STATS["disk_misses"] += 1
        return None
    try:
        exe = _deserialize_cache_file(path, backend=backend)
        with _LOCK:
            _STATS["disk_hits"] += 1
            _LOADED_KEYS.add(cache_key)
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
    """Serialize a compiled JAX executable atomically to disk using fast ``PLXEXEC2`` framing."""
    del backend
    _record_session_key(cache_key)
    try:
        from jax.experimental.serialize_executable import serialize

        raw_exec, in_tree, out_tree = serialize(compiled)
        body = pickle.dumps((raw_exec, in_tree, out_tree), protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.blake2b(body, digest_size=16).digest()
        path = _cache_path(cache_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_bytes(_MAGIC_V2 + digest + body)
        os.replace(tmp, path)
        with _LOCK:
            _STATS["disk_writes"] += 1
            _LOADED_KEYS.add(cache_key)
        return True
    except Exception:
        with _LOCK:
            _STATS["disk_errors"] += 1
        return False


def record_mem_hit(cache_key: Optional[str] = None) -> None:
    if cache_key:
        _record_session_key(cache_key)
    with _LOCK:
        _STATS["mem_hits"] += 1
        if cache_key:
            _LOADED_KEYS.add(cache_key)


def get_exec_cache_stats() -> dict[str, int]:
    """Return process-lifetime counters for ``@pallax_jit`` executable caching."""
    with _LOCK:
        return dict(_STATS)


def reset_exec_cache_stats() -> None:
    """Reset process-lifetime executable cache counters and drop pending prefetch state."""
    with _LOCK:
        for k in _STATS:
            _STATS[k] = 0
        _PREFETCH_FUTURES.clear()
        _LOADED_KEYS.clear()
        _PREFETCHED_PROFILES.clear()


__all__ = [
    "begin_exec_cache_session",
    "build_exec_cache_key",
    "end_exec_cache_session",
    "get_exec_cache_dir",
    "get_exec_cache_stats",
    "get_runtime_env_signature",
    "get_source_fingerprint",
    "is_exec_cache_enabled",
    "is_exec_prefetch_enabled",
    "load_cached_executable",
    "prefetch_exec_cache_keys",
    "record_mem_hit",
    "reset_exec_cache_stats",
    "reset_source_fingerprint",
    "save_cached_executable",
]

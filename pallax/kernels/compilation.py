"""JAX GPU compilation utilities: autotune control, GC-paused tracing, and parallel Mosaic lowering.

Inspired by ``splatax._src.compilation`` and adapted for Pallax's CPU/GPU/SPMD/AOT pipeline:
  - ``NO_AUTOTUNING``: disables XLA GPU autotune trials on non-cuBLAS kernels (cuts cold
    compile latency by ~20-35% on Turing/Ampere/Hopper with zero steady-state regression).
  - ``CONCURRENT``: enables concurrent CUDA graph command-buffer scheduling where independent
    sub-kernels can overlap.
  - ``paused_gc``: thread-safe ref-counted Python GC pause during JAX tracing & MLIR lowering.
  - ``compile_mosaic_kernels_parallel`` / ``compile_in_threads``: extracts unique
    ``stablehlo.custom_call`` Mosaic GPU kernels from a lowered StableHLO module and compiles
    them concurrently across worker threads alongside ``lowered.compile()``.
  - ``pallax_jit``: drop-in ``jax.jit`` wrapper that applies GPU-only ``compiler_options``
    lazily (safe on CPU backends) and guards first-time tracing with ``paused_gc``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import functools
import gc
import inspect
import io
import os
import threading
from typing import Any, Callable, Iterator, Optional

import jax

from pallax.kernels import exec_cache as _exec_cache

#: Disable XLA GPU kernel autotuning for non-GEMM / Mosaic-dominated programs.
NO_AUTOTUNING: dict[str, Any] = {"xla_gpu_autotune_level": 0}

#: Enable concurrent CUDA graph scheduling for programs with independent branches.
CONCURRENT: dict[str, Any] = {"xla_gpu_command_buffer_scheduling_mode": "CONCURRENT"}

#: Combined option disabling autotuning while enabling concurrent command buffers.
NO_AUTOTUNING_CONCURRENT: dict[str, Any] = NO_AUTOTUNING | CONCURRENT

_GC_LOCK = threading.Lock()
_GC_STATE = [0, False]  # [active_depth, was_enabled]


def _is_gpu_platform() -> bool:
    try:
        return jax.devices()[0].platform == "gpu"
    except Exception:
        return False


def gpu_compiler_options(
    *,
    autotune: bool = False,
    concurrent: bool = False,
    extra: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Return XLA GPU ``compiler_options`` when running on GPU, or ``None`` on CPU."""
    if not _is_gpu_platform():
        return dict(extra) if extra else None
    opts: dict[str, Any] = {}
    if not autotune:
        opts.update(NO_AUTOTUNING)
    if concurrent:
        opts.update(CONCURRENT)
    if extra:
        opts.update(extra)
    return opts or None


@contextlib.contextmanager
def paused_gc() -> Iterator[None]:
    """Temporarily disable Python cyclic GC during JAX tracing / MLIR lowering.

    Tracing large JAX graphs allocates hundreds of thousands of short-lived Python
    objects; pausing cyclic GC avoids repeated stop-the-world collector sweeps.
    """
    with _GC_LOCK:
        if _GC_STATE[0] == 0:
            _GC_STATE[1] = gc.isenabled()
            gc.disable()
        _GC_STATE[0] += 1
    try:
        yield
    finally:
        with _GC_LOCK:
            _GC_STATE[0] -= 1
            if _GC_STATE[0] == 0 and _GC_STATE[1]:
                gc.enable()


@functools.lru_cache(maxsize=1)
def _mosaic_kernel_executor() -> ThreadPoolExecutor:
    n_workers = min(max((os.cpu_count() or 2) // 2, 1), 16)
    return ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="pallax-mosaic")


def _iter_mlir_ops(op: Any) -> Iterator[Any]:
    for region in op.regions:
        for block in region:
            for inner in block:
                yield inner.operation
                yield from _iter_mlir_ops(inner.operation)


def _extract_mosaic_kernel_modules(lowered: Any) -> list[bytes]:
    """Extract standalone StableHLO bytecode modules for each unique Mosaic GPU custom_call."""
    try:
        from jaxlib.mlir import ir
        from jaxlib.mlir.dialects import func
    except Exception:
        return []

    try:
        module = lowered.compiler_ir("stablehlo")
    except Exception:
        return []

    modules: dict[str, bytes] = {}
    for op in _iter_mlir_ops(module.operation):
        if op.name != "stablehlo.custom_call":
            continue
        names = op.attributes
        if "call_target_name" not in names or "mosaic_gpu" not in str(names["call_target_name"]):
            continue
        try:
            bc_attr = names["mhlo.backend_config"]
            khash = str(bc_attr["kernel_hash"]) if "kernel_hash" in bc_attr else str(bc_attr)
        except Exception:
            khash = f"op_{len(modules)}"
        if khash in modules:
            continue
        inputs = [v.type for v in op.operands]
        results = [v.type for v in op.results]
        try:
            with module.context, ir.Location.unknown():
                program = ir.Module.create()
                with ir.InsertionPoint(program.body):
                    main = func.FuncOp("main", (inputs, results), visibility="public")
                with ir.InsertionPoint(main.add_entry_block()):
                    attributes = {name: names[name] for name in names}
                    kernel = ir.Operation.create(
                        op.name,
                        results=results,
                        operands=list(main.entry_block.arguments),
                        attributes=attributes,
                    )
                    func.ReturnOp(kernel.results)
                buf = io.BytesIO()
                program.operation.write_bytecode(buf)
                modules[khash] = buf.getvalue()
        except Exception:
            continue
    # Return tail-first so background threads warm kernels from the back while XLA starts at front.
    return list(modules.values())[::-1]


def _compile_standalone_module(code: bytes) -> None:
    try:
        from jax.extend.backend import get_backend
        from jaxlib import xla_client

        client = get_backend()
        devices = xla_client.DeviceList(tuple(client.local_devices()[:1]))
        client.compile_and_load(code, devices, xla_client.CompileOptions())
    except Exception:
        pass


def compile_mosaic_kernels_parallel(lowered: Any) -> Any:
    """Compile a lowered JAX stage while warming its Mosaic GPU custom calls in parallel threads."""
    if not _is_gpu_platform():
        return lowered.compile()
    mods = _extract_mosaic_kernel_modules(lowered)
    if len(mods) <= 1:
        return lowered.compile()
    pool = _mosaic_kernel_executor()
    jobs = [pool.submit(_compile_standalone_module, m) for m in mods]
    try:
        return lowered.compile()
    finally:
        for job in jobs:
            job.cancel()


def compile_in_threads(jitted: Any, *args: Any, **kwargs: Any) -> Any:
    """Lower ``jitted`` under ``paused_gc`` and compile its Mosaic GPU kernels in parallel."""
    with paused_gc():
        lowered = jitted.lower(*args, **kwargs)
    return compile_mosaic_kernels_parallel(lowered)


def _contains_tracer(obj: Any) -> bool:
    """Fast check for whether any leaf of ``obj`` is a JAX ``Tracer`` (nested jit/vmap/grad)."""
    if isinstance(obj, jax.core.Tracer):
        return True
    if isinstance(obj, (jax.Array, int, float, bool, str, bytes, type(None))):
        return False
    if isinstance(obj, (tuple, list)):
        return any(_contains_tracer(x) for x in obj)
    if isinstance(obj, dict):
        return any(_contains_tracer(v) for v in obj.values())
    # NumPy arrays and other non-pytree scalars cannot hold tracers; check pytrees via tree_leaves.
    if hasattr(obj, "__array__") and not hasattr(obj, "__jax_array__"):
        return False
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(obj))


def _canonical_static_item(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return (type(val).__name__, val)
    if isinstance(val, tuple):
        return ("tuple", tuple(_canonical_static_item(x) for x in val))
    if isinstance(val, frozenset):
        return ("frozenset", frozenset(_canonical_static_item(x) for x in val))
    return None


def _is_canonical_static_value(val: Any) -> bool:
    """Return True if ``val`` can be hashed deterministically into a cross-process disk key."""
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return True
    if isinstance(val, (tuple, frozenset)):
        return all(_is_canonical_static_value(x) for x in val)
    return False


class _PallaxJit:
    """Lazy-GPU-option, GC-paused, disk-executable-cached wrapper around ``jax.jit``."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        autotune: bool = False,
        concurrent: bool = False,
        disk_cache: bool | str = True,
        jit_kwargs: dict[str, Any],
    ) -> None:
        functools.update_wrapper(self, fn)
        self._fun = fn
        self._autotune = bool(autotune)
        self._concurrent = bool(concurrent)
        self._jit_kwargs = dict(jit_kwargs)
        self._jitted: Any = None
        self._nested_jitted: Any = None
        self._lock = threading.Lock()
        self._warm_called = False
        self._exec_mem_cache: dict[Any, Any] = {}

        # Determine if function is safe for cross-process compiled-executable disk caching.
        # Closures or local lambdas can capture mutable state, so only cache top-level
        # pure functions in ``pallax.*`` (or explicitly marked stateless decorators, or
        # ``disk_cache="force"`` for tests).
        raw_fn = inspect.unwrap(fn) if getattr(fn, "_pallax_exec_cache_safe", False) else fn
        mod_name = getattr(raw_fn, "__module__", "") or ""
        qual_name = getattr(raw_fn, "__qualname__", getattr(raw_fn, "__name__", "")) or ""
        is_closure = getattr(raw_fn, "__closure__", None) is not None or "<locals>" in qual_name
        self._fn_id = f"{mod_name}.{qual_name}"
        if disk_cache == "force":
            self._disk_cache_eligible = not is_closure
        elif disk_cache is False:
            self._disk_cache_eligible = False
        else:
            self._disk_cache_eligible = (not is_closure) and mod_name.startswith("pallax.")

        # Precompute static argument indices/names from signature for fast O(1) partitioning.
        self._static_argnums: frozenset[int] = frozenset()
        self._static_argnames: frozenset[str] = frozenset()
        self._param_names: tuple[str, ...] = ()
        self._param_defaults: dict[str, Any] = {}
        self._name_to_pos: dict[str, int] = {}
        self._has_varargs = False
        self._donate_repr = ""
        self._compiler_opts_repr = ""
        if self._disk_cache_eligible:
            raw_snums = self._jit_kwargs.get("static_argnums")
            if isinstance(raw_snums, int):
                self._static_argnums = frozenset({raw_snums})
            elif raw_snums is not None:
                self._static_argnums = frozenset(int(i) for i in raw_snums)
            raw_snames = self._jit_kwargs.get("static_argnames")
            if isinstance(raw_snames, str):
                self._static_argnames = frozenset({raw_snames})
            elif raw_snames is not None:
                self._static_argnames = frozenset(str(n) for n in raw_snames)
            try:
                sig = inspect.signature(raw_fn)
                pnames: list[str] = []
                for idx, (pname, param) in enumerate(sig.parameters.items()):
                    if param.kind in (
                        inspect.Parameter.VAR_POSITIONAL,
                        inspect.Parameter.VAR_KEYWORD,
                    ):
                        self._has_varargs = True
                        break
                    pnames.append(pname)
                    if param.kind in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    ):
                        self._name_to_pos[pname] = idx
                    if param.default is not inspect.Parameter.empty:
                        self._param_defaults[pname] = param.default
                self._param_names = tuple(pnames)
                if self._has_varargs:
                    self._disk_cache_eligible = False
            except Exception:
                self._disk_cache_eligible = False
            self._donate_repr = repr(
                (
                    self._jit_kwargs.get("donate_argnums"),
                    self._jit_kwargs.get("donate_argnames"),
                    self._jit_kwargs.get("in_shardings"),
                    self._jit_kwargs.get("out_shardings"),
                )
            )
            self._compiler_opts_repr = repr(
                (self._autotune, self._concurrent, self._jit_kwargs.get("compiler_options"))
            )

    def _partition_static_dynamic(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Optional[tuple[tuple[Any, ...], tuple[Any, ...], dict[str, Any]]]:
        """Split ``(args, kwargs)`` into canonical ``(static_key, dyn_args, dyn_kwargs)``."""
        static_pos = set(self._static_argnums)
        for sname in self._static_argnames:
            pos = self._name_to_pos.get(sname)
            if pos is not None:
                static_pos.add(pos)

        static_items: list[tuple[str, Any]] = []
        dyn_args_list: list[Any] = []
        for idx, val in enumerate(args):
            if idx in static_pos:
                if not _is_canonical_static_value(val):
                    return None
                pname = self._param_names[idx] if idx < len(self._param_names) else f"#{idx}"
                static_items.append((pname, _canonical_static_item(val)))
            else:
                dyn_args_list.append(val)

        dyn_kwargs: dict[str, Any] = {}
        seen_static = {k for k, _ in static_items}
        for k, v in kwargs.items():
            pos = self._name_to_pos.get(k)
            if k in self._static_argnames or (pos is not None and pos in self._static_argnums):
                if not _is_canonical_static_value(v):
                    return None
                static_items.append((k, _canonical_static_item(v)))
                seen_static.add(k)
            else:
                dyn_kwargs[k] = v

        # Include default values of omitted static parameters so ``f(x)`` and ``f(x, flag=default)`` share one key.
        for sname in sorted(self._static_argnames):
            if sname not in seen_static and sname in self._param_defaults:
                dval = self._param_defaults[sname]
                if not _is_canonical_static_value(dval):
                    return None
                static_items.append((sname, _canonical_static_item(dval)))
                seen_static.add(sname)
        for pos in sorted(self._static_argnums):
            if pos < len(self._param_names):
                pname = self._param_names[pos]
                if pname not in seen_static and pname in self._param_defaults:
                    dval = self._param_defaults[pname]
                    if not _is_canonical_static_value(dval):
                        return None
                    static_items.append((pname, _canonical_static_item(dval)))
                    seen_static.add(pname)

        static_items.sort(key=lambda kv: kv[0])
        return tuple(static_items), tuple(dyn_args_list), dyn_kwargs

    def _get_jitted(self) -> Any:
        j = self._jitted
        if j is not None:
            return j
        with self._lock:
            if self._jitted is None:
                kw = dict(self._jit_kwargs)
                user_opts = kw.pop("compiler_options", None)
                opts = gpu_compiler_options(
                    autotune=self._autotune,
                    concurrent=self._concurrent,
                    extra=dict(user_opts) if user_opts else None,
                )
                if opts:
                    kw["compiler_options"] = opts
                self._jitted = jax.jit(self._fun, **kw)
            return self._jitted

    def _get_nested_jitted(self) -> Any:
        """Plain ``jax.jit`` without ``compiler_options`` for calls nested inside jit/vmap/grad."""
        j = self._nested_jitted
        if j is not None:
            return j
        with self._lock:
            if self._nested_jitted is None:
                kw = dict(self._jit_kwargs)
                kw.pop("compiler_options", None)
                self._nested_jitted = jax.jit(self._fun, **kw)
            return self._nested_jitted

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        with paused_gc():
            return self._get_jitted().lower(*args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        with paused_gc():
            return self._get_jitted().trace(*args, **kwargs)

    def clear_cache(self) -> None:
        if self._jitted is not None and hasattr(self._jitted, "clear_cache"):
            self._jitted.clear_cache()
        if self._nested_jitted is not None and hasattr(self._nested_jitted, "clear_cache"):
            self._nested_jitted.clear_cache()
        self._exec_mem_cache.clear()
        self._warm_called = False

    def _clear_cache(self) -> None:
        self.clear_cache()

    def _cache_size(self) -> int:
        total = len(self._exec_mem_cache)
        if self._jitted is not None and hasattr(self._jitted, "_cache_size"):
            total += int(self._jitted._cache_size())
        if self._nested_jitted is not None and hasattr(self._nested_jitted, "_cache_size"):
            total += int(self._nested_jitted._cache_size())
        return total

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._get_jitted(), name)

    def _call_with_exec_cache(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if (
            self._jit_kwargs.get("in_shardings") is not None
            or self._jit_kwargs.get("out_shardings") is not None
        ):
            return None
        part = self._partition_static_dynamic(args, kwargs)
        if part is None:
            return None
        static_key, dyn_args, dyn_kwargs = part
        dyn_leaves, dyn_treedef = jax.tree_util.tree_flatten((dyn_args, dyn_kwargs))
        try:
            _get_aval = getattr(jax, "typeof", None) or getattr(jax.core, "shaped_abstractify", None)
            if _get_aval is None:
                return None
            avals: list[tuple[tuple[int, ...], str, bool]] = []
            for leaf in dyn_leaves:
                sh = getattr(leaf, "sharding", None)
                if sh is not None and len(getattr(sh, "device_set", ())) > 1:
                    return None
                av = _get_aval(leaf)
                avals.append(
                    (tuple(int(d) for d in av.shape), str(av.dtype), bool(getattr(av, "weak_type", False)))
                )
            dyn_avals = tuple(avals)
        except Exception:
            return None

        rt_sig = _exec_cache.get_runtime_env_signature()
        backend = str(rt_sig[3])
        mem_key = (rt_sig, static_key, dyn_treedef, dyn_avals)
        cached = self._exec_mem_cache.get(mem_key)
        if cached is not None:
            exe, disk_key = cached
            _exec_cache.record_mem_hit(disk_key)
            return (exe(*dyn_args, **dyn_kwargs),)

        disk_key = _exec_cache.build_exec_cache_key(
            fn_id=self._fn_id,
            compiler_options_repr=self._compiler_opts_repr,
            donate_repr=self._donate_repr,
            runtime_sig=rt_sig,
            static_key=static_key,
            dyn_treedef_repr=str(dyn_treedef),
            dyn_avals=dyn_avals,
        )
        exe = _exec_cache.load_cached_executable(disk_key, backend=backend)
        if exe is not None:
            self._exec_mem_cache[mem_key] = (exe, disk_key)
            self._warm_called = True
            return (exe(*dyn_args, **dyn_kwargs),)

        # Disk miss: lower + compile once, persist compiled executable to disk, and execute.
        j = self._get_jitted()
        with paused_gc():
            compiled = j.lower(*args, **kwargs).compile()
        _exec_cache.save_cached_executable(disk_key, compiled, backend=backend)
        self._exec_mem_cache[mem_key] = (compiled, disk_key)
        self._warm_called = True
        return (compiled(*dyn_args, **dyn_kwargs),)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _contains_tracer(args) or (kwargs and _contains_tracer(kwargs)):
            return self._get_nested_jitted()(*args, **kwargs)
        if self._disk_cache_eligible and _exec_cache.is_exec_cache_enabled():
            wrapped = self._call_with_exec_cache(args, kwargs)
            if wrapped is not None:
                return wrapped[0]
        j = self._jitted
        if self._warm_called and j is not None:
            return j(*args, **kwargs)
        j = self._get_jitted()
        with paused_gc():
            out = j(*args, **kwargs)
        self._warm_called = True
        return out


def pallax_jit(
    fn: Optional[Callable[..., Any]] = None,
    *,
    autotune: bool = False,
    concurrent: bool = False,
    disk_cache: bool | str = True,
    **jit_kwargs: Any,
) -> Any:
    """Drop-in ``jax.jit`` applying ``NO_AUTOTUNING`` on GPU, ``paused_gc``, and disk exec caching.

    Set ``autotune=True`` for cuBLAS/GEMM-heavy functions (e.g., dense descriptor matching or
    neural network forward passes) that benefit from XLA GPU autotuning.
    """
    if fn is None:
        return functools.partial(
            pallax_jit,
            autotune=autotune,
            concurrent=concurrent,
            disk_cache=disk_cache,
            **jit_kwargs,
        )
    return _PallaxJit(
        fn,
        autotune=autotune,
        concurrent=concurrent,
        disk_cache=disk_cache,
        jit_kwargs=jit_kwargs,
    )


__all__ = [
    "CONCURRENT",
    "NO_AUTOTUNING",
    "NO_AUTOTUNING_CONCURRENT",
    "compile_in_threads",
    "compile_mosaic_kernels_parallel",
    "gpu_compiler_options",
    "pallax_jit",
    "paused_gc",
]

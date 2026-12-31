"""Runtime GPU kernel backend selection and dispatch (Mosaic GPU, CuTe DSL, XLA).

Controls which custom GPU kernel backend Pallax uses when executing its fused
SIFT, geometric verification, descriptor matching, PatchMatch MVS, and CASPAR
Bundle Adjustment kernels:

- ``"auto"`` (default): uses Pallas Mosaic GPU when available, else NVIDIA CuTe
  DSL if available, else exact XLA fallbacks.
- ``"mosaic"``: uses Pallas Mosaic GPU (falling back to XLA on CPU or AD).
- ``"cute"``: uses NVIDIA CuTe DSL (``cutlass.cute`` + ``cutlass.jax``) on
  ``sm_80+`` GPUs (falling back to XLA on CPU, ``sm_75``, AD, or when
  ``nvidia-cutlass-dsl`` is not installed).
- ``"xla"``: forces pure JAX/XLA reference implementations everywhere.

Backend selection can be controlled via:
  1. Environment variable ``PALLAX_KERNEL_BACKEND=auto|mosaic|cute|xla``
  2. Process-wide ``set_kernel_backend("cute")``
  3. Scoped context manager ``with kernel_backend("cute"): ...``
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from typing import Iterator, Optional, Tuple

VALID_KERNEL_BACKENDS: Tuple[str, ...] = ("auto", "mosaic", "cute", "xla")
ENV_KERNEL_BACKEND = "PALLAX_KERNEL_BACKEND"

_GLOBAL_BACKEND: Optional[str] = None
_SCOPED_BACKEND: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "pallax_kernel_backend",
    default=None,
)


def _normalize_backend(name: str) -> str:
    norm = str(name).strip().lower()
    if norm not in VALID_KERNEL_BACKENDS:
        raise ValueError(
            f"Unsupported kernel backend {name!r}; expected one of {VALID_KERNEL_BACKENDS}."
        )
    return norm


def get_kernel_backend() -> str:
    """Return the configured kernel backend preference (``auto``, ``mosaic``, ``cute``, or ``xla``)."""
    scoped = _SCOPED_BACKEND.get()
    if scoped is not None:
        return scoped
    if _GLOBAL_BACKEND is not None:
        return _GLOBAL_BACKEND
    env_val = os.environ.get(ENV_KERNEL_BACKEND)
    if env_val:
        return _normalize_backend(env_val)
    return "auto"


def set_kernel_backend(backend: Optional[str]) -> str:
    """Set the process-wide kernel backend preference and return the previous value.

    Passing ``None`` clears the explicit override so ``PALLAX_KERNEL_BACKEND`` /
    ``"auto"`` takes effect again.
    """
    global _GLOBAL_BACKEND
    prev = get_kernel_backend()
    _GLOBAL_BACKEND = None if backend is None else _normalize_backend(backend)
    return prev


@contextlib.contextmanager
def kernel_backend(backend: str) -> Iterator[str]:
    """Temporarily select a GPU kernel backend (``auto``, ``mosaic``, ``cute``, or ``xla``)."""
    norm = _normalize_backend(backend)
    token = _SCOPED_BACKEND.set(norm)
    try:
        yield norm
    finally:
        _SCOPED_BACKEND.reset(token)


def available_kernel_backends() -> Tuple[str, ...]:
    """Return the tuple of kernel backends usable on the current device."""
    import pallax.kernels.mosaic as _mk
    from pallax.kernels.cute.runtime import has_cute_dsl

    avail: list[str] = []
    if _mk.has_mosaic_gpu():
        avail.append("mosaic")
    if has_cute_dsl():
        avail.append("cute")
    avail.append("xla")
    return tuple(avail)


def resolve_kernel_backend() -> str:
    """Resolve the active concrete kernel backend (``mosaic``, ``cute``, or ``xla``)."""
    pref = get_kernel_backend()
    if pref == "xla":
        return "xla"
    if pref == "cute":
        from pallax.kernels.cute.runtime import has_cute_dsl

        return "cute" if has_cute_dsl() else "xla"
    if pref == "mosaic":
        import pallax.kernels.mosaic as _mk

        return "mosaic" if _mk.has_mosaic_gpu() else "xla"

    # pref == "auto": preserve Mosaic GPU as default; fall back to CuTe DSL only
    # when Mosaic GPU support is not present in the runtime (so monkeypatching
    # pallax.kernels.mosaic.has_mosaic_gpu to False still selects the XLA reference).
    import pallax.kernels.mosaic as _mk
    from pallax.kernels.mosaic.runtime import _HAS_MOSAIC_IMPORT

    if _mk.has_mosaic_gpu():
        return "mosaic"
    if not _HAS_MOSAIC_IMPORT:
        from pallax.kernels.cute.runtime import has_cute_dsl

        if has_cute_dsl():
            return "cute"
    return "xla"


def use_cute_backend() -> bool:
    """Return True if Pallax kernel entrypoints should currently dispatch to CuTe DSL."""
    return resolve_kernel_backend() == "cute"


def use_mosaic_backend() -> bool:
    """Return True if Pallax kernel entrypoints should currently dispatch to Mosaic GPU."""
    return resolve_kernel_backend() == "mosaic"


__all__ = [
    "ENV_KERNEL_BACKEND",
    "VALID_KERNEL_BACKENDS",
    "available_kernel_backends",
    "get_kernel_backend",
    "kernel_backend",
    "resolve_kernel_backend",
    "set_kernel_backend",
    "use_cute_backend",
    "use_mosaic_backend",
]

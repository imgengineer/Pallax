"""Shared PEP 562 lazy attribute loader for fast cold-start, cycle-free subpackages."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, Iterable, Mapping, Tuple


def make_lazy_loader(
    package_name: str,
    exports: Mapping[str, Tuple[str, str]],
    package_globals: Dict[str, Any],
    *,
    submodules: Iterable[str] = (),
) -> Tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Return ``(__getattr__, __dir__)`` implementing PEP 562 lazy exports."""
    sub_set = frozenset(submodules)

    def __getattr__(name: str) -> Any:
        target = exports.get(name)
        if target is not None:
            mod_path, attr = target
            val = getattr(importlib.import_module(mod_path), attr)
            package_globals[name] = val
            return val
        if name in sub_set:
            mod = importlib.import_module(f"{package_name}.{name}")
            package_globals[name] = mod
            return mod
        raise AttributeError(f"module {package_name!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted(set(package_globals) | set(exports) | sub_set)

    return __getattr__, __dir__

"""Schema-driven CLI configuration parsing for frozen :class:`ConfigBase` dataclasses.

Introspects ``@dataclass(frozen=True)`` fields directly from :mod:`pallax.config`
so adding or modifying a config field automatically works in JSON configs and CLI
flags with zero duplicated parser boilerplate.

Precedence: ``CLI flags (--section.field) > -o key=val > --config config.json > --preset > defaults``.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
import json
import math
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar, get_args, get_origin

from pallax.config import ConfigBase, PipelineConfig, _allows_none, _extract_config_subclass, _get_type_hints

_T = TypeVar("_T", bound=ConfigBase)

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off", "n", "f"})


def parse_bool(raw: Any) -> bool:
    """Parse boolean flag values accepting ``0/1/true/false/yes/no``."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    s = str(raw).strip().lower()
    if s in _TRUE_STRINGS:
        return True
    if s in _FALSE_STRINGS:
        return False
    raise ValueError(f"Invalid boolean value {raw!r}; expected true/false or 1/0")


def _coerce_scalar(raw: Any, target_type: Any, default_val: Any, *, field_name: str = "") -> Any:
    """Coerce a CLI string (or JSON value) into the target dataclass field type."""
    label = f" for option '{field_name}'" if field_name else ""
    is_none_val = raw is None or (isinstance(raw, str) and raw.strip().lower() in ("none", "null"))
    if is_none_val:
        if _allows_none(target_type):
            return None
        raise ValueError(f"Option '{field_name or target_type}' does not accept None/null")

    origin = get_origin(target_type)
    args = get_args(target_type)

    # Unwrap Optional[X] / Union[X, None]
    if origin is not None and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_scalar(raw, non_none[0], default_val, field_name=field_name)

    # Tuple[...] (e.g. Tuple[float, float, float])
    if origin is tuple or isinstance(default_val, tuple):
        if isinstance(raw, bool):
            raise ValueError(f"Expected a tuple value{label}, got boolean flag {raw!r}")
        if isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            text = str(raw).strip()
            if text.startswith("[") or text.startswith("("):
                items = list(json.loads(text.replace("(", "[").replace(")", "]")))
            else:
                items = [tok.strip() for tok in text.split(",") if tok.strip()]
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_scalar(x, args[0], None, field_name=field_name) for x in items)
        if args:
            if len(items) != len(args):
                raise ValueError(
                    f"Expected {len(args)} elements{label}, got {len(items)}"
                )
            return tuple(
                _coerce_scalar(x, args[i], None, field_name=field_name)
                for i, x in enumerate(items)
            )
        elem_type = type(default_val[0]) if isinstance(default_val, tuple) and default_val else float
        return tuple(_coerce_scalar(x, elem_type, None, field_name=field_name) for x in items)

    if target_type is bool or isinstance(default_val, bool):
        return parse_bool(raw)
    if isinstance(raw, bool):
        raise ValueError(f"Expected a non-boolean value{label}, got boolean flag {raw!r}")
    if target_type is int or (isinstance(default_val, int) and not isinstance(default_val, bool)):
        if isinstance(raw, float):
            if not math.isfinite(raw) or not raw.is_integer():
                raise ValueError(f"Expected an integer{label}, got non-integral float {raw!r}")
            return int(raw)
        return int(raw)
    if target_type is float or isinstance(default_val, float):
        return float(raw)
    if target_type is str or isinstance(default_val, str):
        return str(raw)
    return raw


def _resolve_field_name(cls: Type[Any], segment: str) -> Optional[str]:
    """Match an override segment against dataclass field names (allowing ``-`` for ``_``)."""
    valid = {f.name for f in fields(cls)}
    if segment in valid:
        return segment
    norm = segment.replace("-", "_")
    if norm in valid:
        return norm
    return None


def _set_dotted(cfg: _T, path_parts: Sequence[str], raw_val: Any) -> _T:
    """Recursively replace a dotted field path on a frozen ``ConfigBase``."""
    head = _resolve_field_name(type(cfg), path_parts[0])
    if head is None:
        valid = ", ".join(sorted(f.name for f in fields(cfg)))
        raise ValueError(f"Unknown option '{path_parts[0]}' for {type(cfg).__name__}. Valid fields: {valid}")

    hints = _get_type_hints(type(cfg))
    current = getattr(cfg, head)
    target_type = hints.get(head, type(current) if current is not None else Any)

    if len(path_parts) > 1:
        if isinstance(current, ConfigBase):
            child = current
        elif current is None:
            sub_cls = _extract_config_subclass(target_type)
            if sub_cls is None:
                raise ValueError(f"Option '{head}' on {type(cfg).__name__} is not a nested config section")
            child = sub_cls()
        else:
            raise ValueError(f"Option '{head}' on {type(cfg).__name__} is not a nested config section")
        updated_child = _set_dotted(child, path_parts[1:], raw_val)
        return cfg.replace(**{head: updated_child})

    sub_cls = type(current) if isinstance(current, ConfigBase) else _extract_config_subclass(target_type)
    if sub_cls is not None:
        if isinstance(raw_val, sub_cls):
            coerced: Any = raw_val
        elif raw_val is None or (isinstance(raw_val, str) and raw_val.strip().lower() in ("none", "null")):
            if not _allows_none(target_type):
                raise ValueError(f"Option '{head}' on {type(cfg).__name__} does not accept None/null")
            coerced = None
        elif isinstance(raw_val, Mapping):
            coerced = sub_cls.from_dict(raw_val, _base=current if isinstance(current, ConfigBase) else None)
        elif isinstance(raw_val, str) and raw_val.strip().startswith("{"):
            parsed = json.loads(raw_val)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"Option '{head}' on {type(cfg).__name__} expects a JSON object")
            coerced = sub_cls.from_dict(parsed, _base=current if isinstance(current, ConfigBase) else None)
        else:
            raise ValueError(
                f"Option '{head}' on {type(cfg).__name__} expects a mapping or JSON object, got {raw_val!r}"
            )
    elif isinstance(raw_val, Mapping):
        raise ValueError(f"Option '{head}' on {type(cfg).__name__} does not accept a mapping")
    else:
        coerced = _coerce_scalar(raw_val, target_type, current, field_name=head)
    return cfg.replace(**{head: coerced})


def parse_config_overrides(
    extra_tokens: Sequence[str] = (),
    kv_overrides: Sequence[str] = (),
) -> List[Tuple[str, Any]]:
    """Parse ``-o key=val`` and dynamic ``--section.field VALUE`` / ``--no-flag`` tokens."""
    pairs: List[Tuple[str, Any]] = []

    for item in kv_overrides:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --override, got {item!r}")
        k, v = item.split("=", 1)
        key = k.strip()
        if not key:
            raise ValueError(f"Empty key in --override {item!r}")
        pairs.append((key, v.strip()))

    i = 0
    n = len(extra_tokens)
    while i < n:
        tok = extra_tokens[i]
        if not tok.startswith("--"):
            raise ValueError(f"Unexpected positional argument {tok!r}")
        body = tok[2:]
        if "=" in body:
            k, v = body.split("=", 1)
            pairs.append((k.strip(), v))
            i += 1
            continue
        if body.startswith("no-"):
            pairs.append((body[3:], False))
            i += 1
            continue
        # Peek next token: if absent or looks like another --flag, treat as bare boolean True.
        if i + 1 < n and not extra_tokens[i + 1].startswith("--"):
            pairs.append((body, extra_tokens[i + 1]))
            i += 2
        else:
            pairs.append((body, True))
            i += 1

    return pairs


def apply_overrides(cfg: _T, overrides: Sequence[Tuple[str, Any] | str] | Mapping[str, Any]) -> _T:
    """Apply a sequence or mapping of dotted overrides functionally onto ``cfg``."""
    if isinstance(overrides, Mapping):
        items: List[Tuple[str, Any]] = list(overrides.items())
    else:
        items = []
        for entry in overrides:
            if isinstance(entry, str):
                if "=" not in entry:
                    raise ValueError(f"Expected 'key=value' override, got {entry!r}")
                k, v = entry.split("=", 1)
                items.append((k.strip(), v.strip()))
            else:
                items.append(entry)

    out = cfg
    for dotted_key, val in items:
        parts = [p for p in dotted_key.strip().split(".") if p]
        if not parts:
            raise ValueError(f"Empty override key {dotted_key!r}")
        out = _set_dotted(out, parts, val)
    return out


def load_config(
    config_cls: Type[_T],
    *,
    config_path: Optional[str | Path] = None,
    preset: Optional[str] = None,
    kv_overrides: Sequence[str] = (),
    extra_tokens: Sequence[str] = (),
) -> _T:
    """Load a frozen config with precedence: ``CLI flags > -o > --config JSON > --preset > defaults``."""
    if preset:
        if config_cls is not PipelineConfig:
            raise ValueError(
                f"preset={preset!r} is only supported for PipelineConfig, not {config_cls.__name__}"
            )
        base: Any = PipelineConfig.from_preset(preset)
    else:
        base = config_cls()

    if config_path:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {config_path}")
        base = _merge_mapping(base, raw)

    parsed = parse_config_overrides(extra_tokens=extra_tokens, kv_overrides=kv_overrides)
    return apply_overrides(base, parsed)


def _merge_mapping(cfg: _T, data: Mapping[str, Any]) -> _T:
    out = cfg
    for k, v in data.items():
        field_name = _resolve_field_name(type(out), k)
        if field_name is not None and isinstance(v, Mapping) and is_dataclass(getattr(out, field_name, None)):
            out = out.replace(**{field_name: _merge_mapping(getattr(out, field_name), v)})
        else:
            out = _set_dotted(out, [k], v)
    return out


def format_config_schema(config_cls: Type[ConfigBase], prefix: str = "") -> List[str]:
    """Return human-readable ``--section.field (default=...)`` lines for CLI help."""
    inst = config_cls()
    lines: List[str] = []
    for f in fields(config_cls):
        val = getattr(inst, f.name)
        dotted = f"{prefix}{f.name}"
        if isinstance(val, ConfigBase):
            lines.extend(format_config_schema(type(val), prefix=f"{dotted}."))
        else:
            lines.append(f"  --{dotted}  (default={val!r})")
    return lines


__all__ = [
    "apply_overrides",
    "format_config_schema",
    "load_config",
    "parse_bool",
    "parse_config_overrides",
]

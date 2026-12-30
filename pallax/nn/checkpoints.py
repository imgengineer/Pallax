"""Zero-dependency pure-Python PyTorch ZIP checkpoint (.pt/.pth) loader & atomic downloader.

Reads PyTorch ``torch.save(state_dict, ...)`` ZIP archives using only Python's standard
``zipfile`` and a restricted ``pickle.Unpickler`` subclass (zero ``import torch`` and zero
arbitrary code execution), returning contiguous NumPy arrays.
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import mmap
import os
import pickle
import struct
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np


_STORAGE_DTYPES: Dict[str, Tuple[np.dtype, int]] = {
    "FloatStorage": (np.dtype("<f4"), 4),
    "HalfStorage": (np.dtype("<f2"), 2),
    "BFloat16Storage": (np.dtype("<u2"), 2),
    "DoubleStorage": (np.dtype("<f8"), 8),
    "LongStorage": (np.dtype("<i8"), 8),
    "IntStorage": (np.dtype("<i4"), 4),
    "ShortStorage": (np.dtype("<i2"), 2),
    "CharStorage": (np.dtype("i1"), 1),
    "ByteStorage": (np.dtype("u1"), 1),
    "BoolStorage": (np.dtype("bool"), 1),
    "UntypedStorage": (np.dtype("u1"), 1),
}

_DTYPE_NAME_TO_STORAGE: Dict[str, str] = {
    "float32": "FloatStorage",
    "float16": "HalfStorage",
    "bfloat16": "BFloat16Storage",
    "float64": "DoubleStorage",
    "int64": "LongStorage",
    "int32": "IntStorage",
    "int16": "ShortStorage",
    "int8": "CharStorage",
    "uint8": "ByteStorage",
    "bool": "BoolStorage",
}


class _StorageSpec:
    """Lightweight placeholder representing a PyTorch storage entry inside a ZIP archive."""

    __slots__ = ("name", "key", "location", "numel")

    def __init__(self, name: str, key: str, location: Any, numel: int) -> None:
        self.name = name
        self.key = key
        self.location = location
        self.numel = int(numel)


class _DummyStorageType:
    """Sentinel class returned by RestrictedUnpickler for torch.*Storage globals."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"<DummyStorageType {self.name}>"


_DUMMY_STORAGE_TYPES: Dict[str, _DummyStorageType] = {
    name: _DummyStorageType(name) for name in _STORAGE_DTYPES
}


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Convert raw little-endian uint16 bfloat16 bit patterns to float32."""
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _tensor_from_storage(
    storage_spec: _StorageSpec,
    storage_offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
    data_map: Dict[Tuple[str, str], np.ndarray],
    raw_map: Optional[Dict[str, bytes]] = None,
    dtype_override: Optional[str] = None,
    preserve_bfloat16_as_float32: bool = True,
) -> np.ndarray:
    st_name = storage_spec.name
    if dtype_override is not None and dtype_override in _DTYPE_NAME_TO_STORAGE:
        st_name = _DTYPE_NAME_TO_STORAGE[dtype_override]
    if st_name not in _STORAGE_DTYPES:
        raise ValueError(f"Unknown storage dtype '{st_name}' for storage '{storage_spec.key}'")
    dtype, itemsize = _STORAGE_DTYPES[st_name]
    cache_key = (storage_spec.key, st_name)
    if cache_key in data_map:
        flat = data_map[cache_key]
    elif raw_map is not None and storage_spec.key in raw_map:
        raw = raw_map[storage_spec.key]
        if len(raw) % itemsize != 0:
            raise ValueError(
                f"Storage '{storage_spec.key}' byte length {len(raw)} not divisible by {itemsize} ({st_name})"
            )
        flat = np.frombuffer(raw, dtype=dtype)
        data_map[cache_key] = flat
    elif storage_spec.key in data_map:  # backward compat if caller passes Dict[str, np.ndarray]
        flat = data_map[storage_spec.key]  # type: ignore[index]
    else:
        raise KeyError(f"Missing tensor storage '{storage_spec.key}' in checkpoint archive")

    offset = int(storage_offset)
    size_t = tuple(int(s) for s in size)
    stride_t = tuple(int(s) for s in stride)
    if offset < 0:
        raise ValueError(f"Invalid negative storage offset {offset} for storage '{storage_spec.key}'")
    if any(s < 0 for s in size_t):
        raise ValueError(f"Invalid negative tensor shape {size_t} for storage '{storage_spec.key}'")

    if len(size_t) == 0:
        if offset >= flat.size:
            raise ValueError(
                f"Scalar storage offset {offset} out of bounds for storage '{storage_spec.key}' (size={flat.size})"
            )
        view = flat[offset : offset + 1].reshape(())
        if st_name == "BFloat16Storage" and preserve_bfloat16_as_float32:
            return _bf16_u16_to_f32(view)
        if view.dtype == np.float16:
            return view.astype(np.float32, copy=True)
        return np.array(view, copy=True)

    if any(s == 0 for s in size_t):
        out_dt = (
            np.dtype(np.float32)
            if ((st_name == "BFloat16Storage" and preserve_bfloat16_as_float32) or dtype == np.float16)
            else dtype
        )
        return np.empty(size_t, dtype=out_dt)

    if len(stride_t) != len(size_t):
        raise ValueError(
            f"Stride rank {len(stride_t)} != shape rank {len(size_t)} for storage '{storage_spec.key}'"
        )
    numel = 1
    for s in size_t:
        numel *= s
    out_bytes = numel * itemsize
    max_broadcast_bytes = 256 * 1024 * 1024
    max_tensor_bytes = 4 * 1024 * 1024 * 1024
    if out_bytes > max_tensor_bytes or (numel > flat.size and out_bytes > max_broadcast_bytes):
        raise ValueError(
            f"Refusing to materialize oversized strided tensor view "
            f"(shape={size_t}, stride={stride_t}, bytes={out_bytes}, storage_size={flat.size}) "
            f"from storage '{storage_spec.key}'"
        )
    min_idx = offset + sum((s - 1) * st for s, st in zip(size_t, stride_t) if st < 0)
    max_idx = offset + sum((s - 1) * st for s, st in zip(size_t, stride_t) if st > 0)
    if min_idx < 0 or max_idx >= flat.size:
        raise ValueError(
            f"Tensor view (offset={offset}, shape={size_t}, stride={stride_t}) "
            f"accesses index range [{min_idx}, {max_idx}] out of bounds for "
            f"storage '{storage_spec.key}' (size={flat.size})"
        )
    byte_strides = tuple(s * itemsize for s in stride_t)
    base = flat[offset:]
    view = np.lib.stride_tricks.as_strided(
        base, shape=size_t, strides=byte_strides, writeable=False
    )
    if st_name == "BFloat16Storage" and preserve_bfloat16_as_float32:
        return np.ascontiguousarray(_bf16_u16_to_f32(view))
    if view.dtype == np.float16:
        return np.ascontiguousarray(view, dtype=np.float32)
    return np.array(view, copy=True)


def _rebuild_tensor_v2(
    data_map: Dict[Tuple[str, str], np.ndarray],
    raw_map: Dict[str, bytes],
    storage: _StorageSpec,
    storage_offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
    *,
    preserve_bfloat16_as_float32: bool = True,
) -> np.ndarray:
    return _tensor_from_storage(
        storage,
        storage_offset,
        size,
        stride,
        data_map,
        raw_map=raw_map,
        preserve_bfloat16_as_float32=preserve_bfloat16_as_float32,
    )


def _rebuild_tensor_v3(
    data_map: Dict[Tuple[str, str], np.ndarray],
    raw_map: Dict[str, bytes],
    storage: _StorageSpec,
    storage_offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    dtype: Any = None,
    metadata: Any = None,
    *,
    preserve_bfloat16_as_float32: bool = True,
) -> np.ndarray:
    dt = dtype if isinstance(dtype, str) else None
    return _tensor_from_storage(
        storage,
        storage_offset,
        size,
        stride,
        data_map,
        raw_map=raw_map,
        dtype_override=dt,
        preserve_bfloat16_as_float32=preserve_bfloat16_as_float32,
    )


def _rebuild_tensor(
    data_map: Dict[Tuple[str, str], np.ndarray],
    raw_map: Dict[str, bytes],
    storage: _StorageSpec,
    storage_offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
    *,
    preserve_bfloat16_as_float32: bool = True,
) -> np.ndarray:
    return _tensor_from_storage(
        storage,
        storage_offset,
        size,
        stride,
        data_map,
        raw_map=raw_map,
        preserve_bfloat16_as_float32=preserve_bfloat16_as_float32,
    )


def _rebuild_typed_storage(*args: Any, **kwargs: Any) -> Any:
    wrap = kwargs.get("wrap_storage", args[0] if args else None)
    dt = kwargs.get("dtype", args[1] if len(args) > 1 else None)
    if isinstance(wrap, _StorageSpec) and isinstance(dt, str) and dt in _DTYPE_NAME_TO_STORAGE:
        st_name = _DTYPE_NAME_TO_STORAGE[dt]
        _np_dt, itemsize = _STORAGE_DTYPES[st_name]
        return _StorageSpec(name=st_name, key=wrap.key, location=wrap.location, numel=wrap.numel // max(itemsize, 1))
    return wrap


def _rebuild_size(*args: Any) -> Tuple[int, ...]:
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(int(x) for x in args[0])
    return tuple(int(x) for x in args)


def _rebuild_parameter(
    data: np.ndarray,
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> np.ndarray:
    return data


def _rebuild_parameter_with_state(
    data: np.ndarray,
    requires_grad: bool = False,
    backward_hooks: Any = None,
    state: Any = None,
) -> np.ndarray:
    return data


def _passthrough_identity(*args: Any, **kwargs: Any) -> Any:
    return args[0] if args else None


class _RestrictedPyTorchUnpickler(pickle.Unpickler):
    """Restricted unpickler allowing only safe container & PyTorch tensor rebuild primitives."""

    def __init__(
        self,
        fp: io.BufferedIOBase,
        data_map: Dict[Tuple[str, str], np.ndarray],
        raw_map: Dict[str, bytes],
        archive: zipfile.ZipFile,
        prefix: str,
        *,
        preserve_bfloat16_as_float32: bool = True,
    ) -> None:
        super().__init__(fp)
        self._data_map = data_map
        self._raw_map = raw_map
        self._archive = archive
        self._prefix = prefix
        self._preserve_bf16 = bool(preserve_bfloat16_as_float32)
        self._storage_cache: Dict[Tuple[str, str], _StorageSpec] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins" and name in ("dict", "list", "tuple", "set", "frozenset", "int", "float", "str", "bytes", "bool", "slice", "range"):
            import builtins
            return getattr(builtins, name)
        if module == "__builtin__" and name in ("dict", "list", "tuple", "set", "int", "float", "str", "bool"):
            import builtins
            return getattr(builtins, name)
        if module == "torch" and name in _DUMMY_STORAGE_TYPES:
            return _DUMMY_STORAGE_TYPES[name]
        if module == "torch._utils":
            if name == "_rebuild_tensor_v2":
                return lambda *args, **kwargs: _rebuild_tensor_v2(
                    self._data_map, self._raw_map, *args, preserve_bfloat16_as_float32=self._preserve_bf16, **kwargs
                )
            if name == "_rebuild_tensor_v3":
                return lambda *args, **kwargs: _rebuild_tensor_v3(
                    self._data_map, self._raw_map, *args, preserve_bfloat16_as_float32=self._preserve_bf16, **kwargs
                )
            if name == "_rebuild_tensor":
                return lambda *args, **kwargs: _rebuild_tensor(
                    self._data_map, self._raw_map, *args, preserve_bfloat16_as_float32=self._preserve_bf16, **kwargs
                )
            if name in ("_rebuild_parameter",):
                return _rebuild_parameter
            if name == "_rebuild_parameter_with_state":
                return _rebuild_parameter_with_state
            if name == "_rebuild_from_type_v2":
                return lambda func, new_type, args, state: func(*args)
        if module == "torch.nn.parameter" and name == "Parameter":
            return _rebuild_parameter
        if module == "torch.storage" and name == "UntypedStorage":
            return _DUMMY_STORAGE_TYPES["UntypedStorage"]
        if module == "torch.storage" and name == "TypedStorage":
            return _rebuild_typed_storage
        if module == "torch.storage" and name == "_load_from_bytes":
            return _passthrough_identity
        if module == "torch" and name == "Size":
            return _rebuild_size
        if module == "torch" and name in ("device", "dtype", "layout", "memory_format", "float32", "float16", "bfloat16", "float64", "int64", "int32", "int16", "int8", "uint8", "bool"):
            return name
        if module == "copyreg" and name == "_reconstructor":
            return lambda cls, base, state: {}
        raise pickle.UnpicklingError(f"Disallowed pickle global in checkpoint: {module}.{name}")

    def persistent_load(self, saved_id: Any) -> _StorageSpec:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_load id: {saved_id!r}")
        storage_type, key, location, numel = saved_id[1], str(saved_id[2]), saved_id[3], int(saved_id[4])
        if isinstance(storage_type, _DummyStorageType):
            st_name = storage_type.name
        else:
            raise pickle.UnpicklingError(f"Unsupported storage type: {storage_type!r}")
        if st_name not in _STORAGE_DTYPES:
            raise pickle.UnpicklingError(f"Unknown storage dtype: {st_name}")

        if key not in self._raw_map:
            member = f"{self._prefix}data/{key}"
            self._raw_map[key] = self._archive.read(member)

        cache_key = (key, st_name)
        spec = self._storage_cache.get(cache_key)
        if spec is None:
            spec = _StorageSpec(name=st_name, key=key, location=location, numel=numel)
            self._storage_cache[cache_key] = spec
        return spec


def load_pytorch_checkpoint_numpy(
    path: str | Path,
    *,
    preserve_bfloat16_as_float32: bool = True,
) -> Dict[str, np.ndarray]:
    """Load a PyTorch ZIP checkpoint (``.pt``/``.pth``) into a flat ``dict[str, np.ndarray]``.

    Supports ``FloatStorage``, ``HalfStorage`` (promoted to ``float32``), ``BFloat16Storage``
    (decoded to ``float32``), ``DoubleStorage``, ``LongStorage``, ``IntStorage``,
    ``ShortStorage``, ``CharStorage``, ``ByteStorage``, ``BoolStorage``, and PyTorch 2.x
    ``UntypedStorage`` / ``TypedStorage``.
    Handles top-level state dicts as well as dicts wrapped under ``state_dict``,
    ``model``, or ``weights``.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    with zipfile.ZipFile(ckpt_path, mode="r") as archive:
        names = archive.namelist()
        pkl_candidates = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_candidates:
            raise ValueError(
                f"Expected a PyTorch ZIP checkpoint containing data.pkl, got: {names[:8]}"
            )
        pkl_name = sorted(pkl_candidates, key=len)[0]
        prefix = pkl_name[: -len("data.pkl")]
        data_map: Dict[Tuple[str, str], np.ndarray] = {}
        raw_map: Dict[str, bytes] = {}
        with archive.open(pkl_name, mode="r") as fp:
            unpickler = _RestrictedPyTorchUnpickler(
                fp,
                data_map=data_map,
                raw_map=raw_map,
                archive=archive,
                prefix=prefix,
                preserve_bfloat16_as_float32=preserve_bfloat16_as_float32,
            )
            obj = unpickler.load()

    if not isinstance(obj, Mapping):
        raise ValueError(f"Expected mapping in checkpoint {ckpt_path}, got {type(obj).__name__}")

    # Unwrap standard wrapper keys if all tensor values live beneath one wrapper dict
    if not any(isinstance(v, np.ndarray) for v in obj.values()):
        for wrapper_key in ("state_dict", "model", "weights", "params"):
            sub = obj.get(wrapper_key)
            if isinstance(sub, Mapping) and any(isinstance(v, np.ndarray) for v in sub.values()):
                obj = sub
                break

    out: Dict[str, np.ndarray] = {}
    for k, v in obj.items():
        if isinstance(v, np.ndarray):
            out[str(k)] = v
    if not out:
        raise ValueError(f"No tensor arrays found in checkpoint {ckpt_path}")
    return out


def default_cache_dir(cache_dir: Optional[str | Path] = None) -> Path:
    """Resolve the local model cache directory."""
    if cache_dir is not None:
        root = Path(cache_dir)
    else:
        env = os.environ.get("PALLAX_CACHE_DIR")
        root = Path(env) if env else Path.home() / ".cache" / "pallax" / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


@contextlib.contextmanager
def _atomic_temp_file(dest: Path, *, suffix: str = ".tmp") -> Iterator[Tuple[BinaryIO, Path]]:
    """Open a unique sibling temp file and atomically replace ``dest`` on clean exit."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=suffix, dir=str(dest.parent))
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fout:
            fd = -1
            yield fout, tmp_path
            fout.flush()
        os.replace(tmp_path, dest)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def download_cached_file(
    url: str,
    dest: str | Path,
    *,
    min_bytes: int = 1024,
    timeout_s: float = 300.0,
) -> Path:
    """Atomically download ``url`` to ``dest`` (using unique temp file + ``os.replace``) if absent."""
    dest_path = Path(dest)
    if dest_path.is_file() and dest_path.stat().st_size >= min_bytes:
        return dest_path

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "pallax-downloader/1.0"},
    )
    chunk_size = 4 * 1024 * 1024
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        with _atomic_temp_file(dest_path, suffix=".part") as (fout, tmp_path):
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total is not None and total.isdigit() else 0
            downloaded = 0
            next_log = 64 * 1024 * 1024
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fout.write(chunk)
                downloaded += len(chunk)
                if total_bytes >= 64 * 1024 * 1024 and downloaded >= next_log:
                    pct = 100.0 * downloaded / total_bytes
                    print(
                        f"[Pallax download] {dest_path.name}: "
                        f"{downloaded / (1024**2):.0f}/{total_bytes / (1024**2):.0f} MiB ({pct:.1f}%)"
                    )
                    next_log += 64 * 1024 * 1024
            fout.flush()
            if total_bytes > 0 and downloaded != total_bytes:
                raise RuntimeError(
                    f"Incomplete download ({downloaded} != {total_bytes} bytes): {url}"
                )
            file_sz = tmp_path.stat().st_size
            if file_sz < min_bytes:
                raise RuntimeError(
                    f"Downloaded file too small ({file_sz} < {min_bytes} bytes): {url}"
                )
    return dest_path


_SAFETENSORS_DTYPES: Dict[str, Tuple[np.dtype, int]] = {
    "F32": (np.dtype("<f4"), 4),
    "F16": (np.dtype("<f2"), 2),
    "BF16": (np.dtype("<u2"), 2),
    "F64": (np.dtype("<f8"), 8),
    "I64": (np.dtype("<i8"), 8),
    "I32": (np.dtype("<i4"), 4),
    "I16": (np.dtype("<i2"), 2),
    "I8": (np.dtype("i1"), 1),
    "U8": (np.dtype("u1"), 1),
    "BOOL": (np.dtype("bool"), 1),
}

_NUMPY_TO_SAFETENSORS: Dict[str, str] = {
    "float32": "F32",
    "float16": "F16",
    "float64": "F64",
    "int64": "I64",
    "int32": "I32",
    "int16": "I16",
    "int8": "I8",
    "uint8": "U8",
    "bool": "BOOL",
}


def load_safetensors_numpy(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a ``.safetensors`` file into a dict of NumPy arrays via ``mmap`` (zero extra deps).

    ``BF16`` and ``F16`` tensors are decoded directly to ``float32`` for numerical
    safety during ViT weight conversion.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {p}")
    total_len = p.stat().st_size
    if total_len < 8:
        raise ValueError(f"Invalid safetensors file (too short): {p}")

    tensors: Dict[str, np.ndarray] = {}
    with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        header_len = struct.unpack_from("<Q", mm, 0)[0]
        data_start = 8 + int(header_len)
        if data_start > total_len:
            raise ValueError(f"Invalid safetensors header length {header_len} in {p}")
        header = json.loads(mm[8:data_start].decode("utf-8"))
        with memoryview(mm) as mv:
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                dtype_code = str(meta["dtype"])
                if dtype_code not in _SAFETENSORS_DTYPES:
                    raise ValueError(f"Unsupported safetensors dtype '{dtype_code}' for tensor '{key}'")
                np_dt, elem_size = _SAFETENSORS_DTYPES[dtype_code]
                shape = tuple(int(s) for s in meta["shape"])
                if any(s < 0 for s in shape):
                    raise ValueError(f"Negative dimension in shape {shape} for tensor '{key}' in {p}")
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                if start < 0 or end < start or data_start + end > total_len:
                    raise ValueError(
                        f"Out-of-bounds data_offsets [{start}, {end}] for tensor '{key}' in {p} "
                        f"(data_start={data_start}, file_size={total_len})"
                    )
                count = 1
                for s in shape:
                    count *= s
                if end - start != count * elem_size:
                    raise ValueError(f"Byte-length mismatch for tensor '{key}' in {p}")
                with mv[data_start + start : data_start + end] as buf:
                    view = np.frombuffer(buf, dtype=np_dt).reshape(shape)
                    if dtype_code == "BF16":
                        arr = _bf16_u16_to_f32(view)
                    elif dtype_code == "F16":
                        arr = view.astype(np.float32, copy=True)
                    else:
                        arr = view.copy()
                    del view
                tensors[key] = arr
    return tensors


def save_safetensors_numpy(
    tensors: Dict[str, np.ndarray],
    path: str | Path,
    *,
    dtypes: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a dict of NumPy arrays to a ``.safetensors`` file.

    ``dtypes`` optionally overrides per-key storage format (e.g. ``{"k": "BF16"}``).
    """
    out = Path(path)
    header: Dict[str, object] = {}
    chunks: List[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.asarray(tensors[key])
        target_code = dtypes.get(key) if dtypes else None
        if target_code is not None and target_code not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype override '{target_code}' for tensor '{key}'")
        if target_code == "BF16":
            f32 = np.ascontiguousarray(arr, dtype="<f4")
            raw_bytes = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
            st_code = "BF16"
        elif target_code == "F16":
            raw_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
            st_code = "F16"
        else:
            st_code = target_code or _NUMPY_TO_SAFETENSORS.get(str(arr.dtype))
            if st_code is None:
                arr = arr.astype("<f4")
                st_code = "F32"
            np_dt, _ = _SAFETENSORS_DTYPES[st_code]
            raw_bytes = np.ascontiguousarray(arr, dtype=np_dt).tobytes()
        end = offset + len(raw_bytes)
        header[key] = {
            "dtype": st_code,
            "shape": [int(s) for s in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with _atomic_temp_file(out, suffix=".tmp") as (f, _tmp):
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)
    return out


class _StripAuthCrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip ``Authorization`` headers when following cross-host redirects (e.g. HF -> S3/CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc.lower()
            new_host = urllib.parse.urlsplit(newurl).netloc.lower()
            if old_host != new_host:
                for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                    for hkey in list(hdr_dict.keys()):
                        if hkey.lower() == "authorization":
                            del hdr_dict[hkey]
        return new_req


_HF_OPENER = urllib.request.build_opener(_StripAuthCrossHostRedirectHandler())


def _safe_shard_path(model_dir: Path, shard: str) -> Path:
    """Resolve a shard path inside ``model_dir`` and block path traversal escapes."""
    root = model_dir.resolve()
    target = (model_dir / shard).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe shard path '{shard}' escapes model directory {model_dir}")
    return target


def _resolve_hf_token(hf_token: Optional[str] = None) -> Optional[str]:
    if hf_token:
        return hf_token.strip()
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if tok_path.is_file():
        val = tok_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return None


def _download_hf_file(
    repo_id: str,
    filename: str,
    dest: Path,
    token: Optional[str],
    *,
    user_agent: str = "pallax/1.0",
) -> bool:
    """Download one file from HuggingFace Hub atomically. Returns False on HTTP 404."""
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": user_agent}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with _HF_OPENER.open(req, timeout=180) as resp:
            with _atomic_temp_file(dest, suffix=".tmp") as (f, _tmp):
                total = resp.headers.get("Content-Length")
                total_bytes = int(total) if total is not None and total.isdigit() else 0
                downloaded = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                if downloaded == 0:
                    raise RuntimeError(f"Empty response (0 bytes) downloading '{repo_id}/{filename}'")
                if total_bytes > 0 and downloaded != total_bytes:
                    raise RuntimeError(
                        f"Incomplete download ({downloaded} != {total_bytes} bytes) for '{repo_id}/{filename}'"
                    )
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        if e.code in (401, 403):
            raise RuntimeError(
                f"Access denied (HTTP {e.code}) downloading '{repo_id}/{filename}'. "
                "This model may be gated — set the HF_TOKEN environment variable or pass "
                "hf_token=... after accepting the model license on HuggingFace."
            ) from e
        raise RuntimeError(f"Failed downloading '{repo_id}/{filename}': HTTP {e.code}") from e


def download_hf_safetensors_model(
    model_name: str,
    cache_dir: Optional[str | Path] = None,
    hf_token: Optional[str] = None,
    *,
    repo_resolver: Optional[Callable[[str], str]] = None,
    user_agent: str = "pallax/1.0",
) -> Tuple[dict, Path]:
    """Resolve and cache a HuggingFace model directory containing ``config.json`` + safetensors."""
    local_path = Path(model_name)
    if local_path.is_dir():
        cfg_path = local_path / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in local model directory: {local_path}")
        return json.loads(cfg_path.read_text(encoding="utf-8")), local_path

    repo_id = repo_resolver(model_name) if repo_resolver is not None else model_name
    root = Path(
        cache_dir
        or os.environ.get("PALLAX_CACHE_DIR")
        or (Path.home() / ".cache" / "pallax" / "hf")
    )
    model_dir = root / repo_id.replace("/", "--")
    token = _resolve_hf_token(hf_token)

    cfg_path = model_dir / "config.json"
    if not _download_hf_file(repo_id, "config.json", cfg_path, token, user_agent=user_agent):
        raise FileNotFoundError(f"Could not find config.json in HuggingFace repo '{repo_id}'")

    st_path = model_dir / "model.safetensors"
    idx_path = model_dir / "model.safetensors.index.json"
    has_single = st_path.is_file() and st_path.stat().st_size > 0
    has_index = idx_path.is_file() and idx_path.stat().st_size > 0

    if not has_single:
        need_shards = has_index
        if not has_index:
            ok_single = _download_hf_file(repo_id, "model.safetensors", st_path, token, user_agent=user_agent)
            if not ok_single:
                if not _download_hf_file(
                    repo_id, "model.safetensors.index.json", idx_path, token, user_agent=user_agent
                ):
                    raise FileNotFoundError(
                        f"Neither model.safetensors nor model.safetensors.index.json found in '{repo_id}'"
                    )
                need_shards = True
        if need_shards:
            index = json.loads(idx_path.read_text(encoding="utf-8"))
            shards = sorted(set(index.get("weight_map", {}).values()))
            if not shards:
                raise ValueError(f"Empty weight_map in {idx_path}")
            for shard in shards:
                shard_dest = _safe_shard_path(model_dir, shard)
                if not _download_hf_file(repo_id, shard, shard_dest, token, user_agent=user_agent):
                    raise FileNotFoundError(f"Missing shard '{shard}' referenced by {idx_path}")

    return json.loads(cfg_path.read_text(encoding="utf-8")), model_dir


def load_model_dir_tensors(model_dir: Path) -> Dict[str, np.ndarray]:
    """Load single or sharded safetensors weights from ``model_dir``."""
    single = model_dir / "model.safetensors"
    if single.is_file() and single.stat().st_size > 0:
        return load_safetensors_numpy(single)
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        index = json.loads(idx_path.read_text(encoding="utf-8"))
        shards = sorted(set(index.get("weight_map", {}).values()))
        if not shards:
            raise ValueError(f"Empty weight_map in {idx_path}")
        tensors: Dict[str, np.ndarray] = {}
        for shard in shards:
            tensors.update(load_safetensors_numpy(_safe_shard_path(model_dir, shard)))
        return tensors
    raise FileNotFoundError(f"No safetensors weights found in {model_dir}")


__all__ = [
    "default_cache_dir",
    "download_cached_file",
    "download_hf_safetensors_model",
    "load_model_dir_tensors",
    "load_pytorch_checkpoint_numpy",
    "load_safetensors_numpy",
    "save_safetensors_numpy",
]

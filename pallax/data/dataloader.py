"""Default high-throughput Google Grain + OpenCV data loading pipeline for Pallax.

Replaces single-threaded Pillow decoding with:
  1. **OpenCV (``cv2.imdecode`` / ``cv2.resize`` / ``cv2.cvtColor``)** as the default
     SIMD C++ image & mask decoder (releases the Python GIL, 2-4x faster than Pillow,
     with seamless fallback to Pillow for exotic formats or minimal installs).
  2. **Google Grain (``grain.MapDataset`` -> ``to_iter_dataset(ReadOptions)`` ->
     optional ``mp_prefetch(MultiprocessingOptions)``)** as the default deterministic,
     multi-threaded / multi-process prefetching & multi-host sharding data loader.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Iterator, Optional, Sequence, Tuple
import warnings

import numpy as np
from PIL import Image, ImageOps

from pallax.config import DataLoaderConfig
from pallax.data.exif import ExifMetadata, parse_exif_metadata

import importlib.util as _importlib_util

try:
    import cv2  # type: ignore

    _HAS_OPENCV = True
except ImportError:  # pragma: no cover
    cv2 = None
    _HAS_OPENCV = False

_GRAIN_MOD = None
_GRAIN_CHECKED = False


def _get_grain():
    """Lazily import Google Grain (avoids ~270 ms import cost on threaded OpenCV paths)."""
    global _GRAIN_MOD, _GRAIN_CHECKED
    if not _GRAIN_CHECKED:
        _GRAIN_CHECKED = True
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    module=r"orbax\.checkpoint\..*",
                )
                import grain as _grain_mod  # type: ignore

            if hasattr(_grain_mod, "MapDataset") and hasattr(_grain_mod, "ReadOptions"):
                _GRAIN_MOD = _grain_mod
        except ImportError:  # pragma: no cover
            _GRAIN_MOD = None
    return _GRAIN_MOD


@lru_cache(maxsize=1)
def has_opencv() -> bool:
    """Return True if OpenCV (``cv2``) is available for fast SIMD image decoding."""
    return _HAS_OPENCV


@lru_cache(maxsize=1)
def has_grain() -> bool:
    """Return True if Google Grain (``grain.MapDataset`` / ``ReadOptions``) is available."""
    if _GRAIN_CHECKED:
        return _GRAIN_MOD is not None
    return _importlib_util.find_spec("grain") is not None


@dataclass
class FeatureImageSample:
    """Decoded image sample yielded by Grain + OpenCV for Stage 1 (SIFT / ALIKED)."""

    image_id: int
    path: Path
    name: str
    gray: Optional[np.ndarray]  # (H, W) float32 in [0, 1] when return_gray=True, else None
    rgb: np.ndarray  # (H, W, 3) uint8
    orig_w: int
    orig_h: int
    scale_x: float
    scale_y: float
    exif: Optional[ExifMetadata] = None
    mask: Optional[np.ndarray] = None


@dataclass
class UndistortImageSample:
    """Decoded full-resolution RGB sample yielded by Grain + OpenCV for Stage 5 undistortion."""

    image_id: int
    name: str
    rgb: np.ndarray  # (H, W, 3) uint8


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def image_name_resolver(by_name: dict):
    """Resolve exact paths first. A basename alone must identify a single image."""
    by_base = {}
    for name in by_name:
        base = Path(name).name
        by_base[base] = name if base not in by_base else None

    def resolve(name: str):
        if name in by_name:
            return by_name[name]
        base = Path(name).name
        if base not in by_base:
            return None
        if by_base[base] is None:
            raise ValueError(f"Ambiguous image name {name!r}. Use a path relative to the image directory.")
        return by_name[by_base[base]]

    return resolve


def list_image_paths(
    root: Path, names: Optional[Sequence[str]] = None, *, mask_dir: Optional[str | Path] = None,
) -> list[Path]:
    excluded = Path(mask_dir).resolve() if mask_dir else None
    if excluded is not None and not excluded.is_relative_to(root.resolve()):
        excluded = None
    paths = sorted(
        p for p in root.rglob("*")
        if not p.name.startswith("._")
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.is_file()
        and (excluded is None or not p.resolve().is_relative_to(excluded))
    )
    if names is None:
        return paths
    resolve = image_name_resolver({p.relative_to(root).as_posix(): p for p in paths})
    return sorted({p for n in names if (p := resolve(n.strip())) is not None})


def _resolve_mask_path(mask_dir: Optional[Path], image_name: str) -> Optional[Path]:
    if mask_dir is None:
        return None
    cands = (
        mask_dir / f"{image_name}.png",
        mask_dir / image_name,
        mask_dir / Path(image_name).with_suffix(".png"),
        mask_dir / f"{Path(image_name).name}.png",
        mask_dir / Path(image_name).name,
        mask_dir / f"{Path(image_name).stem}.png",
    )
    for p in cands:
        if p.exists() and p.is_file():
            return p
    return None


def decode_mask_opencv(
    mask_path: str | Path,
    target_wh: Optional[Tuple[int, int]] = None,
    *,
    use_opencv: bool = True,
    ignore_exif_orientation: bool = True,
) -> np.ndarray:
    """Decode a single-channel uint8 mask using OpenCV (default) with Pillow fallback."""
    p = Path(mask_path)
    arr: Optional[np.ndarray] = None
    if use_opencv and _HAS_OPENCV:
        try:
            buf = np.fromfile(str(p), dtype=np.uint8)
            if buf.size > 0:
                flags = int(cv2.IMREAD_GRAYSCALE)
                if ignore_exif_orientation and hasattr(cv2, "IMREAD_IGNORE_ORIENTATION"):
                    flags |= int(cv2.IMREAD_IGNORE_ORIENTATION)
                arr = cv2.imdecode(buf, flags)
                if arr is not None and arr.size > 0 and target_wh is not None:
                    tw, th = int(target_wh[0]), int(target_wh[1])
                    if arr.shape[1] != tw or arr.shape[0] != th:
                        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_NEAREST)
                elif arr is not None and arr.size == 0:
                    arr = None
        except Exception:
            arr = None

    if arr is None:
        try:
            with Image.open(p) as mim:
                if not ignore_exif_orientation:
                    mim = ImageOps.exif_transpose(mim)
                m = mim.convert("L")
                if target_wh is not None and m.size != (int(target_wh[0]), int(target_wh[1])):
                    m = m.resize((int(target_wh[0]), int(target_wh[1])), resample=Image.Resampling.NEAREST)
                arr = np.asarray(m, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Failed to decode mask image {p}: {exc}") from exc
    if arr.size == 0:
        raise ValueError(f"Decoded empty mask image: {p}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _read_jpeg_dimensions(buf: bytes | memoryview) -> Optional[Tuple[int, int]]:
    """Parse raw JPEG SOF header dimensions ``(width, height)`` in ~3 us without decoding."""
    n = len(buf)
    if n < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    pos = 2
    while pos + 1 < n:
        while pos < n and buf[pos] != 0xFF:
            pos += 1
        while pos < n and buf[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = buf[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI / SOS
            return None
        if marker == 0x01 or (0xD0 <= marker <= 0xD8):
            continue
        if pos + 2 > n:
            return None
        seg_len = (buf[pos] << 8) | buf[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return None
        if marker in (
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        ):
            if seg_len >= 7:
                h = (buf[pos + 3] << 8) | buf[pos + 4]
                w = (buf[pos + 5] << 8) | buf[pos + 6]
                if w > 0 and h > 0:
                    return int(w), int(h)
            return None
        pos += seg_len
    return None


def _pillow_to_rgb_u8(im: Image.Image) -> Image.Image:
    """Convert any Pillow image (including 16-bit ``I;16``/``I``) to 8-bit RGB without clipping."""
    if im.mode.startswith("I;16") or im.mode == "I":
        arr = np.asarray(im, dtype=np.float32)
        scale = (255.0 / 65535.0) if (im.mode.startswith("I;16") or float(arr.max(initial=0.0)) > 255.5) else 1.0
        u8 = np.clip(np.rint(arr * scale), 0.0, 255.0).astype(np.uint8)
        if u8.ndim == 2:
            rgb_u8 = np.repeat(u8[:, :, None], 3, axis=-1)
        else:
            rgb_u8 = u8[..., :3]
        return Image.fromarray(rgb_u8, mode="RGB")
    if im.mode == "F":
        arr = np.nan_to_num(np.asarray(im, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if float(arr.max(initial=0.0)) <= 1.5:
            arr = arr * 255.0
        u8 = np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(np.repeat(u8[:, :, None], 3, axis=-1), mode="RGB")
    return im.convert("RGB")


def decode_image_opencv(
    image_path: str | Path,
    max_image_size: int = 1600,
    *,
    return_gray: bool = True,
    ignore_exif_orientation: bool = True,
    use_opencv: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray, int, int, float, float]:
    """Decode image via OpenCV (default, GIL-free C++ SIMD) with automatic Pillow fallback.

    Uses libjpeg-turbo DCT-domain 1/2 and 1/4 reduced decoding whenever ``max_image_size``
    is well below the raw JPEG dimensions (preserving exact original ``(orig_w, orig_h)``).
    Returns ``(gray_f32_or_none, rgb_u8, orig_w, orig_h, scale_x, scale_y)``.
    """
    p = Path(image_path)
    rgb: Optional[np.ndarray] = None
    orig_w = 0
    orig_h = 0

    if use_opencv and _HAS_OPENCV:
        try:
            buf = np.fromfile(str(p), dtype=np.uint8)
        except OSError:
            buf = np.empty((0,), dtype=np.uint8)
        if buf.size > 0:
            flags = int(cv2.IMREAD_COLOR)
            jpeg_wh: Optional[Tuple[int, int]] = None
            used_reduced = False
            if max_image_size > 0 and ignore_exif_orientation:
                jpeg_wh = _read_jpeg_dimensions(memoryview(buf))
                if jpeg_wh is not None:
                    jw, jh = jpeg_wh
                    jmax = max(jw, jh)
                    jmin = min(jw, jh)
                    if (
                        jmax >= 4 * max_image_size
                        and jmin >= 64
                        and hasattr(cv2, "IMREAD_REDUCED_COLOR_4")
                    ):
                        flags = int(cv2.IMREAD_REDUCED_COLOR_4)
                        used_reduced = True
                    elif (
                        jmax >= 2 * max_image_size
                        and jmin >= 32
                        and hasattr(cv2, "IMREAD_REDUCED_COLOR_2")
                    ):
                        flags = int(cv2.IMREAD_REDUCED_COLOR_2)
                        used_reduced = True
            if ignore_exif_orientation and hasattr(cv2, "IMREAD_IGNORE_ORIENTATION"):
                flags |= int(cv2.IMREAD_IGNORE_ORIENTATION)
            try:
                bgr = cv2.imdecode(buf, flags)
            except Exception:
                bgr = None
            if bgr is not None and bgr.size > 0 and bgr.shape[0] > 0 and bgr.shape[1] > 0:
                if used_reduced and jpeg_wh is not None:
                    orig_w, orig_h = jpeg_wh
                else:
                    orig_h, orig_w = int(bgr.shape[0]), int(bgr.shape[1])
                max_dim = max(orig_w, orig_h)
                if max_image_size > 0 and max_dim > max_image_size:
                    ratio = max_image_size / float(max_dim)
                    new_w = max(16, int(round(orig_w * ratio)))
                    new_h = max(16, int(round(orig_h * ratio)))
                    if int(bgr.shape[1]) != new_w or int(bgr.shape[0]) != new_h:
                        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                gray: Optional[np.ndarray] = None
                if return_gray:
                    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                    gray = gray_u8.astype(np.float32) * np.float32(1.0 / 255.0)
                h, w = int(rgb.shape[0]), int(rgb.shape[1])
                return gray, np.ascontiguousarray(rgb, dtype=np.uint8), orig_w, orig_h, orig_w / float(w), orig_h / float(h)

    # Automatic Pillow fallback (only if OpenCV is absent or cannot decode an exotic format)
    try:
        with Image.open(p) as im:
            if not ignore_exif_orientation:
                im = ImageOps.exif_transpose(im)
            im_rgb = _pillow_to_rgb_u8(im)
            orig_w, orig_h = im_rgb.size
            if orig_w <= 0 or orig_h <= 0:
                raise ValueError(f"Decoded empty image dimensions ({orig_w}x{orig_h}) for {p}")
            max_dim = max(orig_w, orig_h)
            if max_image_size > 0 and max_dim > max_image_size:
                ratio = max_image_size / float(max_dim)
                new_w = max(16, int(round(orig_w * ratio)))
                new_h = max(16, int(round(orig_h * ratio)))
                im_rgb = im_rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
            rgb = np.asarray(im_rgb, dtype=np.uint8)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decode image {p}: {exc}") from exc
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Decoded empty image {p}")
    gray = None
    if return_gray:
        gray = (
            0.299 * rgb[:, :, 0].astype(np.float32)
            + 0.587 * rgb[:, :, 1].astype(np.float32)
            + 0.114 * rgb[:, :, 2].astype(np.float32)
        ) / 255.0
    return gray, np.ascontiguousarray(rgb, dtype=np.uint8), orig_w, orig_h, orig_w / float(w), orig_h / float(h)


# ---------------------------------------------------------------------------
# Picklable Top-Level Grain Transform Callables (CPU-only, zero JAX imports!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FeatureDecodeTransform:
    """Stateless picklable transform for Grain MapDataset -> FeatureImageSample."""

    max_image_size: int
    mask_dir: Optional[str]
    parse_exif: bool
    use_opencv: bool
    ignore_exif_orientation: bool
    return_gray: bool = True

    def __call__(self, item: Tuple[int, str, str]) -> FeatureImageSample:
        iid, name, path_str = item
        p = Path(path_str)
        gray, rgb, orig_w, orig_h, sx, sy = decode_image_opencv(
            p,
            max_image_size=self.max_image_size,
            return_gray=self.return_gray,
            ignore_exif_orientation=self.ignore_exif_orientation,
            use_opencv=self.use_opencv,
        )
        if self.return_gray:
            assert gray is not None
        exif = parse_exif_metadata(str(p), orig_w, orig_h) if self.parse_exif else None
        mask_arr: Optional[np.ndarray] = None
        if self.mask_dir is not None:
            mp = _resolve_mask_path(Path(self.mask_dir), name)
            if mp is not None:
                mask_arr = decode_mask_opencv(
                    mp,
                    use_opencv=self.use_opencv,
                    ignore_exif_orientation=self.ignore_exif_orientation,
                )
        return FeatureImageSample(
            image_id=iid,
            path=p,
            name=name,
            gray=gray,
            rgb=rgb,
            orig_w=orig_w,
            orig_h=orig_h,
            scale_x=sx,
            scale_y=sy,
            exif=exif,
            mask=mask_arr,
        )


@dataclass(frozen=True)
class _UndistortDecodeTransform:
    """Stateless picklable transform for Grain MapDataset -> UndistortImageSample."""

    use_opencv: bool
    ignore_exif_orientation: bool
    decode_max_size: int = 0

    def __call__(self, item: Tuple[int, str, str]) -> UndistortImageSample:
        iid, name, path_str = item
        _gray, rgb, _ow, _oh, _sx, _sy = decode_image_opencv(
            path_str,
            max_image_size=int(self.decode_max_size),
            return_gray=False,
            ignore_exif_orientation=self.ignore_exif_orientation,
            use_opencv=self.use_opencv,
        )
        return UndistortImageSample(image_id=iid, name=name, rgb=rgb)


def _validate_loader_config(cfg: DataLoaderConfig) -> Tuple[str, str, int, int]:
    backend = str(cfg.backend).strip().lower()
    if backend not in ("grain", "sequential"):
        raise ValueError(f"Unknown dataloader backend '{cfg.backend}'. Expected 'grain' or 'sequential'")
    decoder = str(cfg.image_decoder).strip().lower()
    if decoder not in ("opencv", "pillow", "nvimgcodec", "gpu", "auto"):
        raise ValueError(
            f"Unknown image_decoder '{cfg.image_decoder}'. "
            "Expected 'opencv', 'pillow', 'nvimgcodec', 'gpu', or 'auto'"
        )
    shard_cnt = int(cfg.shard_count)
    shard_idx = int(cfg.shard_index)
    if shard_cnt < 1:
        raise ValueError(f"Invalid shard_count={shard_cnt}; must be >= 1")
    if shard_idx < 0 or shard_idx >= shard_cnt:
        raise ValueError(f"Invalid shard_index={shard_idx} for shard_count={shard_cnt}")
    return backend, decoder, shard_cnt, shard_idx


def _should_use_gpu_decoder(decoder: str) -> bool:
    """Return True if the requested image_decoder should use the nvImageCodec GPU batch path."""
    if decoder not in ("nvimgcodec", "gpu", "auto"):
        return False
    from pallax.data.gpu_decode import gpu_hardware_decode_available

    return gpu_hardware_decode_available()


def _resolve_mp_workers(num_items: int, cfg: DataLoaderConfig, decoder: str) -> int:
    if cfg.mp_num_workers > 0:
        return int(cfg.mp_num_workers)
    if cfg.mp_num_workers == 0:
        return 0
    # Auto mode (-1): OpenCV releases the GIL in C++, so Grain ReadOptions threads
    # run truly parallel with zero process-spawn latency and zero IPC array pickling.
    # Only spawn mp_prefetch automatically when falling back to GIL-bound Pillow decoding.
    if decoder != "pillow" and _HAS_OPENCV:
        return 0
    if num_items >= int(cfg.mp_min_images):
        cpus = os.cpu_count() or 2
        return max(2, min(8, cpus))
    return 0


def _iter_via_grain(
    records: Sequence,
    transform,
    cfg: DataLoaderConfig,
):
    """Stream deterministic prefetched records via threads (zero Grain import) or Grain mp_prefetch."""
    backend, decoder, shard_cnt, shard_idx = _validate_loader_config(cfg)
    n_total = len(records)
    if n_total == 0:
        return

    sliced = records[shard_idx::shard_cnt] if shard_cnt > 1 else records
    n_local = len(sliced)
    if n_local == 0:
        return

    if backend != "grain":
        for rec in sliced:
            yield transform(rec)
        return

    n_threads = max(1, min(int(cfg.num_threads), n_local))
    buf_size = max(1, min(int(cfg.prefetch_buffer_size), n_local))
    n_workers = _resolve_mp_workers(n_local, cfg, decoder)

    # Fast deterministic multi-threaded sliding-window prefetcher (avoids ~270 ms Grain/Orbax import
    # on the default OpenCV GIL-free path while preserving exact order, sharding, and buffer bounds).
    if n_workers <= 0:
        if n_threads <= 1 or n_local <= 1:
            for rec in sliced:
                yield transform(rec)
            return
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="pallax_decode") as pool:
            q = deque()
            it_rec = iter(sliced)
            for _ in range(buf_size):
                try:
                    q.append(pool.submit(transform, next(it_rec)))
                except StopIteration:
                    break
            while q:
                fut = q.popleft()
                try:
                    nxt = next(it_rec)
                    q.append(pool.submit(transform, nxt))
                except StopIteration:
                    pass
                yield fut.result()
        return

    grain_mod = _get_grain()
    if grain_mod is None:
        for rec in sliced:
            yield transform(rec)
        return

    ds = grain_mod.MapDataset.source(list(records))
    if shard_cnt > 1:
        ds = ds[shard_idx::shard_cnt]
    ds = ds.map(transform)

    iter_ds = ds.to_iter_dataset(
        grain_mod.ReadOptions(num_threads=n_threads, prefetch_buffer_size=buf_size)
    )
    iter_ds = iter_ds.mp_prefetch(
        grain_mod.MultiprocessingOptions(
            num_workers=min(n_workers, n_local),
            per_worker_buffer_size=max(1, int(cfg.mp_per_worker_buffer_size)),
        )
    )

    it = iter(iter_ds)
    try:
        for sample in it:
            yield sample
    finally:
        if hasattr(it, "close"):
            it.close()


def iter_feature_images(
    image_paths: Sequence[str | Path],
    *,
    max_image_size: int = 1600,
    image_root: Optional[str | Path] = None,
    mask_dir: Optional[str | Path] = None,
    parse_exif: bool = True,
    return_gray: bool = True,
    start_image_id: int = 1,
    config: Optional[DataLoaderConfig] = None,
) -> Iterator[FeatureImageSample]:
    """Stream decoded grayscale/RGB images, EXIF metadata & optional masks via Grain/OpenCV or nvImageCodec GPU."""
    cfg = config or DataLoaderConfig()
    _, decoder, shard_cnt, shard_idx = _validate_loader_config(cfg)
    records = [
        (start_image_id + idx, p.relative_to(image_root).as_posix() if image_root is not None else p.name, str(p))
        for idx, p in enumerate(map(Path, image_paths))
    ]
    if _should_use_gpu_decoder(decoder):
        from pallax.data.gpu_decode import decode_images_gpu_batch

        sliced = records[shard_idx::shard_cnt] if shard_cnt > 1 else records
        batch_size = max(1, min(16, int(cfg.prefetch_buffer_size)))
        mask_root = Path(mask_dir) if mask_dir is not None else None
        for start in range(0, len(sliced), batch_size):
            chunk = sliced[start : start + batch_size]
            decoded = decode_images_gpu_batch(
                [c[2] for c in chunk],
                max_image_size=int(max_image_size),
                return_gray=bool(return_gray),
                ignore_exif_orientation=bool(cfg.ignore_exif_orientation),
                to_host_numpy=True,
            )
            for (iid, name, path_str), (gray, rgb, orig_w, orig_h, sx, sy) in zip(chunk, decoded):
                p = Path(path_str)
                exif = parse_exif_metadata(path_str, orig_w, orig_h) if parse_exif else None
                mask_arr: Optional[np.ndarray] = None
                if mask_root is not None:
                    mp = _resolve_mask_path(mask_root, name)
                    if mp is not None:
                        mask_arr = decode_mask_opencv(
                            mp,
                            use_opencv=True,
                            ignore_exif_orientation=bool(cfg.ignore_exif_orientation),
                        )
                yield FeatureImageSample(
                    image_id=iid,
                    path=p,
                    name=name,
                    gray=gray,
                    rgb=rgb,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    scale_x=sx,
                    scale_y=sy,
                    exif=exif,
                    mask=mask_arr,
                )
        return

    transform = _FeatureDecodeTransform(
        max_image_size=int(max_image_size),
        mask_dir=str(Path(mask_dir)) if mask_dir is not None else None,
        parse_exif=bool(parse_exif),
        use_opencv=(decoder != "pillow"),
        ignore_exif_orientation=bool(cfg.ignore_exif_orientation),
        return_gray=bool(return_gray),
    )
    yield from _iter_via_grain(records, transform, cfg)


def iter_undistort_images(
    image_items: Sequence[Tuple[int, str, str | Path]],
    *,
    decode_max_size: int = 0,
    config: Optional[DataLoaderConfig] = None,
) -> Iterator[UndistortImageSample]:
    """Stream RGB images for Stage 5 undistortion via Grain/OpenCV or nvImageCodec GPU."""
    cfg = config or DataLoaderConfig()
    _, decoder, shard_cnt, shard_idx = _validate_loader_config(cfg)
    records = [(int(iid), str(name), str(Path(path))) for iid, name, path in image_items]
    if _should_use_gpu_decoder(decoder):
        from pallax.data.gpu_decode import decode_images_gpu_batch

        sliced = records[shard_idx::shard_cnt] if shard_cnt > 1 else records
        batch_size = max(1, min(16, int(cfg.prefetch_buffer_size)))
        for start in range(0, len(sliced), batch_size):
            chunk = sliced[start : start + batch_size]
            decoded = decode_images_gpu_batch(
                [c[2] for c in chunk],
                max_image_size=int(decode_max_size),
                return_gray=False,
                ignore_exif_orientation=bool(cfg.ignore_exif_orientation),
                to_host_numpy=True,
            )
            for (iid, name, _path_str), (_gray, rgb, _ow, _oh, _sx, _sy) in zip(chunk, decoded):
                yield UndistortImageSample(image_id=iid, name=name, rgb=rgb)
        return

    transform = _UndistortDecodeTransform(
        use_opencv=(decoder != "pillow"),
        ignore_exif_orientation=bool(cfg.ignore_exif_orientation),
        decode_max_size=int(decode_max_size),
    )
    yield from _iter_via_grain(records, transform, cfg)

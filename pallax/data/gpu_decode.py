"""Optional GPU hardware image decoding & resize via NVIDIA ``nvImageCodec`` / ``nvJPEG`` + JAX DLPack.

Accelerates JPEG/PNG/WebP/TIFF ingestion on high-resolution datasets by decoding
bitstreams directly into CUDA VRAM via hardware ``nvJPEG`` / ``nvImageCodec`` engines,
bridging zero-copy into JAX via ``jax.dlpack.from_dlpack``, and performing on-GPU
bilinear/area resize and BT.601 grayscale conversion.

Zero hard dependency: when ``nvidia-nvimgcodec`` is not installed or a particular
image format cannot be hardware-decoded, gracefully falls back to Pallax's GIL-free
multi-threaded OpenCV / libjpeg-turbo DCT decoder.
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


@lru_cache(maxsize=1)
def has_nvimgcodec() -> bool:
    """Return True if ``nvidia.nvimgcodec`` is installed and loadable."""
    try:
        if importlib.util.find_spec("nvidia") is None:
            return False
        if importlib.util.find_spec("nvidia.nvimgcodec") is None:
            return False
        from nvidia import nvimgcodec  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def gpu_hardware_decode_available() -> bool:
    """Return True when both ``nvidia.nvimgcodec`` and a JAX CUDA GPU backend are active."""
    if not has_nvimgcodec():
        return False
    from pallax.kernels.runtime import is_gpu_backend

    return is_gpu_backend()


@lru_cache(maxsize=4)
def _get_nvimgcodec_decoder(max_num_cpu_threads: int = 4) -> Any:
    """Return a cached reusable ``nvidia.nvimgcodec.Decoder`` instance."""
    from nvidia import nvimgcodec  # type: ignore

    return nvimgcodec.Decoder(max_num_cpu_threads=max(1, int(max_num_cpu_threads)))


@lru_cache(maxsize=1)
def _get_gpu_resize_and_gray_jit():
    import jax
    import jax.numpy as jnp

    @jax.jit(static_argnames=("new_h", "new_w", "return_gray"))
    def _kernel(rgb_u8: Any, new_h: int, new_w: int, return_gray: bool):
        h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        if rgb_u8.ndim == 2:
            rgb_3 = jnp.repeat(rgb_u8[:, :, None], 3, axis=-1)
        elif int(rgb_u8.shape[2]) == 1:
            rgb_3 = jnp.repeat(rgb_u8, 3, axis=-1)
        elif int(rgb_u8.shape[2]) >= 3:
            rgb_3 = rgb_u8[:, :, :3]
        else:
            raise ValueError(f"Unsupported channel count {rgb_u8.shape} from GPU decoder")

        if h != new_h or w != new_w:
            rgb_f = rgb_3.astype(jnp.float32)
            resized_f = jax.image.resize(rgb_f, (new_h, new_w, 3), method="linear", antialias=True)
            rgb_out = jnp.clip(jnp.rint(resized_f), jnp.float32(0.0), jnp.float32(255.0)).astype(jnp.uint8)
            gray_src = resized_f * jnp.float32(1.0 / 255.0)
        else:
            rgb_out = rgb_3.astype(jnp.uint8)
            gray_src = rgb_out.astype(jnp.float32) * jnp.float32(1.0 / 255.0)

        if return_gray:
            gray_out = (
                jnp.float32(0.299) * gray_src[:, :, 0]
                + jnp.float32(0.587) * gray_src[:, :, 1]
                + jnp.float32(0.114) * gray_src[:, :, 2]
            )
        else:
            gray_out = None
        return gray_out, rgb_out

    return _kernel


def _gpu_resize_and_gray_u8(
    rgb_u8: Any,
    *,
    new_h: int,
    new_w: int,
    return_gray: bool,
) -> Tuple[Optional[Any], Any]:
    """On-GPU fused XLA resize + BT.601 grayscale conversion from a DLPack ``uint8`` RGB tensor."""
    return _get_gpu_resize_and_gray_jit()(rgb_u8, int(new_h), int(new_w), bool(return_gray))


def _dlpack_to_jax_u8(nv_img: Any) -> Any:
    """Zero-copy bridge an ``nvimgcodec.Image`` (or DLPack-capable object) into a JAX array."""
    import jax
    import jax.numpy as jnp

    if isinstance(nv_img, jax.Array):
        return nv_img
    if hasattr(nv_img, "__dlpack__"):
        arr = jax.dlpack.from_dlpack(nv_img)
        return arr.astype(jnp.uint8) if arr.dtype != jnp.uint8 else arr
    # CPU / mock fallback when a test supplies a NumPy array
    return jnp.asarray(np.asarray(nv_img), dtype=jnp.uint8)


def decode_images_gpu_batch(
    image_paths: Sequence[str | Path],
    *,
    max_image_size: int = 1600,
    return_gray: bool = True,
    ignore_exif_orientation: bool = True,
    to_host_numpy: bool = False,
    decoder_override: Any = None,
) -> List[Tuple[Optional[Any], Any, int, int, float, float]]:
    """Batch-decode images on GPU via ``nvImageCodec`` + DLPack zero-copy with OpenCV fallback.

    Returns a list of ``(gray_or_none, rgb_u8, orig_w, orig_h, scale_x, scale_y)`` matching
    :func:`pallax.data.dataloader.decode_image_opencv`. When ``to_host_numpy=False`` (default),
    ``gray`` and ``rgb`` stay as device-resident ``jax.Array``s; when ``to_host_numpy=True``,
    converts outputs to contiguous NumPy arrays.
    """
    import jax

    from pallax.data.dataloader import decode_image_opencv

    paths = [Path(p) for p in image_paths]
    if not paths:
        return []

    decoder = decoder_override
    if decoder is None and gpu_hardware_decode_available():
        try:
            decoder = _get_nvimgcodec_decoder()
        except Exception:
            decoder = None

    if decoder is None:
        out_fb: List[Tuple[Optional[Any], Any, int, int, float, float]] = []
        for p in paths:
            g, rgb, ow, oh, sx, sy = decode_image_opencv(
                p,
                max_image_size=max_image_size,
                return_gray=return_gray,
                ignore_exif_orientation=ignore_exif_orientation,
                use_opencv=True,
            )
            if not to_host_numpy:
                g_out = jax.device_put(g) if g is not None else None
                rgb_out = jax.device_put(rgb)
            else:
                g_out, rgb_out = g, rgb
            out_fb.append((g_out, rgb_out, ow, oh, sx, sy))
        return out_fb

    # Read compressed bitstreams once and dispatch a single batched GPU decode call
    raw_bytes: List[Optional[bytes]] = []
    valid_slots: List[int] = []
    valid_payloads: List[bytes] = []
    for idx, p in enumerate(paths):
        try:
            b = p.read_bytes()
            if b:
                raw_bytes.append(b)
                valid_slots.append(idx)
                valid_payloads.append(b)
            else:
                raw_bytes.append(None)
        except OSError:
            raw_bytes.append(None)

    decoded_map: dict[int, Any] = {}
    if valid_payloads:
        try:
            if hasattr(decoder, "decode"):
                # nvImageCodec supports DecodeParams(allow_any_depth=False, color_spec=RGB)
                params = None
                if decoder_override is None and has_nvimgcodec():
                    try:
                        from nvidia import nvimgcodec  # type: ignore

                        params = nvimgcodec.DecodeParams(
                            color_spec=nvimgcodec.ColorSpec.RGB,
                            apply_exif_orientation=not bool(ignore_exif_orientation),
                        )
                    except Exception:
                        params = None
                nv_imgs = (
                    decoder.decode(valid_payloads, params=params)
                    if params is not None
                    else decoder.decode(valid_payloads)
                )
                for slot_i, nv_im in zip(valid_slots, nv_imgs):
                    if nv_im is not None:
                        decoded_map[slot_i] = nv_im
        except Exception:
            decoded_map.clear()

    results: List[Tuple[Optional[Any], Any, int, int, float, float]] = []
    for idx, p in enumerate(paths):
        nv_im = decoded_map.get(idx)
        if nv_im is not None:
            try:
                rgb_dev = _dlpack_to_jax_u8(nv_im)
                orig_h, orig_w = int(rgb_dev.shape[0]), int(rgb_dev.shape[1])
                if orig_h <= 0 or orig_w <= 0:
                    raise ValueError("Empty GPU decoded image")
                max_dim = max(orig_w, orig_h)
                if max_image_size > 0 and max_dim > max_image_size:
                    ratio = max_image_size / float(max_dim)
                    new_w = max(16, int(round(orig_w * ratio)))
                    new_h = max(16, int(round(orig_h * ratio)))
                else:
                    new_w, new_h = orig_w, orig_h
                gray_d, rgb_d = _gpu_resize_and_gray_u8(
                    rgb_dev, new_h=new_h, new_w=new_w, return_gray=return_gray
                )
                sx, sy = orig_w / float(new_w), orig_h / float(new_h)
                if to_host_numpy:
                    if gray_d is not None:
                        g_h, rgb_h = jax.device_get((gray_d, rgb_d))
                        results.append((np.ascontiguousarray(g_h, dtype=np.float32), np.ascontiguousarray(rgb_h, dtype=np.uint8), orig_w, orig_h, sx, sy))
                    else:
                        rgb_h = jax.device_get(rgb_d)
                        results.append((None, np.ascontiguousarray(rgb_h, dtype=np.uint8), orig_w, orig_h, sx, sy))
                else:
                    results.append((gray_d, rgb_d, orig_w, orig_h, sx, sy))
                continue
            except Exception:
                pass

        # Per-image OpenCV/Pillow fallback
        g, rgb, ow, oh, sx, sy = decode_image_opencv(
            p,
            max_image_size=max_image_size,
            return_gray=return_gray,
            ignore_exif_orientation=ignore_exif_orientation,
            use_opencv=True,
        )
        if not to_host_numpy:
            g_out = jax.device_put(g) if g is not None else None
            rgb_out = jax.device_put(rgb)
        else:
            g_out, rgb_out = g, rgb
        results.append((g_out, rgb_out, ow, oh, sx, sy))
    return results


__all__ = [
    "decode_images_gpu_batch",
    "gpu_hardware_decode_available",
    "has_nvimgcodec",
]

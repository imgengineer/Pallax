"""Official ``jax.export`` Ahead-of-Time (AOT) precompilation cache for Pallax.

Serializes compiled StableHLO modules for core Pallax GPU kernels to portable
``.jaxaot`` binaries on disk so cold starts skip Python/JAX tracing and StableHLO
lowering completely. Compatible with JAX >= 0.5 (including JAX 0.12.x on CUDA 13).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import jax
import jax.export as jexport
import jax.numpy as jnp

from pallax.geometry.camera import UNIFIED_DIM

_ACTIVE_AOT_KERNELS: Dict[Tuple[str, Tuple[Any, ...]], Callable] = {}
_ACTIVE_AOT_DIR: Optional[Path] = None


def _to_aval_spec(arg: Any) -> jax.ShapeDtypeStruct:
    if isinstance(arg, jax.ShapeDtypeStruct):
        return arg
    return jax.ShapeDtypeStruct(shape=tuple(arg.shape), dtype=arg.dtype)


def _default_platforms() -> Tuple[str, ...]:
    plat = jax.devices()[0].platform
    return ("cuda",) if plat == "gpu" else (plat,)


def export_function_aot(
    fn: Callable,
    example_args: Sequence[Any],
    out_path: str | Path,
    *,
    platforms: Optional[Sequence[str]] = None,
    disabled_checks: Sequence[jexport.DisabledSafetyCheck] = (),
) -> Path:
    """Export a JAX function ahead-of-time via ``jax.export`` and serialize to ``out_path``.

    Parameters
    ----------
    fn:
        A ``jax.jit``-wrapped (or plain) pure JAX callable with fixed static arguments bound.
    example_args:
        Sequence of ``jax.ShapeDtypeStruct`` or array-like exemplars describing argument shapes/dtypes.
    out_path:
        Destination ``.jaxaot`` binary file path.
    platforms:
        Optional target platform tuple (e.g. ``("cuda",)`` or ``("cpu",)``). Defaults to active backend.
    disabled_checks:
        Optional ``jax.export.DisabledSafetyCheck`` entries (e.g. for custom GPU calls).
    """
    base_fn = fn._get_jitted() if hasattr(fn, "_get_jitted") else fn
    jitted = base_fn if hasattr(base_fn, "lower") else jax.jit(base_fn)
    specs = tuple(_to_aval_spec(a) for a in example_args)
    target_plats = tuple(platforms) if platforms is not None else _default_platforms()

    exp = jexport.export(
        jitted,
        platforms=target_plats,
        disabled_checks=tuple(disabled_checks),
    )(*specs)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(exp.serialize())
    return dst


def load_function_aot(path: str | Path, *, jit_wrap: bool = True) -> Callable:
    """Deserialize a ``.jaxaot`` artifact back into a callable JAX function."""
    raw = Path(path).read_bytes()
    exp = jexport.deserialize(raw)
    return jax.jit(exp.call) if jit_wrap else exp.call


def export_pallax_aot_bundle(
    out_dir: str | Path,
    *,
    image_shape: Tuple[int, int] = (900, 1200),
    desc_bucket: int = 4096,
    pair_bucket: int = 64,
    pts_bucket: int = 2048,
    platforms: Optional[Sequence[str]] = None,
) -> Dict[str, Path]:
    """Precompile and serialize a bundle of core Pallax GPU kernels via ``jax.export``.

    Exports:
      - ``sift_blur.jaxaot``: 2D separable Gaussian blur at ``image_shape``
      - ``match_descriptors.jaxaot``: mutual-NN + Lowe ratio GPU descriptor matcher at ``desc_bucket``
      - ``two_view_prep.jaxaot``: batched undistortion + normalized ray prep at ``(pair_bucket, pts_bucket)``
      - ``undistort_rgb.jaxaot``: pinhole rectification kernel at ``image_shape``
      - ``manifest.json``: metadata describing JAX version, platform, and exported shapes
    """
    from pallax.features.matching import _match_descriptors_jax
    from pallax.geometry.two_view import _prepare_two_view_points_batch_gpu
    from pallax.geometry.undistort import _undistort_rgb_gpu
    from pallax.kernels.runtime import is_gpu_backend

    H, W = int(image_shape[0]), int(image_shape[1])
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target_plats = tuple(platforms) if platforms is not None else _default_platforms()
    use_tc = is_gpu_backend() and ("cuda" in target_plats)
    desc_dim = 128

    exported: Dict[str, Path] = {}

    # 1. Separable 2D Gaussian blur (pure StableHLO so it exports cleanly on every backend)
    def _blur_xla_fn(img_2d: jnp.ndarray) -> jnp.ndarray:
        k1d = jnp.array([0.0044, 0.0540, 0.2420, 0.3991, 0.2420, 0.0540, 0.0044], dtype=jnp.float32)
        r = 3
        x_p = jnp.pad(img_2d, ((0, 0), (r, r)), mode="edge")[None, :, :, None]
        x_p = jax.lax.conv_general_dilated(
            x_p, k1d[None, :, None, None], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        x_p = jnp.pad(x_p[0, :, :, 0], ((r, r), (0, 0)), mode="edge")[None, :, :, None]
        x_p = jax.lax.conv_general_dilated(
            x_p, k1d[:, None, None, None], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
        )
        return x_p[0, :, :, 0]

    exported["sift_blur"] = export_function_aot(
        jax.jit(_blur_xla_fn),
        (jax.ShapeDtypeStruct((H, W), jnp.float32),),
        out_root / "sift_blur.jaxaot",
        platforms=target_plats,
    )

    # 2. Descriptor matching kernel (pure StableHLO for portable jax.export serialization)
    def _match_bound(d1, d2, v1, v2, max_ratio, max_dist):
        return _match_descriptors_jax(d1, d2, v1, v2, max_ratio, max_dist, True, use_tc, False)

    exported["match_descriptors"] = export_function_aot(
        jax.jit(_match_bound),
        (
            jax.ShapeDtypeStruct((desc_bucket, desc_dim), jnp.float32),
            jax.ShapeDtypeStruct((desc_bucket, desc_dim), jnp.float32),
            jax.ShapeDtypeStruct((desc_bucket,), jnp.bool_),
            jax.ShapeDtypeStruct((desc_bucket,), jnp.bool_),
            jax.ShapeDtypeStruct((), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.float32),
        ),
        out_root / "match_descriptors.jaxaot",
        platforms=target_plats,
    )

    # 3. Batched two-view point normalization / undistortion prep
    tv_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    exported["two_view_prep"] = export_function_aot(
        _prepare_two_view_points_batch_gpu,
        (
            jax.ShapeDtypeStruct((pair_bucket, pts_bucket, 2), tv_dtype),
            jax.ShapeDtypeStruct((pair_bucket, pts_bucket, 2), tv_dtype),
            jax.ShapeDtypeStruct((pair_bucket, UNIFIED_DIM), tv_dtype),
            jax.ShapeDtypeStruct((pair_bucket, UNIFIED_DIM), tv_dtype),
        ),
        out_root / "two_view_prep.jaxaot",
        platforms=target_plats,
    )

    # 4. Pinhole image undistortion kernel (native uint8 input avoids 4x float32 PCIe cast)
    def _undist_bound(rgb, u, K):
        return _undistort_rgb_gpu(rgb, u, K, H, W)

    exported["undistort_rgb"] = export_function_aot(
        jax.jit(_undist_bound),
        (
            jax.ShapeDtypeStruct((H, W, 3), jnp.uint8),
            jax.ShapeDtypeStruct((UNIFIED_DIM,), jnp.float32),
            jax.ShapeDtypeStruct((3, 3), jnp.float32),
        ),
        out_root / "undistort_rgb.jaxaot",
        platforms=target_plats,
    )

    manifest = {
        "jax_version": jax.__version__,
        "platforms": list(target_plats),
        "image_shape": [H, W],
        "desc_bucket": int(desc_bucket),
        "desc_dim": desc_dim,
        "pair_bucket": int(pair_bucket),
        "pts_bucket": int(pts_bucket),
        "tv_dtype": str(jnp.dtype(tv_dtype)),
        "undistort_dtype": "uint8",
        "kernels": {k: v.name for k, v in exported.items()},
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return exported


def load_pallax_aot_bundle(bundle_dir: str | Path) -> Dict[str, Callable]:
    """Load all ``.jaxaot`` kernels referenced by ``bundle_dir / manifest.json``."""
    root = Path(bundle_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return {
        name: load_function_aot(root / fname)
        for name, fname in manifest["kernels"].items()
    }


def activate_aot_bundle(bundle_dir: str | Path) -> Dict[str, Callable]:
    """Load a precompiled ``.jaxaot`` bundle and register matching kernels for runtime dispatch.

    Safe to call when ``bundle_dir`` targets a different backend (returns ``{}`` without error).
    """
    global _ACTIVE_AOT_DIR
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    active_plat = _default_platforms()[0]
    bundle_plats = tuple(manifest.get("platforms", ()))
    if bundle_plats and active_plat not in bundle_plats:
        return {}

    loaded = load_pallax_aot_bundle(root)
    img_shape = tuple(int(v) for v in manifest.get("image_shape", (0, 0)))
    desc_b = int(manifest.get("desc_bucket", 0))
    desc_dim = int(manifest.get("desc_dim", 128))
    pair_b = int(manifest.get("pair_bucket", 0))
    pts_b = int(manifest.get("pts_bucket", 0))
    tv_dtype_s = str(manifest.get("tv_dtype", "float64"))
    undist_dtype_s = str(manifest.get("undistort_dtype", "float32"))

    _ACTIVE_AOT_KERNELS.clear()
    if "sift_blur" in loaded and len(img_shape) == 2:
        _ACTIVE_AOT_KERNELS[("sift_blur", img_shape)] = loaded["sift_blur"]
    if "match_descriptors" in loaded and desc_b > 0:
        _ACTIVE_AOT_KERNELS[("match_descriptors", (desc_b, desc_b, desc_dim, True))] = loaded[
            "match_descriptors"
        ]
        if desc_dim == 128:
            # Backward-compatible 3-tuple key for 128-D SIFT bundles
            _ACTIVE_AOT_KERNELS[("match_descriptors", (desc_b, desc_b, True))] = loaded[
                "match_descriptors"
            ]
    if "two_view_prep" in loaded and pair_b > 0 and pts_b > 0:
        _ACTIVE_AOT_KERNELS[("two_view_prep", (pair_b, pts_b, tv_dtype_s))] = loaded["two_view_prep"]
    if "undistort_rgb" in loaded and len(img_shape) == 2:
        _ACTIVE_AOT_KERNELS[("undistort_rgb", (img_shape[0], img_shape[1], undist_dtype_s))] = loaded[
            "undistort_rgb"
        ]
        _ACTIVE_AOT_KERNELS[("undistort_rgb", img_shape)] = loaded["undistort_rgb"]
    _ACTIVE_AOT_DIR = root
    return loaded


def get_active_aot_kernel(name: str, shape_sig: Tuple[Any, ...]) -> Optional[Callable]:
    """Return an active precompiled AOT callable matching ``(name, shape_sig)``, or ``None``."""
    if not _ACTIVE_AOT_KERNELS:
        return None
    return _ACTIVE_AOT_KERNELS.get((name, shape_sig))


def clear_active_aot_bundle() -> None:
    """Clear all in-process registered AOT kernels."""
    global _ACTIVE_AOT_DIR
    _ACTIVE_AOT_KERNELS.clear()
    _ACTIVE_AOT_DIR = None


def _main() -> int:
    from pallax.types import x64_context

    parser = argparse.ArgumentParser(description="Export precompiled Pallax .jaxaot kernel bundle.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Output directory for .jaxaot bundle")
    parser.add_argument("--image_shape", type=int, nargs=2, default=[900, 1200], metavar=("H", "W"))
    parser.add_argument("--desc_bucket", type=int, default=4096)
    parser.add_argument("--pair_bucket", type=int, default=64)
    parser.add_argument("--pts_bucket", type=int, default=2048)
    args = parser.parse_args()
    with x64_context(True):
        exported = export_pallax_aot_bundle(
            args.out_dir,
            image_shape=(int(args.image_shape[0]), int(args.image_shape[1])),
            desc_bucket=int(args.desc_bucket),
            pair_bucket=int(args.pair_bucket),
            pts_bucket=int(args.pts_bucket),
        )
    print(f"[aot_cache] Exported {len(exported)} kernels -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

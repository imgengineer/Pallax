"""Dense MVS data structures, disk LRU streaming cache, masks, and parallel map export."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from pallax.data.dataloader import has_opencv
from pallax.geometry.undistort import UndistortedView


@dataclass
class DenseViewEstimate:
    """Dense PatchMatch MVS output for one reference view."""

    image_id: int
    depth: np.ndarray  # (H, W) float32 depth z in reference camera frame
    normal: np.ndarray  # (H, W, 3) float32 unit surface normal in reference camera frame
    cost: np.ndarray  # (H, W) float32 aggregated photometric+geometric cost in [0, 2+]
    depth_min: float
    depth_max: float
    src_ids: List[int]


def dense_map_stems(views: Dict[int, UndistortedView]) -> Dict[int, str]:
    """Keep historical file names unless two views would overwrite the same map."""
    stems = {iid: Path(v.name).stem for iid, v in views.items()}
    if len({s.casefold() for s in stems.values()}) != len(stems):
        return {iid: f"image_{iid}" for iid in views}
    return stems


def _build_jet_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute 256-entry Jet colormap LUTs (index 0 = invalid black, 1..255 = reversed jet)."""
    v = np.linspace(1.0, 0.0, 255, dtype=np.float32)
    r = np.rint(np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    g = np.rint(np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    b = np.rint(np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    lut_rgb = np.zeros((256, 3), dtype=np.uint8)
    lut_rgb[1:, 0] = r
    lut_rgb[1:, 1] = g
    lut_rgb[1:, 2] = b
    lut_bgr = lut_rgb[:, ::-1].copy()
    return lut_rgb, lut_bgr


_JET_LUT_RGB, _JET_LUT_BGR = _build_jet_luts()


def _render_depth_preview_u8(
    depth: np.ndarray, d_min: float, d_max: float, *, bgr: bool = False
) -> np.ndarray:
    """Colorize a depth map into a C-contiguous ``(H, W, 3)`` uint8 RGB or BGR preview."""
    d_arr = np.asarray(depth, dtype=np.float32)
    mask = np.isfinite(d_arr) & (d_arr > np.float32(1e-4))
    dm = np.float32(d_min if np.isfinite(d_min) else 0.0)
    dx = np.float32(d_max if np.isfinite(d_max) else float(dm) + 1.0)
    d_safe = np.where(mask, d_arr, dm)
    scale = np.float32(254.0 / max(float(dx) - float(dm), 1e-6))
    t = np.clip((d_safe - dm) * scale, np.float32(0.0), np.float32(254.0))
    idx = np.where(mask, t.astype(np.uint8) + np.uint8(1), np.uint8(0))
    lut = _JET_LUT_BGR if bgr else _JET_LUT_RGB
    return lut[idx]


def _save_depth_preview(
    depth: np.ndarray,
    d_min: float,
    d_max: float,
    out_path: Path,
    *,
    cv2_mod=None,
) -> None:
    if cv2_mod is None and has_opencv():
        import cv2 as cv2_mod  # type: ignore
    if cv2_mod is not None:
        bgr_u8 = _render_depth_preview_u8(depth, d_min, d_max, bgr=True)
        if cv2_mod.imwrite(str(out_path), bgr_u8, [cv2_mod.IMWRITE_PNG_COMPRESSION, 1]):
            return
    rgb_u8 = _render_depth_preview_u8(depth, d_min, d_max, bgr=False)
    Image.fromarray(rgb_u8).save(out_path, compress_level=1)


def materialize_dense_estimates(estimates: Dict[int, DenseViewEstimate]) -> None:
    """Batch-transfer any device-resident ``jax.Array`` maps in ``estimates`` to host NumPy in-place."""
    items = [
        est
        for est in estimates.values()
        if not (
            isinstance(est.depth, np.ndarray)
            and isinstance(est.normal, np.ndarray)
            and isinstance(est.cost, np.ndarray)
        )
    ]
    if not items:
        return
    import jax

    raw_arrays = [(est.depth, est.normal, est.cost) for est in items]
    host_arrays = jax.device_get(raw_arrays)
    for est, (d_h, n_h, c_h) in zip(items, host_arrays):
        est.depth = np.asarray(d_h, dtype=np.float32)
        est.normal = np.asarray(n_h, dtype=np.float32)
        est.cost = np.asarray(c_h, dtype=np.float32)


def write_dense_maps(
    workspace: Path,
    views: Dict[int, UndistortedView],
    estimates: Dict[int, DenseViewEstimate],
) -> None:
    """Export per-view depth/normal/cost ``.npy`` arrays, PNG previews, and ``mvs_meta.json``."""
    stereo = workspace / "stereo"
    depths, normals = stereo / "depth_maps", stereo / "normal_maps"
    depths.mkdir(parents=True, exist_ok=True)
    normals.mkdir(parents=True, exist_ok=True)
    stems = dense_map_stems(views)

    cv2_mod = None
    if has_opencv():
        import cv2 as cv2_mod  # type: ignore

    meta: Dict[str, object] = {}
    items = [(iid, est) for iid, est in estimates.items() if iid in views]
    materialize_dense_estimates(estimates)

    for iid, est in items:
        v, stem = views[iid], stems[iid]
        d_min_s = float(est.depth_min) if np.isfinite(est.depth_min) else 0.0
        d_max_s = float(est.depth_max) if np.isfinite(est.depth_max) else max(d_min_s + 1.0, 1.0)
        K_clean = np.nan_to_num(np.asarray(v.K, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        meta[str(iid)] = {
            "map_stem": stem,
            "name": v.name,
            "width": int(v.width),
            "height": int(v.height),
            "K": K_clean.tolist(),
            "src_ids": [int(s) for s in est.src_ids],
            "depth_min": d_min_s,
            "depth_max": d_max_s,
        }

    def _write_one(item: tuple[int, DenseViewEstimate]) -> None:
        iid, est = item
        stem = stems[iid]
        d_arr, n_arr, c_arr = est.depth, est.normal, est.cost
        np.save(depths / f"{stem}_depth.npy", d_arr)
        np.save(depths / f"{stem}_cost.npy", c_arr)
        np.save(normals / f"{stem}_normal.npy", n_arr)
        _save_depth_preview(d_arr, est.depth_min, est.depth_max, depths / f"{stem}_depth.png", cv2_mod=cv2_mod)

    n_workers = min(len(items), max(1, min(8, os.cpu_count() or 4)))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_write_one, items))
    else:
        for item in items:
            _write_one(item)

    meta_path = stereo / "mvs_meta.json"
    tmp_meta = stereo / f".mvs_meta.{os.getpid()}.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_meta, meta_path)


class DiskLRUArrayCache:
    """Bounded-RAM disk-backed LRU cache for large-scale MVS & Stereo Fusion (COLMAP ``cache_size``)."""

    def __init__(self, cache_dir: str | Path, max_bytes: int) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(int(max_bytes), 1)
        self._mem: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._cur_bytes: int = 0
        self._disk_paths: Dict[str, Path] = {}
        self._dirty: set[str] = set()
        self.evictions: int = 0
        self.disk_reloads: int = 0

    def _disk_path_for(self, key: str) -> Path:
        if not key or "/" in key or "\\" in key or ".." in key:
            raise ValueError(f"Invalid DiskLRUArrayCache key: {key!r}")
        return self.cache_dir / f"{key}.npy"

    def _evict_if_needed(self) -> None:
        while self._cur_bytes > self.max_bytes and len(self._mem) > 1:
            k_old, arr_old = self._mem.popitem(last=False)
            self._cur_bytes -= int(arr_old.nbytes)
            if k_old not in self._disk_paths or k_old in self._dirty:
                p = self._disk_path_for(k_old)
                tmp_p = p.with_name(f".{p.stem}.{os.getpid()}.tmp.npy")
                try:
                    with open(tmp_p, "wb") as f:
                        np.save(f, arr_old)
                    os.replace(tmp_p, p)
                except Exception:
                    try:
                        tmp_p.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                self._disk_paths[k_old] = p
                self._dirty.discard(k_old)
            self.evictions += 1

    def put(self, key: str, arr: np.ndarray) -> None:
        self._disk_path_for(key)
        arr_c = np.ascontiguousarray(arr)
        old_p = self._disk_paths.pop(key, None)
        if old_p is not None:
            try:
                old_p.unlink(missing_ok=True)
            except OSError:
                pass
        if key in self._mem:
            self._cur_bytes -= int(self._mem.pop(key).nbytes)
        self._mem[key] = arr_c
        self._dirty.add(key)
        self._cur_bytes += int(arr_c.nbytes)
        self._evict_if_needed()

    def get(self, key: str) -> np.ndarray:
        if key in self._mem:
            self._mem.move_to_end(key)
            return self._mem[key]
        if key not in self._disk_paths:
            raise KeyError(f"Key '{key}' not found in DiskLRUArrayCache")
        p = self._disk_paths[key]
        if not p.is_file():
            self._disk_paths.pop(key, None)
            raise FileNotFoundError(f"Spilled cache file missing for key '{key}': {p}")
        try:
            arr = np.load(p, allow_pickle=False)
        except Exception as exc:
            raise OSError(f"Failed to reload spilled cache key '{key}' from {p}: {exc}") from exc
        self.disk_reloads += 1
        self._mem[key] = arr
        self._cur_bytes += int(arr.nbytes)
        self._evict_if_needed()
        return arr

    def close(self) -> None:
        """Release in-memory buffers and remove spilled temporary ``.npy`` files."""
        self._mem.clear()
        self._cur_bytes = 0
        self._dirty.clear()
        for p in list(self._disk_paths.values()):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        self._disk_paths.clear()

    def __enter__(self) -> "DiskLRUArrayCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def load_view_mask(
    mask_dir: Optional[str | Path],
    view_name: str,
    height: int,
    width: int,
) -> Optional[np.ndarray]:
    """Load binary foreground mask (True = keep, False = masked sky/background) via OpenCV (default)."""
    if not mask_dir:
        return None
    from pallax.data.dataloader import _resolve_mask_path, decode_mask_opencv

    path = _resolve_mask_path(Path(mask_dir), view_name)
    return decode_mask_opencv(path, target_wh=(width, height)) > 0 if path is not None else None

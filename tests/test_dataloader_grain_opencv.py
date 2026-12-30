"""Tests for the default Google Grain + OpenCV data loading pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from pallax.config import DataLoaderConfig, PipelineConfig
from pallax.data.dataloader import (
    decode_image_opencv,
    decode_mask_opencv,
    has_grain,
    has_opencv,
    iter_feature_images,
    iter_undistort_images,
)
from pallax.features import load_image_gray_rgb


def _write_test_images(img_dir: Path, mask_dir: Path, count: int = 8) -> list[Path]:
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        h, w = 96, 128
        yy, xx = np.mgrid[0:h, 0:w]
        rgb = np.stack(
            [
                ((xx * 2 + i * 17) % 256).astype(np.uint8),
                ((yy * 2 + i * 29) % 256).astype(np.uint8),
                (((xx + yy) + i * 41) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        p = img_dir / f"img_{i:03d}.png"
        Image.fromarray(rgb).save(p)
        paths.append(p)

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[16:80, 16:112] = 255
        Image.fromarray(mask).save(mask_dir / f"{p.name}.png")
    return paths


def test_default_dataloader_config_is_grain_and_opencv():
    cfg = PipelineConfig()
    assert cfg.dataloader.backend == "grain"
    assert cfg.dataloader.image_decoder == "opencv"
    assert has_opencv(), "Expected OpenCV (cv2) to be installed"
    assert has_grain(), "Expected Google Grain to be installed"


def test_opencv_decode_parity_resize_unicode_and_mask(tmp_path: Path):
    img_dir = tmp_path / "图集"
    mask_dir = tmp_path / "掩码"
    paths = _write_test_images(img_dir, mask_dir, count=2)

    # Full-res exact parity vs Pillow
    gray_cv, rgb_cv, ow_cv, oh_cv, sx_cv, sy_cv = decode_image_opencv(
        paths[0], max_image_size=0, use_opencv=True
    )
    gray_pil, rgb_pil, ow_pil, oh_pil, sx_pil, sy_pil = decode_image_opencv(
        paths[0], max_image_size=0, use_opencv=False
    )
    assert (ow_cv, oh_cv) == (ow_pil, oh_pil) == (128, 96)
    assert (sx_cv, sy_cv) == (sx_pil, sy_pil) == (1.0, 1.0)
    assert np.array_equal(rgb_cv, rgb_pil)
    assert gray_cv is not None and gray_pil is not None
    # OpenCV uint8 BT.601 rounding differs by at most 1/255 (~0.004) from float32 RGB sum
    assert float(np.max(np.abs(gray_cv - gray_pil))) < 0.006

    # Downscaling via load_image_gray_rgb (OpenCV default)
    g_ds, rgb_ds, ow, oh, sx, sy = load_image_gray_rgb(str(paths[0]), max_image_size=64)
    assert (ow, oh) == (128, 96)
    assert rgb_ds.shape == (48, 64, 3) and g_ds.shape == (48, 64)
    assert abs(sx - 2.0) < 1e-6 and abs(sy - 2.0) < 1e-6

    # Mask decoding + nearest-neighbor resize
    m_arr = decode_mask_opencv(mask_dir / f"{paths[0].name}.png", target_wh=(64, 48))
    assert m_arr.shape == (48, 64) and m_arr.dtype == np.uint8
    assert int(m_arr[24, 32]) == 255 and int(m_arr[0, 0]) == 0


def test_grain_multithreaded_and_multiprocess_prefetch_and_sharding(tmp_path: Path):
    img_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    paths = _write_test_images(img_dir, mask_dir, count=8)

    # 1. Default Grain ReadOptions multithreaded prefetch (exact deterministic order)
    cfg_threads = DataLoaderConfig(
        backend="grain",
        image_decoder="opencv",
        num_threads=4,
        prefetch_buffer_size=8,
        mp_num_workers=0,
    )
    samples = list(
        iter_feature_images(paths, max_image_size=64, mask_dir=mask_dir, parse_exif=True, config=cfg_threads)
    )
    assert [s.image_id for s in samples] == list(range(1, 9))
    assert [s.name for s in samples] == [p.name for p in paths]
    for s in samples:
        assert s.rgb.shape == (48, 64, 3)
        assert s.gray.shape == (48, 64) and s.gray.dtype == np.float32
        assert s.mask is not None and s.mask.shape == (96, 128)
        assert s.exif is not None

    # 2. Grain mp_prefetch multiprocessing workers (exact deterministic parity with threads)
    cfg_mp = DataLoaderConfig(
        backend="grain",
        image_decoder="opencv",
        num_threads=2,
        prefetch_buffer_size=4,
        mp_num_workers=2,
        mp_per_worker_buffer_size=2,
    )
    mp_samples = list(
        iter_feature_images(paths, max_image_size=64, mask_dir=mask_dir, parse_exif=True, config=cfg_mp)
    )
    assert [s.image_id for s in mp_samples] == [s.image_id for s in samples]
    for a, b in zip(samples, mp_samples):
        assert np.array_equal(a.rgb, b.rgb)
        assert np.array_equal(a.gray, b.gray)
        assert a.mask is not None and b.mask is not None and np.array_equal(a.mask, b.mask)

    # 3. Undistort Grain + OpenCV streaming
    undist_items = [(i + 1, p.name, p) for i, p in enumerate(paths)]
    u_samples = list(iter_undistort_images(undist_items, config=cfg_threads))
    assert [u.image_id for u in u_samples] == list(range(1, 9))
    assert all(u.rgb.shape == (96, 128, 3) for u in u_samples)

    # 4. Multi-host JAX sharding partitions cleanly with zero duplicates or drops
    seen_ids = []
    for shard_idx in range(3):
        cfg_sh = DataLoaderConfig(
            backend="grain",
            image_decoder="opencv",
            num_threads=2,
            prefetch_buffer_size=4,
            mp_num_workers=0,
            shard_index=shard_idx,
            shard_count=3,
        )
        seen_ids.extend(
            s.image_id for s in iter_feature_images(paths, max_image_size=64, parse_exif=False, config=cfg_sh)
        )
    assert sorted(seen_ids) == list(range(1, 9))

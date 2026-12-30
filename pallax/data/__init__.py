"""Data loading (Google Grain + OpenCV) and EXIF / GPS metadata utilities."""

from __future__ import annotations

from typing import Dict, Tuple

from pallax._lazy import make_lazy_loader

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ExifMetadata": ("pallax.data.exif", "ExifMetadata"),
    "FeatureImageSample": ("pallax.data.dataloader", "FeatureImageSample"),
    "IMAGE_EXTENSIONS": ("pallax.data.dataloader", "IMAGE_EXTENSIONS"),
    "UndistortImageSample": ("pallax.data.dataloader", "UndistortImageSample"),
    "camera_group_key": ("pallax.data.exif", "camera_group_key"),
    "decode_image_opencv": ("pallax.data.dataloader", "decode_image_opencv"),
    "decode_mask_opencv": ("pallax.data.dataloader", "decode_mask_opencv"),
    "has_grain": ("pallax.data.dataloader", "has_grain"),
    "has_opencv": ("pallax.data.dataloader", "has_opencv"),
    "iter_feature_images": ("pallax.data.dataloader", "iter_feature_images"),
    "iter_undistort_images": ("pallax.data.dataloader", "iter_undistort_images"),
    "list_image_paths": ("pallax.data.dataloader", "list_image_paths"),
    "lookup_sensor_width_mm": ("pallax.data.exif", "lookup_sensor_width_mm"),
    "parse_exif_metadata": ("pallax.data.exif", "parse_exif_metadata"),
    "wgs84_to_enu": ("pallax.data.exif", "wgs84_to_enu"),
}

__getattr__, __dir__ = make_lazy_loader(__name__, _LAZY_EXPORTS, globals(), submodules=("dataloader", "exif",))

__all__ = sorted(_LAZY_EXPORTS)

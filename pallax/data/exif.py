"""EXIF camera sensor-width database, focal length prior, and GPS-to-ENU pose prior parser.

Matches COLMAP's ``CameraDatabase`` focal length priority:
  1. ``FocalLengthIn35mmFilm`` -> ``f_px = (f35 / 43.27) * hypot(W, H)``
  2. ``FocalLength`` with ``FocalPlaneXResolution`` and ``FocalPlaneResolutionUnit``
  3. ``FocalLength`` (mm) + built-in Make/Model sensor width database
  4. Fallback to ``default_focal_factor * max(W, H)``

Also extracts EXIF GPS coordinates (WGS84 lat/lon/alt) and converts to local
Cartesian ENU meters for ``spatial_matcher``, ``model_aligner``, and Pose-Prior BA.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np
from PIL import Image

# Curated sensor widths (mm) matching COLMAP's sensor_width_database
SENSOR_WIDTH_MM: Dict[str, float] = {
    # Apple iPhone
    "iphone 16": 9.8,
    "iphone 15": 9.8,
    "iphone 14": 9.8,
    "iphone 13": 7.6,
    "iphone 12": 5.6,
    "iphone 11": 5.6,
    "iphone x": 4.8,
    "iphone 8": 4.8,
    # Google Pixel
    "pixel 9": 9.8,
    "pixel 8": 9.8,
    "pixel 7": 9.8,
    "pixel 6": 9.8,
    "pixel 5": 5.6,
    # Samsung Galaxy
    "sm-s928": 9.8,
    "sm-s918": 9.8,
    "galaxy s24": 8.0,
    "galaxy s23": 8.0,
    # Canon DSLR / Mirrorless
    "canon eos 5d": 36.0,
    "canon eos 6d": 35.8,
    "canon eos r5": 36.0,
    "canon eos r6": 36.0,
    "canon eos r": 36.0,
    "canon eos 1d": 36.0,
    "canon eos 7d": 22.3,
    "canon eos 80d": 22.5,
    "canon eos 90d": 22.3,
    "canon eos 700d": 22.3,
    "canon eos 600d": 22.3,
    "canon eos 550d": 22.3,
    "canon eos m50": 22.3,
    # Sony Alpha
    "ilce-7": 35.8,
    "ilce-9": 35.6,
    "ilce-1": 35.9,
    "ilce-6000": 23.5,
    "ilce-6400": 23.5,
    "ilce-6600": 23.5,
    "ilce-6700": 23.3,
    "nex-5": 23.4,
    "dsc-rx100": 13.2,
    # Nikon
    "nikon d850": 35.9,
    "nikon d810": 35.9,
    "nikon d800": 35.9,
    "nikon d750": 35.9,
    "nikon d610": 35.9,
    "nikon z 6": 35.9,
    "nikon z 7": 35.9,
    "nikon z 8": 35.9,
    "nikon z 9": 35.9,
    "nikon d7500": 23.5,
    "nikon d5300": 23.5,
    "nikon d3300": 23.5,
    # Fujifilm
    "x-t5": 23.5,
    "x-t4": 23.5,
    "x-t3": 23.5,
    "x-s10": 23.5,
    "x100v": 23.5,
    "gfx": 43.8,
    # Panasonic / Olympus M4/3
    "dc-gh5": 17.3,
    "dc-gh6": 17.3,
    "dc-s5": 35.6,
    "e-m1": 17.3,
    # DJI Drones
    "fc6310": 13.2,  # Phantom 4 Pro
    "l1d-20c": 13.2,  # Mavic 2 Pro
    "l2d-20c": 17.3,  # Mavic 3
    "fc3582": 9.6,  # Mini 3 Pro
    "fc8482": 9.6,  # Mini 4 Pro
    "fc3411": 13.2,  # Air 2S
    # GoPro / Action / Classic photogrammetry cameras
    "hero12": 6.17,
    "hero11": 6.17,
    "hero10": 6.17,
    "hero9": 6.17,
    "hero8": 6.17,
    "kodak z712": 5.76,
    "z712 is": 5.76,
}


@dataclass
class ExifMetadata:
    """Parsed EXIF camera & GPS metadata for one image."""

    make: str = ""
    model: str = ""
    focal_length_px: Optional[float] = None
    focal_length_mm: Optional[float] = None
    sensor_width_mm: Optional[float] = None
    gps_lat_lon_alt: Optional[Tuple[float, float, float]] = None
    focal_length_35mm: Optional[float] = None


def camera_group_key(
    name: str, exif: ExifMetadata | None, width: int, height: int,
    *, single_camera: bool, per_folder: bool, per_image: bool = False,
) -> str | tuple:
    """Group only images with matching camera, lens setting and dimensions in auto mode."""
    if per_image:
        return name
    if per_folder:
        return str(Path(name).parent)
    if single_camera:
        return ""
    if exif and exif.make and exif.model:
        focal = exif.focal_length_35mm or exif.focal_length_mm
        if focal:
            return exif.make, exif.model, round(focal, 6), width, height
    return name


_SORTED_SENSOR_WIDTH_MM: Tuple[Tuple[str, float], ...] = tuple(
    sorted(SENSOR_WIDTH_MM.items(), key=lambda kv: len(kv[0]), reverse=True)
)


def lookup_sensor_width_mm(make: str, model: str) -> Optional[float]:
    """Lookup camera sensor width (mm) from built-in COLMAP-style sensor DB."""
    combined = f"{make} {model}".strip().lower()
    model_l = model.strip().lower()
    if not combined:
        return None
    for key, sw in _SORTED_SENSOR_WIDTH_MM:
        if key in model_l or key in combined:
            return sw
    return None


def _rational_to_float(val: object) -> Optional[float]:
    try:
        if isinstance(val, tuple) and len(val) == 2:
            return float(val[0]) / float(val[1]) if float(val[1]) != 0 else None
        return float(val)
    except Exception:
        return None


def _dms_to_deg(dms: object, ref: object) -> Optional[float]:
    try:
        d = _rational_to_float(dms[0])
        m = _rational_to_float(dms[1])
        s = _rational_to_float(dms[2])
        if d is None or m is None or s is None:
            return None
        if not (np.isfinite(d) and np.isfinite(m) and np.isfinite(s)):
            return None
        deg = d + m / 60.0 + s / 3600.0
        if isinstance(ref, (bytes, bytearray)):
            ref_s = ref.decode("latin1", errors="ignore")
        else:
            ref_s = str(ref)
        if ref_s.strip().rstrip("\x00").upper() in ("S", "W"):
            deg = -deg
        return deg if np.isfinite(deg) else None
    except Exception:
        return None


_TIFF_TYPES: Dict[int, Tuple[str, int]] = {
    1: ("B", 1),   # BYTE
    2: ("s", 1),   # ASCII
    3: ("H", 2),   # SHORT
    4: ("I", 4),   # LONG
    5: ("2I", 8),  # RATIONAL
    7: ("B", 1),   # UNDEFINED
    8: ("h", 2),   # SSHORT
    9: ("i", 4),   # SLONG
    10: ("2i", 8),  # SRATIONAL
    11: ("f", 4),  # FLOAT
    12: ("d", 8),  # DOUBLE
}

_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_EXIF_IFD = 0x8769
_TAG_GPS_IFD = 0x8825
_TAG_FOCAL_LENGTH = 0x920A
_TAG_FOCAL_PLANE_X_RES = 0xA20E
_TAG_FOCAL_PLANE_RES_UNIT = 0xA210
_TAG_FOCAL_LENGTH_35MM = 0xA405

_EXIF_SUB_WANTED: Set[int] = {
    _TAG_FOCAL_LENGTH,
    _TAG_FOCAL_PLANE_X_RES,
    _TAG_FOCAL_PLANE_RES_UNIT,
    _TAG_FOCAL_LENGTH_35MM,
}
_IFD0_WANTED: Set[int] = {
    _TAG_MAKE,
    _TAG_MODEL,
    _TAG_EXIF_IFD,
    _TAG_GPS_IFD,
} | _EXIF_SUB_WANTED
_GPS_WANTED: Set[int] = {1, 2, 3, 4, 5, 6}


def _read_tiff_ifd(
    tiff: memoryview,
    endian: str,
    offset: int,
    wanted: Set[int],
) -> Dict[int, object]:
    """Read only ``wanted`` tags from a TIFF IFD inside ``tiff`` (skips MakerNotes/thumbnails)."""
    n_bytes = len(tiff)
    if offset < 0 or offset + 2 > n_bytes:
        return {}
    n_entries = struct.unpack_from(endian + "H", tiff, offset)[0]
    max_entries = (n_bytes - offset - 2) // 12
    if n_entries > max_entries:
        n_entries = max_entries

    entry_unpack = struct.Struct(endian + "HHI").unpack_from
    u32_unpack = struct.Struct(endian + "I").unpack_from
    out: Dict[int, object] = {}
    pos = offset + 2
    for _ in range(n_entries):
        tag, typ, count = entry_unpack(tiff, pos)
        if tag in wanted and count > 0:
            tinfo = _TIFF_TYPES.get(typ)
            if tinfo is not None:
                fmt_char, elem_sz = tinfo
                total = elem_sz * count
                if total <= 4:
                    vpos = pos + 8
                else:
                    vpos = u32_unpack(tiff, pos + 8)[0]
                    if vpos < 0 or vpos + total > n_bytes:
                        pos += 12
                        continue
                if typ == 2:
                    raw = bytes(tiff[vpos : vpos + count])
                    out[tag] = raw.split(b"\x00", 1)[0].decode("latin1")
                elif typ in (5, 10):
                    sub_fmt = "I" if typ == 5 else "i"
                    nums = struct.unpack_from(f"{endian}{2 * count}{sub_fmt}", tiff, vpos)
                    if count == 1:
                        out[tag] = (nums[0], nums[1])
                    else:
                        out[tag] = tuple(
                            (nums[2 * j], nums[2 * j + 1]) for j in range(count)
                        )
                else:
                    vals = struct.unpack_from(f"{endian}{count}{fmt_char}", tiff, vpos)
                    out[tag] = vals[0] if count == 1 else vals
        pos += 12
    return out


def _parse_tiff_exif_tags(
    tiff: memoryview,
) -> Optional[Tuple[Dict[int, object], Dict[int, object]]]:
    """Decode only the required camera/focal/GPS tags from a raw TIFF EXIF payload."""
    if len(tiff) < 8:
        return None
    byte_order = bytes(tiff[:2])
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return None
    if struct.unpack_from(endian + "H", tiff, 2)[0] != 42:
        return None
    ifd0_off = struct.unpack_from(endian + "I", tiff, 4)[0]
    tags = _read_tiff_ifd(tiff, endian, ifd0_off, _IFD0_WANTED)

    exif_off = tags.get(_TAG_EXIF_IFD)
    if isinstance(exif_off, int):
        tags.update(_read_tiff_ifd(tiff, endian, exif_off, _EXIF_SUB_WANTED))

    gps_tags: Dict[int, object] = {}
    gps_off = tags.get(_TAG_GPS_IFD)
    if isinstance(gps_off, int):
        gps_tags = _read_tiff_ifd(tiff, endian, gps_off, _GPS_WANTED)

    return tags, gps_tags


def _parse_jpeg_exif_fast(
    image_path: str,
) -> Optional[Tuple[Dict[int, object], Dict[int, object]]]:
    """Fast pure-Python JPEG APP1 Exif reader; returns ``None`` to fall back to PIL."""
    try:
        with open(image_path, "rb") as f:
            buf = f.read(65536)
            if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
                return None
            buf_base = 0
            pos = 2
            while pos < len(buf):
                if buf[pos] != 0xFF:
                    return None
                while pos < len(buf) and buf[pos] == 0xFF:
                    pos += 1
                if pos >= len(buf):
                    return None
                marker = buf[pos]
                pos += 1
                if marker in (0xDA, 0xD9):  # SOS / EOI: no EXIF APP1 present
                    return {}, {}
                if marker in (0x00, 0x01) or (0xD0 <= marker <= 0xD8):
                    continue
                if pos + 2 > len(buf):
                    f.seek(buf_base + pos)
                    buf_base += pos
                    buf = f.read(65536)
                    if len(buf) < 2:
                        return None
                    pos = 0
                seg_len = (buf[pos] << 8) | buf[pos + 1]
                if seg_len < 2:
                    return None
                seg_end = pos + seg_len
                if marker == 0xE1:
                    if seg_end > len(buf):
                        need = seg_end - len(buf)
                        extra = f.read(need)
                        if len(extra) < need:
                            return None
                        buf += extra
                    payload_start = pos + 2
                    if buf[payload_start : payload_start + 6] == b"Exif\x00\x00":
                        return _parse_tiff_exif_tags(memoryview(buf)[payload_start + 6 : seg_end])
                if seg_end > len(buf):
                    f.seek(buf_base + seg_end)
                    buf_base += seg_end
                    buf = f.read(65536)
                    if not buf:
                        return None
                    pos = 0
                else:
                    pos = seg_end
            return None
    except Exception:
        return None


def _parse_png_exif_fast(
    image_path: str,
) -> Optional[Tuple[Dict[int, object], Dict[int, object]]]:
    """Fast PNG chunk-header EXIF reader skipping IDAT zlib decompression (~5 us vs ~11 ms in PIL)."""
    try:
        with open(image_path, "rb") as f:
            sig = f.read(8)
            if sig != b"\x89PNG\r\n\x1a\n":
                return None
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    return None
                length = int.from_bytes(hdr[:4], "big")
                ctype = hdr[4:8]
                if ctype == b"eXIf":
                    if length > 16 * 1024 * 1024:
                        return None
                    payload = f.read(length)
                    if len(payload) < length:
                        return None
                    if payload[:6] == b"Exif\x00\x00":
                        payload = payload[6:]
                    return _parse_tiff_exif_tags(memoryview(payload))
                if ctype == b"IEND":
                    return {}, {}
                if ctype in (b"tEXt", b"zTXt", b"iTXt"):
                    peek_n = min(length, 24)
                    head = f.read(peek_n)
                    if head.startswith(b"Raw profile type exif"):
                        return None  # Rare ImageMagick text-encoded EXIF -> PIL fallback
                    rem = (length - peek_n) + 4
                    if rem > 0:
                        f.seek(rem, 1)
                else:
                    f.seek(length + 4, 1)
    except Exception:
        return None


def _populate_exif_metadata(
    meta: ExifMetadata,
    tags: Dict[int, object],
    gps_tags: Dict[int, object],
    width: int,
    height: int,
) -> ExifMetadata:
    """Populate ``ExifMetadata`` fields from numeric EXIF & GPS tag dicts."""
    meta.make = str(tags.get(_TAG_MAKE, "")).strip()
    meta.model = str(tags.get(_TAG_MODEL, "")).strip()
    max_dim = float(max(width, height))

    # 1. FocalLengthIn35mmFilm
    f35 = _rational_to_float(tags.get(_TAG_FOCAL_LENGTH_35MM))
    if f35 is not None and np.isfinite(f35) and f35 > 0:
        meta.focal_length_35mm = f35
        meta.focal_length_px = (f35 / 43.27) * np.hypot(width, height)

    f_mm = _rational_to_float(tags.get(_TAG_FOCAL_LENGTH))
    if f_mm is not None and np.isfinite(f_mm) and f_mm > 0:
        meta.focal_length_mm = f_mm
        meta.sensor_width_mm = lookup_sensor_width_mm(meta.make, meta.model)
    if meta.focal_length_px is None and meta.focal_length_mm is not None:
        fpx_res = _rational_to_float(tags.get(_TAG_FOCAL_PLANE_X_RES))
        unit = _rational_to_float(tags.get(_TAG_FOCAL_PLANE_RES_UNIT))
        unit_mm = {2: 25.4, 3: 10.0, 4: 1.0, 5: 0.001}.get(unit)
        if fpx_res is not None and np.isfinite(fpx_res) and fpx_res > 0 and unit_mm is not None:
            meta.sensor_width_mm = width * unit_mm / fpx_res
            meta.focal_length_px = f_mm * fpx_res / unit_mm
        elif meta.sensor_width_mm:
            meta.focal_length_px = f_mm * max_dim / meta.sensor_width_mm

    # 4. GPS Info IFD (0x8825)
    if 2 in gps_tags and 4 in gps_tags:
        lat = _dms_to_deg(gps_tags[2], gps_tags.get(1, "N"))
        lon = _dms_to_deg(gps_tags[4], gps_tags.get(3, "E"))
        alt_raw = _rational_to_float(gps_tags.get(6, 0.0))
        alt = float(alt_raw) if (alt_raw is not None and np.isfinite(alt_raw)) else 0.0
        alt_ref = gps_tags.get(5, 0)
        if alt_ref == 1 or alt_ref == b"\x01":
            alt = -alt
        if (
            lat is not None
            and lon is not None
            and np.isfinite(lat)
            and np.isfinite(lon)
            and -90.0 <= lat <= 90.0
            and -180.0 <= lon <= 180.0
        ):
            meta.gps_lat_lon_alt = (lat, lon, alt)
    return meta


def parse_exif_metadata(image_path: str, width: int, height: int) -> ExifMetadata:
    """Extract focal length prior (px) and optional WGS84 GPS coordinates from image EXIF."""
    meta = ExifMetadata()
    fast = _parse_jpeg_exif_fast(image_path)
    if fast is None:
        fast = _parse_png_exif_fast(image_path)
    if fast is not None:
        tags, gps_tags = fast
        if not tags and not gps_tags:
            return meta
        return _populate_exif_metadata(meta, tags, gps_tags, width, height)

    # Fallback to PIL for non-JPEG/PNG formats (TIFF/WebP) or exotic EXIF layouts
    try:
        with Image.open(image_path) as im:
            exif = im.getexif()
            if not exif:
                return meta
            tags = {k: v for k, v in exif.items() if k in _IFD0_WANTED}
            try:
                ifd = exif.get_ifd(_TAG_EXIF_IFD)
                for k, v in ifd.items():
                    if k in _EXIF_SUB_WANTED:
                        tags[k] = v
            except Exception:
                pass

            gps_tags: Dict[int, object] = {}
            try:
                gps_ifd = exif.get_ifd(_TAG_GPS_IFD)
                if gps_ifd:
                    gps_tags = {k: v for k, v in gps_ifd.items() if k in _GPS_WANTED}
            except Exception:
                pass
            return _populate_exif_metadata(meta, tags, gps_tags, width, height)
    except Exception:
        return meta


def wgs84_to_enu(
    lat_lon_alt: np.ndarray,
    origin_lat_lon_alt: Optional[Tuple[float, float, float]] = None,
) -> np.ndarray:
    """Convert ``(N, 3)`` (or 1D ``(3,)``) WGS84 ``[lat_deg, lon_deg, alt_m]`` to local ENU meters."""
    raw = np.asarray(lat_lon_alt, dtype=np.float64)
    is_1d = raw.ndim == 1
    if is_1d:
        if raw.shape[0] != 3:
            raise ValueError(f"Expected (3,) or (N, 3) WGS84 array, got shape {raw.shape}")
        lla = raw.reshape(1, 3)
    elif raw.ndim == 2 and raw.shape[1] == 3:
        lla = raw
    else:
        raise ValueError(f"Expected (3,) or (N, 3) WGS84 array, got shape {raw.shape}")
    if lla.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    a = 6378137.0
    e2 = 6.69437999014e-3

    def to_ecef(lat_d, lon_d, alt):
        lat = np.radians(lat_d)
        lon = np.radians(lon_d)
        sin_lat, cos_lat = np.sin(lat), np.cos(lat)
        sin_lon, cos_lon = np.sin(lon), np.cos(lon)
        N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
        x = (N + alt) * cos_lat * cos_lon
        y = (N + alt) * cos_lat * sin_lon
        z = (N * (1.0 - e2) + alt) * sin_lat
        return np.stack([x, y, z], axis=-1)

    if origin_lat_lon_alt is None:
        finite_rows = np.nonzero(np.all(np.isfinite(lla), axis=-1))[0]
        if finite_rows.size == 0:
            out_nan = np.full_like(lla, np.nan)
            return out_nan[0] if is_1d else out_nan
        r0 = int(finite_rows[0])
        lat0, lon0, alt0 = float(lla[r0, 0]), float(lla[r0, 1]), float(lla[r0, 2])
    else:
        lat0, lon0, alt0 = (
            float(origin_lat_lon_alt[0]),
            float(origin_lat_lon_alt[1]),
            float(origin_lat_lon_alt[2]),
        )
        if not (np.isfinite(lat0) and np.isfinite(lon0) and np.isfinite(alt0)):
            raise ValueError(f"Non-finite ENU origin_lat_lon_alt: {origin_lat_lon_alt!r}")

    ecef = to_ecef(lla[:, 0], lla[:, 1], lla[:, 2])
    ecef0 = to_ecef(lat0, lon0, alt0)
    d = ecef - ecef0[None, :]

    lat0_r, lon0_r = np.radians(lat0), np.radians(lon0)
    slat, clat = np.sin(lat0_r), np.cos(lat0_r)
    slon, clon = np.sin(lon0_r), np.cos(lon0_r)
    R_enu = np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=np.float64,
    )
    out = (R_enu @ d.T).T
    return out[0] if is_1d else out

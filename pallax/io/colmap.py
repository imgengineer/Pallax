"""COLMAP-compatible Reconstruction data structures, text/binary I/O, and PLY export."""

from __future__ import annotations

from contextlib import contextmanager
import os
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from pallax.geometry.camera import CAMERA_MODEL_NAMES, CAMERA_MODEL_NUM_PARAMS, Camera
from pallax.geometry.se3 import qvec_to_rotmat_np, rotmat_to_qvec_np as rotmat_to_qvec_np


@contextmanager
def _atomic_write_stream(path: str | Path) -> Iterator[object]:
    """Yield a temporary binary file handle and atomically replace ``path`` on clean exit."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            yield f
        os.replace(tmp_path, out_path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    with _atomic_write_stream(path) as f:
        f.write(payload)


def _atomic_write_text(path: str | Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


@dataclass
class RegisteredImage:
    """COLMAP-compatible registered image record."""

    image_id: int
    name: str
    camera_id: int
    qvec: np.ndarray  # (4,) Hamilton quaternion [qw, qx, qy, qz]
    tvec: np.ndarray  # (3,) world-to-camera translation
    xys: np.ndarray  # (N_kp, 2) float64 pixel coordinates
    point3D_ids: np.ndarray  # (N_kp,) int64 (-1 if not associated with a 3D point)

    def R(self) -> np.ndarray:
        return qvec_to_rotmat_np(self.qvec)

    def camera_center(self) -> np.ndarray:
        R = self.R()
        return -R.T @ self.tvec


@dataclass
class Point3D:
    """COLMAP-compatible 3D point record."""

    point3D_id: int
    xyz: np.ndarray  # (3,) float64
    rgb: np.ndarray  # (3,) uint8
    error: float
    image_ids: np.ndarray  # (T,) int32
    point2D_idxs: np.ndarray  # (T,) int32


@dataclass
class Reconstruction:
    """Full COLMAP sparse reconstruction container."""

    cameras: Dict[int, Camera] = field(default_factory=dict)
    images: Dict[int, RegisteredImage] = field(default_factory=dict)
    points3D: Dict[int, Point3D] = field(default_factory=dict)

    def camera_centers(self, image_ids: Optional[Sequence[int]] = None) -> np.ndarray:
        """Return batched world-space camera centers ``(N, 3)`` float64 via vectorized quaternion decode."""
        imgs = [self.images[iid] for iid in image_ids] if image_ids is not None else list(self.images.values())
        if not imgs:
            return np.zeros((0, 3), dtype=np.float64)
        qvecs = np.stack([im.qvec for im in imgs], axis=0)
        tvecs = np.stack([im.tvec for im in imgs], axis=0).astype(np.float64, copy=False)
        Rs = qvec_to_rotmat_np(qvecs)
        return -np.einsum("nji,nj->ni", Rs, tvecs)

    def points3d_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return stacked ``(xyz (N, 3) float64, rgb (N, 3) uint8)`` arrays for all 3D points."""
        if not self.points3D:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)
        pts = list(self.points3D.values())
        xyz = np.stack([p.xyz for p in pts], axis=0).astype(np.float64, copy=False)
        rgb = np.stack([p.rgb for p in pts], axis=0).astype(np.uint8, copy=False)
        return xyz, rgb

    def mean_reprojection_error(self) -> float:
        if not self.points3D:
            return 0.0
        vals = [float(p.error) for p in self.points3D.values() if np.isfinite(p.error)]
        return float(np.mean(vals)) if vals else 0.0

    def mean_track_length(self) -> float:
        if not self.points3D:
            return 0.0
        return float(np.mean([len(p.image_ids) for p in self.points3D.values()]))

    def num_observations(self) -> int:
        return int(sum(len(p.image_ids) for p in self.points3D.values()))

    def summary(self) -> Dict[str, float | int]:
        return {
            "num_cameras": len(self.cameras),
            "num_registered_images": len(self.images),
            "num_points3D": len(self.points3D),
            "num_observations": self.num_observations(),
            "mean_track_length": self.mean_track_length(),
            "mean_reprojection_error_px": self.mean_reprojection_error(),
        }


# ---------------------------------------------------------------------------
# COLMAP Text Format Writers & Readers
# ---------------------------------------------------------------------------


def write_cameras_text(cameras: Dict[int, Camera], path: str | Path) -> None:
    lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {len(cameras)}",
    ]
    for cid in sorted(cameras.keys()):
        cam = cameras[cid]
        params_str = " ".join(f"{p:.10g}" for p in cam.params)
        lines.append(f"{cam.camera_id} {cam.model} {cam.width} {cam.height} {params_str}")
    _atomic_write_text(path, "\n".join(lines) + "\n")


_IMG_PT2D_DTYPE = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
_TRACK_ELEM_DTYPE = np.dtype([("iid", "<u4"), ("kidx", "<u4")])
_PT3D_HDR_DTYPE = np.dtype(
    [
        ("pid", "<u8"),
        ("xyz", "<f8", (3,)),
        ("rgb", "u1", (3,)),
        ("err", "<f8"),
        ("n_trk", "<u8"),
    ],
    align=False,
)
_IMG_HDR_STRUCT = struct.Struct("<I4d3dI")
_PT3D_HDR_STRUCT = struct.Struct("<Q3d3BdQ")


def write_images_text(images: Dict[int, RegisteredImage], path: str | Path) -> None:
    mean_obs = (
        np.mean([int(np.count_nonzero(np.asarray(img.point3D_ids) >= 0)) for img in images.values()])
        if images
        else 0.0
    )
    lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(images)}, mean observations per image: {mean_obs:.2f}",
    ]
    fmt_pt = "{:.6f} {:.6f} {}".format
    for iid in sorted(images.keys()):
        img = images[iid]
        q0, q1, q2, q3 = (float(v) for v in img.qvec)
        t0, t1, t2 = (float(v) for v in img.tvec)
        lines.append(
            f"{img.image_id} {q0:.10g} {q1:.10g} {q2:.10g} {q3:.10g} "
            f"{t0:.10g} {t1:.10g} {t2:.10g} {img.camera_id} {img.name}"
        )
        xys_arr = np.asarray(img.xys, dtype=np.float64)
        if xys_arr.shape[0] > 0:
            xs = xys_arr[:, 0].tolist()
            ys = xys_arr[:, 1].tolist()
            pids = np.asarray(img.point3D_ids, dtype=np.int64).tolist()
            lines.append(" ".join(map(fmt_pt, xs, ys, pids)))
        else:
            lines.append("")
    _atomic_write_text(path, "\n".join(lines) + "\n")


def write_points3D_text(points3D: Dict[int, Point3D], path: str | Path) -> None:
    pts = [points3D[pid] for pid in sorted(points3D.keys())]
    n_pts = len(pts)
    mean_len = (sum(len(p.image_ids) for p in pts) / n_pts) if n_pts else 0.0
    lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
        f"# Number of points: {n_pts}, mean track length: {mean_len:.4f}",
    ]
    if n_pts > 0:
        fmt_trk = "{} {}".format
        append = lines.append
        for p in pts:
            xyz = p.xyz
            rgb = p.rgb
            x, y, z = xyz.tolist() if hasattr(xyz, "tolist") else xyz
            r, g, b = rgb.tolist() if hasattr(rgb, "tolist") else rgb
            iids = p.image_ids.tolist() if hasattr(p.image_ids, "tolist") else p.image_ids
            kidxs = p.point2D_idxs.tolist() if hasattr(p.point2D_idxs, "tolist") else p.point2D_idxs
            track_str = " ".join(map(fmt_trk, iids, kidxs))
            append(
                f"{p.point3D_id} {x:.10g} {y:.10g} {z:.10g} "
                f"{int(r)} {int(g)} {int(b)} {p.error:.6g} {track_str}"
            )
    _atomic_write_text(path, "\n".join(lines) + "\n")


def read_cameras_text(path: str | Path) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in cameras file {p}: {exc}") from exc
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        elems = line.split()
        if len(elems) < 5:
            raise ValueError(f"Malformed camera line {lineno} in {p}: expected >=5 tokens, got {len(elems)}")
        try:
            cid = int(elems[0])
            model = elems[1]
            w, h = int(elems[2]), int(elems[3])
            params = np.array([float(x) for x in elems[4:]], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"Malformed camera numeric value on line {lineno} in {p}: {exc}") from exc
        if model not in CAMERA_MODEL_NUM_PARAMS:
            raise ValueError(f"Unknown camera model {model!r} on line {lineno} in {p}")
        expected_p = CAMERA_MODEL_NUM_PARAMS[model]
        if params.size != expected_p:
            raise ValueError(
                f"Camera {cid} ({model}) on line {lineno} in {p} expects {expected_p} params, got {params.size}"
            )
        cameras[cid] = Camera(camera_id=cid, model=model, width=w, height=h, params=params)
    return cameras


def read_images_text(path: str | Path) -> Dict[int, RegisteredImage]:
    images: Dict[int, RegisteredImage] = {}
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in images file {p}: {exc}") from exc
    raw_lines = [
        (lineno, ln.strip())
        for lineno, ln in enumerate(text.splitlines(), start=1)
        if not ln.strip().startswith("#")
    ]
    idx = 0
    n_lines = len(raw_lines)
    while idx < n_lines:
        lineno, header_line = raw_lines[idx]
        if not header_line:
            idx += 1
            continue
        elems = header_line.split()
        if len(elems) < 10:
            raise ValueError(f"Malformed image header on line {lineno} in {p}: expected >=10 tokens, got {len(elems)}")
        try:
            iid = int(elems[0])
            qvec = np.array([float(x) for x in elems[1:5]], dtype=np.float64)
            tvec = np.array([float(x) for x in elems[5:8]], dtype=np.float64)
            cid = int(elems[8])
        except ValueError as exc:
            raise ValueError(f"Malformed image pose on line {lineno} in {p}: {exc}") from exc
        name = " ".join(elems[9:])
        idx += 1
        pts_lineno, pts_line = raw_lines[idx] if idx < n_lines else (lineno, "")
        idx += 1
        toks = pts_line.split()
        if len(toks) % 3 != 0:
            raise ValueError(
                f"Malformed POINTS2D line {pts_lineno} for image {iid} in {p}: "
                f"token count {len(toks)} is not divisible by 3"
            )
        n2d = len(toks) // 3
        if n2d > 0:
            try:
                xys = np.empty((n2d, 2), dtype=np.float64)
                xys[:, 0] = np.fromiter((float(t) for t in toks[0::3]), dtype=np.float64, count=n2d)
                xys[:, 1] = np.fromiter((float(t) for t in toks[1::3]), dtype=np.float64, count=n2d)
                pids = np.fromiter((int(t) for t in toks[2::3]), dtype=np.int64, count=n2d)
            except ValueError as exc:
                raise ValueError(f"Malformed POINTS2D values on line {pts_lineno} in {p}: {exc}") from exc
        else:
            xys = np.zeros((0, 2), dtype=np.float64)
            pids = np.zeros((0,), dtype=np.int64)
        images[iid] = RegisteredImage(
            image_id=iid, name=name, camera_id=cid, qvec=qvec, tvec=tvec, xys=xys, point3D_ids=pids
        )
    return images


def read_points3D_text(path: str | Path) -> Dict[int, Point3D]:
    points: Dict[int, Point3D] = {}
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in points3D file {p}: {exc}") from exc
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        elems = line.split()
        if len(elems) < 8:
            raise ValueError(f"Malformed point3D line {lineno} in {p}: expected >=8 tokens, got {len(elems)}")
        track = elems[8:]
        if len(track) % 2 != 0:
            raise ValueError(
                f"Malformed track on line {lineno} in {p}: track token count {len(track)} is not even"
            )
        try:
            pid = int(elems[0])
            xyz = np.array([float(x) for x in elems[1:4]], dtype=np.float64)
            rgb_vals = [int(x) for x in elems[4:7]]
            rgb = np.clip(np.array(rgb_vals, dtype=np.int64), 0, 255).astype(np.uint8)
            err = float(elems[7])
            n_trk = len(track) // 2
            iids = np.fromiter((int(t) for t in track[0::2]), dtype=np.int32, count=n_trk)
            kidxs = np.fromiter((int(t) for t in track[1::2]), dtype=np.int32, count=n_trk)
        except ValueError as exc:
            raise ValueError(f"Malformed point3D numeric value on line {lineno} in {p}: {exc}") from exc
        points[pid] = Point3D(
            point3D_id=pid, xyz=xyz, rgb=rgb, error=err, image_ids=iids, point2D_idxs=kidxs
        )
    return points


# ---------------------------------------------------------------------------
# COLMAP Binary Format Writers & Readers (exact little-endian COLMAP spec)
# ---------------------------------------------------------------------------


def write_cameras_binary(cameras: Dict[int, Camera], path: str | Path) -> None:
    chunks = [struct.pack("<Q", len(cameras))]
    for cid in sorted(cameras.keys()):
        cam = cameras[cid]
        chunks.append(struct.pack("<IiQQ", cam.camera_id, cam.model_id, cam.width, cam.height))
        chunks.append(np.ascontiguousarray(cam.params, dtype="<f8").tobytes())
    _atomic_write_bytes(path, b"".join(chunks))


def read_cameras_binary(path: str | Path) -> Dict[int, Camera]:
    cameras: Dict[int, Camera] = {}
    p = Path(path)
    raw = p.read_bytes()
    mv = memoryview(raw)
    total_len = len(mv)
    if total_len < 8:
        raise ValueError(f"Truncated binary cameras file {p} ({total_len} bytes)")
    (num_cams,) = struct.unpack_from("<Q", mv, 0)
    pos = 8
    if num_cams * 24 > total_len - pos:
        raise ValueError(f"Corrupted cameras header in {p}: claims {num_cams} cameras in {total_len} bytes")
    for _ in range(num_cams):
        if pos + 24 > total_len:
            raise ValueError(f"Truncated camera record in {p}")
        cid, model_id, w, h = struct.unpack_from("<IiQQ", mv, pos)
        pos += 24
        if model_id not in CAMERA_MODEL_NAMES:
            raise ValueError(f"Unknown camera model_id {model_id} for camera {cid} in {p}")
        model = CAMERA_MODEL_NAMES[model_id]
        n_params = CAMERA_MODEL_NUM_PARAMS[model]
        p_bytes = 8 * n_params
        if pos + p_bytes > total_len:
            raise ValueError(f"Truncated camera parameters in {p}")
        params = np.frombuffer(mv[pos : pos + p_bytes], dtype="<f8").astype(np.float64, copy=True)
        pos += p_bytes
        cameras[cid] = Camera(camera_id=cid, model=model, width=w, height=h, params=params)
    return cameras


def write_images_binary(images: Dict[int, RegisteredImage], path: str | Path) -> None:
    chunks: List[bytes] = [struct.pack("<Q", len(images))]
    for iid in sorted(images.keys()):
        img = images[iid]
        q0, q1, q2, q3 = (float(v) for v in img.qvec)
        t0, t1, t2 = (float(v) for v in img.tvec)
        chunks.append(
            _IMG_HDR_STRUCT.pack(
                int(img.image_id),
                q0,
                q1,
                q2,
                q3,
                t0,
                t1,
                t2,
                int(img.camera_id),
            )
        )
        chunks.append(img.name.encode("utf-8") + b"\x00")
        xys_arr = np.asarray(img.xys, dtype=np.float64)
        n2d = int(xys_arr.shape[0])
        chunks.append(struct.pack("<Q", n2d))
        if n2d > 0:
            pts_buf = np.empty(n2d, dtype=_IMG_PT2D_DTYPE)
            pts_buf["x"] = xys_arr[:, 0]
            pts_buf["y"] = xys_arr[:, 1]
            pts_buf["pid"] = np.asarray(img.point3D_ids, dtype=np.int64)
            chunks.append(pts_buf.tobytes())
    _atomic_write_bytes(path, b"".join(chunks))


def read_images_binary(path: str | Path) -> Dict[int, RegisteredImage]:
    images: Dict[int, RegisteredImage] = {}
    p = Path(path)
    raw = p.read_bytes()
    mv = memoryview(raw)
    total_len = len(mv)
    if total_len < 8:
        raise ValueError(f"Truncated binary images file {p} ({total_len} bytes)")
    pos = 0
    (num_imgs,) = struct.unpack_from("<Q", mv, pos)
    pos += 8
    min_img_bytes = _IMG_HDR_STRUCT.size + 1 + 8
    if num_imgs * min_img_bytes > total_len - pos:
        raise ValueError(f"Corrupted images header in {p}: claims {num_imgs} images in {total_len} bytes")
    for _ in range(num_imgs):
        if pos + _IMG_HDR_STRUCT.size > total_len:
            raise ValueError(f"Truncated image header in {p}")
        props = _IMG_HDR_STRUCT.unpack_from(mv, pos)
        pos += _IMG_HDR_STRUCT.size
        iid = props[0]
        qvec = np.array(props[1:5], dtype=np.float64)
        tvec = np.array(props[5:8], dtype=np.float64)
        cid = props[8]
        nul = raw.find(b"\x00", pos)
        if nul < 0:
            raise ValueError(f"Unterminated image name for image {iid} in {p}")
        try:
            name = raw[pos:nul].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 image name for image {iid} in {p}: {exc}") from exc
        pos = nul + 1
        if pos + 8 > total_len:
            raise ValueError(f"Truncated 2D point count for image {iid} in {p}")
        (n2d,) = struct.unpack_from("<Q", mv, pos)
        pos += 8
        if n2d > 0:
            n_bytes = 24 * n2d
            if n_bytes > total_len - pos:
                raise ValueError(f"Truncated 2D points payload for image {iid} in {p}")
            pts_rec = np.frombuffer(mv[pos : pos + n_bytes], dtype=_IMG_PT2D_DTYPE)
            pos += n_bytes
            xys = np.empty((n2d, 2), dtype=np.float64)
            xys[:, 0] = pts_rec["x"]
            xys[:, 1] = pts_rec["y"]
            pids = np.array(pts_rec["pid"], dtype=np.int64, copy=True)
        else:
            xys = np.zeros((0, 2), dtype=np.float64)
            pids = np.zeros((0,), dtype=np.int64)
        images[iid] = RegisteredImage(
            image_id=iid, name=name, camera_id=cid, qvec=qvec, tvec=tvec, xys=xys, point3D_ids=pids
        )
    return images


def write_points3D_binary(points3D: Dict[int, Point3D], path: str | Path) -> None:
    pts = [points3D[pid] for pid in sorted(points3D.keys())]
    n_pts = len(pts)
    if n_pts == 0:
        _atomic_write_bytes(path, struct.pack("<Q", 0))
        return

    iids_list = [p.image_ids for p in pts]
    kidxs_list = [p.point2D_idxs for p in pts]
    lens = [len(a) for a in iids_list]
    total_trk = sum(lens)

    hdr = np.empty(n_pts, dtype=_PT3D_HDR_DTYPE)
    hdr["pid"] = np.fromiter((p.point3D_id for p in pts), dtype="<u8", count=n_pts)
    hdr["xyz"] = np.asarray([p.xyz for p in pts], dtype="<f8")
    hdr["rgb"] = np.asarray([p.rgb for p in pts], dtype="u1")
    hdr["err"] = np.fromiter((p.error for p in pts), dtype="<f8", count=n_pts)
    hdr["n_trk"] = np.asarray(lens, dtype="<u8")
    hdr_mv = memoryview(hdr.tobytes())
    hdr_sz = _PT3D_HDR_DTYPE.itemsize

    if total_trk > 0:
        all_trk = np.empty(total_trk, dtype=_TRACK_ELEM_DTYPE)
        all_trk["iid"] = np.concatenate(iids_list)
        all_trk["kidx"] = np.concatenate(kidxs_list)
        trk_mv = memoryview(all_trk.tobytes())
    else:
        trk_mv = memoryview(b"")

    out = bytearray(8 + hdr_sz * n_pts + 8 * total_trk)
    out[0:8] = struct.pack("<Q", n_pts)
    dst = 8
    h_off = 0
    t_off = 0
    for n_trk in lens:
        h_nxt = h_off + hdr_sz
        out[dst : dst + hdr_sz] = hdr_mv[h_off:h_nxt]
        dst += hdr_sz
        h_off = h_nxt
        if n_trk > 0:
            t_bytes = 8 * n_trk
            t_nxt = t_off + t_bytes
            out[dst : dst + t_bytes] = trk_mv[t_off:t_nxt]
            dst += t_bytes
            t_off = t_nxt
    _atomic_write_bytes(path, out)


def read_points3D_binary(path: str | Path) -> Dict[int, Point3D]:
    points: Dict[int, Point3D] = {}
    p = Path(path)
    raw = p.read_bytes()
    mv = memoryview(raw)
    total_len = len(mv)
    if total_len < 8:
        raise ValueError(f"Truncated binary points3D file {p} ({total_len} bytes)")
    pos = 0
    (num_pts,) = struct.unpack_from("<Q", mv, pos)
    pos += 8
    unpack_hdr = _PT3D_HDR_STRUCT.unpack_from
    hdr_size = _PT3D_HDR_STRUCT.size
    if num_pts * hdr_size > total_len - pos:
        raise ValueError(f"Corrupted points3D header in {p}: claims {num_pts} points in {total_len} bytes")
    if num_pts == 0:
        return points

    # Preallocate contiguous (N, 3) xyz/rgb slabs and zero-copy empty track views
    xyz_buf = np.empty((num_pts, 3), dtype=np.float64)
    rgb_buf = np.empty((num_pts, 3), dtype=np.uint8)
    empty_i32 = np.zeros((0,), dtype=np.int32)
    frombuffer = np.frombuffer
    trk_dtype = _TRACK_ELEM_DTYPE
    int32_dt = np.int32

    for idx in range(num_pts):
        if pos + hdr_size > total_len:
            raise ValueError(f"Truncated point3D header in {p}")
        pid, x, y, z, r, g, b, err, track_len = unpack_hdr(mv, pos)
        pos += hdr_size
        xyz_row = xyz_buf[idx]
        xyz_row[0] = x
        xyz_row[1] = y
        xyz_row[2] = z
        rgb_row = rgb_buf[idx]
        rgb_row[0] = r
        rgb_row[1] = g
        rgb_row[2] = b
        if track_len > 0:
            n_bytes = 8 * track_len
            if n_bytes > total_len - pos:
                raise ValueError(f"Truncated track payload for point3D {pid} in {p}")
            trk = frombuffer(mv[pos : pos + n_bytes], dtype=trk_dtype)
            pos += n_bytes
            iids = trk["iid"].astype(int32_dt, copy=True)
            kidxs = trk["kidx"].astype(int32_dt, copy=True)
        else:
            iids = empty_i32.copy()
            kidxs = empty_i32.copy()
        points[pid] = Point3D(
            point3D_id=pid, xyz=xyz_row, rgb=rgb_row, error=float(err), image_ids=iids, point2D_idxs=kidxs
        )
    return points


def write_reconstruction(
    rec: Reconstruction,
    out_dir: str | Path,
    binary: bool = True,
    text: bool = True,
) -> None:
    """Export reconstruction to COLMAP binary and/or text format plus sparse PLY."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if binary:
        write_cameras_binary(rec.cameras, out / "cameras.bin")
        write_images_binary(rec.images, out / "images.bin")
        write_points3D_binary(rec.points3D, out / "points3D.bin")
    if text:
        write_cameras_text(rec.cameras, out / "cameras.txt")
        write_images_text(rec.images, out / "images.txt")
        write_points3D_text(rec.points3D, out / "points3D.txt")
    if rec.points3D:
        xyz, rgb = rec.points3d_arrays()
        write_ply(out / "points3D.ply", xyz, rgb=rgb)


def read_reconstruction(in_dir: str | Path, binary: Optional[bool] = True) -> Reconstruction:
    in_p = Path(in_dir)
    use_bin = (in_p / "cameras.bin").is_file() if binary is None else bool(binary)
    if use_bin:
        return Reconstruction(
            cameras=read_cameras_binary(in_p / "cameras.bin"),
            images=read_images_binary(in_p / "images.bin"),
            points3D=read_points3D_binary(in_p / "points3D.bin"),
        )
    return Reconstruction(
        cameras=read_cameras_text(in_p / "cameras.txt"),
        images=read_images_text(in_p / "images.txt"),
        points3D=read_points3D_text(in_p / "points3D.txt"),
    )


def write_ply(
    path: str | Path,
    xyz: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
) -> None:
    """Write standard binary little-endian PLY point cloud (x, y, z, [nx, ny, nz], [r, g, b])."""
    xyz = np.asarray(xyz, dtype=np.float32)
    N = xyz.shape[0]
    has_n = normals is not None
    has_c = rgb is not None

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {N}",
        "property float x",
        "property float y",
        "property float z",
    ]
    dtype_fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if has_n:
        header += ["property float nx", "property float ny", "property float nz"]
        dtype_fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if has_c:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        dtype_fields += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    header.append("end_header\n")

    arr = np.empty(N, dtype=dtype_fields)
    if N > 0:
        arr["x"] = xyz[:, 0]
        arr["y"] = xyz[:, 1]
        arr["z"] = xyz[:, 2]
        if has_n:
            nrm = np.asarray(normals, dtype=np.float32)
            arr["nx"] = nrm[:, 0]
            arr["ny"] = nrm[:, 1]
            arr["nz"] = nrm[:, 2]
        if has_c:
            col = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
            arr["r"] = col[:, 0]
            arr["g"] = col[:, 1]
            arr["b"] = col[:, 2]

    with _atomic_write_stream(path) as f:
        f.write("\n".join(header).encode("ascii"))
        arr.tofile(f)


_PLY_SCALAR_DTYPES: Dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


_PLY_FLOAT_TYPES = {"float", "float32", "double", "float64"}


def _ply_rgb_to_u8(cols: np.ndarray, *, is_float: bool) -> np.ndarray:
    arr = np.asarray(cols, dtype=np.float64)
    if is_float and arr.size > 0:
        finite = arr[np.isfinite(arr)]
        if finite.size > 0 and float(np.min(finite)) >= 0.0 and float(np.max(finite)) <= 1.0:
            arr = arr * 255.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)


def read_ply(
    path: str | Path,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Read vertex ``(xyz, normals, rgb)`` from an ASCII or binary PLY file.

    Safely validates the PLY header (checking EOF, format endianness, vertex
    element scope, pre-vertex elements, and remaining file byte budget) and
    supports standard PLY scalar type aliases including float/double RGB channels.
    """
    ply_path = Path(path)
    file_size = ply_path.stat().st_size
    with open(ply_path, "rb") as f:
        fmt: Optional[str] = None
        props: List[Tuple[str, str]] = []
        n_verts = 0
        saw_vertex = False
        in_vertex = False
        ended = False
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            line = raw_line.decode("ascii", errors="replace").strip()
            if not line or line.startswith("comment ") or line == "ply":
                continue
            if line.startswith("format "):
                parts = line.split()
                if len(parts) < 2:
                    raise ValueError(f"Malformed PLY format line in {ply_path}: {line!r}")
                fmt = parts[1].lower()
            elif line.startswith("element "):
                parts = line.split()
                if len(parts) < 3:
                    raise ValueError(f"Malformed PLY element line in {ply_path}: {line!r}")
                elem_name = parts[1]
                try:
                    elem_count = int(parts[2])
                except ValueError as exc:
                    raise ValueError(f"Malformed PLY element count in {ply_path}: {line!r}") from exc
                if elem_count < 0:
                    raise ValueError(f"Negative PLY element count ({elem_count}) for '{elem_name}' in {ply_path}")
                if elem_name == "vertex":
                    n_verts = elem_count
                    saw_vertex = True
                    in_vertex = True
                else:
                    if not saw_vertex and elem_count > 0:
                        raise ValueError(
                            f"Non-empty pre-vertex PLY element '{elem_name}' ({elem_count}) is not supported in {ply_path}"
                        )
                    in_vertex = False
            elif line.startswith("property ") and in_vertex:
                if line.startswith("property list"):
                    raise ValueError(f"List properties on vertices are not supported in {ply_path}")
                parts = line.split()
                if len(parts) < 3:
                    raise ValueError(f"Malformed PLY property line in {ply_path}: {line!r}")
                props.append((parts[2], parts[1].lower()))
            elif line == "end_header":
                ended = True
                break

        if not ended:
            raise ValueError(f"Truncated PLY header (missing end_header) in {ply_path}")
        if fmt is None:
            raise ValueError(f"Missing PLY format declaration in {ply_path}")
        if not saw_vertex:
            raise ValueError(f"PLY file missing vertex element in {ply_path}")
        if len({name for name, _ in props}) != len(props):
            raise ValueError(f"Duplicate PLY vertex property names in {ply_path}")
        prop_types = dict(props)
        prop_names = set(prop_types.keys())
        if not {"x", "y", "z"}.issubset(prop_names):
            raise ValueError(f"PLY vertex element missing x/y/z coordinates in {ply_path}")

        has_n = {"nx", "ny", "nz"}.issubset(prop_names)
        has_c = {"red", "green", "blue"}.issubset(prop_names)
        rgb_is_float = has_c and any(prop_types[c] in _PLY_FLOAT_TYPES for c in ("red", "green", "blue"))

        if n_verts == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32) if has_n else None,
                np.zeros((0, 3), dtype=np.uint8) if has_c else None,
            )

        remaining_bytes = max(int(file_size) - int(f.tell()), 0)

        if fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            dtype_fields = []
            for name, ptype in props:
                code = _PLY_SCALAR_DTYPES.get(ptype)
                if code is None:
                    raise ValueError(f"Unsupported PLY property type {ptype!r} in {ply_path}")
                dtype_fields.append((name, code if code.endswith("1") else f"{endian}{code}"))
            dt = np.dtype(dtype_fields)
            required_bytes = n_verts * dt.itemsize
            if required_bytes > remaining_bytes:
                raise ValueError(
                    f"Truncated PLY binary payload in {ply_path}: header claims {n_verts} vertices "
                    f"({required_bytes} bytes), but only {remaining_bytes} bytes remain"
                )
            arr = np.fromfile(f, dtype=dt, count=n_verts)
            if arr.shape[0] < n_verts:
                raise ValueError(f"Truncated PLY binary payload in {ply_path}: expected {n_verts} vertices, got {arr.shape[0]}")
            xyz = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32)
            normals = (
                np.column_stack([arr["nx"], arr["ny"], arr["nz"]]).astype(np.float32)
                if has_n
                else None
            )
            rgb = (
                _ply_rgb_to_u8(np.column_stack([arr["red"], arr["green"], arr["blue"]]), is_float=rgb_is_float)
                if has_c
                else None
            )
            return xyz, normals, rgb

        if fmt == "ascii":
            if n_verts * max(2 * len(props), 1) > remaining_bytes:
                raise ValueError(
                    f"Truncated ASCII PLY payload in {ply_path}: header claims {n_verts} vertices "
                    f"but only {remaining_bytes} bytes remain"
                )
            name_to_col = {name: idx for idx, (name, _) in enumerate(props)}
            rows = []
            for _ in range(n_verts):
                raw_line = f.readline()
                if not raw_line:
                    raise ValueError(f"Truncated ASCII PLY payload in {ply_path}: expected {n_verts} vertices")
                try:
                    toks = raw_line.decode("ascii").strip().split()
                except UnicodeDecodeError as exc:
                    raise ValueError(f"Non-ASCII bytes in ASCII PLY vertex row in {ply_path}: {exc}") from exc
                if len(toks) < len(props):
                    raise ValueError(f"Malformed ASCII PLY vertex row in {ply_path}")
                try:
                    rows.append([float(toks[c]) for c in range(len(props))])
                except ValueError as exc:
                    raise ValueError(f"Malformed numeric value in ASCII PLY vertex row in {ply_path}: {exc}") from exc
            mat = np.asarray(rows, dtype=np.float64)
            xyz = mat[:, [name_to_col["x"], name_to_col["y"], name_to_col["z"]]].astype(np.float32)
            normals = (
                mat[:, [name_to_col["nx"], name_to_col["ny"], name_to_col["nz"]]].astype(np.float32)
                if has_n
                else None
            )
            rgb = (
                _ply_rgb_to_u8(
                    mat[:, [name_to_col["red"], name_to_col["green"], name_to_col["blue"]]],
                    is_float=rgb_is_float,
                )
                if has_c
                else None
            )
            return xyz, normals, rgb

        raise ValueError(f"Unsupported PLY format {fmt!r} in {ply_path}")

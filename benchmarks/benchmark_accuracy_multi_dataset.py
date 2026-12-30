"""Multi-dataset quantitative accuracy benchmark: Pallax vs Official COLMAP (pycolmap-cuda12).

Evaluates 6 diverse public datasets on the same GPU (with strict subprocess isolation):
  1. sceaux_castle  (11 outdoor DSLR imgs, SIMPLE_RADIAL, Dense MVS)
  2. eth3d_pipes    (14 indoor weak-texture imgs, PINHOLE, Dense MVS, FARO laser-scanner GT)
  3. eth3d_terrace  (23 outdoor wide-baseline imgs, PINHOLE, Dense MVS, FARO laser-scanner GT)
  4. eth3d_office   (26 indoor white-wall imgs, PINHOLE, Sparse, FARO laser-scanner GT)
  5. eth3d_courtyard (38 outdoor plaza imgs, PINHOLE, Sparse, FARO laser-scanner GT)
  6. south_building (128 outdoor campus imgs, SIMPLE_RADIAL, Sparse)

Metrics:
  - Sparse SfM (Incremental + Global/GLOMAP): registration rate, 3D points, track length,
    observation-weighted & median reprojection error (px), focal error (%).
  - Pose Sim(3) accuracy (Umeyama): direct Pallax vs Official COLMAP agreement AND,
    for all 4 ETH3D scenes, both systems directly against FARO laser-scanner metric GT (mm / deg).
  - Dense MVS + Stereo Fusion point-cloud accuracy (cKDTree bidirectional):
    Accuracy, Completeness, Chamfer, F-score @ 1%/2% radius (and @ 2cm/5cm on ETH3D).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    kind: str  # "sceaux", "eth3d", "zip"
    url: str
    camera_model: str
    max_image_size: int
    max_num_features: int
    dense: bool
    has_gt: bool
    expected_images: int


DATASETS: List[DatasetSpec] = [
    DatasetSpec(
        name="sceaux_castle",
        kind="sceaux",
        url="https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/",
        camera_model="SIMPLE_RADIAL",
        max_image_size=1200,
        max_num_features=4096,
        dense=True,
        has_gt=False,
        expected_images=11,
    ),
    DatasetSpec(
        name="eth3d_pipes",
        kind="eth3d",
        url="https://www.eth3d.net/data/pipes_dslr_undistorted.7z",
        camera_model="PINHOLE",
        max_image_size=1600,
        max_num_features=8192,
        dense=True,
        has_gt=True,
        expected_images=14,
    ),
    DatasetSpec(
        name="eth3d_terrace",
        kind="eth3d",
        url="https://www.eth3d.net/data/terrace_dslr_undistorted.7z",
        camera_model="PINHOLE",
        max_image_size=1600,
        max_num_features=8192,
        dense=True,
        has_gt=True,
        expected_images=23,
    ),
    DatasetSpec(
        name="eth3d_office",
        kind="eth3d",
        url="https://www.eth3d.net/data/office_dslr_undistorted.7z",
        camera_model="PINHOLE",
        max_image_size=1600,
        max_num_features=8192,
        dense=False,
        has_gt=True,
        expected_images=26,
    ),
    DatasetSpec(
        name="eth3d_courtyard",
        kind="eth3d",
        url="https://www.eth3d.net/data/courtyard_dslr_undistorted.7z",
        camera_model="PINHOLE",
        max_image_size=1600,
        max_num_features=4096,
        dense=False,
        has_gt=True,
        expected_images=38,
    ),
    DatasetSpec(
        name="south_building",
        kind="zip",
        url="https://cvg-data.inf.ethz.ch/local-feature-evaluation-schoenberger2017/South-Building.zip",
        camera_model="SIMPLE_RADIAL",
        max_image_size=1200,
        max_num_features=4096,
        dense=False,
        has_gt=False,
        expected_images=128,
    ),
]
DATASET_BY_NAME: Dict[str, DatasetSpec] = {d.name: d for d in DATASETS}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _count_images(img_dir: Path) -> int:
    if not img_dir.is_dir():
        return 0
    return sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"[download] {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "pallax-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as f:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(100 * done / total)
                if pct >= last_pct + 20:
                    print(f"  {pct}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dst)


def ensure_dataset(spec: DatasetSpec, data_root: Path) -> Tuple[Path, Optional[Path]]:
    """Download/extract dataset and return (image_dir, gt_dir_or_None)."""
    ds_dir = data_root / spec.name
    ds_dir.mkdir(parents=True, exist_ok=True)

    if spec.kind == "sceaux":
        img_dir = ds_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for k in range(11):
            fname = f"100_{7100 + k}.JPG"
            dst = img_dir / fname
            if not (dst.exists() and dst.stat().st_size > 10_000):
                _download_file(spec.url + fname, dst)
        return img_dir, None

    if spec.kind == "eth3d":
        img_matches = list(ds_dir.rglob("dslr_images_undistorted"))
        gt_matches = list(ds_dir.rglob("dslr_calibration_undistorted"))
        if img_matches and gt_matches and _count_images(img_matches[0]) >= 2:
            return img_matches[0], gt_matches[0]
        archive = ds_dir / Path(spec.url).name
        if not archive.exists() or archive.stat().st_size < 1_000_000:
            _download_file(spec.url, archive)
        sevenz = shutil.which("7z") or shutil.which("7za")
        if not sevenz:
            raise RuntimeError("7z not found on PATH; install p7zip-full first")
        print(f"[extract] {sevenz} x -y {archive} -o{ds_dir}", flush=True)
        subprocess.run([sevenz, "x", "-y", str(archive), f"-o{ds_dir}"], check=True)
        archive.unlink(missing_ok=True)
        img_matches = [p for p in ds_dir.rglob("dslr_images_undistorted") if p.is_dir()]
        gt_matches = [p for p in ds_dir.rglob("dslr_calibration_undistorted") if p.is_dir()]
        if not img_matches or not gt_matches:
            raise RuntimeError(f"Could not find ETH3D dirs inside {ds_dir}")
        return img_matches[0], gt_matches[0]

    if spec.kind == "zip":
        existing_dirs = [
            p for p in [ds_dir, *ds_dir.rglob("*")] if p.is_dir() and _count_images(p) >= 50
        ]
        if existing_dirs:
            return sorted(existing_dirs, key=lambda p: _count_images(p), reverse=True)[0], None
        archive = ds_dir / Path(spec.url).name
        if not archive.exists() or archive.stat().st_size < 1_000_000:
            _download_file(spec.url, archive)
        print(f"[extract] zipfile {archive} -> {ds_dir}", flush=True)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(ds_dir)
        archive.unlink(missing_ok=True)
        img_dirs = [
            p for p in [ds_dir, *ds_dir.rglob("*")] if p.is_dir() and _count_images(p) >= 50
        ]
        if not img_dirs:
            raise RuntimeError(f"Could not find extracted image dir inside {ds_dir}")
        return sorted(img_dirs, key=lambda p: _count_images(p), reverse=True)[0], None

    raise ValueError(f"Unknown dataset kind: {spec.kind}")


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry, Camera/Pose Readers & PLY Reader (no JAX GPU needed)
# ---------------------------------------------------------------------------

CAMERA_MODEL_ID_TO_NAME = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE",
}

CAMERA_MODEL_NUM_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}


def qvec_to_rotmat_np(qvec: np.ndarray) -> np.ndarray:
    """Hamilton quaternion [qw, qx, qy, qz] -> 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-15)
    qw, qx, qy, qz = q
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def camera_focal_px_and_norm(model: str, width: int, height: int, params: np.ndarray) -> Tuple[float, float]:
    if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
        f_px = 0.5 * (float(params[0]) + float(params[1]))
    else:
        f_px = float(params[0])
    denom = max(float(width), float(height), 1.0)
    return f_px, f_px / denom


def read_eth3d_gt_poses(gt_dir: Path) -> Dict[str, dict]:
    """Blank-line-safe reader for ETH3D dslr_calibration_undistorted/{cameras,images}.txt.

    Preserves blank lines in images.txt so images with empty POINTS2D lines never desync pairs.
    Skips points3D.txt completely.
    """
    cam_path = gt_dir / "cameras.txt"
    img_path = gt_dir / "images.txt"
    cams: Dict[int, Tuple[str, int, int, np.ndarray]] = {}
    for line in cam_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        cid = int(toks[0])
        model = toks[1]
        w, h = int(toks[2]), int(toks[3])
        params = np.array([float(x) for x in toks[4:]], dtype=np.float64)
        cams[cid] = (model, w, h, params)

    # Keep blank lines; strip only comment lines starting with '#'.
    lines = [
        ln
        for ln in img_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not ln.lstrip().startswith("#")
    ]
    poses: Dict[str, dict] = {}
    i = 0
    while i < len(lines):
        header = lines[i].strip()
        if not header:
            i += 1
            continue
        toks = header.split(maxsplit=9)
        if len(toks) < 10:
            raise ValueError(f"Malformed ETH3D images.txt header at line {i}: {header!r}")
        qvec = np.array([float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
        tvec = np.array([float(toks[5]), float(toks[6]), float(toks[7])], dtype=np.float64)
        cid = int(toks[8])
        name = Path(toks[9]).name
        R = qvec_to_rotmat_np(qvec)
        C = -R.T @ tvec
        model, w, h, params = cams[cid]
        f_px, f_norm = camera_focal_px_and_norm(model, w, h, params)
        poses[name] = {
            "R": R,
            "t": tvec,
            "C": C,
            "camera_id": cid,
            "f_px": f_px,
            "f_norm": f_norm,
            "width": w,
            "height": h,
            "model": model,
        }
        # Advance past header AND the paired POINTS2D line (even if blank!).
        i += 2
    return poses


def read_colmap_model_bin(model_dir: Path) -> Tuple[Dict[str, dict], Dict[str, object]]:
    """Read COLMAP binary reconstruction (cameras.bin, images.bin, points3D.bin) in pure NumPy."""
    cams: Dict[int, Tuple[str, int, int, np.ndarray]] = {}
    with (model_dir / "cameras.bin").open("rb") as f:
        (n_cams,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_cams):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            model = CAMERA_MODEL_ID_TO_NAME.get(mid, f"MODEL_{mid}")
            n_params = CAMERA_MODEL_NUM_PARAMS.get(model, 0)
            params = np.array(struct.unpack(f"<{n_params}d", f.read(8 * n_params)), dtype=np.float64)
            cams[cid] = (model, int(w), int(h), params)

    poses: Dict[str, dict] = {}
    with (model_dir / "images.bin").open("rb") as f:
        (n_imgs,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_imgs):
            _iid = struct.unpack("<I", f.read(4))[0]
            qvec = np.array(struct.unpack("<4d", f.read(32)), dtype=np.float64)
            tvec = np.array(struct.unpack("<3d", f.read(24)), dtype=np.float64)
            (cid,) = struct.unpack("<I", f.read(4))
            name_bytes = bytearray()
            while True:
                b = f.read(1)
                if not b or b == b"\x00":
                    break
                name_bytes.extend(b)
            name = Path(name_bytes.decode("utf-8", errors="replace")).name
            (n_pts2d,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n_pts2d, os.SEEK_CUR)
            R = qvec_to_rotmat_np(qvec)
            C = -R.T @ tvec
            model, w, h, params = cams[cid]
            f_px, f_norm = camera_focal_px_and_norm(model, w, h, params)
            poses[name] = {
                "R": R,
                "t": tvec,
                "C": C,
                "camera_id": cid,
                "f_px": f_px,
                "f_norm": f_norm,
                "width": w,
                "height": h,
                "model": model,
            }

    errs: List[float] = []
    tlens: List[int] = []
    with (model_dir / "points3D.bin").open("rb") as f:
        (n_pts,) = struct.unpack("<Q", f.read(8))
        for _ in range(n_pts):
            hdr = struct.unpack("<Q3d3BdQ", f.read(51))
            err = float(hdr[7])
            tlen = int(hdr[8])
            f.seek(8 * tlen, os.SEEK_CUR)
            errs.append(err)
            tlens.append(tlen)

    errs_arr = np.array(errs, dtype=np.float64)
    tlens_arr = np.array(tlens, dtype=np.float64)
    total_obs = float(np.sum(tlens_arr)) if tlens_arr.size else 0.0
    obs_mean_err = float(np.sum(errs_arr * tlens_arr) / total_obs) if total_obs > 0 else 0.0
    first_cam = next(iter(cams.values())) if cams else None
    f_px_main, f_norm_main = (
        camera_focal_px_and_norm(first_cam[0], first_cam[1], first_cam[2], first_cam[3])
        if first_cam is not None
        else (0.0, 0.0)
    )
    stats: Dict[str, object] = {
        "num_registered_images": len(poses),
        "num_points3D": int(n_pts),
        "num_observations": int(total_obs),
        "mean_track_length": float(np.mean(tlens_arr)) if tlens_arr.size else 0.0,
        "median_track_length": float(np.median(tlens_arr)) if tlens_arr.size else 0.0,
        "obs_mean_reproj_px": obs_mean_err,
        "point_mean_reproj_px": float(np.mean(errs_arr)) if errs_arr.size else 0.0,
        "point_median_reproj_px": float(np.median(errs_arr)) if errs_arr.size else 0.0,
        "focal_px": f_px_main,
        "focal_norm": f_norm_main,
    }
    return poses, stats


def find_largest_binary_model(sparse_root: Path) -> Optional[Path]:
    """Select the sub-model directory with largest (num_registered_images, num_points3D)."""
    if not sparse_root.is_dir():
        return None
    candidates: List[Path] = []
    if (sparse_root / "images.bin").is_file() and (sparse_root / "cameras.bin").is_file():
        candidates.append(sparse_root)
    for child in sorted(sparse_root.iterdir()):
        if child.is_dir() and (child / "images.bin").is_file() and (child / "cameras.bin").is_file():
            candidates.append(child)
    if not candidates:
        return None
    best_path: Optional[Path] = None
    best_key = (-1, -1)
    for cand in candidates:
        try:
            with (cand / "images.bin").open("rb") as f:
                (n_imgs,) = struct.unpack("<Q", f.read(8))
            with (cand / "points3D.bin").open("rb") as f:
                (n_pts,) = struct.unpack("<Q", f.read(8))
            key = (int(n_imgs), int(n_pts))
            if key > best_key:
                best_key = key
                best_path = cand
        except Exception:
            continue
    return best_path


def umeyama_sim3_np(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) (s, R, t) minimizing ||s R src_i + t - dst_i||."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / max(src.shape[0], 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(sc * sc, axis=-1)))
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def eval_pose_sim3(
    est_poses: Dict[str, dict],
    ref_poses: Dict[str, dict],
    metric_units: bool = False,
) -> Tuple[Optional[dict], Optional[Tuple[float, np.ndarray, np.ndarray]]]:
    common = sorted(set(est_poses.keys()) & set(ref_poses.keys()))
    if len(common) < 3:
        return None, None
    c_est = np.stack([est_poses[n]["C"] for n in common], axis=0)
    c_ref = np.stack([ref_poses[n]["C"] for n in common], axis=0)
    s, R_al, t_al = umeyama_sim3_np(c_est, c_ref)
    c_aligned = (s * (R_al @ c_est.T)).T + t_al
    pos_errs = np.linalg.norm(c_aligned - c_ref, axis=-1)

    rot_errs = []
    focal_rel_errs = []
    for n in common:
        R_est_al = est_poses[n]["R"] @ R_al.T
        R_rel = R_est_al @ ref_poses[n]["R"].T
        cos_a = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
        rot_errs.append(math.degrees(math.acos(cos_a)))
        fn_ref = ref_poses[n]["f_norm"]
        fn_est = est_poses[n]["f_norm"]
        if fn_ref > 1e-8 and fn_est > 1e-8:
            focal_rel_errs.append(abs(fn_est - fn_ref) / fn_ref * 100.0)

    rot_arr = np.array(rot_errs, dtype=np.float64)
    med_center = np.median(c_ref, axis=0)
    dists_ref = np.linalg.norm(c_ref - med_center, axis=-1)
    ref_radius = float(np.median(dists_ref))
    if ref_radius < 1e-9:
        ref_radius = float(np.mean(dists_ref))
    ref_radius = max(ref_radius, 1e-9)

    ate_rmse = float(np.sqrt(np.mean(pos_errs ** 2)))
    ate_med = float(np.median(pos_errs))
    ate_max = float(np.max(pos_errs))

    res: dict = {
        "num_common": len(common),
        "num_est": len(est_poses),
        "num_ref": len(ref_poses),
        "scale": float(s),
        "ref_radius": ref_radius,
        "ate_rmse": ate_rmse,
        "ate_median": ate_med,
        "ate_max": ate_max,
        "ate_rmse_pct_radius": ate_rmse / ref_radius * 100.0,
        "ate_median_pct_radius": ate_med / ref_radius * 100.0,
        "rot_median_deg": float(np.median(rot_arr)),
        "rot_mean_deg": float(np.mean(rot_arr)),
        "rot_max_deg": float(np.max(rot_arr)),
        "pct_rot_lt_0_1deg": float(np.mean(rot_arr < 0.1) * 100.0),
        "pct_rot_lt_0_5deg": float(np.mean(rot_arr < 0.5) * 100.0),
        "pct_rot_lt_1_0deg": float(np.mean(rot_arr < 1.0) * 100.0),
        "focal_rel_err_pct": float(np.median(focal_rel_errs)) if focal_rel_errs else None,
    }
    if metric_units:
        res["ate_rmse_mm"] = ate_rmse * 1000.0
        res["ate_median_mm"] = ate_med * 1000.0
        res["ate_max_mm"] = ate_max * 1000.0
    return res, (s, R_al, t_al)


PLY_TYPE_TO_DTYPE = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def read_ply_xyz(path: Path) -> np.ndarray:
    """Read (x, y, z) vertices from binary_little_endian or ascii PLY files."""
    with path.open("rb") as f:
        fmt = ""
        n_verts = 0
        in_vertex = False
        props: List[Tuple[str, str]] = []
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"Malformed PLY (no end_header): {path}")
            line = raw.decode("ascii", errors="ignore").strip()
            if line == "end_header":
                break
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                if parts[1] == "vertex":
                    in_vertex = True
                    n_verts = int(parts[2])
                else:
                    in_vertex = False
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    raise ValueError(f"Unexpected list property in vertex section of {path}: {line}")
                props.append((parts[1], parts[2]))

        if n_verts <= 0:
            return np.zeros((0, 3), dtype=np.float64)

        if fmt == "binary_little_endian":
            dtype = np.dtype([(name, PLY_TYPE_TO_DTYPE[ptype]) for ptype, name in props])
            arr = np.fromfile(f, dtype=dtype, count=n_verts)
            return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)
        if fmt == "ascii":
            names = [name for _, name in props]
            ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
            pts = np.empty((n_verts, 3), dtype=np.float64)
            for k in range(n_verts):
                toks = f.readline().decode("ascii").split()
                pts[k, 0] = float(toks[ix])
                pts[k, 1] = float(toks[iy])
                pts[k, 2] = float(toks[iz])
            return pts
        raise ValueError(f"Unsupported PLY format {fmt!r} in {path}")


def eval_dense_clouds(
    jax_ply: Path,
    colmap_ply: Path,
    sim3_jax_to_colmap: Tuple[float, np.ndarray, np.ndarray],
    scale_colmap_to_meters: Optional[float] = None,
) -> dict:
    from scipy.spatial import cKDTree

    p_jax = read_ply_xyz(jax_ply)
    p_col = read_ply_xyz(colmap_ply)
    if p_jax.shape[0] == 0 or p_col.shape[0] == 0:
        return {
            "jax_points": int(p_jax.shape[0]),
            "colmap_points": int(p_col.shape[0]),
            "error": "empty point cloud",
        }

    s, R_al, t_al = sim3_jax_to_colmap
    p_jax_al = (s * (R_al @ p_jax.T)).T + t_al

    # Cap query sets if extraordinarily large to keep memory/time modest on CPU.
    rng = np.random.default_rng(0)
    q_jax = p_jax_al if p_jax_al.shape[0] <= 250_000 else p_jax_al[rng.choice(p_jax_al.shape[0], 250_000, replace=False)]
    q_col = p_col if p_col.shape[0] <= 250_000 else p_col[rng.choice(p_col.shape[0], 250_000, replace=False)]

    tree_col = cKDTree(p_col)
    tree_jax = cKDTree(p_jax_al)
    d_acc, _ = tree_col.query(q_jax, k=1, workers=-1)
    d_comp, _ = tree_jax.query(q_col, k=1, workers=-1)

    centroid = np.median(p_col, axis=0)
    scene_radius = float(np.median(np.linalg.norm(p_col - centroid, axis=-1)))
    p10 = np.percentile(p_col, 10, axis=0)
    p90 = np.percentile(p_col, 90, axis=0)
    bbox_half_diag = float(0.5 * np.linalg.norm(p90 - p10))
    scene_radius = max(scene_radius, 1e-9)

    def _fscore(tau: float) -> Tuple[float, float, float]:
        prec = float(np.mean(d_acc <= tau))
        rec = float(np.mean(d_comp <= tau))
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec * 100.0, rec * 100.0, f1 * 100.0

    p1, r1, f1 = _fscore(0.01 * scene_radius)
    p2, r2, f2 = _fscore(0.02 * scene_radius)

    acc_mean = float(np.mean(d_acc))
    comp_mean = float(np.mean(d_comp))
    acc_med = float(np.median(d_acc))
    comp_med = float(np.median(d_comp))

    out: dict = {
        "jax_points": int(p_jax.shape[0]),
        "colmap_points": int(p_col.shape[0]),
        "point_ratio_jax_to_colmap": float(p_jax.shape[0] / max(p_col.shape[0], 1)),
        "scene_radius": scene_radius,
        "bbox_half_diag_p10_p90": bbox_half_diag,
        "acc_median_pct_radius": acc_med / scene_radius * 100.0,
        "acc_mean_pct_radius": acc_mean / scene_radius * 100.0,
        "acc_p90_pct_radius": float(np.percentile(d_acc, 90)) / scene_radius * 100.0,
        "comp_median_pct_radius": comp_med / scene_radius * 100.0,
        "comp_mean_pct_radius": comp_mean / scene_radius * 100.0,
        "comp_p90_pct_radius": float(np.percentile(d_comp, 90)) / scene_radius * 100.0,
        "chamfer_mean_pct_radius": 0.5 * (acc_mean + comp_mean) / scene_radius * 100.0,
        "chamfer_median_pct_radius": 0.5 * (acc_med + comp_med) / scene_radius * 100.0,
        "precision_1pct": p1,
        "recall_1pct": r1,
        "f1_1pct": f1,
        "precision_2pct": p2,
        "recall_2pct": r2,
        "f1_2pct": f2,
    }
    if scale_colmap_to_meters is not None and scale_colmap_to_meters > 0:
        to_mm = scale_colmap_to_meters * 1000.0
        d_acc_mm = d_acc * to_mm
        d_comp_mm = d_comp * to_mm
        p20 = float(np.mean(d_acc_mm <= 20.0))
        r20 = float(np.mean(d_comp_mm <= 20.0))
        f20 = 2.0 * p20 * r20 / (p20 + r20) if (p20 + r20) > 0 else 0.0
        p50 = float(np.mean(d_acc_mm <= 50.0))
        r50 = float(np.mean(d_comp_mm <= 50.0))
        f50 = 2.0 * p50 * r50 / (p50 + r50) if (p50 + r50) > 0 else 0.0
        out.update(
            {
                "acc_median_mm": float(np.median(d_acc_mm)),
                "acc_mean_mm": float(np.mean(d_acc_mm)),
                "acc_p90_mm": float(np.percentile(d_acc_mm, 90)),
                "comp_median_mm": float(np.median(d_comp_mm)),
                "comp_mean_mm": float(np.mean(d_comp_mm)),
                "comp_p90_mm": float(np.percentile(d_comp_mm, 90)),
                "chamfer_mean_mm": 0.5 * (float(np.mean(d_acc_mm)) + float(np.mean(d_comp_mm))),
                "chamfer_median_mm": 0.5 * (float(np.median(d_acc_mm)) + float(np.median(d_comp_mm))),
                "precision_2cm": p20 * 100.0,
                "recall_2cm": r20 * 100.0,
                "f1_2cm": f20 * 100.0,
                "precision_5cm": p50 * 100.0,
                "recall_5cm": r50 * 100.0,
                "f1_5cm": f50 * 100.0,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Isolated Subprocess Workers
# ---------------------------------------------------------------------------

def _all_images_same_size(img_dir: Path) -> bool:
    """Return True if all images in ``img_dir`` share the exact same (W, H) dimensions."""
    from PIL import Image

    dims: set[Tuple[int, int]] = set()
    for p in sorted(img_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            with Image.open(p) as im:
                dims.add(im.size)
            if len(dims) > 1:
                return False
    return True


def _worker_jax(spec: DatasetSpec, img_dir: Path, ws_dir: Path, out_json: Path) -> None:
    from pallax.config import PipelineConfig
    from pallax.io.database import ColmapDatabase
    from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper
    from pallax.io.colmap import write_reconstruction
    from pallax.pipeline import run_colmap_pipeline
    from pallax.solvers.sfm import ImageMeta

    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig()
    cfg = cfg.replace(
        sift=cfg.sift.replace(
            num_octaves=4,
            max_image_size=spec.max_image_size,
            max_num_features=spec.max_num_features,
        ),
        match=cfg.match.replace(max_ratio=0.80, mode="exhaustive"),
        sfm=cfg.sfm.replace(
            camera_model=spec.camera_model,
            shared_camera=_all_images_same_size(img_dir),
        ),
        run_dense=spec.dense,
        export_binary=True,
        export_text=False,
    )
    if spec.dense:
        cfg = cfg.replace(
            mvs=cfg.mvs.replace(
                max_image_size=480,
                multiscale=True,
                num_src_images=5,
                window_radius=2,
                window_step=2,
                num_iterations=5,
                geom_consistency=True,
                geom_consistency_iters=2,
            ),
            fusion=cfg.fusion.replace(
                min_num_consistent=2,
                max_depth_error=0.01,
                max_normal_error_deg=10.0,
                max_reproj_error=2.0,
                max_ncc_cost=0.55,
            ),
        )

    meta: dict = {"dataset": spec.name, "status": "ok"}
    t_inc_start = time.perf_counter()
    res = run_colmap_pipeline(
        img_dir,
        ws_dir,
        config=cfg,
        mapper_type="incremental",
        mesher="none",
        save_database=True,
        verbose=True,
    )
    meta["inc_wall_sec"] = round(time.perf_counter() - t_inc_start, 3)
    meta["timings_sec"] = dict(res.report.get("timings_sec", {}))
    meta["mean_keypoints_per_image"] = res.report.get("mean_keypoints_per_image")
    meta["num_matched_pairs"] = res.report.get("num_matched_pairs")
    meta["num_verified_pairs"] = res.report.get("num_verified_pairs")
    meta["dense_num_points"] = res.report.get("dense_num_points", 0)
    meta["num_inc_models"] = len(res.all_reconstructions)

    best_inc = max(res.all_reconstructions, key=lambda r: (len(r.images), len(r.points3D)))
    write_reconstruction(best_inc, ws_dir / "sparse_inc" / "0", binary=True, text=False)
    meta["inc_best_dir"] = str(ws_dir / "sparse_inc" / "0")

    # Global SfM (GLOMAP-style) reusing the exact same database.db
    db_path = ws_dir / "database.db"
    t0 = time.perf_counter()
    try:
        with ColmapDatabase(db_path) as db:
            cams = db.read_cameras()
            imgs = db.read_images()
            feats = db.read_all_features()
            tvgs = db.read_all_two_view_geometries()
        metas = {
            iid: ImageMeta(image_id=iid, name=name, camera_id=cid, rgb=None)
            for iid, (name, cid) in imgs.items()
        }
        gmapper = GlobalSfMMapper(cams, metas, feats, tvgs, config=GlobalSfMConfig())
        g_recs = gmapper.reconstruct_all(verbose=True)
        meta["global_sfm_sec"] = round(time.perf_counter() - t0, 3)
        if g_recs:
            best_glob = max(g_recs, key=lambda r: (len(r.images), len(r.points3D)))
            write_reconstruction(best_glob, ws_dir / "sparse_glob" / "0", binary=True, text=False)
            meta["glob_best_dir"] = str(ws_dir / "sparse_glob" / "0")
            meta["num_glob_models"] = len(g_recs)
        else:
            meta["global_error"] = "no global reconstructions returned"
    except Exception as exc:
        meta["global_sfm_sec"] = round(time.perf_counter() - t0, 3)
        meta["global_error"] = repr(exc)

    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _worker_colmap(spec: DatasetSpec, img_dir: Path, ws_dir: Path, out_json: Path) -> None:
    import pycolmap

    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "database.db"
    sparse_inc_dir = ws_dir / "sparse_inc"
    sparse_glob_dir = ws_dir / "sparse_glob"
    dense_dir = ws_dir / "dense"
    sparse_inc_dir.mkdir(parents=True, exist_ok=True)
    sparse_glob_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    timings: Dict[str, float] = {}
    meta: dict = {
        "dataset": spec.name,
        "pycolmap_version": pycolmap.__version__,
        "pycolmap_has_cuda": bool(getattr(pycolmap, "has_cuda", False)),
    }

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = spec.camera_model
    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.max_image_size = spec.max_image_size
    ext_opts.sift.num_octaves = 4
    ext_opts.sift.max_num_features = spec.max_num_features

    # 1. Feature Extraction
    cam_mode = pycolmap.CameraMode.SINGLE if _all_images_same_size(img_dir) else pycolmap.CameraMode.AUTO
    t0 = time.perf_counter()
    sift_dev = "cuda"
    try:
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=cam_mode,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cuda,
        )
    except Exception as exc:
        print(f"[pycolmap] CUDA SIFT failed ({exc}); falling back to CPU", flush=True)
        sift_dev = "cpu"
        db_path.unlink(missing_ok=True)
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=cam_mode,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cpu,
        )
    timings["feature_extraction"] = round(time.perf_counter() - t0, 3)
    meta["sift_device"] = sift_dev

    # 2. Exhaustive Matching + Two-View Verification
    match_opts = pycolmap.FeatureMatchingOptions()
    t0 = time.perf_counter()
    match_dev = "cuda"
    try:
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.cuda,
        )
    except Exception as exc:
        print(f"[pycolmap] CUDA match failed ({exc}); falling back to CPU", flush=True)
        match_dev = "cpu"
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.cpu,
        )
    timings["matching_and_verification"] = round(time.perf_counter() - t0, 3)
    meta["match_device"] = match_dev

    # 3A. Incremental Mapping
    t0 = time.perf_counter()
    inc_maps = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(img_dir),
        output_path=str(sparse_inc_dir),
    )
    timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
    if inc_maps:
        best_inc_idx = max(
            inc_maps.keys(),
            key=lambda k: (int(inc_maps[k].num_reg_images()), int(inc_maps[k].num_points3D())),
        )
        best_inc_dir = sparse_inc_dir / str(best_inc_idx)
        meta["inc_best_dir"] = str(best_inc_dir)
        meta["num_inc_models"] = len(inc_maps)
    else:
        best_inc_dir = None
        meta["inc_error"] = "no incremental models produced"

    # 3B. Global Mapping (GLOMAP)
    t0 = time.perf_counter()
    try:
        glob_maps = pycolmap.global_mapping(
            database_path=str(db_path),
            image_path=str(img_dir),
            output_path=str(sparse_glob_dir),
        )
        timings["global_sfm"] = round(time.perf_counter() - t0, 3)
        if glob_maps:
            best_glob_idx = max(
                glob_maps.keys(),
                key=lambda k: (int(glob_maps[k].num_reg_images()), int(glob_maps[k].num_points3D())),
            )
            meta["glob_best_dir"] = str(sparse_glob_dir / str(best_glob_idx))
            meta["num_glob_models"] = len(glob_maps)
        else:
            meta["global_error"] = "no global models produced"
    except Exception as exc:
        timings["global_sfm"] = round(time.perf_counter() - t0, 3)
        meta["global_error"] = repr(exc)

    # 4-6. Dense MVS + Stereo Fusion
    if spec.dense and best_inc_dir is not None and best_inc_dir.is_dir():
        try:
            undist_opts = pycolmap.UndistortCameraOptions()
            undist_opts.max_image_size = 480
            t0 = time.perf_counter()
            pycolmap.undistort_images(
                output_path=str(dense_dir),
                input_path=str(best_inc_dir),
                image_path=str(img_dir),
                num_patch_match_src_images=5,
                undistort_options=undist_opts,
            )
            timings["undistortion"] = round(time.perf_counter() - t0, 3)

            pm_opts = pycolmap.PatchMatchOptions()
            pm_opts.max_image_size = 480
            pm_opts.window_radius = 2
            pm_opts.window_step = 2
            pm_opts.num_iterations = 5
            pm_opts.geom_consistency = True
            t0 = time.perf_counter()
            pycolmap.patch_match_stereo(workspace_path=str(dense_dir), options=pm_opts)
            timings["patchmatch_mvs"] = round(time.perf_counter() - t0, 3)

            fus_opts = pycolmap.StereoFusionOptions()
            fus_opts.max_image_size = 480
            fus_opts.min_num_pixels = 3
            fus_opts.max_reproj_error = 2.0
            fus_opts.max_depth_error = 0.01
            fus_opts.max_normal_error = 10.0
            fused_ply = dense_dir / "fused.ply"
            t0 = time.perf_counter()
            pycolmap.stereo_fusion(
                output_path=str(fused_ply),
                workspace_path=str(dense_dir),
                input_type="geometric",
                options=fus_opts,
                output_type="PLY",
            )
            timings["stereo_fusion"] = round(time.perf_counter() - t0, 3)
            meta["fused_ply"] = str(fused_ply)
        except Exception as exc:
            meta["dense_error"] = repr(exc)

    meta["timings_sec"] = timings
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Dataset Evaluation
# ---------------------------------------------------------------------------

def evaluate_dataset(
    spec: DatasetSpec,
    img_dir: Path,
    gt_dir: Optional[Path],
    jax_ws: Path,
    col_ws: Path,
    jax_meta: dict,
    col_meta: dict,
) -> dict:
    n_input = _count_images(img_dir)
    result: dict = {
        "dataset": spec.name,
        "spec": asdict(spec),
        "num_input_images": n_input,
        "jax_meta": jax_meta,
        "colmap_meta": col_meta,
        "sparse_stats": {},
        "pose_vs_colmap": {},
        "pose_vs_gt": {},
        "dense_vs_colmap": None,
    }

    gt_poses = read_eth3d_gt_poses(gt_dir) if (spec.has_gt and gt_dir is not None) else None
    if gt_poses is not None:
        result["num_gt_poses"] = len(gt_poses)

    models_poses: Dict[str, Dict[str, dict]] = {}
    candidates = [
        ("jax_inc", Path(jax_meta["inc_best_dir"]) if "inc_best_dir" in jax_meta else find_largest_binary_model(jax_ws / "sparse_inc")),
        ("jax_glob", Path(jax_meta["glob_best_dir"]) if "glob_best_dir" in jax_meta else find_largest_binary_model(jax_ws / "sparse_glob")),
        ("colmap_inc", Path(col_meta["inc_best_dir"]) if "inc_best_dir" in col_meta else find_largest_binary_model(col_ws / "sparse_inc")),
        ("colmap_glob", Path(col_meta["glob_best_dir"]) if "glob_best_dir" in col_meta else find_largest_binary_model(col_ws / "sparse_glob")),
    ]
    for label, mdir in candidates:
        if mdir is not None and mdir.is_dir() and (mdir / "images.bin").is_file():
            poses, stats = read_colmap_model_bin(mdir)
            models_poses[label] = poses
            result["sparse_stats"][label] = stats

    # Direct Sim(3) pose agreement vs Official COLMAP
    sim3_jax_inc_to_col_inc = None
    if "jax_inc" in models_poses and "colmap_inc" in models_poses:
        m, sim3_jax_inc_to_col_inc = eval_pose_sim3(models_poses["jax_inc"], models_poses["colmap_inc"], metric_units=False)
        result["pose_vs_colmap"]["jax_inc_vs_colmap_inc"] = m
    if "jax_glob" in models_poses and "colmap_inc" in models_poses:
        m, _ = eval_pose_sim3(models_poses["jax_glob"], models_poses["colmap_inc"], metric_units=False)
        result["pose_vs_colmap"]["jax_glob_vs_colmap_inc"] = m
    if "jax_glob" in models_poses and "colmap_glob" in models_poses:
        m, _ = eval_pose_sim3(models_poses["jax_glob"], models_poses["colmap_glob"], metric_units=False)
        result["pose_vs_colmap"]["jax_glob_vs_colmap_glob"] = m
    if "jax_glob" in models_poses and "jax_inc" in models_poses:
        m, _ = eval_pose_sim3(models_poses["jax_glob"], models_poses["jax_inc"], metric_units=False)
        result["pose_vs_colmap"]["jax_glob_vs_jax_inc"] = m

    # Absolute metric evaluation vs ETH3D FARO laser-scanner GT
    scale_col_to_gt: Optional[float] = None
    if gt_poses is not None:
        for label in ("jax_inc", "jax_glob", "colmap_inc", "colmap_glob"):
            if label in models_poses:
                m, sim3_gt = eval_pose_sim3(models_poses[label], gt_poses, metric_units=True)
                result["pose_vs_gt"][label] = m
                if label == "colmap_inc" and sim3_gt is not None:
                    scale_col_to_gt = sim3_gt[0]

    # Dense MVS + Stereo Fusion point-cloud accuracy
    if spec.dense and sim3_jax_inc_to_col_inc is not None:
        jax_ply = jax_ws / "dense" / "fused.ply"
        col_ply = col_ws / "dense" / "fused.ply"
        if jax_ply.is_file() and col_ply.is_file():
            result["dense_vs_colmap"] = eval_dense_clouds(
                jax_ply, col_ply, sim3_jax_inc_to_col_inc, scale_colmap_to_meters=scale_col_to_gt
            )
        else:
            result["dense_vs_colmap"] = {
                "jax_ply_exists": jax_ply.is_file(),
                "colmap_ply_exists": col_ply.is_file(),
                "error": "missing fused.ply",
            }
    return result


def _fmt_num(v: object, fmt: str = ".3f") -> str:
    if v is None:
        return "—"
    try:
        return format(float(v), fmt)
    except Exception:
        return str(v)


def _print_dataset_digest(ev: dict) -> None:
    ds = ev["dataset"]
    n_in = ev["num_input_images"]
    ss = ev["sparse_stats"]
    print(f"\n--- [{ds}] ({n_in} images) ---", flush=True)
    for k in ("jax_inc", "colmap_inc", "jax_glob", "colmap_glob"):
        s = ss.get(k)
        if not s:
            print(f"  {k:12s}: N/A", flush=True)
            continue
        print(
            f"  {k:12s}: reg={s['num_registered_images']}/{n_in} | pts={s['num_points3D']:,} | "
            f"track={s['mean_track_length']:.2f} | obs_err={s['obs_mean_reproj_px']:.3f}px | "
            f"med_err={s['point_median_reproj_px']:.3f}px | f={s['focal_px']:.1f}",
            flush=True,
        )
    if ev.get("pose_vs_gt"):
        print("  [vs ETH3D Laser GT]", flush=True)
        for k, m in ev["pose_vs_gt"].items():
            if not m:
                continue
            print(
                f"    {k:12s}: ATE_rmse={m['ate_rmse_mm']:.2f}mm (med {m['ate_median_mm']:.2f}mm) | "
                f"rot_med={m['rot_median_deg']:.4f}deg (mean {m['rot_mean_deg']:.4f}deg, max {m['rot_max_deg']:.3f}deg) | "
                f"<0.1d={m['pct_rot_lt_0_1deg']:.0f}% | df={_fmt_num(m['focal_rel_err_pct'], '.2f')}%",
                flush=True,
            )
    pv = ev.get("pose_vs_colmap", {}).get("jax_inc_vs_colmap_inc")
    if pv:
        print(
            f"  [jax_inc vs colmap_inc]: n={pv['num_common']} | rot_med={pv['rot_median_deg']:.4f}deg "
            f"(mean {pv['rot_mean_deg']:.4f}deg) | ATE_med={pv['ate_median_pct_radius']:.3f}%R "
            f"(rmse {pv['ate_rmse_pct_radius']:.3f}%R)",
            flush=True,
        )
    d = ev.get("dense_vs_colmap")
    if d and "error" not in d:
        extra_mm = (
            f" | mm: acc_med={d['acc_median_mm']:.1f} comp_med={d['comp_median_mm']:.1f} "
            f"F1@2cm={d['f1_2cm']:.1f}% F1@5cm={d['f1_5cm']:.1f}%"
            if "acc_median_mm" in d
            else ""
        )
        print(
            f"  [Dense MVS]: jax={d['jax_points']:,} vs col={d['colmap_points']:,} ({d['point_ratio_jax_to_colmap']:.2f}x) | "
            f"acc_med={d['acc_median_pct_radius']:.2f}%R comp_med={d['comp_median_pct_radius']:.2f}%R "
            f"F1@1%={d['f1_1pct']:.1f}% F1@2%={d['f1_2pct']:.1f}%{extra_mm}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["jax", "colmap"], default=None)
    parser.add_argument("--dataset", type=str, default=None, help="Single dataset name for worker mode")
    parser.add_argument("--img-dir", type=Path, default=None)
    parser.add_argument("--ws-dir", type=Path, default=Path("/tmp/acc_bench"))
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/acc_bench_data"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--datasets", type=str, default="", help="Comma-separated dataset filter")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--jax-only", action="store_true", help="Skip pycolmap worker (eval against GT & jax_glob vs jax_inc)")
    parser.add_argument("--keep-workspaces", action="store_true", help="Keep heavy dense intermediates")
    args = parser.parse_args()

    if args.worker == "jax":
        assert args.dataset and args.img_dir and args.out_json
        _worker_jax(DATASET_BY_NAME[args.dataset], args.img_dir, args.ws_dir, args.out_json)
        return
    if args.worker == "colmap":
        assert args.dataset and args.img_dir and args.out_json
        _worker_colmap(DATASET_BY_NAME[args.dataset], args.img_dir, args.ws_dir, args.out_json)
        return

    ws_root = args.ws_dir
    data_root = args.data_dir
    ws_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)

    selected = (
        [DATASET_BY_NAME[name.strip()] for name in args.datasets.split(",") if name.strip()]
        if args.datasets.strip()
        else list(DATASETS)
    )

    summary_path = ws_root / "accuracy_summary.json"
    summary: dict = {"datasets": {}}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {"datasets": {}}

    cache_dir = Path(os.environ.get("PALLAX_XLA_CACHE_DIR", "/tmp/acc_bench_xla_cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parent.parent)

    jax_env = os.environ.copy()
    jax_env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    jax_env["XLA_CLIENT_MEM_FRACTION"] = "0.80"
    jax_env["PYTHONUNBUFFERED"] = "1"
    jax_env["PYTHONPATH"] = repo_root
    jax_env["PALLAX_XLA_CACHE_DIR"] = str(cache_dir)
    jax_env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    jax_env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    jax_env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"

    col_env = os.environ.copy()
    col_env["PYTHONUNBUFFERED"] = "1"
    col_env["PYTHONPATH"] = repo_root

    for spec in selected:
        ds_ws = ws_root / spec.name
        eval_json = ds_ws / "eval.json"
        if args.skip_existing and eval_json.is_file():
            print(f"\n[skip-existing] Loading {eval_json}", flush=True)
            ev = json.loads(eval_json.read_text(encoding="utf-8"))
            summary.setdefault("datasets", {})[spec.name] = ev
            _print_dataset_digest(ev)
            continue

        print("\n============================================================", flush=True)
        print(f" DATASET: {spec.name} ({spec.camera_model}, max_sz={spec.max_image_size}, max_f={spec.max_num_features}, dense={spec.dense})", flush=True)
        print("============================================================", flush=True)

        img_dir, gt_dir = ensure_dataset(spec, data_root)
        ds_ws.mkdir(parents=True, exist_ok=True)
        jax_ws = ds_ws / "jax"
        col_ws = ds_ws / "colmap"
        jax_meta_path = ds_ws / "jax_meta.json"
        col_meta_path = ds_ws / "colmap_meta.json"

        # 1. Pallax isolated subprocess
        print(f"\n[{spec.name}] Running Pallax worker ...", flush=True)
        j_proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "jax",
                "--dataset",
                spec.name,
                "--img-dir",
                str(img_dir),
                "--ws-dir",
                str(jax_ws),
                "--out-json",
                str(jax_meta_path),
            ],
            env=jax_env,
        )
        jax_meta = (
            json.loads(jax_meta_path.read_text(encoding="utf-8"))
            if jax_meta_path.is_file()
            else {"dataset": spec.name, "status": "failed", "returncode": j_proc.returncode}
        )

        # 2. Official pycolmap isolated subprocess
        if args.jax_only:
            col_meta = {"dataset": spec.name, "status": "skipped_jax_only"}
        else:
            print(f"\n[{spec.name}] Running pycolmap worker ...", flush=True)
            c_proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    "colmap",
                    "--dataset",
                    spec.name,
                    "--img-dir",
                    str(img_dir),
                    "--ws-dir",
                    str(col_ws),
                    "--out-json",
                    str(col_meta_path),
                ],
                env=col_env,
            )
            col_meta = (
                json.loads(col_meta_path.read_text(encoding="utf-8"))
                if col_meta_path.is_file()
                else {"dataset": spec.name, "status": "failed", "returncode": c_proc.returncode}
            )

        # 3. Evaluate accuracy
        ev = evaluate_dataset(spec, img_dir, gt_dir, jax_ws, col_ws, jax_meta, col_meta)
        eval_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")
        summary.setdefault("datasets", {})[spec.name] = ev
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_dataset_digest(ev)

        if not args.keep_workspaces:
            # Remove bulky intermediate dense maps & databases after evaluation to keep /tmp lean.
            for p in (
                jax_ws / "dense" / "stereo",
                jax_ws / "dense" / "depth_maps",
                jax_ws / "dense" / "normal_maps",
                jax_ws / "dense" / "images",
                col_ws / "dense" / "stereo",
                col_ws / "dense" / "images",
            ):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
            for dbp in (jax_ws / "database.db", col_ws / "database.db"):
                dbp.unlink(missing_ok=True)

    print(f"\n[DONE] Summary written to {summary_path}", flush=True)


if __name__ == "__main__":
    main()

"""COLMAP 3.x / 4.x schema-compatible SQLite database (``database.db``) interface.

Directly interoperable with official COLMAP CLI/GUI and pycolmap:
  - Tables: ``cameras``, ``images``, ``pose_priors``, ``keypoints``,
    ``descriptors``, ``matches``, ``two_view_geometries``, ``rigs``,
    ``rig_sensors``, ``frames``, ``frame_data``.
  - Exact COLMAP ``pair_id = image_id1 * 2147483647 + image_id2`` encoding.
  - Exact COLMAP 6-column float32 affine keypoints, uint8 (scale 512) SIFT
    descriptors, and COLMAP 4.x float32 neural descriptors.
  - Supports creation, cleaning, atomic rebuild, and database merging.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from pallax.geometry.camera import CAMERA_MODEL_NAMES, CAMERA_MODEL_NUM_PARAMS, Camera
from pallax.data.dataloader import image_name_resolver, list_image_paths
from pallax.features.sift import ImageFeatures
from pallax.geometry.se3 import qvec_to_rotmat_np, rotmat_to_qvec_np
from pallax.geometry.two_view import TwoViewGeometry

MAX_IMAGE_ID = 2147483647  # 2^31 - 1 (official COLMAP constant)

TWO_VIEW_CONFIG_IDS: Dict[str, int] = {
    "UNDEFINED": 0,
    "DEGENERATE": 1,
    "CALIBRATED": 2,
    "UNCALIBRATED": 3,
    "PLANAR": 4,
    "PANORAMIC": 5,
    "PLANAR_OR_PANORAMIC": 6,
    "WATERMARK": 7,
    "MULTIPLE": 8,
}
TWO_VIEW_CONFIG_NAMES: Dict[int, str] = {v: k for k, v in TWO_VIEW_CONFIG_IDS.items()}


def image_ids_to_pair_id(image_id1: int, image_id2: int) -> int:
    i1, i2 = int(image_id1), int(image_id2)
    if i1 < 0 or i1 >= MAX_IMAGE_ID or i2 < 0 or i2 >= MAX_IMAGE_ID:
        raise ValueError(
            f"image_ids must satisfy 0 <= id < {MAX_IMAGE_ID}, got ({i1}, {i2})"
        )
    if i1 > i2:
        i1, i2 = i2, i1
    return i1 * MAX_IMAGE_ID + i2


def pair_id_to_image_ids(pair_id: int) -> Tuple[int, int]:
    pid = int(pair_id)
    if pid < 0:
        raise ValueError(f"Invalid negative pair_id: {pid}")
    image_id2 = int(pid % MAX_IMAGE_ID)
    image_id1 = int((pid - image_id2) // MAX_IMAGE_ID)
    return image_id1, image_id2


def encode_descriptors_uint8(descs_f32: np.ndarray) -> np.ndarray:
    """Convert unit L2 float32 SIFT/RootSIFT descriptors to COLMAP uint8 (x512)."""
    arr = np.asarray(descs_f32, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 128), dtype=np.uint8)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot quantize non-finite descriptors to uint8")
    return np.clip(np.round(arr * 512.0), 0.0, 255.0).astype(np.uint8)


def decode_descriptors_float32(descs_u8: np.ndarray) -> np.ndarray:
    """Convert COLMAP uint8 descriptors back to unit L2 float32."""
    if descs_u8.size == 0:
        return np.zeros((0, 128), dtype=np.float32)
    d = descs_u8.astype(np.float32)
    norms = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
    return d / norms


def keypoints_4_to_6_affine(kpts4: np.ndarray) -> np.ndarray:
    """Convert ``(N, 4) [x, y, scale, ori]`` -> COLMAP 6-col ``[x, y, a11, a12, a21, a22]``."""
    if kpts4.shape[0] == 0:
        return np.zeros((0, 6), dtype=np.float32)
    x, y, s, o = kpts4[:, 0], kpts4[:, 1], kpts4[:, 2], kpts4[:, 3]
    c, sn = np.cos(o), np.sin(o)
    return np.stack([x, y, s * c, -s * sn, s * sn, s * c], axis=-1).astype(np.float32)


def keypoints_6_to_4(kpts: np.ndarray) -> np.ndarray:
    """Convert COLMAP 2/4/6-col keypoints to canonical ``(N, 4) [x, y, scale, ori]``."""
    arr = np.asarray(kpts)
    if arr.ndim != 2 or arr.shape[1] not in (2, 4, 6):
        raise ValueError(f"Expected 2D keypoints with 2, 4, or 6 columns, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if arr.shape[1] == 4:
        return arr.astype(np.float32)
    if arr.shape[1] == 2:
        return np.column_stack(
            [arr, np.ones(arr.shape[0], dtype=np.float32), np.zeros(arr.shape[0], dtype=np.float32)]
        ).astype(np.float32)
    # 6-col affine: a11 = s*cos(o), a21 = s*sin(o)
    s = np.sqrt(arr[:, 2] ** 2 + arr[:, 4] ** 2)
    o = np.arctan2(arr[:, 4], arr[:, 2])
    return np.stack([arr[:, 0], arr[:, 1], s, o], axis=-1).astype(np.float32)


def _decode_keypoints(row) -> np.ndarray:
    if row is None or not row[0] or not row[2]:
        return np.zeros((0, 4), dtype=np.float32)
    rows, cols, blob = int(row[0]), int(row[1]), row[2]
    if rows < 0 or cols not in (2, 4, 6):
        raise ValueError(f"Invalid keypoints shape ({rows}, {cols}) in database")
    expected_bytes = rows * cols * 4
    if len(blob) != expected_bytes:
        raise ValueError(
            f"Corrupted keypoints blob: expected {expected_bytes} bytes for ({rows}, {cols}), got {len(blob)}"
        )
    return keypoints_6_to_4(np.frombuffer(blob, dtype="<f4").reshape(rows, cols))


def _decode_descriptors(row) -> np.ndarray:
    if row is None or not row[0] or not row[2]:
        cols = int(row[1]) if (row is not None and row[1] is not None and int(row[1]) > 0) else 128
        return np.zeros((0, cols), dtype=np.float32)
    rows, cols, blob = int(row[0]), int(row[1]), row[2]
    if rows < 0 or cols <= 0:
        raise ValueError(f"Invalid descriptors shape ({rows}, {cols}) in database")
    if len(blob) == rows * cols * 4:
        arr = np.frombuffer(blob, dtype="<f4").reshape(rows, cols)
        return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    if len(blob) == rows * cols:
        return decode_descriptors_float32(np.frombuffer(blob, dtype=np.uint8).reshape(rows, cols))
    raise ValueError(
        f"Corrupted descriptors blob: length {len(blob)} matches neither uint8 ({rows * cols}) "
        f"nor float32 ({rows * cols * 4}) for shape ({rows}, {cols})"
    )


@dataclass
class PosePrior:
    """Camera position prior stored in COLMAP ``pose_priors`` table."""

    image_id: int
    position: np.ndarray  # (3,) float64
    coordinate_system: int = 1  # 0=WGS84, 1=CARTESIAN, -1=UNDEFINED
    position_covariance: Optional[np.ndarray] = None  # (3, 3) float64


@dataclass
class RigSensorRecord:
    """One sensor extrinsics entry ``cam_from_rig`` in COLMAP ``rig_sensors`` table."""

    sensor_id: int
    qvec: np.ndarray  # (4,) float64 Hamilton [qw, qx, qy, qz]
    tvec: np.ndarray  # (3,) float64


@dataclass
class RigRecord:
    """Multi-camera rig stored in COLMAP ``rigs`` & ``rig_sensors`` tables."""

    rig_id: int
    ref_sensor_id: int
    sensors: List[RigSensorRecord]


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cameras (
    camera_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    model INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    params BLOB,
    prior_focal_length INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    image_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    name TEXT NOT NULL UNIQUE,
    camera_id INTEGER NOT NULL,
    CONSTRAINT image_id_check CHECK(image_id >= 0 and image_id < 2147483647),
    FOREIGN KEY(camera_id) REFERENCES cameras(camera_id)
);

CREATE TABLE IF NOT EXISTS pose_priors (
    pose_prior_id INTEGER PRIMARY KEY NOT NULL,
    corr_data_id INTEGER NOT NULL,
    corr_sensor_id INTEGER NOT NULL,
    corr_sensor_type INTEGER NOT NULL,
    position BLOB,
    position_covariance BLOB,
    gravity BLOB,
    coordinate_system INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS keypoints (
    image_id INTEGER PRIMARY KEY NOT NULL,
    rows INTEGER NOT NULL,
    cols INTEGER NOT NULL,
    data BLOB,
    FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS descriptors (
    image_id INTEGER PRIMARY KEY NOT NULL,
    type INTEGER NOT NULL DEFAULT 0,
    rows INTEGER NOT NULL,
    cols INTEGER NOT NULL,
    data BLOB,
    FOREIGN KEY(image_id) REFERENCES images(image_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS matches (
    pair_id INTEGER PRIMARY KEY NOT NULL,
    rows INTEGER NOT NULL,
    cols INTEGER NOT NULL,
    data BLOB
);

CREATE TABLE IF NOT EXISTS two_view_geometries (
    pair_id INTEGER PRIMARY KEY NOT NULL,
    rows INTEGER NOT NULL,
    cols INTEGER NOT NULL,
    data BLOB,
    config INTEGER NOT NULL,
    F BLOB,
    E BLOB,
    H BLOB,
    qvec BLOB,
    tvec BLOB,
    camera1 BLOB,
    camera2 BLOB
);

CREATE TABLE IF NOT EXISTS rigs (
    rig_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    ref_sensor_id INTEGER NOT NULL,
    ref_sensor_type INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS rig_sensors (
    rig_id INTEGER NOT NULL,
    sensor_id INTEGER NOT NULL,
    sensor_type INTEGER NOT NULL DEFAULT 0,
    sensor_from_rig BLOB,
    FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
    rig_id INTEGER NOT NULL,
    FOREIGN KEY(rig_id) REFERENCES rigs(rig_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS frame_data (
    frame_id INTEGER NOT NULL,
    data_id INTEGER NOT NULL,
    sensor_id INTEGER NOT NULL,
    sensor_type INTEGER NOT NULL,
    FOREIGN KEY(frame_id) REFERENCES frames(frame_id) ON DELETE CASCADE
);
"""

SENSOR_TYPE_CAMERA = 0
DESCRIPTOR_TYPE_UNDEFINED = 0
DESCRIPTOR_TYPE_SIFT = 1


class ColmapDatabase:
    """COLMAP-compatible SQLite database manager."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self._col_cache: Dict[str, set[str]] = {}
        if read_only:
            if not self.path.is_file():
                raise FileNotFoundError(self.path)
            self.conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        try:
            self.conn.execute("PRAGMA synchronous = NORMAL;")
            self.conn.execute("PRAGMA temp_store = MEMORY;")
            self.conn.execute("PRAGMA foreign_keys = ON;")
            self.conn.executescript("BEGIN;\n" + SCHEMA_SQL + "\nCOMMIT;")
            self._migrate_legacy_schema()
            self.conn.commit()
        except Exception:
            self.conn.close()
            raise

    def _table_columns(self, table: str) -> set[str]:
        cols = self._col_cache.get(table)
        if cols is None:
            cols = {str(r[1]) for r in self.conn.execute(f"PRAGMA table_info({table})").fetchall()}
            self._col_cache[table] = cols
        return cols

    def _migrate_legacy_schema(self) -> None:
        """Auto-add COLMAP 4.2.1 columns when opening legacy 3.x/4.0 SQLite databases."""
        d_cols = self._table_columns("descriptors")
        if d_cols and "type" not in d_cols:
            self.conn.execute("ALTER TABLE descriptors ADD COLUMN type INTEGER NOT NULL DEFAULT 0")
            self._col_cache.pop("descriptors", None)
        tvg_cols = self._table_columns("two_view_geometries")
        if tvg_cols and "camera1" not in tvg_cols:
            self.conn.execute("ALTER TABLE two_view_geometries ADD COLUMN camera1 BLOB")
            self._col_cache.pop("two_view_geometries", None)
        if tvg_cols and "camera2" not in tvg_cols:
            self.conn.execute("ALTER TABLE two_view_geometries ADD COLUMN camera2 BLOB")
            self._col_cache.pop("two_view_geometries", None)
        rig_cols = self._table_columns("rigs")
        if rig_cols and "ref_sensor_type" not in rig_cols:
            self.conn.execute("ALTER TABLE rigs ADD COLUMN ref_sensor_type INTEGER NOT NULL DEFAULT 0")
            self._col_cache.pop("rigs", None)

    def close(self) -> None:
        try:
            self.conn.commit()
        finally:
            self.conn.close()

    def __enter__(self) -> "ColmapDatabase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            self.conn.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self.conn.close()

    def commit(self) -> None:
        self.conn.commit()

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------

    def add_camera(self, cam: Camera, camera_id: Optional[int] = None) -> int:
        params_blob = np.asarray(cam.params, dtype="<f8").tobytes()
        prior = 1 if cam.prior_focal_length else 0
        if camera_id is None:
            cur = self.conn.execute(
                "INSERT INTO cameras(model, width, height, params, prior_focal_length) VALUES (?, ?, ?, ?, ?)",
                (cam.model_id, int(cam.width), int(cam.height), params_blob, prior),
            )
            return int(cur.lastrowid)
        self.conn.execute(
            "INSERT OR REPLACE INTO cameras(camera_id, model, width, height, params, prior_focal_length) VALUES (?, ?, ?, ?, ?, ?)",
            (int(camera_id), cam.model_id, int(cam.width), int(cam.height), params_blob, prior),
        )
        return int(camera_id)

    def read_cameras(self) -> Dict[int, Camera]:
        cams: Dict[int, Camera] = {}
        for cid, mid, w, h, pblob, prior in self.conn.execute(
            "SELECT camera_id, model, width, height, params, prior_focal_length FROM cameras"
        ):
            mid_int = int(mid)
            if mid_int not in CAMERA_MODEL_NAMES:
                raise ValueError(f"Unknown camera model_id {mid_int} for camera {cid}")
            model = CAMERA_MODEL_NAMES[mid_int]
            expected_bytes = CAMERA_MODEL_NUM_PARAMS[model] * 8
            if pblob is None or len(pblob) != expected_bytes:
                raise ValueError(
                    f"Corrupted camera params blob for camera {cid} ({model}): "
                    f"expected {expected_bytes} bytes, got {0 if pblob is None else len(pblob)}"
                )
            params = np.frombuffer(pblob, dtype="<f8").copy()
            cams[int(cid)] = Camera(
                camera_id=int(cid),
                model=model,
                width=int(w),
                height=int(h),
                params=params,
                prior_focal_length=bool(prior),
            )
        return cams

    # ------------------------------------------------------------------
    # Images & Pose Priors
    # ------------------------------------------------------------------

    def add_image(self, name: str, camera_id: int, image_id: Optional[int] = None) -> int:
        if image_id is None:
            cur = self.conn.execute(
                "INSERT INTO images(name, camera_id) VALUES (?, ?)", (name, int(camera_id))
            )
            return int(cur.lastrowid)
        self.conn.execute(
            "INSERT INTO images(image_id, name, camera_id) VALUES (?, ?, ?)",
            (int(image_id), name, int(camera_id)),
        )
        return int(image_id)

    def read_images(self, names: Optional[Iterable[str]] = None) -> Dict[int, Tuple[str, int]]:
        """Return ``{image_id: (name, camera_id)}``, resolving optional names before loading image data."""
        images = {
            int(iid): (str(name), int(cid))
            for iid, name, cid in self.conn.execute("SELECT image_id, name, camera_id FROM images")
        }
        if names is None:
            return images
        resolve = image_name_resolver({name: iid for iid, (name, _) in images.items()})
        ids = {resolve(name) for name in names}
        return {i: row for i, row in images.items() if i in ids}

    def add_pose_prior(self, prior: PosePrior) -> None:
        pos_blob = np.asarray(prior.position, dtype="<f8").reshape(3).tobytes()
        cov = (
            np.asarray(prior.position_covariance, dtype="<f8").reshape(3, 3)
            if prior.position_covariance is not None
            else np.eye(3, dtype="<f8")
        )
        pp_cols = self._table_columns("pose_priors")
        if "corr_data_id" in pp_cols:
            row = self.conn.execute(
                "SELECT camera_id FROM images WHERE image_id = ?", (int(prior.image_id),)
            ).fetchone()
            cam_id = int(row[0]) if row is not None else 0
            self.conn.execute(
                """INSERT INTO pose_priors
                   (pose_prior_id, corr_data_id, corr_sensor_id, corr_sensor_type, position, position_covariance, gravity, coordinate_system)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(pose_prior_id) DO UPDATE SET
                       corr_data_id = excluded.corr_data_id,
                       corr_sensor_id = excluded.corr_sensor_id,
                       corr_sensor_type = excluded.corr_sensor_type,
                       position = excluded.position,
                       position_covariance = excluded.position_covariance,
                       coordinate_system = excluded.coordinate_system""",
                (
                    int(prior.image_id),
                    int(prior.image_id),
                    cam_id,
                    SENSOR_TYPE_CAMERA,
                    pos_blob,
                    cov.tobytes(),
                    None,
                    int(prior.coordinate_system),
                ),
            )
        else:
            self.conn.execute(
                "INSERT OR REPLACE INTO pose_priors(image_id, position, coordinate_system, position_covariance) VALUES (?, ?, ?, ?)",
                (int(prior.image_id), pos_blob, int(prior.coordinate_system), cov.tobytes()),
            )

    def read_pose_priors(self) -> Dict[int, PosePrior]:
        out: Dict[int, PosePrior] = {}
        pp_cols = self._table_columns("pose_priors")
        if not pp_cols:
            return out
        if "corr_data_id" in pp_cols:
            if "corr_sensor_type" in pp_cols:
                cursor = self.conn.execute(
                    "SELECT corr_data_id, position, coordinate_system, position_covariance "
                    "FROM pose_priors WHERE corr_sensor_type = ? AND position IS NOT NULL",
                    (SENSOR_TYPE_CAMERA,),
                )
            else:
                cursor = self.conn.execute(
                    "SELECT corr_data_id, position, coordinate_system, position_covariance "
                    "FROM pose_priors WHERE position IS NOT NULL"
                )
        else:
            cursor = self.conn.execute(
                "SELECT image_id, position, coordinate_system, position_covariance "
                "FROM pose_priors WHERE position IS NOT NULL"
            )
        for iid, pblob, csys, cblob in cursor:
            if not pblob or len(pblob) != 24:
                continue
            pos = np.frombuffer(pblob, dtype="<f8").copy()
            if not np.all(np.isfinite(pos)):
                continue
            cov = (
                np.frombuffer(cblob, dtype="<f8").reshape(3, 3).copy()
                if (cblob and len(cblob) == 72)
                else np.eye(3, dtype=np.float64)
            )
            out[int(iid)] = PosePrior(
                image_id=int(iid),
                position=pos,
                coordinate_system=int(csys),
                position_covariance=cov,
            )
        return out

    def read_gravity_priors(self) -> dict[int, np.ndarray]:
        if "gravity" not in self._table_columns("pose_priors"):
            return {}
        out = {}
        for iid, blob in self.conn.execute(
            "SELECT corr_data_id, gravity FROM pose_priors WHERE corr_sensor_type=? AND gravity IS NOT NULL",
            (SENSOR_TYPE_CAMERA,),
        ):
            if not blob or len(blob) != 24:
                continue
            g = np.frombuffer(blob, dtype="<f8").reshape(3)
            if np.isfinite(g).all() and np.linalg.norm(g) > 0:
                out[int(iid)] = g.copy()
        return out

    # ------------------------------------------------------------------
    # Keypoints & Descriptors
    # ------------------------------------------------------------------

    def add_keypoints(self, image_id: int, keypoints: np.ndarray) -> None:
        arr = np.asarray(keypoints)
        if arr.ndim != 2 or arr.shape[1] not in (2, 4, 6):
            raise ValueError(
                f"Expected 2D keypoints with 2, 4, or 6 columns, got shape {arr.shape}"
            )
        if arr.shape[0] > 0 and not (np.isfinite(float(arr.min())) and np.isfinite(float(arr.max()))):
            raise ValueError("Keypoints contain non-finite values")
        kp6 = keypoints_4_to_6_affine(arr) if arr.shape[1] == 4 else arr.astype("<f4")
        rows, cols = kp6.shape
        self.conn.execute(
            "INSERT OR REPLACE INTO keypoints(image_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            (int(image_id), int(rows), int(cols), np.ascontiguousarray(kp6, dtype="<f4").tobytes()),
        )

    def read_keypoints(self, image_id: int) -> np.ndarray:
        row = self.conn.execute(
            "SELECT rows, cols, data FROM keypoints WHERE image_id = ?", (int(image_id),)
        ).fetchone()
        return _decode_keypoints(row)

    def add_descriptors(self, image_id: int, descriptors: np.ndarray) -> None:
        arr = np.asarray(descriptors)
        if arr.size == 0:
            cols = int(arr.shape[1]) if arr.ndim == 2 and arr.shape[1] > 0 else 128
            rows, blob, desc_type = 0, b"", DESCRIPTOR_TYPE_UNDEFINED
        else:
            if arr.ndim != 2 or arr.shape[1] <= 0:
                raise ValueError(f"Expected 2D descriptors with positive width, got shape {arr.shape}")
            if arr.dtype == np.uint8:
                rows, cols = arr.shape
                blob = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
                desc_type = DESCRIPTOR_TYPE_SIFT if cols == 128 else DESCRIPTOR_TYPE_UNDEFINED
            else:
                d_min = float(arr.min())
                d_max = float(arr.max())
                if np.issubdtype(arr.dtype, np.floating) and not (
                    np.isfinite(d_min) and np.isfinite(d_max)
                ):
                    raise ValueError("Descriptors contain non-finite values")
                if arr.shape[1] == 128 and d_min >= -1e-6 and d_max <= 0.501:
                    f32_arr = np.asarray(arr, dtype=np.float32)
                    u8 = np.clip(np.round(f32_arr * np.float32(512.0)), 0.0, 255.0).astype(np.uint8)
                    rows, cols = u8.shape
                    blob = np.ascontiguousarray(u8, dtype=np.uint8).tobytes()
                    desc_type = DESCRIPTOR_TYPE_SIFT
                else:
                    # COLMAP 4.x float32 storage for neural / signed / non-128-dim descriptors
                    f32 = np.ascontiguousarray(arr, dtype="<f4")
                    rows, cols = f32.shape
                    blob = f32.tobytes()
                    desc_type = DESCRIPTOR_TYPE_UNDEFINED
        self.conn.execute(
            "INSERT OR REPLACE INTO descriptors(image_id, type, rows, cols, data) VALUES (?, ?, ?, ?, ?)",
            (int(image_id), int(desc_type), int(rows), int(cols), blob),
        )

    def read_descriptors(self, image_id: int) -> np.ndarray:
        row = self.conn.execute(
            "SELECT rows, cols, data FROM descriptors WHERE image_id = ?", (int(image_id),)
        ).fetchone()
        return _decode_descriptors(row)

    def _select(self, sql: str, image_ids: Optional[Iterable[int]], *, pairs: bool = False) -> sqlite3.Cursor:
        if image_ids is None:
            return self.conn.execute(sql)
        # A single bound array avoids SQLite's variable limit for large selections.
        ids = json.dumps([int(i) for i in image_ids])
        columns = (f"pair_id / {MAX_IMAGE_ID}", f"pair_id % {MAX_IMAGE_ID}") if pairs else ("i.image_id",)
        where = " AND ".join(f"{column} IN (SELECT value FROM json_each(:ids))" for column in columns)
        return self.conn.execute(f"{sql} WHERE {where}", {"ids": ids})

    def read_all_features(
        self, image_ids: Optional[Iterable[int]] = None, *, include_descriptors: bool = True,
        require_keypoints: bool = False,
    ) -> Dict[int, ImageFeatures]:
        """Stream features in one query. Geometry-only callers can omit the descriptor blobs."""
        fields = ", d.rows, d.cols, d.data" if include_descriptors else ""
        sql = f"""SELECT i.image_id, c.width, c.height, k.rows, k.cols, k.data{fields}
                  FROM images i LEFT JOIN cameras c ON i.camera_id = c.camera_id
                  LEFT JOIN keypoints k ON i.image_id = k.image_id"""
        if include_descriptors:
            sql += " LEFT JOIN descriptors d ON i.image_id = d.image_id"
        feats = {}
        for row in self._select(sql, image_ids):
            iid, width, height = row[:3]
            if width is None:
                raise ValueError(f"Missing camera for image {iid}")
            if require_keypoints and row[3] is None:
                raise ValueError(f"Missing keypoints in database.db for image {iid}")
            kpts = _decode_keypoints(row[3:6])
            descs = _decode_descriptors(row[6:]) if include_descriptors else np.empty((len(kpts), 0), np.float32)
            feats[iid] = ImageFeatures(kpts, descs, np.ones(len(kpts), np.float32), width, height)
        return feats

    # ------------------------------------------------------------------
    # Matches & Two-View Geometries
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_matches_u4(matches: np.ndarray) -> np.ndarray:
        raw = np.asarray(matches)
        if raw.ndim != 2 or raw.shape[1] != 2:
            raise ValueError(f"Expected matches with shape (M, 2), got {raw.shape}")
        if raw.shape[0] == 0:
            return np.zeros((0, 2), dtype="<u4")
        if np.issubdtype(raw.dtype, np.floating):
            if not bool(np.all(np.isfinite(raw))):
                raise ValueError("Match indices contain non-finite values")
            if not bool(np.all(raw == np.floor(raw))):
                raise ValueError("Match indices must be integer-valued")
        if bool(np.any(raw < 0)) or bool(np.any(raw > 0xFFFFFFFF)):
            raise ValueError("Match indices must be within [0, 2^32 - 1]")
        return np.asarray(raw, dtype="<u4")

    @classmethod
    def _prepare_match_row(cls, image_id1: int, image_id2: int, matches: np.ndarray) -> Tuple[int, int, int, bytes]:
        m = cls._validate_matches_u4(matches)
        if image_id1 > image_id2:
            image_id1, image_id2 = image_id2, image_id1
            m = m[:, ::-1]
        pid = image_ids_to_pair_id(image_id1, image_id2)
        rows = int(m.shape[0])
        blob = np.ascontiguousarray(m, dtype="<u4").tobytes() if rows > 0 else b""
        return (pid, rows, 2, blob)

    def replace_matches(
        self, candidates: Iterable[Tuple[int, int]], matches: Dict[Tuple[int, int], np.ndarray]
    ) -> None:
        """Replace attempted pairs, including failures, and invalidate their old geometry."""
        upserts: List[Tuple[int, int, int, bytes]] = []
        del_matches: List[Tuple[int]] = []
        del_tvgs: List[Tuple[int]] = []
        for i, j in candidates:
            if (i, j) in matches:
                row = self._prepare_match_row(i, j, matches[(i, j)])
                upserts.append(row)
                del_tvgs.append((row[0],))
            elif (j, i) in matches:
                row = self._prepare_match_row(j, i, matches[(j, i)])
                upserts.append(row)
                del_tvgs.append((row[0],))
            else:
                pid = image_ids_to_pair_id(i, j)
                del_matches.append((pid,))
                del_tvgs.append((pid,))
        if upserts:
            self.conn.executemany(
                "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
                upserts,
            )
        if del_matches:
            self.conn.executemany("DELETE FROM matches WHERE pair_id = ?", del_matches)
        if del_tvgs:
            self.conn.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", del_tvgs)

    def add_matches(self, image_id1: int, image_id2: int, matches: np.ndarray) -> None:
        row = self._prepare_match_row(image_id1, image_id2, matches)
        self.conn.execute(
            "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            row,
        )
        self.conn.execute("DELETE FROM two_view_geometries WHERE pair_id = ?", (row[0],))

    def add_matches_batch(self, items: Iterable[Tuple[int, int, np.ndarray]]) -> None:
        """Batch-insert raw match pairs via ``executemany`` and invalidate stale two-view geometries."""
        rows = [self._prepare_match_row(i, j, m) for i, j, m in items]
        if not rows:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO matches(pair_id, rows, cols, data) VALUES (?, ?, ?, ?)",
            rows,
        )
        self.conn.executemany(
            "DELETE FROM two_view_geometries WHERE pair_id = ?",
            ((r[0],) for r in rows),
        )

    def count_pairs(self, image_ids: Iterable[int], *, verified: bool = False) -> int:
        """Count nonempty matches without loading the correspondence blobs."""
        table = "two_view_geometries" if verified else "matches"
        sql = f"SELECT COUNT(*) FROM (SELECT pair_id FROM {table} WHERE rows > 0 AND length(data) > 0)"
        return self._select(sql, image_ids, pairs=True).fetchone()[0]

    def linked_image_ids(self) -> set[int]:
        """Include links to images outside the selection when validating replacement keypoints."""
        rows = self.conn.execute(
            """SELECT pair_id FROM matches WHERE rows > 0 AND length(data) > 0
               UNION ALL
               SELECT pair_id FROM two_view_geometries WHERE rows > 0 AND length(data) > 0"""
        )
        return {i for (pid,) in rows for i in pair_id_to_image_ids(pid)}

    def read_all_matches(self, image_ids: Optional[Iterable[int]] = None) -> Dict[Tuple[int, int], np.ndarray]:
        out: Dict[Tuple[int, int], np.ndarray] = {}
        for pid, rows, cols, blob in self._select(
            "SELECT pair_id, rows, cols, data FROM matches", image_ids, pairs=True
        ):
            rows_i, cols_i = int(rows), int(cols)
            if rows_i == 0 and not blob:
                continue
            if rows_i < 0 or cols_i != 2:
                raise ValueError(f"Invalid matches shape ({rows_i}, {cols_i}) for pair_id {pid}")
            expected_bytes = rows_i * cols_i * 4
            if not blob or len(blob) != expected_bytes:
                raise ValueError(
                    f"Corrupted matches blob for pair_id {pid}: "
                    f"expected {expected_bytes} bytes, got {0 if not blob else len(blob)}"
                )
            i, j = pair_id_to_image_ids(int(pid))
            arr = np.frombuffer(blob, dtype="<u4").reshape(rows_i, cols_i).astype(np.int32)
            out[(i, j)] = arr
        return out

    def delete_two_view_geometries(self, pairs: Iterable[Tuple[int, int]]) -> None:
        self.conn.executemany(
            "DELETE FROM two_view_geometries WHERE pair_id = ?",
            ((image_ids_to_pair_id(i, j),) for i, j in pairs),
        )

    @classmethod
    def _normalize_tvg_entry(
        cls, image_id1: int, image_id2: int, tvg: TwoViewGeometry, *, store_pose: bool = True
    ):
        m = cls._validate_matches_u4(tvg.inlier_matches)
        R, t, E, F, H = tvg.R, tvg.t, tvg.E, tvg.F, tvg.H
        if not store_pose:
            R = t = None
        if (R is None) != (t is None):
            raise ValueError("Relative rotation and translation must both be present or absent")
        if image_id1 > image_id2:
            image_id1, image_id2 = image_id2, image_id1
            m = m[:, ::-1]
            # Invert relative pose & transpose E, F, invert H
            if R is not None:
                R = R.T
                t = -R @ t
            E = E.T if E is not None else None
            F = F.T if F is not None else None
            if H is not None:
                H_arr = np.asarray(H, dtype=np.float64)
                H = np.linalg.pinv(H_arr) if bool(np.all(np.isfinite(H_arr))) else None
        pid = image_ids_to_pair_id(image_id1, image_id2)
        cfg_id = TWO_VIEW_CONFIG_IDS.get(tvg.config_type, 2)
        return pid, m, int(cfg_id), F, E, H, R, t

    def add_two_view_geometry(
        self, image_id1: int, image_id2: int, tvg: TwoViewGeometry, *, store_pose: bool = True,
    ) -> None:
        pid, m, cfg_id, F, E, H, R, t = self._normalize_tvg_entry(
            image_id1, image_id2, tvg, store_pose=store_pose
        )
        qvec = rotmat_to_qvec_np(R) if R is not None else None
        rows = m.shape[0]
        self.conn.execute(
            """INSERT OR REPLACE INTO two_view_geometries
               (pair_id, rows, cols, data, config, F, E, H, qvec, tvec)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                pid,
                int(rows),
                2,
                np.ascontiguousarray(m, dtype="<u4").tobytes() if rows > 0 else b"",
                cfg_id,
                *(np.asarray(a, dtype="<f8").tobytes() if a is not None else None for a in (F, E, H, qvec, t)),
            ),
        )

    def add_two_view_geometries_batch(
        self,
        items: Iterable[Tuple[int, int, TwoViewGeometry]],
        *,
        store_pose: bool = True,
    ) -> None:
        """Batch-insert verified two-view geometries via batched quaternion conversion and ``executemany``."""
        normed = [
            self._normalize_tvg_entry(i, j, tvg, store_pose=store_pose)
            for i, j, tvg in items
        ]
        if not normed:
            return
        rots = [np.asarray(entry[6], dtype=np.float64) for entry in normed if entry[6] is not None]
        qvecs_iter = iter(rotmat_to_qvec_np(np.stack(rots, axis=0)) if rots else ())
        sql_rows = []
        for pid, m, cfg_id, F, E, H, R, t in normed:
            qvec = next(qvecs_iter) if R is not None else None
            rows = int(m.shape[0])
            sql_rows.append(
                (
                    pid,
                    rows,
                    2,
                    np.ascontiguousarray(m, dtype="<u4").tobytes() if rows > 0 else b"",
                    cfg_id,
                    *(np.asarray(a, dtype="<f8").tobytes() if a is not None else None for a in (F, E, H, qvec, t)),
                )
            )
        self.conn.executemany(
            """INSERT OR REPLACE INTO two_view_geometries
               (pair_id, rows, cols, data, config, F, E, H, qvec, tvec)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            sql_rows,
        )

    def read_all_two_view_geometries(
        self, image_ids: Optional[Iterable[int]] = None,
    ) -> Dict[Tuple[int, int], TwoViewGeometry]:
        out = {}
        cursor = self._select(
            "SELECT pair_id, rows, cols, data, config, F, E, H, qvec, tvec FROM two_view_geometries",
            image_ids, pairs=True,
        )

        def _validated_rows():
            for row in cursor:
                pid, rows, cols, blob, _cfg_id, f_b, e_b, h_b, q_b, t_b = row
                rows_i, cols_i = int(rows), int(cols)
                if rows_i == 0 and not blob:
                    continue
                if rows_i < 0 or cols_i != 2:
                    raise ValueError(
                        f"Invalid two_view_geometries shape ({rows_i}, {cols_i}) for pair_id {pid}"
                    )
                expected_bytes = rows_i * cols_i * 4
                if not blob or len(blob) != expected_bytes:
                    raise ValueError(
                        f"Corrupted two_view_geometries matches blob for pair_id {pid}: "
                        f"expected {expected_bytes} bytes, got {0 if not blob else len(blob)}"
                    )
                i, j = pair_id_to_image_ids(int(pid))
                if bool(q_b) != bool(t_b):
                    raise ValueError(f"Incomplete relative pose for pair {(i, j)}")
                if q_b and len(q_b) != 32:
                    raise ValueError(
                        f"Corrupted qvec blob for pair {(i, j)}: expected 32 bytes, got {len(q_b)}"
                    )
                if t_b and len(t_b) != 24:
                    raise ValueError(
                        f"Corrupted tvec blob for pair {(i, j)}: expected 24 bytes, got {len(t_b)}"
                    )
                for mat_name, mat_b in (("F", f_b), ("E", e_b), ("H", h_b)):
                    if mat_b and len(mat_b) != 72:
                        raise ValueError(
                            f"Corrupted {mat_name} matrix blob for pair {(i, j)}: "
                            f"expected 72 bytes, got {len(mat_b)}"
                        )
                yield row

        for batch in batched(_validated_rows(), 256):
            quats = [np.frombuffer(r[8], dtype="<f8").reshape(4) for r in batch if r[8]]
            rotations = iter(qvec_to_rotmat_np(np.stack(quats)) if quats else ())
            for pid, rows, cols, blob, cfg_id, f_b, e_b, h_b, q_b, t_b in batch:
                i, j = pair_id_to_image_ids(int(pid))
                inliers = np.frombuffer(blob, dtype="<u4").reshape(int(rows), int(cols)).astype(np.int32)
                F, E, H = (np.frombuffer(b, dtype="<f8").reshape(3, 3).copy() if b else None
                           for b in (f_b, e_b, h_b))
                out[(i, j)] = TwoViewGeometry(
                    config_type=TWO_VIEW_CONFIG_NAMES.get(int(cfg_id), "CALIBRATED"),
                    E=E,
                    F=F,
                    H=H,
                    R=next(rotations) if q_b else None,
                    t=np.frombuffer(t_b, dtype="<f8").reshape(3).copy() if t_b else None,
                    inlier_matches=inliers,
                    inlier_mask=np.ones((inliers.shape[0],), dtype=bool),
                    num_inliers=int(inliers.shape[0]),
                    homography_inliers=0,
                    median_tri_angle_deg=None,  # COLMAP does not store the triangulation angle.
                )
        return out

    # ------------------------------------------------------------------
    # Multi-Camera Rigs (COLMAP rigs & rig_sensors tables)
    # ------------------------------------------------------------------

    def add_rig(
        self,
        ref_sensor_id: int,
        sensors: List[RigSensorRecord],
        rig_id: Optional[int] = None,
    ) -> int:
        if rig_id is None:
            cur = self.conn.execute(
                "INSERT INTO rigs(ref_sensor_id, ref_sensor_type) VALUES (?, ?)",
                (int(ref_sensor_id), SENSOR_TYPE_CAMERA),
            )
            rid = int(cur.lastrowid)
        else:
            rid = int(rig_id)
            self.conn.execute(
                "INSERT INTO rigs(rig_id, ref_sensor_id, ref_sensor_type) VALUES (?, ?, ?) "
                "ON CONFLICT(rig_id) DO UPDATE SET "
                "ref_sensor_id = excluded.ref_sensor_id, "
                "ref_sensor_type = excluded.ref_sensor_type",
                (rid, int(ref_sensor_id), SENSOR_TYPE_CAMERA),
            )
            self.conn.execute("DELETE FROM rig_sensors WHERE rig_id = ?", (rid,))
        rs_cols = self._table_columns("rig_sensors")
        for s in sensors:
            q_wxyz = np.asarray(s.qvec, dtype="<f8").reshape(4)
            t_xyz = np.asarray(s.tvec, dtype="<f8").reshape(3)
            if "sensor_from_rig" in rs_cols:
                # COLMAP 4.2.1 stores Rigid3d as 7 float64: [qx, qy, qz, qw, tx, ty, tz]
                rig_blob = np.array(
                    [q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0], t_xyz[0], t_xyz[1], t_xyz[2]],
                    dtype="<f8",
                ).tobytes()
                self.conn.execute(
                    "INSERT INTO rig_sensors(rig_id, sensor_id, sensor_type, sensor_from_rig) VALUES (?, ?, ?, ?)",
                    (rid, int(s.sensor_id), SENSOR_TYPE_CAMERA, rig_blob),
                )
            else:
                self.conn.execute(
                    "INSERT OR REPLACE INTO rig_sensors(rig_id, sensor_id, qvec, tvec) VALUES (?, ?, ?, ?)",
                    (rid, int(s.sensor_id), q_wxyz.tobytes(), t_xyz.tobytes()),
                )
        return rid

    def read_rigs(self) -> Dict[int, RigRecord]:
        out: Dict[int, RigRecord] = {}
        if not self._table_columns("rigs"):
            return out
        rs_cols = self._table_columns("rig_sensors")
        for rid, ref_sid in self.conn.execute("SELECT rig_id, ref_sensor_id FROM rigs"):
            sensors: List[RigSensorRecord] = []
            if "sensor_from_rig" in rs_cols:
                for sid, rblob in self.conn.execute(
                    "SELECT sensor_id, sensor_from_rig FROM rig_sensors WHERE rig_id = ? ORDER BY sensor_id",
                    (int(rid),),
                ):
                    if rblob and len(rblob) == 56:
                        v = np.frombuffer(rblob, dtype="<f8")
                        q = np.array([v[3], v[0], v[1], v[2]], dtype=np.float64)
                        t = v[4:7].copy()
                    else:
                        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                        t = np.zeros(3, dtype=np.float64)
                    sensors.append(RigSensorRecord(sensor_id=int(sid), qvec=q, tvec=t))
            else:
                for sid, qb, tb in self.conn.execute(
                    "SELECT sensor_id, qvec, tvec FROM rig_sensors WHERE rig_id = ? ORDER BY sensor_id",
                    (int(rid),),
                ):
                    q = (
                        np.frombuffer(qb, dtype="<f8").copy()
                        if (qb and len(qb) == 32)
                        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    )
                    t = (
                        np.frombuffer(tb, dtype="<f8").copy()
                        if (tb and len(tb) == 24)
                        else np.zeros(3, dtype=np.float64)
                    )
                    sensors.append(RigSensorRecord(sensor_id=int(sid), qvec=q, tvec=t))
            out[int(rid)] = RigRecord(rig_id=int(rid), ref_sensor_id=int(ref_sid), sensors=sensors)
        return out

    def clear_rigs(self) -> None:
        self.conn.execute("DELETE FROM rig_sensors")
        self.conn.execute("DELETE FROM rigs")

    # ------------------------------------------------------------------
    # Maintenance Operations (COLMAP database_cleaner / database_merger)
    # ------------------------------------------------------------------

    def clean(self, clean_type: str = "all") -> None:
        """Clear selected tables within the current transaction."""
        if clean_type == "all":
            tables = (
                "two_view_geometries",
                "matches",
                "descriptors",
                "keypoints",
                "pose_priors",
                "frame_data",
                "frames",
                "rig_sensors",
                "rigs",
                "images",
                "cameras",
            )
        elif clean_type == "images":
            tables = ("two_view_geometries", "matches", "descriptors", "keypoints", "pose_priors", "images")
        elif clean_type == "features":
            tables = ("two_view_geometries", "matches", "descriptors", "keypoints")
        elif clean_type == "matches":
            tables = ("two_view_geometries", "matches")
        elif clean_type == "two_view_geometries":
            tables = ("two_view_geometries",)
        else:
            raise ValueError(f"Unknown clean_type: {clean_type}")
        for tbl in tables:
            if self._table_columns(tbl):
                self.conn.execute(f"DELETE FROM {tbl}")

    def stats(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for tbl in (
            "cameras",
            "images",
            "pose_priors",
            "rigs",
            "rig_sensors",
            "keypoints",
            "descriptors",
            "matches",
            "two_view_geometries",
        ):
            if self._table_columns(tbl):
                out[tbl] = int(self.conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            else:
                out[tbl] = 0
        return out


@contextmanager
def rebuild_database(path: str | Path):
    """Stage a complete database, then publish it without bypassing SQLite's WAL."""
    db_path = Path(path)

    def check_lock(status, remaining, total):
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise sqlite3.OperationalError(f"Database is locked: {db_path}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=db_path.parent) as tmp:
        staged = Path(tmp) / db_path.name
        with ColmapDatabase(staged) as db:
            db.conn.execute("PRAGMA synchronous = OFF;")
            db.conn.execute("PRAGMA journal_mode = MEMORY;")
            yield db
            db.commit()
            db.conn.execute("PRAGMA journal_mode = DELETE;")
            if db_path.exists():
                with closing(sqlite3.connect(db_path, timeout=0)) as target:
                    db.conn.backup(target, progress=check_lock)
                return
        staged.replace(db_path)


def merge_databases(db1_path: str | Path, db2_path: str | Path, out_path: str | Path) -> Dict[str, int]:
    """Merge two COLMAP SQLite databases with remapped IDs into ``out_path``."""
    out_p = Path(out_path)
    for source in (Path(db1_path), Path(db2_path)):
        if not source.is_file():
            raise FileNotFoundError(source)
        if out_p.exists() and source.samefile(out_p):
            raise ValueError("The merged database must be separate from both input databases")
    with (
        ColmapDatabase(db1_path, read_only=True) as db1,
        ColmapDatabase(db2_path, read_only=True) as db2,
        rebuild_database(out_p) as out_db,
    ):
        for src in (db1, db2):
            cam_map: Dict[int, int] = {}
            img_map: Dict[int, int] = {}
            for old_cid, cam in src.read_cameras().items():
                cam_map[old_cid] = out_db.add_camera(cam)
            for old_iid, (name, old_cid) in src.read_images().items():
                new_iid = out_db.add_image(name, cam_map[old_cid])
                img_map[old_iid] = new_iid
                kpts = src.read_keypoints(old_iid)
                if kpts.shape[0] > 0:
                    out_db.add_keypoints(new_iid, kpts)
                descs = src.read_descriptors(old_iid)
                if descs.shape[0] > 0:
                    out_db.add_descriptors(new_iid, descs)
            for old_iid, prior in src.read_pose_priors().items():
                if old_iid in img_map:
                    out_db.add_pose_prior(
                        PosePrior(
                            image_id=img_map[old_iid],
                            position=prior.position,
                            coordinate_system=prior.coordinate_system,
                            position_covariance=prior.position_covariance,
                        )
                    )
            out_db.add_matches_batch(
                (img_map[i], img_map[j], m)
                for (i, j), m in src.read_all_matches().items()
                if i in img_map and j in img_map
            )
            out_db.add_two_view_geometries_batch(
                (img_map[i], img_map[j], tvg)
                for (i, j), tvg in src.read_all_two_view_geometries().items()
                if i in img_map and j in img_map
            )
            for _rid, rrec in src.read_rigs().items():
                if rrec.ref_sensor_id in cam_map:
                    remapped = [
                        RigSensorRecord(cam_map[s.sensor_id], s.qvec, s.tvec)
                        for s in rrec.sensors
                        if s.sensor_id in cam_map
                    ]
                    if remapped:
                        out_db.add_rig(cam_map[rrec.ref_sensor_id], remapped)
        return out_db.stats()


def import_features_from_txt(
    db_path: str | Path,
    image_dir: str | Path,
    import_dir: str | Path,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = False,
    image_names: Optional[List[str]] = None,
    camera_params: Optional[np.ndarray] = None,
    single_camera_per_folder: bool = False,
    single_camera_per_image: bool = False,
    default_focal_length_factor: float = 1.2,
) -> int:
    """COLMAP ``feature_importer``: import external ``<image_name>.txt`` keypoints & descriptors.

    Expected file format per image:
      Line 1: ``NUM_FEATURES DESCRIPTOR_DIM``
      Lines 2..N+1: ``x y scale ori [d0 ... d_{D-1}]`` (also supports 2-col or 6-col keypoints).
    """
    from PIL import Image
    from pallax.data.exif import camera_group_key, parse_exif_metadata

    img_root = Path(image_dir)
    imp_root = Path(import_dir)
    img_files = list_image_paths(img_root, image_names)

    imported = 0
    with ColmapDatabase(db_path) as db:
        existing_by_name = {name: iid for iid, (name, _cid) in db.read_images().items()}
        camera_ids = {}

        def _make_cam(w: int, h: int, focal_px: Optional[float]) -> Camera:
            if camera_params is not None:
                return Camera(1, camera_model, w, h, np.asarray(camera_params, dtype=np.float64).copy(), prior_focal_length=True)
            return Camera.from_default(1, w, h, camera_model, focal_px, default_focal_length_factor)

        for p in img_files:
            rel_name = p.relative_to(img_root).as_posix()
            txt_path = imp_root / f"{rel_name}.txt"
            if not txt_path.exists():
                txt_path = imp_root / f"{p.name}.txt"
            if not txt_path.exists():
                txt_path = imp_root / f"{p.stem}.txt"
            if not txt_path.exists():
                continue

            lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
            if not lines:
                continue
            hdr = lines[0].split()
            try:
                n_feat = int(hdr[0])
                desc_dim = int(hdr[1]) if len(hdr) > 1 else 128
            except ValueError as exc:
                raise ValueError(f"Malformed feature header in {txt_path}: {lines[0]!r}") from exc
            if n_feat < 0 or desc_dim < 0:
                raise ValueError(
                    f"Negative feature header values in {txt_path}: n_feat={n_feat}, desc_dim={desc_dim}"
                )

            kpts_rows, desc_rows = [], []
            expected_kp_cols: Optional[int] = None
            for line_idx, ln in enumerate(lines[1 : 1 + n_feat], start=2):
                try:
                    vals = [float(v) for v in ln.split()]
                except ValueError as exc:
                    raise ValueError(
                        f"Malformed feature row {line_idx} in {txt_path}: {ln!r}"
                    ) from exc
                if not vals or not bool(np.all(np.isfinite(vals))):
                    raise ValueError(f"Non-finite or empty feature row {line_idx} in {txt_path}")
                kp_cols = len(vals) - desc_dim if desc_dim > 0 and len(vals) > desc_dim else len(vals)
                if kp_cols not in (2, 4, 6):
                    raise ValueError(
                        f"Invalid keypoint column count ({kp_cols}) at row {line_idx} in {txt_path}; "
                        f"expected 2, 4, or 6"
                    )
                if expected_kp_cols is None:
                    expected_kp_cols = kp_cols
                elif kp_cols != expected_kp_cols:
                    raise ValueError(
                        f"Inconsistent keypoint columns in {txt_path} at row {line_idx}: "
                        f"expected {expected_kp_cols}, got {kp_cols}"
                    )
                kpts_rows.append(vals[:kp_cols])
                if desc_dim > 0 and len(vals) >= kp_cols + desc_dim:
                    if len(vals) != kp_cols + desc_dim:
                        raise ValueError(
                            f"Unexpected column count ({len(vals)}) at row {line_idx} in {txt_path}"
                        )
                    desc_rows.append(vals[kp_cols : kp_cols + desc_dim])

            if desc_rows and len(desc_rows) != len(kpts_rows):
                raise ValueError(
                    f"Inconsistent descriptor presence in {txt_path}: "
                    f"{len(desc_rows)} descriptor rows for {len(kpts_rows)} keypoints"
                )

            if kpts_rows:
                kpts = keypoints_6_to_4(np.asarray(kpts_rows, dtype=np.float32))
            else:
                kpts = np.zeros((0, 4), dtype=np.float32)

            if desc_rows:
                descs = np.asarray(desc_rows, dtype=np.float32)
                norms = np.maximum(np.linalg.norm(descs, axis=-1, keepdims=True), 1e-8)
                descs = descs / norms
            else:
                descs = np.zeros((kpts.shape[0], max(desc_dim, 128)), dtype=np.float32)

            if rel_name in existing_by_name:
                iid = existing_by_name[rel_name]
            else:
                with Image.open(p) as im:
                    w, h = im.size
                exif = parse_exif_metadata(str(p), w, h)
                group = camera_group_key(rel_name, exif, w, h, single_camera=single_camera,
                                         per_folder=single_camera_per_folder, per_image=single_camera_per_image)
                if group not in camera_ids:
                    camera_ids[group] = db.add_camera(_make_cam(w, h, exif.focal_length_px))
                cid = camera_ids[group]
                iid = db.add_image(rel_name, cid)
                existing_by_name[rel_name] = iid
                if exif.gps_lat_lon_alt is not None:
                    db.add_pose_prior(PosePrior(iid, np.array(exif.gps_lat_lon_alt, dtype=np.float64), 0))

            db.add_keypoints(iid, kpts)
            db.add_descriptors(iid, descs)
            imported += 1
        db.commit()
    return imported


def parse_matches_txt(
    match_list_path: str | Path,
    name_to_id: Dict[str, int],
    match_type: str = "raw",
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], np.ndarray]]:
    """Parse COLMAP ``matches_importer`` text files (``pairs``, ``raw``, or ``inliers``).

    Returns ``(pair_list, raw_matches_dict)`` where keys are canonical ``(min_id, max_id)``.
    """
    lines = Path(match_list_path).read_text(encoding="utf-8").splitlines()
    resolve = image_name_resolver(name_to_id)

    pairs: List[Tuple[int, int]] = []
    matches_map: Dict[Tuple[int, int], np.ndarray] = {}

    seen_pairs: set[Tuple[int, int]] = set()
    if match_type == "pairs":
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) < 2:
                continue
            id1, id2 = resolve(toks[0]), resolve(toks[1])
            if id1 is not None and id2 is not None and id1 != id2:
                pair = (id1, id2) if id1 < id2 else (id2, id1)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    pairs.append(pair)
        return pairs, matches_map

    cur_pair: Optional[Tuple[int, int]] = None
    cur_flip = False
    cur_rows: List[Tuple[int, int]] = []

    def flush():
        nonlocal cur_pair, cur_rows
        if cur_pair is not None and cur_rows:
            arr = np.asarray(cur_rows, dtype=np.int32)
            if cur_flip:
                arr = arr[:, ::-1]
            matches_map[cur_pair] = arr
            if cur_pair not in seen_pairs:
                seen_pairs.add(cur_pair)
                pairs.append(cur_pair)
        cur_pair = None
        cur_rows = []

    for ln in lines:
        s = ln.strip()
        if not s:
            flush()
            continue
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) == 2:
            # Distinguish header "img1 img2" vs index pair "k1 k2"
            is_idx = cur_pair is not None and toks[0].isdigit() and toks[1].isdigit()
            if is_idx:
                cur_rows.append((int(toks[0]), int(toks[1])))
            else:
                flush()
                id1, id2 = resolve(toks[0]), resolve(toks[1])
                if id1 is not None and id2 is not None and id1 != id2:
                    cur_flip = id1 > id2
                    cur_pair = (id2, id1) if cur_flip else (id1, id2)
                    cur_rows = []
    flush()
    return pairs, matches_map

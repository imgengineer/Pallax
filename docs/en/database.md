> **Language / 语言**: [简体中文](../database.md) | **English** · [Docs Home](index.md)

# Database Format

`pallax` uses a SQLite3 database (`database.db`) that is **100% schema-compatible with official COLMAP 4.2.1** and directly readable/writable by official `colmap` CLI/GUI and `pycolmap`. Legacy COLMAP 3.x/4.0 databases are upgraded transparently via `_migrate_legacy_schema()`.

---

## Schema Overview (11 Tables)

Tables managed by `ColmapDatabase` ([`pallax/io/database.py`](../../pallax/io/database.py)):

| Table | Purpose | Key Columns |
| --- | --- | --- |
| `cameras` | Camera intrinsics | `camera_id`, `model` (0–11), `width`, `height`, `params` (float64 BLOB), `prior_focal_length` |
| `images` | Image metadata | `image_id` (`0..2147483646`), `name` (unique), `camera_id` |
| `pose_priors` | GPS/ENU/Cartesian priors | `pose_prior_id`, `corr_data_id`, `corr_sensor_id`, `corr_sensor_type`, `position`, `position_covariance`, `gravity`, `coordinate_system` |
| `keypoints` | 2D keypoints | `image_id`, `rows`, `cols` (6), `data` (`float32` BLOB) |
| `descriptors` | Local descriptors | `image_id`, `type` (0=undefined/float32, 1=SIFT uint8), `rows`, `cols`, `data` (BLOB) |
| `matches` | Raw candidate matches | `pair_id`, `rows`, `cols` (2), `data` (`uint32` BLOB) |
| `two_view_geometries` | Verified two-view geometries | `pair_id`, `rows`, `cols` (2), `data`, `config`, `F`, `E`, `H`, `qvec`, `tvec`, `camera1`, `camera2` |
| `rigs` | Multi-camera rigs | `rig_id`, `ref_sensor_id`, `ref_sensor_type` |
| `rig_sensors` | Non-reference sensor extrinsics | `rig_id`, `sensor_id`, `sensor_type`, `sensor_from_rig` (7×float64 `[qx,qy,qz,qw,tx,ty,tz]`) |
| `frames` | Synchronized rig frames | `frame_id`, `rig_id` |
| `frame_data` | Images belonging to a frame | `frame_id`, `data_id`, `sensor_id`, `sensor_type` |

---

## Rigs, Sensors & Frames

- `SENSOR_TYPE_CAMERA = 0`.
- `rig_sensors.sensor_from_rig` packs 7 little-endian `float64` values `[qx, qy, qz, qw, tx, ty, tz]`, matching COLMAP 4.2.1.
- Legacy databases storing separate `qvec`/`tvec` columns are also supported seamlessly.

---

## Cameras & Images

- `cameras.params` stores little-endian `float64` arrays matching the exact parameter order in [Camera Models](cameras.md).
- `images.image_id` respects `MAX_IMAGE_ID = 2147483647` (`2^31 - 1`).
- `pose_priors.coordinate_system`: `0 = WGS84`, `1 = CARTESIAN`, `-1 = UNDEFINED`.

---

## Keypoints & Descriptors

### Keypoints (6-Column Affine Format)

Stored as `(N, 6)` little-endian `float32`: `[x, y, a11, a12, a21, a22]`. For isotropic keypoints `(scale s, orientation o)`:
- `a11 = s * cos(o)`, `a12 = -s * sin(o)`
- `a21 = s * sin(o)`, `a22 = s * cos(o)`

`keypoints_6_to_4` accepts 2-, 4-, and 6-column blobs and normalizes to `(N, 4) [x, y, scale, ori]`.

### Descriptors (`uint8` and Signed `float32`)

- **SIFT / RootSIFT** (`type = 1`): L2-normalized vectors quantized as `uint8 = clip(round(desc * 512.0), 0, 255)`, matching official COLMAP.
- **Neural descriptors** (ALIKED, SuperPoint, DINOv2/v3, hybrids — `type = 0`): stored losslessly as signed `float32` at arbitrary dimensionality (128, 256, 384, 512, 768).

---

## Matches & Two-View Geometries

### `pair_id` Encoding

For `image_id1 < image_id2`:

```text
pair_id = image_id1 * 2147483647 + image_id2
```

If written with `image_id1 > image_id2`, `pallax` automatically swaps match columns, inverts relative poses (`R' = R.T, t' = -R' @ t`), transposes `E`/`F`, and pseudo-inverts `H`.

### Lazy Relative-Pose Recovery (COLMAP 4.2.1 Aligned)

`TwoViewConfig.compute_relative_pose` defaults to `False`, matching COLMAP 4.2.1: verification stores inliers and `E`/`F`/`H`, while `IncrementalSfMMapper` and `GlobalSfMMapper` recover relative poses transparently on GPU via batched `recover_relative_poses`. Set `--two_view.compute_relative_pose 1` to persist `qvec`/`tvec` directly in `database.db`.

### Two-View Geometry Configuration IDs (`config`)

| ID | Meaning |
| --- | --- |
| `0` | `UNDEFINED` |
| `1` | `DEGENERATE` |
| `2` | `CALIBRATED` |
| `3` | `UNCALIBRATED` |
| `4` | `PLANAR` |
| `5` | `PANORAMIC` |
| `6` | `PLANAR_OR_PANORAMIC` |
| `7` | `WATERMARK` |
| `8` | `MULTIPLE` |

---

## Mixing Official COLMAP 4.2.1 and `pallax`

You can freely combine stages across official `colmap` / `pycolmap` and `pallax`:
- Extract GPU SIFT or `RoMa v2` tracks with `pallax`, then inspect `database.db` in official `colmap gui` or run official `colmap mapper`.
- Build `database.db` with official `colmap feature_extractor` / `exhaustive_matcher`, then reconstruct with `pallax sfm --mapper global`.
- Read, clean, or merge databases directly in Python via `sqlite3` or `pallax.ColmapDatabase`.

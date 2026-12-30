> **Language / 语言**: [简体中文](../concepts.md) | **English** · [Docs Home](index.md)

# Concepts & Conventions

Understanding Pallax's data abstractions and coordinate conventions helps prevent sign and extrinsic bugs when configuring camera models, multi-camera rigs, GPS pose priors, or exporting reconstructions to NeRF / 3D Gaussian Splatting (such as [`splatax`](https://github.com/imgengineer/splatax)) / SLAM / CAD.

---

## Sensors & Measurements

- **Sensor**: A physical **camera** (`SENSOR_TYPE_CAMERA = 0`) defined by a model ID, `(width, height)`, and intrinsic parameters.
- **Image**: A single captured frame associated with a `camera_id`. Photos taken with the same fixed lens and focus should share a single `camera_id` (`--sfm.shared_camera` or `--single-camera-per-folder`; see [Camera Models](cameras.md)).

---

## Keypoints, Descriptors, Matches & Tracks

- **Keypoint**: Represented in memory as `(x, y, scale, orientation)` and serialized to `database.db` in 6-column affine format `[x, y, a11, a12, a21, a22]`.
- **Descriptor**: Local appearance vector. SIFT/RootSIFT stores quantized `uint8` (`×512`); neural descriptors (ALIKED, SuperPoint, DINOv2/v3) store lossless signed `float32`.
- **Match**: Candidate correspondence indices `(idx1, idx2)` between an image pair `(image_id1, image_id2)`.
- **Two-View Geometry**: RANSAC-verified geometric model (`E`, `F`, `H`, relative pose `(R, t)`, inliers, and classification such as `CALIBRATED` or `PLANAR_OR_PANORAMIC`).
- **Track**: Multi-view observations of one physical 3D point across 2+ images. Longer tracks tighten Bundle Adjustment constraints and lower pose error.

---

## Rigs & Frames

When multiple cameras are rigidly mounted and capture synchronized frames (stereo rigs, autonomous camera rings, dual-fisheye 360° cameras):

- One camera is designated the **reference sensor** (`ref_sensor_id`, identity `sensor_from_rig`).
- Non-reference sensors store rigid extrinsics `sensor_from_rig` transforming points from the rig frame into the sensor frame.
- Synchronized images captured together form a **Frame** (`frames` and `frame_data` tables in `database.db`), sharing a single `rig_from_world` pose. This locks metric scale and enables **zero-overlap rigs** in GLOMAP (see [Multi-Camera Rigs](rigs.md)).

---

## Pose Priors

`pose_priors` stores approximate 3D camera center positions (and optional covariances / gravity directions):
- `coordinate_system = 0`: **WGS84** `(lat, lon, alt)`, automatically converted to a local metric **ENU** Cartesian frame during mapping and alignment.
- `coordinate_system = 1`: Local **Cartesian** `(x, y, z)` in meters.
- `coordinate_system = -1`: Undefined.

EXIF GPS tags are parsed automatically during feature extraction and stored as WGS84 pose priors.

---

## Coordinate Conventions

`pallax` strictly follows official COLMAP coordinate conventions end-to-end:

| Quantity | Convention |
| --- | --- |
| **Camera frame** | Right-handed: **`+X` right**, **`+Y` down**, **`+Z` forward** (into the scene) |
| **Image pixel origin** | Top-left corner `(0, 0)`, first pixel center at `(0.5, 0.5)` |
| **Extrinsics (`world -> cam`)** | `X_cam = R @ X_world + t` |
| **Quaternion order** | Hamilton **`[qw, qx, qy, qz]`** in sparse `.bin`/`.txt`; COLMAP 4.2.1 `rig_sensors.sensor_from_rig` binary column uses `[qx, qy, qz, qw, tx, ty, tz]` |
| **Camera center in world** | `C = -R.T @ t` |
| **Inverse (`cam -> world`)** | `X_world = R.T @ (X_cam - t)` |
| **Relative pose (`i -> j`)** | `R_ij = R_j @ R_i.T`, `t_ij = t_j - R_ij @ t_i` |

> **Converting to OpenGL / NeRF / Blender**: OpenGL uses `+X right, +Y up, -Z forward`. To convert COLMAP's `R_c2w = R.T`, negate columns `Y` and `Z`; `pallax model convert --format BUNDLER` applies `diag(1, -1, -1)` automatically.

---

## Sparse SfM Strategies Compared

| Strategy | Strengths | Trade-offs / Best Fit |
| --- | --- | --- |
| **Incremental SfM** (`--mapper incremental`) | Most forgiving of noisy matches, weak overlap, and mixed uncalibrated cameras | Slower on large scenes; long loops can accumulate drift |
| **Global SfM / GLOMAP** (`--mapper global`) | Fastest; simultaneous rotation averaging + joint positioning prevents drift, solves collinear motion, and handles zero-overlap rigs | More sensitive to two-view verification quality |
| **Hierarchical SfM** (`--mapper hierarchical`) | Spectral normalized-cut partitioning into sub-models followed by bottom-up Sim(3) merge + BA | Scales to large collections; increase overlap across narrow bridges |

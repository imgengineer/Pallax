> **Language / 语言**: [简体中文](../cameras.md) | **English** · [Docs Home](index.md)

# Camera Models

`pallax` implements **all 12 official COLMAP 4.x camera models (IDs `0`–`11`)** in pure differentiable JAX — matching official model IDs, parameter ordering, distortion equations, and damped 2×2 Newton-Raphson undistortion via `jax.jacfwd`.

---

## All 12 Camera Models (IDs 0–11)

| ID | Model Name | Params | Parameter Order | Family | Typical Use |
| --- | --- | :---: | --- | --- | --- |
| `0` | `SIMPLE_PINHOLE` | 3 | `f, cx, cy` | Rational (0) | Pre-undistorted or synthetic images |
| `1` | `PINHOLE` | 4 | `fx, fy, cx, cy` | Rational (0) | Undistorted images with non-square pixels |
| `2` | `SIMPLE_RADIAL` *(default)* | 4 | `f, cx, cy, k1` | Rational (0) | Unknown phone / DSLR self-calibration (most robust default) |
| `3` | `RADIAL` | 5 | `f, cx, cy, k1, k2` | Rational (0) | Moderate radial distortion |
| `4` | `OPENCV` | 8 | `fx, fy, cx, cy, k1, k2, p1, p2` | Rational (0) | Calibrated pinhole lenses (matches OpenCV `calibrateCamera`) |
| `5` | `OPENCV_FISHEYE` | 8 | `fx, fy, cx, cy, k1, k2, k3, k4` | Equidistant Fisheye (1) | Action cameras / wide fisheye lenses |
| `6` | `FULL_OPENCV` | 12 | `fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6` | Rational (0) | High-order rational radial + tangential distortion |
| `7` | `FOV` | 5 | `fx, fy, cx, cy, omega` | FOV (2) | Devernay-Faugeras wide-angle lenses |
| `8` | `SIMPLE_RADIAL_FISHEYE` | 4 | `f, cx, cy, k1` | Equidistant Fisheye (1) | Minimal fisheye self-calibration |
| `9` | `RADIAL_FISHEYE` | 5 | `f, cx, cy, k1, k2` | Equidistant Fisheye (1) | Moderate fisheye distortion |
| `10` | `THIN_PRISM_FISHEYE` | 12 | `fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1` | Thin-Prism Fisheye (3) | Complex fisheye + thin-prism distortion |
| `11` | `RAD_TAN_THIN_PRISM_FISHEYE` | 16 | `fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3` | RadTan Thin-Prism (4) | Project Aria / COLMAP 4.x ultra-wide fisheye |

---

## Unified 17-Slot Branchless JAX Projection

In [`pallax/geometry/camera.py`](../../pallax/geometry/camera.py), every camera model packs into a unified 17-element vector:

```text
[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6, sx1, sy1, s2, s3, family_id]
```

This lets `jax.vmap` and Bundle Adjustment evaluate **mixed camera models inside one compiled GPU kernel** without Python control-flow branching or recompilation.

- **Forward projection** (`project_cam_points`): projects camera-frame 3D points `(X, Y, Z)` to distorted pixels `(u, v)`.
- **Inverse undistortion** (`unproject_pixels`): solves inverse distortion using damped 2×2 Newton-Raphson with `jax.jacfwd` Jacobians across all 5 distortion families.

---

## Camera Configuration

### Automatic EXIF Focal Initialization

During image loading, [`pallax/data/exif.py`](../../pallax/data/exif.py) parses EXIF metadata using a built-in sensor-width database and sets `prior_focal_length = 1`. When EXIF is absent, focal length defaults to:

```text
f_init = default_focal_factor * max(width, height)   # default factor = 1.2
```

35 mm equivalent focal lengths convert via `f35 × hypot(width, height) / 43.27`. Physical focal lengths prefer focal-plane resolution tags before falling back to the sensor-width database.

### Intrinsic Sharing Policies

| Option | Behavior |
| --- | --- |
| `--sfm.shared_camera` (`SfMConfig.shared_camera=True`) | All images share one `camera_id` (fixed lens & focus) |
| `--single-camera-per-folder` (`single_camera_per_folder=True`) | One shared `camera_id` per image subfolder (multi-camera rigs / mixed lenses) |
| `--no-sfm.shared_camera` (EXIF auto-grouping) | Images sharing make, model, focal length, and resolution share a camera |

### Supplying & Fixing Known Intrinsics in Python

```python
from pallax import BAConfig, Camera, PipelineConfig, run_colmap_pipeline

cam = Camera.from_params(
    camera_id=1,
    model="OPENCV",
    width=1920,
    height=1080,
    params=[1200.5, 1201.0, 960.0, 540.0, -0.08, 0.02, 0.0001, -0.0002],
)
ba_fixed = BAConfig(
    refine_focal_length=False,
    refine_principal_point=False,
    refine_extra_params=False,
)
cfg = PipelineConfig()
cfg = cfg.replace(
    sfm=cfg.sfm.replace(
        camera_model="OPENCV",
        shared_camera=True,
        local_ba=ba_fixed,
        global_ba=ba_fixed,
    )
)
res = run_colmap_pipeline("ws/images", "ws", config=cfg, camera_override=cam)
```

For standalone BA via CLI:

```bash
pallax ba --input ws/sparse/0 --output ws/sparse_ba \
  --refine_focal_length 0 --refine_principal_point 0 --refine_extra_params 0
```

> **Principal point `(cx, cy)` advice**: Keep `refine_principal_point=False` unless your capture has strong parallax and camera roll diversity, to avoid focal/principal-point degeneracy.

---

## Mapping from OpenCV & Kalibr

- **OpenCV pinhole** (`K` + `[k1,k2,p1,p2,k3]`): use `OPENCV` when `k3 ≈ 0`, or `FULL_OPENCV` (`fx,fy,cx,cy,k1,k2,p1,p2,k3,0,0,0`).
- **OpenCV fisheye** (`cv2.fisheye`): maps directly to `OPENCV_FISHEYE` (`fx,fy,cx,cy,k1,k2,k3,k4`).
- **Kalibr `pinhole-radtan` / `pinhole-equi`**: map to `OPENCV` and `OPENCV_FISHEYE`, respectively.
- **Project Aria / `rad-tan-thin-prism-fisheye`**: maps directly to `RAD_TAN_THIN_PRISM_FISHEYE` (ID `11`, 16 params).

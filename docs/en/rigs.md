> **Language / 语言**: [简体中文](../rigs.md) | **English** · [Docs Home](index.md)

# Multi-Camera Rig Support

A **multi-camera rig** consists of multiple rigidly mounted cameras capturing synchronized frames (stereo pairs, autonomous-vehicle camera rings, indoor scanners, or dual-fisheye 360° cameras). `pallax` natively supports multi-camera rig constraints in both **Incremental (`IncrementalSfMMapper`) and Global (`GlobalSfMMapper` / GLOMAP)** pipelines, with database configuration, extrinsic estimation, and joint Rig BA in [`pallax/solvers/rig.py`](../../pallax/solvers/rig.py) and [`pallax/solvers/bundle_adjustment/rig.py`](../../pallax/solvers/bundle_adjustment/rig.py).

---

## Why Use Rig Constraints

1. **Metric scale**: Providing calibrated baselines in meters (`rel_tvec` / `cam_from_rig_translation`) yields metrically scaled reconstructions automatically.
2. **Tighter pose constraints**: Synchronized images in the same frame share one `rig_from_world` pose, cutting redundant degrees of freedom.
3. **Zero-overlap unification**: Even front/rear cameras with zero visual overlap unify into **one connected model** inside GLOMAP `GlobalSfMMapper`, with sibling camera propagation during incremental mapping.

---

## `rig_config.json` Format

Place each camera's images in a dedicated subfolder (e.g., `images/cam0/`, `images/cam1/`) with matching synchronized frame filenames so `image_prefix` uniquely maps each sensor.

[`pallax/solvers/rig.py`](../../pallax/solvers/rig.py) accepts both COLMAP 3.x/4.x keys (`cam_from_rig_rotation` / `translation`) and concise keys (`rel_qvec` / `rel_tvec`):

```json
[
  {
    "ref_camera_id": 1,
    "cameras": [
      {
        "camera_id": 1,
        "image_prefix": "cam0/",
        "rel_tvec": [0.0, 0.0, 0.0],
        "rel_qvec": [1.0, 0.0, 0.0, 0.0]
      },
      {
        "camera_id": 2,
        "image_prefix": "cam1/",
        "rel_tvec": [-0.12, 0.0, 0.0],
        "rel_qvec": [1.0, 0.0, 0.0, 0.0]
      }
    ]
  }
]
```

> **Unknown extrinsics**: Omit `rel_tvec` / `rel_qvec` on non-reference cameras to estimate relative extrinsics automatically from an initial sparse reconstruction.

---

## End-to-End Multi-Camera Rig Workflow

### 1. Extract & Match Per-Folder Cameras

```bash
pallax extract --images ws/images --workspace ws \
  --single-camera-per-folder --sfm.camera_model OPENCV

pallax match --images ws/images --workspace ws \
  --match.mode sequential --match.sequential_overlap 10 --match.loop_detection 1
```

### 2. Configure Rigs in `database.db` & Run Rig BA

```python
from pallax import (
    BAConfig,
    ColmapDatabase,
    configure_database_rigs,
    load_rig_config_json,
    run_rig_bundle_adjustment_on_reconstruction,
    save_rig_config_json,
)
from pallax.io.colmap import read_reconstruction, write_reconstruction

# Populate COLMAP 4.2.1 rigs / rig_sensors / frames / frame_data tables
rigs = load_rig_config_json("ws/rig_config.json")
with ColmapDatabase("ws/database.db") as db:
    estimated_rigs = configure_database_rigs(
        db,
        rigs,
        reconstruction=None,  # Pass an initial reconstruction to estimate unknown extrinsics
    )
save_rig_config_json(estimated_rigs, "ws/rig_config_configured.json")

# Joint Rig Bundle Adjustment (optionally refining sensor-from-rig extrinsics)
rec = read_reconstruction("ws/sparse/0", binary=True)
refined_rec, refined_rigs, ba_res = run_rig_bundle_adjustment_on_reconstruction(
    rec,
    estimated_rigs,
    estimate_rig_relative_poses=True,
    config=BAConfig(max_iterations=40),
)
write_reconstruction(refined_rec, "ws/sparse_rig_ba", binary=True, text=False)
save_rig_config_json(refined_rigs, "ws/rig_config_refined.json")
```

### 3. Reconstruct with Rig Constraints

Once `rigs` and `frames` are stored in `database.db`, run `pallax sfm --images ws/images --workspace ws --mapper global` (or `--mapper incremental`), or pass `rig_specs` directly to `GlobalSfMMapper` / `IncrementalSfMMapper`.

---

## Calibrating Unknown Rig Extrinsics

When CAD extrinsics are unavailable:
1. Run unconstrained `pallax sfm --mapper incremental` or `--mapper global` if sensors share visual overlap.
2. Call `configure_database_rigs(db, rigs, reconstruction=init_rec)` to estimate average `sensor_from_rig` poses across frames.
3. Call `run_rig_bundle_adjustment_on_reconstruction(..., estimate_rig_relative_poses=True)` to jointly refine 3D structure and rigid extrinsics.

---

## Tips for 360° / Dual-Fisheye Rigs

- Use `OPENCV_FISHEYE` (ID `5`) or `THIN_PRISM_FISHEYE` (ID `10`) with `--single-camera-per-folder`.
- Keep synchronized frame filenames identical across `front/` and `rear/` folders (e.g., `00001.jpg`).
- GLOMAP `GlobalSfMMapper` natively unifies zero-overlap front/rear rigs (`12/12` images registered, `0.138°` sensor rotation error).

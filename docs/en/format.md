> **Language / 语言**: [简体中文](../format.md) | **English** · [Docs Home](index.md)

# Output Formats

`pallax` reads and writes **100% COLMAP-compatible binary and text sparse reconstructions**, standard dense PLY point clouds and triangle meshes, and legacy photogrammetry exchange formats (`NVM`, `BUNDLER`, `VRML`, `CAM`).

---

## Sparse Reconstruction Format

Each sparse model directory (e.g., `sparse/0/`) contains:

- `cameras.bin` / `cameras.txt`
- `images.bin` / `images.txt`
- `points3D.bin` / `points3D.txt`
- `points3D.ply` *(convenience preview point cloud)*

### `cameras.txt`

One camera per line:

```text
# Camera list with one line of data per camera:
#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
1 SIMPLE_RADIAL 1600 1200 1920.0 800.0 600.0 -0.05
```

### `images.txt`

Two lines per registered image (`world -> camera` pose, quaternion order `[QW, QX, QY, QZ]`):

```text
# Image list with two lines of data per image:
#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
#   POINTS2D[] as (X, Y, POINT3D_ID)
1 0.998 0.01 -0.05 0.02 0.10 -0.04 1.20 1 frame_0001.jpg
214.5 182.1 42  512.0 301.4 -1  ...
```

`POINT3D_ID = -1` denotes an unassociated 2D keypoint.

### `points3D.txt`

One 3D point and its track per line:

```text
# 3D point list with one line of data per point:
#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)
42 1.23 -0.45 4.67 128 134 140 0.41 1 0 2 17 5 9
```

`POINT2D_IDX` is the 0-based index into that image's `POINTS2D[]` array.

---

## Format Conversion & Legacy Exports (`pallax model convert`)

```bash
pallax model convert \
  --input ws/sparse/0 \
  --output out_target \
  --format <TYPE>
```

| `--format` | Description | Output Files |
| --- | --- | --- |
| `BIN` | Compact little-endian COLMAP binary | `cameras.bin`, `images.bin`, `points3D.bin` |
| `TXT` | Human-readable COLMAP text | `cameras.txt`, `images.txt`, `points3D.txt` |
| `PLY` | Binary little-endian RGB sparse point cloud | `points3D.ply` (or target `.ply`) |
| `NVM` | VisualSFM `NVM_V3` (negates `k1` per VisualSFM convention) | `reconstruction.nvm` (or target `.nvm`) |
| `BUNDLER` | Bundler v0.3 (applies OpenGL `diag(1,-1,-1)` flip) | `bundle.out` + `list.txt` |
| `VRML` | VRML 2.0 point set | `points3D.wrl` (or target `.wrl`) |
| `CAM` | Middlebury/PMVS per-image camera files | `<image_stem>.cam` |

---

## Dense Workspace Structure

Both `pallax reconstruct --dense` and `pallax dense` write depth maps, photometric costs, and surface normals under `dense/stereo`. Fusion uses the per-view resolution and intrinsics recorded in `mvs_meta.json`, falling back to `image_<image_id>` stems when image basenames collide across subfolders.

```text
dense/
├── images/                         # Undistorted pinhole RGB images
├── sparse/                         # Sparse model aligned to pinhole cameras
├── stereo/
│   ├── depth_maps/
│   │   ├── <stem>_depth.npy        # float32 (H, W) depth map
│   │   ├── <stem>_cost.npy         # float32 (H, W) matching cost (1 - NCC in [0, 2])
│   │   └── <stem>_depth.png        # Colormapped depth preview
│   ├── normal_maps/
│   │   └── <stem>_normal.npy       # float32 (H, W, 3) surface normals (camera frame)
│   └── mvs_meta.json               # {image_id: {map_stem, name, width, height, K, src_ids, depth_min, depth_max}}
├── fused.ply                       # Binary PLY (x, y, z, nx, ny, nz, red, green, blue)
├── meshed-poisson.ply              # Binary PLY triangle mesh (Screened Poisson)
└── meshed-delaunay.ply             # Binary PLY triangle mesh (Delaunay)
```

---

## Model Utilities & Transform Matrices ([`pallax/io/model_tools/`](../../pallax/io/model_tools/))

In Python, `pallax.io.model_tools` also provides Sim(3) alignment (`align_model_sim3_ransac`), bounding-box cropping (`crop_reconstruction`), spatial splitting (`split_reconstruction`), and similarity transforms (`transform_reconstruction`), supporting 3×4 or 4×4 `Sim(3)` / `SE(3)` matrices:

```text
2.0 0.0 0.0 10.0
0.0 2.0 0.0 -5.0
0.0 0.0 2.0 3.0
```

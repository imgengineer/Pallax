> **Language / 语言**: [简体中文](../tutorial.md) | **English** · [Docs Home](index.md)

# Tutorial

This tutorial walks through a complete photogrammetry workflow with `pallax` — from raw photos to sparse SfM, GPU Bundle Adjustment, dense PatchMatch MVS, and surface meshing. All workspace outputs (`database.db`, `sparse/0/`, `dense/`) are 100% interoperable with COLMAP 4.2.1.

---

## Quickstart: One-Shot Reconstruction (`pallax reconstruct`)

Run feature extraction, matching, verification, sparse SfM, undistortion, PatchMatch MVS, fusion, and surface meshing in a single command:

```bash
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --mapper global \
  --mesher both \
  --dense \
  --sfm.camera_model SIMPLE_RADIAL \
  --sfm.shared_camera \
  -o sift.max_num_features=8192 \
  -o mvs.max_image_size=640
```

Key options:
- `--mapper`: `incremental` (default), `global` (paper-exact GLOMAP), or `hierarchical` (spectral-cut large-scale SfM).
- `--mesher`: `poisson`, `delaunay`, `both`, or `none`.
- `--dense` / `--no-dense`: toggle dense MVS, fusion, and meshing.
- `--preset`: named frontend presets (`white_wall`, `aliked_lg`, `sift_lg`, `splg_dino`, `romav2_dino` — see [Features & Matching](features.md)).
- `--save-config ws/config.json`: save the fully resolved `PipelineConfig` JSON for reproducibility.

### Try Without Real Photos (Built-In Synthetic Scene)

```bash
# Generate a textured synthetic dataset with ground-truth poses and 3D points
pallax model synthetic \
  --output /tmp/synth_scene \
  --num-images 10 \
  --num-points 250 \
  --camera-model SIMPLE_RADIAL \
  --seed 42

# Run end-to-end reconstruction
pallax reconstruct \
  --images /tmp/synth_scene/images \
  --workspace /tmp/synth_ws \
  --mapper global \
  --dense
```

---

## Workspace Layout

Outputs follow the standard COLMAP directory structure:

```text
workspace/
├── database.db                 # COLMAP 4.2.1 compatible SQLite database
├── report.json                 # Stage timings, pair counts, sparse/dense stats
├── sparse/
│   └── 0/                      # Largest connected model (1, 2, ... if disconnected)
│       ├── cameras.bin / .txt
│       ├── images.bin / .txt
│       ├── points3D.bin / .txt
│       └── points3D.ply
└── dense/
    ├── images/                 # Undistorted pinhole RGB images
    ├── sparse/                 # Sparse model aligned to undistorted pinhole cameras
    ├── stereo/
    │   ├── depth_maps/         # *_depth.npy, *_cost.npy, *_depth.png
    │   ├── normal_maps/        # *_normal.npy
    │   └── mvs_meta.json       # Source views and depth ranges
    ├── fused.ply               # Fused dense point cloud with normals & RGB
    ├── meshed-poisson.ply      # Screened Poisson triangle mesh
    └── meshed-delaunay.ply     # Visibility-guided Delaunay triangle mesh
```

---

## Modular Stage-by-Stage Workflow

When inspecting intermediate artifacts or comparing mappers and MVS settings, export a JSON config and invoke stages individually:

### Step 0: Export a Reproducible Config

```bash
pallax export-config --output ws/config.json \
  --sfm.camera_model SIMPLE_RADIAL \
  --sfm.shared_camera \
  --sift.max_image_size 1600 \
  --sift.max_num_features 8192 \
  --match.mode exhaustive
```

### Step 1: Feature Extraction

```bash
pallax extract \
  --images ws/images \
  --workspace ws \
  --config ws/config.json
```

> **Indoor white walls**: Pass `--preset white_wall` to enable 2× upsampling, low DoG peak threshold (`0.0022`), and `16×12` spatial-grid budgeting. For severely textureless walls, use `pallax reconstruct --preset romav2_dino`.

### Step 2: Matching & Geometric Verification

Choose `--match.mode` according to capture pattern:

```bash
# Unordered collection (< ~200 images): exhaustive
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode exhaustive --match.max_ratio 0.80 --two_view.max_epipolar_error 4.0

# Video / sequential capture with loop closure
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode sequential --match.sequential_overlap 10 --match.loop_detection 1

# Large unordered collections: hierarchical GPU vocab-tree
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode vocab_tree --match.vocab_tree_num_neighbors 30

# GPS-tagged aerial imagery: spatial nearest neighbors
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode spatial --match.spatial_max_num_neighbors 20 --match.spatial_max_distance 100.0
```

### Step 3: Sparse Structure-from-Motion

```bash
# Incremental SfM (most forgiving under noisy matches or mixed uncalibrated cameras)
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper incremental

# Paper-exact GLOMAP Global SfM (fastest, drift-resistant, handles collinear motion)
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper global

# Hierarchical SfM (spectral normalized-cut divide-and-conquer + Sim(3) merge + BA)
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper hierarchical
```

### Step 4: Inspect, Align Orientation & Standalone BA

```bash
pallax model analyze --input ws/sparse/0

pallax model orient --input ws/sparse/0 --output ws/sparse_aligned

pallax ba \
  --input ws/sparse_aligned \
  --output ws/sparse_ba \
  --backend ceres \
  --max_iterations 50 \
  --refine_principal_point 0
```

### Step 5: Dense PatchMatch MVS & Surface Meshing

```bash
# Undistortion + PatchMatch MVS + deduplicated fusion + meshing (defaults match COLMAP 4.2.1 HIGH: 2400px / r=5 / 5-view fusion)
pallax dense \
  --images ws/images \
  --workspace ws \
  --config ws/config.json \
  --mesher both \
  --mvs.max_image_size 2400 \
  --mvs.num_iterations 5 \
  --mvs.geom_consistency 1 \
  --fusion.min_num_consistent 4 \
  --fusion.deduplicate 1

# Re-mesh an existing fused.ply with custom parameters
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-poisson.ply \
  --method poisson --resolution 128 --screening-weight 4.0 --trim 10.0

pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-delaunay.ply \
  --method delaunay --sparse ws/dense/sparse
```

---

## Export & Filtering

```bash
# Export to TXT / BIN / PLY / VisualSFM NVM / Bundler / VRML / CAM
pallax model convert --input ws/sparse/0 --output ws/model.nvm --format NVM

# Filter outlier points and re-extract RGB colors
pallax model filter --input ws/sparse/0 --output ws/sparse_clean --min-track-len 3 --max-reproj-error 2.0
pallax model color  --input ws/sparse_clean --images ws/images --output ws/sparse_colored
```

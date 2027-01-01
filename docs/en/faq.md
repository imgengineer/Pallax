> **Language / 语言**: [简体中文](../faq.md) | **English** · [Docs Home](index.md)

# Frequently Asked Questions (FAQ)

Practical guidance for choosing frontends, tuning solvers, managing memory, and troubleshooting `pallax`.

---

### 1. Which feature/matcher stack should I choose?

- **General outdoor / architecture / statues**: Default `SIFT` is fastest and natively matches COLMAP `uint8` descriptors.
- **Fast learned features**: `--preset aliked_lg` (`ALIKED-N16ROT` + `LightGlue`).
- **Low-light or repetitive indoor rooms**: `--preset splg_dino` (low-threshold `SuperPoint` + `LightGlue` + DINOv3 retrieval).
- **Smooth white walls / textureless interiors (highest quality)**: `--preset romav2_dino` (dense `RoMa v2` + zero-cost `DINOv3 ViT-L` global retrieval).
- **Fast white walls without heavy models**: `--preset white_wall` (2× upsampled SIFT + low DoG threshold + spatial-grid quota).
- **Raw DINOv3 patch descriptors**: Best used for **global pair retrieval** (`mode="retrieval"`), not standalone local matching on blank walls.

---

### 2. How do I save and reuse reproducible configurations?

Export a JSON config with `pallax export-config`, then combine `--config` with targeted overrides:

```bash
pallax export-config --preset aliked_lg --output config.json
pallax reconstruct --images imgs --workspace ws --config config.json -o mvs.max_image_size=800
```

Precedence: `--section.field` > `-o KEY=VAL` > `--config JSON` > `--preset` > defaults.

---

### 3. When should I use `incremental`, `global` (GLOMAP), or `hierarchical` SfM?

- **`global` (GLOMAP)**: Best default for well-connected scenes — fastest, drift-resistant on long loops, handles collinear trajectories, and natively unifies zero-overlap rigs.
- **`incremental`**: Most resilient under noisy matches, sparse overlap, or mixed uncalibrated lenses.
- **`hierarchical`**: Best for very large collections (> 500–1,000 images) via spectral-cut partitioning and bottom-up Sim(3) merging.

---

### 4. Which camera model should I pick?

- **Unknown phone / DSLR photos**: `SIMPLE_RADIAL` (default, 4 params) — most stable against overfitting.
- **OpenCV-calibrated pinhole**: `OPENCV` (8 params) or `FULL_OPENCV` (12 params).
- **Action cameras / fisheye**: `OPENCV_FISHEYE` (8 params) or `THIN_PRISM_FISHEYE` (12 params).
- **Project Aria / ultra-wide COLMAP 4.x**: `RAD_TAN_THIN_PRISM_FISHEYE` (ID `11`, 16 params).
- **Already undistorted / synthetic**: `SIMPLE_PINHOLE` or `PINHOLE`.

See [Camera Models](cameras.md) for exact parameter ordering.

---

### 5. When should I share, supply, or freeze intrinsics?

- **Share intrinsics** (`--sfm.shared_camera`): Always enable for fixed-lens/fixed-focus captures; use `--single-camera-per-folder` for multi-camera rigs or mixed lenses.
- **Supply known intrinsics**: Pass `camera_override=Camera.from_params(...)` in Python (see [Camera Models](cameras.md)).
- **Freeze intrinsics**: Pass `--refine_focal_length 0 --refine_principal_point 0 --refine_extra_params 0` to `pallax ba` or set them on `BAConfig`.
- **Principal point `(cx, cy)`**: Keep `refine_principal_point=False` unless your capture has strong parallax and camera roll diversity.

---

### 6. How do I use GPS pose priors or geo-register a model?

- **During SfM**: EXIF GPS tags are imported into `database.db` (`pose_priors`). Pass `pose_priors` to `reconstruct_sparse` / `bundle_adjust` or set `pose_prior_weight` in `GlobalSfMConfig` / `BAConfig`.
- **Post-hoc alignment**: Use [`pallax.io.model_tools.align_model_sim3_ransac`](../../pallax/io/model_tools/sim3.py) to align camera centers to reference coordinates or GPS ENU positions.

---

### 7. How do I merge disconnected models or align gravity?

```bash
# Merge two sub-models sharing at least 3 registered images
pallax model merge --input ws/sparse/0 --ref ws/sparse/1 --output ws/sparse_merged

# Align gravity and principal horizontal axes
pallax model orient --input ws/sparse_merged --output ws/sparse_aligned
```

---

### 8. How do I mask out sky, pedestrians, or watermarks?

Provide a directory of binary masks (white = keep, black = ignore) via `--masks <dir>`:
- `pallax reconstruct --images imgs --workspace ws --masks masks --dense`
- `pallax extract --images imgs --workspace ws --masks masks`
- `pallax dense --images imgs --workspace ws --masks masks`

---

### 9. My fused dense point cloud is noisy or too dense — how do I tune it?

By default `pallax` strictly matches official **COLMAP 4.2.1 `Quality::HIGH`** dense settings (`mvs.max_image_size=2400`, `mvs.window_radius=5`, `mvs.num_src_images=20`, `fusion.min_num_consistent=4` i.e. 5 total views including ref, `fusion.min_triangulation_angle_deg=3.0`, and cross-view deduplication `fusion.deduplicate=True`):
- **Reduce noise / distant background outliers**: Increase `--fusion.min_triangulation_angle_deg 4.0`, raise `--fusion.min_num_consistent 5` (6 total views), or set `--fusion.bounding_box xmin,ymin,zmin,xmax,ymax,zmax`.
- **Uniform downsampling**: Set `--fusion.voxel_size 0.02` (overrides automatic GSD voxel sizing).
- **Keep more points on low-texture walls or sparse captures**: Lower `--fusion.min_num_consistent 2` (3 total views) or `--fusion.min_triangulation_angle_deg 2.0`, and keep `--mvs.geom_consistency 1`.

---

### 10. How do I reduce VRAM and RAM usage on large scenes?

- Export `XLA_PYTHON_CLIENT_PREALLOCATE=false` before launching.
- Set `--mvs.cache_size_gb 2.0 --fusion.cache_size_gb 2.0` to enable `DiskLRUArrayCache` streaming.
- Defaults (`--mvs.max_image_size 2400 --mvs.window_radius 5`) target high-resolution quality; for faster previews or smaller GPUs, lower resolution and patch radius (e.g., `--mvs.max_image_size 800 --mvs.window_radius 3`, or `640` / `480`).
- Enable `BAConfig(matrix_free_jvp=True)` or `BAConfig(backend="caspar")` to cut peak Jacobian VRAM on large Bundle Adjustment problems.

---

### 11. Why is the first run slower, and can `pallax` run on CPU?

The first run compiles XLA and Mosaic GPU (or CuTe DSL) kernels and saves them under `PALLAX_XLA_CACHE_DIR` (default `~/.cache/pallax_xla`). Subsequent processes load from disk (NVIDIA A100 80GB: `67.8 s` cold → `13.0–15.4 s` warm disk → `0.83–0.91 s` steady state). You can also precompile a `.jaxaot` bundle via `pallax export-aot`. Without a GPU, `pallax` falls back cleanly to XLA CPU for tests, CLI validation, and model utilities.

---

### 12. Why do DINOv3 downloads return HTTP 401/403?

Meta's `facebook/dinov3-*` checkpoints are gated on HuggingFace. Accept the model license on HuggingFace and export your token:

```bash
export HF_TOKEN="hf_your_token_here"
```

DINOv2, SuperPoint+LightGlue, ALIKED, LightGlue, and RoMa v2 do not require `HF_TOKEN`.

---

### 13. Does `pallax` have a desktop GUI?

No. `pallax` is a headless CLI and Python API engine. Open `database.db` and `sparse/0` directly in official **COLMAP GUI**, or inspect `*.ply` clouds and meshes in **CloudCompare**, **MeshLab**, or **Blender**.

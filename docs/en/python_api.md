> **Language / 语言**: [简体中文](../python_api.md) | **English** · [Docs Home](index.md)

# Python API

All functional pipelines, frozen configuration dataclasses, registered JAX PyTrees, Flax NNX vision models, SQLite database interfaces, and geometry solvers are lazily exported from the top-level `pallax` package (see [`pallax/__init__.py`](../../pallax/__init__.py)).

---

## 1. Pure In-Memory Functional API ([`pallax.api`](../../pallax/api.py))

Zero mandatory SQLite or disk I/O — pass NumPy or JAX image arrays directly and compose stages cleanly.

### One-Shot Reconstruction

```python
import pallax
from pallax import PipelineConfig

cfg = PipelineConfig.from_preset("aliked_lg")
cfg = cfg.replace(
    sfm=cfg.sfm.replace(camera_model="SIMPLE_RADIAL", shared_camera=True),
    mvs=cfg.mvs.replace(max_image_size=640),
)

out = pallax.reconstruct(
    images,                 # Sequence[np.ndarray | jax.Array], (H, W, 3) uint8
    config=cfg,
    mapper="global",        # "incremental" | "global" | "hierarchical"
    run_dense=True,
    run_mesh=True,
    mesh_method="poisson",  # "poisson" | "delaunay"
)
print(out.reconstruction.summary())
# out.features, out.matches, out.two_view_geometries,
# out.dense_views, out.dense_estimates, out.fused_cloud, out.mesh
```

### Composable Stage Functions

```python
from pallax import (
    BAConfig,
    FusionConfig,
    MVSConfig,
    MatchConfig,
    SiftConfig,
    TwoViewConfig,
    bundle_adjust,
    extract_features,
    fuse_depth_maps,
    match_features,
    reconstruct_dense,
    reconstruct_mesh,
    reconstruct_sparse,
    verify_two_view,
)

# 1. Extract -> 2. Match -> 3. Two-view verification
feats = extract_features(images, backend="sift", config=SiftConfig(max_num_features=4096))
matches = match_features(feats, config=MatchConfig(mode="exhaustive"))
geoms = verify_two_view(feats, matches, cameras, image_metas, config=TwoViewConfig())

# 4. Sparse SfM -> 5. Bundle Adjustment
rec = reconstruct_sparse(cameras, image_metas, feats, geoms, mode="global")
rec_ba, ba_res = bundle_adjust(rec, config=BAConfig(backend="ceres", max_iterations=50))

# 6. Dense PatchMatch MVS + Fusion -> 7. Surface Meshing
views, dense_est, cloud = reconstruct_dense(
    rec_ba,
    images,
    mvs_config=MVSConfig(max_image_size=640),
    fusion_config=FusionConfig(min_num_consistent=2),
)
mesh = reconstruct_mesh(cloud, method="poisson", grid_resolution=128)
```

For array-level optimization over a packed [`SceneState`](../../pallax/types.py) PyTree, call `bundle_adjust_scene(scene, cameras, ...)`.

---

## 2. Workspace Pipeline ([`pallax.pipeline`](../../pallax/pipeline.py))

When you want COLMAP 4.2.1 `database.db`, `sparse/0/`, and `dense/` written to disk:

```python
from pallax import PipelineConfig, run_colmap_pipeline

cfg = PipelineConfig.from_preset("romav2_dino")
cfg = cfg.replace(
    sfm=cfg.sfm.replace(shared_camera=True),
    mvs=cfg.mvs.replace(max_image_size=640),
    run_dense=True,
)

result = run_colmap_pipeline(
    image_dir="/path/to/images",
    workspace_dir="/path/to/workspace",
    config=cfg,
    mapper_type="global",   # "incremental" | "global" | "hierarchical"
    mesher="both",          # "poisson" | "delaunay" | "both" | "none"
    save_database=True,
    verbose=True,
)
print(result.report)
```

Key optional arguments:
- `camera_override: Optional[Camera]`: enforce known intrinsics across all images
- `image_names: Optional[List[str]]`: reconstruct a specific image subset
- `mask_dir: Optional[str | Path]`: directory of binary foreground masks
- `single_camera_per_folder: bool`: share one camera per image subfolder
- `run_extraction` / `run_matching` / `run_sparse`: toggle individual stages
- `global_config`, `hierarchical_config`, `gravity_dirs`, `aot_cache_dir`: tune GLOMAP, hierarchical SfM, gravity priors, and `.jaxaot` dispatch

---

## 3. Frozen Configs & JSON Serialization ([`pallax.config`](../../pallax/config.py))

Every config inherits from `ConfigBase` (`@dataclass(frozen=True)`), making it hashable for `@jax.jit` static arguments with `.replace(...)` functional updates and JSON serialization:

```python
from pallax import PipelineConfig
from pallax.cli.config_cli import apply_overrides

cfg = PipelineConfig.from_preset("white_wall")
cfg = apply_overrides(cfg, ["sift.max_num_features=4096", "sfm.shared_camera=true"])
cfg.to_json("pipeline_config.json")
loaded = PipelineConfig.from_json("pipeline_config.json")
```

| Dataclass | Responsibility |
| --- | --- |
| `PipelineConfig` | Top-level configuration and `.from_preset(name)` |
| `DataLoaderConfig` | Google Grain + OpenCV parallel image decoding (`num_threads`, `prefetch_buffer_size`, sharding) |
| `SiftConfig` | GPU SIFT / RootSIFT / DSP-SIFT and `.white_wall_preset()` |
| `DINOConfig` | DINOv2/v3 backbone, `mode`, `keypoint_detector`, `dino_weight`, `max_image_size`, `pca_dim` |
| `ALIKEDLightGlueConfig` | Pretrained `ALIKED` (`t16`/`n16`/`n16rot`/`n32`) + LightGlue / brute-force matching |
| `SuperPointLightGlueConfig` | Pretrained `ETH-CVG/lightglue_superpoint` |
| `RoMaV2Config` | Dense `RoMa v2` (`setting`, `bidirectional`, `cert_threshold`, `cycle_error_px`, `merge_radius_px`, `use_dino_retrieval`) |
| `MatchConfig` | Pairing mode, `max_ratio`, `max_distance`, `cross_check`, `guided_matching`, `matcher_type` |
| `TwoViewConfig` | RANSAC iterations, epipolar/homography thresholds, `essential_solver` (`"auto"`/`"5pt"`/`"8pt"`) |
| `PnPConfig` | Lambda-Twist 3-pt P3P RANSAC + nonlinear refinement |
| `BAConfig` | Sparse Schur / matrix-free JVP-VJP / `caspar` GPU PCG BA (`backend`, `loss_type`, `refine_*`, `matrix_free_jvp`) |
| `SfMConfig` | Incremental SfM thresholds and local/global BA triggers |
| `GlobalSfMConfig` | GLOMAP rotation averaging and joint camera/point positioning |
| `HierarchicalSfMConfig` | Spectral-cut leaf size, overlap, and bottom-up merge BA |
| `MVSConfig` | Multiscale PatchMatch MVS, window radius/step, geometric consistency, `cache_size_gb`, `mask_path` |
| `FusionConfig` | Consistency thresholds, `min_triangulation_angle_deg`, `deduplicate`, `voxel_size`, `bounding_box` |

---

## 4. Database & Sparse Model I/O ([`pallax.io`](../../pallax/io/))

```python
from pallax import Camera, ColmapDatabase
from pallax.io.colmap import read_reconstruction, write_reconstruction

with ColmapDatabase("ws/database.db") as db:
    cam = Camera.from_default(1, width=1600, height=1200, model="SIMPLE_RADIAL")
    cid = db.add_camera(cam)
    iid = db.add_image("frame_0001.jpg", cid)
    print(db.stats())

rec = read_reconstruction("ws/sparse/0", binary=True)
print(rec.summary())
write_reconstruction(rec, "ws/sparse_txt", binary=False, text=True)
```

---

## 5. Flax NNX Models & Low-Level Solvers

### Neural Vision Modules ([`pallax.nn`](../../pallax/nn/))

```python
from pallax import (
    ALIKED,
    ALIKEDPretrainedJAX,
    DINOBackbone,
    DINORetrieverJAX,
    LightGlue,
    PretrainedLightGlueJAX,
    RoMaV2,
    RoMaV2Config,
    RoMaV2JAX,
    SuperPoint,
    SuperPointJAX,
)

# Batched RoMa v2 encoding & matching (pure JAX / Flax NNX, zero PyTorch/ONNX)
roma = RoMaV2JAX(RoMaV2Config(enabled=True, setting="fast"))
cached = roma.encode_images_batch([rgb1, rgb2, rgb3])
preds = roma.match_pairs_from_cached_batch([(cached[0], cached[1]), (cached[1], cached[2])])

# Batched LightGlue via jax.vmap
lg = PretrainedLightGlueJAX(features="aliked", filter_threshold=0.1)
matches_map = lg.match_pairs_gpu(features_dict, [(1, 2), (2, 3)], batch_size=8)
```

### Geometry, Solvers, Model Tools & Dense Reconstruction

- **Geometry** ([`pallax/geometry/`](../../pallax/geometry/)): `five_point_essential`, `estimate_two_view_geometry`, `verify_image_pairs_batch`, `undistort_views_batch`
- **SfM & BA** ([`pallax/solvers/`](../../pallax/solvers/)): `IncrementalSfMMapper`, `GlobalSfMMapper`, `solve_global_rotations_gpu`, `solve_global_positioning_joint_gpu`, `run_bundle_adjustment`, `run_hierarchical_sfm`
- **Multi-Camera Rigs** ([`pallax/solvers/rig.py`](../../pallax/solvers/rig.py)): `load_rig_config_json`, `save_rig_config_json`, `configure_database_rigs`, `run_rig_bundle_adjustment_on_reconstruction`
- **Model Tools** ([`pallax/io/model_tools/`](../../pallax/io/model_tools/)): `cluster_reconstruction`, `align_model_sim3_ransac`, `transform_reconstruction`, `split_reconstruction`, `filter_reconstruction_points`, `generate_synthetic_dataset`, `convert_reconstruction`
- **Dense & Meshing** ([`pallax/dense/`](../../pallax/dense/)): `run_patchmatch_mvs`, `DiskLRUArrayCache`, `fuse_dense_views`, `poisson_surface_reconstruction`, `delaunay_surface_reconstruction`

---

## 6. Multi-GPU SPMD, AOT Cache & Runtime Probes ([`pallax.kernels`](../../pallax/kernels/))

```python
from pallax import (
    export_pallax_aot_bundle,
    has_mosaic_gpu,
    num_devices,
    sharded_extract_sift_batch,
    sharded_match_pairs_batch,
    sharded_patchmatch_mvs,
    sharded_verify_two_view_batch,
)
from pallax.kernels.runtime import configure_jax_runtime, has_cudnn_sdpa

configure_jax_runtime(enable_x64=True)
print("Devices:", num_devices(), "| Mosaic GPU:", has_mosaic_gpu(), "| cuDNN SDPA:", has_cudnn_sdpa())
```

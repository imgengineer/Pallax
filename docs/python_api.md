> **语言 / Language**: 简体中文（默认） | [English](en/python_api.md) · [文档首页](README.md)

# Python API

所有纯内存函数式接口、不可变配置数据类、注册 JAX PyTrees、Flax NNX 神经视觉模型、SQLite 数据库与稀疏模型工具均可直接从 `pallax` 顶层懒加载导入（完整导出列表见 [`pallax/__init__.py`](../pallax/__init__.py)）。

---

## 1. 纯内存函数式 API（[`pallax.api`](../pallax/api.py)）

零 SQLite、零磁盘 I/O 强制依赖，直接接受 NumPy / JAX 图像数组与 PyTree 状态，适合科研实验、端到端集成与自定义流水线。

### 一键端到端重建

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

### 按阶段自由组合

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

# 1. 提取 -> 2. 匹配 -> 3. 双视图几何验证
feats = extract_features(images, backend="sift", config=SiftConfig(max_num_features=4096))
matches = match_features(feats, config=MatchConfig(mode="exhaustive"))
geoms = verify_two_view(feats, matches, cameras, image_metas, config=TwoViewConfig())

# 4. 稀疏重建 -> 5. 光束法平差
rec = reconstruct_sparse(cameras, image_metas, feats, geoms, mode="global")
rec_ba, ba_res = bundle_adjust(rec, config=BAConfig(backend="ceres", max_iterations=50))

# 6. 稠密 PatchMatch MVS + 融合 -> 7. 表面网格
views, dense_est, cloud = reconstruct_dense(
    rec_ba,
    images,
    mvs_config=MVSConfig(max_image_size=640),
    fusion_config=FusionConfig(min_num_consistent=2),
)
mesh = reconstruct_mesh(cloud, method="poisson", grid_resolution=128)
```

还可使用 `bundle_adjust_scene(scene, cameras, ...)` 直接对打包好的 [`SceneState`](../pallax/types.py) JAX PyTree 运行纯数组级光束法平差。

---

## 2. 磁盘工作区流水线（[`pallax.pipeline`](../pallax/pipeline.py)）

需要读写 COLMAP 4.2.1 `database.db` 与标准 `sparse/0/`、`dense/` 目录结构时，使用 `run_colmap_pipeline`：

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

常用可选参数：
- `camera_override: Optional[Camera]`：强制为全部图像指定已知内参
- `image_names: Optional[List[str]]`：仅重建指定文件名列表
- `mask_dir: Optional[str | Path]`：前景二值掩码目录
- `single_camera_per_folder: bool`：按子目录共享内参
- `run_extraction` / `run_matching` / `run_sparse`：分阶段开关
- `global_config`、`hierarchical_config`、`gravity_dirs`、`aot_cache_dir`：控制 GLOMAP / 分层 SfM、重力先验与 `.jaxaot` 缓存

---

## 3. 冻结配置类与 JSON 序列化（[`pallax.config`](../pallax/config.py)）

所有配置类均继承自 `ConfigBase` 且为 `@dataclass(frozen=True)`，可直接作为 `@jax.jit` 的静态参数，支持 `.replace(...)` 函数式更新与 `.to_json()` / `.from_json()` 序列化：

```python
from pallax import PipelineConfig
from pallax.cli.config_cli import apply_overrides

cfg = PipelineConfig.from_preset("white_wall")
cfg = apply_overrides(cfg, ["sift.max_num_features=4096", "sfm.shared_camera=true"])
cfg.to_json("pipeline_config.json")
loaded = PipelineConfig.from_json("pipeline_config.json")
```

| Dataclass | 职责 |
| --- | --- |
| `PipelineConfig` | 主配置与 `.from_preset(name)` |
| `DataLoaderConfig` | Google Grain + OpenCV 并行解码（`num_threads`、`prefetch_buffer_size`、`mp_num_workers`、分片） |
| `SiftConfig` | GPU SIFT / RootSIFT / DSP-SIFT 与 `.white_wall_preset()` |
| `DINOConfig` | DINOv2/v3 骨干、`mode`、`keypoint_detector`、`dino_weight`、`max_image_size`、`pca_dim` |
| `ALIKEDLightGlueConfig` | 预训练 `ALIKED`（`t16`/`n16`/`n16rot`/`n32`）+ LightGlue / 暴力匹配 |
| `SuperPointLightGlueConfig` | 预训练 `ETH-CVG/lightglue_superpoint` |
| `RoMaV2Config` | 稠密 `RoMa v2`（`setting`、`bidirectional`、`cert_threshold`、`cycle_error_px`、`merge_radius_px`、`use_dino_retrieval`） |
| `MatchConfig` | 配对模式、`max_ratio`、`max_distance`、`cross_check`、`guided_matching`、`matcher_type` |
| `TwoViewConfig` | RANSAC 迭代次数、对极/单应误差、`essential_solver`（`"auto"`/`"5pt"`/`"8pt"`） |
| `PnPConfig` | Lambda-Twist 3 点 P3P RANSAC + 非线性精化 |
| `BAConfig` | 稀疏 Schur / 无矩阵 JVP-VJP / `caspar` GPU PCG BA（`backend`、`loss_type`、`refine_*`、`matrix_free_jvp`） |
| `SfMConfig` | 增量式 SfM 阈值、局部/全局 BA 触发策略 |
| `GlobalSfMConfig` | GLOMAP 旋转/位置平均与联合定位 |
| `HierarchicalSfMConfig` | 谱切割叶子规模、重叠率与合并 BA |
| `MVSConfig` | PatchMatch 多尺度、窗口步长、几何一致性、`cache_size_gb`、`mask_path` |
| `FusionConfig` | 一致性阈值、`min_triangulation_angle_deg`、`deduplicate`、`voxel_size`、`bounding_box` |

---

## 4. 数据库与稀疏模型读写（[`pallax.io`](../pallax/io/)）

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

## 5. Flax NNX 神经模型与底层几何求解器

### 神经特征与匹配（[`pallax.nn`](../pallax/nn/)）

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

# RoMa v2 批量编码与批量匹配（纯 JAX / Flax NNX，零 PyTorch/ONNX）
roma = RoMaV2JAX(RoMaV2Config(enabled=True, setting="fast"))
cached = roma.encode_images_batch([rgb1, rgb2, rgb3])
preds = roma.match_pairs_from_cached_batch([(cached[0], cached[1]), (cached[1], cached[2])])

# LightGlue jax.vmap 批量匹配
lg = PretrainedLightGlueJAX(features="aliked", filter_threshold=0.1)
matches_map = lg.match_pairs_gpu(features_dict, [(1, 2), (2, 3)], batch_size=8)
```

### 几何、SfM、模型工具与稠密重建

- **几何求解器**（[`pallax/geometry/`](../pallax/geometry/)）：`five_point_essential`、`estimate_two_view_geometry`、`verify_image_pairs_batch`、`undistort_views_batch`
- **SfM 与 BA**（[`pallax/solvers/`](../pallax/solvers/)）：`IncrementalSfMMapper`、`GlobalSfMMapper`、`solve_global_rotations_gpu`、`solve_global_positioning_joint_gpu`、`run_bundle_adjustment`、`run_hierarchical_sfm`
- **多目 Rig**（[`pallax/solvers/rig.py`](../pallax/solvers/rig.py)）：`load_rig_config_json`、`save_rig_config_json`、`configure_database_rigs`、`run_rig_bundle_adjustment_on_reconstruction`
- **模型编辑与导出**（[`pallax/io/model_tools/`](../pallax/io/model_tools/)）：`cluster_reconstruction`、`align_model_sim3_ransac`、`transform_reconstruction`、`split_reconstruction`、`filter_reconstruction_points`、`generate_synthetic_dataset`、`convert_reconstruction`
- **稠密与网格**（[`pallax/dense/`](../pallax/dense/)）：`run_patchmatch_mvs`、`DiskLRUArrayCache`、`fuse_dense_views`、`poisson_surface_reconstruction`、`delaunay_surface_reconstruction`

---

## 6. 多 GPU SPMD、AOT 缓存与运行时探测（[`pallax.kernels`](../pallax/kernels/)）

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

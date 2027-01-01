> **语言 / Language**: 简体中文（默认） | [English](en/tutorial.md) · [文档首页](README.md)

# 使用教程

本教程带你从原始照片一路完成稀疏重建（SfM）、光束法平差（BA）、稠密多视角立体（PatchMatch MVS）与表面网格重建。所有输出工作区（`database.db`、`sparse/0/`、`dense/`）均与官方 COLMAP 4.2.1 完全互通。

---

## 快速开始：一键重建（`pallax reconstruct`）

只需一条命令即可完成特征提取、匹配、几何验证、稀疏 SfM、去畸变、PatchMatch MVS、融合与网格生成：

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

常用核心参数：
- `--mapper`：`incremental`（默认，增量式）、`global`（论文级 GLOMAP 全局式）、`hierarchical`（大规模谱切割分层式）。
- `--mesher`：`poisson`、`delaunay`、`both` 或 `none`。
- `--dense` / `--no-dense`：是否运行去畸变、PatchMatch MVS、融合与网格重建。
- `--preset`：一键启用神经前端或白墙预设——`white_wall`、`aliked_lg`、`sift_lg`、`splg_dino`、`romav2_dino`（详见 [特征提取与匹配](features.md)）。
- `--save-config ws/config.json`：将本次解析生效的完整 `PipelineConfig` 保存为 JSON 便于复现。

### 无实拍图快速体验（内置合成场景）

```bash
# 生成带真值稀疏模型与纹理图像的合成数据集
pallax model synthetic \
  --output /tmp/synth_scene \
  --num-images 10 \
  --num-points 250 \
  --camera-model SIMPLE_RADIAL \
  --seed 42

# 在合成图集上运行端到端重建
pallax reconstruct \
  --images /tmp/synth_scene/images \
  --workspace /tmp/synth_ws \
  --mapper global \
  --dense
```

---

## 工作区目录结构

运行完成后，输出目录与官方 COLMAP 完全对齐：

```text
workspace/
├── database.db                 # 兼容官方 COLMAP 4.2.1 的 SQLite 数据库
├── report.json                 # 各阶段耗时、匹配对数、稀疏/稠密统计
├── sparse/
│   └── 0/                      # 最大连通子模型（若不连通则同时输出 1, 2, ...）
│       ├── cameras.bin / .txt
│       ├── images.bin / .txt
│       ├── points3D.bin / .txt
│       └── points3D.ply
└── dense/
    ├── images/                 # 去畸变后的针孔图像
    ├── sparse/                 # 与稠密图像对齐的稀疏模型
    ├── stereo/
    │   ├── depth_maps/         # *_depth.npy、*_cost.npy 与可视化 *_depth.png
    │   ├── normal_maps/        # *_normal.npy
    │   └── mvs_meta.json       # 源视角 ID 与深度范围
    ├── fused.ply               # 带法线与 RGB 的稠密点云
    ├── meshed-poisson.ply      # Screened Poisson 三角网格
    └── meshed-delaunay.ply     # 可见性引导 Delaunay 三角网格
```

---

## 典型分步实战流程（模块化 CLI）

实际工程中（如检查数据库、单独调整匹配策略或重复试验不同重建器与 MVS 分辨率），推荐导出 JSON 配置并分阶段运行：

### 第 0 步：生成可复现 JSON 配置文件

```bash
pallax export-config --output ws/config.json \
  --sfm.camera_model SIMPLE_RADIAL \
  --sfm.shared_camera \
  --sift.max_image_size 1600 \
  --sift.max_num_features 8192 \
  --match.mode exhaustive
```

### 第 1 步：特征检测与提取

```bash
pallax extract \
  --images ws/images \
  --workspace ws \
  --config ws/config.json
```

> **室内白墙/浅色墙面场景**：传 `--preset white_wall` 自动启用 2× 上采样、低 DoG 阈值（`0.0022`）及 `16×12` 空间网格配额；极难白墙建议在 `reconstruct` 中直接使用 `--preset romav2_dino`。

### 第 2 步：特征匹配与几何验证

根据拍摄方式选择对应的 `--match.mode`：

```bash
# 场景 A：中小型无序照片（< 约 200 张），穷举全配对
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode exhaustive --match.max_ratio 0.80 --two_view.max_epipolar_error 4.0

# 场景 B：手持/车载视频帧（开启回环检测）
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode sequential --match.sequential_overlap 10 --match.loop_detection 1

# 场景 C：大规模无序图集（GPU 分层词汇树检索）
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode vocab_tree --match.vocab_tree_num_neighbors 30

# 场景 D：带 GPS 的无人机航拍图像
pallax match --images ws/images --workspace ws --config ws/config.json \
  --match.mode spatial --match.spatial_max_num_neighbors 20 --match.spatial_max_distance 100.0
```

### 第 3 步：稀疏重建（SfM）

```bash
# 增量式 SfM（噪声大、弱重叠或混合相机时最稳健）
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper incremental

# 论文级 GLOMAP 全局 SfM（速度最快、抗长回路漂移、支持共线轨迹）
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper global

# 分层 SfM（适合大规模图集，谱切割分治后逐级 Sim(3) 融合与 BA）
pallax sfm --images ws/images --workspace ws --config ws/config.json --mapper hierarchical
```

### 第 4 步：模型检查、重力对齐与独立 BA 精化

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

### 第 5 步：稠密重建与表面网格化

```bash
# 一键执行去畸变 + PatchMatch MVS + 跨视角去重融合 + 网格化（默认即对齐 COLMAP 4.2.1 HIGH：2400px / r=5 / 5 视角融合）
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

# 或从已有 fused.ply 独立调整网格参数
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-poisson.ply \
  --method poisson --resolution 128 --screening-weight 4.0 --trim 10.0

pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-delaunay.ply \
  --method delaunay --sparse ws/dense/sparse
```

---

## 格式转换与下游生态导出

```bash
# 导出为 TXT / BIN / PLY / VisualSFM NVM / Bundler / VRML / CAM
pallax model convert --input ws/sparse/0 --output ws/model.nvm --format NVM

# 过滤外点并重新提取 RGB 颜色
pallax model filter --input ws/sparse/0 --output ws/sparse_clean --min-track-len 3 --max-reproj-error 2.0
pallax model color  --input ws/sparse_clean --images ws/images --output ws/sparse_colored
```

> **语言 / Language**: 简体中文（默认） | [English](en/cli.md) · [文档首页](README.md)

# 命令行接口（CLI）

`pallax` 提供简洁的 **Schema 驱动 JAX-First CLI**（[`pallax/cli/`](../pallax/cli/)），共 15 个子命令，直接由不可变的 [`ConfigBase`](../pallax/config.py) 数据类与 JSON 配置驱动。安装后可通过 `pallax` 或 `python3 -m pallax` 调用。

> **无桌面 GUI 说明**：`pallax` 不包含桌面 GUI。生成的 `database.db`、`sparse/0` 与 `*.ply` 文件可直接用官方 `colmap gui`、CloudCompare、MeshLab 或 Blender 查看。

---

## 全局入口与帮助

```bash
pallax help                # 等价于 -h、--help 或无参数运行（不初始化 JAX/XLA）
pallax version             # 等价于 -v、--version（不初始化 JAX/XLA）
pallax info                # 输出 JAX / Flax / 设备 / Mosaic GPU / CuTe DSL / 可执行缓存 / cuDNN SDPA / Grain / OpenCV 探测 JSON
pallax <command> -h        # 查看指定子命令帮助
pallax --seed 42 <cmd> ... # 指定可选的全局 NumPy 随机种子
```

---

## 配置优先级与覆盖语法

所有流水线和 BA 命令共享同一套配置解析器（[`pallax/cli/config_cli.py`](../pallax/cli/config_cli.py)），按以下优先级从高到低合并：

```text
命令行 --section.field 标志  >  -o/--override KEY=VAL  >  --config config.json  >  --preset <name>  >  内置默认值
```

### 1. 命名预设（`--preset`）

内置 5 套针对典型场景调优的 `PipelineConfig` 预设：
- `white_wall`：白墙增强 SIFT + DINOv3 全局检索
- `aliked_lg`：预训练 `ALIKED-N16ROT` + `LightGlue`
- `sift_lg`：白墙增强 SIFT + `SIFT-LightGlue`
- `splg_dino`：低阈值 `SuperPoint` + `LightGlue` + DINOv3 检索
- `romav2_dino`：`RoMa v2` 稠密匹配 + 零开销 DINOv3 ViT-L 检索（仅 `reconstruct` / `batch` / `serve` / `export-config`）

### 2. JSON 配置文件（`--config` / `export-config`）

```bash
# 导出默认或预设配置为可读 JSON
pallax export-config --preset aliked_lg --output config.json --sift.max_num_features 4096

# 用 JSON 配置运行，并在命令行临时覆盖个别字段
pallax reconstruct --images imgs --workspace ws --config config.json -o mvs.max_image_size=640
```

### 3. 点分覆盖与布尔语法

同时支持 `-o KEY=VAL`、`--section.field VAL`、`--section.field=VAL` 以及布尔裸开关和 `--no-` 否定形式：

```bash
# 三种等价写法
-o sfm.shared_camera=true
--sfm.shared_camera true
--sfm.shared_camera

# 显式关闭布尔项
--no-run_dense
--sfm.shared_camera 0

# 嵌套字段与元组自动解析
-o sfm.global_ba.max_iterations=25
--fusion.bounding_box -10,-10,-5,10,10,5
```

布尔值接受 `1`/`0`、`true`/`false`、`yes`/`no`、`on`/`off`（不区分大小写）。未知配置字段会立刻报错，避免静默拼写错误。

---

## 全部 15 个子命令参考

| 子命令 | 说明 |
| --- | --- |
| `reconstruct` | 端到端三维重建（特征提取 → 匹配验证 → 稀疏 SfM → 可选稠密 MVS 与网格；支持 `--worker SOCK` 零 JAX 客户端） |
| `batch` | 在单次预热 GPU 进程内连续重建多个场景（`--manifest jobs.json` 或 `--scenes-dir DIR --output-dir DIR`） |
| `serve` | 常驻暖 GPU Worker 服务（Unix Socket `--socket PATH` 或 `--stdio` JSONL，支持 `--gpus 0,1` 多卡池与 `--ping` / `--shutdown`） |
| `extract` | 仅执行特征提取并写入工作区 `database.db`（支持 `--worker SOCK`） |
| `match` | 基于工作区 `database.db` 执行特征匹配与双视图几何验证（支持 `--worker SOCK`） |
| `sfm` | 基于工作区 `database.db` 运行稀疏 SfM（`incremental` / `global` / `hierarchical`，支持 `--worker SOCK`） |
| `ba` | 对已有稀疏模型执行独立 GPU 光束法平差（Ceres / CASPAR） |
| `dense` | 基于已有稀疏模型执行去畸变、PatchMatch MVS、立体融合与可选网格化（支持 `--worker SOCK`） |
| `mesh` | 从 PLY 点云独立执行 Screened Poisson 或 Delaunay 表面网格重建 |
| `model` | 稀疏模型工具集（`analyze` / `convert` / `compare` / `merge` / `orient` / `filter` / `color` / `synthetic`） |
| `export-config` | 导出解析后的 `PipelineConfig` JSON（不初始化 JAX/XLA） |
| `export-aot` | 预编译并导出 `.jaxaot` StableHLO 内核缓存包 |
| `info` | 打印 JSON 格式的运行时设备、内核后端与可执行磁盘缓存状态 |
| `version` | 打印 `Pallax` 版本信息 |
| `help` | 显示命令行总帮助 |

---

## 常用子命令参数详解

### `reconstruct`

```bash
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --mapper global \                  # incremental | global | hierarchical
  --mesher both \                    # poisson | delaunay | both | tsdf | none
  --dense \                          # --dense 或 --no-dense
  --preset aliked_lg \               # 可选命名预设
  --masks /path/to/masks \           # 可选前景/特征掩码目录
  --single-camera-per-folder \       # 按子目录共享内参
  --aot-cache ~/.cache/pallax_aot \  # 可选 .jaxaot 缓存目录
  --worker /tmp/pallax.sock \        # 可选：直连常驻 pallax serve（零 JAX 导入，~0.9–1.0s 端到端）
  --save-config ws/config.json \     # 保存最终生效的 JSON 配置
  -o sfm.shared_camera=true
```

> 常用高阶覆盖选项示例：`-o mvs.pyramid_levels=3`（多尺度粗到细 MVS）、`-o sfm.global_ba.linear_solver=sparse_direct`（cuDSS/SciPy 稀疏直接 Schur 求解）、`-o sfm.global_ba.pcg_preconditioner=two_level`（两层 SE(3) 聚类预条件子）、`-o loader.decoder=nvimgcodec`（硬件 GPU JPEG 解码，缺省安全回退 OpenCV）。

### 多场景批处理与常驻 Worker：`batch` / `serve`

```bash
# 1. 在单个暖 GPU 进程内连续处理多场景目录或 JSON 清单（第 2 个场景起 ~0.85s/场景）
pallax batch \
  --scenes-dir /data/scenes \
  --output-dir /data/outputs \
  --mapper global --mesher poisson --dense \
  --continue-on-error --report /data/outputs/batch_report.json

# 或使用 JSON manifest（支持按场景自定义 mapper / mesher / preset / overrides）
pallax batch --manifest jobs.json --report batch_report.json

# 2. 启动常驻暖 GPU Worker（支持 --gpus 0,1 多卡并行池、--warmup-images 预热，或 --stdio JSONL 模式）
pallax serve \
  --socket /tmp/pallax.sock \
  --gpus 0,1 \
  --warmup-images /data/sample_scene/images \
  --mapper global --mesher both --dense &

# 3. 独立 Shell 通过 --worker 零 JAX 导入直连常驻 Worker（多卡池自动并发分发请求与 batch 分片）
pallax serve --socket /tmp/pallax.sock --ping
pallax reconstruct --worker /tmp/pallax.sock --images /data/scene1/images --workspace /data/ws1
pallax serve --socket /tmp/pallax.sock --shutdown
```

### 分阶段运行：`extract` / `match` / `sfm` / `dense`

```bash
pallax extract --images imgs --workspace ws --masks masks --single-camera-per-folder --sift.max_num_features 8192
pallax match   --images imgs --workspace ws --match.mode vocab_tree --match.guided_matching 1
pallax sfm     --images imgs --workspace ws --mapper global
pallax dense   --images imgs --workspace ws --mesher tsdf --masks masks --mvs.max_image_size 2400
```

### `ba`（独立光束法平差）

直接读取 `BAConfig` JSON 或点分覆盖参数：

```bash
pallax ba \
  --input ws/sparse/0 \
  --output ws/sparse_ba \
  --backend caspar \
  --max_iterations 50 \
  --refine_principal_point 0
# 添加 --text 可输出 COLMAP TXT 格式（默认 BIN）
```

### `mesh`（独立表面网格重建）

```bash
# Screened Poisson（需要输入 PLY 含法线 nx, ny, nz）
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-poisson.ply \
  --method poisson --resolution 128 --screening-weight 4.0 --trim 5.0

# 可见性引导 Delaunay（传入 --sparse 读取相机光心）
pallax mesh --input ws/dense/fused.ply --output ws/dense/meshed-delaunay.ply \
  --method delaunay --sparse ws/dense/sparse
```

### `model`（8 项稀疏模型工具）

```bash
# 1. 模型统计分析（输出 JSON）
pallax model analyze --input ws/sparse/0

# 2. 格式转换（BIN / TXT / PLY / NVM / BUNDLER / VRML / CAM）
pallax model convert --input ws/sparse/0 --output ws/sparse_txt --format TXT

# 3. Sim(3) 误差对比（输出 ATE 与旋转误差 JSON）
pallax model compare --input ws/sparse/0 --ref ref_sparse/0

# 4. Sim(3) RANSAC 合并两个有重叠的子模型
pallax model merge --input ws/sparse/0 --ref ws/sparse/1 --output ws/sparse_merged

# 5. 重力轴与水平主轴对齐
pallax model orient --input ws/sparse/0 --output ws/sparse_aligned

# 6. 按轨迹长度、重投影误差与三角化角过滤三维点
pallax model filter --input ws/sparse/0 --output ws/sparse_clean \
  --min-track-len 3 --max-reproj-error 2.0 --min-tri-angle 2.0

# 7. 从原图重新提取三维点平均 RGB 颜色
pallax model color --input ws/sparse/0 --images imgs --output ws/sparse_colored

# 8. 生成带真值的合成测试数据集
pallax model synthetic --output /tmp/synth_scene \
  --num-images 10 --num-points 250 --width 640 --height 480 \
  --camera-model SIMPLE_RADIAL --seed 42
```

### `export-aot`

```bash
pallax export-aot --output ~/.cache/pallax_aot \
  --height 900 --width 1200 --desc-bucket 4096 --pair-bucket 64 --pts-bucket 2048
```

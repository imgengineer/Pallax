<div align="center">

# Pallax

**基于 JAX、Flax NNX 与双 GPU 核后端（Pallas Mosaic GPU / NVIDIA CuTe DSL）的高性能三维重建引擎（特征提取与神经匹配、增量/全局/分层 SfM、光束法平差、PatchMatch MVS 与表面网格重建）。**

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="JAX" src="https://img.shields.io/badge/JAX-0.11%2B-334155?style=flat-square&labelColor=0F172A">
  <img alt="Flax NNX" src="https://img.shields.io/badge/Flax-NNX-2E5A84?style=flat-square&labelColor=0F172A">
  <img alt="Pallas Mosaic GPU" src="https://img.shields.io/badge/Pallas-Mosaic%20GPU-334155?style=flat-square&labelColor=0F172A">
  <img alt="NVIDIA CuTe DSL" src="https://img.shields.io/badge/NVIDIA-CuTe%20DSL-2E5A84?style=flat-square&labelColor=0F172A">
  <a href="https://github.com/imgengineer/Pallax/actions/workflows/tests.yml"><img alt="CI" src="https://github.com/imgengineer/Pallax/actions/workflows/tests.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=0F172A"></a>
</p>

**简体中文** | [English](README_EN.md) | [完整文档](docs/README.md) | [安装指南](docs/install.md) | [使用教程](docs/tutorial.md) | [CLI 参考](docs/cli.md) | [Python API](docs/python_api.md) | [更新日志](CHANGELOG.md)

</div>

---

**Pallax**（包名 `pallax`）是一个纯 **JAX / Flax NNX + NVIDIA CUDA** 的端到端三维重建库，零 PyTorch/ONNX Runtime 依赖，全面覆盖从图像特征提取到稀疏重建（SfM）、稠密多视角立体（PatchMatch MVS）与表面网格化的完整流程，同时保持与 **COLMAP 4.2.1** SQLite `database.db` 及稀疏二进制/文本模型的 100% 互通。

- **纯函数式 JAX-First API 与不可变配置**：提供零 SQLite/INI 依赖的内存级函数式接口（[`pallax.api`](pallax/api.py)）、注册 JAX PyTree 状态结构（[`pallax.types`](pallax/types.py)）以及冻结可哈希的 `ConfigBase` 数据类（[`pallax.config`](pallax/config.py)）。
- **经典 + 神经视觉前端（Flax NNX）**：GPU SIFT / RootSIFT / DSP-SIFT / 白墙增强预设，以及零 PyTorch 依赖的预训练 **ALIKED**、**SuperPoint**、**LightGlue**、**DINOv2 / DINOv3** 与稠密 **RoMa v2**。
- **完整几何与多路线 SfM**：覆盖 COLMAP 全部 **12 种相机模型（ID 0–11）**、精确 GPU 5 点 Nistér `E` / 7 点 `F` / 4 点 `H` / 3 点 Lambda-Twist `P3P`、多相机 Kruppa 自标定与平面焦距传播、**增量式 SfM**、**论文级 GLOMAP 全局 SfM**（Pan et al., ECCV 2024）、**谱切割分层 SfM**、多目 **Rig** 约束与 **Ceres / CASPAR** GPU 稀疏 Schur / 无矩阵 JVP-VJP 光束法平差。
- **高性能稠密重建与网格化**：全 12 模型 GPU 去畸变与极线校正、FP16 纹理多尺度 PatchMatch MVS、跨视角去重立体融合（支持 `DiskLRUArrayCache` 流式缓存、前景掩码与 3D 包围盒）、**JAX 3D cuFFT Screened Poisson** 与 **Delaunay** 表面网格重建。
- **双自定义 GPU 核后端（Pallas Mosaic GPU + NVIDIA CuTe DSL）与多卡扩展**：内置 `plgpu.kernel`（`sm_75`–`sm_120`）与基于 `cutlass.cute` / `cutlass.jax.cutlass_call` 的 **NVIDIA CuTe DSL**（`sm_80+`）全 18 算子后端（通过 `PALLAX_KERNEL_BACKEND=cute` 或 `with pallax.kernel_backend("cute"):` 零改动切换），并支持 `jax.export` `.jaxaot` AOT 预编译缓存与 `jax.sharding` 多 GPU SPMD 自动分片。

---

## 快速安装

需要 **Python >= 3.12**。

```bash
git clone https://github.com/imgengineer/Pallax.git
cd Pallax

# NVIDIA CUDA 13（推荐）
pip install -e ".[cuda13]"

# NVIDIA CUDA 13 + 可选 NVIDIA CuTe DSL 核后端（Ampere sm_80+）
pip install -e ".[cuda13,cute-cu13]"

# NVIDIA CUDA 12（可加 cute-cu12 启用 CuTe DSL）
pip install -e ".[cuda12]"

# 仅 CPU（开发、单测与稀疏模型处理）
pip install -e ".[dev]"
```

详细依赖、环境变量（`PALLAX_KERNEL_BACKEND`、`PALLAX_XLA_CACHE_DIR`、`PALLAX_AOT_CACHE_DIR`、`PALLAX_CACHE_DIR`、`HF_TOKEN`）与 `uv` 用法见 [安装指南](docs/install.md)。

---

## 快速上手

### 1. Schema 驱动命令行（CLI）

```bash
# 查看帮助、版本与运行时硬件信息
pallax help
pallax version
pallax info

# 一键端到端重建（Global SfM + 稠密 MVS + Poisson & Delaunay 网格）
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --mapper global \
  --mesher both \
  --dense \
  --sfm.camera_model SIMPLE_RADIAL \
  --sfm.shared_camera \
  -o sift.max_num_features=8192

# 针对弱纹理/室内白墙直接使用神经前端预设
pallax reconstruct \
  --images /path/to/images \
  --workspace /path/to/workspace \
  --preset romav2_dino \
  --mapper global \
  --dense

# 导出可复现 JSON 配置文件，并按阶段分步执行
pallax export-config --preset aliked_lg --output config.json
pallax extract --images /path/to/images --workspace ws --config config.json
pallax match   --images /path/to/images --workspace ws --config config.json
pallax sfm     --images /path/to/images --workspace ws --config config.json --mapper global
pallax dense   --images /path/to/images --workspace ws --config config.json --mesher poisson

# 多场景批处理 & 常驻暖 GPU Worker（零 JAX 导入客户端，A100 独立命令 ~0.93–1.01 s/场景）
pallax batch --scenes-dir /data/scenes --output-dir /data/outputs --mapper global --dense
pallax serve --socket /tmp/pallax.sock --warmup-images /data/sample/images --mapper global --dense &
pallax reconstruct --worker /tmp/pallax.sock --images /data/scene1/images --workspace /data/ws1
```

全部 15 个 CLI 子命令：`reconstruct`、`batch`、`serve`、`extract`、`match`、`sfm`、`ba`、`dense`、`mesh`、`model`（`analyze` / `convert` / `compare` / `merge` / `orient` / `filter` / `color` / `synthetic`）、`export-config`、`export-aot`、`info`、`version`、`help`（完整说明见 [CLI 参考](docs/cli.md)）。

### 2. 纯内存函数式 Python API

```python
import pallax
from pallax import PipelineConfig

# 无需落盘 SQLite，直接在内存中完成稀疏 + 稠密 + 网格重建
cfg = PipelineConfig.from_preset("aliked_lg")
cfg = cfg.replace(
    sfm=cfg.sfm.replace(camera_model="SIMPLE_RADIAL", shared_camera=True),
    mvs=cfg.mvs.replace(max_image_size=640),
)

out = pallax.reconstruct(
    images,               # Sequence[np.ndarray | jax.Array] (H, W, 3) uint8
    config=cfg,
    mapper="global",      # "incremental" | "global" | "hierarchical"
    run_dense=True,
    run_mesh=True,
    mesh_method="poisson",
)
print(out.reconstruction.summary())
```

如需读写 COLMAP `database.db` 与标准工作区目录，可调用 `pallax.run_colmap_pipeline(...)`、常驻复用 `pallax.PallaxWorker` / `pallax.reconstruct_batch(...)`，或按阶段组合 `extract_features` → `match_features` → `verify_two_view` → `reconstruct_sparse` → `bundle_adjust` → `reconstruct_dense` → `reconstruct_mesh`（详见 [Python API 文档](docs/python_api.md)）。

---

## 核心模块与功能矩阵

| 子系统 | 模块路径 | 核心实现 |
| --- | --- | --- |
| **函数式 API、配置与 PyTrees** | [`pallax/api.py`](pallax/api.py), [`pallax/config.py`](pallax/config.py), [`pallax/types.py`](pallax/types.py) | 零 SQLite 端到端函数式接口、不可变 JSON `ConfigBase`（含 5 套命名预设）、注册 JAX PyTree 状态（`FeatureSet`、`MatchSet`、`PoseState`、`SceneState`、`Sim3Transform`） |
| **全部 12 种相机模型（ID 0–11）** | [`pallax/geometry/camera.py`](pallax/geometry/camera.py), [`pallax/geometry/se3.py`](pallax/geometry/se3.py) | `SIMPLE_PINHOLE` 至 `RAD_TAN_THIN_PRISM_FISHEYE`（16 参数）；统一 17 槽无分支投影 + `jax.jacfwd` 2×2 Newton-Raphson 去畸变；Taylor 安全 `SO(3)`/`SE(3)` 与 Shepperd 四元数 |
| **双视图几何、自标定与 PnP** | [`pallax/geometry/two_view/`](pallax/geometry/two_view/), [`pallax/geometry/pnp.py`](pallax/geometry/pnp.py), [`pallax/geometry/triangulation.py`](pallax/geometry/triangulation.py) | 精确 GPU 5 点 Nistér `E`、7 点 `F`、8 点 `E`、4 点 `H`、3 点 Lambda-Twist `P3P`；LO-RANSAC + 5-DoF Sampson LM；多相机 Kruppa 自标定与平面焦距传播；批量 GPU 相对位姿恢复 |
| **SIFT、匹配与词汇树** | [`pallax/features/sift.py`](pallax/features/sift.py), [`pallax/features/matching.py`](pallax/features/matching.py) | 纯 GPU Lowe SIFT / RootSIFT / DSP-SIFT / 空间网格白墙预设；cuBLAS SGEMM 穷举、序列（含回环检测）、2 层分层 GPU 词汇树（`.npz` / `CVT1` / FAISS `IxFI`/`IxF2`）、空间与传递匹配及引导匹配 |
| **Flax NNX 神经视觉模型** | [`pallax/nn/`](pallax/nn/) | 零 PyTorch 依赖的预训练 `ALIKED`、`SuperPoint`、`LightGlue`（2D-RoPE + Log-Sinkhorn OT）、`DINOv2`/`DINOv3`（12 预设、4 模式）及稠密 `RoMa v2` |
| **增量、全局与分层 SfM / Rig** | [`pallax/solvers/sfm/`](pallax/solvers/sfm/), [`pallax/solvers/global_sfm/`](pallax/solvers/global_sfm/), [`pallax/solvers/hierarchical.py`](pallax/solvers/hierarchical.py), [`pallax/solvers/rig.py`](pallax/solvers/rig.py) | 多模型增量式 SfM、GPS/ENU 度量位姿先验、谱归一化切割分层 SfM、论文级 **GLOMAP 全局 SfM**（MST + 平滑 L1 / Geman–McClure 旋转平均 + 联合相机/三维点定位 + 零重叠多目 Rig 融合） |
| **光束法平差（Ceres & CASPAR）** | [`pallax/solvers/bundle_adjustment/`](pallax/solvers/bundle_adjustment/) | 全 12 相机模型稀疏块 Schur-Complement LM（Cholesky / Block-Jacobi PCG / 无矩阵 `jax.jvp`/`jax.vjp` Schur-PCG）、COLMAP 4.2 `caspar` GPU PCG 后端、GPS 位姿先验 BA 与多目 Rig BA |
| **去畸变、PatchMatch MVS 与网格** | [`pallax/geometry/undistort.py`](pallax/geometry/undistort.py), [`pallax/dense/mvs/`](pallax/dense/mvs/), [`pallax/dense/fusion.py`](pallax/dense/fusion.py), [`pallax/dense/meshing.py`](pallax/dense/meshing.py) | 全 12 模型 GPU 去畸变与极线校正；FP16 纹理粗到细 PatchMatch MVS；跨视角去重融合（`DiskLRUArrayCache`、前景掩码、3D 包围盒）；JAX 3D cuFFT Screened Poisson 与 3D Delaunay 网格 |
| **双 GPU 核后端、可执行缓存与常驻 Worker** | [`pallax/kernels/`](pallax/kernels/), [`pallax/worker.py`](pallax/worker.py) | `plgpu.kernel`（`sm_75`–`sm_120`）与 **NVIDIA CuTe DSL**（`sm_80+`）全 18 算子双后端；零追踪持久化可执行缓存（`exec_v1`）+ CuTe ELF 缓存（`cute_elf_v1`）、`PallaxWorker` / `PallaxServer` 常驻服务、4× 分桶与多卡 SPMD |
| **COLMAP 4.2.1 互通与数据加载** | [`pallax/io/`](pallax/io/), [`pallax/data/`](pallax/data/) | 11 表 SQLite `database.db`、BIN/TXT 稀疏模型、`PLY`/`NVM`/`BUNDLER`/`VRML`/`CAM` 导出、合成数据集生成、EXIF/GPS 解析与 Google Grain + OpenCV 预取解码 |

---

## NVIDIA A100 80GB 实测基准

以下端到端吞吐结果均在同一张空闲 **NVIDIA A100 80GB PCIe（`sm_80`，CUDA 13.5，`jax[cuda13]==0.12.2`，`nvidia-cutlass-dsl==4.9.1`）** 上通过隔离进程实测，对比对象为官方 **COLMAP 4.2.1 CUDA（`pycolmap-cuda12==4.2.1`，SIFT / 匹配 / PatchMatch MVS 全 CUDA 加速）**（复现脚本见 [`benchmarks/`](benchmarks/README.md)，全运行模式启动/预热对比与 18 核微基准见 [性能与基准测试](docs/performance.md)）。

### 1. 分阶段端到端吞吐对比（Sceaux Castle，A100 80GB，[`benchmarks/benchmark_vs_colmap.py`](benchmarks/benchmark_vs_colmap.py)）

| 流水线阶段 | Pallax 新进程热盘（Mosaic Inc / Glob） | Pallax 稳态 Mosaic（Inc / Glob+Both） | Pallax 稳态 CuTe（Inc / Glob+Both） | 官方 COLMAP 4.2.1 CUDA（A100，3 次中位） | A100 稳态相对官方加速 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **特征提取（SIFT）** | 0.857 s / 0.964 s | 0.112 s / 0.110 s *(最快 `0.095 s`)* | 0.109 s / **0.106 s** *(最快 `0.099 s`)* | 1.068 s *(CUDA)* | **快 10.1×** |
| **匹配 + 几何验证（融合 Gather/Merge + Zero-HBM TC）** | 0.196 s / 0.196 s | 0.072 s / 0.073 s *(最快 `0.065 s`)* | 0.072 s / **0.068 s** *(最快 `0.066 s`)* | 0.155 s *(CUDA)* | **快 2.28×** |
| **增量式 SfM（含 BA + 单 CTA LDL^T）** | 0.411 s / — | 0.338 s *(最快 `0.321 s`)* / — | **0.326 s** *(最快 `0.325 s`)* / — | 4.533 s *(Ceres C++)* | **快 13.9×** |
| **全局式 SfM（GLOMAP + 单 CTA LDL^T）** | — / 0.329 s | — / 0.229 s *(最快 `0.226 s`)* | — / **0.228 s** *(最快 `0.226 s`)* | 3.500 s *(GLOMAP C++)* | **快 15.4×** |
| **图像去畸变（解码复用 + 异步导出）** | 0.043 s / 0.050 s | 0.034 s / **0.033 s** | 0.034 s / **0.033 s** | 0.770 s | **快 23.3×** |
| **PatchMatch MVS（8×16 2D CTA 64b Quad）** | 0.234 s / 0.191 s | **0.148 s** / 0.149 s *(最快 `0.141 s`)* | 0.154 s / **0.148 s** *(最快 `0.144 s`)* | 11.769 s *(CUDA)* | **快 79.5×** |
| **立体融合（零拷贝 GPU 驻留）** | 0.056 s / 0.058 s | **0.025 s** / 0.026 s | **0.025 s** / **0.025 s** | 0.490 s | **快 19.6×** |
| **表面网格化（Poisson 3D cuFFT / GPU TSDF）** | 0.056 s / 0.074 s (+`0.126 s` Del) | 0.032 s / 0.035 s (+`0.154 s` Del) | **0.030 s** / 0.034 s (+`0.152 s` Del) | 6.871 s *(`num_threads=8` 最优)*† | **快 229×** *(TSDF `0.028 s` 快 `245×`)* |
| **端到端总耗时（Inc + 稠密 + Poisson）** | **2.14 s** CLI `run` *(壁钟 `3.25 s`)* | **0.797 s** *(最快 `0.783 s`)* | **0.828 s** *(最快 **`0.772 s`**)* | **25.66 s** *(不含网格 `18.79 s`)*† | **快 32.2×** *(热盘 `12.0×` / 壁钟 `7.89×`)* |
| **端到端总耗时（Global + 稠密 + 双网格）** | **2.38 s** CLI `run` *(壁钟 `3.52 s`)* | **0.834 s** *(最快 **`0.804 s`**)* | **0.837 s** *(最快 `0.810 s`)* | **24.62 s** *(仅 Poisson，不含 Del)*† | **快 29.5×** *(热盘 `10.4×` / 壁钟 `7.00×`)* |
| **端到端总耗时（Global + 稠密 + GPU TSDF）** | **2.72 s** *(进程内热盘，30/30 命中)* | **0.734 s** *(最快 **`0.661 s`**)* | **0.740 s** *(最快 `0.688 s`)* | **24.62 s** *(Poisson 网格)*† | **快 33.5×** *(最快 `37.2×`)* |

> **† 公平性与启动开销说明**：在 64 核服务器上，官方 COLMAP 默认 `PoissonMeshingOptions(num_threads=-1)` 会因 OpenMP 线程竞争退化至 `51.16 s`（端到端 `70.17 s` Inc / `69.12 s` Global）；上表采用扫描后官方最优的 `num_threads=8`（`6.871 s`）作为公平基线。即使**计入完整启动/预热耗时**：新进程热盘完整 Shell 壁钟仅 **`3.25–4.03 s`**（快 **6.1×–7.89×**，`PLXEXEC2` 清单预取 31–32/32 命中）；5 场景 `pallax batch` 总耗时 **`9.43–9.54 s`**（均摊 **`1.89 s/场景`**，快 **13.5×**）；常驻 `pallax serve`（支持 `--gpus 0,1` 多卡池）+ `--worker` 独立 CLI 壁钟仅 **`0.93–1.01 s`**（快 **25×–26×**）。

### 2. 多数据集定量精度对比（[`benchmarks/benchmark_accuracy_multi_dataset.py`](benchmarks/benchmark_accuracy_multi_dataset.py)）

| 数据集 | 方案 | 注册数 | 三维点数 | 观测重投影误差 | GT ATE RMSE（中位数）/ 相对 COLMAP | GT 旋转误差中位数（最大）/ 相对 COLMAP | 备注 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Sceaux Castle** *(11 图，A100 稠密)* | `Pallax` Inc / Glob | **11/11** / **11/11** | **5,545** / **5,350** | **0.552** / **0.547 px** | `0.17%R` / `0.18%R` vs COLMAP | `0.131°` (`0.29°`) / `0.124°` (`0.28°`) | 稠密 MVS：**53,885–56,345 vs 50,350**（`1.07–1.12×`），**F1@2% = 95.6%–95.7%**（Mosaic & CuTe 完全一致） |
| | 官方 COLMAP Inc / Glob | 11/11 / 11/11 | 4,037 / 3,955 | 0.741 / 0.764 px | — | — | |
| **ETH3D `pipes`** *(14 图，激光 GT)* | `Pallax` Inc / Glob | **14/14** / **14/14** | 3,358 / 3,191 | **0.745** / **0.754 px** | **7.41 mm** (5.47) / **7.52 mm** (5.40) | **0.284°** (0.36°) / **0.287°** (0.37°) | 全部 14 视角注册（官方 Inc：11/14）；Glob 优于官方 Glob（`7.94 mm`）；稠密 **F1@5cm = 78.0%** |
| | 官方 COLMAP Inc / Glob | 11/14 / 14/14 | 1,106 / 1,144 | 0.790 / 0.848 px | 6.10 mm (3.79) / 7.94 mm (6.34) | 0.196° (0.23°) / 0.301° (0.36°) | |
| **ETH3D `terrace`** *(23 图，4 分辨率，激光 GT)* | `Pallax` Inc / Glob | **23/23** / **23/23** | 11,095 / 10,859 | **0.832** / **0.851 px** | **13.45 mm** (7.22) / **11.70 mm** (8.48) | **0.294°** (0.38°) / **0.316°** (0.44°) | 多相机 Kruppa 自标定优于官方 Inc 与 Glob；稠密 **F1@2% = 74.3%** |
| | 官方 COLMAP Inc / Glob | 23/23 / 23/23 | 6,273 / 5,655 | 0.916 / 1.117 px | 13.08 mm (11.62) / 18.64 mm (14.15) | 0.325° (0.54°) / 0.308° (0.58°) | |
| **ETH3D `office`** *(26 图，室内白墙，激光 GT)* | `Pallax` Inc / Glob | **22/26** / **26/26** | 2,757 / 3,465 | **0.961** / **0.911 px** | **8.71 mm** (6.15) / **11.01 mm** (8.02) | **0.416°** (0.48°) / **0.536°** (0.74°) | 室内白墙 Inc 与 Glob 均优于官方（Glob ATE 比官方 `437.6 mm` 低 **40×**） |
| | 官方 COLMAP Inc / Glob | 21/26 / 26/26 | 1,290 / 1,581 | 1.120 / 1.092 px | 11.34 mm (6.19) / 437.58 mm (220.5) | 0.523° (0.75°) / 6.966° (82.5°) | |
| **ETH3D `courtyard`** *(38 图，平面广场，激光 GT)* | `Pallax` Inc / Glob | **38/38** / **38/38** | 18,509 / 16,008 | **0.654** / **0.635 px** | **58.28 mm** (34.8) / **239.68 mm** (169.5) | **0.165°** (0.73°) / **0.227°** (2.19°) | 平面焦距传播完成 **38/38** 自标定，精度高出官方 **20×–83×** |
| | 官方 COLMAP Inc / Glob | 30/38 / 38/38 | 6,742 / 8,425 | 0.834 / 1.475 px | 4,838.85 mm / 4,686.78 mm | 33.815° / 174.523° | |
| **South-Building** *(128 图，8,124 图像对)* | `Pallax` Inc / Glob | **128/128** / **128/128** | 47,773 / 46,024 | **0.554** / **0.539 px** | `0.210%R` / **`0.072%R`** vs COLMAP Inc | `0.177°` / **`0.051°`** vs COLMAP Inc | 对比官方 GLOMAP 稳定收敛无发散，重投影误差低 **33%** |
| | 官方 COLMAP Inc / Glob | 128/128 / 128/128 | 39,039 / 37,833 | 0.805 / 0.821 px | — / `89.6%R`（发散） | — / `56.6°`（发散） | |

> *注：表 2 中 ETH3D FARO 激光扫描真值与 South-Building 精度审计基于 COLMAP 4.2.1 同配置对比（精度与 GPU 型号无关，此前于 Tesla T4 上验证）。*

### 稠密 PatchMatch MVS 深度预览

| 实拍 Sceaux Castle (`100_7105`) | 合成真值场景 (`frame_0005`) |
| :---: | :---: |
| ![Sceaux Castle Depth](assets/sceaux_castle_depth.png) | ![Synthetic Scene Depth](assets/synthetic_e2e_depth.png) |

---

## 文档导航

- [完整中文文档首页](docs/README.md) · [English Documentation](docs/en/index.md)
- 入门与实战：[安装指南](docs/install.md) · [使用教程](docs/tutorial.md) · [核心概念](docs/concepts.md) · [特征与匹配](docs/features.md)
- 接口与格式：[CLI 参考](docs/cli.md) · [Python API](docs/python_api.md) · [相机模型](docs/cameras.md) · [多目 Rig](docs/rigs.md) · [数据库格式](docs/database.md) · [输出格式](docs/format.md)
- 性能与参考：[性能与基准](docs/performance.md) · [常见问题](docs/faq.md) · [参考文献](docs/bibliography.md)

---

## 致谢与引用

若在研究或工程中使用了 Pallax，请引用本仓库以及相关的 COLMAP / GLOMAP 原始论文（完整列表见 [`CITATION.cff`](CITATION.cff) 与 [参考文献](docs/bibliography.md)）：

```bibtex
@software{pallax2026,
  author  = {{Pallax contributors}},
  title   = {Pallax: Flax NNX \& JAX-CUDA 3D Reconstruction Engine},
  year    = {2026},
  url     = {https://github.com/imgengineer/Pallax},
  license = {Apache-2.0},
}
```

## 开源许可

本项目基于 [Apache License 2.0](LICENSE) 开源。欢迎提交 Issue 与 Pull Request，贡献流程请参阅 [CONTRIBUTING.md](CONTRIBUTING.md)。

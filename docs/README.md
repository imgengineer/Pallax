> **语言 / Language**: 简体中文（默认） | [English](en/index.md) · [文档首页](README.md)

# Pallax 完整文档

**Pallax**（包名 `pallax`）是基于 **JAX、Flax NNX 与 NVIDIA CUDA** 原生实现的高性能三维重建引擎——提供零 SQLite/INI 依赖的纯函数式内存 API、Schema 驱动 CLI、**Pallas Mosaic GPU / NVIDIA CuTe DSL** 自定义 CUDA 核函数、融合注意力（SDPA）、论文级 **GLOMAP Global SfM** 与零 PyTorch/ONNX 依赖的深度学习特征前端（**DINOv2/DINOv3**、**SuperPoint + LightGlue**、**ALIKED + LightGlue**、**SIFT + LightGlue** 与 **RoMa v2**），并保持与官方 **COLMAP 4.2.1** SQLite `database.db` 和二进制/文本稀疏模型的 100% 互通。

> **无桌面 GUI 说明**：`pallax` 专注 GPU 批处理、函数式科研与命令行自动化，不包含桌面端 GUI。所有产物（`database.db`、`sparse/0/{cameras,images,points3D}.{bin,txt}`、`fused.ply`、`meshed-*.ply`）均可直接用官方 **COLMAP GUI**、**CloudCompare**、**MeshLab** 或 **Blender** 打开查看。

---

## 核心能力一览

| 子系统 | 核心特性 | 文档链接 |
| --- | --- | --- |
| **运动恢复结构（SfM）** | 多模型增量式 SfM、GPS/ENU 度量位姿先验、谱切割分层 SfM、论文级 GLOMAP 全局 SfM、Ceres 稀疏 Schur / 无矩阵 JVP-VJP 与 CASPAR GPU PCG 光束法平差 | [使用教程](tutorial.md) · [核心概念](concepts.md) |
| **特征提取与神经匹配（Flax NNX）** | GPU SIFT / RootSIFT / DSP-SIFT / 白墙增强 SIFT、预训练 `ALIKED`（`n16rot`/`n32`）、`SuperPoint`、`LightGlue`、`DINOv2`/`DINOv3`（12 预设、4 模式）及 `RoMa v2`（`DINOv3 ViT-L` + `ConvRefiners`） | [特征提取与匹配](features.md) |
| **稠密重建（MVS）与网格化** | 12 模型 GPU 去畸变与极线校正、FP16 纹理多尺度 PatchMatch MVS、跨视角去重立体融合（`DiskLRUArrayCache`、前景掩码、3D 包围盒）、3D cuFFT Screened Poisson 与 Delaunay 网格 | [使用教程](tutorial.md) · [性能与基准](performance.md) |
| **相机模型与多目 Rig** | 官方全部 12 种相机模型（ID `0`–`11`，含 `RAD_TAN_THIN_PRISM_FISHEYE`）、统一 17 槽无分支 JAX 投影、多目 Rig 外参配置与联合 BA、GLOMAP 原生零重叠多目联合建模 | [相机模型](cameras.md) · [多目 Rig 支持](rigs.md) |
| **COLMAP 4.2.1 互通与 CLI** | 11 表 SQLite `database.db`、BIN/TXT 稀疏模型、历史格式导出（`NVM`、`BUNDLER`、`VRML`、`CAM`）、Schema 驱动 13 子命令 CLI（支持 JSON 配置、命名预设与点分路径覆盖） | [数据库格式](database.md) · [输出格式](format.md) · [CLI 参考](cli.md) |
| **Python API 与 JAX 加速** | 纯内存函数式 API（`pallax.api`）、冻结 `ConfigBase`、`PipelineConfig.from_preset`、注册 JAX PyTrees、Pallas Mosaic GPU（`sm_75`–`sm_120`）与 NVIDIA CuTe DSL（`sm_80+`）核、`jax.export` AOT 缓存与多卡 `jax.sharding` SPMD | [Python API](python_api.md) · [性能与基准](performance.md) |

---

## 3 步快速上手

1. **安装** `pallax`（Python >= 3.12，支持 CUDA 13 / CUDA 12 / CPU，见 [安装指南](install.md)）。
2. **查看 CLI 帮助与运行环境**（`help` / `version` 毫秒级响应，不触发 JAX/XLA 初始化）：
   ```bash
   pallax help
   pallax version
   pallax info
   ```
3. **一键完成稀疏 + 稠密 + 网格重建**：
   ```bash
   pallax reconstruct \
     --images /path/to/images \
     --workspace /path/to/workspace \
     --mapper global \
     --mesher both \
     --dense \
     --sfm.camera_model SIMPLE_RADIAL \
     --sfm.shared_camera
   ```
   如需分步执行、导出 JSON 配置或使用内存级纯 Python API，请继续阅读 [使用教程](tutorial.md) 与 [Python API](python_api.md)。

---

## 文档目录

### 入门与实战指南
- [安装指南](install.md) — 环境要求、`pip`/`uv` 安装、`HF_TOKEN` 配置、XLA 与 AOT 缓存
- [使用教程](tutorial.md) — 一键重建、分阶段 CLI 工作流、增量/全局/分层 SfM、MVS 稠密重建、网格化与 JSON 配置
- [核心概念](concepts.md) — 传感器与图像、关键点/轨迹、多目 Rig/Frame、位姿先验及 COLMAP 坐标系约定
- [特征提取与匹配](features.md) — SIFT、DSP-SIFT、白墙预设、ALIKED、SuperPoint、LightGlue、DINOv2/v3、RoMa v2 选型指南

### 数据格式、几何与接口参考
- [数据库格式](database.md) — COLMAP 4.2.1 全部 11 张表、`pair_id` 编码、描述子存储、旧库自动迁移与互通场景
- [相机模型](cameras.md) — 全部 12 种相机模型（ID `0`–`11`）、参数顺序、去畸变与 OpenCV/Kalibr 标定参数转换
- [多目 Rig 支持](rigs.md) — `rig_config.json` 格式、多目数据库配置、未知外参估计、零重叠多目与 360° 拍摄建议
- [输出格式](format.md) — 稀疏 BIN/TXT 文件、稠密工作区结构、模型转换导出及外部导入格式
- [命令行接口（CLI）](cli.md) — 全部 13 个子命令、JSON 配置、命名预设与点分参数覆盖语法
- [Python API](python_api.md) — `pallax.api` 纯函数式接口、冻结配置类、Flax NNX 模块、PyTree 状态与 `ColmapDatabase`

### 调优、排错与参考文献
- [性能与基准测试](performance.md) — Mosaic GPU / CuTe DSL、融合注意力、批处理、AOT/XLA 缓存、多卡与 A100 80GB 实测对比
- [常见问题（FAQ）](faq.md) — 白墙弱纹理、GPS 地理配准、内参固定、显存控制、稠密点云去重与 `HF_TOKEN` 排错
- [参考文献](bibliography.md) — COLMAP、GLOMAP 及各特征/匹配/网格算法 BibTeX 引用

---

## 引用说明

若在研究或项目中使用 `pallax`，请引用本仓库以及原始 COLMAP / GLOMAP 论文（完整列表见 [参考文献](bibliography.md)）：

```bibtex
@software{pallax2026,
  author  = {{Pallax contributors}},
  title   = {Pallax: Flax NNX \& JAX-CUDA 3D Reconstruction Engine},
  year    = {2026},
  url     = {https://github.com/imgengineer/Pallax},
  license = {Apache-2.0},
}
```

> **语言 / Language**: 简体中文（默认） | [English](en/performance.md) · [文档首页](README.md)

# 性能与基准测试

`pallax` 充分利用 JAX、Flax NNX 与 NVIDIA CUDA 原生特性——在同一张 Tesla T4 GPU 上，经典端到端流程的每一个阶段均快于官方 COLMAP 4.2.1 CUDA。

---

## 核心 JAX-CUDA 加速架构

| 优化技术 | 对应模块 | 收益说明 |
| --- | --- | --- |
| **Pallas Mosaic GPU 自定义核函数**（`plgpu.kernel`） | [`pallax/kernels/mosaic/`](../pallax/kernels/mosaic/) | 替代 Triton 的现代化 CUDA 核（兼容 `sm_75`–`sm_120`）：2D 可分离高斯模糊、4 行寄存器分块 3D DoG 极值、Sampson/H/PnP MSAC 评分、Split-Row Top-2 匹配核、CASPAR Schur 核，以及 **Lane 语义 + 内联 PTX 单核融合 PatchMatch MVS**（`mosaic_mvs_eval_cost_pair`） |
| **编译期与运行时调优**（`pallax_jit`） | [`compilation.py`](../pallax/kernels/compilation.py)、[`runtime.py`](../pallax/kernels/runtime.py) | 在非 cuBLAS GPU 热路径禁用 XLA 自动调优（`xla_gpu_autotune_level=0`）并自动暂停冷追踪 GC（`paused_gc`），支持嵌套 `jit`/`vmap`/`grad` 自动剥离选项与固定内存分片（`pinned_host_sharding`） |
| **融合 SDPA 注意力**（`jax.nn.dot_product_attention`） | [`runtime.py`](../pallax/kernels/runtime.py)、[`dino.py`](../pallax/nn/dino.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/) | 原生 `(B, T, N, H)` 布局省去每层 4 次张量转置；Ampere+ 自动启用 cuDNN FlashAttention，T4/CPU 自动使用 XLA SDPA |
| **神经前端真 Batch 化与向量化后处理** | [`superpoint.py`](../pallax/nn/superpoint.py)、[`aliked.py`](../pallax/nn/aliked.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/)、[`pipeline.py`](../pallax/pipeline.py) | LightGlue `match_pairs_gpu(batch_size=8)`、`ALIKED`/`SuperPoint` 批处理、`RoMaV2JAX` 批量编解码与匹配、NumPy `lexsort` 分层采样与整数哈希快速轨迹合并 |
| **异步预取、解码复用与 I/O 重叠** | [`dataloader.py`](../pallax/data/dataloader.py)、[`undistort.py`](../pallax/geometry/undistort.py)、[`colmap.py`](../pallax/io/colmap.py)、[`mvs/io.py`](../pallax/dense/mvs/io.py) | Stage-1 解码 RGB 缓存直接复用于 Stage-5 去畸变（零重复 JPEG 解码）；结构化 NumPy 批量 COLMAP 读写与 256 项 Jet LUT 深度预览；稠密图落盘与 GPU Poisson 网格化并发重叠 |
| **单核融合 Lane+PTX PatchMatch MVS** | [`mosaic/mvs.py`](../pallax/kernels/mosaic/mvs.py)、[`pallax/dense/mvs/`](../pallax/dense/mvs/) | 单 `LoweringSemantics.Lane` 核融合全部 `S` 个源视角、SMEM 驻留双边权重、纹理缓存 `ld.global.nc` 双线性采样、1 步 Newton-Raphson `rcp` 与寄存器 Top-K，T4 实测 MVS 提速 **6.0×**（`4.86 s → 0.81 s`）且零拷贝直连立体融合 |
| **无矩阵 JVP/VJP 与 CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../pallax/solvers/bundle_adjustment/) | 消除 `(M, 2, 6)` 与 `(M, 2, 15)` 显式雅可比矩阵分配（峰值显存降约 7×），与 Cholesky 解误差 `< 1e-4 px`；同时支持 COLMAP 4.2 `caspar` GPU PCG 后端 |
| **4× 粗粒度分桶 + XLA 与 `.jaxaot` 缓存** | [`buckets.py`](../pallax/kernels/buckets.py)、[`aot_cache.py`](../pallax/kernels/aot_cache.py) | 冷编译降至 `127.2 s`，新进程热盘启动（`27.46 s`）比官方 C++ COLMAP（`51.13 s`）快 **1.86×**，`.jaxaot` 反序列化仅需 `4.0 ms` |
| **多 GPU `jax.sharding` SPMD** | [`distributed.py`](../pallax/kernels/distributed.py) | 在多卡 `Mesh("data")` 上自动分片 SIFT、匹配、验证、去畸变与 MVS |
| **Disk-LRU 流式缓存** | [`mvs/runner.py`](../pallax/dense/mvs/runner.py)、[`fusion.py`](../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` 限制 500+ 视角稠密重建的 RAM/VRAM 峰值 |

---

## 实测基准 1：Sceaux Castle 对比官方 COLMAP 4.2.1 CUDA（Tesla T4）

数据集：OpenMVG **Sceaux Castle**（`11 × 2832×2128` 实拍单反，`SIMPLE_RADIAL`，`SIFT max_image_size=1200, max_num_features=4096`，`MVS max_image_size=480, window_radius=2, window_step=2, num_iterations=5, multiscale=True, geom_consistency=True`）。复现脚本：[`benchmarks/benchmark_vs_colmap.py`](../benchmarks/benchmark_vs_colmap.py)。

| 流水线阶段 | `Pallax` 冷启动 | `Pallax` 热盘启动 | `Pallax` 稳态（Inc） | `Pallax` 稳态（GLOMAP） | 官方 COLMAP 4.2.1 CUDA | 稳态相对官方加速 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 特征提取（SIFT） | 26.37 s | 8.22 s | 0.59 s | **0.55 s** | 4.78 s | **快 8.6×** |
| 匹配 + 几何验证 | 34.03 s | 5.81 s | 0.42 s | **0.40 s** | 1.36 s | **快 3.4×** |
| 增量式 SfM（含 BA） | 30.51 s | 6.08 s | **1.03 s** | — | 7.33 s | **快 7.1×** |
| 全局式 SfM（GLOMAP） | — | — | — | **0.63 s** | 5.20 s | **快 8.2×** |
| 图像去畸变 | 3.11 s | 0.43 s | **0.07 s** | 0.09 s | 8.41 s | **快 117×** |
| PatchMatch MVS（光度+几何） | 18.91 s | 4.84 s | **0.81 s** | 0.82 s | 11.89 s | **快 14.7×** |
| 稠密点云融合 | 5.41 s | 0.66 s | **0.09 s** | **0.09 s** | 1.23 s | **快 13.9×** |
| Poisson 网格化（3D cuFFT） | 8.04 s | 0.76 s | **0.12 s** | 0.16 s（+`0.33 s` Delaunay） | 16.14 s | **快 139×** |
| **端到端总耗时** | **127.21 s** | **27.46 s** | **3.77 s** | **3.34 s** | **51.13 s** | **快 15.3×** |

### 与官方 COLMAP 4.2.1 位姿一致性（Sim(3) 对齐）

| 重建结果 | 注册数 | 稀疏点数 / 重投影误差 | 平均旋转差 | 最大旋转差 | ATE RMSE |
| --- | :---: | :---: | :---: | :---: | :---: |
| 官方 COLMAP 4.2.1（Inc） | 11 / 11 | 4,036 / 0.741 px | 0.000°（参考） | 0.000° | 0.0000 |
| `Pallax` 增量式 | 11 / 11 | 4,487 / 0.707 px | **0.063°** | **0.119°** | **0.00324** |
| `Pallax` GLOMAP | 11 / 11 | 3,900 / 0.676 px | **0.088°** | **0.165°** | **0.00634** |

---

## 实测基准 2：ETH3D `terrace` 白墙弱纹理场景（Tesla T4）

| 方案 | 注册 | ATE | 旋转误差 | 总 3D 点 | 白墙 3D 点 | 白墙覆盖率 | 白墙重投影误差 | 验证对数 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方 COLMAP（`lowth`, Inc） | 23/23 | 0.29 cm | 0.067° | 12,651 | 2,879 | 59.19% | 0.653 px | 133/244 |
| `COLMAP42` DB + JAX `ALIKED-N16ROT+LG` | 23/23 | 0.35 cm | 0.057° | 6,534 | 126 | 25.91% | 0.855 px | 173/243 |
| `COLMAP42` DB + JAX `SIFT_ww+LG` | 23/23 | 0.41 cm | 0.066° | 8,401 | 339 | 26.22% | 0.872 px | 132/141 |
| `COLMAP42` DB + JAX `RoMa v2`（`512`, DINO 检索 12） | 23/23 | 0.34 cm | 0.057° | 56,419 | **11,190** | **81.68%** | **0.440 px** | **164/164** |
| `COLMAP42` DB + JAX `RoMa v2`（`512`, 全配对） | 23/23 | 0.35 cm | 0.059° | 60,231 | **12,454** | **83.05%** | **0.450 px** | **238/240** |
| 纯 JAX `RoMa v2`（`512`, mapper） | 23/23 | 0.31 cm | 0.056° | 192,615 | **48,710** | **93.00%** | **0.344 px** | 238/240 |

> **关键结论**：在光滑白墙弱纹理区域，**RoMa v2 + 零开销 DINOv3 ViT-L 检索**的白墙三维点数是官方 COLMAP 的 **4.33×**（`12,454` vs `2,879`），是 `ALIKED+LightGlue` 的 **98.8×**，重投影误差更低（`0.450 px` vs `0.653 px`），且视图图连通率高达 **99.2%–100%**。

---

## 调优建议

- 在 15–16 GB 显存的 GPU（如 T4）上跑神经前端或稠密 MVS 时，设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
- 在 Turing T4 上保持 `RoMaV2Config.use_fp16_tc=False`（24 层 DINOv3 ViT-L 实测 FP32 比 FP16-TC **快 1.65×**：`329.6 ms/pair` vs `543.6 ms/pair`）。
- 固定复用 `PALLAX_XLA_CACHE_DIR` 持久化缓存目录，必要时配合 `pallax export-aot` 生成 `.jaxaot` 缓存包。
- 视角超过 200 张时，设置 `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` 开启 Disk-LRU 流式缓存。

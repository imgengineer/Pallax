> **语言 / Language**: 简体中文（默认） | [English](en/performance.md) · [文档首页](README.md)

# 性能与基准测试

`pallax` 充分利用 JAX、Flax NNX 与 NVIDIA CUDA 原生特性——在同一张 **NVIDIA A100 80GB PCIe** GPU 上，经典端到端流程的每一个阶段均大幅快于官方 **COLMAP 4.2.1 CUDA**（稳态端到端快 **29.5×–33.5×**：Inc+Poisson 突破 **`0.797 s`**（最快 `0.772 s`）、Global+TSDF 突破 **`0.734 s`**（最快 **`0.661 s`**）、Global+双网格 **`0.834 s`**；配合 `PLXEXEC2` BLAKE2b 持久化缓存、清单并发后台预取与一次性 CLI 零 60 GB 预分配，**全新独立 CLI 热盘启动**仅需 **`2.14–2.77 s`**（含 Python+JAX 导入总壁钟 **`3.25–4.03 s`**，较 COLMAP 4.2.1 CUDA 快 **6.1×–12.0×**）；配合常驻 `pallax serve`（支持 `--gpus 0,1` 多卡池）+ `--worker` 零 JAX 客户端，独立 Shell 调用全流程仅 **`0.93–1.01 s`**，快 **25×–26×**）。

---

## 核心 JAX-CUDA 加速架构

| 优化技术 | 对应模块 | 收益说明 |
| --- | --- | --- |
| **Pallas Mosaic GPU 自定义核函数**（`plgpu.kernel` + `plgpu.mma` + TMA / Cluster） | [`pallax/kernels/mosaic/`](../pallax/kernels/mosaic/) | 替代 Triton 的现代化 CUDA 核（兼容 `sm_75`–`sm_120`，全 18 核 `ptxas` 实测 **0 bytes spill**）：单栅栏零填充 `Lane` 核覆盖 SIFT、Sampson/H/PnP MSAC、CASPAR Schur（提速 **1.5×–2.3×**）、单 CTA SMEM FP64 `LDL^T`（较 cuSOLVER 快 **1.4×–4.2×**）与 `128-bit vec4` 零 SMEM RoMa `local_corr`（**9.5×**）；Ampere/Ada 零溢出 `BM=64, BN=64` 双缓冲 `cp.async` + `plgpu.mma` Split-N 融合 Top-2 匹配核；Hopper/Blackwell（`sm_90a`/`sm_100a`/`sm_120`）原生 2D TMA 融合模糊、RoMa 局部相关、SMEM 驻留双边 MVS 预计算与 2-CTA TMA Cluster Multicast Sampson MSAC |
| **NVIDIA CuTe DSL 核后端**（`cutlass.cute` + `cutlass.jax`） | [`pallax/kernels/cute/`](../pallax/kernels/cute/)、[`backend.py`](../pallax/kernels/backend.py) | 与 Mosaic GPU 对称的全套 **CuTe DSL** 后端（`sm_80+`，零改动通过 `PALLAX_KERNEL_BACKEND=cute` 或 `with pallax.kernel_backend("cute"):` 切换，完整支持 `jax.jit` / `jax.vmap` / CUDA Graph / AD 与 CPU 安全回退）：含**零 HBM 物化 `mma.sync.m16n8k16` FP16 Tensor Core 融合 Top-2 匹配核**（`4096²` 仅 `0.0531 / 0.0930 ms`，与 Mosaic 全 FP32 累加器 **0/4096 失配**）、单 CTA SMEM FP64 `LDL^T`、64-bit `v2` + NR1 MSAC、5 路解耦 MLP 64-bit Quad PatchMatch MVS 与单栅栏 CASPAR 块归约 |
| **零追踪 `PLXEXEC2` 持久化缓存 + 清单并发预取** | [`exec_cache.py`](../pallax/kernels/exec_cache.py)、[`compilation.py`](../pallax/kernels/compilation.py)、[`cute/runtime.py`](../pallax/kernels/cute/runtime.py) | `@pallax_jit` 内置 `PLXEXEC2` BLAKE2b 跨进程可执行磁盘缓存（较 SHA-256 快 ~18×）+ 按运行画像的 **清单并发后台反序列化**（31–32/32 命中，稳态自动零开销跳过）+ 一次性 CLI 自动禁用 60 GB BFC 预分配 + CuTe ELF 磁盘缓存，将 A100 新进程完整 Shell 壁钟压低至 **`3.25–4.03 s`**（`run` 仅 **`2.14–2.77 s`**） |
| **常驻暖 GPU Worker、多卡池与多场景批处理**（`PallaxWorker` / `PallaxServerPool` / `pallax serve --gpus`） | [`worker.py`](../pallax/worker.py)、[`pallax/cli/`](../pallax/cli/) | 提供内存复用 `PallaxWorker` / `reconstruct_batch`、单卡 `PallaxServer` 与多卡 **`PallaxServerPool`**（`pallax serve --gpus 0,1`，独立 `CUDA_VISIBLE_DEVICES` 子进程隔离 + 自动并发调度与 `batch` 自动分片）；`pallax reconstruct --worker SOCK` 客户端零 JAX/NumPy 导入（~35 ms），独立 Shell 调用端到端 **`0.93–1.01 s`** |
| **BF16 神经前端 + 融合 SDPA + 异步 RoMa v2 预取** | [`runtime.py`](../pallax/kernels/runtime.py)、[`ops.py`](../pallax/nn/ops.py)、[`romav2/`](../pallax/nn/romav2/)、[`pipeline.py`](../pallax/pipeline.py) | Ampere+ 自动启用 cuDNN FlashAttention 与 **BF16 Tensor Core 推理**（`ALIKED`/`SuperPoint`/`LightGlue`/`DINO`/`RoMa v2` 纯算子提速 **1.67×–6.33×**，`DINOv3` 与 `RoMa v2` 双缓冲异步预取重叠图像解码），`pallax.pipeline` 全懒加载经典 SIFT 零 Flax 启动开销 |
| **硬件 GPU JPEG 解码 + 全流水线异步 I/O 重叠** | [`gpu_decode.py`](../pallax/data/gpu_decode.py)、[`dataloader.py`](../pallax/data/dataloader.py)、[`pipeline.py`](../pallax/pipeline.py)、[`meshing.py`](../pallax/dense/meshing.py) | 可选 `nvidia-nvimgcodec` 硬件 NVDEC GPU JPEG 零拷贝 DLPack 解码 + JIT GPU 缩放/灰度转换（缺省自动安全回退 OpenCV + Google Grain）；Stage-1 RGB 复用于去畸变，SQLite、稀疏导出、稠密落盘与无 GIL C Qhull Delaunay 全异步重叠；新增 **GPU 体素 TSDF + Marching Cubes 网格化（`--mesher tsdf`，A100 仅 `28 ms`）** |
| **多尺度粗到细 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../pallax/kernels/mosaic/mvs.py)、[`pallax/dense/mvs/`](../pallax/dense/mvs/) | 单 `LoweringSemantics.Lane` 核融合全部 `S` 源视角与双假设循环（`8×16` 2D CTA + `plgpu.planar_snake` + 32-bit 打包 SMEM 权重 + 64-bit 四像素块），配合 `mvs.pyramid_levels=3` 粗到细金字塔上采样（1600px 高分辨率提速 **1.48×** 且稠密点数 **+37%**）——A100 端到端 PatchMatch 较官方 COLMAP CUDA 快 **79.5×**（`0.148 s` vs `11.77 s`） |
| **零 cuSOLVER 求解器、自适应批量注册与大场景稀疏 Schur BA** | [`linalg.py`](../pallax/kernels/mosaic/linalg.py)、[`sparse_schur.py`](../pallax/solvers/bundle_adjustment/sparse_schur.py)、[`ceres.py`](../pallax/solvers/bundle_adjustment/ceres.py)、[`sfm/mapper.py`](../pallax/solvers/sfm/mapper.py) | 寄存器展开 `solve_spd_small`（`D <= 8`）+ 单 CTA SMEM FP64 `LDL^T`（`D <= 72`，Mosaic & CuTe 双后端，较 cuSOLVER 快 **1.4×–4.2×**）+ 融合 GPU Wave1/2/3 验证 Gather/Merge（`geometric_verification` 压低至 **`0.039 s`**）+ 增量 SfM 自适应批量注册 + 大场景 **两层 SE(3) 聚类预条件子（`two_level`）** 与 **cuDSS / SciPy 稀疏直接 Schur 求解（`sparse_direct`）**，将 A100 增量 SfM 压至 **`0.326 s`**、全局 SfM 压至 **`0.228 s`** |
| **4× 粗粒度分桶 + 多 GPU `jax.sharding` SPMD + Disk-LRU** | [`buckets.py`](../pallax/kernels/buckets.py)、[`distributed.py`](../pallax/kernels/distributed.py)、[`mvs/runner.py`](../pallax/dense/mvs/runner.py) | 4× 分桶最小化编译变体；多卡 `Mesh("data")` 自动分片 SIFT、匹配、验证、去畸变与 MVS；`cache_size_gb` 限制 500+ 视角稠密重建 RAM/VRAM 峰值 |

---

## 实测基准 1：A100 80GB 端到端对比官方 COLMAP 4.2.1 CUDA（Sceaux Castle）

硬件与软件环境：同一张空闲 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，64 核 CPU），隔离进程分别运行 **Pallax**（`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`，Pallas Mosaic GPU 与 NVIDIA CuTe DSL 双后端）与官方 **COLMAP 4.2.1 CUDA**（`pycolmap-cuda12==4.2.1`，`has_cuda=True`，SIFT / Matching / PatchMatch MVS 全部启用 CUDA）。

数据集与对齐参数：OpenMVG **Sceaux Castle**（`11 × 2832×2128` 实拍单反，`SIMPLE_RADIAL` 共享内参，`SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`，`MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`）。复现脚本：[`benchmarks/benchmark_vs_colmap.py`](../benchmarks/benchmark_vs_colmap.py)。

| 流水线阶段 | Pallax 新进程热盘（Mosaic Inc / Glob） | Pallax 稳态 Mosaic（Inc / Glob+Both） | Pallax 稳态 CuTe（Inc / Glob+Both） | 官方 COLMAP 4.2.1 CUDA（A100，3 次中位） | A100 稳态相对官方加速 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **特征提取（SIFT）** | 0.857 s / 0.964 s | 0.112 s / 0.110 s *(最快 `0.095 s`)* | 0.109 s / **0.106 s** *(最快 `0.099 s`)* | 1.068 s *(CUDA)* | **快 10.1×** |
| **匹配 + 几何验证（融合 Gather/Merge + Zero-HBM TC）** | 0.196 s / 0.196 s | 0.072 s / 0.073 s *(最快 `0.065 s`)* | 0.072 s / **0.068 s** *(最快 `0.066 s`)* | 0.155 s *(CUDA)* | **快 2.28×** |
| **增量式 SfM（含 BA + 单 CTA LDL^T）** | 0.411 s / — | 0.338 s *(最快 `0.321 s`)* / — | **0.326 s** *(最快 `0.325 s`)* / — | 4.533 s *(Ceres C++)* | **快 13.9×** |
| **全局式 SfM（GLOMAP + 单 CTA LDL^T）** | — / 0.329 s | — / 0.229 s *(最快 `0.226 s`)* | — / **0.228 s** *(最快 `0.226 s`)* | 3.500 s *(GLOMAP C++)* | **快 15.4×** |
| **图像去畸变（解码复用 + 异步导出）** | 0.043 s / 0.050 s | 0.034 s / **0.033 s** | 0.034 s / **0.033 s** | 0.770 s | **快 23.3×** |
| **PatchMatch MVS（8×16 2D CTA 64b Quad）** | 0.234 s / 0.191 s | **0.148 s** / 0.149 s *(最快 `0.141 s`)* | 0.154 s / **0.148 s** *(最快 `0.144 s`)* | 11.769 s *(CUDA)* | **快 79.5×** |
| **稠密点云融合（零拷贝 GPU 驻留）** | 0.056 s / 0.058 s | **0.025 s** / 0.026 s | **0.025 s** / **0.025 s** | 0.490 s | **快 19.6×** |
| **表面网格化（Poisson 3D cuFFT / TSDF MC）** | 0.056 s / 0.074 s (+`0.126 s` Del) | 0.032 s / 0.035 s (+`0.154 s` Del) | **0.030 s** / 0.034 s (+`0.152 s` Del) | 6.871 s *(`num_threads=8` 最优)*† | **快 229×** *(TSDF `0.028 s` 快 `245×`)* |
| **端到端总耗时（Inc + 稠密 + Poisson）** | **2.14 s** CLI `run` *(总壁钟 `3.25 s`)* | **0.797 s** *(最快 `0.783 s`)* | **0.828 s** *(最快 **`0.772 s`**)* | **25.66 s** *(不含网格 `18.79 s`)*† | **快 32.2×** *(热盘 `12.0×` / 壁钟 `7.89×`)* |
| **端到端总耗时（Global + 稠密 + 双网格）** | **2.38 s** CLI `run` *(总壁钟 `3.52 s`)* | **0.834 s** *(最快 **`0.804 s`**)* | **0.837 s** *(最快 `0.810 s`)* | **24.62 s** *(仅 Poisson，不含 Del)*† | **快 29.5×** *(热盘 `10.4×` / 壁钟 `7.00×`)* |
| **端到端总耗时（Global + 稠密 + GPU TSDF）** | **2.72 s** *(进程内热盘，30/30 命中)* | **0.734 s** *(最快 **`0.661 s`**)* | **0.740 s** *(最快 `0.688 s`)* | **24.62 s** *(Poisson 网格)*† | **快 33.5×** *(最快 `37.2×`)* |

### 计入启动/预热时间的全运行模式对比（A100 80GB，Sceaux Castle 端到端完整壁钟）

| 运行模式（均含磁盘完整读写） | Pallax Mosaic（Inc+P / Glob+Both） | Pallax CuTe（Inc+P / Glob+Both） | 相对 COLMAP 4.2.1 CUDA（`25.66 s` / `24.62 s`） |
| --- | :---: | :---: | :---: |
| **单次新进程 CLI（热盘 `PLXEXEC2` + 清单预取，`run` 耗时）** | **`2.141 s`** *(`2.129 s`)* / **`2.376 s`** *(`2.355 s`)* *(31–32/32 命中)* | **`2.598 s`** *(`2.565 s`)* / **`2.765 s`** *(`2.642 s`)* *(31–32/32 命中)* | **快 8.9×–12.0×** *(相对默认 COLMAP 快 `25.0×–32.8×`)* |
| **单次新进程 CLI（完整 Shell 壁钟，含 Python+JAX 导入）** | **`3.254 s`** *(`3.248 s`)* / **`3.519 s`** *(`3.489 s`)* | **`3.819 s`** *(`3.804 s`)* / **`4.025 s`** *(`4.006 s`)* | **快 6.1×–7.89×** *(相对默认 COLMAP 快 `17.2×–21.6×`)* |
| **多场景 `pallax batch`（5 场景单进程，含启动总壁钟）** | **`9.54 s`** 总计（均摊 **`1.91 s`/场景**，稳态 `0.80–0.84 s`） | **`9.43 s`** 总计（均摊 **`1.89 s`/场景**，稳态 `0.83 s`） | **快 13.4×–13.6×** *(对比 `5 × 25.66 s = 128.3 s`)* |
| **常驻 `pallax serve` + `--worker`（独立 Shell CLI 壁钟）** | **`1.014 s`** *(`0.964 s`)* / **`0.984 s`** *(`0.968 s`)* | **`0.977 s`** *(`0.970 s`)* / **`0.939 s`** *(`0.925 s`)* | **快 25.0×–26.3×** *(客户端零 JAX 导入；`--gpus` 多卡线性扩展)* |
| **进程内稳态（5 次中位，Inc+P / Glob+Both / Glob+TSDF）** | **`0.797 s`** / **`0.834 s`** / **`0.734 s`** | **`0.828 s`** / **`0.837 s`** / **`0.740 s`** | **快 29.5×–33.5×** *(最快 `0.661 s` / `37.2×`)* |

> **† 关于官方 COLMAP `PoissonMeshing` 线程数的公平性说明**：在 64 核服务器上，`pycolmap.PoissonMeshingOptions(num_threads=-1)` 默认会触发 OpenMP 过订阅竞争，实测退化至 **`51.16 s`**（端到端总耗时 `70.17 s` Inc / `69.12 s` Global）。为确保绝对公平、不人为放大加速比，我们对 `num_threads ∈ {1, 4, 8, 16, 32}` 做了线程扫描（分别为 `10.77 s`、`7.12 s`、**`6.87 s`**、`7.41 s`、`8.83 s`），上表采用官方 COLMAP **最优 `num_threads=8`（`6.871 s`）** 作为基准（`benchmarks/benchmark_vs_colmap.py` 默认也已加入 `min(cpu_count, 8)` 保护）。即使完全扣除网格化阶段，Pallax 稳态耗时也比官方 COLMAP（`18.79 s` Inc / `17.75 s` Global）快 **23×–29×**，热盘新进程完整 Shell 壁钟仍快 **5.0×–5.8×**；若对比默认 `num_threads=-1`，Pallax 稳态快 **84×–94×**、热盘完整壁钟快 **17.2×–21.6×**。

### 与官方 COLMAP 4.2.1 CUDA 位姿及稠密点云一致性（A100 80GB，Sim(3) 对齐）

| 重建方案 | 注册数 | 稀疏点数 / 重投影误差 | 平均旋转差（中位 / 最大） | ATE RMSE（相对场景半径） | 稠密点数 / 相对官方 F1@1% / F1@2% |
| --- | :---: | :---: | :---: | :---: | :---: |
| 官方 COLMAP 4.2.1 CUDA（Inc） | 11 / 11 | 4,037 / 0.741 px | 0.000°（参考） | 0.0000 | 50,350（参考，`R=3.814`） |
| 官方 COLMAP 4.2.1 CUDA（GLOMAP） | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` 增量式（Mosaic & CuTe Zero-HBM） | **11 / 11** | **5,545 (+37.4%)** / **0.5519 px** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,885–54,039** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP（Mosaic & CuTe Zero-HBM） | **11 / 11** | **5,350 (+35.3%)** / **0.5467 px** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,290–56,345** (`1.12×`) · **85.2% / 95.7%** |

> **双后端完全无损一致（Zero-HBM Tensor Core FP32 片上归约）**：Pallas Mosaic GPU（`plgpu.mma`）与 NVIDIA CuTe DSL（`mma.sync.m16n8k16`）双后端现均在 Tensor Core 寄存器内以全 FP32 累加器直接完成 Top-2 与交叉检验归约（零 HBM 相似矩阵物化、零 FP16 截断误差，与精确 FP32 参考均达到 **0/4096 失配**），因此双后端在 Sceaux Castle 上输出**完全一致的稀疏模型**（增量 **5,545 点 / 0.5519 px**、全局 **5,350 点 / 0.5467 px**）。热盘可执行缓存、常驻 Worker、多卡池与批处理均与冷启动保持 100% 无损一致。

---

## 实测基准 2：A100 80GB 双 GPU 核后端互相印证与优化（Pallas Mosaic GPU vs NVIDIA CuTe DSL）

环境：同一张空闲 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，`jax[cuda13]==0.12.2`，`nvidia-cutlass-dsl==4.9.1`），分别通过隔离进程设置 `PALLAX_KERNEL_BACKEND=mosaic` 与 `PALLAX_KERNEL_BACKEND=cute` 实测。经过 P0–P3 双向互证与端到端深度优化（单 CTA SMEM FP64 `LDL^T`、零 HBM CuTe `mma.sync.m16n8k16` Top-2 匹配核、融合 GPU Wave1/2/3 验证 Gather/Merge、GPU 体素 TSDF 网格化、Hopper/Blackwell TMA+Cluster 核），**双后端在精度上完全对齐且端到端稳态均进入 `0.73–0.83 s` 区间**。

### 1. Sceaux Castle 端到端 5 轮稳态对比（`Inc+Poisson`、`Global+Both` & `Global+TSDF`）

| 流程 / 指标 | Pallas Mosaic GPU（中位 / 最快） | NVIDIA CuTe DSL（中位 / 最快） | 备注 / 精度一致性 |
| --- | :---: | :---: | --- |
| **特征提取（SIFT）** | `0.110 s` / **`0.095 s`** | **`0.106 s`** / `0.099 s` | 双后端持平（`descriptors` 0/11 字节差异） |
| **特征匹配（Zero-HBM FP16 TC）** | `0.031 s` / **`0.026 s`** | **`0.029 s`** / `0.027 s` | 双后端均零 HBM 物化（**0/4096** 失配） |
| **几何验证（融合 GPU Gather/Merge）** | `0.041 s` / **`0.038 s`** | **`0.039 s`** / `0.039 s` | 较上轮降 **-38%**（`0.063–0.071 → 0.039–0.041 s`） |
| **增量式 SfM（单 CTA LDL^T + 批量注册）** | `0.338 s` / **`0.321 s`** | **`0.326 s`** / `0.325 s` | 较上轮降 **-11.8%**（`0.383 → 0.338 s`，`5,545` 点） |
| **全局式 SfM（GLOMAP + 单 CTA LDL^T）** | `0.229 s` / **`0.226 s`** | **`0.228 s`** / **`0.226 s`** | 双后端完全一致（`5,350` 点 / `0.5467 px`） |
| **PatchMatch MVS（8×16 2D CTA Quad）** | **`0.148 s`** (`0.141 s`) | **`0.148 s`** (`0.144 s`) | 双后端齐平（3 级 1600px 多尺度再提速 **1.48×**） |
| **Inc+Poisson 端到端总耗时** | **`0.797 s`** / `0.783 s` | `0.828 s` / **`0.772 s`** | **首次突破 `0.80 s`**（Mosaic `-65 ms`） |
| **Global+Both 端到端总耗时** | **`0.834 s`** / **`0.804 s`** | `0.837 s` / `0.810 s` | 含 Poisson + Delaunay 双网格（`Del` 降至 `0.152 s`） |
| **Global+TSDF 端到端总耗时（`--mesher tsdf`）** | **`0.734 s`** / **`0.661 s`** | `0.740 s` / `0.688 s` | GPU 体素 TSDF + MC 仅 **`0.028 s`**（~82K 三角面） |

### 2. 全 19 类 GPU 自定义核逐项微基准（A100 80GB，全输出叶子无 DCE 纯 GPU `fori_loop`）

| GPU 核函数 | 测试尺寸 | Mosaic GPU（现测 / `ptxas` 溢出） | CuTe DSL（现测） | 纯核 `M/C` | 相对误差 `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | **`0.0233 ms`** *(0 B)* | `0.0236 ms` | **0.99×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | **`0.0474 ms`** *(0 B)* | `0.0486 ms` | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | **`0.0172 ms`** *(0 B)* | `0.0173 ms` | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | **`0.0322 ms`** *(0 B)* | `0.0334 ms` | **0.96×** | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | **`0.0134 ms`** *(0 B)* | `0.0157 ms` | **0.85×** | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | **`0.0163 ms`** *(0 B)* | `0.0171 ms` | **0.95×** | `0.00e+00` |
| `match_descriptors_top2`（FP32, `cross=T`） | `4096×4096×128` | **`0.3507 ms`** *(0 B)* | `0.3592 ms` | **0.98×** | `0.00e+00` |
| `match_descriptors_top2`（FP16 TC, `cross=T`） | `4096×4096×128` | **`0.0918 ms`** *(0 B, `plgpu.mma`)* | `0.0930 ms` *(原 `0.1108`, 零 HBM)* | **0.99×** | **`0.00e+00`** *(0/4096)* |
| `match_descriptors_top2`（FP16 TC, `cross=F`） | `4096×4096×128` | `0.0552 ms` *(0 B, `plgpu.mma`)* | **`0.0531 ms`** *(原 `0.0763`, 零 HBM)* | `1.04×` | **`0.00e+00`** *(0/4096)* |
| `match_descriptors_top2`（FP16 TC, `cross=T`） | `8192×8192×128` | **`0.2584 ms`** *(0 B, `plgpu.mma`)* | `0.2878 ms` *(原 `0.3728`, 零 HBM)* | **0.90×** | **`0.00e+00`** *(0/8192)* |
| `match_descriptors_top2`（FP16 TC, `cross=F`） | `8192×8192×128` | **`0.1457 ms`** *(0 B, `plgpu.mma`)* | `0.1550 ms` *(原 `0.2552`, 零 HBM)* | **0.94×** | **`0.00e+00`** *(0/8192)* |
| `pnp_msac_scores` | `1024×1024` | **`0.0176 ms`** *(0 B)* | `0.0183 ms` | **0.96×** | `0.00e+00` |
| `local_correlation_nhwc`（RoMa v2） | `2×64×64×128, r=3` | **`0.0739 ms`** *(0 B)* | `0.0750 ms` | **0.99×** | `1.69e-07` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` / `1803×2400, r=5` | **`0.0414 ms`** / **`1.80 ms`** *(0 B)* | `0.0425 ms` / `1.86 ms` | **0.97×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | **`0.0334 ms`** *(0 B)* | **`0.0334 ms`** | **1.00×** | `2.38e-07` |
| `mvs_eval_cost_pair`（photo, `r=2`） | `532×400, S=8, k=4` | `0.4055 ms` *(0 B)* | **`0.3780 ms`** | `1.07×` | `3.25e-05` |
| `mvs_eval_cost_pair`（geom, `r=2`） | `532×400, S=8, k=4` | **`0.4283 ms`** *(0 B)* | `0.4343 ms` | **0.99×** | `3.15e-05` |
| `mvs_eval_cost_pair`（photo, `r=5` 11×11 `coop_dual`） | `1803×1200, S=20, k=4` | `36.84 ms` *(0 B, 30.25 KB SMEM)* | **`35.19 ms`** *(298B taps/s)* | `1.05×` | `1.56e-05` |
| `mvs_eval_cost_pair`（geom, `r=5` 11×11 `coop_dual`） | `1803×1200, S=20, k=4` | `37.87 ms` *(0 B, 30.25 KB SMEM)* | **`36.42 ms`** *(2D snake + 4-MLP)* | `1.04×` | `1.56e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | **`0.0140 ms`** *(0 B)* | `0.0146 ms` | **0.96×** | `1.63e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | **`0.0133 ms`** *(0 B)* | `0.0134 ms` | **1.00×** | `1.68e-07` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.0112 ms`** *(0 B)* | `0.0126 ms` | **0.89×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.0110 ms`** *(0 B)* | `0.0127 ms` | **0.87×** | `1.59e-07` |
| `ldlt_solve_f64`（50 轮循环，`D=16 / 48 / 66`） | `D×D` FP64 SPD | **`0.78 / 2.39 / 4.01 ms`** *(vs cuSOLVER `3.28 / 3.66 / 5.66 ms`)* | `1.00 / 2.54 / 4.08 ms` | **0.78–0.98×** | `< 1e-14` |

### 3. COLMAP 4.2.1 `Quality::HIGH` 默认高分辨率稠密端到端实测（A100 80GB，Sceaux Castle）

零参数覆盖直接运行默认 `PipelineConfig()`（`SIFT max_image_size=3200, max_num_features=8192`；`MVS max_image_size=2400 → 2400×1803`, `window_radius=5` 11×11, `window_step=1`, `num_iterations=5`, `num_src_images=20`, `geom_consistency=True (w=0.3, max=3.0)`, `ncc_sigma_color=0.2`, `ncc_sigma_spatial=-1 → 5.0`；`Fusion min_num_consistent=4` 即含参考帧 5 视角一致、`max_reproj_error=2.0`, `max_depth_error=0.01`, `max_normal_error_deg=10.0`, `min_triangulation_angle_deg=3.0`）：

| 指标（Sceaux Castle `11 × 2832×2128 → 2400×1803`） | Pallas Mosaic GPU（稳态） | NVIDIA CuTe DSL（稳态） | 说明 |
| --- | :---: | :---: | --- |
| **稀疏重建（SIFT + Match + Verify + Inc SfM）** | `1.05 s`（`6,411` 点 / `0.381 px`） | **`0.85 s`**（`6,411` 点 / `0.381 px`） | 双后端 11/11 注册且稀疏模型完全一致 |
| **去畸变（`2400×1803`）** | **`0.312 s`** | `0.331 s` | 复用 Stage-1 解码 RGB |
| **PatchMatch MVS（`r=5` 11×11 `coop_dual` + 4-MLP）** | `13.76 s` | **`12.35 s`** | 零 XLA 回退，双后端 `median_cost` 完全一致 |
| **稠密融合（`min_num_consistent=4` = 5 视角）** | **`0.897 s`**（`982,284` 点） | `0.899 s`（**`982,777` 点**） | 平均 `6.45` 个一致源视角（总计 `7.45` 视角） |
| **Poisson 网格化** | **`0.122 s`**（`79,568` 面） | `0.126 s`（`79,564` 面） | `60.6K` 顶点 |
| **端到端总耗时（含 ~1 GB 稠密图与 PLY 落盘）** | `24.99 s` *(计算阶段 `16.14 s`)* | **`20.71 s`** *(计算阶段 **`14.56 s`**)* | 默认高分辨率单命令直接产出近百万级洁净点云 |

> **† 精度与全叶子无 DCE 说明**：上表在 `jax.lax.fori_loop` 中累加全部非空输出叶子（消除 XLA 死代码消除）。对于 FP16 匹配，Mosaic GPU（`plgpu.mma`）与 CuTe DSL（`mma.sync.m16n8k16`）双后端现均在片上以 FP32 累加器直接归约，零 HBM 物化且彼此完全一致（**`0.00e+00`** 误差、**`0/4096` 索引失配**）。所有 Mosaic GPU 核经 `MOSAIC_GPU_DUMP_PTXAS=1` 实测均为 **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**，且全部 `Lane` 核保持 `sm_75` 合法性（兼容 Turing T4）；4 个新增 Hopper/Blackwell TMA & Cluster Multicast 核在 `(9,0)`/`(10,0)`/`(12,0)` 下编译通过并在 `InterpretGPUParams(detect_races=True)` 下零竞态验证通过。

---

## 实测基准 3：ETH3D `terrace` 白墙弱纹理场景（神经前端精度对比）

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

- 在 Ampere `sm_80+` GPU 上安装 `.[cuda13,cute-cu13]` 后，可设置 `PALLAX_KERNEL_BACKEND=cute`（或 `with pallax.kernel_backend("cute"):`）启用 NVIDIA CuTe DSL 核后端，在 SIFT、FP16 匹配、RoMa 局部相关、PatchMatch MVS 与 CASPAR BA 上获得更低核延迟。
- 多场景生产流水线优先使用 `pallax batch` 或常驻 `pallax serve --socket /tmp/pallax.sock` + `pallax reconstruct --worker /tmp/pallax.sock`（零 JAX 客户端），可将单场景端到端延迟稳定在 **`0.85–1.01 s`**。
- 固定复用 `PALLAX_XLA_CACHE_DIR` 持久化缓存目录：GPU 上默认开启持久化可执行缓存（`exec_v1`）与 CuTe ELF 缓存（`cute_elf_v1`），新进程热盘直接跳过追踪与降级（可用 `PALLAX_EXEC_CACHE=0` / `PALLAX_CUTE_CACHE=0` 按需关闭）；必要时亦可配合 `pallax export-aot` 生成 `.jaxaot` 缓存包。
- 在 80 GB 大显存 GPU（如 A100/H100）跑一次性短命令时，设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false` 可省去 ~60 GB BFC 显存预映射开销（约再快 `0.58 s`，新进程总壁钟降至 `3.84 s`）；在 15–16 GB 显存 GPU（如 T4）上跑神经前端或稠密 MVS 时同样建议设置。
- 在 Turing T4 上保持 `RoMaV2Config.use_fp16_tc=False`（24 层 DINOv3 ViT-L 实测 FP32 比 FP16-TC **快 1.65×**：`329.6 ms/pair` vs `543.6 ms/pair`）。
- 视角超过 200 张时，设置 `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` 开启 Disk-LRU 流式缓存。

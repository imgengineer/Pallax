> **语言 / Language**: 简体中文（默认） | [English](en/performance.md) · [文档首页](README.md)

# 性能与基准测试

`pallax` 充分利用 JAX、Flax NNX 与 NVIDIA CUDA 原生特性——在同一张 **NVIDIA A100 80GB PCIe** GPU 上，经典端到端流程的每一个阶段均大幅快于官方 **COLMAP 4.2.1 CUDA**（稳态端到端快 **28.9×–30.8×**，Global+双网格突破 **`0.799 s`**；配合持久化可执行磁盘缓存与 CuTe ELF 磁盘缓存，**全新独立进程热盘启动**亦仅需 **`3.14–3.66 s`**（含 Python+JAX 导入总壁钟 **`4.48–5.00 s`**，较 COLMAP 4.2.1 CUDA 快 **5.1×–8.1×**）；配合常驻 `pallax serve` + `--worker` 零 JAX 客户端，独立 Shell 调用全流程仅 **`0.93–1.01 s`**，快 **25×–26×**）。

---

## 核心 JAX-CUDA 加速架构

| 优化技术 | 对应模块 | 收益说明 |
| --- | --- | --- |
| **Pallas Mosaic GPU 自定义核函数**（`plgpu.kernel` + `plgpu.mma`） | [`pallax/kernels/mosaic/`](../pallax/kernels/mosaic/) | 替代 Triton 的现代化 CUDA 核（兼容 `sm_75`–`sm_120`，全 18 核 `ptxas` 实测 **0 bytes spill**）：单栅栏零填充 `Lane` 核覆盖 SIFT、Sampson/H/PnP MSAC、CASPAR Schur（提速 **1.5×–2.3×**）与 `128-bit vec4` 零 SMEM RoMa `local_corr`（**9.5×**）；Ampere/Ada 零溢出 `BM=64, BN=64` 双缓冲 `cp.async` + `plgpu.mma` Split-N 融合 Top-2 匹配核（较 cuBLAS+Lane 快 **1.35×–1.75×** 且全 FP32 片上归约 **0/4096 失配**）；Hopper/Blackwell 合并 TMA 写回与双缓冲 K 循环 |
| **NVIDIA CuTe DSL 核后端**（`cutlass.cute` + `cutlass.jax`） | [`pallax/kernels/cute/`](../pallax/kernels/cute/)、[`backend.py`](../pallax/kernels/backend.py) | 与 Mosaic GPU 对称的全 18 算子 **CuTe DSL** 后端（`sm_80+`，零改动通过 `PALLAX_KERNEL_BACKEND=cute` 或 `with pallax.kernel_backend("cute"):` 切换，完整支持 `jax.jit` / `jax.vmap` / CUDA Graph / AD 与 CPU 安全回退）：显式行主序零 Bank 冲突 SMEM、64-bit `v2` 只读加载 + NR1 倒数 MSAC、寄存器 Top-4 与 5 路解耦 MLP 64-bit Quad PatchMatch MVS、Warp 蝴蝶归约 Top-2 匹配与单栅栏 CASPAR 块归约 |
| **零追踪持久化可执行磁盘缓存 + CuTe ELF 磁盘缓存** | [`exec_cache.py`](../pallax/kernels/exec_cache.py)、[`compilation.py`](../pallax/kernels/compilation.py)、[`cute/runtime.py`](../pallax/kernels/cute/runtime.py) | `@pallax_jit` 内置 `jax.experimental.serialize_executable` 跨进程磁盘缓存（含 Mosaic GPU 核与 CuTe FFI ELF cubin，按源码指纹/后端/精度/设备/形状自校验并原子写入），叠加 CuTe ELF 持久化磁盘缓存与运行时探针缓存，跳过新进程约 10–20 s 的 Python→Jaxpr 追踪与 MLIR/CuTe 降级，将 A100 新进程热盘压低至 **`3.14–3.66 s`**（提速 **4.2×–6.3×**，可通过 `PALLAX_EXEC_CACHE=0` 关闭） |
| **常驻暖 GPU Worker 与多场景批处理**（`PallaxWorker` / `pallax serve` / `pallax batch`） | [`worker.py`](../pallax/worker.py)、[`pallax/cli/`](../pallax/cli/) | 提供内存复用 `PallaxWorker` / `reconstruct_batch` 与 Unix Socket / `--stdio` 常驻服务 `PallaxServer`；`pallax reconstruct --worker SOCK` 客户端零 JAX/NumPy 导入（~35 ms），独立 Shell 调用端到端 **`0.93–1.01 s`**；`pallax batch` 单进程连续处理 5 场景仅 **`9.43–9.54 s`**（均摊 `1.89 s/场景`，稳态 `0.85 s/场景`） |
| **融合 SDPA 注意力**（`jax.nn.dot_product_attention`） | [`runtime.py`](../pallax/kernels/runtime.py)、[`dino.py`](../pallax/nn/dino.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/) | 原生 `(B, T, N, H)` 布局省去每层 4 次张量转置；Ampere+ 自动启用 cuDNN FlashAttention，Turing/CPU 自动使用 XLA SDPA |
| **神经前端真 Batch 化与向量化后处理** | [`superpoint.py`](../pallax/nn/superpoint.py)、[`aliked.py`](../pallax/nn/aliked.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/)、[`pipeline.py`](../pallax/pipeline.py) | LightGlue `match_pairs_gpu(batch_size=8)`、`ALIKED`/`SuperPoint` 批处理、`RoMaV2JAX` 批量编解码与匹配；`pallax.pipeline` 懒加载神经前端（经典 SIFT 启动不导入 Flax），NumPy `lexsort` 分层采样与整数哈希快速轨迹合并 |
| **全流水线异步 I/O 重叠与解码复用** | [`pipeline.py`](../pallax/pipeline.py)、[`undistort.py`](../pallax/geometry/undistort.py)、[`meshing.py`](../pallax/dense/meshing.py)、[`colmap.py`](../pallax/io/colmap.py) | Stage-1 解码 RGB 复用于 Stage-5 去畸变（尾桶复用避免重复编译）并通过 `shutil.copyfile` 复用 `sparse/0/points3D.{bin,ply}`；SQLite 写入与稀疏 SfM 重叠，稀疏/去畸变导出与 GPU MVS 重叠，稠密落盘与 GPU Poisson 重叠，无 GIL 的 C Qhull Delaunay 三角剖分与稠密 I/O 及 Poisson 并行重叠 |
| **KDA 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../pallax/kernels/mosaic/mvs.py)、[`mosaic/runtime.py`](../pallax/kernels/mosaic/runtime.py)、[`pallax/dense/mvs/`](../pallax/dense/mvs/) | 单 `LoweringSemantics.Lane` 核融合全部 `S` 源视角与双假设循环：`8×16` 二维 CTA + `plgpu.planar_snake` 蛇形 CTA 调度（32B L1 扇区合并 + 8 行垂向 Patch 复用）、32-bit 打包 SMEM 双边权重、8 字节对齐 `ld.global.nc.v2.u32` 四像素块、延迟几何一致性相机参数与坐标加载（0 溢出，严格 IEEE `mul+add` 边界一致）——A100 端到端 PatchMatch 较官方 COLMAP CUDA 快 **81.7×**（`0.144 s` vs `11.77 s`） |
| **零 cuSOLVER 极小求解器、全条带 FP64 散射与 SIFT 展开** | [`se3.py`](../pallax/geometry/se3.py)、[`pnp.py`](../pallax/geometry/pnp.py)、[`two_view/`](../pallax/geometry/two_view/)、[`bundle_adjustment/ceres.py`](../pallax/solvers/bundle_adjustment/ceres.py)、[`global_sfm/`](../pallax/solvers/global_sfm/)、[`sift.py`](../pallax/features/sift.py) | 寄存器展开 `solve_spd_small`（`LDL^T` 替代 5×5/6×6/9×9 cuSOLVER，单步快 **4.8×** 并直接融合进 XLA LM 循环）与精确 3×3 伴随逆 P3P Newton 润色；Householder QR + 3×3 Jacobi SVD（8 点 `E` **28.4×**、4 点 `H` **6.5×**）；Ceres BA 与 GLOMAP 全路径自适应条带 FP64 散射（`W_Vinv_gp` 单步快 **5.63×**），将 A100 增量 SfM 压至 **`0.366 s`**、全局 SfM 压至 **`0.203 s`**；显式 4 路比较选择消除 SIFT 4 宽行归约瓶颈 |
| **无矩阵 JVP/VJP 与 CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../pallax/solvers/bundle_adjustment/) | 消除 `(M, 2, 6)` 与 `(M, 2, 15)` 显式雅可比矩阵分配（峰值显存降约 7×），与 Cholesky 解误差 `< 1e-4 px`；同时支持 COLMAP 4.2 `caspar` GPU PCG 后端 |
| **4× 粗粒度分桶 + 多 GPU `jax.sharding` SPMD + Disk-LRU** | [`buckets.py`](../pallax/kernels/buckets.py)、[`distributed.py`](../pallax/kernels/distributed.py)、[`mvs/runner.py`](../pallax/dense/mvs/runner.py) | 4× 分桶最小化编译变体；多卡 `Mesh("data")` 自动分片 SIFT、匹配、验证、去畸变与 MVS；`cache_size_gb` 限制 500+ 视角稠密重建 RAM/VRAM 峰值 |

---

## 实测基准 1：A100 80GB 端到端对比官方 COLMAP 4.2.1 CUDA（Sceaux Castle）

硬件与软件环境：同一张空闲 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，64 核 CPU），隔离进程分别运行 **Pallax**（`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`，Pallas Mosaic GPU 与 NVIDIA CuTe DSL 双后端）与官方 **COLMAP 4.2.1 CUDA**（`pycolmap-cuda12==4.2.1`，`has_cuda=True`，SIFT / Matching / PatchMatch MVS 全部启用 CUDA）。

数据集与对齐参数：OpenMVG **Sceaux Castle**（`11 × 2832×2128` 实拍单反，`SIMPLE_RADIAL` 共享内参，`SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`，`MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`）。复现脚本：[`benchmarks/benchmark_vs_colmap.py`](../benchmarks/benchmark_vs_colmap.py)。

| 流水线阶段 | Pallax 新进程热盘（Mosaic Inc / Glob） | Pallax 稳态 Mosaic（Inc / Glob+Both） | Pallax 稳态 CuTe（Inc / Glob+Both） | 官方 COLMAP 4.2.1 CUDA（A100，3 次中位） | A100 稳态相对官方加速 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **特征提取（SIFT）** | 0.896 s / 0.903 s | 0.104 s / **0.103 s** *(最快 `0.094 s`)* | **0.103 s** / **0.103 s** *(最快 `0.095 s`)* | 1.068 s *(CUDA)* | **快 10.4×** |
| **匹配 + 几何验证** | 0.480 s / 0.485 s | 0.102 s / **0.093 s** *(最快 `0.088 s`)* | 0.098 s / **0.093 s** *(最快 `0.089 s`)* | 0.155 s *(CUDA)* | **快 1.67×** |
| **增量式 SfM（含 BA）** | 0.649 s / — | 0.383 s *(最快 `0.374 s`)* / — | **0.366 s** *(最快 `0.359 s`)* / — | 4.533 s *(Ceres C++)* | **快 12.4×** |
| **全局式 SfM（GLOMAP）** | — / 0.445 s | — / 0.234 s *(最快 `0.223 s`)* | — / **0.203 s** *(最快 `0.203 s`)* | 3.500 s *(GLOMAP C++)* | **快 17.2×** |
| **图像去畸变（解码复用 + 异步导出）** | 0.051 s / 0.046 s | 0.027 s / **0.024 s** *(最快 `0.021 s`)* | **0.024 s** / **0.024 s** | 0.770 s | **快 32.1×** |
| **PatchMatch MVS（8×16 2D CTA 64b Quad）** | 0.327 s / 0.321 s | 0.153 s / **0.144 s** *(最快 `0.142 s`)* | 0.147 s / **0.144 s** | 11.769 s *(CUDA)* | **快 81.7×** |
| **稠密点云融合（零拷贝 GPU 驻留）** | 0.082 s / 0.083 s | 0.026 s / **0.025 s** | **0.025 s** / **0.025 s** | 0.490 s | **快 19.6×** |
| **Poisson 网格化（3D cuFFT）** | 0.102 s / 0.116 s (+`0.105 s` Del) | 0.031 s / 0.035 s (+`0.162 s` Del) | **0.030 s** / 0.035 s (+`0.161 s` Del) | 6.871 s *(`num_threads=8` 最优)*† | **快 229×** *(较默认 `1,705×`)* |
| **端到端总耗时（Inc + 稠密 + Poisson）** | **3.15 s** *(含导入 `4.49 s`，冷启 `68.4 s`)* | **0.862 s** *(最快 `0.856 s`)* | **0.837 s** *(最快 `0.821 s`)* | **25.66 s** *(不含网格 `18.79 s`)*† | **快 30.7×** *(热盘 `8.15×` / 含导入 `5.71×`)* |
| **端到端总耗时（Global + 稠密 + 双网格）** | **3.14 s** *(含导入 `4.48 s`，Poisson+Del)* | **0.852 s** *(最快 `0.825 s`)* | **0.799 s** *(最快 `0.790 s`)* | **24.62 s** *(仅 Poisson，不含 Del)*† | **快 30.8×** *(热盘 `7.84×` / 含导入 `5.50×`)* |

### 计入启动/预热时间的全运行模式对比（A100 80GB，Sceaux Castle 端到端完整壁钟）

| 运行模式（均含磁盘完整读写） | Pallax Mosaic（Inc+P / Glob+Both） | Pallax CuTe（Inc+P / Glob+Both） | 相对 COLMAP 4.2.1 CUDA（`25.66 s` / `24.62 s`） |
| --- | :---: | :---: | :---: |
| **单次新进程（热盘可执行缓存，`run` 耗时）** | **`3.149 s`** / **`3.142 s`** *(27–28/28 命中)* | **`3.659 s`** / **`3.482 s`** *(27/27 命中)* | **快 7.0×–8.1×** *(相对默认 COLMAP 快 `19.2×–22.3×`)* |
| **单次新进程（热盘完整 Shell 壁钟，含 Python+JAX 导入）** | **`4.490 s`** / **`4.476 s`** *(禁用预分配 `3.84 s`)* | **`4.998 s`** / **`4.786 s`** *(最快 `4.777 s`)* | **快 5.1×–5.7×** *(相对默认 COLMAP 快 `14.0×–15.6×`)* |
| **多场景 `pallax batch`（5 场景单进程，含启动总壁钟）** | **`9.54 s`** 总计（均摊 **`1.91 s`/场景**，稳态 `0.84–0.89 s`） | **`9.43 s`** 总计（均摊 **`1.89 s`/场景**，稳态 `0.85 s`） | **快 13.4×–13.6×** *(对比 `5 × 25.66 s = 128.3 s`)* |
| **常驻 `pallax serve` + `--worker`（独立 Shell CLI 壁钟）** | **`1.014 s`** *(`0.964 s`)* / **`0.984 s`** *(`0.968 s`)* | **`0.977 s`** *(`0.970 s`)* / **`0.939 s`** *(`0.925 s`)* | **快 25.0×–26.3×** *(客户端零 JAX 导入)* |
| **进程内 `PallaxWorker` 稳态（5 次中位）** | **`0.866 s`** *(`0.859 s`)* / **`0.855 s`** *(`0.822 s`)* | **`0.863 s`** *(`0.846 s`)* / **`0.846 s`** *(`0.816 s`)* | **快 28.8×–29.7×** *(纯核稳态最快 `0.790 s` / `30.8×`)* |

> **† 关于官方 COLMAP `PoissonMeshing` 线程数的公平性说明**：在 64 核服务器上，`pycolmap.PoissonMeshingOptions(num_threads=-1)` 默认会触发 OpenMP 过订阅竞争，实测退化至 **`51.16 s`**（端到端总耗时 `70.17 s` Inc / `69.12 s` Global）。为确保绝对公平、不人为放大加速比，我们对 `num_threads ∈ {1, 4, 8, 16, 32}` 做了线程扫描（分别为 `10.77 s`、`7.12 s`、**`6.87 s`**、`7.41 s`、`8.83 s`），上表采用官方 COLMAP **最优 `num_threads=8`（`6.871 s`）** 作为基准（`benchmarks/benchmark_vs_colmap.py` 默认也已加入 `min(cpu_count, 8)` 保护）。即使完全扣除网格化阶段，Pallax 稳态耗时也比官方 COLMAP（`18.79 s` Inc / `17.75 s` Global）快 **23×–29×**，热盘新进程完整壁钟仍快 **3.8×–4.2×**；若对比默认 `num_threads=-1`，Pallax 稳态快 **83.8×–86.5×**、热盘完整壁钟快 **14.0×–15.6×**。

### 与官方 COLMAP 4.2.1 CUDA 位姿及稠密点云一致性（A100 80GB，Sim(3) 对齐）

| 重建方案 | 注册数 | 稀疏点数 / 重投影误差 | 平均旋转差（中位 / 最大） | ATE RMSE（相对场景半径） | 稠密点数 / 相对官方 F1@1% / F1@2% |
| --- | :---: | :---: | :---: | :---: | :---: |
| 官方 COLMAP 4.2.1 CUDA（Inc） | 11 / 11 | 4,037 / 0.741 px | 0.000°（参考） | 0.0000 | 50,350（参考，`R=3.814`） |
| 官方 COLMAP 4.2.1 CUDA（GLOMAP） | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` 增量式（CuTe / Mosaic `plgpu.mma`） | **11 / 11** | **5,503 / 5,543 (+36%–37%)** / **0.549 / 0.552 px** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,661–54,151** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP（CuTe / Mosaic `plgpu.mma`） | **11 / 11** | **5,371 / 5,350 (+35%–36%)** / **0.548 / 0.547 px** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,136–56,269** (`1.12×`) · **85.2% / 95.7%** |

> **双后端数值一致性与全 FP32 片上归约优势**：在 18 个 GPU 核上双后端输出一致至 `0.00e+00`–`3.25e-05`；在 `4096×4096` FP16 特征匹配中，Mosaic GPU 的 Ampere `plgpu.mma` 融合核在片上以全 FP32 累加器直接完成 Top-2 与交叉检验归约（避免 HBM 写回 FP16 截断，与精确 FP32 参考 **0/4096 失配**、`3.87e-07` 误差，较 CuTe `cuBLAS FP16` 截断路径精度高 **315×**），在 Sceaux Castle 上多重建 **+40** 个增量三维点（`5,543` vs `5,503`）并将全局重投影误差进一步压至 **`0.5467 px`**；CuTe 路径则与既往基准保持 10 位有效数字一致（`5,503` / `5,371`、`0.54903237 px`）。热盘可执行缓存、常驻 Worker 与批处理均与冷启动保持 100% 无损一致。

---

## 实测基准 2：A100 80GB 双 GPU 核后端互相印证与优化（Pallas Mosaic GPU vs NVIDIA CuTe DSL）

环境：同一张空闲 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，`jax[cuda13]==0.12.2`，`nvidia-cutlass-dsl==4.9.1`），分别通过隔离进程设置 `PALLAX_KERNEL_BACKEND=mosaic` 与 `PALLAX_KERNEL_BACKEND=cute` 实测。经过双向互证移植与 Pallas Mosaic GPU 官方进阶特性落地（单栅栏零填充 `Lane` 核、128-bit `vec4` 零 SMEM RoMa `local_corr`、Ampere 零溢出 `plgpu.mma` Split-N 融合核、`plgpu.planar_snake` 2D CTA 蛇形调度、64-bit `v2` + NR1 倒数 MSAC、零 cuSOLVER 展开 `LDL^T` 与全条带 FP64 散射），**Pallas Mosaic GPU 全部 18 核经 `ptxas` 验证 0 bytes spill，并在 17/18 个算子上持平或反超 CuTe DSL**，双后端稳态端到端均进入 `0.8 s` 区间。

### 1. Sceaux Castle 端到端 5 轮稳态对比（`Inc+Poisson` & `Global+Both`）

| 流程 / 指标 | Pallas Mosaic GPU（中位 / 最快） | NVIDIA CuTe DSL（中位 / 最快） | 备注 / 精度一致性 |
| --- | :---: | :---: | --- |
| **Inc+Poisson 特征提取（SIFT）** | `0.104 s` / **`0.094 s`** | **`0.103 s`** / `0.095 s` | 双后端持平（`descriptors` 0/11 字节差异） |
| **Inc+Poisson 特征匹配** | `0.031 s` / **`0.028 s`** | **`0.030 s`** / **`0.028 s`** | Global 最快 **`0.026 s`**（Mosaic） |
| **Inc+Poisson 几何验证** | `0.071 s` / `0.068 s` | **`0.068 s`** / **`0.061 s`** | Global 双后端持平 **`0.063 s`** |
| **Inc+Poisson 增量式 SfM（含 BA）** | `0.383 s` / `0.374 s` | **`0.366 s` / `0.359 s`** | 较上轮再降 **-4.2%**（全条带 `W_Vinv_gp` + 零 cuSOLVER PnP/5-DoF） |
| **Global+Both 全局式 SfM（GLOMAP）** | `0.234 s` / `0.223 s` | **`0.203 s` / `0.203 s`** | 较上轮再降 **-3.3%**（全条带 GLOMAP 散射） |
| **PatchMatch MVS（Global / Inc）** | **`0.144 s`** (`0.142 s`) / `0.153 s` | **`0.144 s`** / **`0.147 s`** | 双后端齐平 **`0.144 s`**（比官方快 **81.7×**） |
| **Inc+Poisson 端到端总耗时** | **`0.862 s`** / `0.856 s` | **`0.837 s` / `0.821 s`** | Mosaic 较上轮降 **-45 ms**（`0.907 → 0.862 s`）；热盘降 **-1.49 s**（`15.35 → 13.86 s`） |
| **Global+Both 端到端总耗时** | `0.852 s` / `0.825 s` | **`0.799 s` / `0.790 s`** | CuTe 首次突破 **`0.80 s`**（含 Poisson + Delaunay 双网格） |

### 2. 全 18 个 GPU 自定义核逐项微基准（A100 80GB，全输出叶子无 DCE 纯 GPU `fori_loop`）

| GPU 核函数 | 测试尺寸 | Mosaic GPU（现测 / `ptxas` 溢出） | CuTe DSL（现测） | 纯核 `M/C` | 相对误差 `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | **`0.0233 ms`** *(0 B)* | `0.0236 ms` | **0.99×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | **`0.0474 ms`** *(0 B)* | `0.0486 ms` | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | **`0.0172 ms`** *(0 B)* | `0.0173 ms` | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | **`0.0322 ms`** *(0 B, 原 `0.039`)* | `0.0334 ms` | **0.96×** | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | **`0.0134 ms`** *(0 B, 原 `0.020`)* | `0.0157 ms` | **0.85×** | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | **`0.0163 ms`** *(0 B, 原 `0.019`)* | `0.0171 ms` | **0.95×** | `0.00e+00` |
| `match_descriptors_top2`（FP32, `cross=T`） | `4096×4096×128` | **`0.3507 ms`** *(0 B)* | `0.3592 ms` | **0.98×** | `0.00e+00` |
| `match_descriptors_top2`（FP16 TC, `cross=T`） | `4096×4096×128` | **`0.0818 ms`** *(0 B, `plgpu.mma`)* | `0.1108 ms` | **0.74×** | `3.87e-07`† *(0/4096)* |
| `match_descriptors_top2`（FP16 TC, `cross=F`） | `4096×4096×128` | **`0.0487 ms`** *(0 B, `plgpu.mma`)* | `0.0763 ms` | **0.64×** | `3.87e-07`† *(0/4096)* |
| `match_descriptors_top2`（FP16 TC, `cross=T`） | `8192×8192×128` | **`0.2584 ms`** *(0 B, `plgpu.mma`)* | `0.3728 ms` | **0.69×** | — |
| `match_descriptors_top2`（FP16 TC, `cross=F`） | `8192×8192×128` | **`0.1457 ms`** *(0 B, `plgpu.mma`)* | `0.2552 ms` | **0.57×** | — |
| `pnp_msac_scores` | `1024×1024` | **`0.0176 ms`** *(0 B, 原 `0.021`)* | `0.0183 ms` *(原 `0.020`)* | **0.96×** | `0.00e+00` |
| `local_correlation_nhwc`（RoMa v2） | `2×64×64×128, r=3` | **`0.0739 ms`** *(0 B, 原 `0.090`)* | `0.0750 ms` | **0.99×** | `1.69e-07` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` | **`0.0414 ms`** *(0 B)* | `0.0425 ms` | **0.97×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | **`0.0334 ms`** *(0 B)* | **`0.0334 ms`** | **1.00×** | `2.38e-07` |
| `mvs_eval_cost_pair`（photo） | `532×400, S=8, k=4` | `0.4055 ms` *(0 B)* | **`0.3780 ms`** | `1.07×` | `3.25e-05` |
| `mvs_eval_cost_pair`（geom） | `532×400, S=8, k=4` | **`0.4283 ms`** *(0 B)* | `0.4343 ms` | **0.99×** | `3.15e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | **`0.0140 ms`** *(0 B, 原 `0.022`)* | `0.0146 ms` | **0.96×** | `1.63e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | **`0.0133 ms`** *(0 B, 原 `0.030`)* | `0.0134 ms` | **1.00×** | `1.68e-07` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.0112 ms`** *(0 B)* | `0.0126 ms` | **0.89×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.0110 ms`** *(0 B, 原 `0.012`)* | `0.0127 ms` | **0.87×** | `1.59e-07` |

> **† 精度与全叶子无 DCE 说明**：上表在 `jax.lax.fori_loop` 中累加全部非空输出叶子（消除 XLA 对交叉检验 `nn21` 或多输出元组的死代码消除）。对于 FP16 匹配，Mosaic GPU 的 Ampere `plgpu.mma` 核在片上以 FP32 累加器直接归约，与精确 FP32 矩阵乘参考的误差仅 **`3.87e-07`** 且 **`0/4096` 索引失配**；CuTe 的 `cuBLAS` FP16 路径受 `sim` FP16 HBM 截断影响存在 `1.22e-04` 量化误差（`11/4096` 近邻平局索引翻转）。所有 18 个 Mosaic GPU 核经 `MOSAIC_GPU_DUMP_PTXAS=1` 实测均为 **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**，且全部 `Lane` 核保持 `sm_75` 合法性（兼容 Turing T4）。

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

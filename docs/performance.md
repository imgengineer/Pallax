> **语言 / Language**: 简体中文（默认） | [English](en/performance.md) · [文档首页](README.md)

# 性能与基准测试

`pallax` 充分利用 JAX、Flax NNX 与 NVIDIA CUDA 原生特性——在同一张 **NVIDIA A100 80GB PCIe** GPU 上，经典端到端流程的每一个阶段均大幅快于官方 **COLMAP 4.2.1 CUDA**（稳态端到端快 **28.3×–30.1×**，即使冷进程热盘启动也快 **1.67×–1.89×**）。

---

## 核心 JAX-CUDA 加速架构

| 优化技术 | 对应模块 | 收益说明 |
| --- | --- | --- |
| **Pallas Mosaic GPU 自定义核函数**（`plgpu.kernel`） | [`pallax/kernels/mosaic/`](../pallax/kernels/mosaic/) | 替代 Triton 的现代化 CUDA 核（兼容 `sm_75`–`sm_120`）：2D 可分离高斯模糊、4 行寄存器分块 3D DoG 极值、Sampson/H/PnP MSAC 评分、Split-Row Top-2 匹配核、CASPAR Schur 核，以及 **Lane 语义 + 内联 PTX 单核融合 PatchMatch MVS**（`mosaic_mvs_eval_cost_pair`） |
| **NVIDIA CuTe DSL 核后端**（`cutlass.cute` + `cutlass.jax`） | [`pallax/kernels/cute/`](../pallax/kernels/cute/)、[`backend.py`](../pallax/kernels/backend.py) | 与 Mosaic GPU 对称的全 18 算子 **CuTe DSL** 后端（`sm_80+`，零改动通过 `PALLAX_KERNEL_BACKEND=cute` 或 `with pallax.kernel_backend("cute"):` 切换，完整支持 `jax.jit` / `jax.vmap` / CUDA Graph / AD 与 CPU 安全回退）：显式行主序零 Bank 冲突 SMEM、寄存器 Top-4 与 5 路解耦 MLP 64-bit Quad PatchMatch MVS、Warp 蝴蝶归约 Top-2 匹配与单栅栏 CASPAR 块归约 |
| **编译期与运行时调优**（`pallax_jit`） | [`compilation.py`](../pallax/kernels/compilation.py)、[`runtime.py`](../pallax/kernels/runtime.py) | 在非 cuBLAS GPU 热路径禁用 XLA 自动调优（`xla_gpu_autotune_level=0`）并自动暂停冷追踪 GC（`paused_gc`），支持嵌套 `jit`/`vmap`/`grad` 自动剥离选项与固定内存分片（`pinned_host_sharding`） |
| **融合 SDPA 注意力**（`jax.nn.dot_product_attention`） | [`runtime.py`](../pallax/kernels/runtime.py)、[`dino.py`](../pallax/nn/dino.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/) | 原生 `(B, T, N, H)` 布局省去每层 4 次张量转置；Ampere+ 自动启用 cuDNN FlashAttention，Turing/CPU 自动使用 XLA SDPA |
| **神经前端真 Batch 化与向量化后处理** | [`superpoint.py`](../pallax/nn/superpoint.py)、[`aliked.py`](../pallax/nn/aliked.py)、[`lightglue.py`](../pallax/nn/lightglue.py)、[`romav2/`](../pallax/nn/romav2/)、[`pipeline.py`](../pallax/pipeline.py) | LightGlue `match_pairs_gpu(batch_size=8)`、`ALIKED`/`SuperPoint` 批处理、`RoMaV2JAX` 批量编解码与匹配、NumPy `lexsort` 分层采样与整数哈希快速轨迹合并 |
| **全流水线异步 I/O 重叠与解码复用** | [`pipeline.py`](../pallax/pipeline.py)、[`undistort.py`](../pallax/geometry/undistort.py)、[`meshing.py`](../pallax/dense/meshing.py)、[`colmap.py`](../pallax/io/colmap.py) | Stage-1 解码 RGB 复用于 Stage-5 去畸变并通过 `shutil.copyfile` 复用 `sparse/0/points3D.{bin,ply}`；SQLite 写入与稀疏 SfM 重叠，稀疏/去畸变导出与 GPU MVS 重叠，稠密落盘与 GPU Poisson 重叠，无 GIL 的 C Qhull Delaunay 三角剖分与稠密 I/O 及 Poisson 并行重叠；Delaunay 射线可见性与近邻查表全 GPU 化 + Poisson 原生 FP32 预处理 |
| **KDA 8×16 2D CTA 64-bit Quad PatchMatch MVS** | [`mosaic/mvs.py`](../pallax/kernels/mosaic/mvs.py)、[`mosaic/runtime.py`](../pallax/kernels/mosaic/runtime.py)、[`pallax/dense/mvs/`](../pallax/dense/mvs/) | 单 `LoweringSemantics.Lane` 核融合全部 `S` 源视角与双假设循环：`8×16` 二维 CTA（32B L1 扇区合并 + 8 行垂向 Patch 复用）、32-bit 打包 SMEM 双边权重、8 字节对齐 `ld.global.nc.v2.u32` 四像素块、延迟几何一致性相机参数加载（0 溢出，严格 IEEE `mul+add` 边界一致）——A100 端到端 PatchMatch 较官方 COLMAP CUDA 快 **80.6×**（`0.146 s` vs `11.77 s`） |
| **极小求解器、条带 FP64 散射与 SIFT 展开** | [`two_view/`](../pallax/geometry/two_view/)、[`bundle_adjustment/ceres.py`](../pallax/solvers/bundle_adjustment/ceres.py)、[`global_sfm/`](../pallax/solvers/global_sfm/)、[`sfm/`](../pallax/solvers/sfm/)、[`sift.py`](../pallax/features/sift.py)、[`fusion.py`](../pallax/dense/fusion.py) | Householder QR 零空间 + 3×3 单边 Jacobi SVD（8 点 `E` **28.4×**、4 点 `H` **6.5×**）+ GPU Wave-1 缓存；BA 与 GLOMAP 自适应条带 FP64 融合散射 + CSR/`bincount` 向量化 SfM（A100 增量 `-18%` / 全局 `-20%`）；显式 4 路比较选择消除 SIFT 4 宽行归约发射瓶颈（A100 SIFT `-19%`）；Ampere+ `Precision.HIGHEST` 与 `warpgroup_barrier` 保护 |
| **无矩阵 JVP/VJP 与 CASPAR Schur-PCG BA** | [`pallax/solvers/bundle_adjustment/`](../pallax/solvers/bundle_adjustment/) | 消除 `(M, 2, 6)` 与 `(M, 2, 15)` 显式雅可比矩阵分配（峰值显存降约 7×），与 Cholesky 解误差 `< 1e-4 px`；同时支持 COLMAP 4.2 `caspar` GPU PCG 后端 |
| **4× 粗粒度分桶 + XLA 与 `.jaxaot` 缓存** | [`buckets.py`](../pallax/kernels/buckets.py)、[`aot_cache.py`](../pallax/kernels/aot_cache.py) | A100 新进程热盘启动（Mosaic Inc **`15.35 s`** / Global+Both **`13.02 s`**）比官方 C++ COLMAP 4.2.1 CUDA（`25.66 s` 调优 / `70.17 s` 默认）快 **1.67×–1.89×**（相对默认快 **4.57×–5.31×**），`.jaxaot` 反序列化仅需 `4.0 ms` |
| **多 GPU `jax.sharding` SPMD** | [`distributed.py`](../pallax/kernels/distributed.py) | 在多卡 `Mesh("data")` 上自动分片 SIFT、匹配、验证、去畸变与 MVS |
| **Disk-LRU 流式缓存** | [`mvs/runner.py`](../pallax/dense/mvs/runner.py)、[`fusion.py`](../pallax/dense/fusion.py) | `MVSConfig.cache_size_gb` / `FusionConfig.cache_size_gb` 限制 500+ 视角稠密重建的 RAM/VRAM 峰值 |

---

## 实测基准 1：A100 80GB 端到端对比官方 COLMAP 4.2.1 CUDA（Sceaux Castle）

硬件与软件环境：同一张空闲 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，64 核 CPU），隔离进程分别运行 **Pallax**（`jax[cuda13]==0.12.2` + `nvidia-cutlass-dsl==4.9.1`，Pallas Mosaic GPU 与 NVIDIA CuTe DSL 双后端）与官方 **COLMAP 4.2.1 CUDA**（`pycolmap-cuda12==4.2.1`，`has_cuda=True`，SIFT / Matching / PatchMatch MVS 全部启用 CUDA）。

数据集与对齐参数：OpenMVG **Sceaux Castle**（`11 × 2832×2128` 实拍单反，`SIMPLE_RADIAL` 共享内参，`SIFT max_image_size=1200, num_octaves=4, max_num_features=4096`，`MVS max_image_size=480, num_src_images=5, window_radius=2, window_step=2, num_iterations=5, geom_consistency=True`）。复现脚本：[`benchmarks/benchmark_vs_colmap.py`](../benchmarks/benchmark_vs_colmap.py)。

| 流水线阶段 | Pallax 热盘（Mosaic Inc / Glob） | Pallax 稳态 Mosaic（Inc / Glob+Both） | Pallax 稳态 CuTe（Inc / Glob+Both） | 官方 COLMAP 4.2.1 CUDA（A100，3 次中位） | A100 稳态相对官方加速 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **特征提取（SIFT）** | 3.29 s / 3.26 s | **0.104 s** / 0.107 s | **0.104 s** / 0.105 s *(最快 `0.098 s`)* | 1.068 s *(CUDA)* | **快 10.3×** |
| **匹配 + 几何验证** | 5.09 s / 4.99 s | 0.096 s / 0.100 s | **0.093 s** / 0.098 s *(最快 `0.091 s`)* | 0.155 s *(CUDA)* | **快 1.67×** |
| **增量式 SfM（含 BA）** | 3.82 s / — | 0.392 s *(最快 `0.382 s`)* / — | **0.382 s** *(最快 `0.376 s`)* / — | 4.533 s *(Ceres C++)* | **快 11.9×** |
| **全局式 SfM（GLOMAP）** | — / 1.45 s | — / 0.215 s *(最快 `0.211 s`)* | — / **0.210 s** *(最快 `0.208 s`)* | 3.500 s *(GLOMAP C++)* | **快 16.7×** |
| **图像去畸变（解码复用 + 异步导出）** | 0.34 s / 0.29 s | **0.025 s** / **0.025 s** | **0.025 s** / 0.029 s | 0.770 s | **快 30.8×** |
| **PatchMatch MVS（8×16 2D CTA 64b Quad）** | 1.76 s / 1.72 s | 0.150 s / **0.146 s** *(最快 `0.143 s`)* | **0.146 s** / 0.147 s *(最快 `0.143 s`)* | 11.769 s *(CUDA)* | **快 80.6×** |
| **稠密点云融合（零拷贝 GPU 驻留）** | 0.51 s / 0.51 s | 0.026 s / **0.025 s** | 0.026 s / 0.026 s | 0.490 s | **快 19.6×** |
| **Poisson 网格化（3D cuFFT）** | 0.53 s / 0.58 s (+`0.22 s` Del) | **0.031 s** / 0.034 s (+`0.164 s` Del) | 0.032 s / 0.034 s (+`0.164 s` Del) | 6.871 s *(`num_threads=8` 最优)*† | **快 222×** *(较默认 `1,650×`)* |
| **端到端总耗时（Inc + 稠密 + Poisson）** | **15.35 s** *(冷启 `67.80 s`)* | **0.907 s** *(最快 `0.871 s`)* | **0.853 s** *(最快 `0.837 s`)* | **25.66 s** *(不含网格 `18.79 s`)*† | **快 30.1×** *(热盘 `1.67×`)* |
| **端到端总耗时（Global + 稠密 + 双网格）** | **13.02 s** *(含 Poisson+Del)* | **0.828 s** *(最快 `0.821 s`)* | **0.870 s** *(最快 `0.828 s`)* | **24.62 s** *(仅 Poisson，不含 Del)*† | **快 29.7×** *(热盘 `1.89×`)* |

> **† 关于官方 COLMAP `PoissonMeshing` 线程数的公平性说明**：在 64 核服务器上，`pycolmap.PoissonMeshingOptions(num_threads=-1)` 默认会触发 OpenMP 过订阅竞争，实测退化至 **`51.16 s`**（端到端总耗时 `70.17 s` Inc / `69.12 s` Global）。为确保绝对公平、不人为放大加速比，我们对 `num_threads ∈ {1, 4, 8, 16, 32}` 做了线程扫描（分别为 `10.77 s`、`7.12 s`、**`6.87 s`**、`7.41 s`、`8.83 s`），上表采用官方 COLMAP **最优 `num_threads=8`（`6.871 s`）** 作为基准（`benchmarks/benchmark_vs_colmap.py` 默认也已加入 `min(cpu_count, 8)` 保护）。即使完全扣除网格化阶段，Pallax 稳态耗时也比官方 COLMAP（`18.79 s` Inc / `17.75 s` Global）快 **22×–27×**；若对比默认 `num_threads=-1`，Pallax 稳态快 **82.3×**、热盘启动快 **4.57×–5.31×**。

### 与官方 COLMAP 4.2.1 CUDA 位姿及稠密点云一致性（A100 80GB，Sim(3) 对齐）

| 重建方案 | 注册数 | 稀疏点数 / 重投影误差 | 平均旋转差（中位 / 最大） | ATE RMSE（相对场景半径） | 稠密点数 / 相对官方 F1@1% / F1@2% |
| --- | :---: | :---: | :---: | :---: | :---: |
| 官方 COLMAP 4.2.1 CUDA（Inc） | 11 / 11 | 4,037 / 0.741 px | 0.000°（参考） | 0.0000 | 50,350（参考，`R=3.814`） |
| 官方 COLMAP 4.2.1 CUDA（GLOMAP） | 11 / 11 | 3,955 / 0.764 px | — | — | — |
| `Pallax` 增量式（Mosaic / CuTe） | **11 / 11** | **5,503 (+36%)** / **0.549 px (-26%)** | **0.146°** (`0.131°` / `0.287°`) | **0.00664** (`0.17%R`) | **53,663** (`1.07×`) · **84.8% / 95.6%** |
| `Pallax` GLOMAP（Mosaic / CuTe） | **11 / 11** | **5,371 (+36%)** / **0.548 px (-28%)** | **0.141°** (`0.124°` / `0.281°`) | **0.00670** (`0.18%R`) | **56,180** (`1.12×`) · **85.2% / 95.7%** |

> **双后端数值一致性**：Pallas Mosaic GPU 与 NVIDIA CuTe DSL 在 Sceaux Castle 上的稀疏点数量完全一致（Inc `5,503` / Global `5,371`），平均重投影误差一致至 8 位有效数字（`0.54903237 px` vs `0.54903236 px`，差 `< 10⁻⁸ px`），与官方 COLMAP 的 Sim(3) 位姿差一致至 5 位有效数字（`0.146°` / `0.00664`），稠密点云 F1@2% 均达 **`95.6%–95.75%`**。

---

## 实测基准 2：A100 80GB 双 GPU 核后端互相印证与优化（Pallas Mosaic GPU vs NVIDIA CuTe DSL）

环境：同一张 **NVIDIA A100 80GB PCIe**（`sm_80`，CUDA 13.5，`jax[cuda13]==0.12.2`，`nvidia-cutlass-dsl==4.9.1`），分别通过隔离进程设置 `PALLAX_KERNEL_BACKEND=mosaic` 与 `PALLAX_KERNEL_BACKEND=cute` 实测。经过双后端互相印证与反向移植（CuTe → Mosaic `LoweringSemantics.Lane` 零填充与片上 Warp 归约；Mosaic → CuTe SFU `ex2`/`rcp`/`rsqrt`、1.15 KB SMEM Warp-per-Keypoint 直方图、2-way/4-way ILP 与寄存器预载），两个独立编译器栈在所有 18 个 GPU 核上均实现显著提速与 `10⁻⁷–10⁻⁵` 数值一致。

### 1. Sceaux Castle 端到端 5 轮稳态对比（`Inc+Poisson` & `Global+Both`）

| 流程 / 指标 | Pallas Mosaic GPU（中位 / 最快） | NVIDIA CuTe DSL（中位 / 最快） | 备注 / 精度一致性 |
| --- | :---: | :---: | --- |
| **Inc+Poisson 特征提取（SIFT）** | **`0.104 s`** / `0.102 s` | **`0.104 s`** / **`0.101 s`** | 双后端持平（Global 最快 `0.098 s`） |
| **Inc+Poisson 特征匹配** | **`0.029 s` / `0.028 s`** | **`0.029 s` / `0.028 s`** | Mosaic 经 Lane 归约提速 **33%**（`0.043 → 0.029 s`） |
| **Inc+Poisson 几何验证** | `0.067 s` / `0.064 s` | **`0.064 s` / `0.063 s`** | CuTe 略快 ~4% |
| **Inc+Poisson 增量式 SfM（含 BA）** | `0.392 s` / `0.382 s` | **`0.382 s` / `0.376 s`** | CuTe 快 **2%–3%** |
| **Inc+Poisson PatchMatch MVS** | `0.150 s` / **`0.144 s`** | **`0.146 s`** / `0.145 s` | 双后端齐平 ~`0.145 s`（比官方快 **80.6×**） |
| **Inc+Poisson 端到端总耗时** | `0.907 s` / `0.871 s` | **`0.853 s` / `0.837 s`** | 均 `11/11` 注册、`5,503` 点、**`0.54903237 px`** 重投影（差 `3×10⁻⁹ px`） |
| **Global+Both 端到端总耗时** | **`0.828 s` / `0.821 s`** | `0.870 s` / `0.828 s` | 均 `11/11` 注册、`5,371` 点、**`0.54781992 px`** 重投影（差 `4×10⁻⁹ px`） |

### 2. 全 18 个 GPU 自定义核逐项微基准（A100 80GB，纯 GPU `fori_loop` 稳态核耗时）

| GPU 核函数 | 测试尺寸 | Mosaic GPU（优化前 → 后） | CuTe DSL（优化前 → 后） | 纯核 `M/C` | 相对误差 `M-C` |
| --- | --- | :---: | :---: | :---: | :---: |
| `sift_separable_blur_2d` | `900×1200` | `0.055 →` **`0.023 ms`** | `0.042 →` **`0.023 ms`** | **0.98×** | `0.00e+00` |
| `sift_dog_extrema_3d` | `5×900×1200` | `0.089 →` **`0.047 ms`** | `0.055 →` **`0.048 ms`** | **0.98×** | `0.00e+00` |
| `sift_orientation_hist_peaks` | `4096×81` | `0.093 →` **`0.017 ms`** | `0.111 →` **`0.017 ms`** | **1.00×** | `1.52e-07` |
| `sift_descriptor_hist_128` | `256×4096` | `0.039 ms` | **`0.033 ms`** | `1.17×` | `0.00e+00` |
| `sampson_msac_scores` | `1024×1024` | `0.020 ms` | **`0.016 ms`** | `1.25×` | `2.12e-07` |
| `homography_msac_scores` | `1024×1024` | `0.019 ms` | **`0.018 ms`** | `1.06×` | `0.00e+00` |
| `match_descriptors_top2`（FP32） | `4096×4096×128` | `0.362 →` **`0.306 ms`** | `0.392 →` **`0.304 ms`** | **1.01×** | `0.00e+00` |
| `match_descriptors_top2`（FP16 TC） | `4096×4096×128` | `0.274 →` **`0.077 ms`** | `0.161 →` **`0.076 ms`** | **1.02×** | `0.00e+00` |
| `pnp_msac_scores` | `1024×1024` | `0.021 ms` | **`0.020 ms`** | `1.08×` | `1.06e-07` |
| `local_correlation_nhwc`（RoMa v2） | `2×64×64×128, r=3` | `0.361 →` **`0.090 ms`** | `0.138 →` **`0.075 ms`** | `1.20×` | `9.45e-08` |
| `mvs_precompute_ref_bilateral` | `532×800, r=2` | `0.128 →` **`0.042 ms`** | `0.053 →` **`0.042 ms`** | **1.00×** | `0.00e+00` |
| `mvs_propagate_planes_8nb` | `2×532×400` | `0.134 →` **`0.033 ms`** | `0.042 →` **`0.033 ms`** | **0.99×** | `2.38e-07` |
| `mvs_eval_cost_pair`（photo） | `532×400, S=8, k=4` | `0.457 →` **`0.409 ms`** | `0.408 →` **`0.378 ms`** | `1.08×` | `3.38e-05` |
| `mvs_eval_cost_pair`（geom） | `532×400, S=8, k=4` | `0.444 →` **`0.421 ms`** | `0.480 →` **`0.434 ms`** | **0.97×** | `2.95e-05` |
| `caspar_tiled_bc_linearize` | `102.4k obs` | `0.022 ms` | **`0.015 ms`** | `1.49×` | `3.61e-07` |
| `caspar_tiled_schur_precond` | `102.4k obs` | `0.030 ms` | **`0.014 ms`** | `2.19×` | `9.83e-08` |
| `caspar_tiled_schur_fwd` | `102.4k obs` | **`0.011 ms`** | `0.012 ms` | **0.91×** | `0.00e+00` |
| `caspar_tiled_schur_bwd` | `102.4k obs` | **`0.012 ms`** | `0.013 ms` | **0.91×** | `1.50e-07` |

> **关键发现**：双后端互相印证带来了双向加速——Mosaic GPU 在 `local_correlation_nhwc`（**4.0×**）、`mvs_propagate`（**4.1×**）、`match_top2 FP16 TC`（**3.6×**，单次 Python 调度 `0.274 → 0.112 ms`）、`mvs_precompute`（**3.0×**）与 `sift_dog_extrema_3d`（**1.9×**）上全面追平 CuTe（且全部通过 `sm_75` 合法性校验，同步惠及 Turing GPU）；CuTe DSL 则在 `sift_orientation_hist_peaks`（**2×+**）、`local_correlation_nhwc`（**1.84×**）、`match_top2 FP16 TC`（**1.45–2.1×**）、`mvs_precompute`（**1.26×**）与 `mvs_eval_cost_pair`（**1.08–1.11×**）上进一步突破，共同将 A100 Sceaux Castle 端到端中位耗时压至 **Inc+Poisson `0.853 s`（最快 `0.837 s`）** 与 **Global+Both `0.828 s`（最快 `0.821 s`）**。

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
- 在 15–16 GB 显存的 GPU（如 T4）上跑神经前端或稠密 MVS 时，设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
- 在 Turing T4 上保持 `RoMaV2Config.use_fp16_tc=False`（24 层 DINOv3 ViT-L 实测 FP32 比 FP16-TC **快 1.65×**：`329.6 ms/pair` vs `543.6 ms/pair`）。
- 固定复用 `PALLAX_XLA_CACHE_DIR` 持久化缓存目录，必要时配合 `pallax export-aot` 生成 `.jaxaot` 缓存包。
- 视角超过 200 张时，设置 `--mvs.cache_size_gb 4.0 --fusion.cache_size_gb 4.0` 开启 Disk-LRU 流式缓存。

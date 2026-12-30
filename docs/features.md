> **语言 / Language**: 简体中文（默认） | [English](en/features.md) · [文档首页](README.md)

# 特征提取与匹配

`pallax` 同时支持经典 GPU SIFT 流程与纯 JAX / Flax NNX 预训练深度学习前端（**零 PyTorch / ONNX Runtime 依赖**），通过 `PipelineConfig` 预设、点分 CLI 参数或 `pallax.api.extract_features` / `match_features` 灵活切换。

---

## 特征提取器选型

| 类型 / 配置 | 关键点 | 描述子 | 权重来源 | 适用场景 |
| --- | --- | --- | --- | --- |
| `SIFT` *（默认）* | DoG 亚像素 | 128 维 RootSIFT（`root_sift=True`）或 L2 `uint8` | 无需下载 | 常规室外/建筑，最快，与官方 DB 原生对齐 |
| `SIFT` + `--preset white_wall` | 2× 上采样 + 网格配额 | 128 维 RootSIFT | 无需下载 | 带微弱纹理的浅色墙面/室内 |
| `ALIKED`（`aliked-n16rot` / `aliked-n32`） | 可变形 DKD | 128 维带符号 `float32` | 自动下载 `aliked-*.pth` | 快速学习型特征，视角与旋转鲁棒性强 |
| `SUPERPOINT` | VGG + dustbin NMS | 256 维带符号 `float32` | `ETH-CVG/lightglue_superpoint` | 室内角点、跨光照匹配 |
| `DINOV2` / `DINOV3` | SIFT/ALIKED 或 `dense_grid` | ViT Patch 描述子 | HF safetensors（DINOv3 需 `HF_TOKEN`） | 语义检索、描述子消融实验 |
| `SIFT+DINO` / `ALIKED+DINO`（`hybrid`） | 亚像素局部关键点 | `[sqrt(1-w)*local, sqrt(w)*DINO]` | HF safetensors | 几何 + 语义混合描述子 |
| `RoMa v2`（`--preset romav2_dino`） | 稠密 3 尺度 Warp 融合轨迹 | `DINOv3 ViT-L` + `VGG19_BN` | 自动下载 `romav2.0.1.pt` | **极难白墙、大视角差、弱纹理室内首选** |

### 域尺度池化（DSP-SIFT）

设置 `--sift.domain_size_pooling 1`（或 `SiftConfig(domain_size_pooling=True)`），会在多尺度扰动下池化梯度描述子（`dsp_min_scale`、`dsp_max_scale`、`dsp_num_scales`），提高尺度变化与重复纹理下的匹配召回率。

### 白墙增强 SIFT 预设（`SiftConfig.white_wall_preset()` / `--preset white_wall`）

开启后自动设置：
- `first_octave = -1`（2× 图像上采样）
- `peak_threshold = 0.0022`（大幅提升对微弱乳胶漆/石膏颗粒的敏感度）
- `keep_mode = "spatial_grid"`（`16×12` 分区配额，避免强纹理家具抢光全部特征点预算）
- `max_num_features = 8192`

---

## DINOv2 / DINOv3 模型预设与四种模式

核心实现在 [`pallax/nn/dino.py`](../pallax/nn/dino.py)（基于统一 `jax.lax.scan` ViT + 融合 SDPA 注意力，支持 DINOv3 2D axial box RoPE + register tokens 及 DINOv2 绝对位置编码双三次插值）。

### 内置 `DINO_MODEL_PRESETS`

| 预设别名 | HuggingFace Repo ID | 是否需要 `HF_TOKEN` |
| --- | --- | --- |
| `dinov3-vits16` | `facebook/dinov3-vits16-pretrain-lvd1689m` | 是 |
| `dinov3-vitb16` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 是 |
| `dinov3-vitl16` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | 是 |
| `dinov3-vith16plus` | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | 是 |
| `dinov2-vits14` / `dinov2-vits14-reg` | `facebook/dinov2-with-registers-small` | 否 |
| `dinov2-vitb14` / `dinov2-vitb14-reg` | `facebook/dinov2-with-registers-base` | 否 |
| `dinov2-vitl14` / `dinov2-vitl14-reg` | `facebook/dinov2-with-registers-large` | 否 |
| `dinov2-small` | `facebook/dinov2-small` | 否 |
| `dinov2-base` | `facebook/dinov2-base` | 否 |

此外也可以直接传递任意 HuggingFace repo ID 或包含 `config.json` + `.safetensors` 的本地目录路径。

### 四种接入模式（`DINOConfig.mode` / `--dino.mode`）

1. **`retrieval`（全局图像检索）**：输出 L2 归一化全局描述子 `[CLS, mean(patch)]`，用于 Top-K 图像对检索与回环检测，无需训练词汇树 K-Means。
2. **`hybrid`（混合局部描述子）**：保留 SIFT/ALIKED 亚像素关键点，将局部描述子与双线性采样 DINO 描述子加权拼接：`L2_norm([sqrt(1-w)*local, sqrt(w)*dino])`。
3. **`dino_only`（纯 DINO 局部描述子）**：使用 SIFT/ALIKED 关键点位置，仅以 DINO patch 向量作为描述子。
4. **`dense_grid`（无检测器显著性网格）**：无需传统检测器，直接按 DINO 局部显著性网格采点与提取描述子。

> **白墙场景实战结论**：裸 DINOv3 patch 描述子在光滑白墙上的局部区分度弱于 SIFT/LightGlue；**真正发挥 DINOv3 威力的方式**是将其用作**全局配对检索**，并搭配 **`RoMa v2` 稠密几何细化**（`--preset romav2_dino`）——在 ETH3D `terrace` 白墙实测中覆盖率达 `83.05%`–`93.00%`，详见 [性能与基准测试](performance.md)。

---

## 特征匹配器与配对策略

### 匹配器类型（`MatchConfig.matcher_type` / `ALIKEDLightGlueConfig.matcher`）

| 匹配器 | 搭配提取器 | 实现机制 |
| --- | --- | --- |
| `bruteforce` *（默认）* | `SIFT`、`ALIKED`、`DINO*` | GPU cuBLAS SGEMM / Mosaic Top-2 核 + Ratio Test + 双向互检 |
| `sift_lightglue` | `SIFT` | 纯 Flax NNX 预训练 `sift_lightglue.pth`（输入含 `x, y, scale, ori`，`jax.vmap` 分批） |
| `aliked_lightglue` | `ALIKED`（`n16rot`/`n32`） | 纯 Flax NNX 预训练 `aliked_lightglue.pth`（`jax.vmap` 分批） |
| `superpoint_lightglue` | `SUPERPOINT` | 纯 Flax NNX 预训练 `ETH-CVG/lightglue_superpoint`（`jax.vmap` 分批） |
| `romav2` | `RoMa v2` | 稠密三阶段匹配（`DINOv3 ViT-L` + MV `ViT-B` + `DPTHead` + `VGG19_BN` + `ConvRefiners`）+ 分层采样 + `1.5 px` 轨迹合并 |

### 配对策略（`MatchConfig.mode` / `--match.mode`）

| 模式 | 适用场景 | 常用选项 |
| --- | --- | --- |
| `exhaustive` | `< 200` 张无序照片 | `--match.chunk_size` |
| `sequential` | 视频帧 / 连续步行拍摄 | `--match.sequential_overlap`、`--match.quadratic_overlap`、`--match.loop_detection` |
| `vocab_tree` | 大规模无序照片集 | `--match.vocab_tree_num_neighbors`、`--match.vocab_tree_path`（兼容 `.npz`、`CVT1` 与 **FAISS `IxFI`/`IxF2`**） |
| `spatial` | 带 GPS/位姿先验的数据 | `--match.spatial_max_num_neighbors`、`--match.spatial_max_distance` |
| `dino`（配合 `dino.enabled=True`） | 零训练全局检索配对 | `--dino.retrieval_num_neighbors`、`--dino.max_image_size` |

---

## 双视图几何验证

所有匹配器默认通过统一分桶的批量 GPU MSAC-RANSAC（[`pallax/geometry/two_view/batch_verify.py`](../pallax/geometry/two_view/batch_verify.py)）完成验证：
- **已标定本质矩阵 `E`**：精确 GPU **5 点 Nistér**（`--two_view.essential_solver 5pt`）或 8 点（`8pt`），默认 `auto`
- **未标定基础矩阵 `F`**：7 点 F
- **平面/全景单应 `H`**：4 点 H + 水印检测
- **精化**：LO-RANSAC + 5 自由度 Sampson LM + 可选 `--match.guided_matching 1`

---

## 推荐一键预设（`pallax reconstruct --preset` / `PipelineConfig.from_preset`）

| 预设名 | 组合配置 | 适用场景 |
| --- | --- | --- |
| `white_wall` | 白墙增强 SIFT + DINOv3 检索 | 希望快速跑通、免下载大模型的浅色墙面室内 |
| `aliked_lg` | 预训练 `ALIKED-N16ROT` + `LightGlue` | 纹理正常的室外/室内学习型快速方案 |
| `sift_lg` | 白墙增强 SIFT + `SIFT-LightGlue` | 保留经典 SIFT 关键点同时提升匹配召回 |
| `splg_dino` | 低阈值 `SuperPoint`（`0.0005`）+ `LightGlue` + DINOv3 检索 | 弱光、重复结构较多的室内场景 |
| `romav2_dino` | `RoMa v2`（`fast`, `512×512`）+ 零开销 DINOv3 ViT-L 检索 + `1.5 px` 轨迹合并 | **白墙/弱纹理/大视角差最高覆盖率方案** |

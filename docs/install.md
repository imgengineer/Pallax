> **语言 / Language**: 简体中文（默认） | [English](en/install.md) · [文档首页](README.md)

# 安装指南

`pallax` 是纯 Python JAX / Flax NNX 包，不依赖 PyTorch 或 ONNX Runtime。支持 NVIDIA GPU（Turing `sm_75` 至 Hopper/Blackwell `sm_90a`/`sm_100a`/`sm_120`），在没有 GPU 时也可自动回退到 XLA CPU 执行（适合单测、CLI 校验和稀疏模型后处理）。

---

## 环境要求

- **Python**：`>=3.12`
- **核心依赖**（见 [`pyproject.toml`](../pyproject.toml)）：`jax>=0.11.0`、`flax>=0.12.0`、`flatbuffers>=25.0`、`grain>=0.2.19`、`opencv-python-headless>=4.10`、`numpy>=2.0`、`scipy>=1.14`、`pillow>=11.0`
- **NVIDIA GPU（可选）**：CUDA 13（`jax[cuda13]>=0.11.0`）或 CUDA 12（`jax[cuda12]>=0.11.0`）；Ampere `sm_80+` GPU 可选安装 NVIDIA CuTe DSL（`cute-cu13` / `cute-cu12`，依赖 `nvidia-cutlass-dsl>=4.3.0`）
- **开发测试**：`pytest>=8.0`、`optax>=0.2.0`、`ruff>=0.8`

---

## 从源码安装

### 使用 `pip` 安装

```bash
git clone https://github.com/imgengineer/Pallax.git
cd Pallax

# NVIDIA CUDA 13（推荐）
pip install -e ".[cuda13,dev]"

# NVIDIA CUDA 13 + 可选 NVIDIA CuTe DSL 核后端（Ampere sm_80+）
pip install -e ".[cuda13,cute-cu13,dev]"

# NVIDIA CUDA 12（可追加 cute-cu12 启用 CuTe DSL）
pip install -e ".[cuda12,dev]"

# 仅 CPU（本地开发、模型工具与离线单测）
pip install -e ".[dev]"
```

### 使用 `uv` 隔离安装

```bash
git clone https://github.com/imgengineer/Pallax.git
cd Pallax

uv venv --python 3.12
# GPU (CUDA 13 + CuTe DSL)
uv pip install -e ".[cuda13,cute-cu13,dev]"
# 或 CPU-only
uv pip install -e ".[dev]"
```

---

## 常用运行环境变量

| 环境变量 | 推荐值 | 作用说明 |
| --- | --- | --- |
| `PALLAX_KERNEL_BACKEND` | `auto` / `mosaic` / `cute` / `xla` | 选择 GPU 自定义核后端：`auto` 默认使用 Pallas Mosaic GPU，`cute` 启用 NVIDIA CuTe DSL 后端（`sm_80+`，不可用时自动安全回退 XLA），`xla` 强制纯 XLA；也可在代码中通过 `with pallax.kernel_backend("cute"):` 局部切换 |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` | 避免 JAX 启动时预占 75–90% 显存；在 15–16 GB 显存卡或多任务共享 GPU 上强烈推荐开启 |
| `PALLAX_XLA_CACHE_DIR` | `~/.cache/pallax_xla` | XLA 编译产物与 autotune 持久化磁盘缓存，显著降低新进程冷启动耗时 |
| `PALLAX_AOT_CACHE_DIR` | `~/.cache/pallax_aot` | 可选的 `.jaxaot` 预编译内核包目录（通过 `pallax export-aot` 生成） |
| `PALLAX_CACHE_DIR` | `~/.cache/pallax/models` | 预训练神经权重（ALIKED、SuperPoint、LightGlue、RoMa v2、DINO）的本地缓存根目录 |
| `HF_TOKEN` | `<your_token>` | 仅在首次下载受限的 Meta **DINOv3**（`facebook/dinov3-*`）权重时需要在运行环境提供 |
| `HUGGING_FACE_HUB_TOKEN` | `<your_token>` | 备选变量名，未设置 `HF_TOKEN` 时会自动读取 |

### HuggingFace 凭证解析顺序（仅 DINOv3 需要）

预训练 **DINOv2**（`facebook/dinov2-*`）、**SuperPoint+LightGlue**（`ETH-CVG/lightglue_superpoint`）、**ALIKED**（`aliked-*.pth`）、**LightGlue**（`cvg/LightGlue`）以及 **RoMa v2**（`romav2.0.1.pt`）均为公开权重，无需登录即可自动下载缓存。

受限的 **DINOv3** `.safetensors` 权重按以下顺序查找令牌：
1. 代码显式传入的 `DINOConfig.hf_token`
2. 环境变量 `HF_TOKEN`
3. 环境变量 `HUGGING_FACE_HUB_TOKEN`
4. 本地缓存文件 `~/.cache/huggingface/token`

```bash
export HF_TOKEN="hf_your_token_here"
```

> **安全提醒**：切勿将真实的 `HF_TOKEN` 写进源码、脚本或配置文件并提交到 Git 仓库。

---

## 预编译 `.jaxaot` AOT 核缓存（可选）

对于反复冷启动的生产推理或批处理场景，可提前导出 StableHLO `.jaxaot` 内核包并在运行时启用：

```bash
pallax export-aot --output ~/.cache/pallax_aot --height 900 --width 1200
export PALLAX_AOT_CACHE_DIR=~/.cache/pallax_aot
```

---

## 验证安装

```bash
# 快速检查 CLI（help/version 不初始化 JAX/XLA）
pallax help
pallax version
pallax info

# 运行代码规范与核心测试（CPU 模式）
ruff check pallax tests
JAX_PLATFORMS=cpu pytest -v tests/test_cli_schema.py tests/test_flax_jax_architecture.py
```

接下来可阅读 [使用教程](tutorial.md) 开始你的第一次三维重建。

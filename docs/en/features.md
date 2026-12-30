> **Language / 语言**: [简体中文](../features.md) | **English** · [Docs Home](index.md)

# Features & Matching

`pallax` supports both classic GPU SIFT and pure JAX / Flax NNX pretrained deep frontends (**zero PyTorch or ONNX Runtime dependencies**), configurable via `PipelineConfig` presets, dotted CLI overrides, or `pallax.api.extract_features` / `match_features`.

---

## Feature Extractors

| Type / Config | Keypoints | Descriptors | Weights | Best For |
| --- | --- | --- | --- | --- |
| `SIFT` *(default)* | Subpixel DoG | 128-D RootSIFT (`root_sift=True`) or L2 `uint8` | None | General outdoor / architecture; fastest; native COLMAP DB parity |
| `SIFT` + `--preset white_wall` | 2× upsampled + spatial grid | 128-D RootSIFT | None | Lightly textured painted indoor walls |
| `ALIKED` (`aliked-n16rot` / `aliked-n32`) | Deformable DKD | 128-D signed `float32` | Auto-downloads `aliked-*.pth` | Fast learned features with strong viewpoint & rotation robustness |
| `SUPERPOINT` | VGG + dustbin NMS | 256-D signed `float32` | `ETH-CVG/lightglue_superpoint` | Indoor corners, cross-illumination matching |
| `DINOV2` / `DINOV3` | SIFT/ALIKED or `dense_grid` | ViT patch descriptors | HF safetensors (`HF_TOKEN` for DINOv3) | Global retrieval and descriptor ablations |
| `SIFT+DINO` / `ALIKED+DINO` (`hybrid`) | Subpixel local keypoints | `[sqrt(1-w)*local, sqrt(w)*DINO]` | HF safetensors | Hybrid geometric + semantic descriptors |
| `RoMa v2` (`--preset romav2_dino`) | Dense 3-scale warp tracks | `DINOv3 ViT-L` + `VGG19_BN` | Auto-downloads `romav2.0.1.pt` | **Severely textureless white walls & wide baselines** |

### Domain-Size Pooling (DSP-SIFT)

Enable `--sift.domain_size_pooling 1` (`SiftConfig(domain_size_pooling=True)`) to pool gradient descriptors across multiple scale perturbations (`dsp_min_scale`, `dsp_max_scale`, `dsp_num_scales`), boosting recall under scale changes and repetitive patterns.

### White-Wall SIFT Preset (`SiftConfig.white_wall_preset()` / `--preset white_wall`)

Automatically sets:
- `first_octave = -1` (2× image upsampling)
- `peak_threshold = 0.0022` (high sensitivity on subtle drywall/paint micro-texture)
- `keep_mode = "spatial_grid"` (`16×12` spatial quota so textured furniture does not starve blank walls)
- `max_num_features = 8192`

---

## DINOv2 / DINOv3 Presets & Modes

Implemented in [`pallax/nn/dino.py`](../../pallax/nn/dino.py) using a unified `jax.lax.scan` ViT with fused SDPA attention, supporting DINOv3 2D axial box RoPE + register tokens and DINOv2 bicubic-interpolated absolute positional embeddings.

### Built-In `DINO_MODEL_PRESETS`

| Preset Alias | HuggingFace Repo ID | Requires `HF_TOKEN` |
| --- | --- | :---: |
| `dinov3-vits16` | `facebook/dinov3-vits16-pretrain-lvd1689m` | Yes |
| `dinov3-vitb16` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | Yes |
| `dinov3-vitl16` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | Yes |
| `dinov3-vith16plus` | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | Yes |
| `dinov2-vits14` / `dinov2-vits14-reg` | `facebook/dinov2-with-registers-small` | No |
| `dinov2-vitb14` / `dinov2-vitb14-reg` | `facebook/dinov2-with-registers-base` | No |
| `dinov2-vitl14` / `dinov2-vitl14-reg` | `facebook/dinov2-with-registers-large` | No |
| `dinov2-small` | `facebook/dinov2-small` | No |
| `dinov2-base` | `facebook/dinov2-base` | No |

You may also pass any HuggingFace repo ID or a local directory containing `config.json` + `.safetensors`.

### Four Modes (`DINOConfig.mode` / `--dino.mode`)

1. **`retrieval`**: L2-normalized global descriptors `[CLS, mean(patch)]` for Top-K pair retrieval and loop closure without training a K-Means vocabulary tree.
2. **`hybrid`**: Subpixel SIFT/ALIKED keypoints paired with weighted concatenation `L2_norm([sqrt(1-w)*local, sqrt(w)*dino])`.
3. **`dino_only`**: SIFT/ALIKED keypoint positions described solely by bilinearly sampled DINO patch vectors.
4. **`dense_grid`**: Detector-free saliency-grid keypoints and DINO descriptors.

> **White-wall lesson**: Raw DINOv3 patch descriptors alone have lower local discriminability on smooth white walls than SIFT/LightGlue; the high-leverage combination is **DINOv3 global retrieval + dense `RoMa v2` geometric refinement** (`--preset romav2_dino`), achieving `83.05%`–`93.00%` wall coverage on ETH3D `terrace` (see [Performance](performance.md)).

---

## Matchers & Pairing Strategies

### Matcher Types (`MatchConfig.matcher_type` / `ALIKEDLightGlueConfig.matcher`)

| Matcher | Paired Extractor | Mechanism |
| --- | --- | --- |
| `bruteforce` *(default)* | `SIFT`, `ALIKED`, `DINO*` | GPU cuBLAS SGEMM / Mosaic Top-2 kernel + Lowe ratio test + mutual check |
| `sift_lightglue` | `SIFT` | Pure Flax NNX pretrained `sift_lightglue.pth` (`x, y, scale, ori`, `jax.vmap` batched) |
| `aliked_lightglue` | `ALIKED` (`n16rot`/`n32`) | Pure Flax NNX pretrained `aliked_lightglue.pth` (`jax.vmap` batched) |
| `superpoint_lightglue` | `SUPERPOINT` | Pure Flax NNX pretrained `ETH-CVG/lightglue_superpoint` (`jax.vmap` batched) |
| `romav2` | `RoMa v2` | 3-stage dense matcher (`DINOv3 ViT-L` + MV `ViT-B` + `DPTHead` + `VGG19_BN` + `ConvRefiners`) + stratified sampling + `1.5 px` track merging |

### Pairing Modes (`MatchConfig.mode` / `--match.mode`)

| Mode | Best For | Common Options |
| --- | --- | --- |
| `exhaustive` | `< 200` unordered photos | `--match.chunk_size` |
| `sequential` | Video / ordered walk-throughs | `--match.sequential_overlap`, `--match.quadratic_overlap`, `--match.loop_detection` |
| `vocab_tree` | Large unordered collections | `--match.vocab_tree_num_neighbors`, `--match.vocab_tree_path` (`.npz`, `CVT1`, and **FAISS `IxFI`/`IxF2`**) |
| `spatial` | GPS / pose-prior datasets | `--match.spatial_max_num_neighbors`, `--match.spatial_max_distance` |
| `dino` (with `dino.enabled=True`) | Training-free global retrieval | `--dino.retrieval_num_neighbors`, `--dino.max_image_size` |

---

## Two-View Geometric Verification

All matchers run unified-bucket batched GPU MSAC-RANSAC ([`pallax/geometry/two_view/batch_verify.py`](../../pallax/geometry/two_view/batch_verify.py)):
- **Calibrated Essential `E`**: exact GPU **5-pt Nistér** (`--two_view.essential_solver 5pt`) or 8-pt (`8pt`), default `auto`
- **Uncalibrated Fundamental `F`**: 7-pt F
- **Planar / Panoramic Homography `H`**: 4-pt H + watermark detection
- **Refinement**: LO-RANSAC + 5-DoF Sampson LM + optional `--match.guided_matching 1`

---

## Recommended Presets (`pallax reconstruct --preset` / `PipelineConfig.from_preset`)

| Preset | Stack | Recommended Use Case |
| --- | --- | --- |
| `white_wall` | White-wall boosted SIFT + DINOv3 retrieval | Fast indoor rooms without downloading heavy neural matchers |
| `aliked_lg` | Pretrained `ALIKED-N16ROT` + `LightGlue` | Fast learned pipeline for standard outdoor/indoor scenes |
| `sift_lg` | White-wall SIFT + `SIFT-LightGlue` | Keep classic SIFT keypoints while boosting matching recall |
| `splg_dino` | Low-threshold `SuperPoint` (`0.0005`) + `LightGlue` + DINOv3 retrieval | Low-light or repetitive indoor structures |
| `romav2_dino` | `RoMa v2` (`fast`, `512×512`) + zero-cost DINOv3 ViT-L retrieval + `1.5 px` track merging | **Highest coverage on white walls, low texture, and wide baselines** |

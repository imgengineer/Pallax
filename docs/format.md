> **语言 / Language**: 简体中文（默认） | [English](en/format.md) · [文档首页](README.md)

# 输出格式

`pallax` 读写**100% 兼容官方 COLMAP 的二进制/文本稀疏模型格式**，并支持标准稠密 PLY 点云/网格及多种历史交换格式（`NVM`、`BUNDLER`、`VRML`、`CAM`）。

---

## 稀疏重建格式

每个稀疏子模型目录（例如 `sparse/0/`）包含以下核心文件（二进制小端 `.bin` 和/或 UTF-8 文本 `.txt`）：

- `cameras.bin` / `cameras.txt`
- `images.bin` / `images.txt`
- `points3D.bin` / `points3D.txt`
- `points3D.ply` *（流水线附带生成的便捷预览点云）*

### `cameras.txt`

每行一台相机：

```text
# Camera list with one line of data per camera:
#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
1 SIMPLE_RADIAL 1600 1200 1920.0 800.0 600.0 -0.05
```

### `images.txt`

每张已注册图像占两行（`world -> camera` 位姿，四元数顺序 `[QW, QX, QY, QZ]`）：

```text
# Image list with two lines of data per image:
#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
#   POINTS2D[] as (X, Y, POINT3D_ID)
1 0.998 0.01 -0.05 0.02 0.10 -0.04 1.20 1 frame_0001.jpg
214.5 182.1 42  512.0 301.4 -1  ...
```

`POINT3D_ID = -1` 表示该二维特征点未关联到任何三维点。

### `points3D.txt`

每行一个三维点及其多视角观测轨迹：

```text
# 3D point list with one line of data per point:
#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)
42 1.23 -0.45 4.67 128 134 140 0.41 1 0 2 17 5 9
```

其中 `POINT2D_IDX` 为对应图像 `POINTS2D[]` 的 0 基索引。

---

## 格式转换与历史格式导出（`pallax model convert`）

```bash
pallax model convert \
  --input ws/sparse/0 \
  --output out_target \
  --format <TYPE>
```

| `--format` | 格式说明 | 输出文件 |
| --- | --- | --- |
| `BIN` | 官方 COLMAP 紧凑二进制格式 | `cameras.bin`、`images.bin`、`points3D.bin` |
| `TXT` | 官方 COLMAP 可读文本格式 | `cameras.txt`、`images.txt`、`points3D.txt` |
| `PLY` | 带 RGB 的二进制小端稀疏点云 | `points3D.ply`（或指定 `.ply` 路径） |
| `NVM` | VisualSFM `NVM_V3` 格式（按惯例对 `k1` 取反） | `reconstruction.nvm`（或指定 `.nvm`） |
| `BUNDLER` | Bundler v0.3（自动应用 OpenGL `diag(1,-1,-1)` 翻转） | `bundle.out` + `list.txt` |
| `VRML` | VRML 2.0 点集 | `points3D.wrl`（或指定 `.wrl`） |
| `CAM` | Middlebury/PMVS 单图相机文件 | `<image_stem>.cam` |

---

## 稠密重建工作区结构

`pallax reconstruct --dense` 和 `pallax dense` 均将深度图、代价和法线写到 `dense/stereo`。融合阶段默认使用每个视角记录的尺寸和内参；若去掉目录和扩展名后存在重名，自动使用 `image_<image_id>` 避免冲突。

```text
dense/
├── images/                         # 去畸变针孔 RGB 图像
├── sparse/                         # 与针孔图像对齐的稀疏模型
├── stereo/
│   ├── depth_maps/
│   │   ├── <stem>_depth.npy        # float32 (H, W) 深度图
│   │   ├── <stem>_cost.npy         # float32 (H, W) 匹配代价 (1 - NCC ∈ [0, 2])
│   │   └── <stem>_depth.png        # 伪彩色深度预览图
│   ├── normal_maps/
│   │   └── <stem>_normal.npy       # float32 (H, W, 3) 表面法线（相机坐标系）
│   └── mvs_meta.json               # {image_id: {map_stem, name, width, height, K, src_ids, depth_min, depth_max}}
├── fused.ply                       # 二进制 PLY (x, y, z, nx, ny, nz, red, green, blue)
├── meshed-poisson.ply              # 二进制 PLY 三角网格（Screened Poisson）
└── meshed-delaunay.ply             # 二进制 PLY 三角网格（Delaunay）
```

---

## 模型工具与变换格式（[`pallax/io/model_tools/`](../pallax/io/model_tools/)）

在 Python 中可通过 `pallax.io.model_tools` 进行 Sim(3) 对齐（`align_model_sim3_ransac`）、包围盒裁剪（`crop_reconstruction`）、模型拆分（`split_reconstruction`）与刚体/相似变换（`transform_reconstruction`）。变换矩阵支持 3×4 或 4×4 `Sim(3)` / `SE(3)` 形式：

```text
2.0 0.0 0.0 10.0
0.0 2.0 0.0 -5.0
0.0 0.0 2.0 3.0
```

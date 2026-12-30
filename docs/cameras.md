> **语言 / Language**: 简体中文（默认） | [English](en/cameras.md) · [文档首页](README.md)

# 相机模型

`pallax` 以纯 JAX 可微形式完整实现了**官方 COLMAP 4.x 的全部 12 种相机模型（ID `0`–`11`）**——ID、参数顺序、畸变方程以及基于 `jax.jacfwd` 阻尼 2×2 Newton-Raphson 的去畸变算法均与官方严格对齐。

---

## 全部 12 种相机模型（ID 0–11）

| ID | 模型名 | 参数量 | 参数顺序 | 畸变族 | 常见拍摄场景 |
| --- | --- | :---: | --- | --- | --- |
| `0` | `SIMPLE_PINHOLE` | 3 | `f, cx, cy` | Rational (0) | 已去畸变图像 / 合成渲染图 |
| `1` | `PINHOLE` | 4 | `fx, fy, cx, cy` | Rational (0) | 已去畸变且非方形像素相机 |
| `2` | `SIMPLE_RADIAL` *（默认）* | 4 | `f, cx, cy, k1` | Rational (0) | 手机 / 单反未知内参自标定（最稳健推荐） |
| `3` | `RADIAL` | 5 | `f, cx, cy, k1, k2` | Rational (0) | 中等径向畸变镜头 |
| `4` | `OPENCV` | 8 | `fx, fy, cx, cy, k1, k2, p1, p2` | Rational (0) | 已知标定参数的标准针孔相机（对应 OpenCV `calibrateCamera`） |
| `5` | `OPENCV_FISHEYE` | 8 | `fx, fy, cx, cy, k1, k2, k3, k4` | 等距鱼眼 (1) | 运动相机 / 大广角鱼眼 |
| `6` | `FULL_OPENCV` | 12 | `fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6` | Rational (0) | 含高阶有理径向与切向畸变镜头 |
| `7` | `FOV` | 5 | `fx, fy, cx, cy, omega` | FOV (2) | Devernay-Faugeras 广角鱼眼（如 Tango） |
| `8` | `SIMPLE_RADIAL_FISHEYE` | 4 | `f, cx, cy, k1` | 等距鱼眼 (1) | 简化鱼眼自标定 |
| `9` | `RADIAL_FISHEYE` | 5 | `f, cx, cy, k1, k2` | 等距鱼眼 (1) | 中等畸变鱼眼 |
| `10` | `THIN_PRISM_FISHEYE` | 12 | `fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1` | 薄棱镜鱼眼 (3) | 复杂鱼眼 + 薄棱镜畸变 |
| `11` | `RAD_TAN_THIN_PRISM_FISHEYE` | 16 | `fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3` | 径切薄棱镜 (4) | Project Aria / COLMAP 4.x 超广角鱼眼 |

---

## 统一 17 槽无分支 JAX 投影

在 [`pallax/geometry/camera.py`](../pallax/geometry/camera.py) 中，所有 12 种模型都会映射到同一 17 维向量：

```text
[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6, sx1, sy1, s2, s3, family_id]
```

这使得 `jax.vmap` 与 Bundle Adjustment 能够在**单个编译后的 GPU Kernel 内同时处理多种混合相机模型**，避免 Python 分支与重复编译。

- **前向投影/畸变**（`project_cam_points`）：将相机系 3D 点 `(X, Y, Z)` 投影至畸变像素 `(u, v)`。
- **逆向去畸变**（`unproject_pixels`）：使用 `jax.jacfwd` 雅可比矩阵执行阻尼 2×2 Newton-Raphson 求解，覆盖包括 `RAD_TAN_THIN_PRISM_FISHEYE` 在内的全部 5 个畸变族。

---

## 相机配置方法

### 自动 EXIF 焦距初始化

读取图像时，[`pallax/data/exif.py`](../pallax/data/exif.py) 会结合内置传感器宽度库从 EXIF 读取焦距并标记 `prior_focal_length = 1`。若图像缺少 EXIF，则按以下默认值初始化：

```text
f_init = default_focal_factor * max(width, height)   # 默认 factor = 1.2
```

35 mm 等效焦距按 `f35 × hypot(width, height) / 43.27` 换算为像素。只有物理焦距时，优先使用焦平面分辨率和单位，再查传感器宽度库。

### 共享内参策略

| 方式 | 行为 |
| --- | --- |
| `--sfm.shared_camera`（`SfMConfig.shared_camera=True`） | 全部图像共享一个 `camera_id`（同一台相机、焦距不变） |
| `--single-camera-per-folder`（`single_camera_per_folder=True`） | 按子文件夹共享 `camera_id`（适合多目 Rig 或多镜头混拍） |
| `--no-sfm.shared_camera`（默认结合 EXIF 分组） | 品牌、型号、焦距和分辨率一致的照片共享相机，否则独立分配 |

### 在 Python 中指定已知内参并固定优化

```python
from pallax import BAConfig, Camera, PipelineConfig, run_colmap_pipeline

cam = Camera.from_params(
    camera_id=1,
    model="OPENCV",
    width=1920,
    height=1080,
    params=[1200.5, 1201.0, 960.0, 540.0, -0.08, 0.02, 0.0001, -0.0002],
)
ba_fixed = BAConfig(
    refine_focal_length=False,
    refine_principal_point=False,
    refine_extra_params=False,
)
cfg = PipelineConfig()
cfg = cfg.replace(
    sfm=cfg.sfm.replace(
        camera_model="OPENCV",
        shared_camera=True,
        local_ba=ba_fixed,
        global_ba=ba_fixed,
    )
)
res = run_colmap_pipeline("ws/images", "ws", config=cfg, camera_override=cam)
```

在独立 BA 命令中也可通过 CLI 固定内参：

```bash
pallax ba --input ws/sparse/0 --output ws/sparse_ba \
  --refine_focal_length 0 --refine_principal_point 0 --refine_extra_params 0
```

> **主点 `(cx, cy)` 优化建议**：除非视差非常丰富且相机有多角度滚转（roll）变化，否则建议保持 `refine_principal_point=False`，以免主点与平移/焦距之间发生退化耦合。

---

## 与 OpenCV / Kalibr 标定参数互转

- **OpenCV 针孔模型**（`K` + `[k1,k2,p1,p2,k3]`）：`k3 ≈ 0` 时选 `OPENCV`（`fx,fy,cx,cy,k1,k2,p1,p2`）；否则选 `FULL_OPENCV`（`fx,fy,cx,cy,k1,k2,p1,p2,k3,0,0,0`）。
- **OpenCV 鱼眼模型**（`cv2.fisheye`）：直接对应 `OPENCV_FISHEYE`（`fx,fy,cx,cy,k1,k2,k3,k4`）。
- **Kalibr `pinhole-radtan` / `pinhole-equi`**：分别对应 `OPENCV` 与 `OPENCV_FISHEYE`。
- **Project Aria / `rad-tan-thin-prism-fisheye`**：直接对应 `RAD_TAN_THIN_PRISM_FISHEYE`（ID `11`，16 参数）。

> **语言 / Language**: 简体中文（默认） | [English](en/concepts.md) · [文档首页](README.md)

# 核心概念

理解三维重建的抽象概念与坐标系约定，有助于你在配置相机模型、多目 Rig、GPS 位姿先验，或将重建结果导入 NeRF / 3D Gaussian Splatting（如 [`splatax`](https://github.com/imgengineer/splatax)）/ SLAM / CAD 时避免符号与外参方向错误。

---

## 传感器与观测（Sensors & Measurements）

- **传感器（Sensor）**：在 `pallax` 中指物理**相机**（`SENSOR_TYPE_CAMERA = 0`），由相机模型 ID、分辨率 `(width, height)` 与内参向量定义。
- **图像（Image）**：相机在某一视角采集的单帧观测。若多张照片使用同一镜头且焦距/对焦锁定不变，它们应共享同一个 `camera_id`（通过 `--sfm.shared_camera` 或 `--single-camera-per-folder` 配置，详见 [相机模型](cameras.md)）。

---

## 关键点、描述子、匹配与轨迹

- **关键点（Keypoint）**：内存中使用 `(x, y, scale, orientation)` 表示；写入 `database.db` 时转换为官方 6 列仿射格式 `[x, y, a11, a12, a21, a22]`。
- **描述子（Descriptor）**：局部外观特征向量。SIFT/RootSIFT 以 `uint8`（×512）保存；ALIKED、SuperPoint、DINOv2/v3 等神经描述子以带符号 `float32` 无损保存。
- **匹配（Match）**：图像对 `(image_id1, image_id2)` 之间的候选关键点索引对 `(idx1, idx2)`。
- **双视图几何（Two-View Geometry）**：经 RANSAC 验证的几何关系（本质矩阵 `E`、基础矩阵 `F`、单应矩阵 `H`、相对位姿 `(R, t)`、内点匹配以及类型如 `CALIBRATED` / `PLANAR_OR_PANORAMIC`）。
- **轨迹（Track）**：同一物理三维点在 2 张及以上图像上的观测集合。轨迹越长，Bundle Adjustment 的约束越紧、位姿误差越小。

---

## 多目装置与同步帧（Rigs & Frames）

当多个相机刚性固定在一起同步拍摄时（如双目深度相机、自动驾驶环视相机组、双鱼眼 360° 相机），可使用 **Rig** 抽象：

- 其中一台相机作为**参考传感器**（`ref_sensor_id`，`sensor_from_rig` 为单位阵）。
- 其余传感器存储刚性外参 `sensor_from_rig`（将 Rig 坐标系下的点变换到该传感器相机坐标系）。
- 同一时刻由同一套 Rig 拍下的所有图像构成一个 **Frame**（对应数据库 `frames`、`frame_data` 表），共享一个 `rig_from_world` 位姿。这样既能减少冗余自由度、锁定真实尺度，也能在 GLOMAP 中直接将**前后零重叠**的相机统一进同一个模型（详见 [多目 Rig 支持](rigs.md)）。

---

## 位姿先验（Pose Priors）

`pose_priors` 表记录图像的近似三维相机中心位置（及可选协方差/重力向量）：
- `coordinate_system = 0`：**WGS84** 经纬高 `(lat, lon, alt)`，重建和对齐时会自动转换为本地度量 **ENU** 笛卡尔坐标系。
- `coordinate_system = 1`：本地**笛卡尔**坐标 `(x, y, z)`（单位：米）。
- `coordinate_system = -1`：未定义。

图像提取阶段会自动解析照片中的 EXIF GPS 信息并写入 `pose_priors`。

---

## 坐标系约定（极为重要）

`pallax` 全链路严格遵循官方 COLMAP 坐标系约定：

| 量 | 约定说明 |
| --- | --- |
| **相机坐标系** | 右手系：**`+X` 向右**、**`+Y` 向下**、**`+Z` 向前**（指向场景深度方向） |
| **图像像素原点** | 左上角为 `(0, 0)`，左上角首个像素中心为 `(0.5, 0.5)` |
| **外参方向（`world -> cam`）** | `X_cam = R @ X_world + t` |
| **四元数顺序** | Sparse `.bin`/`.txt` 中使用 Hamilton **`[qw, qx, qy, qz]`**；注意 COLMAP 4.2.1 `rig_sensors.sensor_from_rig` 二进制列使用 `[qx, qy, qz, qw, tx, ty, tz]` |
| **世界系下的相机中心** | `C = -R.T @ t` |
| **逆变换（`cam -> world`）** | `X_world = R.T @ (X_cam - t)` |
| **相对位姿（`i -> j`）** | `R_ij = R_j @ R_i.T`，`t_ij = t_j - R_ij @ t_i` |

> **与 OpenGL / NeRF / Blender 互转提示**：OpenGL 相机为 `+X 右、+Y 上、-Z 前`。从 COLMAP 的 `R_c2w = R.T` 转到 OpenGL 时，需对 `Y`、`Z` 列取反；`pallax model convert --format BUNDLER` 导出时会自动乘以 `diag(1, -1, -1)`。

---

## 三种稀疏重建路线对比

| 路线 | 优势 | 取舍 / 适用场景 |
| --- | --- | --- |
| **增量式 SfM**（`--mapper incremental`） | 对噪声匹配、弱重叠、混合未标定相机容错率最高 | 大图集速度较慢，长回环可能累积漂移 |
| **全局式 SfM / GLOMAP**（`--mapper global`） | 速度更快；旋转平均 + 相机/点云联合定位消除漂移、可解共线轨迹，原生支持零重叠 Rig | 对视图图几何验证质量更敏感 |
| **分层式 SfM**（`--mapper hierarchical`） | 谱归一化切割将大图集拆分为子模型，并行重建后自底向上 Sim(3) 融合 + BA | 适合大规模场景，桥接稀疏区域需适当调大重叠率 |

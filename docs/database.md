> **语言 / Language**: 简体中文（默认） | [English](en/database.md) · [文档首页](README.md)

# 数据库格式

`pallax` 使用与**官方 COLMAP 4.2.1 100% 兼容**的 SQLite3 数据库（`database.db`），可直接被官方 `colmap` CLI/GUI 和 `pycolmap` 读写。打开旧版 COLMAP 3.x/4.0 数据库时，`_migrate_legacy_schema()` 会自动补齐 4.2.1 新增列。

---

## 数据表总览（共 11 张表）

`ColmapDatabase`（[`pallax/io/database.py`](../pallax/io/database.py)）创建的全部数据表：

| 表名 | 用途 | 核心字段 |
| --- | --- | --- |
| `cameras` | 相机内参 | `camera_id`、`model`（0–11）、`width`、`height`、`params`（float64 BLOB）、`prior_focal_length` |
| `images` | 图像元信息 | `image_id`（`0..2147483646`）、`name`（唯一）、`camera_id` |
| `pose_priors` | GPS/ENU/笛卡尔位姿先验 | `pose_prior_id`、`corr_data_id`、`corr_sensor_id`、`corr_sensor_type`、`position`、`position_covariance`、`gravity`、`coordinate_system` |
| `keypoints` | 二维关键点 | `image_id`、`rows`、`cols`（6）、`data`（`float32` BLOB） |
| `descriptors` | 局部描述子 | `image_id`、`type`（0=未定义/float32，1=SIFT uint8）、`rows`、`cols`、`data`（BLOB） |
| `matches` | 原始候选匹配 | `pair_id`、`rows`、`cols`（2）、`data`（`uint32` BLOB） |
| `two_view_geometries` | 验证后的双视图几何 | `pair_id`、`rows`、`cols`（2）、`data`、`config`、`F`、`E`、`H`、`qvec`、`tvec`、`camera1`、`camera2` |
| `rigs` | 多目装置定义 | `rig_id`、`ref_sensor_id`、`ref_sensor_type` |
| `rig_sensors` | 非参考传感器外参 | `rig_id`、`sensor_id`、`sensor_type`、`sensor_from_rig`（7×float64 `[qx,qy,qz,qw,tx,ty,tz]`） |
| `frames` | 同步拍摄帧 | `frame_id`、`rig_id` |
| `frame_data` | 帧内图像映射 | `frame_id`、`data_id`、`sensor_id`、`sensor_type` |

---

## Rig、传感器与 Frame

- `SENSOR_TYPE_CAMERA = 0`。
- 写入 COLMAP 4.2.1 表结构时，`rig_sensors.sensor_from_rig` 以 7 个小端 `float64` 打包存储 `[qx, qy, qz, qw, tx, ty, tz]`。
- 若读取旧版含独立 `qvec`/`tvec` 列的数据库，同样可无缝兼容。

---

## 相机与图像

- `cameras.params` 以小端 `float64` 数组存储，长度与 [相机模型](cameras.md) 中对应 ID 的参数数量严格一致。
- `images.image_id` 遵循官方上限 `MAX_IMAGE_ID = 2147483647`（`2^31 - 1`）。
- `pose_priors.coordinate_system` 取值：`0 = WGS84`、`1 = CARTESIAN`、`-1 = UNDEFINED`。

---

## 关键点与描述子

### 关键点（6 列仿射格式）

SQLite 中 `keypoints.data` 为 `(N, 6)` 小端 `float32`：`[x, y, a11, a12, a21, a22]`。对于各向同性关键点（尺度 `s`、方向 `o`）：
- `a11 = s * cos(o)`、`a12 = -s * sin(o)`
- `a21 = s * sin(o)`、`a22 = s * cos(o)`

读取时 `keypoints_6_to_4` 同时兼容 2 列、4 列和 6 列格式，统一返回 `(N, 4) [x, y, scale, ori]`。

### 描述子（`uint8` 与带符号 `float32`）

- **SIFT / RootSIFT**（`type = 1`）：L2 归一化向量按 `uint8 = clip(round(desc * 512.0), 0, 255)` 量化保存，与官方 COLMAP 完全一致。
- **深度学习描述子**（ALIKED、SuperPoint、DINOv2/v3、混合描述子——`type = 0`）：以带符号 `float32` 无损保存，完整保留负值和任意维度（如 128、256、384、512、768）。

---

## 匹配与双视图几何

### `pair_id` 编码规则

对于满足 `image_id1 < image_id2` 的图像对，使用官方标准编码：

```text
pair_id = image_id1 * 2147483647 + image_id2
```

若写入时传入 `image_id1 > image_id2`，`pallax` 会自动交换匹配列、求逆相对位姿（`R' = R.T, t' = -R' @ t`）、转置 `E`/`F` 并对 `H` 求伪逆。

### 相对位姿延迟恢复（COLMAP 4.2.1 对齐）

`TwoViewConfig.compute_relative_pose` 默认为 `False`（与官方 COLMAP 4.2.1 一致）：几何验证阶段写入内点与 `E`/`F`/`H`，下游 `IncrementalSfMMapper` 和 `GlobalSfMMapper` 在需要时通过批量 GPU `recover_relative_poses` 自动恢复位姿。如需将 `qvec`/`tvec` 直接落库，设置 `--two_view.compute_relative_pose 1`。

### 双视图几何类型 ID（`config`）

| ID | 含义 |
| --- | --- |
| `0` | `UNDEFINED` |
| `1` | `DEGENERATE` |
| `2` | `CALIBRATED` |
| `3` | `UNCALIBRATED` |
| `4` | `PLANAR` |
| `5` | `PANORAMIC` |
| `6` | `PLANAR_OR_PANORAMIC` |
| `7` | `WATERMARK` |
| `8` | `MULTIPLE` |

---

## 与官方 COLMAP 4.2.1 混用场景

你可以自由组合官方 `colmap` / `pycolmap` 与 `pallax` 的不同阶段：
- 用 `pallax extract` / `pallax match` 提取 GPU SIFT 或 `RoMa v2` 轨迹后，直接用官方 `colmap gui` 打开 `database.db` 检查特征/匹配，或交给官方 `colmap mapper` 重建。
- 用官方 `colmap feature_extractor` / `exhaustive_matcher` 建库后，直接交给 `pallax sfm --mapper global` 加速重建。
- 在 Python 中直接通过 `sqlite3` 或 [Python API](python_api.md) 中的 `ColmapDatabase` 读写、清理与合并数据库。

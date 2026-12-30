> **语言 / Language**: 简体中文（默认） | [English](en/rigs.md) · [文档首页](README.md)

# 多目 Rig 支持

**多目装置（Multi-Camera Rig）**由多台刚性固定、同步触发的相机组成（例如双目相机、自动驾驶环视相机环、室内扫描仪或双鱼眼 360° 相机）。`pallax` 在**增量式 `IncrementalSfMMapper` 与全局式 `GlobalSfMMapper`（GLOMAP）**中均原生支持多目 Rig 约束，并通过 [`pallax/solvers/rig.py`](../pallax/solvers/rig.py) 与 [`pallax/solvers/bundle_adjustment/rig.py`](../pallax/solvers/bundle_adjustment/rig.py) 提供数据库配置、外参估计与联合 Rig BA 接口。

---

## 使用 Rig 约束的三大优势

1. **直接锁定真实尺度**：提供以米为单位的基线外参（`rel_tvec` / `cam_from_rig_translation`）后，重建自动具有度量尺度。
2. **更稳健的位姿估计**：同一同步帧内的多张图像共享单一 `rig_from_world` 位姿，显著减少自由度。
3. **支持零重叠多目联合建模**：即使前后相机视野完全没有重叠，GLOMAP `GlobalSfMMapper` 也能借助刚性约束把它们统一进**单个连通模型**，并在增量映射中自动传播兄弟相机位姿。

---

## `rig_config.json` 配置文件格式

建议把每路相机的照片放在独立子目录中（如 `images/cam0/`、`images/cam1/`），并保持同步帧文件名一致，确保 `image_prefix` 能唯一匹配对应传感器。

[`pallax/solvers/rig.py`](../pallax/solvers/rig.py) 同时兼容 COLMAP 3.x/4.x（`cam_from_rig_rotation` / `translation`）与简明字段（`rel_qvec` / `rel_tvec`）：

```json
[
  {
    "ref_camera_id": 1,
    "cameras": [
      {
        "camera_id": 1,
        "image_prefix": "cam0/",
        "rel_tvec": [0.0, 0.0, 0.0],
        "rel_qvec": [1.0, 0.0, 0.0, 0.0]
      },
      {
        "camera_id": 2,
        "image_prefix": "cam1/",
        "rel_tvec": [-0.12, 0.0, 0.0],
        "rel_qvec": [1.0, 0.0, 0.0, 0.0]
      }
    ]
  }
]
```

> **外参未知时**：只需省略非参考相机的 `rel_tvec` / `rel_qvec`（或 `cam_from_rig_*`），即可通过初始稀疏模型自动估算出相对外参。

---

## 端到端多目 Rig 工作流

### 1. 按子目录提取特征并匹配

```bash
pallax extract --images ws/images --workspace ws \
  --single-camera-per-folder --sfm.camera_model OPENCV

pallax match --images ws/images --workspace ws \
  --match.mode sequential --match.sequential_overlap 10 --match.loop_detection 1
```

### 2. 将 Rig 配置写入 `database.db` 并运行 Rig BA

```python
from pallax import (
    BAConfig,
    ColmapDatabase,
    configure_database_rigs,
    load_rig_config_json,
    run_rig_bundle_adjustment_on_reconstruction,
    save_rig_config_json,
)
from pallax.io.colmap import read_reconstruction, write_reconstruction

# 将 rig_config.json 写入 COLMAP 4.2.1 rigs / rig_sensors / frames / frame_data 表
rigs = load_rig_config_json("ws/rig_config.json")
with ColmapDatabase("ws/database.db") as db:
    estimated_rigs = configure_database_rigs(
        db,
        rigs,
        reconstruction=None,  # 若外参未知，可传入初始稀疏模型自动估计
    )
save_rig_config_json(estimated_rigs, "ws/rig_config_configured.json")

# 对重建结果执行多目 Rig 联合光束法平差（可选同时精化相机间刚性外参）
rec = read_reconstruction("ws/sparse/0", binary=True)
refined_rec, refined_rigs, ba_res = run_rig_bundle_adjustment_on_reconstruction(
    rec,
    estimated_rigs,
    estimate_rig_relative_poses=True,
    config=BAConfig(max_iterations=40),
)
write_reconstruction(refined_rec, "ws/sparse_rig_ba", binary=True, text=False)
save_rig_config_json(refined_rigs, "ws/rig_config_refined.json")
```

### 3. 带 Rig 约束执行 Global / Incremental SfM

将 `rigs` 与 `frames` 写入 `database.db` 后，直接运行 `pallax sfm --images ws/images --workspace ws --mapper global`（或 `--mapper incremental`），或在 Python 中将 `rig_specs` 传入 `GlobalSfMMapper` / `IncrementalSfMMapper`。

---

## 未知外参标定建议流程

没有 CAD 机械尺寸时：
1. 若多路相机之间存在共同视野，先无约束跑一遍 `pallax sfm --mapper incremental` 或 `--mapper global`。
2. 调用 `configure_database_rigs(db, rigs, reconstruction=init_rec)` 计算各帧平均 `sensor_from_rig`。
3. 调用 `run_rig_bundle_adjustment_on_reconstruction(..., estimate_rig_relative_poses=True)` 联合优化场景点云与刚性外参。

---

## 360° 全景 / 双鱼眼拍摄建议

- 推荐选用 `OPENCV_FISHEYE`（ID `5`）或 `THIN_PRISM_FISHEYE`（ID `10`），配合 `--single-camera-per-folder`。
- 保证 `front/` 和 `rear/` 目录下的帧编号一一对应（如 `00001.jpg`）。
- GLOMAP `GlobalSfMMapper` 原生支持零重叠前后双目联合建模，实测 `12/12` 全注册，传感器旋转误差仅 `0.138°`。

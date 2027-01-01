> **语言 / Language**: 简体中文（默认） | [English](en/faq.md) · [文档首页](README.md)

# 常见问题（FAQ）

结合 `pallax` 的工程实践整理常见选型、调优与排错方案。

---

### 1. SIFT、白墙 SIFT、ALIKED+LG、SuperPoint+LG、DINOv3、RoMa v2 怎么选？

- **常规室外/建筑/雕塑**：默认 `SIFT` 速度最快，与官方 COLMAP `uint8` 描述子原生对齐。
- **纹理正常但想换学习型快速方案**：`--preset aliked_lg`（`ALIKED-N16ROT` + `LightGlue`）。
- **暗光/重复结构室内**：`--preset splg_dino`（低阈值 `SuperPoint` + `LightGlue` + DINOv3 检索）。
- **光滑白墙/浅色石膏室内（最高质量）**：`--preset romav2_dino`（`RoMa v2` 稠密匹配 + 零开销 `DINOv3 ViT-L` 全局检索）。
- **白墙快速方案（免下载大模型）**：`--preset white_wall`（2× 上采样 SIFT + 低 DoG 阈值 + 空间网格配额）。
- **裸 DINOv3 patch 描述子**：建议优先作为**全局配对检索**（`mode="retrieval"`），不推荐单独用在无纹理白墙上做局部匹配。

---

### 2. 如何导出和复用可复现配置？

使用 `pallax export-config` 导出 JSON 配置文件，再配合 `--config` 和点分覆盖参数微调：

```bash
pallax export-config --preset aliked_lg --output config.json
pallax reconstruct --images imgs --workspace ws --config config.json -o mvs.max_image_size=800
```

优先级严格为：`--section.field` > `-o KEY=VAL` > `--config JSON` > `--preset` > 默认值。

---

### 3. `incremental`、`global`（GLOMAP）、`hierarchical` 三种重建器怎么选？

- **`global`（GLOMAP）**：多数连通场景首选。速度最快、不易产生长回环漂移、可解共线轨迹，并原生支持零重叠多目 Rig。
- **`incremental`**：存在大量噪声匹配、弱重叠或混合未标定镜头时最稳健。
- **`hierarchical`**：适合超大规模图集（> 500–1,000 张图），通过谱切割分治后自底向上 Sim(3) 融合。

---

### 4. 应该选哪种相机模型？

- **未知手机 / 单反照片**：首选 `SIMPLE_RADIAL`（默认，4 参数），最稳定、不易过拟合。
- **OpenCV 标定针孔相机**：`OPENCV`（8 参数）或 `FULL_OPENCV`（12 参数）。
- **运动相机 / 广角鱼眼**：`OPENCV_FISHEYE`（8 参数）或 `THIN_PRISM_FISHEYE`（12 参数）。
- **Project Aria / COLMAP 4.x 超广角**：`RAD_TAN_THIN_PRISM_FISHEYE`（ID `11`，16 参数）。
- **已去畸变图 / 合成图**：`SIMPLE_PINHOLE` 或 `PINHOLE`。

详细参数顺序见 [相机模型](cameras.md)。

---

### 5. 什么时候该共享、指定或固定内参？

- **共享内参**（`--sfm.shared_camera`）：同一台相机且焦距/对焦固定不变时务必开启；多目 Rig 或多镜头混拍使用 `--single-camera-per-folder`。
- **指定已知内参**：在 Python API 中通过 `camera_override=Camera.from_params(...)` 传入（详见 [相机模型](cameras.md)）。
- **固定内参**：在 `BAConfig` 或 `pallax ba` 中设置 `--refine_focal_length 0 --refine_principal_point 0 --refine_extra_params 0`。
- **主点 `(cx, cy)`**：除强视差且滚转视角丰富的采集外，建议保持 `refine_principal_point=False`。

---

### 6. 如何利用 GPS 位姿先验或做地理配准？

- **重建阶段融合 GPS**：EXIF GPS 会自动写入 `database.db` 的 `pose_priors` 表，在 Python 中将 `pose_priors` 传入 `reconstruct_sparse` / `bundle_adjust` 或在 `GlobalSfMConfig` / `BAConfig` 中配置 `pose_prior_weight`。
- **重建后对齐**：使用 [`pallax.io.model_tools.align_model_sim3_ransac`](../pallax/io/model_tools/sim3.py) 将稀疏模型按参考相机中心或 GPS ENU 坐标做 Sim(3) 对齐。

---

### 7. 如何合并断开的子模型或做重力方向对齐？

```bash
# 合并至少共享 3 张已注册图像的两个子模型
pallax model merge --input ws/sparse/0 --ref ws/sparse/1 --output ws/sparse_merged

# 重力轴与水平主轴对齐
pallax model orient --input ws/sparse_merged --output ws/sparse_aligned
```

---

### 8. 如何屏蔽天空、行人或水印区域？

准备二值掩码图目录（白色保留、黑色忽略），在 CLI 中传入 `--masks <dir>`：
- `pallax reconstruct --images imgs --workspace ws --masks masks --dense`
- `pallax extract --images imgs --workspace ws --masks masks`
- `pallax dense --images imgs --workspace ws --masks masks`

---

### 9. 稠密点云太密、太噪或室外包围盒被拉大怎么办？

`pallax` 默认严格对齐官方 **COLMAP 4.2.1 `Quality::HIGH`** 稠密配置（`mvs.max_image_size=2400`、`mvs.window_radius=5`、`mvs.num_src_images=20`、`fusion.min_num_consistent=4` 即含参考帧共 5 视角一致、`fusion.min_triangulation_angle_deg=3.0` 与跨视角去重 `fusion.deduplicate=True`）：
- **噪点过多 / 远景拉大包围盒**：调高 `--fusion.min_triangulation_angle_deg 4.0`、提高 `--fusion.min_num_consistent 5`（含参考帧 6 视角），或传入 `--fusion.bounding_box xmin,ymin,zmin,xmax,ymax,zmax`。
- **想进一步抽稀得到干净点云**：显式指定 `--fusion.voxel_size 0.02`（覆盖自动 GSD 体素合并）。
- **弱纹理墙面或视角偏少导致点太少**：调低 `--fusion.min_num_consistent 2`（含参考帧 3 视角）或 `--fusion.min_triangulation_angle_deg 2.0`，并确保 `--mvs.geom_consistency 1`。

---

### 10. 大场景如何降低显存与内存占用？

- 启动前设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`。
- 设置 `--mvs.cache_size_gb 2.0 --fusion.cache_size_gb 2.0` 开启 `DiskLRUArrayCache` 磁盘流式缓存。
- 默认 `--mvs.max_image_size 2400 --mvs.window_radius 5` 面向高质量重建；显存有限或快速预览时可降低分辨率与窗口半径（如 `--mvs.max_image_size 800 --mvs.window_radius 3` 或 `640` / `480`）。
- 超大规模 BA 开启 `BAConfig(matrix_free_jvp=True)` 或 `BAConfig(backend="caspar")`，可大幅降低雅可比显存峰值。

---

### 11. 为什么首次运行较慢？没有 GPU 能跑吗？

首次运行会编译 XLA / Mosaic GPU（或 CuTe DSL）核函数并落盘到 `PALLAX_XLA_CACHE_DIR`（默认 `~/.cache/pallax_xla`），后续新进程会直接复用缓存（A100 80GB 实测：冷启动 `67.8 s` → 热盘 `13.0–15.4 s` → 稳态 `0.83–0.91 s`）。也可以用 `pallax export-aot` 预编译 `.jaxaot` 缓存包。没有 CUDA GPU 时，`pallax` 也能在 CPU 上正常运行单测、CLI 校验和模型后处理工具，只是吞吐低于 GPU。

---

### 12. 下载 DINOv3 权重报 HTTP 401/403 怎么办？

Meta 的 `facebook/dinov3-*` 为受限仓库，需先在 HuggingFace 页面同意许可，并在运行时通过环境变量传入令牌：

```bash
export HF_TOKEN="hf_your_token_here"
```

DINOv2、SuperPoint+LightGlue、ALIKED、LightGlue 和 RoMa v2 均无需 `HF_TOKEN`。

---

### 13. `pallax` 有没有桌面 GUI？

没有。`pallax` 是纯命令行 / Python API 引擎；如需交互式查看相机轨迹、稀疏点云或网格，直接用官方 **COLMAP GUI** 打开 `database.db` 和 `sparse/0`，或用 **CloudCompare** / **MeshLab** / **Blender** 打开 `*.ply`。

"""End-to-end JAX-CUDA COLMAP pipeline orchestrator (Database + SfM/Global SfM + MVS + Meshing)."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import jax
import numpy as np

from pallax.config import ALIKEDLightGlueConfig, MatchConfig, PipelineConfig
from pallax.data.dataloader import iter_feature_images, list_image_paths
from pallax.data.exif import camera_group_key
from pallax.geometry.camera import Camera
from pallax.io.colmap import (
    Reconstruction,
    _atomic_write_text as _atomic_write_text,
    read_reconstruction,
    write_ply,
    write_reconstruction,
)
from pallax.kernels.exec_cache import begin_exec_cache_session, end_exec_cache_session
from pallax.kernels.runtime import configure_jax_runtime
from pallax.types import x64_context

if TYPE_CHECKING:
    from pallax.dense.fusion import FusedPointCloud
    from pallax.dense.meshing import TriangleMesh
    from pallax.dense.mvs import DenseViewEstimate
    from pallax.features.sift import ImageFeatures, ImageMeta
    from pallax.geometry.two_view import TwoViewGeometry
    from pallax.geometry.undistort import UndistortedView
    from pallax.solvers.global_sfm import GlobalSfMConfig
    from pallax.solvers.hierarchical import HierarchicalSfMConfig


def _sanitize_json_value(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


@dataclass
class PipelineResult:
    """Complete outputs and timing telemetry of a Pallax pipeline run."""

    reconstruction: Reconstruction
    all_reconstructions: List[Reconstruction]
    undistorted_views: Optional[Dict[int, UndistortedView]]
    dense_estimates: Optional[Dict[int, DenseViewEstimate]]
    fused_cloud: Optional[FusedPointCloud]
    poisson_mesh: Optional[TriangleMesh]
    delaunay_mesh: Optional[TriangleMesh]
    timings_sec: Dict[str, float]
    report: Dict[str, object]


@dataclass
class _Frontend:
    cameras: Dict[int, Camera]
    images: Dict[int, ImageMeta]
    features: Dict[int, ImageFeatures]
    priors: Dict[int, Tuple[np.ndarray, int]]
    match: MatchConfig
    global_descriptors: Optional[Dict[int, np.ndarray]] = None
    romav2_matches: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    gravity_dirs: Optional[Dict[int, np.ndarray]] = None

    @property
    def mean_keypoints(self) -> float:
        if not self.features:
            return 0.0
        return float(np.mean([len(f.keypoints) for f in self.features.values()]))


class _StreamingBatchExtractorQueue:
    """Shape-grouped streaming micro-batch queue overlapping Grain CPU decode with GPU feature extraction.

    Flushes fixed-size same-shape micro-batches to GPU as Grain yields decoded samples,
    preventing full-dataset RAM spikes and keeping background OpenCV decode threads overlapped
    with ALIKED, SuperPoint, and multi-GPU SIFT extraction.
    """

    def __init__(
        self,
        batch_size: int,
        run_batch: Callable[
            [List[np.ndarray], List[Tuple[int, int]], List[Optional[np.ndarray]]],
            List[ImageFeatures],
        ],
        emit: Callable[[int, ImageFeatures], None],
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self._run_batch = run_batch
        self._emit = emit
        self._buckets: Dict[
            Tuple[Tuple[int, ...], str],
            List[Tuple[int, np.ndarray, Tuple[int, int], Optional[np.ndarray]]],
        ] = {}
        self.elapsed_sec: float = 0.0

    def submit(
        self,
        image_id: int,
        image: np.ndarray,
        orig_size: Tuple[int, int],
        mask: Optional[np.ndarray] = None,
    ) -> None:
        key = (tuple(int(d) for d in image.shape), str(image.dtype))
        bucket = self._buckets.setdefault(key, [])
        bucket.append((image_id, image, orig_size, mask))
        if len(bucket) >= self.batch_size:
            self._flush_bucket(bucket)
            bucket.clear()

    def _flush_bucket(
        self,
        items: List[Tuple[int, np.ndarray, Tuple[int, int], Optional[np.ndarray]]],
    ) -> None:
        if not items:
            return
        iids = [it[0] for it in items]
        imgs = [it[1] for it in items]
        sizes = [it[2] for it in items]
        masks = [it[3] for it in items]
        t0 = time.perf_counter()
        extracted = self._run_batch(imgs, sizes, masks)
        self.elapsed_sec += time.perf_counter() - t0
        for iid, feat in zip(iids, extracted, strict=True):
            self._emit(iid, feat)

    def flush(self) -> None:
        for bucket in self._buckets.values():
            if bucket:
                self._flush_bucket(bucket)
        self._buckets.clear()


def _frontend_mode(cfg: PipelineConfig) -> str:
    return cfg.frontend_mode()


def _uses_lightglue(cfg: PipelineConfig, mode: str) -> bool:
    return cfg.uses_lightglue(mode)


def _effective_match_config(cfg: PipelineConfig) -> MatchConfig:
    """Resolve effective matching thresholds and retrieval neighbors for DINO configs."""
    return cfg.effective_match_config()


_MAX_STAGE1_RGB_CACHE_BYTES = 2 * 1024**3  # cap full-res Stage-1 RGB reuse to 2 GiB
_SPARSE_COLOR_THUMB_MAX_DIM = 256


def _compact_meta_rgb(
    rgb: Optional[np.ndarray],
    *,
    keep_full: bool,
    max_thumb_dim: int = _SPARSE_COLOR_THUMB_MAX_DIM,
) -> Optional[np.ndarray]:
    """Keep full RGB for bounded Stage-5 dense reuse, else a contiguous <=256px thumbnail for SfM point coloring."""
    if rgb is None or keep_full or rgb.ndim < 2:
        return rgb
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    lim = max(1, int(max_thumb_dim))
    step = max(1, (max(h, w) + lim - 1) // lim)
    if step <= 1:
        return rgb
    return np.ascontiguousarray(rgb[::step, ::step])


def _load_stored_features(
    db_path: Path,
    img_dir: Path,
    image_names: Optional[List[str]],
    cfg: PipelineConfig,
    *,
    run_matching: bool,
    run_sparse: bool,
) -> _Frontend:
    from pallax.features.sift import load_image_metas
    from pallax.io.database import ColmapDatabase

    with ColmapDatabase(db_path, read_only=True) as db:
        images = db.read_images(image_names)
        if len(images) < 2:
            raise ValueError("Need at least two selected images in database.db")
        cameras = db.read_cameras()
        features = db.read_all_features(
            images.keys() if image_names is not None else None,
            include_descriptors=run_matching or cfg.dino.enabled,
            require_keypoints=True,
        )
        if run_matching and any(len(f.descriptors) != len(f.keypoints) for f in features.values()):
            raise ValueError("Missing or inconsistent descriptors in database.db")
        priors = {
            i: (p.position, p.coordinate_system) for i, p in db.read_pose_priors().items() if i in images
        }
        stored_gravity = {
            i: g for i, g in db.read_gravity_priors().items() if i in images
        } or None
    match_cfg = _effective_match_config(cfg)
    retrieve = run_matching and match_cfg.mode == "dino"
    # Avoid decoding thousands of 3200px RGB images when only sparse 3D point coloring is needed
    if retrieve:
        decode_size = cfg.dino.max_image_size
    elif run_sparse and (not cfg.run_dense or len(images) > 64):
        decode_size = _SPARSE_COLOR_THUMB_MAX_DIM
    else:
        decode_size = cfg.sift.max_image_size
    metas = load_image_metas(
        images,
        img_dir if run_sparse or retrieve else None,
        max_image_size=decode_size,
        config=cfg.dataloader,
    )
    data = _Frontend(cameras, metas, features, priors, match_cfg, gravity_dirs=stored_gravity)
    if retrieve:
        from pallax.nn.dino import DINORetrieverJAX

        if any(m.rgb is None for m in metas.values()):
            raise ValueError("DINO retrieval requires the original images")
        data.global_descriptors = DINORetrieverJAX(cfg.dino).compute_global_descriptors(
            {i: m.rgb for i, m in metas.items()}
        )
    return data


def _extract_features(
    img_dir: Path,
    image_names: Optional[List[str]],
    db_path: Path,
    mode: str,
    run_matching: bool,
    cfg: PipelineConfig,
    n_dev: int,
    timings: Dict[str, float],
    *,
    run_sparse: bool,
    camera_override: Optional[Camera] = None,
    mask_dir: Optional[str | Path] = None,
    single_camera_per_folder: bool = False,
    verbose: bool = True,
) -> _Frontend:
    """Stage 1 (+1b): Stream images via Grain/OpenCV, build cameras, and extract features."""
    from pallax.features.sift import ImageMeta, SiftQueue

    t0 = time.perf_counter()
    cameras: Dict[int, Camera] = {}
    image_metas: Dict[int, ImageMeta] = {}
    features: Dict[int, ImageFeatures] = {}
    pose_priors: Dict[int, Tuple[np.ndarray, int]] = {}

    dino_enabled = bool(cfg.dino.enabled)
    dino_mode = str(cfg.dino.mode).lower() if dino_enabled else ""
    dino_detector = str(cfg.dino.keypoint_detector).lower() if dino_enabled else "sift"
    romav2_enabled = mode == "romav2"

    image_paths = list_image_paths(img_dir, image_names, mask_dir=mask_dir)
    min_images = 2 if run_matching or run_sparse else 1
    if len(image_paths) < min_images:
        raise ValueError(f"Need at least {min_images} images in {img_dir}, found {len(image_paths)}")

    def camera_group(name, exif=None, width=0, height=0):
        return camera_group_key(
            name,
            exif,
            width,
            height,
            single_camera=cfg.sfm.shared_camera,
            per_folder=single_camera_per_folder,
            per_image=cfg.sfm.single_camera_per_image,
        )

    image_ids = {}
    camera_ids = {}
    stored_gravity: Optional[Dict[int, np.ndarray]] = None
    if not run_matching and db_path.is_file():
        from pallax.io.database import ColmapDatabase

        with ColmapDatabase(db_path, read_only=True) as db:
            cameras = db.read_cameras()
            for iid, (name, cid) in db.read_images().items():
                image_ids[name] = iid
                if camera_ids.setdefault(camera_group(name), cid) != cid:
                    raise ValueError("Requested camera grouping conflicts with database.db")
            pose_priors = {i: (p.position, p.coordinate_system) for i, p in db.read_pose_priors().items()}
            stored_gravity = db.read_gravity_priors() or None
    next_iid = max(image_ids.values(), default=0) + 1
    next_cid = max(cameras, default=0) + 1
    masks: Dict[int, np.ndarray] = {}
    dino_rgb_map: Dict[int, np.ndarray] = {}
    orig_sizes: Dict[int, Tuple[int, int]] = {}

    need_detector = mode in ("sift", "sift_lg") and dino_mode != "dense_grid"
    aliked_ext = None
    if need_detector and dino_detector == "aliked":
        from pallax.nn.aliked import ALIKEDPretrainedJAX

        aliked_ext = ALIKEDPretrainedJAX(
            ALIKEDLightGlueConfig(
                enabled=True,
                max_num_keypoints=cfg.sift.max_num_features,
                max_image_size=cfg.sift.max_image_size,
            )
        )
    need_sift = need_detector and aliked_ext is None
    batched = mode in ("aliked", "superpoint") or (aliked_ext is not None) or (need_sift and n_dev > 1)
    need_gray = (mode == "superpoint") or need_sift

    pending_sift = SiftQueue(cfg.sift, features.__setitem__) if (need_sift and not batched) else None
    streaming_queue: Optional[_StreamingBatchExtractorQueue] = None
    batch_timing_key: Optional[str] = None
    if batched and not romav2_enabled:
        if mode in ("aliked", "superpoint") or aliked_ext is not None:
            if aliked_ext is not None:
                extractor = aliked_ext
                batch_timing_key = "aliked_extraction"
            elif mode == "aliked":
                from pallax.nn.aliked import ALIKEDPretrainedJAX

                extractor = ALIKEDPretrainedJAX(cfg.aliked_lightglue)
                batch_timing_key = "aliked_extraction"
            else:
                from pallax.nn import SuperPointJAX

                extractor = SuperPointJAX(cfg.superpoint_lightglue)
                batch_timing_key = "superpoint_extraction"
            streaming_queue = _StreamingBatchExtractorQueue(
                batch_size=4,
                run_batch=lambda imgs, szs, mks, ext=extractor: ext.extract_batch(
                    imgs, orig_sizes=szs, masks=mks, batch_size=4
                ),
                emit=features.__setitem__,
            )
        else:
            from pallax.kernels.distributed import sharded_extract_sift_batch

            sift_bs = max(4, 2 * n_dev)
            streaming_queue = _StreamingBatchExtractorQueue(
                batch_size=sift_bs,
                run_batch=lambda imgs, szs, mks: sharded_extract_sift_batch(
                    imgs, config=cfg.sift, orig_sizes=szs, masks=mks
                ),
                emit=features.__setitem__,
            )

    if romav2_enabled:
        decode_max_size = 1280 if str(cfg.romav2.setting).lower() == "precise" else 1024
    elif mode == "aliked":
        decode_max_size = cfg.aliked_lightglue.max_image_size
    elif mode == "superpoint":
        decode_max_size = cfg.superpoint_lightglue.max_image_size
    else:
        decode_max_size = cfg.sift.max_image_size

    full_rgb_bytes = 0
    for sample in iter_feature_images(
        image_paths,
        image_root=img_dir,
        max_image_size=decode_max_size,
        mask_dir=Path(mask_dir) if mask_dir else None,
        parse_exif=True,
        return_gray=need_gray,
        start_image_id=1,
        config=cfg.dataloader,
    ):
        iid = image_ids.get(sample.name) if image_ids else sample.image_id
        if iid is None:
            iid = next_iid
            next_iid += 1
        gray, rgb_res = sample.gray, sample.rgb
        orig_w, orig_h = sample.orig_w, sample.orig_h
        size = (orig_w, orig_h)
        if dino_enabled or romav2_enabled:
            orig_sizes[iid] = size
            dino_rgb_map[iid] = rgb_res
            if sample.mask is not None:
                masks[iid] = sample.mask

        exif = sample.exif
        if iid not in pose_priors and exif is not None and exif.gps_lat_lon_alt is not None:
            pose_priors[iid] = (np.array(exif.gps_lat_lon_alt, dtype=np.float64), 0)
        exif_focal = exif.focal_length_px if exif is not None else None

        group = camera_group(sample.name, exif, orig_w, orig_h)
        cid = camera_ids.get(camera_group(sample.name), camera_ids.get(group))
        model = camera_override.model if camera_override is not None else cfg.sfm.camera_model
        if cid is None:
            cid = next_cid
            next_cid += 1
            camera_ids[group] = cid
            if camera_override is not None:
                cameras[cid] = Camera(
                    cid, model, orig_w, orig_h, camera_override.params.copy(), prior_focal_length=True
                )
            else:
                cameras[cid] = Camera.from_default(
                    cid,
                    orig_w,
                    orig_h,
                    model=model or "SIMPLE_RADIAL",
                    focal_length=exif_focal,
                    focal_factor=cfg.sfm.default_focal_factor,
                )
        else:
            camera_ids.setdefault(group, cid)
            cam = cameras[cid]
            if (cam.model, cam.width, cam.height) != (model or cam.model, orig_w, orig_h) or (
                camera_override is not None and not np.array_equal(camera_override.params, cam.params)
            ):
                if not run_matching:
                    raise ValueError(
                        f"Incompatible camera parameters for {sample.name}. Enable matching to rebuild."
                    )
                raise ValueError(
                    f"Incompatible camera parameters for {sample.name} "
                    f"({model or cam.model} {orig_w}x{orig_h} vs {cam.model} {cam.width}x{cam.height}); "
                    "disable shared_camera/single_camera_per_folder for mixed-resolution images."
                )

        meta_rgb: Optional[np.ndarray] = None
        if run_sparse and rgb_res is not None:
            keep_full = bool(
                cfg.run_dense and (full_rgb_bytes + int(rgb_res.nbytes) <= _MAX_STAGE1_RGB_CACHE_BYTES)
            )
            if keep_full:
                full_rgb_bytes += int(rgb_res.nbytes)
            meta_rgb = _compact_meta_rgb(rgb_res, keep_full=keep_full)
        image_metas[iid] = ImageMeta(iid, sample.name, cid, meta_rgb)

        if streaming_queue is not None:
            if mode == "aliked" or aliked_ext is not None:
                streaming_queue.submit(iid, rgb_res, size, sample.mask)
            else:
                assert gray is not None
                streaming_queue.submit(iid, gray, size, sample.mask)
        elif pending_sift is not None:
            assert gray is not None
            pending_sift.submit(iid, gray, size, sample.mask)

    romav2_raw_matches: Optional[Dict[Tuple[int, int], np.ndarray]] = None
    global_descriptors: Optional[Dict[int, np.ndarray]] = None
    match_cfg = _effective_match_config(cfg)
    if romav2_enabled:
        from pallax.nn.romav2 import extract_and_match_romav2_collection

        t_rm = time.perf_counter()
        rm_pairs = None
        if match_cfg.mode in ("sequential", "spatial"):
            from pallax.features.matching import generate_image_pairs

            rm_pairs = generate_image_pairs(sorted(dino_rgb_map.keys()), config=match_cfg, pose_priors=pose_priors)
        features, romav2_raw_matches, global_descriptors = extract_and_match_romav2_collection(
            dino_rgb_map,
            orig_sizes,
            config=cfg.romav2,
            pairs=rm_pairs,
            masks=masks,
            min_num_matches=match_cfg.min_num_matches,
            verbose=verbose,
        )
        timings["romav2_extract_match"] = time.perf_counter() - t_rm
    elif streaming_queue is not None:
        streaming_queue.flush()
        if batch_timing_key is not None:
            timings[batch_timing_key] = streaming_queue.elapsed_sec
    elif pending_sift is not None:
        pending_sift.flush()

    timings["feature_extraction"] = time.perf_counter() - t0
    if dino_enabled and not romav2_enabled:
        from pallax.nn.dino import extract_dino_features_collection

        t_dino = time.perf_counter()
        features, global_descriptors = extract_dino_features_collection(
            dino_rgb_map,
            orig_sizes,
            base_features=features if dino_mode != "dense_grid" else None,
            masks=masks,
            config=cfg.dino,
        )
        timings["dino_extraction"] = time.perf_counter() - t_dino
        if verbose:
            d_dim = next((f.descriptors.shape[1] for f in features.values() if f.descriptors.size > 0), 0)
            print(
                f"[Stage 1b: DINO ({cfg.dino.model_name}, mode={dino_mode})] "
                f"desc_dim={d_dim} in {timings['dino_extraction']:.2f}s"
            )

    if stored_gravity is not None:
        stored_gravity = {i: g for i, g in stored_gravity.items() if i in image_metas} or None
    data = _Frontend(
        cameras, image_metas, features, pose_priors, match_cfg, global_descriptors, romav2_raw_matches, stored_gravity
    )
    if verbose:
        if romav2_enabled:
            det_label = f"RoMaV2({cfg.romav2.setting})"
        elif mode == "aliked":
            det_label = f"ALIKED({cfg.aliked_lightglue.model_name})"
        elif mode == "superpoint":
            det_label = "SuperPoint"
        elif dino_mode == "dense_grid":
            det_label = f"DINO-{dino_mode}"
        elif aliked_ext is not None:
            det_label = "ALIKED"
        else:
            det_label = "SIFT"
        print(
            f"[Stage 1: {det_label}] {len(features)} images, mean {data.mean_keypoints:.0f} kpts/img "
            f"in {timings['feature_extraction']:.2f}s"
        )

    return data


def _stage_match_and_verify(
    data: _Frontend, mode: str, cfg: PipelineConfig, n_dev: int, timings: Dict[str, float], *, verbose: bool,
) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], np.ndarray], Dict[Tuple[int, int], TwoViewGeometry]]:
    """Stage 2 & 3: Feature matching and geometric two-view verification."""
    from pallax.features.matching import generate_image_pairs, match_image_pairs_gpu
    from pallax.geometry.two_view import verify_image_pairs_batch

    features, match_cfg = data.features, data.match
    t0 = time.perf_counter()
    if mode == "romav2":
        raw_matches = data.romav2_matches or {}
        pairs = list(raw_matches)
    else:
        pairs = generate_image_pairs(
            sorted(features),
            config=match_cfg,
            features=features,
            pose_priors=data.priors,
            global_descriptors=data.global_descriptors,
        )
        matcher = None
        if mode == "aliked" and cfg.aliked_lightglue.matcher.lower() == "lightglue":
            from pallax.api import _build_lightglue_matcher

            matcher = _build_lightglue_matcher("lightglue_aliked", aliked_cfg=cfg.aliked_lightglue)
        elif mode == "sift_lg":
            from pallax.api import _build_lightglue_matcher

            matcher = _build_lightglue_matcher("lightglue_sift")
        elif mode == "superpoint":
            from pallax.api import _build_lightglue_matcher

            matcher = _build_lightglue_matcher("lightglue_superpoint", superpoint_cfg=cfg.superpoint_lightglue)

        if matcher is not None:
            raw_matches = matcher.match_pairs_gpu(features, pairs, min_num_matches=match_cfg.min_num_matches)
            timings["lightglue_matching"] = time.perf_counter() - t0
        elif n_dev > 1 and match_cfg.mode in ("exhaustive", "dino"):
            from pallax.kernels.distributed import sharded_match_pairs_batch

            raw_matches = sharded_match_pairs_batch(features, pairs, config=match_cfg)
        else:
            raw_matches = match_image_pairs_gpu(features, pairs, config=match_cfg)
    timings["feature_matching"] = time.perf_counter() - t0
    if verbose:
        total_m = sum(m.shape[0] for m in raw_matches.values())
        print(
            f"[Stage 2: Match ({match_cfg.mode})] {len(raw_matches)} matched pairs "
            f"({total_m:,} raw matches) in {timings['feature_matching']:.2f}s"
        )

    t0 = time.perf_counter()
    if n_dev > 1:
        from pallax.kernels.distributed import sharded_verify_two_view_batch

        verify = sharded_verify_two_view_batch
    else:
        verify = verify_image_pairs_batch
    two_view_geoms = verify(
        features,
        raw_matches,
        data.cameras,
        data.images,
        config=cfg.two_view,
        guided_matching=match_cfg.guided_matching,
        match_config=match_cfg,
    )
    timings["geometric_verification"] = time.perf_counter() - t0
    if verbose:
        n_cal = sum(1 for v in two_view_geoms.values() if v.config_type == "CALIBRATED")
        print(
            f"[Stage 3: Verify] {len(two_view_geoms)}/{len(raw_matches)} verified pairs "
            f"({n_cal} calibrated) in {timings['geometric_verification']:.2f}s"
        )

    return pairs, raw_matches, two_view_geoms


def _reuse_pairs(
    db_path: Path, data: _Frontend, *, run_extraction: bool, run_sparse: bool,
) -> tuple[int, int, dict]:
    """Only load geometry needed by SfM. Validate changed features against all their linked pairs."""
    n_matched = n_verified = 0
    geometries = {}
    if db_path.is_file():
        from pallax.io.database import ColmapDatabase

        ids = data.images.keys()
        with ColmapDatabase(db_path, read_only=True) as db:
            if run_extraction:
                existing = db.read_images()
                linked = db.linked_image_ids()
                for iid, meta in data.images.items():
                    if iid in existing and existing[iid] != (meta.name, meta.camera_id):
                        raise ValueError("Image or camera IDs changed. Enable matching to rebuild the image pairs.")
                    if iid in linked and not np.array_equal(
                        db.read_keypoints(iid)[:, :2], data.features[iid].keypoints[:, :2]
                    ):
                        raise ValueError("Features changed. Enable matching to rebuild the image pairs.")
            n_matched = db.count_pairs(ids)
            if run_sparse:
                geometries = db.read_all_two_view_geometries(ids)
                n_verified = len(geometries)
            else:
                n_verified = db.count_pairs(ids, verified=True)
    if run_sparse and not geometries:
        raise ValueError("Sparse reconstruction requires verified image pairs in database.db")
    return n_matched, n_verified, geometries


def _frontend_report(data: _Frontend, cfg: PipelineConfig, mode: str, n_matched: int, n_verified: int) -> dict:
    report = {
        "num_input_images": len(data.images),
        "mean_keypoints_per_image": data.mean_keypoints,
        "num_matched_pairs": n_matched,
        "num_verified_pairs": n_verified,
    }
    if mode == "romav2":
        report["feature_type"] = "romav2"
        report["matcher_type"] = f"romav2_{cfg.romav2.setting}"
    elif mode == "aliked":
        report["feature_type"] = cfg.aliked_lightglue.model_name
        report["matcher_type"] = f"aliked_{cfg.aliked_lightglue.matcher}"
    elif mode == "sift_lg":
        report["feature_type"] = "sift"
        report["matcher_type"] = "lightglue_sift"
    elif mode == "superpoint":
        report["feature_type"] = "superpoint"
        report["matcher_type"] = "lightglue_pretrained"
    if cfg.dino.enabled:
        desc_dim = int(
            next((f.descriptors.shape[1] for f in data.features.values() if f.descriptors.size > 0), 0)
        )
        report["dino_model"] = cfg.dino.model_name
        report["dino_mode"] = cfg.dino.mode.lower()
        report["descriptor_dim"] = desc_dim
    return report


def _save_database(
    db_path: Path,
    data: _Frontend,
    pairs,
    raw_matches,
    two_view_geoms,
    run_extraction: bool,
    run_matching: bool,
    store_pose: bool,
) -> None:
    from pallax.io.database import ColmapDatabase, PosePrior, rebuild_database

    # Partial runs keep unrelated images, pose priors, and rig data in the original database.
    partial = db_path.is_file() and not (run_extraction and run_matching)
    with (ColmapDatabase(db_path) if partial else rebuild_database(db_path)) as db:
        if run_extraction:
            existing = db.read_images() if partial else {}
            stored_cameras = db.read_cameras() if partial else {}
            for cid in sorted(data.cameras.keys() - stored_cameras.keys()):
                db.add_camera(data.cameras[cid], camera_id=cid)
            for iid, meta in sorted(data.images.items()):
                if iid not in existing:
                    db.add_image(meta.name, meta.camera_id, image_id=iid)
                    if iid in data.priors:
                        db.add_pose_prior(PosePrior(iid, *data.priors[iid]))
                db.add_keypoints(iid, data.features[iid].keypoints)
                db.add_descriptors(iid, data.features[iid].descriptors)
        else:
            for cid in {m.camera_id for m in data.images.values()}:
                db.add_camera(data.cameras[cid], camera_id=cid)
            db.replace_matches(pairs, raw_matches)
        if run_matching:
            if run_extraction:
                db.add_matches_batch((i, j, m) for (i, j), m in raw_matches.items())
            db.add_two_view_geometries_batch(
                ((i, j, tvg) for (i, j), tvg in two_view_geoms.items()),
                store_pose=store_pose,
            )


def _stage_reconstruct_sparse(
    ws_dir: Path,
    data: _Frontend,
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    cfg: PipelineConfig,
    timings: Dict[str, float],
    *,
    mapper_type: str = "incremental",
    run_sparse: bool = True,
    global_config: Optional[GlobalSfMConfig] = None,
    hierarchical_config: Optional[HierarchicalSfMConfig] = None,
    gravity_dirs: Optional[Dict[int, np.ndarray]] = None,
    defer_export: bool = False,
    verbose: bool = True,
) -> Tuple[Reconstruction, List[Reconstruction]]:
    """Stage 4: Sparse SfM (incremental, hierarchical, or global) and model export."""
    t0 = time.perf_counter()
    cameras, image_metas, features = data.cameras, data.images, data.features
    pose_priors = data.priors
    cart_priors = None
    if run_sparse and pose_priors:
        from pallax.solvers.global_sfm import convert_pose_priors_to_cartesian

        cart_priors = convert_pose_priors_to_cartesian(pose_priors) or None
    eff_gravity = gravity_dirs if gravity_dirs is not None else data.gravity_dirs
    if not run_sparse:
        rec = Reconstruction(cameras=dict(cameras))
        all_recs = [rec]
    elif mapper_type == "global":
        from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper

        gcfg = global_config or GlobalSfMConfig.from_sfm(cfg.sfm)
        gmapper = GlobalSfMMapper(
            cameras,
            image_metas,
            features,
            two_view_geoms,
            config=gcfg,
            pose_priors=cart_priors,
            gravity_dirs=eff_gravity,
        )
        all_recs = gmapper.reconstruct_all(verbose=verbose)
        if not all_recs:
            raise RuntimeError("GlobalSfM: no model could be initialized")
        rec = all_recs[0]
    elif mapper_type == "hierarchical":
        from pallax.solvers.hierarchical import HierarchicalSfMConfig, run_hierarchical_sfm

        hcfg = hierarchical_config or HierarchicalSfMConfig(sfm_config=cfg.sfm)
        all_recs = run_hierarchical_sfm(
            cameras,
            image_metas,
            features,
            two_view_geoms,
            config=hcfg,
            pose_priors=cart_priors,
            verbose=verbose,
        )
        if not all_recs:
            from pallax.solvers.sfm import IncrementalSfMMapper

            mapper = IncrementalSfMMapper(
                cameras, image_metas, features, two_view_geoms, config=cfg.sfm, pose_priors=cart_priors
            )
            all_recs = [mapper.reconstruct(verbose=verbose)]
        rec = all_recs[0]
    else:
        from pallax.solvers.sfm import IncrementalSfMMapper, reconstruct_multiple_models

        all_recs = reconstruct_multiple_models(
            cameras,
            image_metas,
            features,
            two_view_geoms,
            config=cfg.sfm,
            pose_priors=cart_priors,
            verbose=verbose,
        )
        if not all_recs:
            mapper = IncrementalSfMMapper(
                cameras, image_metas, features, two_view_geoms, config=cfg.sfm, pose_priors=cart_priors
            )
            all_recs = [mapper.reconstruct(verbose=verbose)]
        rec = all_recs[0]
    timings["sparse_sfm"] = time.perf_counter() - t0

    if run_sparse and not defer_export:
        for m_idx, model_rec in enumerate(all_recs):
            write_reconstruction(
                model_rec,
                ws_dir / "sparse" / str(m_idx),
                binary=cfg.export_binary,
                text=cfg.export_text,
            )
    return rec, all_recs


def _stage_dense_and_mesh(
    img_dir: Path,
    ws_dir: Path,
    rec: Reconstruction,
    cfg: PipelineConfig,
    n_dev: int,
    timings: Dict[str, float],
    *,
    mesher: str = "poisson",
    cached_rgbs: Optional[Dict[int, np.ndarray]] = None,
    pending_sparse_recs: Optional[List[Reconstruction]] = None,
    verbose: bool = True,
) -> Tuple[
    Dict[int, UndistortedView],
    Dict[int, DenseViewEstimate],
    FusedPointCloud,
    Optional[TriangleMesh],
    Optional[TriangleMesh],
]:
    """Stages 5, 6 & 7: Undistortion, PatchMatch MVS, stereo fusion, and surface meshing."""
    from pallax.dense.fusion import fuse_dense_views
    from pallax.dense.meshing import (
        _finish_delaunay_from_prep,
        _prepare_delaunay_triangulation,
        count_meshable_points,
        poisson_surface_reconstruction,
    )
    from pallax.dense.mvs import (
        run_patchmatch_mvs,
        select_source_views_and_depth_ranges,
        write_dense_maps,
    )
    from pallax.dense.mvs.io import materialize_dense_estimates
    from pallax.geometry.undistort import (
        prepare_undistorted_export,
        undistort_reconstruction,
        write_undistorted_workspace,
    )
    if n_dev > 1:
        from pallax.kernels.distributed import sharded_patchmatch_mvs

    dense_dir = ws_dir / "dense"
    t0 = time.perf_counter()
    # Run GPU image rectification + single GPU keypoint unprojection on the main thread, then
    # overlap pure-CPU/disk sparse & undistorted workspace exports with GPU-bound PatchMatch MVS.
    undist_views = undistort_reconstruction(
        rec,
        img_dir,
        max_image_size=cfg.mvs.max_image_size,
        output_dir=None,
        loader_config=cfg.dataloader,
        cached_rgbs=cached_rgbs,
    )
    pinhole_rec = prepare_undistorted_export(rec, undist_views)
    timings["undistortion"] = time.perf_counter() - t0

    def _write_sparse_and_undistorted() -> None:
        reuse_pts_dir: Optional[Path] = None
        if pending_sparse_recs:
            for m_idx, model_rec in enumerate(pending_sparse_recs):
                write_reconstruction(
                    model_rec,
                    ws_dir / "sparse" / str(m_idx),
                    binary=cfg.export_binary,
                    text=cfg.export_text,
                )
            if cfg.export_binary and pinhole_rec.points3D is pending_sparse_recs[0].points3D:
                reuse_pts_dir = ws_dir / "sparse" / "0"
        write_undistorted_workspace(
            pinhole_rec,
            undist_views,
            dense_dir,
            max_workers=1,
            reuse_points3d_dir=reuse_pts_dir,
        )

    poisson_mesh: Optional[TriangleMesh] = None
    delaunay_mesh: Optional[TriangleMesh] = None
    t_mvs0 = time.perf_counter()
    # Select source views on the main thread before starting Python-heavy sparse/undistort disk writes
    # so write_reconstruction does not contend on the GIL with view_selection; the I/O thread then
    # overlaps completely with GIL-free GPU PatchMatch MVS + stereo fusion (~600ms).
    src_views_map, depth_ranges = select_source_views_and_depth_ranges(rec, undist_views, cfg.mvs)
    with ThreadPoolExecutor(max_workers=2) as io_pool:
        pre_io_fut = io_pool.submit(_write_sparse_and_undistorted)

        if n_dev > 1 and cfg.mvs.cache_size_gb == 0.0:
            dense_estimates = sharded_patchmatch_mvs(
                undist_views, src_views_map, depth_ranges, config=cfg.mvs, verbose=verbose
            )
        else:
            dense_estimates = run_patchmatch_mvs(
                undist_views,
                src_views_map,
                depth_ranges,
                config=cfg.mvs,
                verbose=verbose,
                return_device_arrays=(cfg.mvs.cache_size_gb == 0.0),
            )
        timings["patchmatch_mvs"] = time.perf_counter() - t_mvs0

        t0 = time.perf_counter()
        fused_cloud = fuse_dense_views(
            undist_views, dense_estimates, config=cfg.fusion, verbose=verbose
        )
        timings["stereo_fusion"] = time.perf_counter() - t0

        # Launch GIL-free C Qhull Delaunay triangulation on a worker thread immediately after
        # stereo fusion so it overlaps with dense D2H readback, disk I/O, and GPU Poisson meshing.
        delaunay_prep_fut = None
        delaunay_skip_msg: Optional[str] = None
        if fused_cloud.xyz.shape[0] > 0 and mesher in ("delaunay", "both"):
            n_valid_delaunay = count_meshable_points(
                fused_cloud.xyz, method="delaunay", min_count=10
            )
            cam_centers = rec.camera_centers()
            finite_cams = (
                np.all(np.isfinite(cam_centers), axis=-1)
                if cam_centers.ndim == 2 and cam_centers.shape[0] > 0
                else np.zeros((0,), dtype=bool)
            )
            if n_valid_delaunay >= 10 and int(finite_cams.sum()) >= 1:
                delaunay_prep_fut = io_pool.submit(
                    _prepare_delaunay_triangulation,
                    fused_cloud.xyz,
                    cam_centers[finite_cams],
                    rgb=fused_cloud.rgb,
                )
            elif verbose:
                delaunay_skip_msg = (
                    f"[Stage 7: Delaunay Mesh] Skipped: {n_valid_delaunay} valid points, "
                    f"{int(finite_cams.sum())} valid camera centers"
                )

        # Ensure sparse/0 and dense/{images,sparse,stereo} directories & files are flushed before writing dense maps.
        pre_io_fut.result()

        # Batch-materialize any device-resident MVS maps on the main thread once, then overlap
        # dense .npy/PNG and fused.ply disk writes with GPU Poisson surface meshing.
        materialize_dense_estimates(dense_estimates)

        def _write_dense_artifacts() -> None:
            write_dense_maps(dense_dir, undist_views, dense_estimates)
            if fused_cloud.xyz.shape[0] > 0:
                write_ply(
                    dense_dir / "fused.ply",
                    fused_cloud.xyz,
                    rgb=fused_cloud.rgb,
                    normals=fused_cloud.normals,
                )

        io_fut = io_pool.submit(_write_dense_artifacts)
        io_joined = False
        delaunay_joined = delaunay_prep_fut is None
        try:
            if fused_cloud.xyz.shape[0] > 0 and mesher in ("poisson", "both", "tsdf"):
                n_valid_poisson = count_meshable_points(
                    fused_cloud.xyz, fused_cloud.normals, method="poisson", min_count=10
                )
                if n_valid_poisson >= 10:
                    t0 = time.perf_counter()
                    if mesher == "tsdf":
                        from pallax.dense.meshing import tsdf_surface_reconstruction

                        poisson_mesh = tsdf_surface_reconstruction(
                            fused_cloud.xyz,
                            fused_cloud.normals,
                            rgb=fused_cloud.rgb,
                            grid_resolution=128,
                            out_ply=dense_dir / "meshed-tsdf.ply",
                        )
                        timings["tsdf_meshing"] = time.perf_counter() - t0
                        if verbose:
                            print(
                                f"[Stage 7: TSDF Mesh] V={poisson_mesh.vertices.shape[0]:,}, "
                                f"F={poisson_mesh.faces.shape[0]:,} in {timings['tsdf_meshing']:.2f}s"
                            )
                    else:
                        poisson_mesh = poisson_surface_reconstruction(
                            fused_cloud.xyz,
                            fused_cloud.normals,
                            rgb=fused_cloud.rgb,
                            grid_resolution=128,
                            out_ply=dense_dir / "meshed-poisson.ply",
                        )
                        timings["poisson_meshing"] = time.perf_counter() - t0
                        if verbose:
                            print(
                                f"[Stage 7: Poisson Mesh] V={poisson_mesh.vertices.shape[0]:,}, "
                                f"F={poisson_mesh.faces.shape[0]:,} in {timings['poisson_meshing']:.2f}s"
                            )
                elif verbose:
                    print(
                        f"[Stage 7: {'TSDF' if mesher == 'tsdf' else 'Poisson'} Mesh] "
                        f"Skipped: only {n_valid_poisson} valid oriented points (< 10)"
                    )

            if delaunay_prep_fut is not None:
                t0 = time.perf_counter()
                delaunay_prep = delaunay_prep_fut.result()
                delaunay_joined = True
                delaunay_mesh = _finish_delaunay_from_prep(
                    delaunay_prep,
                    out_ply=dense_dir / "meshed-delaunay.ply",
                )
                timings["delaunay_meshing"] = time.perf_counter() - t0
                if verbose:
                    print(
                        f"[Stage 7: Delaunay Mesh] V={delaunay_mesh.vertices.shape[0]:,}, "
                        f"F={delaunay_mesh.faces.shape[0]:,} in {timings['delaunay_meshing']:.2f}s"
                    )
            elif delaunay_skip_msg is not None:
                print(delaunay_skip_msg)

            io_fut.result()
            io_joined = True
        finally:
            if not delaunay_joined and delaunay_prep_fut is not None:
                delaunay_prep_fut.result()
            if not io_joined:
                io_fut.result()

    return undist_views, dense_estimates, fused_cloud, poisson_mesh, delaunay_mesh


def run_colmap_pipeline(
    image_dir: str | Path,
    workspace_dir: str | Path,
    config: PipelineConfig | None = None,
    camera_override: Optional[Camera] = None,
    mapper_type: str = "incremental",  # "incremental", "hierarchical", or "global"
    mesher: str = "poisson",  # "poisson", "delaunay", "both", or "none"
    save_database: bool = True,
    verbose: bool = True,
    global_config: Optional[GlobalSfMConfig] = None,
    gravity_dirs: Optional[Dict[int, np.ndarray]] = None,
    image_names: Optional[List[str]] = None,
    mask_dir: Optional[str | Path] = None,
    single_camera_per_folder: bool = False,
    run_sparse: bool = True,
    hierarchical_config: Optional[HierarchicalSfMConfig] = None,
    run_extraction: bool = True,
    run_matching: bool = True,
    aot_cache_dir: Optional[str | Path] = None,
) -> PipelineResult:
    """Execute the full Pallax JAX-CUDA pipeline from raw images to sparse + dense + mesh.

    Outputs written under ``workspace_dir``:
      - ``database.db`` (COLMAP-compatible SQLite database)
      - ``sparse/0/{cameras,images,points3D}.{bin,txt}`` & ``points3D.ply``
      - ``dense/{images,sparse,stereo,fused.ply}``
      - ``dense/meshed-poisson.ply`` and/or ``dense/meshed-delaunay.ply``
      - ``report.json``
    """
    cfg = config or PipelineConfig()
    mapper_norm = str(mapper_type).strip().lower()
    if mapper_norm not in ("incremental", "global", "hierarchical"):
        raise ValueError(
            f"Unknown mapper_type '{mapper_type}'. Expected one of: incremental, global, hierarchical"
        )
    mesher_norm = str(mesher).strip().lower()
    if mesher_norm not in ("poisson", "delaunay", "tsdf", "both", "none"):
        raise ValueError(
            f"Unknown mesher '{mesher}'. Expected one of: poisson, delaunay, tsdf, both, none"
        )
    if cfg.romav2.enabled and run_matching != run_extraction:
        raise ValueError("RoMa v2 jointly extracts and matches features. Enable or disable both stages together.")
    cfg.validate()
    mode = cfg.frontend_mode()

    # Initialize XLA/AOT cache without mutating global jax_enable_x64; scope x64 to pipeline execution.
    configure_jax_runtime(enable_x64=False, aot_cache_dir=aot_cache_dir)

    img_dir = Path(image_dir)
    ws_dir = Path(workspace_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "database.db"

    timings: Dict[str, float] = {}
    t_total_start = time.perf_counter()

    with x64_context(cfg.sfm.global_ba.use_float64):
        from pallax.kernels.distributed import num_devices

        n_dev = num_devices()
        profile_tag = (
            f"{mapper_norm}:{mesher_norm}:{mode}:dense={int(cfg.run_dense)}:"
            f"ext={int(run_extraction)}:m={int(run_matching)}:s={int(run_sparse)}"
        )
        preload_mods = ("scipy.spatial",) if (cfg.run_dense and mesher_norm in ("delaunay", "both")) else ()
        exec_session = begin_exec_cache_session(profile_tag, preload_modules=preload_mods)
        try:
            if verbose:
                print(
                    f"[Pallax] Device={jax.devices()[0]} (x{n_dev}) | "
                    f"Mapper={mapper_norm} | Mesher={mesher_norm} | Workspace={ws_dir}"
                )

            existing_model = None
            if cfg.run_dense and not run_sparse:
                model_dir = ws_dir / "sparse" / "0"
                existing_model = read_reconstruction(model_dir, binary=None)
                if len(existing_model.images) < 2:
                    raise ValueError("Dense reconstruction requires at least two registered images in sparse/0")
                missing_cams = sorted(
                    {im.camera_id for im in existing_model.images.values() if im.camera_id not in existing_model.cameras}
                )
                if missing_cams:
                    raise ValueError(f"Existing sparse/0 reconstruction references missing camera IDs: {missing_cams}")

            cached_rgbs: Optional[Dict[int, np.ndarray]] = None
            pending_sparse_recs: Optional[List[Reconstruction]] = None
            if existing_model is not None and not (run_extraction or run_matching):
                rec, all_recs = existing_model, [existing_model]
                frontend_report = {
                    "num_input_images": len(rec.images),
                    "mean_keypoints_per_image": (
                        float(np.mean([len(im.xys) for im in rec.images.values()])) if rec.images else 0.0
                    ),
                    "num_matched_pairs": 0,
                    "num_verified_pairs": 0,
                }
            else:
                if run_extraction:
                    data = _extract_features(
                        img_dir,
                        image_names,
                        db_path,
                        mode,
                        run_matching,
                        cfg,
                        n_dev,
                        timings,
                        run_sparse=run_sparse,
                        camera_override=camera_override,
                        mask_dir=mask_dir,
                        single_camera_per_folder=single_camera_per_folder,
                        verbose=verbose,
                    )
                else:
                    data = _load_stored_features(
                        db_path,
                        img_dir,
                        image_names,
                        cfg,
                        run_matching=run_matching,
                        run_sparse=run_sparse,
                    )

                if run_matching:
                    pairs, matches, geometries = _stage_match_and_verify(data, mode, cfg, n_dev, timings, verbose=verbose)
                    n_matched, n_verified = len(matches), len(geometries)
                else:
                    pairs, matches = [], {}
                    n_matched, n_verified, geometries = _reuse_pairs(
                        db_path, data, run_extraction=run_extraction, run_sparse=run_sparse,
                    )
                frontend_report = _frontend_report(data, cfg, mode, n_matched, n_verified)
                overlap_db = bool(
                    save_database and (run_extraction or run_matching) and run_sparse and existing_model is None
                )
                defer_sparse_export = bool(run_sparse and cfg.run_dense and existing_model is None)
                if save_database and (run_extraction or run_matching) and not overlap_db:
                    _save_database(
                        db_path,
                        data,
                        pairs,
                        matches,
                        geometries,
                        run_extraction,
                        run_matching,
                        cfg.two_view.compute_relative_pose,
                    )

                if existing_model is not None:
                    del pairs, matches
                    rec, all_recs = existing_model, [existing_model]
                elif overlap_db:
                    # Overlap SQLite database writes (pure CPU/disk) with GPU-accelerated sparse SfM;
                    # mappers deep-copy cameras and treat features/images/two_view_geoms as read-only.
                    with ThreadPoolExecutor(max_workers=1) as db_pool:
                        db_fut = db_pool.submit(
                            _save_database,
                            db_path,
                            data,
                            pairs,
                            matches,
                            geometries,
                            run_extraction,
                            run_matching,
                            cfg.two_view.compute_relative_pose,
                        )
                        rec, all_recs = _stage_reconstruct_sparse(
                            ws_dir,
                            data,
                            geometries,
                            cfg,
                            timings,
                            mapper_type=mapper_norm,
                            run_sparse=run_sparse,
                            global_config=global_config,
                            hierarchical_config=hierarchical_config,
                            gravity_dirs=gravity_dirs,
                            defer_export=defer_sparse_export,
                            verbose=verbose,
                        )
                        db_fut.result()
                    del pairs, matches
                else:
                    del pairs, matches
                    rec, all_recs = _stage_reconstruct_sparse(
                        ws_dir,
                        data,
                        geometries,
                        cfg,
                        timings,
                        mapper_type=mapper_norm,
                        run_sparse=run_sparse,
                        global_config=global_config,
                        hierarchical_config=hierarchical_config,
                        gravity_dirs=gravity_dirs,
                        defer_export=defer_sparse_export,
                        verbose=verbose,
                    )

                if defer_sparse_export and len(rec.images) >= 2:
                    pending_sparse_recs = all_recs
                elif defer_sparse_export:
                    for m_idx, model_rec in enumerate(all_recs):
                        write_reconstruction(
                            model_rec,
                            ws_dir / "sparse" / str(m_idx),
                            binary=cfg.export_binary,
                            text=cfg.export_text,
                        )

                # Harvest eligible Stage-1 decoded RGBs (bounded <= 2 GiB) before freeing frontend data
                # so Stage 5 undistortion skips redundant disk JPEG decoding when resolution suffices.
                cached_rgbs = None
                if cfg.run_dense and len(rec.images) >= 2:
                    mvs_decode_max = int(round(cfg.mvs.max_image_size * 1.45)) if cfg.mvs.max_image_size > 0 else 0
                    cand_rgbs: Dict[int, np.ndarray] = {}
                    total_bytes = 0
                    max_cache_bytes = 2 * 1024**3
                    for iid, reg_img in rec.images.items():
                        meta = data.images.get(iid)
                        if meta is None or meta.rgb is None:
                            continue
                        rgb_arr = meta.rgb
                        if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
                            continue
                        h_c, w_c = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                        cam = rec.cameras.get(reg_img.camera_id)
                        if mvs_decode_max > 0:
                            orig_max = max(int(cam.width), int(cam.height)) if cam is not None else max(w_c, h_c)
                            needed = min(orig_max, mvs_decode_max)
                            if max(w_c, h_c) + 1 < needed:
                                continue
                        elif cam is not None and (w_c != int(cam.width) or h_c != int(cam.height)):
                            continue
                        n_b = int(rgb_arr.nbytes)
                        if total_bytes + n_b > max_cache_bytes:
                            break
                        cand_rgbs[iid] = rgb_arr
                        total_bytes += n_b
                    if cand_rgbs:
                        cached_rgbs = cand_rgbs
                # Release decoded images, descriptors and pair data before allocating dense maps.
                del data, geometries

            undist_views: Optional[Dict[int, UndistortedView]] = None
            dense_estimates: Optional[Dict[int, DenseViewEstimate]] = None
            fused_cloud: Optional[FusedPointCloud] = None
            poisson_mesh: Optional[TriangleMesh] = None
            delaunay_mesh: Optional[TriangleMesh] = None
            if cfg.run_dense and len(rec.images) >= 2:
                missing_rec_cams = sorted(
                    {im.camera_id for im in rec.images.values() if im.camera_id not in rec.cameras}
                )
                if missing_rec_cams:
                    raise ValueError(f"Reconstruction references missing camera IDs before dense stage: {missing_rec_cams}")
                if mask_dir:
                    cfg = replace(
                        cfg,
                        mvs=replace(cfg.mvs, mask_path=cfg.mvs.mask_path or str(mask_dir)),
                        fusion=replace(cfg.fusion, mask_path=cfg.fusion.mask_path or str(mask_dir)),
                    )
                undist_views, dense_estimates, fused_cloud, poisson_mesh, delaunay_mesh = _stage_dense_and_mesh(
                    img_dir,
                    ws_dir,
                    rec,
                    cfg,
                    n_dev,
                    timings,
                    mesher=mesher_norm,
                    cached_rgbs=cached_rgbs,
                    pending_sparse_recs=pending_sparse_recs,
                    verbose=verbose,
                )
                cached_rgbs = None

            timings["total"] = time.perf_counter() - t_total_start

            raw_report: Dict[str, object] = {
                "device": str(jax.devices()[0]),
                "num_devices": n_dev,
                "dataloader": f"{cfg.dataloader.backend}+{cfg.dataloader.image_decoder}",
                "mapper_type": mapper_norm,
                **frontend_report,
                "num_models": len(all_recs),
                "sparse_summary": rec.summary(),
                "dense_num_points": int(fused_cloud.xyz.shape[0]) if fused_cloud is not None else 0,
                "poisson_mesh_faces": int(poisson_mesh.faces.shape[0]) if poisson_mesh is not None else 0,
                "delaunay_mesh_faces": int(delaunay_mesh.faces.shape[0]) if delaunay_mesh is not None else 0,
                "timings_sec": {k: round(v, 3) for k, v in timings.items()},
            }
            report = _sanitize_json_value(raw_report)
            assert isinstance(report, dict)
            _atomic_write_text(ws_dir / "report.json", json.dumps(report, indent=2, allow_nan=False))
            if verbose:
                print(f"[Pallax] Complete in {timings['total']:.2f}s | Report saved to {ws_dir / 'report.json'}")
            return PipelineResult(
                reconstruction=rec,
                all_reconstructions=all_recs,
                undistorted_views=undist_views,
                dense_estimates=dense_estimates,
                fused_cloud=fused_cloud,
                poisson_mesh=poisson_mesh,
                delaunay_mesh=delaunay_mesh,
                timings_sec=timings,
                report=report,
            )
        finally:
            end_exec_cache_session(exec_session)


__all__ = ["PipelineResult", "run_colmap_pipeline"]

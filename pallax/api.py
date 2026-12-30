"""Pure in-memory JAX-first functional API for 3D reconstruction (zero mandatory SQLite/INI).

Provides clean composable array/PyTree entry points covering the full stack:
  ``extract_features`` -> ``match_features`` -> ``verify_two_view`` ->
  ``reconstruct_sparse`` -> ``bundle_adjust`` / ``bundle_adjust_scene`` ->
  ``reconstruct_dense`` -> ``reconstruct_mesh`` (plus one-shot :func:`reconstruct`).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import inspect
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.config import (
    ALIKEDLightGlueConfig,
    BAConfig,
    DINOConfig,
    FusionConfig,
    GlobalSfMConfig,
    HierarchicalSfMConfig,
    MatchConfig,
    MVSConfig,
    PipelineConfig,
    SfMConfig,
    SiftConfig,
    SuperPointLightGlueConfig,
    TwoViewConfig,
)
from pallax.dense.fusion import FusedPointCloud, fuse_dense_views
from pallax.dense.meshing import (
    TriangleMesh,
    count_meshable_points,
    delaunay_surface_reconstruction,
    poisson_surface_reconstruction,
)
from pallax.dense.mvs import (
    DenseViewEstimate,
    run_patchmatch_mvs,
    select_source_views_and_depth_ranges,
)
from pallax.features.matching import (
    generate_image_pairs,
    match_image_pairs_gpu,
)
from pallax.features.sift import ImageFeatures, ImageMeta, extract_sift_batch_gpu
from pallax.geometry.camera import Camera
from pallax.geometry.se3 import qvec_to_rotmat_np
from pallax.geometry.two_view import TwoViewGeometry, verify_image_pairs_batch
from pallax.geometry.undistort import UndistortedView, undistort_views_batch
from pallax.io.colmap import Reconstruction
from pallax.kernels.runtime import batch_project_observations
from pallax.solvers.bundle_adjustment import (
    BAResult,
    run_bundle_adjustment,
    run_bundle_adjustment_scene,
)
from pallax.solvers.global_sfm import GlobalSfMMapper
from pallax.solvers.hierarchical import run_hierarchical_sfm
from pallax.solvers.sfm import IncrementalSfMMapper
from pallax.types import (
    SceneState,
    pack_reconstruction_arrays,
    unpack_reconstruction_arrays,
    x64_context,
)

ImageLike = np.ndarray | jax.Array


@dataclass(frozen=True)
class ReconstructionOutput:
    """In-memory outputs of a functional :func:`reconstruct` run."""

    reconstruction: Reconstruction
    scene_state: SceneState
    features: Dict[int, ImageFeatures]
    matches: Dict[Tuple[int, int], np.ndarray]
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry]
    undistorted_views: Optional[Dict[int, UndistortedView]] = None
    dense_estimates: Optional[Dict[int, DenseViewEstimate]] = None
    fused_cloud: Optional[FusedPointCloud] = None
    mesh: Optional[TriangleMesh] = None


def _normalize_image_entries(
    images: Sequence[ImageLike] | Mapping[int, ImageLike],
) -> Dict[int, ImageLike]:
    """Normalize a sequence or mapping of images to ``{int_id: array}`` without forcing D2H on ``jax.Array``."""
    if isinstance(images, Mapping):
        return {int(k): (v if isinstance(v, jax.Array) else np.asarray(v)) for k, v in images.items()}
    return {i + 1: (img if isinstance(img, jax.Array) else np.asarray(img)) for i, img in enumerate(images)}


def _normalize_image_map(
    images: Sequence[ImageLike] | Mapping[int, ImageLike],
) -> Dict[int, np.ndarray]:
    """Normalize images to host ``np.ndarray`` map using a single batched ``jax.device_get`` when needed."""
    entries = _normalize_image_entries(images)
    jax_keys = [k for k, v in entries.items() if isinstance(v, jax.Array)]
    if jax_keys:
        fetched = jax.device_get([entries[k] for k in jax_keys])
        for k, arr in zip(jax_keys, fetched):
            entries[k] = np.asarray(arr)
    return {k: np.asarray(v) for k, v in entries.items()}


def _ensure_rgb_u8(img: np.ndarray) -> np.ndarray:
    """Normalize 2D gray, ``(H, W, 1)``, ``(H, W, 3)``, or ``(H, W, 4)`` arrays to ``uint8`` RGB."""
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3) or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty image array, got shape {arr.shape}")
    if arr.ndim == 2:
        rgb = np.repeat(arr[:, :, None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        rgb = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        rgb = arr[..., :3]
    else:
        raise ValueError(f"Unsupported image array shape {arr.shape}; expected (H,W), (H,W,1), (H,W,3), or (H,W,4)")
    orig_dtype = rgb.dtype
    if orig_dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    rf = rgb.astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(rf))):
        rf = np.nan_to_num(rf, nan=0.0, posinf=0.0, neginf=0.0)
    if orig_dtype == np.uint16:
        rf = rf * np.float32(255.0 / 65535.0)
    elif rf.size > 0:
        rmax = float(rf.max())
        if rmax > 255.5:
            rf = rf * np.float32(255.0 / 65535.0)
        elif rmax <= 1.5:
            rf = rf * np.float32(255.0)
    return np.ascontiguousarray(np.clip(np.round(rf), 0.0, 255.0).astype(np.uint8))


@jax.jit
def _normalize_rgb_to_u8_jax(rgb: jax.Array) -> jax.Array:
    """On-device float/uint16 -> uint8 RGB range normalization without host sync."""
    orig_u16 = rgb.dtype == jnp.uint16
    rf = rgb.astype(jnp.float32)
    rf = jnp.where(jnp.isfinite(rf), rf, jnp.float32(0.0))
    if orig_u16:
        rf = rf * jnp.float32(255.0 / 65535.0)
    else:
        rmax = jnp.max(rf)
        scale = jnp.where(
            rmax > jnp.float32(255.5),
            jnp.float32(255.0 / 65535.0),
            jnp.where(rmax <= jnp.float32(1.5), jnp.float32(255.0), jnp.float32(1.0)),
        )
        rf = rf * scale
    return jnp.clip(jnp.round(rf), jnp.float32(0.0), jnp.float32(255.0)).astype(jnp.uint8)


def _ensure_rgb_jax(img: jax.Array) -> jax.Array:
    """Normalize a device ``jax.Array`` image to ``(H, W, 3) uint8`` entirely on device."""
    if img.size == 0 or img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Expected non-empty image array, got shape {img.shape}")
    if img.ndim == 2:
        rgb = jnp.repeat(img[:, :, None], 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 1:
        rgb = jnp.repeat(img, 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] in (3, 4):
        rgb = img[..., :3]
    else:
        raise ValueError(f"Unsupported image array shape {img.shape}; expected (H,W), (H,W,1), (H,W,3), or (H,W,4)")
    if rgb.dtype == jnp.uint8:
        return rgb
    return _normalize_rgb_to_u8_jax(rgb)


def _ensure_rgb_preserving_device(img: ImageLike) -> ImageLike:
    """Normalize image to ``(H, W, 3) uint8``, keeping ``jax.Array`` on device and ``np.ndarray`` on host."""
    return _ensure_rgb_jax(img) if isinstance(img, jax.Array) else _ensure_rgb_u8(img)


def _rgb_to_gray_f32(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim not in (2, 3) or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty image array, got shape {arr.shape}")
    orig_dtype = arr.dtype
    if arr.ndim == 2:
        g = arr.astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        g = arr[..., 0].astype(np.float32, copy=False)
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        af = arr[..., :3].astype(np.float32, copy=False)
        g = (0.299 * af[..., 0] + 0.587 * af[..., 1] + 0.114 * af[..., 2]).astype(np.float32)
    else:
        raise ValueError(f"Unsupported image array shape {arr.shape}")
    if not bool(np.all(np.isfinite(g))):
        g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    if orig_dtype == np.uint16:
        g = g * np.float32(1.0 / 65535.0)
    elif orig_dtype == np.uint8:
        g = g * np.float32(1.0 / 255.0)
    elif g.size > 0:
        gmax = float(g.max())
        if gmax > 255.5:
            g = g * np.float32(1.0 / 65535.0)
        elif gmax > 1.5:
            g = g * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(np.clip(g, 0.0, 1.0), dtype=np.float32)


@partial(jax.jit, static_argnames=("out_h", "out_w"))
def _rgb_to_gray_resize_jax(img: jax.Array, out_h: int, out_w: int) -> jax.Array:
    """On-device BT.601 grayscale conversion, [0, 1] normalization, and optional bilinear resize."""
    orig_u16 = img.dtype == jnp.uint16
    orig_u8 = img.dtype == jnp.uint8
    if img.ndim == 2:
        g = img.astype(jnp.float32)
    elif img.shape[-1] == 1:
        g = img[..., 0].astype(jnp.float32)
    else:
        af = img[..., :3].astype(jnp.float32)
        g = jnp.float32(0.299) * af[..., 0] + jnp.float32(0.587) * af[..., 1] + jnp.float32(0.114) * af[..., 2]
    g = jnp.where(jnp.isfinite(g), g, jnp.float32(0.0))
    if orig_u16:
        g = g * jnp.float32(1.0 / 65535.0)
    elif orig_u8:
        g = g * jnp.float32(1.0 / 255.0)
    else:
        gmax = jnp.max(g)
        scale = jnp.where(
            gmax > jnp.float32(255.5),
            jnp.float32(1.0 / 65535.0),
            jnp.where(gmax > jnp.float32(1.5), jnp.float32(1.0 / 255.0), jnp.float32(1.0)),
        )
        g = g * scale
    g = jnp.clip(g, jnp.float32(0.0), jnp.float32(1.0))
    if g.shape[0] != out_h or g.shape[1] != out_w:
        g = jax.image.resize(g, (out_h, out_w), method="bilinear")
    return g


def _rgb_to_gray_jax(img: jax.Array, max_image_size: int) -> jax.Array:
    if img.size == 0 or img.ndim not in (2, 3) or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Expected non-empty image array, got shape {img.shape}")
    if img.ndim == 3 and img.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Unsupported image array shape {img.shape}")
    h, w = int(img.shape[0]), int(img.shape[1])
    max_dim = max(w, h)
    if max_image_size > 0 and max_dim > max_image_size:
        ratio = max_image_size / float(max_dim)
        out_w = max(16, int(round(w * ratio)))
        out_h = max(16, int(round(h * ratio)))
    else:
        out_w, out_h = w, h
    return _rgb_to_gray_resize_jax(img, out_h, out_w)


def _resize_gray_f32(gray: np.ndarray, max_image_size: int) -> np.ndarray:
    h, w = int(gray.shape[0]), int(gray.shape[1])
    max_dim = max(w, h)
    if max_image_size <= 0 or max_dim <= max_image_size:
        return gray
    ratio = max_image_size / float(max_dim)
    new_w = max(16, int(round(w * ratio)))
    new_h = max(16, int(round(h * ratio)))
    try:
        import cv2  # type: ignore

        return np.ascontiguousarray(cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA), dtype=np.float32)
    except Exception:
        from PIL import Image

        im = Image.fromarray(gray, mode="F").resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.asarray(im, dtype=np.float32))


def _build_lightglue_matcher(
    matcher_type: str,
    *,
    superpoint_cfg: Optional[SuperPointLightGlueConfig] = None,
    aliked_cfg: Optional[ALIKEDLightGlueConfig] = None,
) -> Any:
    """Shared LightGlue neural matcher factory used by both ``pallax.api`` and ``pallax.pipeline``."""
    from pallax.nn.lightglue import PretrainedLightGlueJAX

    mtype = str(matcher_type).strip().lower()
    feat_kind = (
        "superpoint"
        if "superpoint" in mtype
        else ("aliked" if "aliked" in mtype else "sift")
    )
    if feat_kind == "superpoint" and superpoint_cfg is not None:
        return PretrainedLightGlueJAX(superpoint_cfg)
    if feat_kind == "aliked" and aliked_cfg is not None:
        return PretrainedLightGlueJAX(
            features="aliked",
            weights_path=aliked_cfg.lightglue_weights_path,
            filter_threshold=aliked_cfg.filter_threshold,
            depth_confidence=aliked_cfg.depth_confidence,
            use_fp16_tc=aliked_cfg.use_fp16_tc,
            cache_dir=aliked_cfg.cache_dir,
        )
    if superpoint_cfg is not None:
        return PretrainedLightGlueJAX(
            features=feat_kind,
            filter_threshold=superpoint_cfg.filter_threshold,
            depth_confidence=superpoint_cfg.depth_confidence,
            use_fp16_tc=superpoint_cfg.use_fp16_tc,
            cache_dir=superpoint_cfg.cache_dir,
        )
    if aliked_cfg is not None:
        return PretrainedLightGlueJAX(
            features=feat_kind,
            weights_path=None,
            filter_threshold=aliked_cfg.filter_threshold,
            depth_confidence=aliked_cfg.depth_confidence,
            use_fp16_tc=aliked_cfg.use_fp16_tc,
            cache_dir=aliked_cfg.cache_dir,
        )
    return PretrainedLightGlueJAX(features=feat_kind)


def _extract_features_from_entries(
    img_map: Dict[int, ImageLike],
    *,
    backend: str,
    config: Optional[object],
    masks: Optional[Mapping[int, Optional[np.ndarray]]],
    extractor: Optional[Any],
    already_rgb_u8: bool = False,
) -> Dict[int, ImageFeatures]:
    iids = sorted(img_map.keys())
    if not iids:
        return {}
    mode = str(backend).strip().lower()
    mask_list = [masks.get(i) if masks is not None else None for i in iids]

    if mode == "sift":
        sift_cfg = config if isinstance(config, SiftConfig) else SiftConfig()
        orig_sizes = [(int(img_map[i].shape[1]), int(img_map[i].shape[0])) for i in iids]
        grays = [
            (
                _rgb_to_gray_jax(img_map[i], sift_cfg.max_image_size)
                if isinstance(img_map[i], jax.Array)
                else _resize_gray_f32(_rgb_to_gray_f32(img_map[i]), sift_cfg.max_image_size)
            )
            for i in iids
        ]
        feats = extract_sift_batch_gpu(grays, config=sift_cfg, orig_sizes=orig_sizes, masks=mask_list)
        return dict(zip(iids, feats))

    if mode == "aliked":
        if extractor is None:
            from pallax.nn.aliked import ALIKEDPretrainedJAX

            al_cfg = config if isinstance(config, ALIKEDLightGlueConfig) else ALIKEDLightGlueConfig(enabled=True)
            extractor = ALIKEDPretrainedJAX(al_cfg)
        rgb_list = [img_map[i] if already_rgb_u8 else _ensure_rgb_preserving_device(img_map[i]) for i in iids]
        feats = extractor.extract_batch(rgb_list, masks=mask_list)
        return dict(zip(iids, feats))

    if mode == "superpoint":
        if extractor is None:
            from pallax.nn.superpoint import SuperPointJAX

            sp_cfg = config if isinstance(config, SuperPointLightGlueConfig) else SuperPointLightGlueConfig(enabled=True)
            extractor = SuperPointJAX(sp_cfg)
        rgb_list = [img_map[i] if already_rgb_u8 else _ensure_rgb_preserving_device(img_map[i]) for i in iids]
        feats = extractor.extract_batch(rgb_list, masks=mask_list)
        return dict(zip(iids, feats))

    if mode == "dino":
        from pallax.nn.dino import extract_dino_features_collection

        d_cfg = config if isinstance(config, DINOConfig) else DINOConfig(enabled=True, mode="dense_grid")
        rgb_map = (
            img_map
            if already_rgb_u8
            else {i: _ensure_rgb_preserving_device(img_map[i]) for i in iids}
        )
        orig_sizes = {i: (int(rgb_map[i].shape[1]), int(rgb_map[i].shape[0])) for i in iids}
        base_feats = None
        if str(d_cfg.mode).strip().lower() != "dense_grid":
            base_feats = _extract_features_from_entries(
                rgb_map,
                backend=d_cfg.keypoint_detector,
                config=None,
                masks=masks,
                extractor=None,
                already_rgb_u8=True,
            )
        feats, _ = extract_dino_features_collection(
            rgb_map,
            orig_sizes,
            base_features=base_feats,
            config=d_cfg,
            masks=dict(zip(iids, mask_list)),
            backbone=extractor,
        )
        return feats

    raise ValueError(f"Unknown feature backend '{backend}'. Expected one of: sift, aliked, superpoint, dino")


def extract_features(
    images: Sequence[ImageLike] | Mapping[int, ImageLike],
    *,
    backend: str = "sift",
    config: Optional[object] = None,
    masks: Optional[Mapping[int, Optional[np.ndarray]]] = None,
    extractor: Optional[Any] = None,
) -> Dict[int, ImageFeatures]:
    """Extract local features in memory using SIFT, ALIKED (NNX), SuperPoint (NNX), or DINO (NNX).

    Accepts host ``np.ndarray`` or device-resident ``jax.Array`` images (keeping ``jax.Array``
    inputs on device without D2H round-trips). Pass a pre-instantiated ``extractor``
    (``ALIKEDPretrainedJAX``, ``SuperPointJAX``, or ``DINOBackboneJAX``) to reuse loaded Flax NNX
    weights across repeated calls.
    """
    img_map = _normalize_image_entries(images)
    return _extract_features_from_entries(
        img_map,
        backend=backend,
        config=config,
        masks=masks,
        extractor=extractor,
        already_rgb_u8=False,
    )


def match_features(
    features: Dict[int, ImageFeatures],
    *,
    pairs: Optional[Sequence[Tuple[int, int]]] = None,
    config: Optional[MatchConfig] = None,
    global_descriptors: Optional[Dict[int, np.ndarray]] = None,
    lightglue_config: Optional[SuperPointLightGlueConfig | ALIKEDLightGlueConfig] = None,
    matcher: Optional[Any] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Match extracted features on GPU using cuBLAS brute-force or Flax NNX LightGlue.

    Pass a pre-instantiated ``matcher`` (``PretrainedLightGlueJAX``) to reuse loaded
    Flax NNX weights across repeated calls.
    """
    cfg = config or MatchConfig()
    iids = sorted(features.keys())
    if pairs is None:
        cand_pairs = generate_image_pairs(
            iids, features=features, config=cfg, global_descriptors=global_descriptors
        )
    else:
        cand_pairs = list(pairs)

    mtype = str(cfg.matcher_type).strip().lower()
    if mtype.startswith("lightglue"):
        if matcher is None:
            matcher = _build_lightglue_matcher(
                mtype,
                superpoint_cfg=lightglue_config if isinstance(lightglue_config, SuperPointLightGlueConfig) else None,
                aliked_cfg=lightglue_config if isinstance(lightglue_config, ALIKEDLightGlueConfig) else None,
            )
        return matcher.match_pairs_gpu(features, cand_pairs, min_num_matches=cfg.min_num_matches)
    return match_image_pairs_gpu(features, cand_pairs, config=cfg)


def verify_two_view(
    features: Dict[int, ImageFeatures],
    matches: Dict[Tuple[int, int], np.ndarray],
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    *,
    config: Optional[TwoViewConfig] = None,
    guided_matching: bool = False,
    match_config: Optional[MatchConfig] = None,
) -> Dict[Tuple[int, int], TwoViewGeometry]:
    """Run batched GPU two-view RANSAC geometric verification."""
    return verify_image_pairs_batch(
        features,
        matches,
        cameras,
        image_metas,
        config=config or TwoViewConfig(),
        guided_matching=guided_matching,
        match_config=match_config,
    )


def reconstruct_sparse(
    cameras: Dict[int, Camera],
    image_metas: Dict[int, ImageMeta],
    features: Dict[int, ImageFeatures],
    two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    *,
    mode: str = "incremental",
    config: Optional[SfMConfig | GlobalSfMConfig | HierarchicalSfMConfig] = None,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
    verbose: bool = False,
) -> Reconstruction:
    """Run Incremental, Global (GLOMAP), or Hierarchical SfM purely in memory."""
    m = str(mode).strip().lower()
    if m == "incremental":
        sfm_cfg = config if isinstance(config, SfMConfig) else SfMConfig()
        mapper = IncrementalSfMMapper(
            cameras, image_metas, features, two_view_geoms, config=sfm_cfg, pose_priors=pose_priors
        )
        return mapper.reconstruct(verbose=verbose)
    if m == "global":
        g_cfg = config if isinstance(config, GlobalSfMConfig) else GlobalSfMConfig()
        mapper = GlobalSfMMapper(
            cameras, image_metas, features, two_view_geoms, config=g_cfg, pose_priors=pose_priors
        )
        return mapper.reconstruct(verbose=verbose)
    if m == "hierarchical":
        h_cfg = config if isinstance(config, HierarchicalSfMConfig) else HierarchicalSfMConfig()
        models = run_hierarchical_sfm(
            cameras, image_metas, features, two_view_geoms, config=h_cfg, pose_priors=pose_priors, verbose=verbose
        )
        if not models:
            return Reconstruction(cameras=deepcopy(cameras))
        return max(models, key=lambda r: (len(r.images), len(r.points3D)))
    raise ValueError(f"Unknown SfM mode '{mode}'. Expected one of: incremental, global, hierarchical")


def bundle_adjust(
    reconstruction: Reconstruction,
    *,
    config: Optional[BAConfig] = None,
    fixed_image_ids: Optional[Sequence[int]] = None,
    pose_priors: Optional[Dict[int, np.ndarray]] = None,
) -> Tuple[Reconstruction, BAResult]:
    """Run GPU Bundle Adjustment directly on a :class:`Reconstruction` and return ``(refined_rec, BAResult)``.

    Uses scoped :func:`x64_context` so ``use_float64=True`` never leaks global ``jax_enable_x64`` state.
    """
    ba_cfg = config or BAConfig()
    missing_cams = sorted(
        {img.camera_id for img in reconstruction.images.values() if img.camera_id not in reconstruction.cameras}
    )
    if missing_cams:
        raise KeyError(f"bundle_adjust() missing camera_ids in reconstruction.cameras: {missing_cams}")

    pack_dtype = np.float64 if ba_cfg.use_float64 else np.float32
    (
        Rs_init,
        ts_init,
        pts_init,
        cam_u_init,
        img_cam_idx,
        obs_img,
        _obs_cam,
        obs_pt,
        obs_xy,
        img_ids,
        pt_ids,
        cam_ids,
    ) = pack_reconstruction_arrays(reconstruction, dtype=pack_dtype)
    if not img_ids or not cam_ids or not pt_ids or obs_xy.shape[0] == 0:
        empty_res = BAResult(
            Rs=Rs_init.astype(np.float64, copy=False),
            ts=ts_init.astype(np.float64, copy=False),
            pts3d=pts_init.astype(np.float64, copy=False),
            cam_unified=cam_u_init.astype(np.float64, copy=False),
            initial_cost=0.0,
            final_cost=0.0,
            initial_rmse=0.0,
            final_rmse=0.0,
            num_iterations=0,
            solver_mode="noop",
        )
        return deepcopy(reconstruction), empty_res

    cams = [reconstruction.cameras[c] for c in cam_ids]
    fixed_mask: Optional[np.ndarray] = None
    if fixed_image_ids is not None:
        fixed_set = {int(iid) for iid in fixed_image_ids}
        fixed_mask = np.array([iid in fixed_set for iid in img_ids], dtype=bool)
    prior_pos = None
    prior_w = None
    if pose_priors:
        prior_pos = np.zeros((len(img_ids), 3), dtype=np.float64)
        prior_w = np.zeros((len(img_ids), 3), dtype=np.float64)
        default_w = float(ba_cfg.pose_prior_weight if ba_cfg.pose_prior_weight > 0.0 else 1.0)
        for idx, iid in enumerate(img_ids):
            if iid in pose_priors:
                p_arr = np.asarray(pose_priors[iid], dtype=np.float64).reshape(3)
                if np.all(np.isfinite(p_arr)):
                    prior_pos[idx] = p_arr
                    prior_w[idx] = default_w

    with x64_context(ba_cfg.use_float64):
        res = run_bundle_adjustment(
            Rs_init.astype(np.float64, copy=False),
            ts_init.astype(np.float64, copy=False),
            pts_init.astype(np.float64, copy=False),
            cams,
            img_cam_idx,
            obs_img,
            obs_pt,
            obs_xy.astype(np.float64, copy=False),
            fixed_img_mask=fixed_mask,
            pose_prior_positions=prior_pos,
            pose_prior_weights=prior_w,
            config=ba_cfg,
            return_obs_errors=True,
        )
        obs_err = res.obs_errors
        if obs_err is None:
            proj, _ = batch_project_observations(
                res.Rs, res.ts, res.cam_unified[img_cam_idx], res.pts3d, obs_img, obs_pt
            )
            obs_err = np.linalg.norm(proj - obs_xy.astype(np.float64, copy=False), axis=-1)
        else:
            obs_err = np.asarray(obs_err, dtype=np.float64)

    valid_obs = np.isfinite(obs_err)
    n_pts = len(pt_ids)
    err_sum = np.bincount(obs_pt[valid_obs], weights=obs_err[valid_obs], minlength=n_pts)
    err_cnt = np.bincount(obs_pt[valid_obs], minlength=n_pts)
    point_errors = np.where(err_cnt > 0, err_sum / np.maximum(err_cnt, 1), np.nan)

    refined = unpack_reconstruction_arrays(
        reconstruction,
        res.Rs,
        res.ts,
        res.pts3d,
        res.cam_unified,
        img_ids,
        pt_ids,
        cam_ids,
        point_errors=point_errors,
    )
    return refined, res


def bundle_adjust_scene(
    scene: SceneState,
    *,
    cameras: Optional[Sequence[Camera]] = None,
    config: Optional[BAConfig] = None,
    fixed_img_mask: Optional[np.ndarray | jax.Array] = None,
    pose_prior_positions: Optional[np.ndarray | jax.Array] = None,
    pose_prior_weights: Optional[np.ndarray | jax.Array] = None,
    return_obs_errors: bool = False,
) -> Tuple[SceneState, BAResult]:
    """Run GPU Bundle Adjustment directly on a device-resident :class:`SceneState` PyTree.

    Avoids Python ``Reconstruction`` dict packing/unpacking and scopes ``jax_enable_x64`` cleanly.
    """
    ba_cfg = config or BAConfig()
    with x64_context(ba_cfg.use_float64):
        return run_bundle_adjustment_scene(
            scene,
            cameras=list(cameras) if cameras is not None else None,
            fixed_img_mask=fixed_img_mask,
            pose_prior_positions=pose_prior_positions,
            pose_prior_weights=pose_prior_weights,
            config=ba_cfg,
            return_obs_errors=return_obs_errors,
        )


def reconstruct_dense(
    reconstruction: Reconstruction,
    images: Sequence[ImageLike] | Mapping[int, ImageLike],
    *,
    mvs_config: Optional[MVSConfig] = None,
    fusion_config: Optional[FusionConfig] = None,
    return_device_arrays: bool = False,
    verbose: bool = False,
) -> Tuple[Dict[int, UndistortedView], Dict[int, DenseViewEstimate], FusedPointCloud]:
    """Run GPU undistortion, PatchMatch MVS, and stereo fusion purely in memory."""
    if len(reconstruction.images) < 2:
        raise ValueError("reconstruct_dense() requires a reconstruction with at least 2 registered images")
    mcfg = mvs_config or MVSConfig()
    fcfg = fusion_config or FusionConfig()
    img_map = _normalize_image_entries(images)
    reg_iids = sorted(reconstruction.images.keys())
    missing = [iid for iid in reg_iids if iid not in img_map]
    if missing:
        raise KeyError(f"reconstruct_dense() missing images for registered image_ids: {missing}")
    missing_cams = sorted(
        {
            reconstruction.images[iid].camera_id
            for iid in reg_iids
            if reconstruction.images[iid].camera_id not in reconstruction.cameras
        }
    )
    if missing_cams:
        raise KeyError(f"reconstruct_dense() missing camera_ids in reconstruction.cameras: {missing_cams}")

    rgbs = [_ensure_rgb_preserving_device(img_map[iid]) for iid in reg_iids]
    cams = [reconstruction.cameras[reconstruction.images[iid].camera_id] for iid in reg_iids]
    qvecs = np.stack([reconstruction.images[iid].qvec for iid in reg_iids], axis=0)
    Rs_arr = qvec_to_rotmat_np(qvecs)
    Rs = [Rs_arr[k] for k in range(len(reg_iids))]
    ts = [reconstruction.images[iid].tvec for iid in reg_iids]
    names = [reconstruction.images[iid].name for iid in reg_iids]

    views = undistort_views_batch(
        rgbs, cams, Rs, ts, reg_iids, names, max_image_size=mcfg.max_image_size
    )
    src_map, depth_ranges = select_source_views_and_depth_ranges(reconstruction, views, config=mcfg)
    mvs_kwargs: Dict[str, Any] = {"config": mcfg, "verbose": verbose}
    if return_device_arrays and "return_device_arrays" in inspect.signature(run_patchmatch_mvs).parameters:
        mvs_kwargs["return_device_arrays"] = True
    estimates = run_patchmatch_mvs(views, src_map, depth_ranges, **mvs_kwargs)
    fuse_kwargs: Dict[str, Any] = {"config": fcfg, "verbose": verbose}
    if return_device_arrays and "return_device_arrays" in inspect.signature(fuse_dense_views).parameters:
        fuse_kwargs["return_device_arrays"] = True
    cloud = fuse_dense_views(views, estimates, **fuse_kwargs)
    return views, estimates, cloud


def fuse_depth_maps(
    views: Dict[int, UndistortedView],
    dense_estimates: Dict[int, DenseViewEstimate],
    *,
    config: Optional[FusionConfig] = None,
    verbose: bool = False,
) -> FusedPointCloud:
    """Fuse multi-view depth & normal maps into a deduplicated 3D point cloud."""
    return fuse_dense_views(views, dense_estimates, config=config or FusionConfig(), verbose=verbose)


def reconstruct_mesh(
    cloud: FusedPointCloud,
    *,
    method: str = "poisson",
    grid_resolution: int = 128,
    camera_centers: Optional[np.ndarray] = None,
    **kwargs,
) -> TriangleMesh:
    """Reconstruct a triangle surface mesh from a fused 3D point cloud."""
    m = str(method).strip().lower()
    if m == "poisson":
        return poisson_surface_reconstruction(
            cloud.xyz, cloud.normals, rgb=cloud.rgb, grid_resolution=grid_resolution, **kwargs
        )
    if m == "delaunay":
        cams = (
            np.asarray(camera_centers, dtype=np.float64)
            if camera_centers is not None
            else np.zeros((0, 3), dtype=np.float64)
        )
        return delaunay_surface_reconstruction(cloud.xyz, cams, rgb=cloud.rgb, **kwargs)
    raise ValueError(f"Unknown meshing method '{method}'. Expected 'poisson' or 'delaunay'")


def reconstruct(
    images: Sequence[ImageLike] | Mapping[int, ImageLike],
    *,
    cameras: Optional[Dict[int, Camera]] = None,
    image_camera_ids: Optional[Mapping[int, int]] = None,
    config: Optional[PipelineConfig] = None,
    mapper: str = "incremental",
    run_dense: bool = False,
    run_mesh: bool = False,
    mesh_method: str = "poisson",
    verbose: bool = False,
) -> ReconstructionOutput:
    """End-to-end pure in-memory JAX 3D reconstruction from raw RGB/gray image arrays."""
    cfg = config or PipelineConfig()
    mapper_norm = str(mapper).strip().lower()
    if mapper_norm not in ("incremental", "global", "hierarchical"):
        raise ValueError(f"Unknown SfM mode '{mapper}'. Expected one of: incremental, global, hierarchical")
    mesh_norm = str(mesh_method).strip().lower()
    if mesh_norm not in ("poisson", "delaunay"):
        raise ValueError(f"Unknown meshing method '{mesh_method}'. Expected 'poisson' or 'delaunay'")
    cfg.validate()

    raw_entries = _normalize_image_entries(images)
    iids = sorted(raw_entries.keys())
    if len(iids) < 2:
        raise ValueError("reconstruct() requires at least 2 images")
    rgb_entries: Dict[int, ImageLike] = {i: _ensure_rgb_preserving_device(raw_entries[i]) for i in iids}

    # Batch-fetch host RGB copies once for SfM point coloring (ImageMeta.rgb expects host uint8)
    jax_iids = [i for i in iids if isinstance(rgb_entries[i], jax.Array)]
    if jax_iids:
        jax_set = set(jax_iids)
        fetched = jax.device_get([rgb_entries[i] for i in jax_iids])
        host_rgb_map: Dict[int, np.ndarray] = {
            i: np.asarray(rgb_entries[i], dtype=np.uint8) for i in iids if i not in jax_set
        }
        for i, arr in zip(jax_iids, fetched):
            host_rgb_map[i] = np.asarray(arr, dtype=np.uint8)
    else:
        host_rgb_map = {i: np.asarray(rgb_entries[i], dtype=np.uint8) for i in iids}

    if cameras is None:
        h0, w0 = host_rgb_map[iids[0]].shape[:2]
        model = cfg.sfm.camera_model or "SIMPLE_RADIAL"
        if cfg.sfm.shared_camera:
            for i in iids[1:]:
                hi, wi = host_rgb_map[i].shape[:2]
                if (hi, wi) != (h0, w0):
                    raise ValueError(
                        f"shared_camera=True requires identical image resolutions, "
                        f"got {w0}x{h0} and {wi}x{hi}"
                    )
            cam_map = {1: Camera.from_default(1, w0, h0, model=model, focal_factor=cfg.sfm.default_focal_factor)}
            img_cam_map = dict.fromkeys(iids, 1)
        else:
            cam_map = {
                i: Camera.from_default(
                    i,
                    int(host_rgb_map[i].shape[1]),
                    int(host_rgb_map[i].shape[0]),
                    model=model,
                    focal_factor=cfg.sfm.default_focal_factor,
                )
                for i in iids
            }
            img_cam_map = {i: i for i in iids}
    else:
        if not cameras:
            raise ValueError("cameras mapping cannot be empty")
        cam_map = dict(cameras)
        default_cid = min(cam_map.keys())
        img_cam_map = {
            i: int(image_camera_ids[i]) if image_camera_ids and i in image_camera_ids else default_cid
            for i in iids
        }
        missing_cids = sorted({cid for cid in img_cam_map.values() if cid not in cam_map})
        if missing_cids:
            raise KeyError(f"image_camera_ids references camera_id(s) not present in cameras: {missing_cids}")

    metas = {
        i: ImageMeta(image_id=i, name=f"image_{i:04d}.png", camera_id=img_cam_map[i], rgb=host_rgb_map[i])
        for i in iids
    }

    mode = cfg.frontend_mode()
    match_cfg = cfg.effective_match_config()
    if cfg.uses_lightglue(mode) and not str(match_cfg.matcher_type).strip().lower().startswith("lightglue"):
        lg_kind = "sift" if mode == "sift_lg" else mode
        match_cfg = match_cfg.replace(matcher_type=f"lightglue_{lg_kind}")

    global_descs: Optional[Dict[int, np.ndarray]] = None
    orig_sizes = {i: (int(rgb_entries[i].shape[1]), int(rgb_entries[i].shape[0])) for i in iids}
    if mode == "romav2":
        from pallax.nn.romav2 import extract_and_match_romav2_collection

        rm_pairs = generate_image_pairs(iids, config=match_cfg) if match_cfg.mode == "sequential" else None
        feats, matches, global_descs = extract_and_match_romav2_collection(
            rgb_entries,
            orig_sizes,
            config=cfg.romav2,
            pairs=rm_pairs,
            min_num_matches=match_cfg.min_num_matches,
            verbose=verbose,
        )
    else:
        lg_cfg: Optional[SuperPointLightGlueConfig | ALIKEDLightGlueConfig] = None
        if mode == "aliked":
            lg_cfg = cfg.aliked_lightglue
        elif mode == "superpoint":
            lg_cfg = cfg.superpoint_lightglue

        if cfg.dino.enabled:
            from pallax.nn.dino import extract_dino_features_collection

            dino_mode = str(cfg.dino.mode).strip().lower()
            base_feats = None
            if mode == "aliked":
                base_feats = _extract_features_from_entries(
                    rgb_entries, backend="aliked", config=cfg.aliked_lightglue, masks=None, extractor=None, already_rgb_u8=True
                )
            elif mode == "superpoint":
                base_feats = _extract_features_from_entries(
                    rgb_entries, backend="superpoint", config=cfg.superpoint_lightglue, masks=None, extractor=None, already_rgb_u8=True
                )
            elif dino_mode != "dense_grid":
                det = str(cfg.dino.keypoint_detector).strip().lower()
                det_cfg: Optional[object] = (
                    cfg.sift
                    if det == "sift"
                    else (
                        ALIKEDLightGlueConfig(
                            enabled=True,
                            max_num_keypoints=cfg.sift.max_num_features,
                            max_image_size=cfg.sift.max_image_size,
                        )
                        if det == "aliked"
                        else None
                    )
                )
                base_feats = _extract_features_from_entries(
                    rgb_entries, backend=det, config=det_cfg, masks=None, extractor=None, already_rgb_u8=True
                )
            feats, global_descs = extract_dino_features_collection(
                rgb_entries, orig_sizes, base_features=base_feats, config=cfg.dino
            )
        else:
            if mode == "aliked":
                backend, fcfg = "aliked", cfg.aliked_lightglue
            elif mode == "superpoint":
                backend, fcfg = "superpoint", cfg.superpoint_lightglue
            else:
                backend, fcfg = "sift", cfg.sift
            feats = _extract_features_from_entries(
                rgb_entries, backend=backend, config=fcfg, masks=None, extractor=None, already_rgb_u8=True
            )

        matches = match_features(
            feats,
            config=match_cfg,
            global_descriptors=global_descs,
            lightglue_config=lg_cfg,
        )

    tvgs = verify_two_view(
        feats,
        matches,
        cam_map,
        metas,
        config=cfg.two_view,
        guided_matching=match_cfg.guided_matching,
        match_config=match_cfg,
    )
    sfm_cfg: SfMConfig | GlobalSfMConfig | HierarchicalSfMConfig = (
        GlobalSfMConfig.from_sfm(cfg.sfm)
        if mapper_norm == "global"
        else (HierarchicalSfMConfig(sfm_config=cfg.sfm) if mapper_norm == "hierarchical" else cfg.sfm)
    )
    rec = reconstruct_sparse(cam_map, metas, feats, tvgs, mode=mapper_norm, config=sfm_cfg, verbose=verbose)
    scene_state, _, _, _ = SceneState.from_reconstruction(rec)

    views = estimates = cloud = mesh = None
    if (run_dense or run_mesh) and len(rec.images) >= 2:
        views, estimates, cloud = reconstruct_dense(
            rec, rgb_entries, mvs_config=cfg.mvs, fusion_config=cfg.fusion, verbose=verbose
        )
        if run_mesh and count_meshable_points(cloud.xyz, cloud.normals, method=mesh_norm) >= 10:
            mesh = reconstruct_mesh(cloud, method=mesh_norm, camera_centers=rec.camera_centers())

    return ReconstructionOutput(
        reconstruction=rec,
        scene_state=scene_state,
        features=feats,
        matches=matches,
        two_view_geoms=tvgs,
        undistorted_views=views,
        dense_estimates=estimates,
        fused_cloud=cloud,
        mesh=mesh,
    )


__all__ = [
    "ReconstructionOutput",
    "bundle_adjust",
    "bundle_adjust_scene",
    "extract_features",
    "fuse_depth_maps",
    "match_features",
    "reconstruct",
    "reconstruct_dense",
    "reconstruct_mesh",
    "reconstruct_sparse",
    "verify_two_view",
]

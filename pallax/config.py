"""Immutable, hashable configuration dataclasses for the Flax/JAX 3D reconstruction engine.

Every configuration class inherits from :class:`ConfigBase` and is declared
``@dataclass(frozen=True)`` so configs are safe to pass directly as static
arguments to ``@jax.jit``, support functional updates via ``cfg.replace(...)``,
and serialize cleanly to/from JSON dictionaries for schema-driven CLI workflows.
"""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Type, TypeVar, get_args, get_origin, get_type_hints

_T = TypeVar("_T", bound="ConfigBase")


@lru_cache(maxsize=None)
def _get_type_hints(cls: Type[Any]) -> Dict[str, Any]:
    """Return cached resolved type hints for a dataclass type."""
    try:
        return dict(get_type_hints(cls))
    except Exception:
        return {}

PIPELINE_PRESETS: Tuple[str, ...] = (
    "white_wall",
    "aliked_lg",
    "sift_lg",
    "splg_dino",
    "romav2_dino",
)


def _allows_none(target_type: Any) -> bool:
    """Return True if ``target_type`` explicitly allows ``None`` (e.g. ``Optional[T]`` or ``Any``)."""
    if target_type is Any or target_type is type(None):
        return True
    origin = get_origin(target_type)
    return origin is not None and type(None) in get_args(target_type)


def _extract_config_subclass(target_type: Any) -> Optional[Type["ConfigBase"]]:
    """Return the ``ConfigBase`` subclass encoded in ``target_type`` (including ``Optional[X]``)."""
    if isinstance(target_type, type) and issubclass(target_type, ConfigBase):
        return target_type
    origin = get_origin(target_type)
    if origin is not None:
        for arg in get_args(target_type):
            if isinstance(arg, type) and issubclass(arg, ConfigBase):
                return arg
    return None


def _coerce_tuple_from_type(val: Any, target_type: Any, default_val: Any) -> Any:
    """Recursively coerce JSON lists into tuples when the target field type is a tuple."""
    if not isinstance(val, (list, tuple)):
        return val
    origin = get_origin(target_type)
    args = get_args(target_type)
    # Unwrap Optional[Tuple[...]]
    if origin is not None and type(None) in args:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_tuple_from_type(val, non_none[0], default_val)
    if origin is tuple or isinstance(default_val, tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce_tuple_from_type(x, args[0], None) for x in val)
        if args:
            return tuple(
                _coerce_tuple_from_type(x, args[i] if i < len(args) else Any, None)
                for i, x in enumerate(val)
            )
        return tuple(val)
    return val


def _coerce_field_value(target_type: Any, val: Any, default_val: Any, *, field_name: str = "") -> Any:
    """Recursively deserialize nested ConfigBase fields and tuples from plain dicts/lists."""
    label = f"'{field_name}'" if field_name else repr(target_type)
    if val is None:
        if _allows_none(target_type):
            return None
        raise ValueError(f"Option {label} does not accept None")
    sub_cls = (
        type(default_val)
        if isinstance(default_val, ConfigBase)
        else _extract_config_subclass(target_type)
    )
    if sub_cls is not None:
        if isinstance(val, sub_cls):
            return val
        if isinstance(val, Mapping):
            base_sub = default_val if isinstance(default_val, sub_cls) else None
            return sub_cls.from_dict(val, _base=base_sub)
        raise ValueError(
            f"Option {label} expects a {sub_cls.__name__} or mapping, got {type(val).__name__}"
        )
    if isinstance(val, Mapping):
        raise ValueError(f"Option {label} does not accept a mapping")
    if isinstance(val, list):
        return _coerce_tuple_from_type(val, target_type, default_val)
    return val


@dataclass(frozen=True)
class ConfigBase:
    """Base class for frozen, hashable JAX-compatible configuration dataclasses."""

    def replace(self: _T, **changes: Any) -> _T:
        """Return a new config instance with specified fields replaced."""
        return replace(self, **changes)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this config (including nested configs) to a plain dict."""
        return asdict(self)

    def to_json(self, path: str | Path, *, indent: int = 2) -> Path:
        """Write this config to a JSON file."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=indent) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls: Type[_T], data: Mapping[str, Any], *, _base: Optional[_T] = None) -> _T:
        """Construct a config from a (possibly partial or nested) dictionary."""
        valid_fields = {f.name: f for f in fields(cls)}
        for key in data:
            if key not in valid_fields:
                raise ValueError(f"Unknown option '{key}' for {cls.__name__}")

        if _base is not None:
            base: Optional[_T] = _base
        elif all(f.default is not MISSING or f.default_factory is not MISSING for f in valid_fields.values()):
            base = cls()
        else:
            base = None

        hints = _get_type_hints(cls)

        kwargs: Dict[str, Any] = {}
        for key, val in data.items():
            default_val = getattr(base, key) if base is not None else None
            kwargs[key] = _coerce_field_value(hints.get(key, Any), val, default_val, field_name=key)

        if base is not None:
            return replace(base, **kwargs)
        return cls(**kwargs)

    @classmethod
    def from_json(cls: Type[_T], path: str | Path) -> _T:
        """Load a config from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {path}, got {type(raw).__name__}")
        return cls.from_dict(raw)


@dataclass(frozen=True)
class SiftConfig(ConfigBase):
    """Configuration for pure JAX-CUDA SIFT / RootSIFT feature extraction."""

    num_octaves: int = 4
    octave_resolution: int = 3  # scales per octave (s); DoG has s+2, Gauss has s+3
    first_octave: int = -1  # -1 = 2x upsample (COLMAP default); 0 = original resolution
    sigma_base: float = 1.6
    assumed_blur: float = 0.5
    peak_threshold: float = 0.02 / 3.0  # contrast threshold per octave resolution
    edge_threshold: float = 10.0
    max_num_features: int = 8192
    max_image_size: int = 3200
    root_sift: bool = True
    upright: bool = False
    domain_size_pooling: bool = False
    dsp_min_scale: float = 1.0 / 6.0
    dsp_max_scale: float = 3.0
    dsp_num_scales: int = 10
    border_margin: int = 4
    keep_mode: str = "contrast"  # "contrast", "scale", or "spatial_grid"
    spatial_grid_cols: int = 16
    spatial_grid_rows: int = 12

    def __post_init__(self) -> None:
        if self.num_octaves < 1 or self.octave_resolution < 1:
            raise ValueError("SiftConfig.num_octaves and octave_resolution must be >= 1")
        if not math.isfinite(self.sigma_base) or self.sigma_base <= 0.0:
            raise ValueError(f"SiftConfig.sigma_base must be finite and > 0, got {self.sigma_base!r}")
        if self.max_num_features < 1:
            raise ValueError(f"SiftConfig.max_num_features must be >= 1, got {self.max_num_features!r}")
        if str(self.keep_mode).strip().lower() not in ("contrast", "scale", "spatial_grid"):
            raise ValueError(
                f"Unknown SiftConfig.keep_mode '{self.keep_mode}'; expected 'contrast', 'scale', or 'spatial_grid'"
            )

    @classmethod
    def white_wall_preset(
        cls,
        max_image_size: int = 1600,
        max_num_features: int = 8192,
    ) -> "SiftConfig":
        """High-sensitivity preset for smooth white/pale plaster walls (2x upsample + low DoG + grid quota)."""
        return cls(
            first_octave=-1,
            peak_threshold=0.0022,
            max_num_features=max_num_features,
            max_image_size=max_image_size,
            keep_mode="spatial_grid",
        )


@dataclass(frozen=True)
class MatchConfig(ConfigBase):
    """Configuration for GPU feature matching."""

    max_ratio: float = 0.80
    max_distance: float = 0.7  # L2 distance on unit-normalized RootSIFT/SIFT
    cross_check: bool = True
    min_num_matches: int = 15
    mode: str = "exhaustive"  # "exhaustive", "sequential", "vocab_tree", "dino", "spatial"
    sequential_overlap: int = 10
    quadratic_overlap: bool = True
    loop_detection: bool = False
    loop_detection_period: int = 10
    loop_detection_num_images: int = 10
    vocab_tree_num_words: int = 256
    vocab_tree_branching: int = 16
    vocab_tree_num_levels: int = 2
    vocab_tree_path: Optional[str] = None
    vocab_tree_num_neighbors: int = 20
    spatial_max_num_neighbors: int = 20
    spatial_max_distance: float = 100.0
    guided_matching: bool = False
    chunk_size: int = 2048
    matcher_type: str = "bruteforce"  # "bruteforce", "lightglue_sift", "lightglue_aliked", "lightglue_superpoint", "romav2"

    def __post_init__(self) -> None:
        if str(self.mode).strip().lower() not in ("exhaustive", "sequential", "vocab_tree", "dino", "spatial"):
            raise ValueError(
                f"Unknown MatchConfig.mode '{self.mode}'; expected exhaustive, sequential, vocab_tree, dino, or spatial"
            )
        if str(self.matcher_type).strip().lower() not in (
            "bruteforce",
            "lightglue",
            "lightglue_sift",
            "lightglue_aliked",
            "lightglue_superpoint",
            "romav2",
        ):
            raise ValueError(f"Unknown MatchConfig.matcher_type '{self.matcher_type}'")
        if not math.isfinite(self.max_ratio) or self.max_ratio <= 0.0:
            raise ValueError(f"MatchConfig.max_ratio must be finite and > 0, got {self.max_ratio!r}")
        if self.min_num_matches < 0:
            raise ValueError(f"MatchConfig.min_num_matches must be >= 0, got {self.min_num_matches!r}")


@dataclass(frozen=True)
class TwoViewConfig(ConfigBase):
    """Configuration for GPU vectorized RANSAC geometric verification."""

    num_ransac_iters: int = 4096
    max_epipolar_error: float = 4.0  # pixels (Sampson distance threshold)
    max_homography_error: float = 4.0  # pixels
    min_num_inliers: int = 15
    min_inlier_ratio: float = 0.0
    max_homography_ratio: float = 0.80  # H/F ratio above which pair is planar/panoramic
    min_tri_angle_deg: float = 1.5
    essential_solver: str = "auto"  # "auto", "5pt", or "8pt"
    seed: int = 42
    compute_relative_pose: bool = False  # Store the estimated pose in database.db.

    def __post_init__(self) -> None:
        if self.num_ransac_iters < 1:
            raise ValueError(f"TwoViewConfig.num_ransac_iters must be >= 1, got {self.num_ransac_iters!r}")
        if not math.isfinite(self.max_epipolar_error) or self.max_epipolar_error <= 0.0:
            raise ValueError(f"TwoViewConfig.max_epipolar_error must be finite and > 0, got {self.max_epipolar_error!r}")
        if not math.isfinite(self.max_homography_error) or self.max_homography_error <= 0.0:
            raise ValueError(
                f"TwoViewConfig.max_homography_error must be finite and > 0, got {self.max_homography_error!r}"
            )
        if str(self.essential_solver).strip().lower() not in ("auto", "5pt", "8pt"):
            raise ValueError(
                f"Unknown TwoViewConfig.essential_solver '{self.essential_solver}'; expected 'auto', '5pt', or '8pt'"
            )


@dataclass(frozen=True)
class PnPConfig(ConfigBase):
    """Configuration for GPU vectorized P3P/EPnP RANSAC + nonlinear refinement."""

    num_ransac_iters: int = 2048
    max_reproj_error: float = 12.0  # pixels
    min_num_inliers: int = 12
    refine_iters: int = 12
    huber_delta: float = 2.0
    seed: int = 123


@dataclass(frozen=True)
class BAConfig(ConfigBase):
    """Configuration for GPU Sparse Schur-Complement Levenberg-Marquardt BA."""

    max_iterations: int = 30
    loss_type: str = "huber"  # "linear", "huber", "cauchy"
    loss_scale: float = 2.0  # pixels
    init_damping: float = 1e-3
    min_damping: float = 1e-7
    max_damping: float = 1e7
    tol_cost: float = 1e-6
    tol_step: float = 1e-6
    refine_focal_length: bool = True
    refine_principal_point: bool = False
    refine_extra_params: bool = True
    pose_prior_weight: float = 0.0
    use_float64: bool = True
    dense_schur_max_cams: int = 512
    pcg_max_iters: int = 100
    pcg_tol: float = 1e-5
    matrix_free_jvp: bool = False
    matrix_free_min_obs: int = 131072
    backend: str = "ceres"  # "ceres" or "caspar"
    caspar_solver_iter_max: int = 200
    caspar_pcg_max_iters: int = 20
    caspar_pcg_rel_error_exit: float = 1e-4
    caspar_diag_init: float = 1.0
    caspar_diag_min: float = 1e-6
    caspar_diag_scaling_up: float = 2.0
    caspar_diag_scaling_down: float = 1.0 / 3.0
    caspar_diag_exit_value: float = 1000.0
    caspar_adaptive_pcg_tol: bool = False
    pcg_preconditioner: str = "auto"  # "auto", "block_jacobi", or "two_level"
    linear_solver: str = "auto"  # "auto", "cholesky", "pcg", "sparse_direct", or "cudss"
    gpu_index: str = "-1"

    def __post_init__(self) -> None:
        if str(self.backend).strip().lower() not in ("ceres", "caspar"):
            raise ValueError(f"Unsupported BA backend '{self.backend}'; expected 'ceres' or 'caspar'.")
        if str(self.pcg_preconditioner).strip().lower() not in ("auto", "block_jacobi", "two_level"):
            raise ValueError(
                f"Unsupported BA pcg_preconditioner '{self.pcg_preconditioner}'; "
                "expected 'auto', 'block_jacobi', or 'two_level'."
            )
        if str(self.linear_solver).strip().lower() not in ("auto", "cholesky", "pcg", "sparse_direct", "cudss"):
            raise ValueError(
                f"Unsupported BA linear_solver '{self.linear_solver}'; "
                "expected 'auto', 'cholesky', 'pcg', 'sparse_direct', or 'cudss'."
            )
        if str(self.loss_type).strip().lower() not in ("linear", "huber", "cauchy"):
            raise ValueError(f"Unsupported BA loss_type '{self.loss_type}'; expected 'linear', 'huber', or 'cauchy'.")
        if self.max_iterations < 0:
            raise ValueError(f"BAConfig.max_iterations must be >= 0, got {self.max_iterations!r}")
        if not math.isfinite(self.loss_scale) or self.loss_scale <= 0.0:
            raise ValueError(f"BAConfig.loss_scale must be finite and > 0, got {self.loss_scale!r}")
        if not math.isfinite(self.init_damping) or self.init_damping <= 0.0:
            raise ValueError(f"BAConfig.init_damping must be finite and > 0, got {self.init_damping!r}")


@dataclass(frozen=True)
class SfMConfig(ConfigBase):
    """Configuration for Incremental Structure-from-Motion."""

    camera_model: Optional[str] = "SIMPLE_RADIAL"  # None reuses the stored model when resuming
    shared_camera: bool = False
    default_focal_factor: float = 1.2
    init_min_num_inliers: int = 100
    init_min_tri_angle_deg: float = 16.0
    init_max_forward_motion: float = 0.95
    init_num_trials: int = 200
    abs_pose_min_num_inliers: int = 30
    abs_pose_min_inlier_ratio: float = 0.25
    abs_pose_max_error: float = 12.0
    tri_min_angle_deg: float = 1.5
    tri_max_reproj_error: float = 4.0
    filter_max_reproj_error: float = 4.0
    filter_min_tri_angle_deg: float = 1.5
    min_focal_length_ratio: float = 0.1
    max_focal_length_ratio: float = 10.0
    max_extra_param: float = 1.0
    local_ba_num_images: int = 6
    local_ba_max_refinements: int = 2
    global_ba_ratio: float = 1.1  # trigger global BA every 10% growth
    global_ba_points_ratio: float = 1.1
    global_ba_freq_images: int = 500
    global_ba_max_refinements: int = 5
    pnp: PnPConfig = field(default_factory=PnPConfig)
    local_ba: BAConfig = field(
        default_factory=lambda: BAConfig(
            max_iterations=25,
            tol_cost=1e-5,
            refine_focal_length=True,
            refine_extra_params=True,
            use_float64=True,
        )
    )
    global_ba: BAConfig = field(
        default_factory=lambda: BAConfig(
            max_iterations=50,
            tol_cost=1e-5,
            refine_focal_length=True,
            refine_extra_params=True,
            use_float64=True,
        )
    )
    single_camera_per_image: bool = False
    init_image_id1: int = -1
    init_image_id2: int = -1
    init_max_error: float = 4.0
    init_max_reg_trials: int = 2
    random_seed: int = -1
    min_num_matches: int = 15
    batch_reg_max_images: int = 2  # register up to K well-constrained images per BA round once >=6 cameras registered

    def __post_init__(self) -> None:
        if int(self.batch_reg_max_images) < 1:
            raise ValueError(f"SfMConfig.batch_reg_max_images must be >= 1, got {self.batch_reg_max_images}")


@dataclass(frozen=True)
class MVSConfig(ConfigBase):
    """Configuration for pure JAX-CUDA PatchMatch Multi-View Stereo (COLMAP 4.2.1 High Quality)."""

    max_image_size: int = 2400  # COLMAP 4.2.1 Quality::HIGH default (<=0 for unlimited / Extreme)
    num_src_images: int = 20  # COLMAP workspace.cc __auto__, 20
    window_radius: int = 5  # COLMAP PatchMatchOptions::window_radius = 5 (11x11 patch)
    window_step: int = 1  # COLMAP PatchMatchOptions::window_step = 1
    num_iterations: int = 5  # COLMAP PatchMatchOptions::num_iterations = 5
    multiscale: bool = True
    geom_consistency: bool = True  # COLMAP PatchMatchOptions::geom_consistency = true
    geom_consistency_iters: int = 2
    geom_consistency_weight: float = 0.3  # COLMAP geom_consistency_regularizer = 0.3
    geom_consistency_max_cost: float = 3.0  # COLMAP geom_consistency_max_cost = 3.0
    ncc_sigma_color: float = 0.2  # COLMAP PatchMatchOptions::sigma_color = 0.2
    ncc_sigma_spatial: float = -1.0  # COLMAP sigma_spatial = -1 (<=0 resolves to float(window_radius))
    min_tri_angle_deg: float = 1.0  # COLMAP PatchMatchOptions::min_triangulation_angle = 1.0
    max_tri_angle_deg: float = 60.0
    depth_min_percentile: float = 2.0
    depth_max_percentile: float = 98.0
    depth_margin: float = 0.25
    top_k_views: int = 4  # Occlusion-robust Top-K mean (matches 4 consistent source views; register-resident)
    cache_size_gb: float = 0.0  # >0 enables disk-backed LRU streaming cache for 500+ views
    mask_path: Optional[str] = None  # optional binary foreground mask directory
    seed: int = 7


@dataclass(frozen=True)
class FusionConfig(ConfigBase):
    """Configuration for GPU Multi-View Stereo Fusion (COLMAP 4.2.1 StereoFusionOptions)."""

    min_num_consistent: int = 4  # consistent source views excluding ref (1 ref + 4 src == COLMAP min_num_pixels = 5)
    max_reproj_error: float = 2.0  # pixels (COLMAP StereoFusionOptions::max_reproj_error = 2.0)
    max_depth_error: float = 0.01  # relative depth error (COLMAP max_depth_error = 0.01)
    max_normal_error_deg: float = 10.0  # degrees (COLMAP max_normal_error = 10.0)
    max_ncc_cost: float = 0.55  # cost = 1 - NCC in [0, 2]; < 0.55 means NCC > 0.45
    min_triangulation_angle_deg: float = 3.0  # COLMAP filter_min_triangulation_angle = 3.0
    check_src_cost: bool = True  # bidirectional src_cost <= max_ncc_cost filter
    deduplicate: bool = True  # cross-view visited-pixel + adaptive GSD voxel dedup
    voxel_gsd_factor: float = 1.5  # auto 3D voxel size = factor * median(depth / fx) when deduplicate=True
    voxel_size: float = 0.0  # explicit 3D voxel merge size (>0 overrides voxel_gsd_factor)
    stride: int = 1
    cache_size_gb: float = 0.0  # >0 enables LRU-bounded GPU depth/normal streaming
    mask_path: Optional[str] = None
    bounding_box: Optional[Tuple[float, ...]] = None  # optional (xmin, ymin, zmin, xmax, ymax, zmax)

    def __post_init__(self) -> None:
        if self.bounding_box is not None:
            bb = tuple(float(v) for v in self.bounding_box)
            if len(bb) != 6 or not all(math.isfinite(v) for v in bb):
                raise ValueError(
                    "FusionConfig.bounding_box must contain 6 finite floats "
                    f"(xmin, ymin, zmin, xmax, ymax, zmax), got {bb!r}"
                )
            if bb[0] > bb[3] or bb[1] > bb[4] or bb[2] > bb[5]:
                raise ValueError(
                    f"FusionConfig.bounding_box min bounds must be <= max bounds, got {bb!r}"
                )
            object.__setattr__(self, "bounding_box", bb)


@dataclass(frozen=True)
class DataLoaderConfig(ConfigBase):
    """Configuration for the Google Grain + OpenCV data loading pipeline."""

    backend: str = "grain"  # "grain" (default) or "sequential"
    image_decoder: str = "opencv"  # "opencv" (default), "pillow", "nvimgcodec", "gpu", or "auto"
    num_threads: int = 8  # Grain ReadOptions concurrent decode threads (OpenCV releases GIL)
    prefetch_buffer_size: int = 32  # Grain ReadOptions in-flight prefetch queue size
    mp_num_workers: int = -1  # -1=auto (mp_prefetch when N >= mp_min_images), 0=threads only, >0=force N workers
    mp_min_images: int = 256  # image count threshold to auto-enable Grain mp_prefetch
    mp_per_worker_buffer_size: int = 4
    ignore_exif_orientation: bool = True
    shard_index: int = 0  # multi-host JAX shard index (e.g. jax.process_index())
    shard_count: int = 1  # multi-host JAX shard count (e.g. jax.process_count())

    def __post_init__(self) -> None:
        if str(self.backend).strip().lower() not in ("grain", "sequential"):
            raise ValueError(f"Unknown dataloader backend '{self.backend}'. Expected 'grain' or 'sequential'")
        if str(self.image_decoder).strip().lower() not in ("opencv", "pillow", "nvimgcodec", "gpu", "auto"):
            raise ValueError(
                f"Unknown image_decoder '{self.image_decoder}'. "
                "Expected 'opencv', 'pillow', 'nvimgcodec', 'gpu', or 'auto'"
            )
        if int(self.shard_count) < 1:
            raise ValueError(f"Invalid shard_count={self.shard_count}; must be >= 1")
        if int(self.shard_index) < 0 or int(self.shard_index) >= int(self.shard_count):
            raise ValueError(f"Invalid shard_index={self.shard_index} for shard_count={self.shard_count}")


@dataclass(frozen=True)
class DINOConfig(ConfigBase):
    """Configuration for Flax NNX DINOv2 / DINOv3 retrieval and hybrid local features."""

    enabled: bool = False
    model_name: str = "dinov3-vits16"  # preset alias, HF repo ID, or local safetensors dir
    mode: str = "hybrid"  # "retrieval", "hybrid", "dino_only", or "dense_grid"
    keypoint_detector: str = "sift"  # "sift" or "aliked" (ignored for mode="dense_grid")
    dino_weight: float = 0.5  # fusion weight in hybrid mode: [sqrt(1-w)*local, sqrt(w)*dino]
    max_image_size: int = 512  # patch-aligned ViT inference max side
    batch_size: int = 4
    use_fp16_tc: bool = True  # FP16 Tensor Core matmul/attention with FP32 accum on GPU
    pca_dim: Optional[int] = None  # optional compact descriptor projection (e.g. 128 or 256)
    dense_grid_max_keypoints: int = 2048
    dino_only_nms_radius_px: float = 8.0
    retrieval_num_neighbors: int = 20
    cache_dir: Optional[str] = None
    hf_token: Optional[str] = None  # runtime override only; prefer HF_TOKEN env var

    def __post_init__(self) -> None:
        if str(self.mode).strip().lower() not in ("retrieval", "hybrid", "dino_only", "dense_grid"):
            raise ValueError(
                f"Unsupported DINO mode '{self.mode}'. Expected one of: retrieval, hybrid, dino_only, dense_grid"
            )
        if self.batch_size < 1:
            raise ValueError(f"DINOConfig.batch_size must be >= 1, got {self.batch_size!r}")


@dataclass(frozen=True)
class SuperPointLightGlueConfig(ConfigBase):
    """Configuration for Flax NNX pretrained SuperPoint + LightGlue."""

    enabled: bool = False
    model_name: str = "ETH-CVG/lightglue_superpoint"
    max_image_size: int = 1600
    max_num_keypoints: int = 2048
    keypoint_threshold: float = 0.005
    nms_radius: int = 4
    border_removal_distance: int = 4
    filter_threshold: float = 0.1
    depth_confidence: float = 0.95
    use_fp16_tc: bool = True
    subpixel_refine: bool = False
    cache_dir: Optional[str] = None
    hf_token: Optional[str] = None


@dataclass(frozen=True)
class ALIKEDLightGlueConfig(ConfigBase):
    """Configuration for Flax NNX pretrained ALIKED (t16/n16/n16rot/n32) + LightGlue."""

    enabled: bool = False
    model_name: str = "aliked-n16rot"  # "aliked-t16", "aliked-n16", "aliked-n16rot", "aliked-n32"
    max_image_size: int = 1600
    max_num_keypoints: int = 2048
    detection_threshold: float = 0.05
    nms_radius: int = 2
    keep_mode: str = "score"  # "score" or "spatial_grid"
    spatial_grid_cols: int = 16
    spatial_grid_rows: int = 12
    subpixel: bool = True
    matcher: str = "lightglue"  # "lightglue" or "bruteforce"
    filter_threshold: float = 0.1
    depth_confidence: float = 0.95
    use_fp16_tc: bool = True
    weights_path: Optional[str] = None
    lightglue_weights_path: Optional[str] = None
    cache_dir: Optional[str] = None


@dataclass(frozen=True)
class RoMaV2Config(ConfigBase):
    """Configuration for Flax NNX pretrained RoMa v2 (DINOv3 ViT-L + ConvRefiners)."""

    enabled: bool = False
    setting: str = "fast"  # "turbo" (320), "fast" (512), "base" (640), "fast_bidir", "mega1500", "precise"
    bidirectional: bool = False
    cert_threshold: float = 0.25
    cycle_error_px: float = 2.0
    max_matches_per_pair: int = 2048
    merge_radius_px: float = 1.5
    grid_cols: int = 32
    grid_rows: int = 24
    use_fp16_tc: bool = False
    use_dino_retrieval: bool = True
    retrieval_num_neighbors: int = 20
    weights_path: Optional[str] = None
    cache_dir: Optional[str] = None


def _default_global_ba_round1() -> BAConfig:
    return BAConfig(
        max_iterations=20,
        tol_cost=1e-5,
        loss_type="cauchy",
        loss_scale=2.5,
        use_float64=True,
    )


def _default_global_ba_round2() -> BAConfig:
    return BAConfig(
        max_iterations=50,
        tol_cost=1e-5,
        loss_type="huber",
        loss_scale=2.0,
        refine_focal_length=True,
        refine_extra_params=True,
        use_float64=True,
    )


@dataclass(frozen=True)
class GlobalSfMConfig(ConfigBase):
    """Configuration for JAX-CUDA Paper-Exact GLOMAP Global SfM."""

    min_pair_inliers: int = 15
    max_triplet_rot_err_deg: float = 8.0
    min_triplet_consistency: float = 0.25
    rot_avg_iters: int = 5
    rot_avg_huber_deg: float = 5.0
    rot_avg_fine_huber_deg: float = 5.0
    rot_avg_fine_iters: int = 100
    # Confidence-weighted PLANAR / PANORAMIC rotation integration
    use_planar_rotations: bool = True
    planar_max_triplet_err_deg: float = 5.0
    planar_min_triplet_consistency: float = 0.35
    planar_rot_weight_scale: float = 0.50
    panoramic_rot_weight_scale: float = 0.40
    planar_pos_weight_scale: float = 0.35
    pos_avg_iters: int = 80
    pos_avg_huber_scale: float = 0.15
    # Paper-exact GLOMAP Joint Camera + 3D Point Global Positioning options
    use_joint_positioning: bool = True
    joint_pos_bata_iters: int = 50  # Convex BATA warm-start before redescending Cauchy angular LM.
    joint_pos_lm_iters: int = 100
    joint_pos_cauchy_scale: float = 0.015
    joint_pos_cc_weight: float = 0.0
    max_positioning_tracks: int = 2**31 - 1
    # Gravity-aligned rotation averaging options
    gravity_weight: float = 5.0
    gravity_huber_deg: float = 5.0
    gravity_world: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    # 3D pose-prior (GPS/ENU/Cartesian) anchoring options
    pose_prior_weight: float = 5.0
    # Multi-component mapping & track filtering options
    min_model_size: int = 3
    max_num_models: int = 10
    tri_max_reproj_error: float = 15.0
    tri_min_angle_deg: float = 1.0
    filter_max_reproj_error: float = 4.0
    retriangulate_after_ba: bool = True
    ba_round1: Optional[BAConfig] = field(default_factory=_default_global_ba_round1)
    ba_round2: Optional[BAConfig] = field(default_factory=_default_global_ba_round2)
    ba_num_iterations: int = 3  # 0 skips global and rig BA
    random_seed: int = -1
    skip_rotation_averaging: bool = False
    skip_global_positioning: bool = False
    max_rotation_error_deg: float = 10.0
    gp_loss_function_scale: float = 0.1
    min_positioning_views: int = 3

    @classmethod
    def from_sfm(cls, sfm: SfMConfig) -> "GlobalSfMConfig":
        ba = sfm.global_ba
        r1 = replace(
            _default_global_ba_round1(),
            backend=ba.backend,
            refine_focal_length=ba.refine_focal_length,
            refine_principal_point=ba.refine_principal_point,
            refine_extra_params=ba.refine_extra_params,
        )
        r2 = replace(
            _default_global_ba_round2(),
            backend=ba.backend,
            refine_focal_length=ba.refine_focal_length,
            refine_principal_point=ba.refine_principal_point,
            refine_extra_params=ba.refine_extra_params,
        )
        return cls(random_seed=sfm.random_seed, ba_round1=r1, ba_round2=r2)

    def __post_init__(self) -> None:
        if not self.gp_loss_function_scale > 0 or self.joint_pos_lm_iters < 0:
            raise ValueError("Invalid global positioning loss scale or iteration limit")
        if self.min_positioning_views < 2 or self.max_positioning_tracks < 1:
            raise ValueError("Global positioning requires at least two views per track and one track")
        gw = tuple(float(v) for v in self.gravity_world)
        if len(gw) != 3 or not all(math.isfinite(v) for v in gw) or sum(v * v for v in gw) <= 1e-12:
            raise ValueError(
                f"GlobalSfMConfig.gravity_world must be a finite nonzero 3-vector, got {gw!r}"
            )
        object.__setattr__(self, "gravity_world", gw)
        if self.ba_round1 is None:
            object.__setattr__(self, "ba_round1", _default_global_ba_round1())
        if self.ba_round2 is None:
            object.__setattr__(self, "ba_round2", _default_global_ba_round2())


@dataclass(frozen=True)
class HierarchicalSfMConfig(ConfigBase):
    """Configuration for Hierarchical Structure-from-Motion."""

    leaf_max_num_images: int = 500
    image_overlap: int = 50
    min_model_size: int = 3
    leaf_mapper_type: str = "incremental"  # "incremental" or "global"
    refine_merged_ba: bool = True
    merge_max_reproj_error: float = 0.5
    pose_prior_weight: float = 5.0
    sfm_config: SfMConfig = field(default_factory=SfMConfig)
    global_config: Optional[GlobalSfMConfig] = None
    merge_ba_config: Optional[BAConfig] = None

    def __post_init__(self) -> None:
        if self.global_config is None:
            object.__setattr__(self, "global_config", GlobalSfMConfig.from_sfm(self.sfm_config))
        if self.merge_ba_config is None:
            object.__setattr__(
                self,
                "merge_ba_config",
                replace(self.sfm_config.global_ba, max_iterations=25, loss_type="huber", loss_scale=2.0),
            )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        _base: Optional["HierarchicalSfMConfig"] = None,
    ) -> "HierarchicalSfMConfig":
        cfg = super().from_dict(data, _base=_base)
        if _base is None and "sfm_config" in data:
            reset: Dict[str, Any] = {}
            if "global_config" not in data:
                reset["global_config"] = None
            if "merge_ba_config" not in data:
                reset["merge_ba_config"] = None
            if reset:
                cfg = replace(cfg, **reset)
        return cfg


@dataclass(frozen=True)
class PipelineConfig(ConfigBase):
    """Master configuration for the full Pallax pipeline."""

    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    sift: SiftConfig = field(default_factory=SiftConfig)
    dino: DINOConfig = field(default_factory=DINOConfig)
    superpoint_lightglue: SuperPointLightGlueConfig = field(default_factory=SuperPointLightGlueConfig)
    aliked_lightglue: ALIKEDLightGlueConfig = field(default_factory=ALIKEDLightGlueConfig)
    romav2: RoMaV2Config = field(default_factory=RoMaV2Config)
    match: MatchConfig = field(default_factory=MatchConfig)
    two_view: TwoViewConfig = field(default_factory=TwoViewConfig)
    sfm: SfMConfig = field(default_factory=SfMConfig)
    mvs: MVSConfig = field(default_factory=MVSConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    run_dense: bool = True
    export_binary: bool = True
    export_text: bool = True

    def frontend_mode(self) -> str:
        """Resolve active feature frontend: ``romav2``, ``aliked``, ``superpoint``, ``sift_lg``, or ``sift``."""
        if self.romav2.enabled:
            return "romav2"
        if self.aliked_lightglue.enabled:
            return "aliked"
        if self.superpoint_lightglue.enabled:
            return "superpoint"
        return (
            "sift_lg"
            if str(self.match.matcher_type).strip().lower() in ("lightglue", "lightglue_sift")
            else "sift"
        )

    def uses_lightglue(self, mode: Optional[str] = None) -> bool:
        """Return True when the resolved configuration uses a LightGlue neural matcher."""
        m = self.frontend_mode() if mode is None else mode
        if m == "romav2":
            return False
        if str(self.match.matcher_type).strip().lower().startswith("lightglue"):
            return True
        return (
            (m == "aliked" and str(self.aliked_lightglue.matcher).strip().lower() == "lightglue")
            or m in ("sift_lg", "superpoint")
        )

    def validate(self) -> None:
        """Validate cross-section invariants (such as DINO + LightGlue compatibility)."""
        mode = self.frontend_mode()
        if (
            self.dino.enabled
            and not self.romav2.enabled
            and self.uses_lightglue(mode)
            and str(self.dino.mode).strip().lower() != "retrieval"
        ):
            raise ValueError(
                f"LightGlue matcher ({mode}) requires dino.mode='retrieval', got {self.dino.mode!r}"
            )

    def effective_match_config(self) -> MatchConfig:
        """Resolve effective matching thresholds and retrieval neighbors for DINO configs."""
        match_cfg = self.match
        if self.dino.enabled and not self.romav2.enabled:
            default_match = MatchConfig()
            dino_mode = str(self.dino.mode).strip().lower()
            if (
                abs(match_cfg.max_distance - default_match.max_distance) < 1e-6
                and abs(match_cfg.max_ratio - default_match.max_ratio) < 1e-6
            ):
                if dino_mode in ("dino_only", "dense_grid"):
                    match_cfg = match_cfg.replace(max_distance=1.05, max_ratio=0.90)
                elif dino_mode == "hybrid":
                    match_cfg = match_cfg.replace(max_distance=1.00, max_ratio=0.85)
            if (
                match_cfg.mode == "dino"
                and match_cfg.vocab_tree_num_neighbors == default_match.vocab_tree_num_neighbors
            ):
                match_cfg = match_cfg.replace(vocab_tree_num_neighbors=int(self.dino.retrieval_num_neighbors))
        return match_cfg

    @classmethod
    def from_preset(cls, preset: str) -> "PipelineConfig":
        """Build a ready-to-run configuration preset for common reconstruction scenarios."""
        name = str(preset).strip().lower()
        if name == "white_wall":
            return cls(
                sift=SiftConfig.white_wall_preset(),
                dino=DINOConfig(enabled=True, mode="retrieval", model_name="dinov3-vits16"),
                match=MatchConfig(mode="dino"),
            )
        if name == "aliked_lg":
            return cls(
                aliked_lightglue=ALIKEDLightGlueConfig(enabled=True, model_name="aliked-n16rot"),
                match=MatchConfig(mode="exhaustive", matcher_type="lightglue_aliked"),
            )
        if name == "sift_lg":
            return cls(
                sift=SiftConfig.white_wall_preset(),
                match=MatchConfig(mode="exhaustive", matcher_type="lightglue_sift"),
            )
        if name == "splg_dino":
            return cls(
                superpoint_lightglue=SuperPointLightGlueConfig(
                    enabled=True, keypoint_threshold=0.0005, max_num_keypoints=4096
                ),
                dino=DINOConfig(enabled=True, mode="retrieval", model_name="dinov3-vits16"),
                match=MatchConfig(mode="dino", matcher_type="lightglue_superpoint"),
            )
        if name == "romav2_dino":
            return cls(
                romav2=RoMaV2Config(enabled=True, setting="fast", use_dino_retrieval=True),
                match=MatchConfig(mode="dino", matcher_type="romav2"),
            )
        raise ValueError(
            f"Unknown preset '{preset}'. Expected one of: {', '.join(PIPELINE_PRESETS)}"
        )


__all__ = [
    "ALIKEDLightGlueConfig",
    "BAConfig",
    "ConfigBase",
    "DINOConfig",
    "DataLoaderConfig",
    "FusionConfig",
    "GlobalSfMConfig",
    "HierarchicalSfMConfig",
    "MVSConfig",
    "MatchConfig",
    "PIPELINE_PRESETS",
    "PipelineConfig",
    "PnPConfig",
    "RoMaV2Config",
    "SfMConfig",
    "SiftConfig",
    "SuperPointLightGlueConfig",
    "TwoViewConfig",
]

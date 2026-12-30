"""Multi-GPU / Multi-Device SPMD data-parallel engine using ``jax.sharding`` & ``jax.shard_map``.

Distributes embarrassingly parallel COLMAP stages linearly across all available
JAX devices (multi-GPU NVLink/PCIe or multi-host TPU/GPU) using ``jax.make_mesh`` +
``NamedSharding(mesh, PartitionSpec("data"))`` and explicit ``jax.shard_map``:

  - ``sharded_extract_sift_batch``: SPMD batched SIFT (with Mosaic GPU kernels)
  - ``sharded_match_pairs_batch``: ``jax.shard_map`` bank-replicated Mosaic/TensorCore matcher
  - ``sharded_verify_two_view_batch``: SPMD batched two-view RANSAC + Sampson LM
  - ``sharded_patchmatch_mvs``: SPMD two-stage Photometric + Geometric PatchMatch MVS
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np

from pallax.config import MatchConfig, MVSConfig, SiftConfig, TwoViewConfig
from pallax.dense.mvs import DenseViewEstimate, run_patchmatch_mvs
from pallax.features.matching import _match_descriptors_core, _match_descriptors_jax
from pallax.features.sift import ImageFeatures, extract_sift_batch_gpu
from pallax.geometry.two_view import TwoViewGeometry, verify_image_pairs_batch
from pallax.geometry.undistort import UndistortedView
from pallax.kernels.buckets import coarse_bucket_size
from pallax.kernels.runtime import is_gpu_backend


def _get_shard_map():
    """Return top-level ``jax.shard_map`` (JAX 0.8+), falling back to experimental alias."""
    fn = getattr(jax, "shard_map", None)
    if fn is not None:
        return fn
    from jax.experimental.shard_map import shard_map as _exp_shard_map

    return _exp_shard_map


def num_devices() -> int:
    """Return total number of visible JAX accelerator/host devices."""
    return len(jax.devices())


def get_data_mesh(devices: Optional[Sequence[jax.Device]] = None) -> Mesh:
    """Create a 1D data-parallel Auto-axis ``Mesh`` over all available (or given) JAX devices."""
    if devices is None:
        devs = list(jax.devices())
        if hasattr(jax, "make_mesh"):
            axis_type_cls = getattr(jax.sharding, "AxisType", None)
            if axis_type_cls is not None:
                return jax.make_mesh((len(devs),), ("data",), axis_types=(axis_type_cls.Auto,))
            return jax.make_mesh((len(devs),), ("data",))
        return Mesh(np.array(devs), axis_names=("data",))
    devs = list(devices)
    return Mesh(np.array(devs), axis_names=("data",))


def make_data_sharding(mesh: Optional[Mesh] = None) -> NamedSharding:
    """Return a ``NamedSharding(mesh, PartitionSpec('data'))`` along batch axis 0."""
    return NamedSharding(mesh or get_data_mesh(), PartitionSpec("data"))


def shard_batch(
    arr: np.ndarray | jnp.ndarray,
    sharding: Optional[NamedSharding] = None,
) -> Tuple[jax.Array, int]:
    """Pad batch axis 0 to a multiple of ``num_devices`` and place on ``sharding`` (zero D2H for ``jax.Array``)."""
    sh = sharding or make_data_sharding()
    n_dev = len(sh.mesh.devices.flat)
    if isinstance(arr, jax.Array):
        orig_n = int(arr.shape[0])
        if orig_n == 0:
            raise ValueError("Cannot shard an empty batch along axis 0")
        rem = orig_n % n_dev
        if rem != 0:
            pad_n = n_dev - rem
            arr = jnp.concatenate([arr, jnp.repeat(arr[-1:], pad_n, axis=0)], axis=0)
        return jax.device_put(arr, sh), orig_n

    arr_np = np.asarray(arr)
    orig_n = int(arr_np.shape[0])
    if orig_n == 0:
        raise ValueError("Cannot shard an empty batch along axis 0")
    rem = orig_n % n_dev
    if rem != 0:
        pad_n = n_dev - rem
        arr_np = np.concatenate([arr_np, np.repeat(arr_np[-1:], pad_n, axis=0)], axis=0)
    return jax.device_put(arr_np, sh), orig_n


def sharded_extract_sift_batch(
    grays: List[np.ndarray],
    config: Optional[SiftConfig] = None,
    orig_sizes: Optional[List[Tuple[int, int]]] = None,
    masks: Optional[List[Optional[np.ndarray]]] = None,
    mesh: Optional[Mesh] = None,
) -> List[ImageFeatures]:
    """SPMD multi-device batched SIFT extraction across all devices in ``mesh``."""
    sh = make_data_sharding(mesh)
    return extract_sift_batch_gpu(
        grays,
        config=config,
        orig_sizes=orig_sizes,
        masks=masks,
        sharding=sh,
    )


@partial(jax.jit, static_argnames=("cross_check", "use_fp16_tc"))
def _match_pairs_batch_spmd(
    d1_b: jnp.ndarray,
    d2_b: jnp.ndarray,
    v1_b: jnp.ndarray,
    v2_b: jnp.ndarray,
    max_ratio: float,
    max_distance: float,
    cross_check: bool,
    use_fp16_tc: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """SPMD-shardable ``jax.vmap`` descriptor matcher over ``(P, B, D)`` pairs."""
    nn12_b, valid_b, _dist_b = jax.vmap(
        lambda a, b, va, vb: _match_descriptors_jax(
            a, b, va, vb, max_ratio, max_distance, cross_check, use_fp16_tc, False
        )
    )(d1_b, d2_b, v1_b, v2_b)
    return nn12_b, valid_b


@lru_cache(maxsize=16)
def _get_match_bank_shard_map_fn(mesh: Mesh, cross_check: bool, use_fp16_tc: bool):
    """Build a cached ``jax.jit(jax.shard_map(...))`` matcher over replicated descriptor banks.

    Each device executes ``jax.lax.scan`` over its local pair shard using Mosaic GPU /
    Zero-HBM Tensor Core matching (``use_mosaic=True``) with zero cross-device communication.
    """
    P = PartitionSpec
    shard_map_fn = _get_shard_map()

    def _local_scan(d1_bank, v1_bank, d2_bank, v2_bank, idx1_loc, idx2_loc, max_ratio, max_dist):
        def _step(_carry, ab):
            a, b = ab
            nn12, valid, _d1 = _match_descriptors_core(
                d1_bank[a],
                d2_bank[b],
                v1_bank[a],
                v2_bank[b],
                max_ratio,
                max_dist,
                cross_check,
                use_fp16_tc,
                True,
            )
            return None, (nn12, valid)

        _, (nn12_loc, valid_loc) = jax.lax.scan(_step, None, (idx1_loc, idx2_loc))
        return nn12_loc, valid_loc

    mapped = shard_map_fn(
        _local_scan,
        mesh=mesh,
        in_specs=(P(), P(), P(), P(), P("data"), P("data"), P(), P()),
        out_specs=(P("data"), P("data")),
    )
    return jax.jit(mapped)


def sharded_match_pairs_batch(
    features: Dict[int, ImageFeatures],
    pairs: Sequence[Tuple[int, int]],
    config: Optional[MatchConfig] = None,
    mesh: Optional[Mesh] = None,
) -> Dict[Tuple[int, int], np.ndarray]:
    """SPMD multi-device batched feature matching via ``jax.shard_map`` + replicated descriptor banks.

    Uploads each image's normalized descriptors ONCE per bank (FP16 on GPU, FP32 on CPU),
    shards only the int32 pair indices across devices, runs Mosaic GPU matching inside
    ``jax.shard_map``, and double-buffers chunk readbacks to overlap PCIe with GPU compute.
    """
    cfg = config or MatchConfig()
    valid_pairs = [
        (int(i), int(j))
        for (i, j) in pairs
        if i in features
        and j in features
        and features[i].descriptors.shape[0] >= 2
        and features[j].descriptors.shape[0] >= 2
    ]
    if not valid_pairs:
        return {}

    active_mesh = mesh or get_data_mesh()
    sh = NamedSharding(active_mesh, PartitionSpec("data"))
    rep = NamedSharding(active_mesh, PartitionSpec())
    n_dev = len(active_mesh.devices.flat)
    use_tc = is_gpu_backend()
    bank_np_dtype = np.float16 if use_tc else np.float32

    img_ids = sorted({idx for pair in valid_pairs for idx in pair})
    max_k = max(features[iid].descriptors.shape[0] for iid in img_ids)
    B = coarse_bucket_size(max_k, min_bucket=512, factor=4)
    D = int(features[img_ids[0]].descriptors.shape[1])
    elem_bytes = 2 if use_tc else 4

    # Cache normalized finite-sanitized descriptors per image on host
    norm_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _get_norm_desc(iid: int) -> Tuple[np.ndarray, np.ndarray]:
        cached = norm_cache.get(iid)
        if cached is not None:
            return cached
        d = features[iid].descriptors.astype(np.float32, copy=False)
        fin = np.all(np.isfinite(d), axis=-1)
        d_safe = np.where(fin[:, None], d, 0.0)
        norms = np.maximum(np.linalg.norm(d_safe, axis=-1, keepdims=True), 1e-8)
        d_norm = np.where(fin[:, None], d_safe / norms, 0.0).astype(bank_np_dtype, copy=False)
        norm_cache[iid] = (d_norm, fin)
        return d_norm, fin

    def _build_replicated_bank(id_list: List[int]) -> Tuple[jax.Array, jax.Array]:
        K_img = len(id_list)
        d_bank = np.zeros((K_img, B, D), dtype=bank_np_dtype)
        v_bank = np.zeros((K_img, B), dtype=bool)
        for slot, iid in enumerate(id_list):
            d_n, fin = _get_norm_desc(iid)
            n = d_n.shape[0]
            d_bank[slot, :n] = d_n
            v_bank[slot, :n] = fin
        return jax.device_put((d_bank, v_bank), rep)

    # Cap per-bank VRAM (~512 MB) so huge collections never OOM while typical scenes upload ONCE
    max_bank_bytes = 512 * 1024 * 1024
    max_imgs_per_bank = max(1, max_bank_bytes // max(1, B * D * elem_bytes))
    blocks = [
        img_ids[s : s + max_imgs_per_bank]
        for s in range(0, len(img_ids), max_imgs_per_bank)
    ]
    blk_of = {iid: bi for bi, blk in enumerate(blocks) for iid in blk}
    sub_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i, j in valid_pairs:
        sub_map.setdefault((blk_of[i], blk_of[j]), []).append((i, j))

    match_fn = _get_match_bank_shard_map_fn(active_mesh, bool(cfg.cross_check), use_tc)
    max_ratio_j, max_dist_j = jax.device_put(
        (np.float32(cfg.max_ratio), np.float32(cfg.max_distance)), rep
    )
    chunk_pairs = max(n_dev, ((32 + n_dev - 1) // n_dev) * n_dev)
    min_matches = int(cfg.min_num_matches)
    results: Dict[Tuple[int, int], np.ndarray] = {}

    def _drain_chunk(chunk_items, k_real_c, nn12_fut, valid_fut):
        nn12_h, valid_h = jax.device_get((nn12_fut, valid_fut))
        nn12_np = np.asarray(nn12_h, dtype=np.int32)[:k_real_c]
        valid_np = np.asarray(valid_h, dtype=bool)[:k_real_c]
        for loc, (ci, cj) in enumerate(chunk_items):
            n1 = features[ci].descriptors.shape[0]
            m_idx = np.nonzero(valid_np[loc, :n1])[0].astype(np.int32)
            if m_idx.shape[0] >= min_matches:
                results[(ci, cj)] = np.stack([m_idx, nn12_np[loc, m_idx]], axis=-1)

    for bi, i_blk in enumerate(blocks):
        needed_j = [bj for bj in range(len(blocks)) if (bi, bj) in sub_map]
        if not needed_j:
            continue
        d1_bank, v1_bank = _build_replicated_bank(i_blk)
        i_pos = {iid: pos for pos, iid in enumerate(i_blk)}

        for bj in needed_j:
            j_blk = blocks[bj]
            sub_pairs = sub_map[(bi, bj)]
            if bi == bj:
                d2_bank, v2_bank = d1_bank, v1_bank
                j_pos = i_pos
            else:
                d2_bank, v2_bank = _build_replicated_bank(j_blk)
                j_pos = {iid: pos for pos, iid in enumerate(j_blk)}

            P_pad = (
                chunk_pairs
                if len(sub_pairs) > chunk_pairs
                else ((len(sub_pairs) + n_dev - 1) // n_dev) * n_dev
            )
            prev_pending = None
            for start in range(0, len(sub_pairs), P_pad):
                chunk = sub_pairs[start : start + P_pad]
                k_real = len(chunk)
                idx1_np = np.empty((P_pad,), dtype=np.int32)
                idx2_np = np.empty((P_pad,), dtype=np.int32)
                for loc, (i, j) in enumerate(chunk):
                    idx1_np[loc] = i_pos[i]
                    idx2_np[loc] = j_pos[j]
                if k_real < P_pad:
                    idx1_np[k_real:] = idx1_np[k_real - 1]
                    idx2_np[k_real:] = idx2_np[k_real - 1]

                idx1_j, idx2_j = jax.device_put((idx1_np, idx2_np), sh)
                nn12_b, valid_b = match_fn(
                    d1_bank, v1_bank, d2_bank, v2_bank, idx1_j, idx2_j, max_ratio_j, max_dist_j
                )
                if prev_pending is not None:
                    _drain_chunk(*prev_pending)
                prev_pending = (chunk, k_real, nn12_b, valid_b)
            if prev_pending is not None:
                _drain_chunk(*prev_pending)

    return results


def sharded_verify_two_view_batch(
    features: dict,
    raw_matches: dict,
    cameras: dict,
    image_metas: dict,
    config: Optional[TwoViewConfig] = None,
    guided_matching: bool = False,
    match_config: Optional[MatchConfig] = None,
    mesh: Optional[Mesh] = None,
    detect_watermarks: bool = True,
) -> Dict[Tuple[int, int], TwoViewGeometry]:
    """SPMD multi-device batched two-view geometric verification across all devices."""
    sh = make_data_sharding(mesh)
    return verify_image_pairs_batch(
        features,
        raw_matches,
        cameras,
        image_metas,
        config=config,
        guided_matching=guided_matching,
        match_config=match_config,
        sharding=sh,
        detect_watermarks=detect_watermarks,
    )


def sharded_patchmatch_mvs(
    views: Dict[int, UndistortedView],
    src_views_map: Dict[int, List[int]],
    depth_ranges: Dict[int, Tuple[float, float]],
    config: Optional[MVSConfig] = None,
    masks: Optional[Dict[int, np.ndarray]] = None,
    verbose: bool = True,
    mesh: Optional[Mesh] = None,
) -> Dict[int, DenseViewEstimate]:
    """SPMD multi-device batched two-stage (Photometric + Geometric) PatchMatch MVS.

    Delegates directly to ``run_patchmatch_mvs(..., sharding=make_data_sharding(mesh))``
    for zero Stage-1->2 host round-trips, full gray/depth sanitization, mixed-S source
    padding, and automatic fallback for heterogeneous resolutions or LRU disk caching.
    """
    return run_patchmatch_mvs(
        views,
        src_views_map,
        depth_ranges,
        config=config,
        masks=masks,
        verbose=verbose,
        sharding=make_data_sharding(mesh),
    )

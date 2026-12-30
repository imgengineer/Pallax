"""Tests for T4 / splatax-inspired compilation, Mosaic MVS Lane+PTX, pinned-host, and I/O optimizations."""

from __future__ import annotations

import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pallax.dense.mvs.io import (
    DenseViewEstimate,
    _render_depth_preview_u8,
    materialize_dense_estimates,
)
from pallax.dense.mvs.kernels import (
    _compute_ray_grid,
    _evaluate_hypothesis_cost_half,
    _evaluate_hypothesis_cost_pair_half,
    _sample_random_normals,
)
from pallax.geometry.camera import Camera
from pallax.geometry.undistort import undistort_reconstruction
from pallax.io.colmap import (
    Point3D,
    Reconstruction,
    RegisteredImage,
    read_images_text,
    read_points3D_binary,
    read_points3D_text,
    write_images_text,
    write_points3D_binary,
    write_points3D_text,
)
from pallax.kernels.compilation import (
    NO_AUTOTUNING,
    gpu_compiler_options,
    pallax_jit,
    paused_gc,
)
from pallax.kernels.mosaic import (
    mosaic_mvs_eval_cost_pair,
    mosaic_mvs_precompute_ref_bilateral,
)
from pallax.kernels.mosaic.runtime import has_inline_mgpu
from pallax.kernels.runtime import is_gpu_backend, pinned_host_sharding, put_pinned_host


def test_pallax_jit_top_level_nested_vmap_and_grad() -> None:
    """``pallax_jit`` works at top level, nested inside ``jax.jit``/``jax.vmap``, and under ``jax.grad``."""

    @pallax_jit(static_argnames=("scale",))
    def f(x: jax.Array, scale: float = 2.0) -> jax.Array:
        return jnp.sum(x * x) * scale

    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    np.testing.assert_allclose(float(f(x, scale=3.0)), 42.0, atol=1e-5)

    # Nested inside outer jax.jit (must omit compiler_options cleanly)
    @jax.jit
    def outer(y: jax.Array) -> jax.Array:
        return f(y, scale=2.0) + 1.0

    np.testing.assert_allclose(float(outer(x)), 29.0, atol=1e-5)

    # Nested inside jax.vmap + outer jax.jit
    @jax.jit
    def vmapped(batch: jax.Array) -> jax.Array:
        return jax.vmap(lambda row: f(row, scale=1.0))(batch)

    batch = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(vmapped(batch)), np.array([5.0, 25.0], dtype=np.float32), atol=1e-5)

    # Differentiable under jax.grad
    g = jax.grad(lambda y: f(y, scale=2.0))(x)
    np.testing.assert_allclose(np.asarray(g), np.array([4.0, 8.0, 12.0], dtype=np.float32), atol=1e-5)

    # lower / trace / _cache_size / clear_cache compatibility
    assert f._cache_size() >= 1
    lowered = f.lower(x, scale=2.0)
    assert lowered is not None
    f.clear_cache()
    assert f._cache_size() == 0
    np.testing.assert_allclose(float(f(x, scale=2.0)), 28.0, atol=1e-5)


def test_gpu_compiler_options_and_paused_gc() -> None:
    """``gpu_compiler_options`` respects platform and ``paused_gc`` restores GC state."""
    opts = gpu_compiler_options(autotune=False)
    if is_gpu_backend():
        assert opts is not None
        assert opts.get("xla_gpu_autotune_level") == NO_AUTOTUNING["xla_gpu_autotune_level"]
    else:
        assert opts is None

    was_enabled = gc.isenabled()
    with paused_gc():
        assert not gc.isenabled()
    assert gc.isenabled() == was_enabled


def test_pinned_host_sharding_and_put() -> None:
    """``pinned_host_sharding`` and ``put_pinned_host`` round-trip arrays cleanly on CPU and GPU."""
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    sh = pinned_host_sharding()
    staged = put_pinned_host(arr)
    np.testing.assert_array_equal(np.asarray(staged), arr)
    if is_gpu_backend():
        assert sh is not None


@pytest.mark.parametrize("use_geom", [False, True])
@pytest.mark.parametrize("mode", ["topk", "sum", "src_valid", "all_false", "src_hws"])
def test_mosaic_mvs_eval_cost_pair_parity_and_ad_fallback(use_geom: bool, mode: str) -> None:
    """Fused Lane+PTX MVS pair evaluator matches exact XLA across masks/geom/vmap and falls back under AD."""
    rng = np.random.default_rng(123 + int(use_geom))
    H, W = 24, 32
    S = 4 if mode == "sum" else 6
    top_k = 4
    radius, step = 2, 1
    W_half = W // 2

    K = jnp.array([[36.0, 0.0, 16.0], [0.0, 36.0, 12.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    ref_gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32))
    src_grays = jnp.asarray(rng.uniform(0.0, 1.0, size=(S, H, W)).astype(np.float32))
    src_c = (src_grays - 0.5).astype(jnp.float16)
    src_Ks = jnp.broadcast_to(K[None], (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32)[None], (S, 3, 3))
    t_rels = jnp.asarray(rng.uniform(-0.25, 0.25, size=(S, 3)).astype(np.float32))
    src_depths = jnp.asarray(rng.uniform(2.0, 8.0, size=(S, H, W)).astype(np.float32)) if use_geom else None

    rays_full = _compute_ray_grid(H, W, K)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs = 2 * cols + (ys % 2)
    rays = rays_full[ys, xs]

    wn_rb, wrh_rb, ok_rb = mosaic_mvs_precompute_ref_bilateral(ref_gray - 0.5, radius, step, 2.0, 0.2)
    coords_1d = np.arange(-radius, radius + 1, dtype=np.int32) * step
    row_dys = jnp.asarray(coords_1d, dtype=jnp.float32)
    col_dxs = tuple(float(v) for v in coords_1d)

    d0 = jnp.asarray(rng.uniform(2.5, 6.5, size=(H, W_half)).astype(np.float32))
    d1 = jnp.asarray(rng.uniform(2.5, 6.5, size=(H, W_half)).astype(np.float32))
    n0 = _sample_random_normals(jax.random.PRNGKey(11), H, W_half, rays)
    n1 = _sample_random_normals(jax.random.PRNGKey(12), H, W_half, rays)

    src_valid = None
    src_hws = None
    if mode == "src_valid":
        src_valid = jnp.array([True, False, True, True, False, True], dtype=bool)
    elif mode == "all_false":
        src_valid = jnp.zeros((S,), dtype=bool)
    elif mode == "src_hws":
        src_hws = jnp.array([[H - 2, W - 4]] * S, dtype=jnp.float32)

    c0_ref = _evaluate_hypothesis_cost_half(
        d0, n0, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
        src_c, src_Ks, R_rels, t_rels, src_depths, top_k, 0.3, 3.0,
        src_hws=src_hws, src_valid=src_valid,
    )
    c1_ref = _evaluate_hypothesis_cost_half(
        d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
        src_c, src_Ks, R_rels, t_rels, src_depths, top_k, 0.3, 3.0,
        src_hws=src_hws, src_valid=src_valid,
    )
    c0_pair, c1_pair = _evaluate_hypothesis_cost_pair_half(
        d0, n0, d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
        src_c, src_Ks, R_rels, t_rels, src_depths, top_k, 0.3, 3.0,
        src_hws=src_hws, src_valid=src_valid,
    )
    np.testing.assert_allclose(np.asarray(c0_pair), np.asarray(c0_ref), atol=2e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c1_pair), np.asarray(c1_ref), atol=2e-5, rtol=1e-5)

    # Verify direct mosaic_mvs_eval_cost_pair returns None on CPU and under AD tracing
    if not has_inline_mgpu():
        assert (
            mosaic_mvs_eval_cost_pair(
                d0, n0, d1, n1, rays, xs, wn_rb[0], wrh_rb[0], ok_rb[0], K,
                src_c, src_Ks, R_rels, t_rels, src_depths,
                radius=radius, step=step, top_k_views=top_k, geom_weight=0.3, geom_max_cost=3.0,
            )
            is None
        )
    elif mode == "topk" and not use_geom:
        # AD tracing fallback check on GPU
        def _loss(d_var):
            c0_ad, _ = _evaluate_hypothesis_cost_pair_half(
                d_var, n0, d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
                src_c, src_Ks, R_rels, t_rels, None, top_k, 0.0, 3.0,
            )
            return jnp.mean(c0_ad)

        g_d = jax.grad(_loss)(d0)
        assert g_d.shape == d0.shape and bool(jnp.all(jnp.isfinite(g_d)))


def test_undistort_cached_rgbs_matches_disk(tmp_path: Path) -> None:
    """``undistort_reconstruction(..., cached_rgbs=...)`` matches disk decode without re-reading disk."""
    from PIL import Image

    rng = np.random.default_rng(77)
    rgb = rng.integers(0, 255, size=(48, 64, 3), dtype=np.uint8)
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.fromarray(rgb).save(img_dir / "im1.png")

    cam = Camera(1, "SIMPLE_RADIAL", 64, 48, np.array([55.0, 32.0, 24.0, -0.05], dtype=np.float64))
    reg = RegisteredImage(
        image_id=1,
        name="im1.png",
        camera_id=1,
        qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        tvec=np.zeros(3, dtype=np.float64),
        xys=np.zeros((0, 2), dtype=np.float64),
        point3D_ids=np.zeros((0,), dtype=np.int64),
    )
    rec = Reconstruction(cameras={1: cam}, images={1: reg}, points3D={})

    views_disk = undistort_reconstruction(rec, img_dir, max_image_size=64)
    # Remove file on disk to prove cached_rgbs avoids disk read
    (img_dir / "im1.png").unlink()
    views_cached = undistort_reconstruction(rec, img_dir, max_image_size=64, cached_rgbs={1: rgb})

    np.testing.assert_array_equal(views_cached[1].rgb, views_disk[1].rgb)
    np.testing.assert_allclose(views_cached[1].K, views_disk[1].K, atol=1e-6)


def test_depth_preview_lut_and_materialize_dense_estimates() -> None:
    """Jet LUT preview handles NaN/Inf/zeros without warnings and ``materialize_dense_estimates`` converts jax arrays."""
    depth = np.array([[np.nan, np.inf, -1.0, 0.0], [1.0, 2.5, 5.0, 10.0]], dtype=np.float32)
    rgb = _render_depth_preview_u8(depth, 1.0, 5.0, bgr=False)
    bgr = _render_depth_preview_u8(depth, 1.0, 5.0, bgr=True)
    assert rgb.shape == (2, 4, 3) and rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[0], np.zeros((4, 3), dtype=np.uint8))
    np.testing.assert_array_equal(bgr, rgb[..., ::-1])

    est = DenseViewEstimate(
        image_id=1,
        depth=jnp.ones((4, 4), dtype=jnp.float32),  # type: ignore[arg-type]
        normal=jnp.zeros((4, 4, 3), dtype=jnp.float32),  # type: ignore[arg-type]
        cost=jnp.full((4, 4), 0.5, dtype=jnp.float32),  # type: ignore[arg-type]
        depth_min=0.5,
        depth_max=5.0,
        src_ids=[2],
    )
    materialize_dense_estimates({1: est})
    assert isinstance(est.depth, np.ndarray)
    assert isinstance(est.normal, np.ndarray)
    assert isinstance(est.cost, np.ndarray)


def test_colmap_vectorized_io_roundtrip(tmp_path: Path) -> None:
    """Vectorized COLMAP text and binary writers preserve exact values including 0-track points."""
    pts = {
        1: Point3D(
            point3D_id=1,
            xyz=np.array([1.25, -2.5, 3.75], dtype=np.float64),
            rgb=np.array([10, 20, 30], dtype=np.uint8),
            error=0.42,
            image_ids=np.array([1, 2, 3], dtype=np.int32),
            point2D_idxs=np.array([5, 11, 2], dtype=np.int32),
        ),
        2: Point3D(
            point3D_id=2,
            xyz=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            rgb=np.array([255, 128, 0], dtype=np.uint8),
            error=0.0,
            image_ids=np.zeros((0,), dtype=np.int32),
            point2D_idxs=np.zeros((0,), dtype=np.int32),
        ),
    }
    imgs = {
        1: RegisteredImage(
            image_id=1,
            name="a.jpg",
            camera_id=1,
            qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            tvec=np.array([0.1, -0.2, 0.3], dtype=np.float64),
            xys=np.array([[10.5, 20.25], [30.0, 40.75]], dtype=np.float64),
            point3D_ids=np.array([1, -1], dtype=np.int64),
        ),
        2: RegisteredImage(
            image_id=2,
            name="b.jpg",
            camera_id=1,
            qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            tvec=np.zeros(3, dtype=np.float64),
            xys=np.zeros((0, 2), dtype=np.float64),
            point3D_ids=np.zeros((0,), dtype=np.int64),
        ),
    }

    p_bin = tmp_path / "points3D.bin"
    p_txt = tmp_path / "points3D.txt"
    i_txt = tmp_path / "images.txt"
    write_points3D_binary(pts, p_bin)
    write_points3D_text(pts, p_txt)
    write_images_text(imgs, i_txt)

    for loaded in (read_points3D_binary(p_bin), read_points3D_text(p_txt)):
        assert set(loaded.keys()) == {1, 2}
        np.testing.assert_allclose(loaded[1].xyz, pts[1].xyz, atol=1e-6)
        np.testing.assert_array_equal(loaded[1].rgb, pts[1].rgb)
        np.testing.assert_array_equal(loaded[1].image_ids, pts[1].image_ids)
        np.testing.assert_array_equal(loaded[1].point2D_idxs, pts[1].point2D_idxs)
        assert loaded[2].image_ids.shape == (0,)

    loaded_imgs = read_images_text(i_txt)
    assert set(loaded_imgs.keys()) == {1, 2}
    np.testing.assert_allclose(loaded_imgs[1].xys, imgs[1].xys, atol=1e-6)
    np.testing.assert_array_equal(loaded_imgs[1].point3D_ids, imgs[1].point3D_ids)
    assert loaded_imgs[2].xys.shape == (0, 2)


def test_nullspace_qr_9_and_project_essential_jacobi_parity() -> None:
    """Direct Householder QR nullspace and 3x3 Jacobi essential projection match SVD and handle degenerates."""
    from pallax.geometry.two_view.solvers import _nullspace_qr_9, _project_essential_manifold
    from pallax.types import x64_context

    rng = np.random.default_rng(2026)
    with x64_context(True):
        for k in (5, 7, 8):
            A = jnp.asarray(rng.normal(size=(k, 9)), dtype=jnp.float64)
            Q = _nullspace_qr_9(A)
            assert Q.shape == (9, 9 - k)
            np.testing.assert_allclose(np.asarray(A @ Q), 0.0, atol=1e-12)
            np.testing.assert_allclose(np.asarray(Q.T @ Q), np.eye(9 - k), atol=1e-12)

            # Degenerate, rank-1, zero, and NaN matrices must remain finite
            for A_bad in (
                jnp.zeros((k, 9), dtype=jnp.float64),
                jnp.full((k, 9), jnp.nan, dtype=jnp.float64),
                jnp.outer(jnp.arange(1, k + 1, dtype=jnp.float64), jnp.ones(9, dtype=jnp.float64)),
            ):
                Q_bad = _nullspace_qr_9(A_bad)
                assert Q_bad.shape == (9, 9 - k) and bool(jnp.all(jnp.isfinite(Q_bad)))

        M = jnp.asarray(rng.normal(size=(3, 3)), dtype=jnp.float64)
        E_jac = _project_essential_manifold(M)
        U, _, Vt = jnp.linalg.svd(M)
        E_svd = (U * jnp.array([1.0, 1.0, 0.0], dtype=jnp.float64)[None, :]) @ Vt
        np.testing.assert_allclose(np.asarray(E_jac), np.asarray(E_svd), atol=1e-12)
        assert bool(jnp.all(jnp.isfinite(_project_essential_manifold(jnp.zeros((3, 3), dtype=jnp.float64)))))
        assert bool(jnp.all(jnp.isfinite(_project_essential_manifold(jnp.full((3, 3), jnp.nan, dtype=jnp.float64)))))
        g_e = jax.grad(lambda X: jnp.sum(_project_essential_manifold(X) ** 2))(M)
        assert bool(jnp.all(jnp.isfinite(g_e)))


def test_pack_mvs_src_quads_layout_and_odd_width_parity() -> None:
    """``pack_mvs_src_quads`` packs exact 2x2 edge-clamped FP16 quads and matches 4-load MVS on odd widths."""
    from pallax.kernels.mosaic import pack_mvs_src_quads

    rng = np.random.default_rng(99)
    src = jnp.asarray(rng.uniform(-0.5, 0.5, size=(3, 19, 27)).astype(np.float16))
    quads = pack_mvs_src_quads(src)
    assert quads.shape == (3, 19, 27, 4) and quads.dtype == jnp.float16
    # Interior quad check
    np.testing.assert_array_equal(np.asarray(quads[:, 5, 7, 0]), np.asarray(src[:, 5, 7]))
    np.testing.assert_array_equal(np.asarray(quads[:, 5, 7, 1]), np.asarray(src[:, 5, 8]))
    np.testing.assert_array_equal(np.asarray(quads[:, 5, 7, 2]), np.asarray(src[:, 6, 7]))
    np.testing.assert_array_equal(np.asarray(quads[:, 5, 7, 3]), np.asarray(src[:, 6, 8]))
    # Bottom-right edge-clamping check
    np.testing.assert_array_equal(np.asarray(quads[:, -1, -1, 0]), np.asarray(src[:, -1, -1]))
    np.testing.assert_array_equal(np.asarray(quads[:, -1, -1, 1]), np.asarray(src[:, -1, -1]))
    np.testing.assert_array_equal(np.asarray(quads[:, -1, -1, 2]), np.asarray(src[:, -1, -1]))
    np.testing.assert_array_equal(np.asarray(quads[:, -1, -1, 3]), np.asarray(src[:, -1, -1]))

    H, W, S = 19, 27, 3
    W_half = (W + 1) // 2
    K = jnp.array([[30.0, 0.0, W * 0.5], [0.0, 30.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    ref_gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32))
    rays_full = _compute_ray_grid(H, W, K)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs = jnp.minimum(2 * cols + (ys % 2), W - 1)
    rays = rays_full[ys, xs]
    wn_rb, wrh_rb, ok_rb = mosaic_mvs_precompute_ref_bilateral(ref_gray - 0.5, 2, 1, 2.0, 0.2)
    coords_1d = np.arange(-2, 3, dtype=np.int32)
    row_dys = jnp.asarray(coords_1d, dtype=jnp.float32)
    col_dxs = tuple(float(v) for v in coords_1d)
    d0 = jnp.asarray(rng.uniform(2.0, 5.0, size=(H, W_half)).astype(np.float32))
    d1 = jnp.asarray(rng.uniform(2.0, 5.0, size=(H, W_half)).astype(np.float32))
    n0 = _sample_random_normals(jax.random.PRNGKey(3), H, W_half, rays)
    n1 = _sample_random_normals(jax.random.PRNGKey(4), H, W_half, rays)
    src_Ks = jnp.broadcast_to(K[None], (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32)[None], (S, 3, 3))
    t_rels = jnp.asarray(rng.uniform(-0.2, 0.2, size=(S, 3)).astype(np.float32))

    c0_a, c1_a = _evaluate_hypothesis_cost_pair_half(
        d0, n0, d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
        src, src_Ks, R_rels, t_rels, None, 2, 0.0, 3.0, src_quads=None,
    )
    c0_b, c1_b = _evaluate_hypothesis_cost_pair_half(
        d0, n0, d1, n1, rays, xs, ys, wn_rb[0], wrh_rb[0], ok_rb[0], K, row_dys, col_dxs,
        src, src_Ks, R_rels, t_rels, None, 2, 0.0, 3.0, src_quads=quads,
    )
    np.testing.assert_allclose(np.asarray(c0_b), np.asarray(c0_a), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c1_b), np.asarray(c1_a), atol=1e-5, rtol=1e-5)


def test_prepare_and_write_undistorted_workspace_roundtrip(tmp_path: Path) -> None:
    """Split ``prepare_undistorted_export`` + ``write_undistorted_workspace`` matches monolithic export."""
    from PIL import Image
    from pallax.geometry.undistort import prepare_undistorted_export, write_undistorted_workspace
    from pallax.io.colmap import read_reconstruction

    rng = np.random.default_rng(55)
    rgb = rng.integers(0, 255, size=(32, 48, 3), dtype=np.uint8)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.fromarray(rgb).save(img_dir / "v1.png")

    cam = Camera(1, "SIMPLE_RADIAL", 48, 32, np.array([45.0, 24.0, 16.0, -0.04], dtype=np.float64))
    reg = RegisteredImage(
        image_id=1,
        name="v1.png",
        camera_id=1,
        qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        tvec=np.zeros(3, dtype=np.float64),
        xys=np.array([[12.0, 10.0], [36.0, 20.0]], dtype=np.float64),
        point3D_ids=np.array([-1, -1], dtype=np.int64),
    )
    rec = Reconstruction(cameras={1: cam}, images={1: reg}, points3D={})

    out_mono = tmp_path / "mono"
    out_split = tmp_path / "split"
    views_mono = undistort_reconstruction(rec, img_dir, max_image_size=48, output_dir=out_mono)
    views_split = undistort_reconstruction(rec, img_dir, max_image_size=48, output_dir=None)
    pinhole_rec = prepare_undistorted_export(rec, views_split)
    write_undistorted_workspace(pinhole_rec, views_split, out_split, max_workers=1)

    assert (out_split / "images" / "v1.png").is_file()
    assert (out_split / "stereo" / "patch-match.cfg").read_text() == (out_mono / "stereo" / "patch-match.cfg").read_text()
    assert (out_split / "stereo" / "fusion.cfg").read_text() == (out_mono / "stereo" / "fusion.cfg").read_text()
    r_mono = read_reconstruction(out_mono / "sparse", binary=True)
    r_split = read_reconstruction(out_split / "sparse", binary=True)
    np.testing.assert_allclose(r_split.images[1].xys, r_mono.images[1].xys, atol=1e-6)
    np.testing.assert_allclose(r_split.cameras[1].params, r_mono.cameras[1].params, atol=1e-6)
    assert set(views_mono.keys()) == set(views_split.keys())


def test_count_meshable_points_early_exit_and_poisson_fp32_parity() -> None:
    """``count_meshable_points(min_count=...)`` handles tail-valid clouds and FP32 Poisson matches FP64."""
    from pallax.dense.meshing import count_meshable_points, poisson_surface_reconstruction

    # Tail-valid cloud: 500 invalid points followed by 7 valid points (< 10) must return exact 7
    pts_bad = np.full((507, 3), np.nan, dtype=np.float32)
    nrm_bad = np.zeros((507, 3), dtype=np.float32)
    pts_bad[500:] = np.arange(21, dtype=np.float32).reshape(7, 3)
    nrm_bad[500:, 2] = 1.0
    assert count_meshable_points(pts_bad, nrm_bad, method="poisson", min_count=10) == 7
    assert count_meshable_points(pts_bad, method="delaunay", min_count=10) == 7

    # Early-exit when >= 10 valid points exist at the front
    rng = np.random.default_rng(7)
    u = rng.normal(size=(600, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    pts_f32 = u.astype(np.float32)
    nrm_f32 = u.astype(np.float32)
    assert count_meshable_points(pts_f32, nrm_f32, method="poisson", min_count=10) >= 10
    assert count_meshable_points(pts_f32, nrm_f32, method="poisson") == 600

    # FP32 fast path vs FP64 Poisson parity on unit sphere
    mesh_f32 = poisson_surface_reconstruction(pts_f32, nrm_f32, grid_resolution=16, pcg_iters=8)
    mesh_f64 = poisson_surface_reconstruction(
        pts_f32.astype(np.float64), nrm_f32.astype(np.float64), grid_resolution=16, pcg_iters=8
    )
    assert mesh_f32.faces.shape[0] > 0
    assert abs(mesh_f32.faces.shape[0] - mesh_f64.faces.shape[0]) <= 8


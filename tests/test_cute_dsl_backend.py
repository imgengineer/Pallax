"""Comprehensive test suite for Pallax's NVIDIA CuTe DSL GPU kernel backend and backend dispatcher."""

from __future__ import annotations

import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pallax
from pallax.cli import main as cli_main
from pallax.kernels.backend import (
    ENV_KERNEL_BACKEND,
    available_kernel_backends,
    get_kernel_backend,
    kernel_backend,
    resolve_kernel_backend,
    set_kernel_backend,
    use_cute_backend,
    use_mosaic_backend,
)
from pallax.kernels.cute import (
    build_sift_descriptor_cell_tables,
    cute_blur_1d_horizontal,
    cute_blur_1d_horizontal_dynamic,
    cute_blur_1d_vertical,
    cute_blur_1d_vertical_dynamic,
    cute_caspar_tiled_bc_linearize,
    cute_caspar_tiled_schur_bwd,
    cute_caspar_tiled_schur_fwd,
    cute_caspar_tiled_schur_precond,
    cute_dog_extrema_3d,
    cute_homography_msac_scores,
    cute_local_correlation_nhwc,
    cute_match_descriptors_top2,
    cute_mvs_eval_cost_pair,
    cute_mvs_precompute_ref_bilateral,
    cute_mvs_propagate_planes_8nb,
    cute_pnp_msac_scores,
    cute_sampson_msac_scores,
    cute_separable_blur_2d,
    cute_separable_blur_2d_dynamic,
    cute_sift_descriptor_hist_128,
    cute_sift_orientation_hist_peaks,
    get_cute_dsl_version,
    has_cute_dsl,
    pack_mvs_src_quads,
)
from pallax.kernels.mosaic import (
    has_mosaic_gpu,
    mosaic_caspar_tiled_bc_linearize,
    mosaic_caspar_tiled_schur_bwd,
    mosaic_caspar_tiled_schur_fwd,
    mosaic_caspar_tiled_schur_precond,
    mosaic_dog_extrema_3d,
    mosaic_homography_msac_scores,
    mosaic_local_correlation_nhwc,
    mosaic_match_descriptors_top2,
    mosaic_mvs_eval_cost_pair,
    mosaic_mvs_precompute_ref_bilateral,
    mosaic_mvs_propagate_planes_8nb,
    mosaic_pnp_msac_scores,
    mosaic_sampson_msac_scores,
    mosaic_separable_blur_2d,
    mosaic_separable_blur_2d_dynamic,
    mosaic_sift_descriptor_hist_128,
    mosaic_sift_orientation_hist_peaks,
)


# ---------------------------------------------------------------------------
# Backend selector, lazy imports, and CLI info
# ---------------------------------------------------------------------------


def test_kernel_backend_selection_and_context_manager(monkeypatch):
    monkeypatch.delenv(ENV_KERNEL_BACKEND, raising=False)
    prev = set_kernel_backend(None)
    try:
        assert get_kernel_backend() == "auto"
        assert "xla" in available_kernel_backends()

        with kernel_backend("xla") as active:
            assert active == "xla"
            assert get_kernel_backend() == "xla"
            assert resolve_kernel_backend() == "xla"
            assert not use_cute_backend()
            assert not use_mosaic_backend()

            with kernel_backend("cute"):
                assert get_kernel_backend() == "cute"
                expected = "cute" if has_cute_dsl() else "xla"
                assert resolve_kernel_backend() == expected
                assert use_cute_backend() == has_cute_dsl()

            assert get_kernel_backend() == "xla"

        assert get_kernel_backend() == "auto"

        # Env var respected when no explicit override is set
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "xla")
        assert get_kernel_backend() == "xla"
        assert resolve_kernel_backend() == "xla"

        # Explicit set_kernel_backend overrides env var
        set_kernel_backend("cute")
        assert get_kernel_backend() == "cute"
        set_kernel_backend(None)
        assert get_kernel_backend() == "xla"

        with pytest.raises(ValueError, match="Unsupported kernel backend"):
            set_kernel_backend("invalid_backend")
    finally:
        set_kernel_backend(None if prev == "auto" else prev)


def test_lazy_import_does_not_import_jax_or_cutlass():
    code = (
        "import sys, pallax, pallax.kernels.backend; "
        "assert 'jax' not in sys.modules, 'jax eagerly imported'; "
        "assert 'cutlass' not in sys.modules, 'cutlass eagerly imported'; "
        "assert pallax.get_kernel_backend() in ('auto', 'mosaic', 'cute', 'xla')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_info_reports_cute_dsl_and_kernel_backend(capsys):
    rc = cli_main(["info"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "cute_dsl" in payload
    assert payload["cute_dsl"] == has_cute_dsl()
    assert payload["cute_dsl_version"] == get_cute_dsl_version()
    assert payload["kernel_backend"] == resolve_kernel_backend()
    assert payload["kernel_backend_preference"] == get_kernel_backend()
    assert "xla" in payload["available_kernel_backends"]
    assert pallax.has_cute_dsl() == has_cute_dsl()


# ---------------------------------------------------------------------------
# SIFT kernels (parity vs XLA & Mosaic, jit, vmap, AD fallback, dispatch)
# ---------------------------------------------------------------------------


def test_cute_sift_blur_and_dog_parity_vmap_and_grad():
    rng = np.random.default_rng(11)
    # Odd non-128-multiple dimensions verify zero-padding bounds handling
    img = jnp.asarray(rng.standard_normal((137, 263)).astype(np.float32))
    w1d = jnp.asarray(np.exp(-0.5 * (np.arange(-5, 6) / 1.8) ** 2), dtype=jnp.float32)
    w1d = w1d / jnp.sum(w1d)
    weights_tuple = tuple(float(v) for v in np.asarray(w1d))

    with kernel_backend("xla"):
        ref_static = jax.jit(lambda x: mosaic_separable_blur_2d(x, 1.8))(img)
        ref_dyn = jax.jit(mosaic_separable_blur_2d_dynamic)(img, w1d)

    c_static = jax.jit(lambda x: cute_separable_blur_2d(x, 1.8))(img)
    c_dyn = jax.jit(cute_separable_blur_2d_dynamic)(img, w1d)
    c_1d = jax.jit(lambda x: cute_blur_1d_vertical(cute_blur_1d_horizontal(x, weights_tuple), weights_tuple))(img)
    c_1d_dyn = jax.jit(lambda x, w: cute_blur_1d_vertical_dynamic(cute_blur_1d_horizontal_dynamic(x, w), w))(img, w1d)

    np.testing.assert_allclose(np.asarray(c_static), np.asarray(ref_static), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_dyn), np.asarray(ref_dyn), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_1d), np.asarray(ref_dyn), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_1d_dyn), np.asarray(ref_dyn), atol=1e-5, rtol=1e-5)

    # Dispatch through mosaic_* entrypoint under kernel_backend("cute")
    with kernel_backend("cute"):
        d_dyn = jax.jit(mosaic_separable_blur_2d_dynamic)(img, w1d)
    np.testing.assert_allclose(np.asarray(d_dyn), np.asarray(ref_dyn), atol=1e-5, rtol=1e-5)

    # Batched vmap (in_axes=(0, None))
    imgs = jnp.stack([img, img * 0.6 - 0.2, img * -0.4 + 0.3], axis=0)
    c_vmap = jax.jit(jax.vmap(cute_separable_blur_2d_dynamic, in_axes=(0, None)))(imgs, w1d)
    with kernel_backend("xla"):
        ref_vmap = jax.jit(jax.vmap(mosaic_separable_blur_2d_dynamic, in_axes=(0, None)))(imgs, w1d)
    np.testing.assert_allclose(np.asarray(c_vmap), np.asarray(ref_vmap), atol=1e-5, rtol=1e-5)

    # AD fallback produces finite gradients
    g = jax.grad(lambda x: jnp.sum(cute_separable_blur_2d_dynamic(x, w1d) ** 2))(img)
    assert jnp.all(jnp.isfinite(g)) and float(jnp.linalg.norm(g)) > 0.0

    # DoG 3D extrema (single & vmap)
    dog = jnp.asarray(rng.standard_normal((5, 97, 151)).astype(np.float32))
    with kernel_backend("xla"):
        ref_dog = jax.jit(lambda d: mosaic_dog_extrema_3d(d, 0.02))(dog)
    c_dog = jax.jit(lambda d: cute_dog_extrema_3d(d, 0.02))(dog)
    np.testing.assert_array_equal(np.asarray(c_dog), np.asarray(ref_dog))

    dogs = jnp.stack([dog, -dog], axis=0)
    c_dog_v = jax.jit(jax.vmap(lambda d: cute_dog_extrema_3d(d, 0.02)))(dogs)
    with kernel_backend("xla"):
        ref_dog_v = jax.jit(jax.vmap(lambda d: mosaic_dog_extrema_3d(d, 0.02)))(dogs)
    np.testing.assert_array_equal(np.asarray(c_dog_v), np.asarray(ref_dog_v))


def test_cute_sift_orientation_and_descriptor_parity():
    rng = np.random.default_rng(17)
    K, P = 317, 81
    b0 = jnp.asarray(rng.integers(0, 36, size=(K, P), dtype=np.int32))
    w0 = jnp.asarray(rng.uniform(0.0, 1.0, size=(K, P)).astype(np.float32))
    w1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(K, P)).astype(np.float32))
    ok = jnp.asarray(rng.uniform(0.0, 1.0, size=(K,)) > 0.15)

    with kernel_backend("xla"):
        ref_o, ref_v = jax.jit(mosaic_sift_orientation_hist_peaks)(b0, w0, w1, ok)
    c_o, c_v = jax.jit(cute_sift_orientation_hist_peaks)(b0, w0, w1, ok)
    np.testing.assert_array_equal(np.asarray(c_v), np.asarray(ref_v))
    np.testing.assert_allclose(
        np.asarray(jnp.where(ref_v, c_o, 0.0)),
        np.asarray(jnp.where(ref_v, ref_o, 0.0)),
        atol=1e-4,
        rtol=1e-4,
    )

    bo0 = jnp.asarray(rng.integers(0, 8, size=(256, K), dtype=np.int32))
    m0 = jnp.asarray(rng.uniform(0.0, 1.0, size=(256, K)).astype(np.float32))
    m1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(256, K)).astype(np.float32))
    cp, cw = build_sift_descriptor_cell_tables()
    cp_j, cw_j = jnp.asarray(cp), jnp.asarray(cw)

    with kernel_backend("xla"):
        ref_d = jax.jit(mosaic_sift_descriptor_hist_128)(bo0, m0, m1, cp_j, cw_j)
    c_d = jax.jit(cute_sift_descriptor_hist_128)(bo0, m0, m1, cp_j, cw_j)
    np.testing.assert_allclose(np.asarray(c_d), np.asarray(ref_d), atol=1e-5, rtol=1e-5)

    with kernel_backend("cute"):
        d_d = jax.jit(mosaic_sift_descriptor_hist_128)(bo0, m0, m1, cp_j, cw_j)
    np.testing.assert_allclose(np.asarray(d_d), np.asarray(ref_d), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Geometry, matching, PnP, and RoMa local correlation kernels
# ---------------------------------------------------------------------------


def test_cute_geometry_msac_matching_and_corr_parity():
    rng = np.random.default_rng(29)
    H, N = 73, 305
    Fs = jnp.asarray(rng.standard_normal((H, 3, 3)).astype(np.float32)).at[0].set(0.0)
    x1 = jnp.asarray(rng.uniform(-1.0, 1.0, (N, 2)).astype(np.float32))
    x2 = jnp.asarray(rng.uniform(-1.0, 1.0, (N, 2)).astype(np.float32))
    mask = jnp.asarray(rng.uniform(0.0, 1.0, (N,)) > 0.1)

    # 1. Sampson MSAC (+ vmap + AD fallback)
    with kernel_backend("xla"):
        ref_s = jax.jit(lambda F, a, b, m: mosaic_sampson_msac_scores(F, a, b, m, 0.02))(Fs, x1, x2, mask)
    c_s = jax.jit(lambda F, a, b, m: cute_sampson_msac_scores(F, a, b, m, 0.02))(Fs, x1, x2, mask)
    np.testing.assert_allclose(np.asarray(c_s), np.asarray(ref_s), atol=1e-3, rtol=1e-4)

    Fs_b = jnp.stack([Fs, Fs * 1.5], axis=0)
    c_sv = jax.jit(jax.vmap(lambda F: cute_sampson_msac_scores(F, x1, x2, mask, 0.02)))(Fs_b)
    np.testing.assert_allclose(np.asarray(c_sv[0]), np.asarray(ref_s), atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(c_sv[1]), np.asarray(ref_s), atol=1e-3, rtol=1e-4)

    g_s = jax.grad(lambda a: jnp.sum(cute_sampson_msac_scores(Fs, a, x2, mask, 0.02)))(x1)
    assert jnp.all(jnp.isfinite(g_s))

    # 2. Homography MSAC (well-conditioned + singular hypothesis)
    Hs = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (H, 3, 3)) + jnp.asarray(
        rng.uniform(-0.15, 0.15, (H, 3, 3)).astype(np.float32)
    )
    Hs = Hs.at[5].set(0.0)
    with kernel_backend("xla"):
        ref_h = jax.jit(lambda A, a, b, m: mosaic_homography_msac_scores(A, a, b, m, 4.0))(Hs, x1, x2, mask)
    c_h = jax.jit(lambda A, a, b, m: cute_homography_msac_scores(A, a, b, m, 4.0))(Hs, x1, x2, mask)
    np.testing.assert_allclose(np.asarray(c_h), np.asarray(ref_h), atol=1e-2, rtol=1e-4)

    # 3. Descriptor Top-2 matching (FP32 + FP16 TC + vmap)
    B1, B2, D = 256, 384, 128
    d1 = jnp.asarray(rng.standard_normal((B1, D)).astype(np.float32))
    d1 = d1 / (jnp.linalg.norm(d1, axis=-1, keepdims=True) + 1e-6)
    d2 = jnp.asarray(rng.standard_normal((B2, D)).astype(np.float32))
    d2 = d2 / (jnp.linalg.norm(d2, axis=-1, keepdims=True) + 1e-6)
    v1 = jnp.asarray(rng.uniform(0.0, 1.0, (B1,)) > 0.1)
    v2 = jnp.asarray(rng.uniform(0.0, 1.0, (B2,)) > 0.1)

    with kernel_backend("xla"):
        r_nn12, r_t1, r_t2, r_nn21 = jax.jit(
            lambda a, b, va, vb: mosaic_match_descriptors_top2(a, b, va, vb, True, False)
        )(d1, d2, v1, v2)
    c_nn12, c_t1, c_t2, c_nn21 = jax.jit(
        lambda a, b, va, vb: cute_match_descriptors_top2(a, b, va, vb, True, False)
    )(d1, d2, v1, v2)
    assert int(jnp.sum(v1 & (c_nn12 != r_nn12))) == 0
    assert int(jnp.sum(v2 & (c_nn21 != r_nn21))) == 0
    np.testing.assert_allclose(np.asarray(c_t1), np.asarray(r_t1), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c_t2), np.asarray(r_t2), atol=1e-5, rtol=1e-5)

    # FP16 Tensor Core matching
    c_h12, c_ht1, c_ht2, c_h21 = jax.jit(
        lambda a, b, va, vb: cute_match_descriptors_top2(a, b, va, vb, True, True)
    )(d1.astype(jnp.float16), d2.astype(jnp.float16), v1, v2)
    assert c_h12.shape == (B1,) and c_h21.shape == (B2,)
    np.testing.assert_allclose(np.asarray(c_ht1), np.asarray(r_t1), atol=5e-3, rtol=5e-3)

    # 4. PnP MSAC
    Rs = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (H, 3, 3))
    ts = jnp.asarray(rng.uniform(-0.4, 0.4, (H, 3)).astype(np.float32)).at[:, 2].set(5.0)
    valids = jnp.asarray(rng.uniform(0.0, 1.0, (H,)) > 0.1)
    pts3d = jnp.asarray(rng.uniform(-1.5, 1.5, (N, 3)).astype(np.float32))
    pts2d = jnp.asarray(rng.uniform(100.0, 700.0, (N, 2)).astype(np.float32))
    cam = jnp.array([800.0, 800.0, 400.0, 300.0, -0.05, 0.01, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)

    with kernel_backend("xla"):
        ref_p = jax.jit(lambda R, t, v, p3, p2, m, c: mosaic_pnp_msac_scores(R, t, v, p3, p2, m, c, 16.0))(
            Rs, ts, valids, pts3d, pts2d, mask, cam
        )
    c_p = jax.jit(lambda R, t, v, p3, p2, m, c: cute_pnp_msac_scores(R, t, v, p3, p2, m, c, 16.0))(
        Rs, ts, valids, pts3d, pts2d, mask, cam
    )
    np.testing.assert_allclose(np.asarray(c_p), np.asarray(ref_p), atol=1e-2, rtol=1e-4)

    # 5. RoMa local correlation (NHWC, NCHW, AD fallback)
    f0 = jnp.asarray(rng.standard_normal((2, 32, 48, 64)).astype(np.float32))
    f1 = jnp.asarray(rng.standard_normal((2, 32, 48, 64)).astype(np.float32))
    warp = jnp.asarray(rng.uniform(-1.1, 1.1, (2, 32, 48, 2)).astype(np.float32))
    with kernel_backend("xla"):
        ref_corr = jax.jit(lambda a, b, w: mosaic_local_correlation_nhwc(a, b, w, 2, use_mosaic_kernel=False))(
            f0, f1, warp
        )
    c_corr = jax.jit(lambda a, b, w: cute_local_correlation_nhwc(a, b, w, 2, use_mosaic_kernel=True))(f0, f1, warp)
    np.testing.assert_allclose(np.asarray(c_corr), np.asarray(ref_corr), atol=1e-4, rtol=1e-4)
    c_corr_nchw = jax.jit(
        lambda a, b, w: cute_local_correlation_nhwc(a, b, w, 2, nhwc=False, use_mosaic_kernel=True)
    )(f0, f1, warp)
    np.testing.assert_allclose(
        np.asarray(c_corr_nchw), np.asarray(jnp.transpose(ref_corr, (0, 3, 1, 2))), atol=1e-4, rtol=1e-4
    )
    g_c = jax.grad(lambda a: jnp.sum(cute_local_correlation_nhwc(a, f1, warp, 1, use_mosaic_kernel=True)))(f0)
    assert jnp.all(jnp.isfinite(g_c))


# ---------------------------------------------------------------------------
# PatchMatch MVS kernels
# ---------------------------------------------------------------------------


def test_cute_mvs_precompute_propagate_and_eval_cost_pair():
    rng = np.random.default_rng(43)
    H, W = 71, 114
    W_half = (W + W % 2) // 2
    ref_g = jnp.asarray(rng.uniform(-0.5, 0.5, (H, W)).astype(np.float32))

    with kernel_backend("xla"):
        r_wn, r_wrh, r_ok = jax.jit(lambda g: mosaic_mvs_precompute_ref_bilateral(g, 2, 2, 3.0, 0.2))(ref_g)
    c_wn, c_wrh, c_ok = jax.jit(lambda g: cute_mvs_precompute_ref_bilateral(g, 2, 2, 3.0, 0.2))(ref_g)
    np.testing.assert_array_equal(np.asarray(c_ok), np.asarray(r_ok))
    np.testing.assert_allclose(np.asarray(c_wn, np.float32), np.asarray(r_wn, np.float32), atol=5e-3, rtol=5e-3)
    np.testing.assert_allclose(np.asarray(c_wrh, np.float32), np.asarray(r_wrh, np.float32), atol=5e-3, rtol=5e-3)

    d_rb = jnp.asarray(rng.uniform(1.0, 10.0, (2, H, W_half)).astype(np.float32))
    n_raw = rng.standard_normal((2, H, W_half, 3)).astype(np.float32)
    n_raw[..., 2] = -np.abs(n_raw[..., 2]) - 0.3
    n_rb = jnp.asarray(n_raw / np.linalg.norm(n_raw, axis=-1, keepdims=True))
    ys = np.arange(H, dtype=np.float32)[:, None]
    cols = np.arange(W_half, dtype=np.float32)[None, :]
    rays_list = []
    for c in (0, 1):
        xs = 2 * cols + ((ys.astype(np.int32) + c) % 2)
        rx = (xs - W * 0.5) / float(W)
        ry = np.broadcast_to((ys - H * 0.5) / float(W), rx.shape)
        rays_list.append(np.stack([rx, ry, np.ones_like(rx)], axis=-1))
    rays_rb = jnp.asarray(np.stack(rays_list, axis=0), dtype=jnp.float32)

    with kernel_backend("xla"):
        r_pd, r_pn = jax.jit(lambda d, n, r: mosaic_mvs_propagate_planes_8nb(d, n, r, 1, 0.5, 20.0))(
            d_rb, n_rb, rays_rb
        )
    c_pd, c_pn = jax.jit(lambda d, n, r: cute_mvs_propagate_planes_8nb(d, n, r, 1, 0.5, 20.0))(
        d_rb, n_rb, rays_rb
    )
    np.testing.assert_allclose(np.asarray(c_pd), np.asarray(r_pd), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.asarray(c_pn), np.asarray(r_pn))

    # eval_cost_pair (photo + geom, quads + non-quads + src_valid + src_hws + vmap)
    S = 5
    src_g = jnp.asarray(rng.uniform(-0.5, 0.5, (S, H, W)).astype(np.float16))
    src_q = pack_mvs_src_quads(src_g)
    src_d = jnp.asarray(rng.uniform(1.0, 10.0, (S, H, W)).astype(np.float32))
    ref_K = jnp.array([[float(W), 0.0, W * 0.5], [0.0, float(W), H * 0.5], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    src_Ks = jnp.broadcast_to(ref_K, (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (S, 3, 3))
    t_rels = jnp.asarray(rng.uniform(-0.2, 0.2, (S, 3)).astype(np.float32))
    xs_i = jnp.asarray(2 * cols.astype(np.int32) + (ys.astype(np.int32) % 2), dtype=jnp.int32)
    src_valid = jnp.array([True, True, False, True, True], dtype=bool)
    src_hws = jnp.tile(jnp.array([[float(H), float(W)]], dtype=jnp.float32), (S, 1))

    res_photo = cute_mvs_eval_cost_pair(
        d_rb[0], n_rb[0], d_rb[1], n_rb[1], rays_rb[0], xs_i, r_wn[0], r_wrh[0], r_ok[0], ref_K,
        src_g, src_Ks, R_rels, t_rels, None,
        radius=2, step=2, top_k_views=3, geom_weight=0.0, geom_max_cost=3.0,
        src_valid=src_valid, src_quads=src_q,
    )
    if not has_cute_dsl():
        assert res_photo is None
    else:
        assert res_photo is not None
        if has_mosaic_gpu():
            with kernel_backend("mosaic"):
                m_p0, m_p1 = jax.jit(
                    lambda d0, n0, d1, n1: mosaic_mvs_eval_cost_pair(
                        d0, n0, d1, n1, rays_rb[0], xs_i, r_wn[0], r_wrh[0], r_ok[0], ref_K,
                        src_g, src_Ks, R_rels, t_rels, None,
                        radius=2, step=2, top_k_views=3, geom_weight=0.0, geom_max_cost=3.0,
                        src_valid=src_valid, src_quads=src_q,
                    )
                )(d_rb[0], n_rb[0], d_rb[1], n_rb[1])
                m_g0, m_g1 = jax.jit(
                    lambda d0, n0, d1, n1: mosaic_mvs_eval_cost_pair(
                        d0, n0, d1, n1, rays_rb[0], xs_i, r_wn[0], r_wrh[0], r_ok[0], ref_K,
                        src_g, src_Ks, R_rels, t_rels, src_d,
                        radius=2, step=2, top_k_views=3, geom_weight=0.25, geom_max_cost=3.0,
                        src_hws=src_hws, src_valid=src_valid,
                    )
                )(d_rb[0], n_rb[0], d_rb[1], n_rb[1])
            c_g0, c_g1 = jax.jit(
                lambda d0, n0, d1, n1: cute_mvs_eval_cost_pair(
                    d0, n0, d1, n1, rays_rb[0], xs_i, r_wn[0], r_wrh[0], r_ok[0], ref_K,
                    src_g, src_Ks, R_rels, t_rels, src_d,
                    radius=2, step=2, top_k_views=3, geom_weight=0.25, geom_max_cost=3.0,
                    src_hws=src_hws, src_valid=src_valid,
                )
            )(d_rb[0], n_rb[0], d_rb[1], n_rb[1])
            np.testing.assert_allclose(np.asarray(res_photo[0]), np.asarray(m_p0), atol=2e-3, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(res_photo[1]), np.asarray(m_p1), atol=2e-3, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(c_g0), np.asarray(m_g0), atol=2e-3, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(c_g1), np.asarray(m_g1), atol=2e-3, rtol=1e-4)


def _check_mvs_coop_dual_case(r: int, H: int, W: int, S: int, top_k: int, use_geom: bool, *, on_gpu: bool) -> None:
    rng = np.random.default_rng(100 + r * 10 + int(use_geom))
    W_half = (W + (W % 2)) // 2
    ref_gray = jnp.asarray(rng.uniform(0.05, 0.95, (H, W)).astype(np.float32))

    with kernel_backend("xla"):
        x_wn, x_wrh, x_ok = mosaic_mvs_precompute_ref_bilateral(ref_gray, r, 1, -1.0, 0.2)
        # Explicit sigma_spatial = float(r) must match sigma_spatial = -1.0 identically
        x_wn_exp, x_wrh_exp, x_ok_exp = mosaic_mvs_precompute_ref_bilateral(ref_gray, r, 1, float(r), 0.2)
    np.testing.assert_array_equal(np.asarray(x_wn), np.asarray(x_wn_exp))
    np.testing.assert_array_equal(np.asarray(x_wrh), np.asarray(x_wrh_exp))
    np.testing.assert_array_equal(np.asarray(x_ok), np.asarray(x_ok_exp))

    c_wn, c_wrh, c_ok = jax.jit(
        lambda g: cute_mvs_precompute_ref_bilateral(g, r, 1, -1.0, 0.2)
    )(ref_gray)
    np.testing.assert_allclose(np.asarray(c_wn), np.asarray(x_wn), atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(c_wrh), np.asarray(x_wrh), atol=2e-3, rtol=1e-3)
    np.testing.assert_array_equal(np.asarray(c_ok), np.asarray(x_ok))

    if has_mosaic_gpu():
        with kernel_backend("mosaic"):
            m_wn, m_wrh, m_ok = jax.jit(
                lambda g: mosaic_mvs_precompute_ref_bilateral(g, r, 1, -1.0, 0.2)
            )(ref_gray)
        np.testing.assert_allclose(np.asarray(m_wn), np.asarray(x_wn), atol=2e-3, rtol=1e-3)
        np.testing.assert_allclose(np.asarray(m_wrh), np.asarray(x_wrh), atol=2e-3, rtol=1e-3)
        np.testing.assert_array_equal(np.asarray(m_ok), np.asarray(x_ok))
        if has_cute_dsl():
            np.testing.assert_array_equal(np.asarray(m_wn), np.asarray(c_wn))
            np.testing.assert_array_equal(np.asarray(m_wrh), np.asarray(c_wrh))

    if not on_gpu:
        return

    d0 = jnp.asarray(rng.uniform(3.0, 8.0, (H, W_half)).astype(np.float32))
    d1 = jnp.asarray(rng.uniform(3.0, 8.0, (H, W_half)).astype(np.float32))
    n0 = jnp.broadcast_to(jnp.array([0.05, -0.05, -0.9975], jnp.float32), (H, W_half, 3))
    n1 = jnp.broadcast_to(jnp.array([-0.08, 0.04, -0.996], jnp.float32), (H, W_half, 3))
    ys = jnp.arange(H, dtype=jnp.float32)[:, None]
    xs_i = 2 * jnp.arange(W_half, dtype=jnp.int32)[None, :] + (jnp.arange(H, dtype=jnp.int32)[:, None] & 1)
    ref_K = jnp.array([[300.0, 0.0, W * 0.5], [0.0, 300.0, H * 0.5], [0.0, 0.0, 1.0]], jnp.float32)
    rays = jnp.stack(
        [
            (xs_i.astype(jnp.float32) - ref_K[0, 2]) / ref_K[0, 0],
            jnp.broadcast_to((ys - ref_K[1, 2]) / ref_K[1, 1], (H, W_half)),
            jnp.ones((H, W_half), jnp.float32),
        ],
        axis=-1,
    )
    src_g = jnp.asarray(rng.uniform(0.05, 0.95, (S, H, W)).astype(np.float16))
    src_q = pack_mvs_src_quads(src_g)
    src_Ks = jnp.broadcast_to(ref_K[None], (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32)[None], (S, 3, 3))
    t_rels = jnp.stack([jnp.linspace(-0.2, 0.2, S), jnp.zeros(S), jnp.zeros(S)], axis=-1).astype(jnp.float32)
    src_d = jnp.full((S, H, W), 5.0, jnp.float32) if use_geom else None

    m_res = None
    if has_mosaic_gpu():
        with kernel_backend("mosaic"):
            m_res = jax.jit(
                lambda a, b, c, d: mosaic_mvs_eval_cost_pair(
                    a, b, c, d, rays, xs_i, x_wn[0], x_wrh[0], x_ok[0], ref_K,
                    src_g, src_Ks, R_rels, t_rels, src_d,
                    radius=r, step=1, top_k_views=top_k, geom_weight=0.3, geom_max_cost=3.0, src_quads=src_q,
                )
            )(d0, n0, d1, n1)
        assert m_res is not None
        # Quad 4-way MLP path must match non-quad Mosaic path bit-closely
        with kernel_backend("mosaic"):
            m_nq = jax.jit(
                lambda a, b, c, d: mosaic_mvs_eval_cost_pair(
                    a, b, c, d, rays, xs_i, x_wn[0], x_wrh[0], x_ok[0], ref_K,
                    src_g, src_Ks, R_rels, t_rels, src_d,
                    radius=r, step=1, top_k_views=top_k, geom_weight=0.3, geom_max_cost=3.0, src_quads=None,
                )
            )(d0, n0, d1, n1)
        assert m_nq is not None
        np.testing.assert_allclose(np.asarray(m_res[0]), np.asarray(m_nq[0]), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.asarray(m_res[1]), np.asarray(m_nq[1]), atol=1e-4, rtol=1e-4)

    if has_cute_dsl():
        c_res = jax.jit(
            lambda a, b, c, d: cute_mvs_eval_cost_pair(
                a, b, c, d, rays, xs_i, x_wn[0], x_wrh[0], x_ok[0], ref_K,
                src_g, src_Ks, R_rels, t_rels, src_d,
                radius=r, step=1, top_k_views=top_k, geom_weight=0.3, geom_max_cost=3.0, src_quads=src_q,
            )
        )(d0, n0, d1, n1)
        assert c_res is not None
        if m_res is not None:
            np.testing.assert_allclose(np.asarray(c_res[0]), np.asarray(m_res[0]), atol=2e-4, rtol=1e-4)
            np.testing.assert_allclose(np.asarray(c_res[1]), np.asarray(m_res[1]), atol=2e-4, rtol=1e-4)


def test_mvs_colmap_radius5_radius6_coop_dual_parity():
    """Verify native r=5 (11x11, COLMAP default) & r=6 (13x13) coop_dual MVS kernels and sigma_spatial<=0."""
    on_gpu = has_mosaic_gpu() or has_cute_dsl()
    cases = (
        # On GPU, exercise >=8x8 CTA grids (2D planar-snake swizzling), border tiles, S=20, and k>4 SMEM Top-K
        [(5, 131, 260, 20, 4, False), (5, 131, 260, 20, 4, True), (5, 53, 122, 10, 6, False), (6, 53, 122, 8, 4, False)]
        if on_gpu
        else [(5, 21, 34, 4, 4, False), (6, 21, 34, 4, 4, True)]
    )
    for r, H, W, S, top_k, use_geom in cases:
        _check_mvs_coop_dual_case(r, H, W, S, top_k, use_geom, on_gpu=on_gpu)



# ---------------------------------------------------------------------------
# CASPAR BA camera-tiled kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compute_intr_cache", [False, True])
@pytest.mark.parametrize("soa_layout", [False, True])
def test_cute_caspar_ba_kernels_parity(compute_intr_cache, soa_layout):
    rng = np.random.default_rng(71)
    T = 16
    M = T * 128
    N_img, N_cam = 8, 2
    Rs = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (N_img, 3, 3))
    ts = jnp.asarray(rng.uniform(-0.5, 0.5, (N_img, 3)).astype(np.float32)).at[:, 2].set(5.0)
    cam_bc = jnp.tile(
        jnp.array([800.0, 800.0, 400.0, 300.0, -0.05, 0.01, 0.001, -0.001, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        (N_cam, 1),
    )
    X_m = jnp.asarray(rng.uniform(-2.0, 2.0, (M, 3)).astype(np.float32))
    r_m = jnp.asarray(rng.uniform(-1.0, 1.0, (M, 2)).astype(np.float32))
    w_m = jnp.asarray(rng.uniform(0.1, 1.0, (M,)).astype(np.float32))
    tile_img = jnp.asarray(rng.integers(0, N_img, size=(T,), dtype=np.int32))
    tile_cam = jnp.asarray(rng.integers(0, N_cam, size=(T,), dtype=np.int32))

    with kernel_backend("xla"):
        r_lin = jax.jit(
            lambda: mosaic_caspar_tiled_bc_linearize(
                Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam, compute_intr_cache=compute_intr_cache
            )
        )()
    c_lin = jax.jit(
        lambda: cute_caspar_tiled_bc_linearize(
            Rs, ts, cam_bc, X_m, r_m, w_m, tile_img, tile_cam, compute_intr_cache=compute_intr_cache
        )
    )()
    for a, b in zip(c_lin, r_lin):
        if b is None:
            assert a is None
        else:
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-2, rtol=1e-4)

    jxc, _vs, _gpt, _tud, _tgp, bc_ic, _tuid, _tgi = r_lin
    V_inv_m = jnp.asarray(rng.uniform(0.01, 0.5, (M, 6)).astype(np.float32))
    with kernel_backend("xla"):
        r_pre = jax.jit(mosaic_caspar_tiled_schur_precond)(Rs, jxc, w_m, V_inv_m, tile_img)
    c_pre = jax.jit(cute_caspar_tiled_schur_precond)(Rs, jxc, w_m, V_inv_m, tile_img)
    np.testing.assert_allclose(np.asarray(c_pre), np.asarray(r_pre), atol=1e-2, rtol=1e-4)

    x_pose = jnp.asarray(rng.standard_normal((N_img, 6)).astype(np.float32))
    du_cam = jnp.asarray(rng.standard_normal((N_cam, 12)).astype(np.float32))
    u_ext = jnp.asarray(rng.standard_normal((2, M)).astype(np.float32))
    fwd_kwargs = (
        {"cam_bc": cam_bc, "du_cam_12": du_cam, "bc_ic": bc_ic, "tile_cam": tile_cam, "soa_vp": soa_layout}
        if compute_intr_cache
        else {"u_intr_ext": u_ext, "soa_vp": soa_layout}
    )
    with kernel_backend("xla"):
        r_wu, r_vp = jax.jit(
            lambda: mosaic_caspar_tiled_schur_fwd(Rs, x_pose, jxc, w_m, tile_img, **fwd_kwargs)
        )()
    c_wu, c_vp = jax.jit(
        lambda: cute_caspar_tiled_schur_fwd(Rs, x_pose, jxc, w_m, tile_img, **fwd_kwargs)
    )()
    np.testing.assert_allclose(np.asarray(c_wu), np.asarray(r_wu), atol=1e-3, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(c_vp), np.asarray(r_vp), atol=1e-2, rtol=1e-4)

    q_pt = jnp.asarray(
        rng.standard_normal((3, M) if soa_layout else (M, 3)).astype(np.float32)
    )
    bwd_kwargs = (
        {"cam_bc": cam_bc, "bc_ic": bc_ic, "tile_cam": tile_cam, "soa_q": soa_layout}
        if compute_intr_cache
        else {"return_diff": True, "soa_q": soa_layout}
    )
    with kernel_backend("xla"):
        r_bwd = jax.jit(
            lambda: mosaic_caspar_tiled_schur_bwd(Rs, jxc, w_m, r_wu, q_pt, tile_img, **bwd_kwargs)
        )()
    c_bwd = jax.jit(
        lambda: cute_caspar_tiled_schur_bwd(Rs, jxc, w_m, r_wu, q_pt, tile_img, **bwd_kwargs)
    )()
    for a, b in zip(c_bwd, r_bwd):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-2, rtol=1e-4)


def test_cute_backend_fallback_when_unavailable(monkeypatch):
    import pallax.kernels.cute.runtime as cute_rt
    import pallax.kernels.cute.sift as cute_sift
    import pallax.kernels.cute.mvs as cute_mvs

    monkeypatch.setattr(cute_rt, "has_cute_dsl", lambda: False)
    monkeypatch.setattr(cute_sift, "has_cute_dsl", lambda: False)
    monkeypatch.setattr(cute_mvs, "has_cute_dsl", lambda: False)

    with kernel_backend("cute"):
        assert resolve_kernel_backend() == "xla"
        assert not use_cute_backend()

    img = jnp.ones((32, 32), dtype=jnp.float32)
    out = cute_separable_blur_2d(img, 1.2)
    np.testing.assert_allclose(np.asarray(out), np.ones((32, 32), dtype=np.float32), atol=1e-5)

    # eval_cost_pair returns None when CuTe DSL is unavailable
    z2 = jnp.zeros((16, 16), dtype=jnp.float32)
    z3 = jnp.zeros((16, 16, 3), dtype=jnp.float32)
    z_h = jnp.zeros((5, 5, 16, 16), dtype=jnp.float16)
    res = cute_mvs_eval_cost_pair(
        z2, z3, z2, z3, z3, jnp.zeros((16, 16), dtype=jnp.int32),
        z_h, z_h, jnp.ones((16, 16), dtype=bool), jnp.eye(3, dtype=jnp.float32),
        jnp.zeros((2, 32, 32), dtype=jnp.float16), jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3)),
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (2, 3, 3)), jnp.zeros((2, 3), dtype=jnp.float32), None,
        radius=2, step=2, top_k_views=2, geom_weight=0.0, geom_max_cost=3.0,
    )
    assert res is None

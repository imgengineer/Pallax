"""Phase 7C tests: Pallas Mosaic GPU kernels, sm_75 legality checks, and paired MVS NCC."""

from __future__ import annotations

import contextlib
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

import pallax.kernels.mosaic as mk
from pallax.config import SiftConfig
from pallax.features import extract_sift_from_gray
from pallax.kernels.mosaic import (
    build_sift_descriptor_cell_tables,
    mosaic_local_correlation_nhwc,
    mosaic_mvs_precompute_ref_bilateral,
    mosaic_mvs_propagate_planes_8nb,
    mosaic_sift_descriptor_hist_128,
    mosaic_sift_orientation_hist_peaks,
)
from pallax.dense.mvs import (
    _compute_ray_grid,
    _evaluate_hypothesis_cost_half,
    _evaluate_hypothesis_cost_pair_half,
    _patchmatch_solve_view_gpu,
    _sample_random_normals,
)
from pallax.nn.romav2 import bhwc_grid_sample_zero_jax


# ---------------------------------------------------------------------------
# Static sm_75 Mosaic GPU legality verifier
# ---------------------------------------------------------------------------


def _get_lane_wg_rules():
    from jax._src.pallas.mosaic_gpu import core as gpu_core
    from jax._src.pallas.mosaic_gpu import lowering as mgpu_lowering
    from jax.experimental.mosaic import gpu as mgpu

    return mgpu_lowering.mosaic_lowering_rules[
        (mgpu.LoweringSemantics.Lane, gpu_core.PrimitiveSemantics.Warpgroup)
    ]


def _check_kernel_jaxpr_sm75_legal(jaxpr, allowed_rules, found_mpmd: list[int], errors: list[str], in_kernel: bool = False):
    for eqn in jaxpr.eqns:
        pname = eqn.primitive.name
        if pname == "mpmd_map":
            found_mpmd.append(1)
            for sub in eqn.params.get("jaxprs", ()):
                _check_kernel_jaxpr_sm75_legal(sub, allowed_rules, found_mpmd, errors, in_kernel=True)
            continue
        if in_kernel:
            if pname == "run_scoped":
                _check_kernel_jaxpr_sm75_legal(
                    eqn.params["jaxpr"], allowed_rules, found_mpmd, errors, in_kernel=True
                )
                continue
            if eqn.primitive not in allowed_rules:
                errors.append(f"Unsupported Mosaic GPU primitive: {pname}")
            if pname in ("max", "min"):
                for invar in eqn.invars:
                    aval = getattr(invar, "aval", None)
                    if aval is not None and jnp.issubdtype(aval.dtype, jnp.floating):
                        errors.append(f"sm_80+-only float {pname} PTX detected on {aval}")
            if pname in ("get", "swap"):
                tree = eqn.params.get("tree")
                if tree is not None:
                    # get invars = (ref, *indexer_leaves); swap invars = (ref, value, *indexer_leaves)
                    idx_start = 2 if pname == "swap" else 1
                    for invar in eqn.invars[idx_start:]:
                        aval = getattr(invar, "aval", None)
                        if aval is not None and aval.ndim > 0:
                            errors.append(f"Dynamic vector gather/indexer in {pname}: {aval}")
                if pname == "get":
                    out_aval = eqn.outvars[0].aval
                    if out_aval.shape and (math.prod(out_aval.shape) % 128 != 0):
                        errors.append(f"Non-multiple-of-128 vector load shape: {out_aval.shape}")
                elif pname == "swap":
                    val_aval = eqn.invars[1].aval
                    if val_aval.shape and (math.prod(val_aval.shape) % 128 != 0):
                        errors.append(f"Non-multiple-of-128 vector store shape: {val_aval.shape}")
            # Recurse into control-flow sub-jaxprs (scan / while / cond / jit)
            for k in ("jaxpr", "cond_jaxpr", "body_jaxpr", "call_jaxpr"):
                sub = eqn.params.get(k)
                if sub is not None:
                    inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
                    _check_kernel_jaxpr_sm75_legal(inner, allowed_rules, found_mpmd, errors, in_kernel=True)
            for b in eqn.params.get("branches", ()):
                inner = b.jaxpr if hasattr(b, "jaxpr") else b
                _check_kernel_jaxpr_sm75_legal(inner, allowed_rules, found_mpmd, errors, in_kernel=True)
            call = eqn.params.get("call")
            if call is not None and hasattr(call, "jaxpr"):
                _check_kernel_jaxpr_sm75_legal(call.jaxpr, allowed_rules, found_mpmd, errors, in_kernel=True)
        else:
            for k in ("jaxpr", "cond_jaxpr", "body_jaxpr", "call_jaxpr"):
                sub = eqn.params.get(k)
                if sub is not None:
                    inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
                    _check_kernel_jaxpr_sm75_legal(inner, allowed_rules, found_mpmd, errors, in_kernel=False)
            call = eqn.params.get("call")
            if call is not None and hasattr(call, "jaxpr"):
                _check_kernel_jaxpr_sm75_legal(call.jaxpr, allowed_rules, found_mpmd, errors, in_kernel=False)


def _assert_mosaic_kernel_sm75_legal(fn, *args):
    allowed = _get_lane_wg_rules()
    closed = jax.make_jaxpr(fn)(*args)
    found_mpmd: list[int] = []
    errors: list[str] = []
    _check_kernel_jaxpr_sm75_legal(closed.jaxpr, allowed, found_mpmd, errors, in_kernel=False)
    assert found_mpmd, "Expected at least one Mosaic GPU mpmd_map kernel in traced jaxpr"
    assert not errors, "sm_75 Mosaic GPU legality violations:\n  " + "\n  ".join(errors)


def test_sm75_verifier_rejects_illegal_ops():
    def bad_max_kern(x_g, o_g):
        sl = pl.ds(0, 128)
        o_g[sl] = jnp.maximum(x_g[sl], jnp.float32(0.0))

    def bad_floor_kern(x_g, o_g):
        sl = pl.ds(0, 128)
        o_g[sl] = jnp.floor(x_g[sl])

    x = jnp.zeros((128,), dtype=jnp.float32)
    f_max = plgpu.kernel(bad_max_kern, out_type=jax.ShapeDtypeStruct((128,), jnp.float32), grid=(1,), grid_names=("x",))
    f_flr = plgpu.kernel(bad_floor_kern, out_type=jax.ShapeDtypeStruct((128,), jnp.float32), grid=(1,), grid_names=("x",))

    with pytest.raises(AssertionError, match="max"):
        _assert_mosaic_kernel_sm75_legal(f_max, x)
    with pytest.raises(AssertionError, match="floor"):
        _assert_mosaic_kernel_sm75_legal(f_flr, x)


def test_all_phase7c_kernels_pass_sm75_legality(monkeypatch):
    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)

    # 1. local_correlation (both single-tile C=64 and multi-tile C=160; opt-in Mosaic kernel)
    f0 = jnp.zeros((1, 4, 5, 64), dtype=jnp.float32)
    f1 = jnp.zeros((1, 4, 5, 64), dtype=jnp.float32)
    w = jnp.zeros((1, 4, 5, 2), dtype=jnp.float32)
    _assert_mosaic_kernel_sm75_legal(
        lambda a, b, wp: mosaic_local_correlation_nhwc(a, b, wp, 1, nhwc=True, use_mosaic_kernel=True),
        f0, f1, w,
    )
    f0_m = jnp.zeros((1, 4, 5, 160), dtype=jnp.float32)
    f1_m = jnp.zeros((1, 4, 5, 160), dtype=jnp.float32)
    _assert_mosaic_kernel_sm75_legal(
        lambda a, b, wp: mosaic_local_correlation_nhwc(a, b, wp, 3, nhwc=False, use_mosaic_kernel=True),
        f0_m, f1_m, w,
    )

    # 2. SIFT orientation histogram + top-2 peaks
    b0 = jnp.zeros((8, 225), dtype=jnp.int32)
    w0 = jnp.zeros((8, 225), dtype=jnp.float32)
    w1 = jnp.zeros((8, 225), dtype=jnp.float32)
    ok = jnp.ones((8,), dtype=bool)
    _assert_mosaic_kernel_sm75_legal(mosaic_sift_orientation_hist_peaks, b0, w0, w1, ok)

    # 3. SIFT 128-D descriptor histogram
    cell_pidx_np, cell_wsp_np = build_sift_descriptor_cell_tables()
    bo0 = jnp.zeros((256, 150), dtype=jnp.int32)
    m0 = jnp.zeros((256, 150), dtype=jnp.float32)
    m1 = jnp.zeros((256, 150), dtype=jnp.float32)
    _assert_mosaic_kernel_sm75_legal(
        mosaic_sift_descriptor_hist_128,
        bo0, m0, m1,
        jnp.asarray(cell_pidx_np), jnp.asarray(cell_wsp_np),
    )

    # 4. MVS bilateral ref pre-whitening
    ref_g = jnp.zeros((16, 35), dtype=jnp.float32)
    _assert_mosaic_kernel_sm75_legal(
        lambda r: mosaic_mvs_precompute_ref_bilateral(r, 2, 1, 2.0, 0.2), ref_g
    )

    # 5. MVS 8-neighbor Red-Black plane propagation
    d_rb = jnp.full((2, 16, 18), 3.0, dtype=jnp.float32)
    n_rb = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32), (2, 16, 18, 3))
    rays_rb = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), (2, 16, 18, 3))
    _assert_mosaic_kernel_sm75_legal(
        lambda d, n, r: mosaic_mvs_propagate_planes_8nb(d, n, r, 0, 0.5, 20.0),
        d_rb, n_rb, rays_rb,
    )


def _mosaic_exec_ctx():
    if jax.devices()[0].platform == "gpu":
        return contextlib.nullcontext()
    return plgpu.force_gpu_interpret_mode()


# ---------------------------------------------------------------------------
# Actual plgpu.kernel execution tests (interpret on CPU, native PTX on GPU)
# ---------------------------------------------------------------------------


def _naive_local_correlation(f0_bhwc, f1_bhwc, warp_bhw2, local_radius: int, nhwc: bool):
    _B, H, W, C = f0_bhwc.shape
    r = int(local_radius)
    ys = jnp.linspace(-2.0 * r / H, 2.0 * r / H, 2 * r + 1, dtype=jnp.float32)
    xs = jnp.linspace(-2.0 * r / W, 2.0 * r / W, 2 * r + 1, dtype=jnp.float32)
    gy, gx = jnp.meshgrid(ys, xs, indexing="ij")
    offsets = jnp.stack([gx, gy], axis=-1).reshape(-1, 2)
    f0_s = f0_bhwc * jnp.float32(1.0 / math.sqrt(float(C)))
    outs = []
    for i in range(offsets.shape[0]):
        s = bhwc_grid_sample_zero_jax(f1_bhwc, warp_bhw2 + offsets[i][None, None, None, :])
        outs.append(jnp.sum(f0_s * s, axis=-1))
    arr = jnp.stack(outs, axis=-1 if nhwc else 1)
    return arr


@pytest.mark.parametrize("C,r,nhwc", [(64, 1, True), (128, 1, False), (160, 3, True)])
def test_mosaic_local_correlation_interpret_parity(monkeypatch, C: int, r: int, nhwc: bool):
    rng = np.random.default_rng(100 + C + r)
    B, H, W = 1, 5, 6
    f0 = jnp.asarray(rng.standard_normal((B, H, W, C)).astype(np.float32))
    f1 = jnp.asarray(rng.standard_normal((B, H, W, C)).astype(np.float32))
    warp_np = rng.uniform(-1.3, 1.3, size=(B, H, W, 2)).astype(np.float32)
    # Include extreme out-of-bounds values to test overflow/NaN clamping
    warp_np[0, 0, 0] = [-2.5, 2.5]
    warp_np[0, 0, 1] = [1e6, -1e6]
    warp = jnp.asarray(warp_np)

    ref = np.asarray(_naive_local_correlation(f0, f1, warp, r, nhwc=nhwc))

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: False)
    out_xla = np.asarray(mosaic_local_correlation_nhwc(f0, f1, warp, r, nhwc=nhwc, use_mosaic_kernel=False))
    np.testing.assert_allclose(out_xla, ref, atol=1e-5, rtol=1e-5)

    # Auto (default None) routes tiny (1, 5, 6) tensors to factorized XLA even when Mosaic GPU is available
    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    out_default_gpu = np.asarray(mosaic_local_correlation_nhwc(f0, f1, warp, r, nhwc=nhwc))
    np.testing.assert_allclose(out_default_gpu, ref, atol=1e-5, rtol=1e-5)
    assert np.all(np.isfinite(out_default_gpu))

    # Explicit Mosaic GPU kernel parity
    with _mosaic_exec_ctx():
        out_mgpu = np.asarray(
            mosaic_local_correlation_nhwc(f0, f1, warp, r, nhwc=nhwc, use_mosaic_kernel=True)
        )
    np.testing.assert_allclose(out_mgpu, ref, atol=1e-5, rtol=1e-5)
    assert np.all(np.isfinite(out_mgpu))


def test_mosaic_sift_orientation_interpret_parity(monkeypatch):
    rng = np.random.default_rng(701)
    K, P = 10, 225
    b0_np = rng.integers(0, 36, size=(K, P), dtype=np.int32)
    w0_np = rng.uniform(0.0, 1.0, size=(K, P)).astype(np.float32)
    w1_np = rng.uniform(0.0, 1.0, size=(K, P)).astype(np.float32)
    ok_np = np.ones((K,), dtype=bool)

    # Case 0: sharp single peak wrapping around bin 0 / 35
    b0_np[0] = 35
    w0_np[0] = 0.05
    w1_np[0] = 0.04
    # Case 1: dual strong peaks (>= 0.8) at bins 5 and 20
    b0_np[1] = 0
    w0_np[1] = 0.0
    w1_np[1] = 0.0
    b0_np[1, :50] = 5
    w0_np[1, :50] = 1.0
    b0_np[1, 50:95] = 20
    w0_np[1, 50:95] = 0.92
    # Case 2: exact tie between bins 3 and 18
    b0_np[2] = 0
    w0_np[2] = 0.0
    w1_np[2] = 0.0
    b0_np[2, :20] = 3
    w0_np[2, :20] = 1.0
    b0_np[2, 20:40] = 18
    w0_np[2, 20:40] = 1.0
    # Case 3: all-zero flat patch
    w0_np[3] = 0.0
    w1_np[3] = 0.0
    # Case 4: ok=False masking
    ok_np[4] = False

    b0, w0, w1, ok = jnp.asarray(b0_np), jnp.asarray(w0_np), jnp.asarray(w1_np), jnp.asarray(ok_np)
    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: False)
    ori_xla, ok_xla = mosaic_sift_orientation_hist_peaks(b0, w0, w1, ok)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    with _mosaic_exec_ctx():
        ori_mgpu, ok_mgpu = mosaic_sift_orientation_hist_peaks(b0, w0, w1, ok)

    ok_xla_np = np.asarray(ok_xla)
    np.testing.assert_array_equal(np.asarray(ok_mgpu), ok_xla_np)
    # Compare orientation values on valid peaks (when no 2nd peak exists, argmax(-1) vs init 0.0 is unused)
    np.testing.assert_allclose(
        np.where(ok_xla_np, np.asarray(ori_mgpu), 0.0),
        np.where(ok_xla_np, np.asarray(ori_xla), 0.0),
        atol=1e-5,
        rtol=1e-5,
    )
    assert bool(ok_mgpu[1, 1]) is True
    assert bool(ok_mgpu[3, 0]) is False
    assert bool(ok_mgpu[4, 0]) is False


@pytest.mark.parametrize("K", [128, 150])
def test_mosaic_sift_descriptor_hist_interpret_parity(monkeypatch, K: int):
    rng = np.random.default_rng(702 + K)
    bo0 = jnp.asarray(rng.integers(0, 8, size=(256, K), dtype=np.int32))
    m0 = jnp.asarray(rng.uniform(0.0, 1.0, size=(256, K)).astype(np.float32))
    m1 = jnp.asarray(rng.uniform(0.0, 1.0, size=(256, K)).astype(np.float32))

    # Original 1024-element scatter-add reference
    d_lin = jnp.linspace(-1.875, 1.875, 16, dtype=jnp.float32)
    dv_grid, du_grid = jnp.meshgrid(d_lin, d_lin, indexing="ij")
    du_f, dv_f = du_grid.reshape(-1), dv_grid.reshape(-1)
    d_gauss_w = jnp.exp(-0.5 * (du_f * du_f + dv_f * dv_f) / 4.0)
    bx_f, by_f = du_f + 1.5, dv_f + 1.5
    bx0, by0 = jnp.floor(bx_f).astype(jnp.int32), jnp.floor(by_f).astype(jnp.int32)
    fx1, fy1 = bx_f - bx0.astype(jnp.float32), by_f - by0.astype(jnp.float32)
    fx0, fy0 = 1.0 - fx1, 1.0 - fy1
    iy_4 = jnp.concatenate([jnp.clip(by0 + 1, 0, 5), jnp.clip(by0 + 1, 0, 5), jnp.clip(by0 + 2, 0, 5), jnp.clip(by0 + 2, 0, 5)])
    ix_4 = jnp.concatenate([jnp.clip(bx0 + 1, 0, 5), jnp.clip(bx0 + 2, 0, 5), jnp.clip(bx0 + 1, 0, 5), jnp.clip(bx0 + 2, 0, 5)])
    w_sp_4 = jnp.concatenate([d_gauss_w * fy0 * fx0, d_gauss_w * fy0 * fx1, d_gauss_w * fy1 * fx0, d_gauss_w * fy1 * fx1])
    flat_sp_4 = (iy_4 * 6 + ix_4) * 8

    def _ref_one(bo0_k, m0_k, m1_k):
        bo1_k = (bo0_k + 1) % 8
        idx0 = flat_sp_4 + jnp.tile(bo0_k, 4)
        idx1 = flat_sp_4 + jnp.tile(bo1_k, 4)
        h = (
            jnp.zeros((6 * 6 * 8,), dtype=jnp.float32)
            .at[idx0].add(jnp.tile(m0_k, 4) * w_sp_4)
            .at[idx1].add(jnp.tile(m1_k, 4) * w_sp_4)
            .reshape(6, 6, 8)
        )
        return h[1:5, 1:5, :].reshape(128)

    ref = np.asarray(jax.vmap(_ref_one)(bo0.T, m0.T, m1.T)).T  # (128, K)
    cell_pidx_np, cell_wsp_np = build_sift_descriptor_cell_tables()
    cell_pidx, cell_wsp = jnp.asarray(cell_pidx_np), jnp.asarray(cell_wsp_np)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: False)
    out_xla = np.asarray(mosaic_sift_descriptor_hist_128(bo0, m0, m1, cell_pidx, cell_wsp))
    np.testing.assert_allclose(out_xla, ref, atol=1e-5, rtol=1e-5)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    with _mosaic_exec_ctx():
        out_mgpu = np.asarray(mosaic_sift_descriptor_hist_128(bo0, m0, m1, cell_pidx, cell_wsp))
    np.testing.assert_allclose(out_mgpu, ref, atol=1e-5, rtol=1e-5)


def test_sift_modes_standard_rootsift_upright_dsp():
    rng = np.random.default_rng(703)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    img = (
        0.5
        + 0.25 * np.sin(xx * 0.28) * np.cos(yy * 0.23)
        + 0.2 * np.sin((xx + yy) * 0.41)
        + 0.05 * rng.standard_normal((128, 128))
    )
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    for kwargs in (
        {"root_sift": False, "upright": False, "dsp_num_scales": 1},
        {"root_sift": True, "upright": False, "dsp_num_scales": 1},
        {"root_sift": True, "upright": True, "dsp_num_scales": 1},
        {"root_sift": True, "upright": False, "dsp_num_scales": 3},
    ):
        cfg = SiftConfig(max_num_features=128, peak_threshold=0.01, first_octave=0, num_octaves=2, **kwargs)
        feats = extract_sift_from_gray(img, cfg)
        assert feats.keypoints.shape[0] > 0
        assert feats.descriptors.shape == (feats.keypoints.shape[0], 128)
        assert np.all(np.isfinite(feats.descriptors))
        np.testing.assert_allclose(np.linalg.norm(feats.descriptors, axis=-1), 1.0, atol=1e-4)
        if kwargs["upright"]:
            np.testing.assert_allclose(feats.keypoints[:, 3], 0.0, atol=1e-6)


@pytest.mark.parametrize("W,radius,step", [(32, 1, 1), (35, 2, 1), (35, 1, 2)])
def test_mosaic_mvs_precompute_ref_bilateral_interpret_parity(monkeypatch, W: int, radius: int, step: int):
    rng = np.random.default_rng(704 + W + radius * 10 + step)
    H = 12
    ref_gray = rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32)
    # Force a flat patch region to check ref_ok=False parity
    ref_gray[2:6, 4:10] = 0.5
    ref_c = jnp.asarray(ref_gray - 0.5, dtype=jnp.float32)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: False)
    wn_xla, wrh_xla, ok_xla = mosaic_mvs_precompute_ref_bilateral(ref_c, radius, step, 2.0, 0.2)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    with _mosaic_exec_ctx():
        wn_mgpu, wrh_mgpu, ok_mgpu = mosaic_mvs_precompute_ref_bilateral(ref_c, radius, step, 2.0, 0.2)

    np.testing.assert_array_equal(np.asarray(ok_mgpu), np.asarray(ok_xla))
    np.testing.assert_allclose(np.asarray(wn_mgpu).astype(np.float32), np.asarray(wn_xla).astype(np.float32), atol=2e-3, rtol=2e-3)
    np.testing.assert_allclose(np.asarray(wrh_mgpu).astype(np.float32), np.asarray(wrh_xla).astype(np.float32), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("color", [0, 1])
def test_mosaic_mvs_propagate_planes_8nb_interpret_parity(monkeypatch, color: int):
    rng = np.random.default_rng(705 + color)
    H, W_half = 16, 18
    d_rb = jnp.asarray(rng.uniform(1.0, 12.0, size=(2, H, W_half)).astype(np.float32))
    n_raw = rng.standard_normal((2, H, W_half, 3)).astype(np.float32)
    n_raw[..., 2] = -np.abs(n_raw[..., 2]) - 0.5
    n_raw /= np.linalg.norm(n_raw, axis=-1, keepdims=True)
    n_rb = jnp.asarray(n_raw)
    K = jnp.array([[30.0, 0.0, 18.0], [0.0, 30.0, 8.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    rays = _compute_ray_grid(H, W_half * 2, K)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs_red = 2 * cols + (ys % 2)
    xs_blk = 2 * cols + ((ys + 1) % 2)
    rays_rb = jnp.stack([rays[ys, xs_red], rays[ys, xs_blk]], axis=0)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: False)
    pd_xla, ns_xla = mosaic_mvs_propagate_planes_8nb(d_rb, n_rb, rays_rb, color, 0.5, 15.0)

    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    with _mosaic_exec_ctx():
        pd_mgpu, ns_mgpu = mosaic_mvs_propagate_planes_8nb(d_rb, n_rb, rays_rb, color, 0.5, 15.0)

    np.testing.assert_allclose(np.asarray(pd_mgpu), np.asarray(pd_xla), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(ns_mgpu), np.asarray(ns_xla), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Paired MVS NCC parity + end-to-end _patchmatch_solve_view_gpu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_geom", [False, True])
def test_paired_mvs_ncc_cost_and_solver(use_geom: bool):
    rng = np.random.default_rng(706 + int(use_geom))
    H, W = 24, 34
    W_half = W // 2
    S = 3
    radius, step = 1, 1
    K = jnp.array([[40.0, 0.0, 17.0], [0.0, 40.0, 12.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)

    ref_gray = jnp.asarray(rng.uniform(0.0, 1.0, size=(H, W)).astype(np.float32))
    src_grays = jnp.asarray(rng.uniform(0.0, 1.0, size=(S, H, W)).astype(np.float32))
    src_Ks = jnp.broadcast_to(K[None], (S, 3, 3))
    R_rels = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32)[None], (S, 3, 3))
    t_rels = jnp.array([[0.25, 0.0, 0.0], [-0.25, 0.05, 0.0], [0.0, 0.2, 0.0]], dtype=jnp.float32)
    src_depths = jnp.asarray(rng.uniform(2.0, 8.0, size=(S, H, W)).astype(np.float32)) if use_geom else None

    rays = _compute_ray_grid(H, W, K)
    ys = jnp.arange(H, dtype=jnp.int32)[:, None]
    cols = jnp.arange(W_half, dtype=jnp.int32)[None, :]
    xs_red = 2 * cols + (ys % 2)
    rays_red = rays[ys, xs_red]

    w_norm_rb, w_rhat_rb, ref_ok_rb = mosaic_mvs_precompute_ref_bilateral(ref_gray - 0.5, radius, step, 2.0, 0.2)
    coords_1d = np.arange(-radius, radius + 1, dtype=np.int32) * step
    row_dys = jnp.asarray(coords_1d, dtype=jnp.float32)
    col_dxs = tuple(float(v) for v in coords_1d)

    d0 = jnp.asarray(rng.uniform(2.0, 8.0, size=(H, W_half)).astype(np.float32))
    d1 = jnp.asarray(rng.uniform(2.0, 8.0, size=(H, W_half)).astype(np.float32))
    n0 = _sample_random_normals(jax.random.PRNGKey(1), H, W_half, rays_red)
    n1 = _sample_random_normals(jax.random.PRNGKey(2), H, W_half, rays_red)
    src_c = (src_grays - 0.5).astype(jnp.float16)

    c0_ref = _evaluate_hypothesis_cost_half(
        d0, n0, rays_red, xs_red, ys, w_norm_rb[0], w_rhat_rb[0], ref_ok_rb[0],
        K, row_dys, col_dxs, src_c, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    c1_ref = _evaluate_hypothesis_cost_half(
        d1, n1, rays_red, xs_red, ys, w_norm_rb[0], w_rhat_rb[0], ref_ok_rb[0],
        K, row_dys, col_dxs, src_c, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    c0_pair, c1_pair = _evaluate_hypothesis_cost_pair_half(
        d0, n0, d1, n1, rays_red, xs_red, ys, w_norm_rb[0], w_rhat_rb[0], ref_ok_rb[0],
        K, row_dys, col_dxs, src_c, src_Ks, R_rels, t_rels, src_depths, 2, 0.3, 3.0,
    )
    np.testing.assert_allclose(np.asarray(c0_pair), np.asarray(c0_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(c1_pair), np.asarray(c1_ref), atol=1e-5, rtol=1e-5)

    # Full solver sanity check (including odd width W=33!)
    ref_odd = ref_gray[:, :33]
    init_d = jnp.full((H, 33), 5.0, dtype=jnp.float32)
    init_n = _sample_random_normals(jax.random.PRNGKey(3), H, 33, _compute_ray_grid(H, 33, K))
    d_est, n_est, c_est = _patchmatch_solve_view_gpu(
        ref_odd, K, src_grays, src_Ks, R_rels, t_rels, src_depths,
        init_d, init_n, 1.0, 10.0, 2.0, 0.2, 0.3, 3.0,
        jax.random.PRNGKey(4), 3, radius, step, 2, use_geom,
    )
    assert d_est.shape == (H, 33)
    assert n_est.shape == (H, 33, 3)
    assert c_est.shape == (H, 33)
    assert np.all(np.isfinite(d_est)) and np.all(np.isfinite(n_est)) and np.all(np.isfinite(c_est))
    np.testing.assert_allclose(np.linalg.norm(np.asarray(n_est), axis=-1), 1.0, atol=1e-4)

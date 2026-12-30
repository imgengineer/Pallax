"""Parity, layout-inference, and race-detection tests for Blackwell & Hopper Mosaic GPU kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pallax.kernels.mosaic as mk
import pallax.kernels.mosaic.geometry as mk_geom
import pallax.kernels.mosaic.runtime as mk_rt
from pallax.kernels.mosaic import (
    get_mosaic_gpu_arch_tier,
    has_ampere_mma,
    has_blackwell_sm120,
    has_blackwell_tcgen05,
    has_hopper_wgmma,
    has_tma_mosaic_gpu,
    mosaic_homography_msac_scores,
    mosaic_homography_msac_scores_tma,
    mosaic_match_descriptors_top2,
    mosaic_match_descriptors_top2_tensorcore,
    mosaic_sampson_msac_scores,
    mosaic_sampson_msac_scores_tma,
)

try:
    from jax.experimental.pallas import mosaic_gpu as plgpu

    _HAS_INTERPRET = hasattr(plgpu, "InterpretGPUParams")
except Exception:  # pragma: no cover
    plgpu = None
    _HAS_INTERPRET = False


def _strict_interpret():
    return plgpu.InterpretGPUParams(
        detect_races=True,
        out_of_bounds_reads="raise",
        uninitialized_memory="nan",
    )


def _reference_top2_fp16(d1_16: np.ndarray, d2_16: np.ndarray, v1: np.ndarray, v2: np.ndarray):
    sim = d1_16.astype(np.float32) @ d2_16.astype(np.float32).T
    sim_m = np.where(v1[:, None] & v2[None, :], sim, -2.0)
    part = np.argpartition(-sim_m, kth=1, axis=1)[:, :2]
    rows = np.arange(d1_16.shape[0])[:, None]
    vals = sim_m[rows, part]
    swap = (vals[:, 1] > vals[:, 0]) | ((vals[:, 1] == vals[:, 0]) & (part[:, 1] < part[:, 0]))
    nn12 = np.where(v1, np.where(swap, part[:, 1], part[:, 0]), 0)
    top1 = np.where(v1, np.where(swap, vals[:, 1], vals[:, 0]), -2.0)
    top2 = np.where(v1, np.where(swap, vals[:, 0], vals[:, 1]), -2.0)
    nn21 = np.where(v2, np.argmax(sim_m, axis=0), 0)
    return nn12.astype(np.int32), top1.astype(np.float32), top2.astype(np.float32), nn21.astype(np.int32)


@pytest.mark.parametrize(
    ("cc", "expected_tier", "tma", "tcgen05", "sm120", "wgmma", "mma"),
    [
        ((7, 5), "turing", False, False, False, False, False),
        ((8, 0), "ampere_ada", False, False, False, False, True),
        ((8, 9), "ampere_ada", False, False, False, False, True),
        ((9, 0), "hopper", True, False, False, True, False),
        ((10, 0), "blackwell_tcgen05", True, True, False, False, False),
        ((10, 3), "blackwell_tcgen05", True, True, False, False, False),
        ((12, 0), "blackwell_sm120", True, False, True, False, True),
        ((12, 1), "blackwell_sm120", True, False, True, False, True),
    ],
)
def test_mosaic_gpu_arch_tier_classification(
    monkeypatch, cc, expected_tier, tma, tcgen05, sm120, wgmma, mma
):
    """Verify exact SM tier routing across Turing, Ampere/Ada, Hopper, Blackwell B200, and G4 SM120."""
    monkeypatch.setattr(mk_rt, "has_mosaic_gpu", lambda: True)
    monkeypatch.setattr(mk_rt, "get_gpu_compute_capability", lambda: cc)
    assert get_mosaic_gpu_arch_tier() == expected_tier
    assert has_tma_mosaic_gpu() is tma
    assert has_blackwell_tcgen05() is tcgen05
    assert has_blackwell_sm120() is sm120
    assert has_hopper_wgmma() is wgmma
    assert has_ampere_mma() is mma


@pytest.mark.skipif(not _HAS_INTERPRET, reason="JAX Mosaic GPU interpreter unavailable")
@pytest.mark.parametrize("arch_tier", ["blackwell_tcgen05", "hopper"])
@pytest.mark.parametrize("dim", [128, 256])
def test_zero_hbm_tensorcore_top2_interpreter_race_free_parity(arch_tier: str, dim: int):
    """Verify Blackwell tcgen05+TMEM and Hopper wgmma zero-HBM online Top-2 with race detection."""
    rng = np.random.default_rng(100 + dim + (0 if arch_tier == "hopper" else 17))
    B1, B2 = 256, 384
    d1 = rng.standard_normal((B1, dim)).astype(np.float32)
    d2 = rng.standard_normal((B2, dim)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
    # Plant 90 strong mutual matches inside valid range
    perm = rng.permutation(300)[:90]
    d1[:90] = d2[perm] * 0.99 + rng.standard_normal((90, dim)).astype(np.float32) * 0.01
    d1[:90] /= np.linalg.norm(d1[:90], axis=-1, keepdims=True)

    v1 = np.ones(B1, dtype=bool)
    v1[211:] = False
    v2 = np.ones(B2, dtype=bool)
    v2[317:] = False
    d1_16 = d1.astype(np.float16)
    d2_16 = d2.astype(np.float16)

    nn12, top1, top2, nn21 = mosaic_match_descriptors_top2_tensorcore(
        jnp.asarray(d1_16),
        jnp.asarray(d2_16),
        jnp.asarray(v1),
        jnp.asarray(v2),
        cross_check=True,
        arch_tier=arch_tier,
        interpret=_strict_interpret(),
    )
    ref_nn12, ref_top1, ref_top2, ref_nn21 = _reference_top2_fp16(d1_16, d2_16, v1, v2)

    np.testing.assert_array_equal(np.asarray(nn12), ref_nn12)
    np.testing.assert_allclose(np.asarray(top1), ref_top1, atol=1e-5)
    np.testing.assert_allclose(np.asarray(top2), ref_top2, atol=1e-5)
    assert nn21 is not None
    np.testing.assert_array_equal(np.asarray(nn21), ref_nn21)
    # Verify planted mutual matches recovered 100%
    assert int(np.sum(np.asarray(nn12)[:90] == perm)) == 90
    assert int(np.sum(np.asarray(nn21)[perm] == np.arange(90))) == 90


def _lower_mosaic_gpu_modules(fn, args, arch_tuple: tuple[int, int]) -> list[str]:
    """Run JAX's real Mosaic GPU MLIR lowering, layout inference, and verifier for ``arch_tuple``."""
    from jax._src.interpreters import mlir
    from jax._src.lib.mlir import ir
    from jax._src.pallas import mpmd
    from jax._src.pallas.mosaic_gpu import lowering as mgpu_lowering
    from jax.experimental.mosaic import gpu as mgpu
    from jax.experimental.mosaic.gpu import utils as mgpu_utils

    traced = jax.make_jaxpr(fn)(*args)

    def _collect_mpmd(jaxpr):
        found = []
        for eq in jaxpr.eqns:
            if eq.primitive.name == "mpmd_map":
                found.append(eq)
            for p in eq.params.values():
                if hasattr(p, "eqns"):
                    found.extend(_collect_mpmd(p))
                elif hasattr(p, "jaxpr"):
                    found.extend(_collect_mpmd(p.jaxpr))
                elif isinstance(p, (list, tuple)):
                    for item in p:
                        if hasattr(item, "eqns"):
                            found.extend(_collect_mpmd(item))
                        elif hasattr(item, "jaxpr"):
                            found.extend(_collect_mpmd(item.jaxpr))
        return found

    eqns = _collect_mpmd(traced.jaxpr)
    assert len(eqns) >= 1, "Expected at least one mpmd_map Mosaic GPU kernel"

    modules: list[str] = []
    orig_infer = mgpu_utils._infer_arch
    mgpu_utils._infer_arch = lambda: arch_tuple
    try:
        for eq in eqns:
            mesh = eq.params["meshes"][0]
            kjaxpr = eq.params["jaxprs"][0]
            params = eq.params["compiler_params"]
            avals_in = [v.aval for v in eq.invars]
            avals_out = eq.params["out_avals"]
            ctx = mlir.make_ir_context()
            with ctx, ir.Location.unknown():
                mgpu.dialect.register_dialect(ctx)
                with mpmd.mpmd_map_tracing_context(mesh, (mesh,)):
                    res = mgpu_lowering.lower_unpipelined_jaxpr_to_module(
                        mesh, None, kjaxpr, avals_in, avals_out, params
                    )
            modules.append(str(res.module))
    finally:
        mgpu_utils._infer_arch = orig_infer
    return modules


@pytest.mark.parametrize(
    ("arch_tier", "arch_tuple", "expected_mma_op", "expected_copy_op"),
    [
        ("blackwell_tcgen05", (10, 0), "tcgen05", "cp.async.bulk.tensor"),
        ("blackwell_tcgen05", (10, 3), "tcgen05", "cp.async.bulk.tensor"),
        ("blackwell_sm120", (12, 0), "mma.sync", "cp.async.bulk.tensor"),
        ("hopper", (9, 0), "wgmma", "cp.async.bulk.tensor"),
        ("ampere_ada", (8, 0), "mma.sync", "nvvm.cp.async.shared.global"),
        ("ampere_ada", (8, 9), "mma.sync", "nvvm.cp.async.shared.global"),
    ],
)
@pytest.mark.parametrize("dim", [128, 256])
def test_mosaic_gpu_mlir_lowering_all_sm_targets(
    arch_tier: str,
    arch_tuple: tuple[int, int],
    expected_mma_op: str,
    expected_copy_op: str,
    dim: int,
):
    """Verify full Mosaic GPU MLIR lowering, layout inference, and target PTX/NVVM ops across SM 80..120."""
    if plgpu is None or not hasattr(plgpu, "mma"):
        pytest.skip("Mosaic GPU Warpgroup lowering unavailable")
    d1 = jnp.zeros((128, dim), dtype=jnp.float16)
    d2 = jnp.zeros((256, dim), dtype=jnp.float16)
    v1 = jnp.ones((128,), dtype=jnp.bool_)
    v2 = jnp.ones((256,), dtype=jnp.bool_)
    mods = _lower_mosaic_gpu_modules(
        lambda a, b, m1, m2: mosaic_match_descriptors_top2_tensorcore(
            a, b, m1, m2, cross_check=True, arch_tier=arch_tier
        ),
        (d1, d2, v1, v2),
        arch_tuple,
    )
    assert len(mods) == 2
    for mod in mods:
        assert f"mosaic_gpu.arch_major = {arch_tuple[0]} : i32" in mod
        assert expected_mma_op in mod
        assert expected_copy_op in mod


@pytest.mark.parametrize("arch_tuple", [(9, 0), (10, 0), (12, 0)])
def test_tma_msac_vmap_mlir_lowering(arch_tuple: tuple[int, int]):
    """Verify jax.vmap over TMA Sampson & Homography MSAC lowers cleanly on Hopper/Blackwell."""
    if plgpu is None:
        pytest.skip("Mosaic GPU unavailable")
    P = 4
    Fs = jnp.ones((P, 16, 3, 3), dtype=jnp.float32)
    x1 = jnp.ones((P, 256, 2), dtype=jnp.float32)
    x2 = jnp.ones((P, 256, 2), dtype=jnp.float32)
    vm = jnp.ones((P, 256), dtype=jnp.bool_)
    tsq = jnp.full((P,), 16.0, dtype=jnp.float32)
    for fn in (mosaic_sampson_msac_scores_tma, mosaic_homography_msac_scores_tma):
        mods = _lower_mosaic_gpu_modules(jax.vmap(fn), (Fs, x1, x2, vm, tsq), arch_tuple)
        assert len(mods) == 1
        assert "cp.async.bulk.tensor" in mods[0]


@pytest.mark.skipif(not _HAS_INTERPRET, reason="JAX Mosaic GPU interpreter unavailable")
def test_tma_sampson_and_homography_msac_interpreter_race_free_parity():
    """Verify TMA double-buffered 8-hyp Sampson and 4-hyp Homography MSAC with race detection."""
    rng = np.random.default_rng(555)
    H_s, N = 19, 310
    Fs = rng.standard_normal((H_s, 3, 3)).astype(np.float32) * 0.01
    x1 = rng.uniform(0.0, 800.0, size=(N, 2)).astype(np.float32)
    x2 = rng.uniform(0.0, 800.0, size=(N, 2)).astype(np.float32)
    valid = np.ones((N,), dtype=bool)
    valid[275:] = False
    tsq = 16.0

    # 1. Sampson MSAC TMA vs exact reference
    got_s = np.asarray(
        mosaic_sampson_msac_scores_tma(
            jnp.asarray(Fs),
            jnp.asarray(x1),
            jnp.asarray(x2),
            jnp.asarray(valid),
            tsq,
            interpret=_strict_interpret(),
        )
    )
    ones = np.ones((N, 1), dtype=np.float32)
    x1h = np.concatenate([x1, ones], axis=-1)
    x2h = np.concatenate([x2, ones], axis=-1)
    ref_s = []
    for h in range(H_s):
        Fx1 = x1h @ Fs[h].T
        Ftx2 = x2h @ Fs[h]
        num = np.sum(x2h * Fx1, axis=-1)
        den = np.maximum(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2, 1e-12)
        ref_s.append(np.sum(np.minimum((num * num) / den, tsq) * valid.astype(np.float32)))
    np.testing.assert_allclose(got_s, np.asarray(ref_s, dtype=np.float32), rtol=1e-5, atol=1e-3)

    # 2. Homography MSAC TMA (including a singular matrix det == 0) vs exact reference
    H_h = 11
    Hs = np.broadcast_to(np.eye(3, dtype=np.float32), (H_h, 3, 3)).copy()
    Hs += rng.normal(0.0, 0.05, size=Hs.shape).astype(np.float32)
    Hs[5] = 0.0  # singular homography must receive exact saturated max_cost
    got_h = np.asarray(
        mosaic_homography_msac_scores_tma(
            jnp.asarray(Hs),
            jnp.asarray(x1),
            jnp.asarray(x2),
            jnp.asarray(valid),
            tsq,
            interpret=_strict_interpret(),
        )
    )
    ref_h = []
    max_c = float(np.sum(valid)) * tsq
    for h in range(H_h):
        det = float(np.linalg.det(Hs[h]))
        if abs(det) <= 1e-12:
            ref_h.append(max_c)
            continue
        Hx1 = x1h @ Hs[h].T
        w1 = np.where(np.abs(Hx1[:, 2:3]) > 1e-9, Hx1[:, 2:3], 1e-9)
        ef = np.sum((Hx1[:, :2] / w1 - x2) ** 2, axis=-1)
        Hinv = np.linalg.inv(Hs[h])
        Hix2 = x2h @ Hinv.T
        w2 = np.where(np.abs(Hix2[:, 2:3]) > 1e-9, Hix2[:, 2:3], 1e-9)
        eb = np.sum((Hix2[:, :2] / w2 - x1) ** 2, axis=-1)
        ref_h.append(np.sum(np.minimum(0.5 * (ef + eb), tsq) * valid.astype(np.float32)))
    np.testing.assert_allclose(got_h, np.asarray(ref_h, dtype=np.float32), rtol=1e-4, atol=2e-2)


def test_geometry_dispatch_routes_by_arch_tier(monkeypatch):
    """Verify geometry.py dispatches to TensorCore/TMA kernels on sm_80+/sm_90a/sm_100/sm_120."""
    called = []
    monkeypatch.setattr(mk, "has_mosaic_gpu", lambda: True)
    monkeypatch.setattr(
        mk_geom,
        "mosaic_match_descriptors_top2_tensorcore",
        lambda d1, d2, v1, v2, cross_check=True: (
            called.append("tc_match"),
            jnp.zeros((d1.shape[0],), jnp.int32),
            jnp.zeros((d1.shape[0],), jnp.float32),
            jnp.zeros((d1.shape[0],), jnp.float32),
            jnp.zeros((d2.shape[0],), jnp.int32) if cross_check else None,
        )[1:],
    )
    monkeypatch.setattr(
        mk_geom,
        "mosaic_sampson_msac_scores_tma",
        lambda Fs, x1, x2, vm, tsq: (called.append("tma_sampson"), jnp.zeros((Fs.shape[0],), jnp.float32))[1],
    )
    monkeypatch.setattr(
        mk_geom,
        "mosaic_homography_msac_scores_tma",
        lambda Hs, x1, x2, vm, tsq: (called.append("tma_homog"), jnp.zeros((Hs.shape[0],), jnp.float32))[1],
    )

    for tier in ("blackwell_tcgen05", "blackwell_sm120", "hopper"):
        called.clear()
        monkeypatch.setattr(mk_geom, "get_mosaic_gpu_arch_tier", lambda t=tier: t)
        monkeypatch.setattr(mk_geom, "has_tma_mosaic_gpu", lambda: True)
        mosaic_match_descriptors_top2(
            jnp.zeros((256, 128), jnp.float16),
            jnp.zeros((256, 128), jnp.float16),
            jnp.ones((256,), jnp.bool_),
            jnp.ones((256,), jnp.bool_),
            use_fp16_tc=True,
        )
        mosaic_sampson_msac_scores(
            jnp.zeros((16, 3, 3), jnp.float32),
            jnp.zeros((256, 2), jnp.float32),
            jnp.zeros((256, 2), jnp.float32),
            jnp.ones((256,), jnp.bool_),
            16.0,
        )
        mosaic_homography_msac_scores(
            jnp.zeros((8, 3, 3), jnp.float32),
            jnp.zeros((256, 2), jnp.float32),
            jnp.zeros((256, 2), jnp.float32),
            jnp.ones((256,), jnp.bool_),
            16.0,
        )
        assert called == ["tc_match", "tma_sampson", "tma_homog"]


def test_gpu_live_blackwell_hopper_ampere_kernels():
    """Live GPU parity check for active architecture tier on Ampere/Ada/Hopper/Blackwell GPUs."""
    tier = get_mosaic_gpu_arch_tier()
    if tier in ("none", "turing"):
        pytest.skip(f"Requires sm_80+ GPU, active tier is {tier}")

    rng = np.random.default_rng(2026)
    B1, B2, D = 512, 512, 128
    d1 = rng.standard_normal((B1, D)).astype(np.float32)
    d2 = rng.standard_normal((B2, D)).astype(np.float32)
    d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
    d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
    perm = rng.permutation(450)[:128]
    d1[:128] = d2[perm] * 0.99 + rng.standard_normal((128, D)).astype(np.float32) * 0.01
    d1[:128] /= np.linalg.norm(d1[:128], axis=-1, keepdims=True)
    v1 = np.ones(B1, dtype=bool)
    v1[480:] = False
    v2 = np.ones(B2, dtype=bool)
    v2[470:] = False
    d1_16 = d1.astype(np.float16)
    d2_16 = d2.astype(np.float16)

    nn12, top1, top2, nn21 = jax.jit(
        lambda a, b, m1, m2: mosaic_match_descriptors_top2_tensorcore(
            a, b, m1, m2, cross_check=True, arch_tier=tier
        )
    )(jnp.asarray(d1_16), jnp.asarray(d2_16), jnp.asarray(v1), jnp.asarray(v2))
    ref_nn12, ref_top1, ref_top2, ref_nn21 = _reference_top2_fp16(d1_16, d2_16, v1, v2)
    np.testing.assert_array_equal(np.asarray(nn12), ref_nn12)
    np.testing.assert_allclose(np.asarray(top1), ref_top1, atol=2e-3)
    np.testing.assert_allclose(np.asarray(top2), ref_top2, atol=2e-3)
    assert nn21 is not None
    np.testing.assert_array_equal(np.asarray(nn21), ref_nn21)

    if has_tma_mosaic_gpu():
        Fs = rng.standard_normal((32, 3, 3)).astype(np.float32) * 0.01
        x1 = rng.uniform(0.0, 800.0, size=(512, 2)).astype(np.float32)
        x2 = rng.uniform(0.0, 800.0, size=(512, 2)).astype(np.float32)
        vm = np.ones((512,), dtype=bool)
        got_s = np.asarray(
            jax.jit(mosaic_sampson_msac_scores_tma)(
                jnp.asarray(Fs), jnp.asarray(x1), jnp.asarray(x2), jnp.asarray(vm), 16.0
            )
        )
        assert np.all(np.isfinite(got_s))

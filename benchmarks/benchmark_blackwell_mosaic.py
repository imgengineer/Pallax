#!/usr/bin/env python3
"""Microbenchmark & live parity suite for Blackwell (sm_100/sm_120), Hopper (sm_90a), and Ampere Mosaic GPU kernels.

Run on any NVIDIA GPU (Colab G4 RTX PRO 6000 Blackwell sm_120, B200 sm_100, H100 sm_90a,
A100 sm_80, L4 sm_89, or T4 sm_75):

    python benchmarks/benchmark_blackwell_mosaic.py
"""

from __future__ import annotations

import argparse
import time
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.mosaic import (
    get_gpu_compute_capability,
    get_mosaic_gpu_arch_tier,
    has_mosaic_gpu,
    has_tma_mosaic_gpu,
    mosaic_homography_msac_scores,
    mosaic_homography_msac_scores_tma,
    mosaic_match_descriptors_top2,
    mosaic_match_descriptors_top2_tensorcore,
    mosaic_sampson_msac_scores,
    mosaic_sampson_msac_scores_tma,
)


def _bench(fn: Callable, *args, warmup: int = 3, iters: int = 20) -> Tuple[float, object]:
    out = None
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return dt_ms, out


def _xla_match_top2(d1, d2, v1, v2):
    d1_16 = jnp.where(v1[:, None], d1.astype(jnp.float16), jnp.float16(0.0))
    d2_16 = jnp.where(v2[:, None], d2.astype(jnp.float16), jnp.float16(0.0))
    sim = jnp.matmul(d1_16, d2_16.T, preferred_element_type=jnp.float32)
    sim = jnp.where(v1[:, None] & v2[None, :], sim, jnp.float32(-2.0))
    top2_v, top2_i = jax.lax.top_k(sim, 2)
    nn12 = jnp.where(v1, top2_i[:, 0], jnp.int32(0))
    top1 = jnp.where(v1, top2_v[:, 0], jnp.float32(-2.0))
    top2 = jnp.where(v1, top2_v[:, 1], jnp.float32(-2.0))
    nn21 = jnp.where(v2, jnp.argmax(sim, axis=0).astype(jnp.int32), jnp.int32(0))
    return nn12, top1, top2, nn21


def _xla_sampson(Fs, x1, x2, vm, tsq):
    ones = jnp.ones((x1.shape[0], 1), dtype=jnp.float32)
    x1h = jnp.concatenate([x1, ones], axis=-1)
    x2h = jnp.concatenate([x2, ones], axis=-1)
    mf = vm.astype(jnp.float32)

    def _one(F):
        Fx1 = x1h @ F.T
        Ftx2 = x2h @ F
        num = jnp.sum(x2h * Fx1, axis=-1)
        den = jnp.maximum(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2, 1e-12)
        return jnp.sum(jnp.minimum((num * num) / den, tsq) * mf)

    return jax.vmap(_one)(Fs)


def _xla_homography(Hs, x1, x2, vm, tsq):
    ones = jnp.ones((x1.shape[0], 1), dtype=jnp.float32)
    x1h = jnp.concatenate([x1, ones], axis=-1)
    x2h = jnp.concatenate([x2, ones], axis=-1)
    mf = vm.astype(jnp.float32)

    def _one(H):
        Hx1 = x1h @ H.T
        w1 = jnp.where(jnp.abs(Hx1[:, 2:3]) > 1e-9, Hx1[:, 2:3], 1e-9)
        ef = jnp.sum((Hx1[:, :2] / w1 - x2) ** 2, axis=-1)
        det = jnp.linalg.det(H)
        Hinv = jnp.linalg.inv(jnp.where(jnp.abs(det) > 1e-12, H, jnp.eye(3, dtype=jnp.float32)))
        Hix2 = x2h @ Hinv.T
        w2 = jnp.where(jnp.abs(Hix2[:, 2:3]) > 1e-9, Hix2[:, 2:3], 1e-9)
        eb = jnp.sum((Hix2[:, :2] / w2 - x1) ** 2, axis=-1)
        err = jnp.where(jnp.abs(det) <= 1e-12, 1e12, 0.5 * (ef + eb))
        return jnp.sum(jnp.minimum(err, tsq) * mf)

    return jax.vmap(_one)(Hs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Blackwell/Hopper/Ampere Pallas Mosaic GPU kernels.")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations per benchmark.")
    parser.add_argument("--dims", type=int, nargs="+", default=[128, 256], help="Descriptor dimensions to test.")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[2048, 4096, 6144, 8192],
        help="Descriptor counts B1=B2 to benchmark.",
    )
    args = parser.parse_args()

    dev = jax.devices()[0]
    cc = get_gpu_compute_capability()
    tier = get_mosaic_gpu_arch_tier()
    print(f"JAX {jax.__version__} | Device: {dev.device_kind} | CC: {cc} | Mosaic GPU: {has_mosaic_gpu()} | Tier: {tier}")
    if tier == "none":
        raise SystemExit("No CUDA GPU with Pallas Mosaic GPU detected.")

    rng = np.random.default_rng(42)

    print("\n=== 1. Descriptor Top-2 + Cross-Check Matching (Zero-HBM TensorCore vs XLA) ===")
    j_xla_match = jax.jit(_xla_match_top2)
    j_mosaic_auto = jax.jit(
        lambda d1, d2, v1, v2: mosaic_match_descriptors_top2(d1, d2, v1, v2, cross_check=True, use_fp16_tc=True)
    )
    has_tc = tier in ("blackwell_tcgen05", "blackwell_sm120", "hopper", "ampere_ada")
    j_tc = (
        jax.jit(
            lambda d1, d2, v1, v2: mosaic_match_descriptors_top2_tensorcore(
                d1, d2, v1, v2, cross_check=True, arch_tier=tier
            )
        )
        if has_tc
        else None
    )

    for dim in args.dims:
        for n in args.sizes:
            d1 = rng.standard_normal((n, dim)).astype(np.float32)
            d2 = rng.standard_normal((n, dim)).astype(np.float32)
            d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
            d2 /= np.linalg.norm(d2, axis=-1, keepdims=True)
            perm = rng.permutation(n - 64)[: min(512, n // 4)]
            d1[: len(perm)] = d2[perm] * 0.99 + rng.standard_normal((len(perm), dim)).astype(np.float32) * 0.01
            d1[: len(perm)] /= np.linalg.norm(d1[: len(perm)], axis=-1, keepdims=True)
            v1 = np.ones(n, dtype=bool)
            v1[n - 37 :] = False
            v2 = np.ones(n, dtype=bool)
            v2[n - 29 :] = False

            jd1 = jnp.asarray(d1.astype(np.float16))
            jd2 = jnp.asarray(d2.astype(np.float16))
            jv1 = jnp.asarray(v1)
            jv2 = jnp.asarray(v2)

            ms_xla, ref_out = _bench(j_xla_match, jd1, jd2, jv1, jv2, iters=args.iters)
            ms_auto, auto_out = _bench(j_mosaic_auto, jd1, jd2, jv1, jv2, iters=args.iters)
            speedup = ms_xla / max(ms_auto, 1e-6)

            parity_msg = ""
            if j_tc is not None:
                nn12_r, t1_r, t2_r, nn21_r = [np.asarray(x) for x in ref_out]
                nn12_g, t1_g, t2_g, nn21_g = [np.asarray(x) for x in auto_out]
                max_err = max(
                    float(np.max(np.abs(t1_g - t1_r))),
                    float(np.max(np.abs(t2_g - t2_r))),
                )
                agree12 = float(np.mean(nn12_g == nn12_r)) * 100.0
                agree21 = float(np.mean(nn21_g == nn21_r)) * 100.0
                parity_msg = f" | max_err={max_err:.2e} idx12={agree12:.2f}% idx21={agree21:.2f}%"

            hbm_saved_mb = (n * n * 4 * 2) / (1024.0 * 1024.0)
            print(
                f"  D={dim:3d} N={n:4d}x{n:4d} | XLA={ms_xla:6.2f} ms | Mosaic({tier})={ms_auto:6.2f} ms "
                f"| {speedup:5.2f}x | HBM_saved~{hbm_saved_mb:5.0f} MB{parity_msg}"
            )

    print("\n=== 2. Sampson & Homography MSAC Scoring (TMA Double-Buffered vs XLA) ===")
    P, H, N = 16, 256, 2048
    Fs = jnp.asarray(rng.standard_normal((P, H, 3, 3)).astype(np.float32) * 0.01)
    Hs = jnp.asarray(
        np.broadcast_to(np.eye(3, dtype=np.float32), (P, H, 3, 3))
        + rng.normal(0.0, 0.05, size=(P, H, 3, 3)).astype(np.float32)
    )
    x1 = jnp.asarray(rng.uniform(0.0, 800.0, size=(P, N, 2)).astype(np.float32))
    x2 = jnp.asarray(rng.uniform(0.0, 800.0, size=(P, N, 2)).astype(np.float32))
    vm = jnp.asarray(np.ones((P, N), dtype=bool))
    tsq = jnp.full((P,), 16.0, dtype=jnp.float32)

    ms_sx, out_sx = _bench(jax.jit(jax.vmap(_xla_sampson)), Fs, x1, x2, vm, tsq, iters=args.iters)
    ms_sm, out_sm = _bench(jax.jit(jax.vmap(mosaic_sampson_msac_scores)), Fs, x1, x2, vm, tsq, iters=args.iters)
    s_err = float(np.max(np.abs(np.asarray(out_sm) - np.asarray(out_sx))))
    print(
        f"  Sampson    P={P} H={H} N={N} | XLA={ms_sx:6.2f} ms | Mosaic={ms_sm:6.2f} ms "
        f"| {ms_sx / max(ms_sm, 1e-6):5.2f}x | max_err={s_err:.2e}"
    )

    ms_hx, out_hx = _bench(jax.jit(jax.vmap(_xla_homography)), Hs, x1, x2, vm, tsq, iters=args.iters)
    ms_hm, out_hm = _bench(jax.jit(jax.vmap(mosaic_homography_msac_scores)), Hs, x1, x2, vm, tsq, iters=args.iters)
    h_err = float(np.max(np.abs(np.asarray(out_hm) - np.asarray(out_hx))))
    print(
        f"  Homography P={P} H={H} N={N} | XLA={ms_hx:6.2f} ms | Mosaic={ms_hm:6.2f} ms "
        f"| {ms_hx / max(ms_hm, 1e-6):5.2f}x | max_err={h_err:.2e}"
    )
    if has_tma_mosaic_gpu():
        ms_stma, _ = _bench(jax.jit(jax.vmap(mosaic_sampson_msac_scores_tma)), Fs, x1, x2, vm, tsq, iters=args.iters)
        ms_htma, _ = _bench(
            jax.jit(jax.vmap(mosaic_homography_msac_scores_tma)), Hs, x1, x2, vm, tsq, iters=args.iters
        )
        print(f"  TMA direct check | Sampson={ms_stma:6.2f} ms | Homography={ms_htma:6.2f} ms")


if __name__ == "__main__":
    main()

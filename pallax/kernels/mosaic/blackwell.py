"""Next-generation Blackwell (``sm_100`` / ``sm_120``), Hopper (``sm_90a``), and Ampere (``sm_80+``) Pallas Mosaic GPU kernels.

Implements hardware-specialized kernels using JAX's modern ``plgpu`` Warpgroup-semantics
TMA and Tensor Core primitives:

  1. **Zero-HBM Online Top-2 / Top-1 Descriptor Matching** (FlashAttention-style):
     Never materializes the ``(B1, B2)`` similarity matrix in HBM (cuts HBM traffic from
     ~512 MB/pair at ``8192 x 8192`` down to ~4 MB/pair):
       - **Datacenter Blackwell (``sm_100a``/``sm_103a``, B200/GB200)**:
         Hardware TMA ``copy_gmem_to_smem`` + swizzled SMEM + 5th-gen ``plgpu.tcgen05_mma``
         accumulating directly into ``plgpu.TMEM`` + ``plgpu.tcgen05_commit_arrive`` +
         ``plgpu.async_load_tmem`` + in-register online Top-2 reduction.
       - **Workstation Blackwell (``sm_120``, Colab G4 RTX PRO 6000 / RTX 5090)** and
         **Ampere/Ada (``sm_80``/``sm_89``, A100/L4)**:
         Hardware TMA (``sm_120``) or ``cp.async`` (``sm_80``/``sm_89``) + swizzled SMEM +
         warp-level Tensor Core ``plgpu.mma`` (``mma.sync.aligned.m16n8k16``) with query tiles
         pinned in registers for ``D == 128`` + in-register online Top-2 reduction.
       - **Hopper (``sm_90a``, H100/H200)**:
         Hardware TMA double-buffered SMEM + asynchronous ``plgpu.wgmma`` into
         ``plgpu.ACC`` + in-register online Top-2 reduction.

  2. **TMA-Pipelined 8-Hypothesis Sampson MSAC Scoring** (``sm_90a`` / ``sm_100+`` / ``sm_120``):
     Packs ``(x1x, x1y, x2x, x2y, mask)`` into 128-wide TMA-aligned tiles and streams them
     via double-buffered ``copy_gmem_to_smem`` across 8 register-blocked hypotheses per CTA.

  3. **TMA-Pipelined 4-Hypothesis Homography MSAC Scoring** (``sm_90a`` / ``sm_100+`` / ``sm_120``):
     Streams packed point tiles via double-buffered TMA with in-register 3x3 cofactor
     inversion across 4 hypotheses per CTA.

All kernels avoid direct GMEM indexing under ``LoweringSemantics.Warpgroup`` (100% TMA
GMEM<->SMEM transfers with proper ``commit_smem()`` proxy fences) and can be semantically
verified with race detection via ``plgpu.InterpretGPUParams(detect_races=True)``.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import jax
import jax.numpy as jnp

from .runtime import (
    _pad_zero_axis0,
    get_mosaic_gpu_arch_tier,
    pl,
    plgpu,
)


def _online_top2_tile_update(
    sim_tile: jnp.ndarray,
    v2_bias: jnp.ndarray,
    cols_loc: jnp.ndarray,
    col0: jnp.ndarray,
    BN: int,
    cv1: jnp.ndarray,
    ci1: jnp.ndarray,
    cv2: jnp.ndarray,
    *,
    top1_only: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Update running row-wise ``(top1_val, top1_idx, top2_val)`` from one ``(BM, BN)`` tile."""
    BM = sim_tile.shape[0]
    v2_bcast = jax.lax.broadcast_in_dim(v2_bias, (BM, BN), [1])
    sim_m = sim_tile + v2_bcast
    t_m1 = jnp.max(sim_m, axis=1)
    t_m1_bcast = jax.lax.broadcast_in_dim(t_m1, (BM, BN), [0])
    t_i1_loc = jnp.min(jnp.where(sim_m == t_m1_bcast, cols_loc, jnp.int32(BN - 1)), axis=1)
    t_i1 = t_i1_loc + col0
    gt1 = t_m1 > cv1
    nv1 = jnp.where(gt1, t_m1, cv1)
    ni1 = jnp.where(gt1, t_i1, ci1)
    if top1_only:
        return nv1, ni1, cv2
    t_i1_bcast = jax.lax.broadcast_in_dim(t_i1_loc, (BM, BN), [0])
    sim_no1 = jnp.where(cols_loc == t_i1_bcast, jnp.float32(-1e9), sim_m)
    t_m2 = jnp.max(sim_no1, axis=1)
    nv2 = jnp.where(
        gt1,
        jnp.where(cv1 > t_m2, cv1, t_m2),
        jnp.where(cv2 > t_m1, cv2, t_m1),
    )
    return nv1, ni1, nv2


def _fused_row_top2_tcgen05_or_wgmma(
    d1_16: jnp.ndarray,
    d2_16: jnp.ndarray,
    v2_bias: jnp.ndarray,
    *,
    mode: str,
    top1_only: bool = False,
    interpret: Any = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Zero-HBM TMA + ``tcgen05_mma``/``TMEM`` (Blackwell ``sm_100``) or ``wgmma`` (Hopper ``sm_90a``) row Top-2."""
    B1, D = d1_16.shape
    B2 = d2_16.shape[0]
    use_tcgen05 = mode == "tcgen05"
    BM = 128 if use_tcgen05 else 64
    BN = 128
    TK = 128 if D == 128 else 64
    k_iters = D // TK
    n_tiles = B2 // BN
    steps = min(2, n_tiles)

    swizzle = plgpu.find_swizzle(TK * 2 * 8)
    swizzle_elems = swizzle // 2
    transforms = (plgpu.TilingTransform((8, swizzle_elems)), plgpu.SwizzleTransform(swizzle))

    def kern(d1_g, d2_g, v2b_g, oi1_g, ov1_g, ov2_g, *scratch):
        mb = jax.lax.axis_index("mb")
        sl_m = pl.ds(mb * BM, BM)
        if use_tcgen05:
            a_smem, b_smem, v2_smem, oi1_s, ov1_s, ov2_s, acc_tmem, a_bar, b_bar, mma_bar = scratch
        else:
            a_smem, b_smem, v2_smem, oi1_s, ov1_s, ov2_s, a_bar, b_bar = scratch

        if k_iters == 1:
            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, :], a_smem.at[0], a_bar.at[0])
            plgpu.barrier_wait(a_bar.at[0])
            for pf in range(steps):
                sl_pf = pl.ds(pf * BN, BN)
                plgpu.copy_gmem_to_smem(d2_g.at[sl_pf, :], b_smem.at[pf], b_bar.at[pf])
                plgpu.copy_gmem_to_smem(v2b_g.at[sl_pf], v2_smem.at[pf], b_bar.at[pf])

        layout_2d = plgpu.Layout.TCGEN05 if use_tcgen05 else plgpu.Layout.WGMMA
        layout_row = layout_2d.reduce(1)
        layout_col = layout_2d.reduce(0)
        cols_loc = plgpu.broadcasted_iota(jnp.int32, (BM, BN), 1, layout=layout_2d)

        b1_v = plgpu.layout_cast(jnp.full((BM,), -1e9, dtype=jnp.float32), layout_row)
        b1_i = plgpu.layout_cast(jnp.zeros((BM,), dtype=jnp.int32), layout_row)
        b2_v = plgpu.layout_cast(jnp.full((BM,), -1e9, dtype=jnp.float32), layout_row)

        def n_body(nt, carry):
            cv1, ci1, cv2 = carry
            nt = nt.astype(jnp.int32)
            col0 = nt * jnp.int32(BN)
            sl_n = pl.ds(col0, BN)
            slot = jax.lax.rem(nt, jnp.int32(steps))

            if k_iters == 1:
                plgpu.barrier_wait(b_bar.at[slot])
                v2b = plgpu.load(v2_smem.at[slot], layout=layout_col)
                if use_tcgen05:
                    plgpu.tcgen05_mma(
                        acc_tmem, a_smem.at[0], b_smem.at[slot].transpose((1, 0)), accumulate=False
                    )
                    plgpu.tcgen05_commit_arrive(mma_bar)
                    plgpu.barrier_wait(mma_bar)
                    sim_tile = plgpu.async_load_tmem(acc_tmem)
                    plgpu.wait_load_tmem()
                else:
                    def _do_wgmma(acc_ref):
                        plgpu.wgmma(acc_ref, a_smem.at[0], b_smem.at[slot].transpose((1, 0)))
                        plgpu.wgmma_wait(0)
                        return acc_ref[...]

                    sim_tile = pl.run_scoped(_do_wgmma, plgpu.ACC((BM, BN), jnp.float32))

                # Proxy fence ensures generic SMEM read of v2_smem[slot] & MMA reads of b_smem[slot]
                # complete before async TMA refills the same SMEM slot for tile nt + steps.
                plgpu.commit_smem()
                next_nt = nt + jnp.int32(steps)

                @pl.when(next_nt < jnp.int32(n_tiles))
                def _prefetch_next():
                    sl_nx = pl.ds(next_nt * jnp.int32(BN), BN)
                    plgpu.copy_gmem_to_smem(d2_g.at[sl_nx, :], b_smem.at[slot], b_bar.at[slot])
                    plgpu.copy_gmem_to_smem(v2b_g.at[sl_nx], v2_smem.at[slot], b_bar.at[slot])
            else:
                plgpu.copy_gmem_to_smem(v2b_g.at[sl_n], v2_smem.at[0], b_bar.at[0])
                plgpu.barrier_wait(b_bar.at[0])
                v2b = plgpu.load(v2_smem.at[0], layout=layout_col)
                plgpu.commit_smem()
                if use_tcgen05:
                    def k_body_tc(ki, _):
                        ki = ki.astype(jnp.int32)
                        sl_k = pl.ds(ki * jnp.int32(TK), TK)
                        plgpu.copy_gmem_to_smem(d1_g.at[sl_m, sl_k], a_smem.at[0], a_bar.at[0])
                        plgpu.copy_gmem_to_smem(d2_g.at[sl_n, sl_k], b_smem.at[0], a_bar.at[0])
                        plgpu.barrier_wait(a_bar.at[0])
                        plgpu.tcgen05_mma(
                            acc_tmem,
                            a_smem.at[0],
                            b_smem.at[0].transpose((1, 0)),
                            accumulate=(ki > jnp.int32(0)),
                        )
                        plgpu.tcgen05_commit_arrive(mma_bar)
                        plgpu.barrier_wait(mma_bar)

                    jax.lax.fori_loop(jnp.int32(0), jnp.int32(k_iters), k_body_tc, None)
                    sim_tile = plgpu.async_load_tmem(acc_tmem)
                    plgpu.wait_load_tmem()
                else:
                    def _do_wgmma_k(acc_ref):
                        def k_body_wg(ki, _):
                            ki = ki.astype(jnp.int32)
                            sl_k = pl.ds(ki * jnp.int32(TK), TK)
                            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, sl_k], a_smem.at[0], a_bar.at[0])
                            plgpu.copy_gmem_to_smem(d2_g.at[sl_n, sl_k], b_smem.at[0], a_bar.at[0])
                            plgpu.barrier_wait(a_bar.at[0])
                            plgpu.wgmma(acc_ref, a_smem.at[0], b_smem.at[0].transpose((1, 0)))
                            plgpu.wgmma_wait(0)

                        jax.lax.fori_loop(jnp.int32(0), jnp.int32(k_iters), k_body_wg, None)
                        return acc_ref[...]

                    sim_tile = pl.run_scoped(_do_wgmma_k, plgpu.ACC((BM, BN), jnp.float32))

            return _online_top2_tile_update(
                sim_tile, v2b, cols_loc, col0, BN, cv1, ci1, cv2, top1_only=top1_only
            )

        fv1, fi1, fv2 = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), n_body, (b1_v, b1_i, b2_v))
        oi1_s[...] = fi1
        ov1_s[...] = fv1
        ov2_s[...] = fv2
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(oi1_s, oi1_g.at[sl_m])
        plgpu.copy_smem_to_gmem(ov1_s, ov1_g.at[sl_m])
        plgpu.copy_smem_to_gmem(ov2_s, ov2_g.at[sl_m])
        plgpu.wait_smem_to_gmem(0)

    a_arrivals = 1 if k_iters == 1 else 2
    b_arrivals = 2 if k_iters == 1 else 1
    scratch = [
        plgpu.SMEM((1, BM, TK), jnp.float16, transforms=transforms),
        plgpu.SMEM((steps, BN, TK), jnp.float16, transforms=transforms),
        plgpu.SMEM((steps, BN), jnp.float32),
        plgpu.SMEM((BM,), jnp.int32),
        plgpu.SMEM((BM,), jnp.float32),
        plgpu.SMEM((BM,), jnp.float32),
    ]
    if use_tcgen05:
        scratch.extend([
            plgpu.TMEM((BM, BN), jnp.float32),
            plgpu.Barrier(num_arrivals=a_arrivals, num_barriers=1),
            plgpu.Barrier(num_arrivals=b_arrivals, num_barriers=steps),
            plgpu.Barrier(num_arrivals=1, orders_tensor_core=True),
        ])
    else:
        scratch.extend([
            plgpu.Barrier(num_arrivals=a_arrivals, num_barriers=1),
            plgpu.Barrier(num_arrivals=b_arrivals, num_barriers=steps),
        ])

    return plgpu.kernel(
        kern,
        out_type=(
            jax.ShapeDtypeStruct((B1,), jnp.int32),
            jax.ShapeDtypeStruct((B1,), jnp.float32),
            jax.ShapeDtypeStruct((B1,), jnp.float32),
        ),
        grid=(B1 // BM,),
        grid_names=("mb",),
        scratch_types=tuple(scratch),
        compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup),
        interpret=interpret,
    )(d1_16, d2_16, v2_bias)


def _fused_row_top2_mma(
    d1_16: jnp.ndarray,
    d2_16: jnp.ndarray,
    v2_bias: jnp.ndarray,
    *,
    use_tma: bool,
    top1_only: bool = False,
    interpret: Any = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Zero-HBM ``plgpu.mma`` (``mma.sync.aligned.m16n8k16``) row Top-2 for Blackwell ``sm_120`` (G4) & ``sm_80/89``.

    - **Blackwell ``sm_120`` (``use_tma=True``, Colab G4 RTX PRO 6000 / RTX 5090)**:
      Uses ``BM=64, BN=64`` with hardware TMA + ``plgpu.Barrier`` double-buffering; for
      ``D == 128`` pins the full ``(64, 128)`` query tile in registers across all key tiles.
    - **Ampere/Ada ``sm_80``/``sm_89`` (``use_tma=False``, A100 / L4)**:
      Uses ``BM=128, BN=128`` (matching the 128-thread warpgroup ``cp.async`` and coalesced
      1D GMEM store alignment) with ``OOBFillMode.PROMISE_IN_BOUNDS``; for ``D == 128``
      keeps both ``(128, 64)`` query halves resident in SMEM across all key tiles.
    """
    B1, D = d1_16.shape
    B2 = d2_16.shape[0]
    BM = 64 if use_tma else 128
    BN = 64 if use_tma else 128
    TK = 64
    k_iters = D // TK
    n_tiles = B2 // BN
    steps = min(2, n_tiles) if (use_tma and D == 128) else 1

    swizzle = plgpu.find_swizzle(TK * 2 * 8)
    transforms = (plgpu.TilingTransform((8, swizzle // 2)), plgpu.SwizzleTransform(swizzle))
    lhs_lay = plgpu.Layout.MMA_LHS(jnp.float16, m_warps=4)
    rhs_lay = plgpu.Layout.MMA_RHS(jnp.float16, m_warps=4)
    acc_lay = plgpu.Layout.MMA_ACC(jnp.float16, m_warps=4)
    row_lay = acc_lay.reduce(1)
    col_lay = acc_lay.reduce(0)
    out_gmem_lay = plgpu.Layout.WG_STRIDED((128,), vec_size=1)
    oob = plgpu.OOBFillMode.PROMISE_IN_BOUNDS

    def _sync_smem() -> None:
        # plgpu.commit_smem() emits nvvm.fence.proxy.async.shared_cta (Hopper sm_90a+ only);
        # Ampere/Ada cp.async (use_tma=False) lives in the generic proxy and needs warpgroup_barrier().
        if use_tma or interpret is not None:
            plgpu.commit_smem()
        else:
            from jax.experimental.mosaic.gpu import utils as mgpu_utils

            plgpu.inline_mgpu(arg_types=(), return_type=None)(
                lambda _ctx: mgpu_utils.warpgroup_barrier()
            )()

    def kern(d1_g, d2_g, v2b_g, oi1_g, ov1_g, ov2_g, *scratch):
        mb = jax.lax.axis_index("mb")
        sl_m = pl.ds(mb * BM, BM)
        if use_tma:
            if D == 128:
                a_s, b0_s, b1_s, v2_s, oi1_s, ov1_s, ov2_s, a_bar, b_bar = scratch
            else:
                a_s, b0_s, v2_s, oi1_s, ov1_s, ov2_s, v2_bar, ab_bar = scratch
        else:
            if D == 128:
                a0_s, a1_s, b0_s, v2_s, oi1_s, ov1_s, ov2_s = scratch
            else:
                a_s, b0_s, v2_s, oi1_s, ov1_s, ov2_s = scratch

        cols_loc = plgpu.broadcasted_iota(jnp.int32, (BM, BN), 1, layout=acc_lay)
        b1_v = plgpu.layout_cast(jnp.full((BM,), -1e9, dtype=jnp.float32), row_lay)
        b1_i = plgpu.layout_cast(jnp.zeros((BM,), dtype=jnp.int32), row_lay)
        b2_v = plgpu.layout_cast(jnp.full((BM,), -1e9, dtype=jnp.float32), row_lay)

        if use_tma and D == 128:
            # Pin both 64-K halves of the query tile in registers once per CTA (32 regs/thread)
            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, pl.ds(0, 64)], a_s, a_bar)
            plgpu.barrier_wait(a_bar)
            a0_reg = plgpu.load(a_s, layout=lhs_lay)
            _sync_smem()
            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, pl.ds(64, 64)], a_s, a_bar)
            plgpu.barrier_wait(a_bar)
            a1_reg = plgpu.load(a_s, layout=lhs_lay)
            _sync_smem()
            for pf in range(steps):
                sl_pf = pl.ds(pf * BN, BN)
                plgpu.copy_gmem_to_smem(d2_g.at[sl_pf, pl.ds(0, 64)], b0_s.at[pf], b_bar.at[pf])
                plgpu.copy_gmem_to_smem(d2_g.at[sl_pf, pl.ds(64, 64)], b1_s.at[pf], b_bar.at[pf])
                plgpu.copy_gmem_to_smem(v2b_g.at[sl_pf], v2_s.at[pf], b_bar.at[pf])

            def n_body_tma128(nt, carry):
                cv1, ci1, cv2 = carry
                nt = nt.astype(jnp.int32)
                col0 = nt * jnp.int32(BN)
                slot = jax.lax.rem(nt, jnp.int32(steps))
                plgpu.barrier_wait(b_bar.at[slot])
                b0_reg = plgpu.load(b0_s.at[slot].transpose((1, 0)), layout=rhs_lay)
                b1_reg = plgpu.load(b1_s.at[slot].transpose((1, 0)), layout=rhs_lay)
                v2b = plgpu.load(v2_s.at[slot], layout=col_lay)
                _sync_smem()
                next_nt = nt + jnp.int32(steps)

                @pl.when(next_nt < jnp.int32(n_tiles))
                def _pf_next():
                    sl_nx = pl.ds(next_nt * jnp.int32(BN), BN)
                    plgpu.copy_gmem_to_smem(d2_g.at[sl_nx, pl.ds(0, 64)], b0_s.at[slot], b_bar.at[slot])
                    plgpu.copy_gmem_to_smem(d2_g.at[sl_nx, pl.ds(64, 64)], b1_s.at[slot], b_bar.at[slot])
                    plgpu.copy_gmem_to_smem(v2b_g.at[sl_nx], v2_s.at[slot], b_bar.at[slot])

                acc0 = plgpu.layout_cast(jnp.zeros((BM, BN), dtype=jnp.float32), acc_lay)
                acc1 = plgpu.mma(acc0, a0_reg, b0_reg)
                sim_tile = plgpu.mma(acc1, a1_reg, b1_reg)
                return _online_top2_tile_update(
                    sim_tile, v2b, cols_loc, col0, BN, cv1, ci1, cv2, top1_only=top1_only
                )

            fv1, fi1, fv2 = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), n_body_tma128, (b1_v, b1_i, b2_v))
        elif (not use_tma) and D == 128:
            # Keep both (128, 64) query halves resident in swizzled SMEM once per CTA
            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, pl.ds(0, 64)], a0_s, oob_mode=oob)
            plgpu.copy_gmem_to_smem(d1_g.at[sl_m, pl.ds(64, 64)], a1_s, oob_mode=oob)
            plgpu.wait_gmem_to_smem(0)
            _sync_smem()

            def n_body_cp128(nt, carry):
                cv1, ci1, cv2 = carry
                nt = nt.astype(jnp.int32)
                col0 = nt * jnp.int32(BN)
                sl_n = pl.ds(col0, BN)
                plgpu.copy_gmem_to_smem(d2_g.at[sl_n, pl.ds(0, 64)], b0_s, oob_mode=oob)
                plgpu.copy_gmem_to_smem(v2b_g.at[sl_n], v2_s, oob_mode=oob)
                plgpu.wait_gmem_to_smem(0)
                _sync_smem()
                a0_reg = plgpu.load(a0_s, layout=lhs_lay)
                b0_reg = plgpu.load(b0_s.transpose((1, 0)), layout=rhs_lay)
                v2b = plgpu.load(v2_s, layout=col_lay)
                _sync_smem()
                acc0 = plgpu.layout_cast(jnp.zeros((BM, BN), dtype=jnp.float32), acc_lay)
                acc1 = plgpu.mma(acc0, a0_reg, b0_reg)

                plgpu.copy_gmem_to_smem(d2_g.at[sl_n, pl.ds(64, 64)], b0_s, oob_mode=oob)
                plgpu.wait_gmem_to_smem(0)
                _sync_smem()
                a1_reg = plgpu.load(a1_s, layout=lhs_lay)
                b1_reg = plgpu.load(b0_s.transpose((1, 0)), layout=rhs_lay)
                _sync_smem()
                sim_tile = plgpu.mma(acc1, a1_reg, b1_reg)
                return _online_top2_tile_update(
                    sim_tile, v2b, cols_loc, col0, BN, cv1, ci1, cv2, top1_only=top1_only
                )

            fv1, fi1, fv2 = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), n_body_cp128, (b1_v, b1_i, b2_v))
        else:
            def n_body_gen(nt, carry):
                cv1, ci1, cv2 = carry
                nt = nt.astype(jnp.int32)
                col0 = nt * jnp.int32(BN)
                sl_n = pl.ds(col0, BN)
                if use_tma:
                    plgpu.copy_gmem_to_smem(v2b_g.at[sl_n], v2_s, v2_bar)
                    plgpu.barrier_wait(v2_bar)
                else:
                    plgpu.copy_gmem_to_smem(v2b_g.at[sl_n], v2_s, oob_mode=oob)
                    plgpu.wait_gmem_to_smem(0)
                    _sync_smem()
                v2b = plgpu.load(v2_s, layout=col_lay)
                _sync_smem()
                acc0 = plgpu.layout_cast(jnp.zeros((BM, BN), dtype=jnp.float32), acc_lay)

                def k_body(ki, acc):
                    ki = ki.astype(jnp.int32)
                    sl_k = pl.ds(ki * jnp.int32(TK), TK)
                    if use_tma:
                        plgpu.copy_gmem_to_smem(d1_g.at[sl_m, sl_k], a_s, ab_bar)
                        plgpu.copy_gmem_to_smem(d2_g.at[sl_n, sl_k], b0_s, ab_bar)
                        plgpu.barrier_wait(ab_bar)
                    else:
                        plgpu.copy_gmem_to_smem(d1_g.at[sl_m, sl_k], a_s, oob_mode=oob)
                        plgpu.copy_gmem_to_smem(d2_g.at[sl_n, sl_k], b0_s, oob_mode=oob)
                        plgpu.wait_gmem_to_smem(0)
                        _sync_smem()
                    a_reg = plgpu.load(a_s, layout=lhs_lay)
                    b_reg = plgpu.load(b0_s.transpose((1, 0)), layout=rhs_lay)
                    _sync_smem()
                    return plgpu.mma(acc, a_reg, b_reg)

                sim_tile = jax.lax.fori_loop(jnp.int32(0), jnp.int32(k_iters), k_body, acc0)
                return _online_top2_tile_update(
                    sim_tile, v2b, cols_loc, col0, BN, cv1, ci1, cv2, top1_only=top1_only
                )

            fv1, fi1, fv2 = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), n_body_gen, (b1_v, b1_i, b2_v))

        oi1_s[...] = fi1
        ov1_s[...] = fv1
        ov2_s[...] = fv2
        _sync_smem()
        if use_tma:
            plgpu.copy_smem_to_gmem(oi1_s, oi1_g.at[sl_m])
            plgpu.copy_smem_to_gmem(ov1_s, ov1_g.at[sl_m])
            plgpu.copy_smem_to_gmem(ov2_s, ov2_g.at[sl_m])
            plgpu.wait_smem_to_gmem(0)
        else:
            oi1_g[sl_m] = plgpu.load(oi1_s, layout=out_gmem_lay)
            ov1_g[sl_m] = plgpu.load(ov1_s, layout=out_gmem_lay)
            ov2_g[sl_m] = plgpu.load(ov2_s, layout=out_gmem_lay)

    if use_tma and D == 128:
        scratch = (
            plgpu.SMEM((BM, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((steps, BN, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((steps, BN, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((steps, BN), jnp.float32),
            plgpu.SMEM((BM,), jnp.int32),
            plgpu.SMEM((BM,), jnp.float32),
            plgpu.SMEM((BM,), jnp.float32),
            plgpu.Barrier(num_arrivals=1),
            plgpu.Barrier(num_arrivals=3, num_barriers=steps),
        )
    elif (not use_tma) and D == 128:
        scratch = (
            plgpu.SMEM((BM, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((BM, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((BN, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((BN,), jnp.float32),
            plgpu.SMEM((BM,), jnp.int32),
            plgpu.SMEM((BM,), jnp.float32),
            plgpu.SMEM((BM,), jnp.float32),
        )
    else:
        scratch_list = [
            plgpu.SMEM((BM, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((BN, TK), jnp.float16, transforms=transforms),
            plgpu.SMEM((BN,), jnp.float32),
            plgpu.SMEM((BM,), jnp.int32),
            plgpu.SMEM((BM,), jnp.float32),
            plgpu.SMEM((BM,), jnp.float32),
        ]
        if use_tma:
            scratch_list.extend([
                plgpu.Barrier(num_arrivals=1),
                plgpu.Barrier(num_arrivals=2),
            ])
        scratch = tuple(scratch_list)

    return plgpu.kernel(
        kern,
        out_type=(
            jax.ShapeDtypeStruct((B1,), jnp.int32),
            jax.ShapeDtypeStruct((B1,), jnp.float32),
            jax.ShapeDtypeStruct((B1,), jnp.float32),
        ),
        grid=(B1 // BM,),
        grid_names=("mb",),
        scratch_types=scratch,
        compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup),
        interpret=interpret,
    )(d1_16, d2_16, v2_bias)


def mosaic_match_descriptors_top2_tensorcore(
    desc1: jnp.ndarray,
    desc2: jnp.ndarray,
    valid1: jnp.ndarray,
    valid2: jnp.ndarray,
    *,
    cross_check: bool = True,
    arch_tier: Optional[str] = None,
    interpret: Any = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]]:
    """Zero-HBM fused Tensor Core + TMA Top-2 + mutual cross-check descriptor matcher.

    Eliminates the ``(B1, B2)`` similarity matrix in HBM by fusing the FP16 Tensor Core
    dot product with online row-wise Top-2 reduction in registers. Automatically dispatches
    by GPU architecture tier:
      - ``"blackwell_tcgen05"`` (``sm_100``/``sm_103`` B200/GB200): TMA + ``tcgen05_mma`` + ``TMEM``
      - ``"blackwell_sm120"`` (``sm_120`` Colab G4 RTX PRO 6000): TMA + ``plgpu.mma``
      - ``"hopper"`` (``sm_90a`` H100/H200): TMA + ``plgpu.wgmma`` + ``ACC``
      - ``"ampere_ada"`` (``sm_80``/``sm_89`` A100/L4): ``cp.async`` + ``plgpu.mma``

    Requires ``B1 % 128 == 0``, ``B2 % 128 == 0``, and ``D % 64 == 0``.
    """
    tier = arch_tier if arch_tier is not None else get_mosaic_gpu_arch_tier()
    d1_16 = jnp.where(valid1[:, None], desc1.astype(jnp.float16), jnp.float16(0.0))
    d2_16 = jnp.where(valid2[:, None], desc2.astype(jnp.float16), jnp.float16(0.0))
    v2_bias = jnp.where(valid2, jnp.float32(0.0), jnp.float32(-2.0))

    def _run_one(a_16, b_16, vb, *, top1_only: bool):
        if tier == "blackwell_tcgen05":
            return _fused_row_top2_tcgen05_or_wgmma(
                a_16, b_16, vb, mode="tcgen05", top1_only=top1_only, interpret=interpret
            )
        if tier == "hopper":
            return _fused_row_top2_tcgen05_or_wgmma(
                a_16, b_16, vb, mode="wgmma", top1_only=top1_only, interpret=interpret
            )
        if tier == "blackwell_sm120":
            return _fused_row_top2_mma(
                a_16, b_16, vb, use_tma=True, top1_only=top1_only, interpret=interpret
            )
        if tier == "ampere_ada":
            return _fused_row_top2_mma(
                a_16, b_16, vb, use_tma=False, top1_only=top1_only, interpret=interpret
            )
        raise ValueError(f"Unsupported Tensor Core Mosaic GPU arch tier: {tier!r}")

    nn12_raw, top1_raw, top2_raw = _run_one(d1_16, d2_16, v2_bias, top1_only=False)
    nn12 = jnp.where(valid1, nn12_raw, jnp.int32(0))
    top1_sim = jnp.where(valid1, top1_raw, jnp.float32(-2.0))
    top2_sim = jnp.where(valid1, top2_raw, jnp.float32(-2.0))

    nn21: Optional[jnp.ndarray] = None
    if cross_check:
        v1_bias = jnp.where(valid1, jnp.float32(0.0), jnp.float32(-2.0))
        nn21_raw, _t1_21, _t2_21 = _run_one(d2_16, d1_16, v1_bias, top1_only=True)
        nn21 = jnp.where(valid2, nn21_raw, jnp.int32(0))

    return nn12, top1_sim, top2_sim, nn21


def _pack_msac_points_tma(
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, int, int]:
    """Pad point pairs + mask to multiples of 128 and pack ``(n_tiles, 5, 128)`` TMA tiles."""
    x1_p, _ = _pad_zero_axis0(x1.astype(jnp.float32), 128)
    x2_p, _ = _pad_zero_axis0(x2.astype(jnp.float32), 128)
    m_p, _ = _pad_zero_axis0(valid_mask.astype(jnp.float32), 128)
    n_tiles = x1_p.shape[0] // 128
    steps = min(2, n_tiles)
    pts5 = jnp.stack(
        [
            x1_p[:, 0].reshape(n_tiles, 128),
            x1_p[:, 1].reshape(n_tiles, 128),
            x2_p[:, 0].reshape(n_tiles, 128),
            x2_p[:, 1].reshape(n_tiles, 128),
            m_p.reshape(n_tiles, 128),
        ],
        axis=1,
    )
    return pts5, m_p, n_tiles, steps


def _sampson_msac_tile_accum(
    f_mats,
    accs,
    px1,
    py1,
    px2,
    py2,
    mv,
    tsq,
):
    """Inline Pallas-traceable register-blocked Sampson MSAC accumulation over one 128-pt tile."""
    eps = jnp.float32(1e-24)
    new_accs = []
    for k, (f00, f01, f02, f10, f11, f12, f20, f21, f22) in enumerate(f_mats):
        fx0 = f00 * px1 + f01 * py1 + f02
        fx1 = f10 * px1 + f11 * py1 + f12
        fx2 = f20 * px1 + f21 * py1 + f22
        ft0 = f00 * px2 + f10 * py2 + f20
        ft1 = f01 * px2 + f11 * py2 + f21
        num = px2 * fx0 + py2 * fx1 + fx2
        den = fx0 * fx0 + fx1 * fx1 + ft0 * ft0 + ft1 * ft1
        den = jnp.where(den > eps, den, eps)
        err = (num * num) / den
        c = jnp.where(err < tsq, err, tsq) * mv
        new_accs.append(accs[k] + c)
    return tuple(new_accs)


def _homography_cofactor_inv_3x3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    """Inline Pallas-traceable 3x3 cofactor inverse returning ``(a..., i..., ok)``."""
    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    c10 = a02 * a21 - a01 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a01 * a20 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a02 * a10 - a00 * a12
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    ok = jnp.abs(det) > jnp.float32(1e-12)
    inv_det = jnp.where(
        ok, jnp.float32(1.0) / jnp.where(ok, det, jnp.float32(1.0)), jnp.float32(0.0)
    )
    i00, i01, i02 = c00 * inv_det, c10 * inv_det, c20 * inv_det
    i10, i11, i12 = c01 * inv_det, c11 * inv_det, c21 * inv_det
    i20, i21, i22 = c02 * inv_det, c12 * inv_det, c22 * inv_det
    return (
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        i00, i01, i02, i10, i11, i12, i20, i21, i22, ok,
    )


def _homography_msac_tile_accum(
    h_data,
    accs,
    px1,
    py1,
    px2,
    py2,
    mv,
    tsq,
):
    """Inline Pallas-traceable symmetric transfer MSAC accumulation over one 128-pt tile."""
    eps_w = jnp.float32(1e-9)
    one = jnp.float32(1.0)
    half = jnp.float32(0.5)
    new_accs = []
    for k, hd in enumerate(h_data):
        (
            a00, a01, a02, a10, a11, a12, a20, a21, a22,
            i00, i01, i02, i10, i11, i12, i20, i21, i22, _ok,
        ) = hd
        w1 = a20 * px1 + a21 * py1 + a22
        inv_w1 = one / jnp.where(jnp.abs(w1) > eps_w, w1, eps_w)
        dx1 = (a00 * px1 + a01 * py1 + a02) * inv_w1 - px2
        dy1 = (a10 * px1 + a11 * py1 + a12) * inv_w1 - py2
        ef = dx1 * dx1 + dy1 * dy1

        w2 = i20 * px2 + i21 * py2 + i22
        inv_w2 = one / jnp.where(jnp.abs(w2) > eps_w, w2, eps_w)
        dx2 = (i00 * px2 + i01 * py2 + i02) * inv_w2 - px1
        dy2 = (i10 * px2 + i11 * py2 + i12) * inv_w2 - py1
        eb = dx2 * dx2 + dy2 * dy2

        err = half * (ef + eb)
        c = jnp.where(err < tsq, err, tsq) * mv
        new_accs.append(accs[k] + c)
    return tuple(new_accs)


def mosaic_sampson_msac_scores_tma(
    Fs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
    *,
    interpret: Any = None,
) -> jnp.ndarray:
    """TMA double-buffered 8-hypothesis register-blocked Sampson MSAC kernel for Hopper/Blackwell.

    Streams packed ``(n_tiles, 5, 128)`` point tiles via hardware TMA ``copy_gmem_to_smem``
    into double-buffered SMEM and reuses each tile across 8 hypotheses in registers (halving
    point-stream traffic relative to the ``sm_75`` 4-hypothesis kernel).
    """
    B_H = 8
    tsq_f = jnp.asarray(thresh_sq, dtype=jnp.float32)

    Fs_p, orig_h = _pad_zero_axis0(Fs.astype(jnp.float32), B_H)
    pts5, _m_p, n_tiles, steps = _pack_msac_points_tma(x1, x2, valid_mask)
    H_p = Fs_p.shape[0]
    n_hb = H_p // B_H

    # Pack F (9 floats) + thresh_sq into 16-float (64-byte TMA-aligned) rows per hypothesis
    Fs_flat = Fs_p.reshape(H_p, 9)
    tsq_col = jnp.broadcast_to(tsq_f.reshape(1, 1), (H_p, 1))
    Fs_pad16 = jnp.concatenate([Fs_flat, tsq_col, jnp.zeros((H_p, 6), dtype=jnp.float32)], axis=1)

    def sampson_tma_kern(f_g, pts_g, out_g, f_s, pts_s, out_s, f_bar, pt_bar):
        hb = jax.lax.axis_index("hb")
        sl_h = pl.ds(hb * B_H, B_H)
        plgpu.copy_gmem_to_smem(f_g.at[sl_h, :], f_s, f_bar)
        for pf in range(steps):
            plgpu.copy_gmem_to_smem(pts_g.at[pf, :, :], pts_s.at[pf], pt_bar.at[pf])
        plgpu.barrier_wait(f_bar)

        tsq = f_s[0, 9]
        f_mats = tuple(
            (
                f_s[k, 0], f_s[k, 1], f_s[k, 2],
                f_s[k, 3], f_s[k, 4], f_s[k, 5],
                f_s[k, 6], f_s[k, 7], f_s[k, 8],
            )
            for k in range(B_H)
        )
        init_accs = tuple(jnp.zeros((128,), dtype=jnp.float32) for _ in range(B_H))

        def body(t, accs):
            t = t.astype(jnp.int32)
            slot = jax.lax.rem(t, jnp.int32(steps))
            plgpu.barrier_wait(pt_bar.at[slot])
            px1 = pts_s[slot, 0, :]
            py1 = pts_s[slot, 1, :]
            px2 = pts_s[slot, 2, :]
            py2 = pts_s[slot, 3, :]
            mv = pts_s[slot, 4, :]
            plgpu.commit_smem()
            next_t = t + jnp.int32(steps)

            @pl.when(next_t < jnp.int32(n_tiles))
            def _pf_pt():
                plgpu.copy_gmem_to_smem(pts_g.at[next_t, :, :], pts_s.at[slot], pt_bar.at[slot])

            return _sampson_msac_tile_accum(f_mats, accs, px1, py1, px2, py2, mv, tsq)

        final_accs = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), body, init_accs)
        for k in range(B_H):
            out_s[k] = jnp.sum(final_accs[k])
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(out_s, out_g.at[sl_h])
        plgpu.wait_smem_to_gmem(0)

    costs_p = plgpu.kernel(
        sampson_tma_kern,
        out_type=jax.ShapeDtypeStruct((H_p,), jnp.float32),
        grid=(n_hb,),
        grid_names=("hb",),
        scratch_types=(
            plgpu.SMEM((B_H, 16), jnp.float32),
            plgpu.SMEM((steps, 5, 128), jnp.float32),
            plgpu.SMEM((B_H,), jnp.float32),
            plgpu.Barrier(num_arrivals=1),
            plgpu.Barrier(num_arrivals=1, num_barriers=steps),
        ),
        compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup),
        interpret=interpret,
    )(Fs_pad16, pts5)
    return costs_p[:orig_h]


def mosaic_homography_msac_scores_tma(
    Hs: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    valid_mask: jnp.ndarray,
    thresh_sq: jnp.ndarray | float,
    *,
    interpret: Any = None,
) -> jnp.ndarray:
    """TMA double-buffered 4-hypothesis Homography symmetric transfer MSAC kernel for Hopper/Blackwell."""
    B_H = 4
    tsq_f = jnp.asarray(thresh_sq, dtype=jnp.float32)

    Hs_p, orig_h = _pad_zero_axis0(Hs.astype(jnp.float32), B_H)
    pts5, m_p, n_tiles, steps = _pack_msac_points_tma(x1, x2, valid_mask)
    H_p = Hs_p.shape[0]
    n_hb = H_p // B_H

    max_cost_f = jnp.sum(m_p) * jnp.minimum(tsq_f, jnp.float32(1e12))
    Hs_flat = Hs_p.reshape(H_p, 9)
    tsq_col = jnp.broadcast_to(tsq_f.reshape(1, 1), (H_p, 1))
    maxc_col = jnp.broadcast_to(max_cost_f.reshape(1, 1), (H_p, 1))
    Hs_pad16 = jnp.concatenate([Hs_flat, tsq_col, maxc_col, jnp.zeros((H_p, 5), dtype=jnp.float32)], axis=1)

    def homography_tma_kern(h_g, pts_g, out_g, h_s, pts_s, out_s, h_bar, pt_bar):
        hb = jax.lax.axis_index("hb")
        sl_h = pl.ds(hb * B_H, B_H)
        plgpu.copy_gmem_to_smem(h_g.at[sl_h, :], h_s, h_bar)
        for pf in range(steps):
            plgpu.copy_gmem_to_smem(pts_g.at[pf, :, :], pts_s.at[pf], pt_bar.at[pf])
        plgpu.barrier_wait(h_bar)

        tsq = h_s[0, 9]
        max_cost = h_s[0, 10]
        h_data = tuple(
            _homography_cofactor_inv_3x3(
                h_s[k, 0], h_s[k, 1], h_s[k, 2],
                h_s[k, 3], h_s[k, 4], h_s[k, 5],
                h_s[k, 6], h_s[k, 7], h_s[k, 8],
            )
            for k in range(B_H)
        )
        init_accs = tuple(jnp.zeros((128,), dtype=jnp.float32) for _ in range(B_H))

        def body(t, accs):
            t = t.astype(jnp.int32)
            slot = jax.lax.rem(t, jnp.int32(steps))
            plgpu.barrier_wait(pt_bar.at[slot])
            px1 = pts_s[slot, 0, :]
            py1 = pts_s[slot, 1, :]
            px2 = pts_s[slot, 2, :]
            py2 = pts_s[slot, 3, :]
            mv = pts_s[slot, 4, :]
            plgpu.commit_smem()
            next_t = t + jnp.int32(steps)

            @pl.when(next_t < jnp.int32(n_tiles))
            def _pf_pt():
                plgpu.copy_gmem_to_smem(pts_g.at[next_t, :, :], pts_s.at[slot], pt_bar.at[slot])

            return _homography_msac_tile_accum(h_data, accs, px1, py1, px2, py2, mv, tsq)

        final_accs = jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_tiles), body, init_accs)
        for k in range(B_H):
            ok_k = h_data[k][-1]
            out_s[k] = jnp.where(ok_k, jnp.sum(final_accs[k]), max_cost)
        plgpu.commit_smem()
        plgpu.copy_smem_to_gmem(out_s, out_g.at[sl_h])
        plgpu.wait_smem_to_gmem(0)

    costs_p = plgpu.kernel(
        homography_tma_kern,
        out_type=jax.ShapeDtypeStruct((H_p,), jnp.float32),
        grid=(n_hb,),
        grid_names=("hb",),
        scratch_types=(
            plgpu.SMEM((B_H, 16), jnp.float32),
            plgpu.SMEM((steps, 5, 128), jnp.float32),
            plgpu.SMEM((B_H,), jnp.float32),
            plgpu.Barrier(num_arrivals=1),
            plgpu.Barrier(num_arrivals=1, num_barriers=steps),
        ),
        compiler_params=plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Warpgroup),
        interpret=interpret,
    )(Hs_pad16, pts5)
    return costs_p[:orig_h]

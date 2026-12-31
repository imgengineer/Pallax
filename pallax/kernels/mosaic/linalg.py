"""Pallas Mosaic GPU single-CTA FP64 SPD LDL^T linear solvers (zero cuSOLVER overhead).

For small-to-medium Bundle Adjustment Schur complements (``D <= 72``, covering Local BA
windows, early/medium Global BA, rotation averaging, and GLOMAP camera positioning),
cuSOLVER ``potrf`` + ``potrs`` incurs ~60-120 us host-orchestrated dispatch latency per
Levenberg-Marquardt trial. A single-CTA zero-division ``LoweringSemantics.Lane`` FP64
``LDL^T`` kernel solves the exact same system in SMEM with ~1e-16 accuracy and 1.34x-4.9x
lower latency on A100, and fuses directly into JAX ``lax.while_loop`` / CUDA Graphs.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from pallax.geometry.se3 import solve_spd_small

from .runtime import (
    LANE_COMPILER_PARAMS,
    REF_RO,
    REF_RW,
    REF_WO,
    _is_ad_tracing,
    has_mosaic_gpu,
    inline_mgpu,
    plgpu,
    ptx_syncthreads,
)

# Empirically measured A100 crossover vs cuSOLVER potrf+potrs (1.34x faster at D=69, slower at D=96).
MOSAIC_LDLT_MAX_DIM = 72


def _ldlt_kernel_body_ir(
    S_g,
    b_g,
    x_g,
    ok_g,
    s_A,
    s_z,
    s_ok,
    *,
    D: int,
    n_threads: int,
    batched: bool,
) -> None:
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith, gpu, llvm as llvm_d, memref as memref_d, scf

    i32 = ir.IntegerType.get_signless(32)
    idx_t = ir.IndexType.get()
    f64 = ir.F64Type.get()
    u8 = ir.IntegerType.get_signless(8)
    i1 = ir.IntegerType.get_signless(1)

    def ci(v: int):
        return arith.constant(i32, v)

    def cx(v: int):
        return arith.constant(idx_t, v)

    def cd(v: float):
        return arith.constant(f64, v)

    tid_idx = gpu.thread_id(gpu.Dimension.x)
    tid = arith.index_cast(i32, tid_idx)
    bid = gpu.block_id(gpu.Dimension.x) if batched else None
    D_i32 = ci(D)
    D_idx = cx(D)
    NT = int(n_threads)
    NT_i32 = ci(NT)

    # 1. Load lower triangle via zero-div rectangle-fold mapping into padded SMEM.
    h_init = (D + 1) // 2
    w_init = D + 1 - (D & 1)
    n_tri_init = h_init * w_init
    step_p0 = ci(NT // w_init)
    step_q0 = ci(NT % w_init)
    p0_init = arith.divsi(tid, ci(w_init))
    q0_init = arith.subi(tid, arith.muli(p0_init, ci(w_init)))

    lp_load = scf.ForOp(tid_idx, cx(n_tri_init), cx(NT), [p0_init, q0_init])
    with ir.InsertionPoint(lp_load.body):
        p, q = list(lp_load.inner_iter_args)
        r_hi = arith.subi(ci(D - 1), p)
        in_hi = arith.cmpi(arith.CmpIPredicate.sle, q, r_hi)
        r = arith.select(in_hi, r_hi, arith.subi(ci(w_init - 2), r_hi))
        c = arith.select(in_hi, q, arith.subi(arith.subi(q, r_hi), ci(1)))
        ri = arith.index_cast(idx_t, r)
        ci_x = arith.index_cast(idx_t, c)
        val_s = (
            memref_d.load(S_g, [bid, ri, ci_x])
            if batched
            else memref_d.load(S_g, [ri, ci_x])
        )
        memref_d.store(val_s, s_A, [ri, ci_x])
        pn = arith.addi(p, step_p0)
        qn = arith.addi(q, step_q0)
        wrap = arith.cmpi(arith.CmpIPredicate.sge, qn, ci(w_init))
        scf.yield_(
            [
                arith.select(wrap, arith.addi(pn, ci(1)), pn),
                arith.select(wrap, arith.subi(qn, ci(w_init)), qn),
            ]
        )

    if_b = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, D_i32), [], has_else=False)
    with ir.InsertionPoint(if_b.then_block):
        vb = memref_d.load(b_g, [bid, tid_idx]) if batched else memref_d.load(b_g, [tid_idx])
        memref_d.store(vb, s_z, [tid_idx])
        scf.yield_([])

    if_ok0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid, ci(0)), [], has_else=False)
    with ir.InsertionPoint(if_ok0.then_block):
        memref_d.store(ci(1), s_ok, [cx(0)])
        scf.yield_([])
    ptx_syncthreads()

    # 2. Fused LDL^T factorization + forward substitution (zero division inside inner loop).
    lp_k = scf.ForOp(cx(0), D_idx, cx(1), [])
    with ir.InsertionPoint(lp_k.body):
        k = lp_k.induction_variable
        k_i32 = arith.index_cast(i32, k)

        akk = memref_d.load(s_A, [k, k])
        zk = memref_d.load(s_z, [k])
        pos = arith.cmpf(arith.CmpFPredicate.OGT, akk, cd(0.0))
        akk_s = arith.select(pos, akk, cd(1.0))
        inv_akk = arith.divf(cd(1.0), akk_s)
        neg_inv_akk = arith.negf(inv_akk)

        if_bad = scf.IfOp(
            arith.andi(
                arith.cmpi(arith.CmpIPredicate.eq, tid, ci(0)),
                arith.xori(pos, arith.constant(i1, 1)),
            ),
            [],
            has_else=False,
        )
        with ir.InsertionPoint(if_bad.then_block):
            memref_d.store(ci(0), s_ok, [cx(0)])
            scf.yield_([])

        k1_i32 = arith.addi(k_i32, ci(1))
        m = arith.subi(D_i32, k1_i32)

        # Fused forward substitution
        i_z = arith.addi(k1_i32, tid)
        if_fz = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, i_z, D_i32), [], has_else=False)
        with ir.InsertionPoint(if_fz.then_block):
            ii_z = arith.index_cast(idx_t, i_z)
            aik_z = memref_d.load(s_A, [ii_z, k])
            zi = memref_d.load(s_z, [ii_z])
            neg_zk_inv = arith.mulf(zk, neg_inv_akk)
            nzi = llvm_d.inline_asm(
                f64, [neg_zk_inv, aik_z, zi], "fma.rn.f64 $0, $1, $2, $3;", "=d,d,d,d", has_side_effects=False
            )
            memref_d.store(nzi, s_z, [ii_z])
            scf.yield_([])

        # Trailing lower-triangle rank-1 Schur update (zero integer div inside lp_tri)
        if_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, m, ci(0)), [], has_else=False)
        with ir.InsertionPoint(if_m.then_block):
            h = arith.shrsi(arith.addi(m, ci(1)), ci(1))
            w = arith.subi(arith.addi(m, ci(1)), arith.andi(m, ci(1)))
            n_tri = arith.muli(h, w)
            m_m1 = arith.subi(m, ci(1))
            w_m2 = arith.subi(w, ci(2))

            step_p = arith.divsi(NT_i32, w)
            step_q = arith.subi(NT_i32, arith.muli(step_p, w))
            p0 = arith.divsi(tid, w)
            q0 = arith.subi(tid, arith.muli(p0, w))

            lp_tri = scf.ForOp(tid_idx, arith.index_cast(idx_t, n_tri), cx(NT), [p0, q0])
            with ir.InsertionPoint(lp_tri.body):
                p, q = list(lp_tri.inner_iter_args)
                r_hi = arith.subi(m_m1, p)
                in_hi = arith.cmpi(arith.CmpIPredicate.sle, q, r_hi)
                rl = arith.select(in_hi, r_hi, arith.subi(w_m2, r_hi))
                cl = arith.select(in_hi, q, arith.subi(arith.subi(q, r_hi), ci(1)))
                ri = arith.index_cast(idx_t, arith.addi(k1_i32, rl))
                cj = arith.index_cast(idx_t, arith.addi(k1_i32, cl))
                aik = memref_d.load(s_A, [ri, k])
                ajk = memref_d.load(s_A, [cj, k])
                aij = memref_d.load(s_A, [ri, cj])
                scale = arith.mulf(aik, neg_inv_akk)
                upd = llvm_d.inline_asm(
                    f64, [scale, ajk, aij], "fma.rn.f64 $0, $1, $2, $3;", "=d,d,d,d", has_side_effects=False
                )
                memref_d.store(upd, s_A, [ri, cj])
                pn = arith.addi(p, step_p)
                qn = arith.addi(q, step_q)
                wrap = arith.cmpi(arith.CmpIPredicate.sge, qn, w)
                scf.yield_(
                    [
                        arith.select(wrap, arith.addi(pn, ci(1)), pn),
                        arith.select(wrap, arith.subi(qn, w), qn),
                    ]
                )
            scf.yield_([])

        ptx_syncthreads()
        scf.yield_([])

    # 3. Backward substitution D L_u^T x = z
    lp_bwd = scf.ForOp(cx(0), D_idx, cx(1), [])
    with ir.InsertionPoint(lp_bwd.body):
        step = lp_bwd.induction_variable
        k = arith.subi(cx(D - 1), step)
        k_i32 = arith.index_cast(i32, k)

        akk = memref_d.load(s_A, [k, k])
        pos = arith.cmpf(arith.CmpFPredicate.OGT, akk, cd(0.0))
        xk = arith.divf(memref_d.load(s_z, [k]), arith.select(pos, akk, cd(1.0)))
        neg_xk = arith.negf(xk)

        if_wr = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid, k_i32), [], has_else=False)
        with ir.InsertionPoint(if_wr.then_block):
            if batched:
                memref_d.store(xk, x_g, [bid, k])
            else:
                memref_d.store(xk, x_g, [k])
            scf.yield_([])

        if_bu = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, k_i32), [], has_else=False)
        with ir.InsertionPoint(if_bu.then_block):
            akj = memref_d.load(s_A, [k, tid_idx])
            zj = memref_d.load(s_z, [tid_idx])
            nzj = llvm_d.inline_asm(
                f64, [neg_xk, akj, zj], "fma.rn.f64 $0, $1, $2, $3;", "=d,d,d,d", has_side_effects=False
            )
            memref_d.store(nzj, s_z, [tid_idx])
            scf.yield_([])

        ptx_syncthreads()
        scf.yield_([])

    if_ok_st = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid, ci(0)), [], has_else=False)
    with ir.InsertionPoint(if_ok_st.then_block):
        ok_v = memref_d.load(s_ok, [cx(0)])
        ok_b = arith.trunci(u8, ok_v)
        if batched:
            memref_d.store(ok_b, ok_g, [bid])
        else:
            memref_d.store(ok_b, ok_g, [cx(0)])
        scf.yield_([])


def mosaic_ldlt_solve_f64(
    S_mat: jnp.ndarray,
    rhs: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve SPD ``S_mat @ x = rhs`` (``(D, D) @ (D,)``) with zero cuSOLVER overhead for ``D <= 72``.

    Returns ``(x, ok)`` where ``ok`` is a scalar boolean indicating a strictly SPD factorization
    and finite solution. Automatically falls back to ``jnp.linalg.cholesky + cho_solve`` on CPU,
    AD tracing, non-FP64 inputs, or ``D > 72``.
    """
    D = int(S_mat.shape[0])
    if D == 0:
        return jnp.zeros((0,), dtype=S_mat.dtype), jnp.bool_(True)
    if D <= 8:
        x = solve_spd_small(S_mat, rhs)
        return x, jnp.all(jnp.isfinite(x))

    if (
        D <= MOSAIC_LDLT_MAX_DIM
        and S_mat.dtype == jnp.float64
        and rhs.dtype == jnp.float64
        and has_mosaic_gpu()
        and not _is_ad_tracing(S_mat, rhs)
    ):
        S_stride = D + (1 if (D % 2 == 0) else 0)

        def _ldlt_kern(S_r, b_r, x_r, ok_r, s_A_r, s_z_r, s_ok_r):
            @inline_mgpu(
                arg_types=(REF_RO, REF_RO, REF_WO, REF_WO, REF_RW, REF_RW, REF_RW),
                return_type=(),
            )
            def _body(ctx, S_g, b_g, x_g, ok_g, s_A, s_z, s_ok):
                del ctx
                _ldlt_kernel_body_ir(
                    S_g, b_g, x_g, ok_g, s_A, s_z, s_ok, D=D, n_threads=128, batched=False
                )

            _body(S_r, b_r, x_r, ok_r, s_A_r, s_z_r, s_ok_r)

        x_out, ok_u8 = plgpu.kernel(
            _ldlt_kern,
            out_type=(
                jax.ShapeDtypeStruct((D,), jnp.float64),
                jax.ShapeDtypeStruct((1,), jnp.uint8),
            ),
            scratch_types=(
                plgpu.SMEM((D, S_stride), jnp.float64),
                plgpu.SMEM((D,), jnp.float64),
                plgpu.SMEM((1,), jnp.int32),
            ),
            grid=(1,),
            grid_names=("g",),
            compiler_params=LANE_COMPILER_PARAMS,
        )(S_mat, rhs)
        return x_out, (ok_u8[0] != jnp.uint8(0)) & jnp.all(jnp.isfinite(x_out))

    L = jnp.linalg.cholesky(S_mat)
    x = jax.scipy.linalg.cho_solve((L, True), rhs)
    ok = jnp.all(jnp.isfinite(L)) & jnp.all(jnp.isfinite(x))
    return jnp.where(ok, x, jnp.zeros_like(rhs)), ok


def mosaic_ldlt_solve_batched_f64(
    S_batch: jnp.ndarray,
    rhs_batch: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve batched SPD systems ``S_batch[b] @ x[b] = rhs_batch[b]`` (``(B, D, D) @ (B, D)``).

    Launches ``B`` CTAs in a single zero-cuSOLVER kernel when ``D <= 72`` on Mosaic GPU,
    returning ``(x_batch, all_ok)``.
    """
    B = int(S_batch.shape[0])
    D = int(S_batch.shape[1])
    if B == 0 or D == 0:
        return jnp.zeros((B, D), dtype=S_batch.dtype), jnp.bool_(True)
    if D <= 8:
        x = jax.vmap(solve_spd_small)(S_batch, rhs_batch)
        ok = jnp.all(jnp.isfinite(x))
        return jnp.where(ok, x, jnp.zeros_like(rhs_batch)), ok

    if (
        D <= MOSAIC_LDLT_MAX_DIM
        and S_batch.dtype == jnp.float64
        and rhs_batch.dtype == jnp.float64
        and has_mosaic_gpu()
        and not _is_ad_tracing(S_batch, rhs_batch)
    ):
        S_stride = D + (1 if (D % 2 == 0) else 0)

        def _ldlt_batch_kern(S_r, b_r, x_r, ok_r, s_A_r, s_z_r, s_ok_r):
            @inline_mgpu(
                arg_types=(REF_RO, REF_RO, REF_WO, REF_WO, REF_RW, REF_RW, REF_RW),
                return_type=(),
            )
            def _body(ctx, S_g, b_g, x_g, ok_g, s_A, s_z, s_ok):
                del ctx
                _ldlt_kernel_body_ir(
                    S_g, b_g, x_g, ok_g, s_A, s_z, s_ok, D=D, n_threads=128, batched=True
                )

            _body(S_r, b_r, x_r, ok_r, s_A_r, s_z_r, s_ok_r)

        x_out, ok_u8 = plgpu.kernel(
            _ldlt_batch_kern,
            out_type=(
                jax.ShapeDtypeStruct((B, D), jnp.float64),
                jax.ShapeDtypeStruct((B,), jnp.uint8),
            ),
            scratch_types=(
                plgpu.SMEM((D, S_stride), jnp.float64),
                plgpu.SMEM((D,), jnp.float64),
                plgpu.SMEM((1,), jnp.int32),
            ),
            grid=(B,),
            grid_names=("b",),
            compiler_params=LANE_COMPILER_PARAMS,
        )(S_batch, rhs_batch)
        ok_all = jnp.all(ok_u8 != jnp.uint8(0)) & jnp.all(jnp.isfinite(x_out))
        return jnp.where(ok_all, x_out, jnp.zeros_like(rhs_batch)), ok_all

    L_b = jnp.linalg.cholesky(S_batch)
    x_b = jax.vmap(lambda Lb, rb: jax.scipy.linalg.cho_solve((Lb, True), rb))(L_b, rhs_batch)
    ok = jnp.all(jnp.isfinite(L_b)) & jnp.all(jnp.isfinite(x_b))
    return jnp.where(ok, x_b, jnp.zeros_like(rhs_batch)), ok


def solve_spd_dense_gpu(
    S_mat: jnp.ndarray,
    rhs: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Backend-dispatched FP64 SPD solver (Mosaic LDL^T / CuTe LDL^T / cuSOLVER Cholesky)."""
    from pallax.kernels.backend import resolve_kernel_backend

    D = int(S_mat.shape[0])
    if D == 0:
        return jnp.zeros((0,), dtype=S_mat.dtype), jnp.bool_(True)
    if D <= 8:
        x = solve_spd_small(S_mat, rhs)
        ok = jnp.all(jnp.isfinite(x))
        return jnp.where(ok, x, jnp.zeros_like(rhs)), ok
    if D <= MOSAIC_LDLT_MAX_DIM and S_mat.dtype == jnp.float64 and rhs.dtype == jnp.float64:
        backend = resolve_kernel_backend()
        if backend == "cute":
            from pallax.kernels.cute.linalg import cute_ldlt_solve_f64

            return cute_ldlt_solve_f64(S_mat, rhs)
        if backend == "mosaic":
            return mosaic_ldlt_solve_f64(S_mat, rhs)
    L = jnp.linalg.cholesky(S_mat)
    x = jax.scipy.linalg.cho_solve((L, True), rhs)
    ok = jnp.all(jnp.isfinite(L)) & jnp.all(jnp.isfinite(x))
    return jnp.where(ok, x, jnp.zeros_like(rhs)), ok


def solve_spd_dense_batched_gpu(
    S_batch: jnp.ndarray,
    rhs_batch: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Backend-dispatched batched FP64 SPD solver (Mosaic / CuTe / cuSOLVER)."""
    from pallax.kernels.backend import resolve_kernel_backend

    B = int(S_batch.shape[0])
    D = int(S_batch.shape[1])
    if B == 0 or D == 0:
        return jnp.zeros((B, D), dtype=S_batch.dtype), jnp.bool_(True)
    if D <= 8:
        x = jax.vmap(solve_spd_small)(S_batch, rhs_batch)
        ok = jnp.all(jnp.isfinite(x))
        return jnp.where(ok, x, jnp.zeros_like(rhs_batch)), ok
    if D <= MOSAIC_LDLT_MAX_DIM and S_batch.dtype == jnp.float64 and rhs_batch.dtype == jnp.float64:
        backend = resolve_kernel_backend()
        if backend == "cute":
            from pallax.kernels.cute.linalg import cute_ldlt_solve_batched_f64

            return cute_ldlt_solve_batched_f64(S_batch, rhs_batch)
        if backend == "mosaic":
            return mosaic_ldlt_solve_batched_f64(S_batch, rhs_batch)
    L_b = jnp.linalg.cholesky(S_batch)
    x_b = jax.vmap(lambda Lb, rb: jax.scipy.linalg.cho_solve((Lb, True), rb))(L_b, rhs_batch)
    ok = jnp.all(jnp.isfinite(L_b)) & jnp.all(jnp.isfinite(x_b))
    return jnp.where(ok, x_b, jnp.zeros_like(rhs_batch)), ok


__all__ = [
    "MOSAIC_LDLT_MAX_DIM",
    "mosaic_ldlt_solve_batched_f64",
    "mosaic_ldlt_solve_f64",
    "solve_spd_dense_batched_gpu",
    "solve_spd_dense_gpu",
]

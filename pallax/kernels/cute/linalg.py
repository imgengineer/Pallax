"""NVIDIA CuTe DSL single-CTA FP64 SPD LDL^T linear solvers (zero cuSOLVER overhead).

Symmetric counterpart to :mod:`pallax.kernels.mosaic.linalg` for ``PALLAX_KERNEL_BACKEND=cute``.
Solves single ``(D, D) @ (D,)`` and batched ``(B, D, D) @ (B, D)`` FP64 SPD systems for
``D <= 72`` in shared memory with zero inner-loop division and machine-epsilon (~1e-16)
accuracy, falling back to ``jnp.linalg.cholesky + cho_solve`` on CPU, AD, or ``D > 72``.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from pallax.geometry.se3 import solve_spd_small

from .runtime import (
    _HAS_CUTE_IMPORT,
    _is_ad_tracing,
    cmem,
    cuda,
    cute,
    cute_call,
    cutlass,
    has_cute_dsl,
)

CUTE_LDLT_MAX_DIM = 72

if _HAS_CUTE_IMPORT:
    _LDLT_NT = 128

    @cute.kernel
    def _cute_ldlt_f64_kernel(
        g_S: cute.Tensor,
        g_b: cute.Tensor,
        g_x: cute.Tensor,
        g_ok: cute.Tensor,
        D: cutlass.Constexpr[int],
        S_stride: cutlass.Constexpr[int],
        batched: cutlass.Constexpr[bool],
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()

        smem = cmem.SmemAllocator()
        s_A = smem.allocate_tensor(
            cutlass.Float64,
            cute.make_layout((D, S_stride), stride=(S_stride, 1)),
            byte_alignment=16,
        )
        s_z = smem.allocate_tensor(
            cutlass.Float64,
            cute.make_layout((D,), stride=(1,)),
            byte_alignment=16,
        )
        s_ok = smem.allocate_tensor(
            cutlass.Int32,
            cute.make_layout((1,), stride=(1,)),
            byte_alignment=16,
        )

        # 1. Load lower triangle into bank-conflict-free padded SMEM via rectangle-fold mapping.
        h_init = (D + 1) // 2
        w_init = D + 1 - (D & 1)
        n_tri_init = h_init * w_init
        step_p0 = _LDLT_NT // w_init
        step_q0 = _LDLT_NT % w_init
        p = tid // w_init
        q = tid - p * w_init
        idx = tid
        while idx < n_tri_init:
            r_hi = (D - 1) - p
            in_hi = q <= r_hi
            r = r_hi if in_hi else (w_init - 2) - r_hi
            c = q if in_hi else q - r_hi - 1
            if cutlass.const_expr(batched):
                s_A[r, c] = g_S[bid, r, c]
            else:
                s_A[r, c] = g_S[r, c]
            p = p + step_p0
            q = q + step_q0
            if q >= w_init:
                p = p + 1
                q = q - w_init
            idx = idx + _LDLT_NT

        if tid < D:
            if cutlass.const_expr(batched):
                s_z[tid] = g_b[bid, tid]
            else:
                s_z[tid] = g_b[tid]
        if tid == 0:
            s_ok[0] = cutlass.Int32(1)
        cute.arch.barrier()

        # 2. Fused LDL^T factorization + forward substitution (zero division inside inner loop).
        zero_f = cutlass.Float64(0.0)
        one_f = cutlass.Float64(1.0)
        k = cutlass.Int32(0)
        while k < D:
            akk = s_A[k, k]
            zk = s_z[k]
            pos = akk > zero_f
            akk_s = akk if pos else one_f
            inv_akk = one_f / akk_s
            neg_inv_akk = -inv_akk

            if tid == 0 and (not pos):
                s_ok[0] = cutlass.Int32(0)

            k1 = k + 1
            m = D - k1

            i_z = k1 + tid
            if i_z < D:
                s_z[i_z] = s_z[i_z] + (zk * neg_inv_akk) * s_A[i_z, k]

            if m > 0:
                h = (m + 1) >> 1
                w = (m + 1) - (m & 1)
                n_tri = h * w
                m_m1 = m - 1
                w_m2 = w - 2

                step_p = _LDLT_NT // w
                step_q = _LDLT_NT - step_p * w
                p_t = tid // w
                q_t = tid - p_t * w
                t_idx = tid
                while t_idx < n_tri:
                    r_hi_t = m_m1 - p_t
                    in_hi_t = q_t <= r_hi_t
                    rl = r_hi_t if in_hi_t else w_m2 - r_hi_t
                    cl = q_t if in_hi_t else q_t - r_hi_t - 1
                    ri = k1 + rl
                    cj = k1 + cl
                    s_A[ri, cj] = s_A[ri, cj] + (s_A[ri, k] * neg_inv_akk) * s_A[cj, k]
                    p_t = p_t + step_p
                    q_t = q_t + step_q
                    if q_t >= w:
                        p_t = p_t + 1
                        q_t = q_t - w
                    t_idx = t_idx + _LDLT_NT

            cute.arch.barrier()
            k = k + 1

        # 3. Backward substitution D L_u^T x = z
        step = cutlass.Int32(0)
        while step < D:
            kb = (D - 1) - step
            akk = s_A[kb, kb]
            akk_s = akk if (akk > zero_f) else one_f
            xk = s_z[kb] / akk_s
            neg_xk = -xk
            if tid == kb:
                if cutlass.const_expr(batched):
                    g_x[bid, kb] = xk
                else:
                    g_x[kb] = xk
            if tid < kb:
                s_z[tid] = s_z[tid] + neg_xk * s_A[kb, tid]
            cute.arch.barrier()
            step = step + 1

        if tid == 0:
            if cutlass.const_expr(batched):
                g_ok[bid] = cutlass.Uint8(s_ok[0])
            else:
                g_ok[0] = cutlass.Uint8(s_ok[0])

    @cute.jit
    def _launch_cute_ldlt_f64(
        stream: cuda.CUstream,
        g_S: cute.Tensor,
        g_b: cute.Tensor,
        g_x: cute.Tensor,
        g_ok: cute.Tensor,
        *,
        D: cutlass.Constexpr[int],
        S_stride: cutlass.Constexpr[int],
        B: cutlass.Constexpr[int],
        batched: cutlass.Constexpr[bool],
    ):
        _cute_ldlt_f64_kernel(g_S, g_b, g_x, g_ok, D, S_stride, batched).launch(
            grid=(B, 1, 1),
            block=(_LDLT_NT, 1, 1),
            stream=stream,
        )


def cute_ldlt_solve_f64(
    S_mat: jnp.ndarray,
    rhs: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve FP64 SPD ``S_mat @ x = rhs`` (``D <= 72``) in a single CuTe DSL CTA."""
    D = int(S_mat.shape[0])
    if D == 0:
        return jnp.zeros((0,), dtype=S_mat.dtype), jnp.bool_(True)
    if D <= 8:
        x = solve_spd_small(S_mat, rhs)
        return x, jnp.all(jnp.isfinite(x))

    if (
        D <= CUTE_LDLT_MAX_DIM
        and S_mat.dtype == jnp.float64
        and rhs.dtype == jnp.float64
        and has_cute_dsl()
        and not _is_ad_tracing(S_mat, rhs)
    ):
        S_stride = D + (1 if (D % 2 == 0) else 0)
        x_out, ok_u8 = cute_call(
            _launch_cute_ldlt_f64,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((D,), jnp.float64),
                jax.ShapeDtypeStruct((1,), jnp.uint8),
            ),
            D=D,
            S_stride=S_stride,
            B=1,
            batched=False,
        )(S_mat, rhs)
        return x_out, (ok_u8[0] != jnp.uint8(0)) & jnp.all(jnp.isfinite(x_out))

    L = jnp.linalg.cholesky(S_mat)
    x = jax.scipy.linalg.cho_solve((L, True), rhs)
    ok = jnp.all(jnp.isfinite(L)) & jnp.all(jnp.isfinite(x))
    return x, ok


def cute_ldlt_solve_batched_f64(
    S_batch: jnp.ndarray,
    rhs_batch: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Solve batched FP64 SPD ``S_batch[b] @ x[b] = rhs_batch[b]`` (``D <= 72``) in CuTe DSL."""
    B = int(S_batch.shape[0])
    D = int(S_batch.shape[1])
    if B == 0 or D == 0:
        return jnp.zeros((B, D), dtype=S_batch.dtype), jnp.bool_(True)
    if D <= 8:
        x = jax.vmap(solve_spd_small)(S_batch, rhs_batch)
        return x, jnp.all(jnp.isfinite(x))

    if (
        D <= CUTE_LDLT_MAX_DIM
        and S_batch.dtype == jnp.float64
        and rhs_batch.dtype == jnp.float64
        and has_cute_dsl()
        and not _is_ad_tracing(S_batch, rhs_batch)
    ):
        S_stride = D + (1 if (D % 2 == 0) else 0)
        x_out, ok_u8 = cute_call(
            _launch_cute_ldlt_f64,
            output_shape_dtype=(
                jax.ShapeDtypeStruct((B, D), jnp.float64),
                jax.ShapeDtypeStruct((B,), jnp.uint8),
            ),
            D=D,
            S_stride=S_stride,
            B=B,
            batched=True,
        )(S_batch, rhs_batch)
        return x_out, jnp.all(ok_u8 != jnp.uint8(0)) & jnp.all(jnp.isfinite(x_out))

    L_b = jnp.linalg.cholesky(S_batch)
    x_b = jax.vmap(lambda Lb, rb: jax.scipy.linalg.cho_solve((Lb, True), rb))(L_b, rhs_batch)
    ok = jnp.all(jnp.isfinite(L_b)) & jnp.all(jnp.isfinite(x_b))
    return x_b, ok


__all__ = [
    "CUTE_LDLT_MAX_DIM",
    "cute_ldlt_solve_batched_f64",
    "cute_ldlt_solve_f64",
]

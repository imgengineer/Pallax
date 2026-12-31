"""Pure JAX-CUDA Surface Meshing: Screened Poisson Reconstruction & Delaunay Visibility Mesher.

Covers both official COLMAP dense meshing algorithms:
  1. ``poisson_surface_reconstruction`` (COLMAP ``poisson_mesher``):
     - Trilinearly splats oriented dense points ``(xyz, normals)`` onto a 3D GPU grid.
     - Solves the spatially-varying Screened Poisson PDE ``(-Delta + alpha * W) chi = -div(V)``
       via 3D cuFFT Preconditioned Conjugate Gradient natively in JAX CUDA.
     - Extracts a watertight triangle mesh via GPU-resident LUT-counted Marching Tetrahedra
       + GPU vertex deduplication (both 60-bit x64 and 32-bit x32 modes), applies COLMAP-style
       density trimming, transfers RGB colors on GPU with KD-tree fallback, and exports PLY.
  2. ``delaunay_surface_reconstruction`` (COLMAP ``delaunay_mesher``):
     - Builds 3D Delaunay tetrahedralization over reconstructed 3D points.
     - Performs GPU-accelerated (``lax.while_loop``) or vectorized CPU camera-ray free-space vs
       occupied-space visibility voting + MRF smoothing.
     - Extracts outward-oriented boundary triangle faces between free and occupied tetrahedra.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.dense._common import _sort_and_group_quantized_coords
from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array, pad_with_mask
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.runtime import is_gpu_backend
from pallax.types import PoissonPCGState


@dataclass
class TriangleMesh:
    """Colored oriented 3D triangle mesh."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    vertex_colors: Optional[np.ndarray] = None  # (V, 3) uint8


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DelaunayWalkState:
    """Registered JAX PyTree state for GPU Delaunay simplex visibility walk."""

    step: jax.Array
    cur: jax.Array
    res: jax.Array
    alive: jax.Array


def write_mesh_ply(path: str | Path, mesh: TriangleMesh) -> None:
    """Write standard binary little-endian PLY triangle mesh (loadable in MeshLab/CloudCompare/Open3D)."""
    verts = np.asarray(mesh.vertices, dtype="<f4")
    faces = np.asarray(mesh.faces, dtype="<i4")
    V = verts.shape[0]
    F = faces.shape[0]
    has_c = mesh.vertex_colors is not None

    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {V}",
        "property float x",
        "property float y",
        "property float z",
    ]
    v_fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if has_c:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        v_fields += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    header += [
        f"element face {F}",
        "property list uchar int vertex_indices",
        "end_header\n",
    ]

    v_arr = np.empty(V, dtype=v_fields)
    if V > 0:
        v_arr["x"], v_arr["y"], v_arr["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
        if has_c:
            col = np.clip(np.asarray(mesh.vertex_colors), 0, 255).astype(np.uint8)
            v_arr["r"], v_arr["g"], v_arr["b"] = col[:, 0], col[:, 1], col[:, 2]

    f_dtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_arr = np.empty(F, dtype=f_dtype)
    if F > 0:
        f_arr["n"] = 3
        f_arr["i0"], f_arr["i1"], f_arr["i2"] = faces[:, 0], faces[:, 1], faces[:, 2]

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write("\n".join(header).encode("ascii"))
            v_arr.tofile(f)
            f_arr.tofile(f)
        os.replace(tmp_path, out_path)
    except Exception:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# 1. Pure JAX-CUDA 3D FFT Screened Poisson Surface Reconstruction
# ---------------------------------------------------------------------------


def _trilinear_splat_4ch(
    pts_safe: jnp.ndarray,
    values_3: jnp.ndarray,
    vm: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Trilinearly splat ``[1, values_3]`` onto a ``(G, G, G, 4)`` float32 grid."""
    gc = jnp.clip(pts_safe, 1.0, G - 2.001)
    g0 = jnp.floor(gc).astype(jnp.int32)
    f = gc - g0.astype(jnp.float32)  # (B, 3)

    ones_v = jnp.ones((pts_safe.shape[0], 1), dtype=jnp.float32)
    w_vals = jnp.concatenate([ones_v, values_3], axis=-1)  # (B, 4)
    field = jnp.zeros((G, G, G, 4), dtype=jnp.float32)
    for dz in (0, 1):
        wz = f[:, 2] if dz == 1 else (1.0 - f[:, 2])
        iz = g0[:, 2] + dz
        for dy in (0, 1):
            wy = f[:, 1] if dy == 1 else (1.0 - f[:, 1])
            iy = g0[:, 1] + dy
            for dx in (0, 1):
                wx = f[:, 0] if dx == 1 else (1.0 - f[:, 0])
                ix = g0[:, 0] + dx
                w = wx * wy * wz * vm
                field = field.at[ix, iy, iz].add(w[:, None] * w_vals)
    return field, g0, f


def _trilinear_gather_1ch(
    grid: jnp.ndarray,
    g0: jnp.ndarray,
    f: jnp.ndarray,
) -> jnp.ndarray:
    """Trilinearly sample a scalar 3D grid ``(G, G, G)`` at floored corners ``g0`` and fractions ``f``."""
    out = jnp.zeros((g0.shape[0],), dtype=jnp.float32)
    for dz in (0, 1):
        wz = f[:, 2] if dz == 1 else (1.0 - f[:, 2])
        iz = g0[:, 2] + dz
        for dy in (0, 1):
            wy = f[:, 1] if dy == 1 else (1.0 - f[:, 1])
            iy = g0[:, 1] + dy
            for dx in (0, 1):
                wx = f[:, 0] if dx == 1 else (1.0 - f[:, 0])
                ix = g0[:, 0] + dx
                out = out + (wx * wy * wz) * grid[ix, iy, iz]
    return out


@pallax_jit(static_argnames=("G",))
def _solve_screened_poisson_3d_gpu(
    pts_grid: jnp.ndarray,
    normals: jnp.ndarray,
    valid_mask: jnp.ndarray,
    screening_weight: float,
    pcg_iters: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Bucketed GPU splat + Fourier-space 2-FFT/iter 3D cuFFT PCG for ``(-Delta + alpha * W) chi = -div(V)``."""
    finite_pt = valid_mask & jnp.all(jnp.isfinite(pts_grid), axis=-1) & jnp.all(jnp.isfinite(normals), axis=-1)
    pts_safe = jnp.where(finite_pt[:, None], pts_grid, jnp.float32(1.0))
    nrms_safe = jnp.where(finite_pt[:, None], normals, jnp.float32(0.0))
    vm = finite_pt.astype(jnp.float32)

    # Fuse W (ch 0) and inward V (ch 1..3) into a single (G, G, G, 4) scatter (8 scatters instead of 16)
    wv_field, g0, f = _trilinear_splat_4ch(pts_safe, -nrms_safe, vm, G)

    # Spectral Gaussian smoothing (sigma = 1.1 voxels) + divergence via ONE batched 4-channel 3D cuFFT.
    # Keep 1D broadcast wavevectors (saves 102 MB at G=256 and 800 MB at G=512 vs 3D meshgrid).
    kx = (jnp.fft.fftfreq(G) * (2.0 * jnp.pi)).astype(jnp.float32)[:, None, None]
    ky = (jnp.fft.fftfreq(G) * (2.0 * jnp.pi)).astype(jnp.float32)[None, :, None]
    kz = (jnp.fft.rfftfreq(G) * (2.0 * jnp.pi)).astype(jnp.float32)[None, None, :]
    K2 = (kx * kx + ky * ky + kz * kz).astype(jnp.float32)

    gauss_k = jnp.exp(-0.5 * (1.1 ** 2) * K2).astype(jnp.float32)
    wv_ch_first = jnp.moveaxis(wv_field, -1, 0)  # (4, G, G, G)
    wv_hat = jnp.fft.rfftn(wv_ch_first, axes=(1, 2, 3)) * gauss_k[None, ...]
    W_hat, Vx_hat, Vy_hat, Vz_hat = wv_hat[0], wv_hat[1], wv_hat[2], wv_hat[3]

    # -div(V) stays directly in Fourier space: -(i kx Vx + i ky Vy + i kz Vz)
    neg_div_hat = (-1j * (kx * Vx_hat + ky * Vy_hat + kz * Vz_hat)).astype(jnp.complex64)
    W_smooth = jnp.maximum(jnp.fft.irfftn(W_hat, s=(G, G, G)).astype(jnp.float32), 0.0)
    # Normalize W to unit mean over occupied voxels (NOT G^3!) so screening_weight is scale-invariant
    occ_m = W_smooth > jnp.float32(1e-4)
    w_scale = jnp.maximum(
        jnp.sum(jnp.where(occ_m, W_smooth, jnp.float32(0.0)))
        / jnp.maximum(jnp.sum(occ_m, dtype=jnp.float32), jnp.float32(1.0)),
        jnp.float32(1e-6),
    )
    W_norm = W_smooth / w_scale

    alpha = jnp.asarray(screening_weight, dtype=jnp.float32)
    eps = jnp.asarray(1e-4, dtype=jnp.float32)
    aW_eps = alpha * W_norm + eps
    mean_w = jnp.mean(W_norm)

    # Exact spectral preconditioner: diagonal multiplication in Fourier space (0 extra FFTs!)
    inv_prec_k = 1.0 / (K2 + alpha * mean_w + eps)

    # Exact Parseval weights for rfftn along last axis (length G // 2 + 1)
    n_kz = G // 2 + 1
    pw_1d = jnp.full((n_kz,), 2.0, dtype=jnp.float32).at[0].set(1.0)
    if G % 2 == 0:
        pw_1d = pw_1d.at[-1].set(1.0)
    pw = (pw_1d * jnp.float32(1.0 / float(G * G * G)))[None, None, :]

    def rfft_dot(u_hat, v_hat):
        return jnp.sum((u_hat.real * v_hat.real + u_hat.imag * v_hat.imag) * pw)

    # Fourier-space 3D FFT PCG: strictly 2 cuFFTs/iter (1 irfftn + 1 rfftn), 2 Parseval dots/iter,
    # and zero wasted irfftn on the terminal iteration.
    x0_hat = inv_prec_k * neg_div_hat
    x0_sp = jnp.fft.irfftn(x0_hat, s=(G, G, G)).astype(jnp.float32)
    Ax0_hat = K2 * x0_hat + jnp.fft.rfftn(aW_eps * x0_sp).astype(jnp.complex64)
    r0_hat = neg_div_hat - Ax0_hat
    z0_hat = inv_prec_k * r0_hat
    p0_hat = z0_hat
    rz0 = rfft_dot(r0_hat, z0_hat)
    tol_rz = jnp.float32(1e-8) * jnp.maximum(rz0, jnp.float32(1e-24))

    def cg_cond(state: PoissonPCGState):
        return (
            (state.k < pcg_iters)
            & jnp.isfinite(state.rz)
            & (state.rz > tol_rz)
            & (state.rz > jnp.float32(1e-18))
        )

    def cg_step(state: PoissonPCGState) -> PoissonPCGState:
        p_sp = jnp.fft.irfftn(state.p, s=(G, G, G)).astype(jnp.float32)
        Ap_h = K2 * state.p + jnp.fft.rfftn(aW_eps * p_sp).astype(jnp.complex64)
        raw_pAp = rfft_dot(state.p, Ap_h)
        ok = (
            jnp.isfinite(raw_pAp)
            & (raw_pAp > jnp.float32(1e-24))
            & (state.rz > jnp.float32(1e-24))
        )
        pAp = jnp.where(ok, raw_pAp, jnp.float32(1.0))
        step_a = jnp.where(ok, state.rz / pAp, jnp.float32(0.0))
        x_new_h = state.x + step_a * state.p
        r_new_h = state.r - step_a * Ap_h
        z_new_h = inv_prec_k * r_new_h
        rz_new = jnp.where(ok, rfft_dot(r_new_h, z_new_h), jnp.float32(0.0))
        beta = jnp.where(ok, rz_new / jnp.maximum(state.rz, jnp.float32(1e-24)), jnp.float32(0.0))
        p_new_h = z_new_h + beta * state.p
        return PoissonPCGState(
            k=state.k + 1, x=x_new_h, r=r_new_h, p=p_new_h, rz=rz_new
        )

    fin_pcg = jax.lax.while_loop(
        cg_cond,
        cg_step,
        PoissonPCGState(k=jnp.int32(0), x=x0_hat, r=r0_hat, p=p0_hat, rz=rz0),
    )
    chi = jnp.fft.irfftn(fin_pcg.x, s=(G, G, G)).astype(jnp.float32)

    # Trilinearly evaluate chi at input sample locations to determine exact Kazhdan-Hoppe isovalue
    chi_samples = _trilinear_gather_1ch(chi, g0, f)
    isovalue = jnp.sum(chi_samples * vm) / jnp.maximum(jnp.sum(vm), 1.0)
    return chi, W_smooth, isovalue


@pallax_jit(static_argnames=("G",))
def _splat_rgb_grid_gpu(
    pts_grid: jnp.ndarray,
    rgb_u8: jnp.ndarray,
    valid_mask: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """O(N) GPU trilinear RGB splat + 2-pass separable binomial smoothing for fast mesh coloring."""
    finite_pt = valid_mask & jnp.all(jnp.isfinite(pts_grid), axis=-1)
    pts_safe = jnp.where(finite_pt[:, None], pts_grid, jnp.float32(1.0))
    vm = finite_pt.astype(jnp.float32)

    wrgb, _g0, _f = _trilinear_splat_4ch(pts_safe, rgb_u8.astype(jnp.float32), vm, G)

    # 2 passes of separable [0.25, 0.5, 0.25] smoothing matches Poisson sigma=1.1 support (+/-2 voxels)
    for _ in range(2):
        p = jnp.pad(wrgb, ((1, 1), (0, 0), (0, 0), (0, 0)), mode="edge")
        wrgb = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        p = jnp.pad(wrgb, ((0, 0), (1, 1), (0, 0), (0, 0)), mode="edge")
        wrgb = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
        p = jnp.pad(wrgb, ((0, 0), (0, 0), (1, 1), (0, 0)), mode="edge")
        wrgb = 0.25 * p[:, :, :-2] + 0.5 * p[:, :, 1:-1] + 0.25 * p[:, :, 2:]

    w_c = wrgb[..., 0]
    covered = w_c > jnp.float32(1e-4)
    rgb_out = jnp.clip(
        jnp.rint(wrgb[..., 1:] / jnp.maximum(w_c[..., None], jnp.float32(1e-4))),
        jnp.float32(0.0),
        jnp.float32(255.0),
    ).astype(jnp.uint8)
    return rgb_out, covered


# 6 Kuhn tetrahedra decomposing a unit cube [0..7] with vertices:
# 0=(0,0,0), 1=(1,0,0), 2=(0,1,0), 3=(1,1,0), 4=(0,0,1), 5=(1,0,1), 6=(0,1,1), 7=(1,1,1)
_CUBE_TETS = np.array(
    [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ],
    dtype=np.int32,
)
_CUBE_OFFSETS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ],
    dtype=np.int32,
)
_CUBE_OFFSETS_TUPLE = tuple((int(ox), int(oy), int(oz)) for ox, oy, oz in _CUBE_OFFSETS)
_TET_CORNER_OFFSETS_F32 = _CUBE_OFFSETS[_CUBE_TETS].astype(np.float32)  # (6, 4, 3)
# O(1) lookup table mapping 4-bit inside-mask (b0<<3 | b1<<2 | b2<<1 | b3) -> sorted vertex order
# (True vertices first, False vertices last; replaces per-tet np.argsort).
_TET_ORDER_LUT = np.array(
    [sorted(range(4), key=lambda k: not ((m >> (3 - k)) & 1)) for m in range(16)],
    dtype=np.int32,
)
# O(1) lookup table mapping 8-bit cube corner sign mask -> exact Marching Tetrahedra triangle count (0..12)
_CUBE_TRI_COUNT_LUT = np.array(
    [
        sum(
            1 if c in (1, 3) else (2 if c == 2 else 0)
            for c in (
                ((m8 >> int(t[0])) & 1)
                + ((m8 >> int(t[1])) & 1)
                + ((m8 >> int(t[2])) & 1)
                + ((m8 >> int(t[3])) & 1)
                for t in _CUBE_TETS
            )
        )
        for m8 in range(256)
    ],
    dtype=np.int32,
)
_BIT_SHIFTS_U32 = np.arange(32, dtype=np.uint32)


def _compute_poisson_active_mask(
    chi: jnp.ndarray,
    density: jnp.ndarray,
    isovalue: jnp.ndarray,
    pts_grid: jnp.ndarray,
    valid_mask: jnp.ndarray,
    trim_density_percentile: float,
    G: int,
    use_trim: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute shifted grid ``val``, active-cell bool grid, and 8-bit cube corner sign mask ``m8``."""
    iso_safe = jnp.where(jnp.isfinite(isovalue), isovalue, jnp.float32(0.0))
    val = chi - iso_safe

    pos_u8 = (val >= jnp.float32(0.0)).astype(jnp.uint8)
    m8 = (
        pos_u8[:-1, :-1, :-1]
        | (pos_u8[1:, :-1, :-1] << jnp.uint8(1))
        | (pos_u8[:-1, 1:, :-1] << jnp.uint8(2))
        | (pos_u8[1:, 1:, :-1] << jnp.uint8(3))
        | (pos_u8[:-1, :-1, 1:] << jnp.uint8(4))
        | (pos_u8[1:, :-1, 1:] << jnp.uint8(5))
        | (pos_u8[:-1, 1:, 1:] << jnp.uint8(6))
        | (pos_u8[1:, 1:, 1:] << jnp.uint8(7))
    )
    active = (m8 != jnp.uint8(0)) & (m8 != jnp.uint8(255))

    if use_trim:
        idx_i = jnp.clip(jnp.rint(pts_grid).astype(jnp.int32), 0, G - 1)
        s_dens = jnp.where(valid_mask, density[idx_i[:, 0], idx_i[:, 1], idx_i[:, 2]], jnp.inf)
        sorted_d = jnp.sort(s_dens)
        n_valid = jnp.maximum(jnp.sum(valid_mask, dtype=jnp.int32), jnp.int32(1))
        rank = jnp.float32(trim_density_percentile) * jnp.float32(0.01) * (n_valid - 1).astype(jnp.float32)
        lo = jnp.floor(rank).astype(jnp.int32)
        hi = jnp.minimum(lo + 1, n_valid - 1)
        frac = rank - lo.astype(jnp.float32)
        dens_thresh = (sorted_d[lo] * (jnp.float32(1.0) - frac) + sorted_d[hi] * frac) * jnp.float32(0.35)

        # Separable 3-pass exact 2x2x2 cube max (6 ops instead of 8 corner gathers)
        dx = jnp.maximum(density[:-1], density[1:])
        dxy = jnp.maximum(dx[:, :-1], dx[:, 1:])
        d_cell = jnp.maximum(dxy[:, :, :-1], dxy[:, :, 1:])
        active = active & (d_cell >= dens_thresh)

    return val, active, m8


def _poisson_active_cells_impl(
    chi: jnp.ndarray,
    density: jnp.ndarray,
    isovalue: jnp.ndarray,
    pts_grid: jnp.ndarray,
    valid_mask: jnp.ndarray,
    trim_density_percentile: float,
    G: int,
    use_trim: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute sign-crossing & density-trimmed active-cell uint32 Z-bitmask on GPU (65x less D2H!)."""
    val, active, _m8 = _compute_poisson_active_mask(
        chi, density, isovalue, pts_grid, valid_mask, trim_density_percentile, G, use_trim
    )
    # Bitpack along Z into uint32 words: (G-1, G-1, ceil((G-1)/32)) -> ~2 MB for G=256
    gm = G - 1
    n_words = (gm + 31) // 32
    pad_z = n_words * 32 - gm
    if pad_z > 0:
        active_p = jnp.pad(active, ((0, 0), (0, 0), (0, pad_z)), constant_values=False)
    else:
        active_p = active
    bits = active_p.reshape(gm, gm, n_words, 32).astype(jnp.uint32)
    shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, None, :]
    packed = jnp.sum(bits << shifts, axis=-1, dtype=jnp.uint32)
    return val, packed


_poisson_active_cells_gpu = pallax_jit(
    _poisson_active_cells_impl,
    static_argnames=("G", "use_trim"),
)

_poisson_active_cells_donate_gpu = pallax_jit(
    _poisson_active_cells_impl,
    static_argnames=("G", "use_trim"),
    donate_argnames=("chi",),
)


@pallax_jit(static_argnames=("G", "use_trim"), donate_argnames=("chi",))
def _poisson_active_grid_donate_gpu(
    chi: jnp.ndarray,
    density: jnp.ndarray,
    isovalue: jnp.ndarray,
    pts_grid: jnp.ndarray,
    valid_mask: jnp.ndarray,
    trim_density_percentile: jnp.ndarray,
    G: int,
    use_trim: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute active-cell bool grid + exact ``(n_act, total_tris)`` on GPU via 256-entry cube LUT."""
    val, active, m8 = _compute_poisson_active_mask(
        chi, density, isovalue, pts_grid, valid_mask, trim_density_percentile, G, use_trim
    )
    tri_lut = jnp.asarray(_CUBE_TRI_COUNT_LUT, dtype=jnp.int32)
    n_act = jnp.sum(active, dtype=jnp.int32)
    total_tris = jnp.sum(jnp.where(active, tri_lut[m8.astype(jnp.int32)], jnp.int32(0)), dtype=jnp.int32)
    return val, active, n_act, total_tris


@pallax_jit(static_argnames=("B_act",))
def _compact_active_cells_flat_gpu(
    active_grid: jnp.ndarray,
    B_act: int,
) -> jnp.ndarray:
    """Prefix-sum compact active 3D grid cells into ``(B_act,)`` flat int32 indices on GPU (zero D2H!)."""
    n_cells = int(active_grid.size)
    af = active_grid.reshape(n_cells)
    pos = jnp.cumsum(af, dtype=jnp.int32) - jnp.int32(1)
    dst = jnp.where(af, pos, jnp.int32(B_act))
    return jnp.zeros((B_act,), dtype=jnp.int32).at[dst].set(
        jnp.arange(n_cells, dtype=jnp.int32), mode="drop"
    )


@pallax_jit
def _gather_cell_vals_gpu(
    val_grid: jnp.ndarray,
    cx: jnp.ndarray,
    cy: jnp.ndarray,
    cz: jnp.ndarray,
) -> jnp.ndarray:
    """Gather all 8 cube-corner values for active cells on GPU (avoids full 3D grid D2H)."""
    return jnp.stack(
        [val_grid[cx + ox, cy + oy, cz + oz] for ox, oy, oz in _CUBE_OFFSETS_TUPLE],
        axis=-1,
    )


@pallax_jit(static_argnames=("G",))
def _count_tris_for_flat_cells_gpu(
    val_grid: jnp.ndarray,
    act_flat: jnp.ndarray,
    n_act: jnp.ndarray,
    G: int,
) -> jnp.ndarray:
    """Count exact Marching Tetrahedra triangles emitted by ``n_act`` flat cell indices via 256-entry LUT."""
    gm = G - 1
    gm2 = gm * gm
    cx = act_flat // jnp.int32(gm2)
    rem = act_flat - cx * jnp.int32(gm2)
    cy = rem // jnp.int32(gm)
    cz = rem - cy * jnp.int32(gm)
    m8 = jnp.zeros_like(act_flat, dtype=jnp.int32)
    for bit_k, (ox, oy, oz) in enumerate(_CUBE_OFFSETS_TUPLE):
        pos_k = (val_grid[cx + ox, cy + oy, cz + oz] >= jnp.float32(0.0)).astype(jnp.int32)
        m8 = m8 | (pos_k << jnp.int32(bit_k))
    tri_lut = jnp.asarray(_CUBE_TRI_COUNT_LUT, dtype=jnp.int32)
    valid = jnp.arange(act_flat.shape[0], dtype=jnp.int32) < n_act
    return jnp.sum(jnp.where(valid, tri_lut[m8], jnp.int32(0)), dtype=jnp.int32)


def _marching_tets_chunk_core(
    val_grid: jnp.ndarray,
    cx: jnp.ndarray,
    cy: jnp.ndarray,
    cz: jnp.ndarray,
    valid_c: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Branchless GPU Marching Tetrahedra over a chunk of ``C`` active cells (``2 * 6 * C`` tri slots)."""
    C = cx.shape[0]
    T = 6 * C
    cell_vals = jnp.stack(
        [val_grid[cx + ox, cy + oy, cz + oz] for ox, oy, oz in _CUBE_OFFSETS_TUPLE],
        axis=-1,
    )  # (C, 8)
    cube_tets_j = jnp.asarray(_CUBE_TETS, dtype=jnp.int32)
    tet_off_j = jnp.asarray(_TET_CORNER_OFFSETS_F32, dtype=jnp.float32)
    order_lut_j = jnp.asarray(_TET_ORDER_LUT, dtype=jnp.int32)

    tv = cell_vals[:, cube_tets_j].reshape(T, 4)
    base_f = jnp.stack([cx, cy, cz], axis=-1).astype(jnp.float32)
    tc = (base_f[:, None, None, :] + tet_off_j[None, :, :, :]).reshape(T, 4, 3)

    inside = tv >= jnp.float32(0.0)
    n_in = jnp.sum(inside, axis=-1, dtype=jnp.int32)
    is_case3 = n_in == jnp.int32(3)
    is_case2 = n_in == jnp.int32(2)
    is_case13 = (n_in == jnp.int32(1)) | is_case3

    tin = jnp.where(is_case3[:, None], ~inside, inside)
    tv_eff = jnp.where(is_case3[:, None], -tv, tv)
    mask4 = (
        (tin[:, 0].astype(jnp.int32) << 3)
        | (tin[:, 1].astype(jnp.int32) << 2)
        | (tin[:, 2].astype(jnp.int32) << 1)
        | tin[:, 3].astype(jnp.int32)
    )
    order = order_lut_j[mask4]  # (T, 4)
    tc_s = jnp.take_along_axis(tc, order[:, :, None], axis=1)
    tv_s = jnp.take_along_axis(tv_eff, order, axis=1)

    def _interp(i0: int, i1: int) -> jnp.ndarray:
        v0 = tv_s[:, i0]
        v1 = tv_s[:, i1]
        dv = v0 - v1
        t_e = jnp.clip(
            v0 / jnp.where(jnp.abs(dv) > jnp.float32(1e-12), dv, jnp.float32(1.0)),
            jnp.float32(0.0),
            jnp.float32(1.0),
        )
        return tc_s[:, i0] * (jnp.float32(1.0) - t_e[:, None]) + tc_s[:, i1] * t_e[:, None]

    def _cross_dot(u: jnp.ndarray, v: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
        return (
            (u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]) * d[:, 0]
            + (u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]) * d[:, 1]
            + (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * d[:, 2]
        )

    e01 = _interp(0, 1)
    e02 = _interp(0, 2)
    e03 = _interp(0, 3)
    e13 = _interp(1, 3)
    e12 = _interp(1, 2)

    dir13 = (tc_s[:, 1] + tc_s[:, 2] + tc_s[:, 3]) * jnp.float32(1.0 / 3.0) - tc_s[:, 0]
    dir13 = jnp.where(is_case3[:, None], -dir13, dir13)
    flip13 = _cross_dot(e02 - e01, e03 - e01, dir13) < jnp.float32(0.0)
    t0_13 = jnp.stack(
        [e01, jnp.where(flip13[:, None], e03, e02), jnp.where(flip13[:, None], e02, e03)],
        axis=1,
    )

    dir2 = jnp.float32(0.5) * (tc_s[:, 2] + tc_s[:, 3]) - jnp.float32(0.5) * (tc_s[:, 0] + tc_s[:, 1])
    flip2a = _cross_dot(e03 - e02, e13 - e02, dir2) < jnp.float32(0.0)
    t0_2 = jnp.stack(
        [e02, jnp.where(flip2a[:, None], e13, e03), jnp.where(flip2a[:, None], e03, e13)],
        axis=1,
    )
    flip2b = _cross_dot(e13 - e02, e12 - e02, dir2) < jnp.float32(0.0)
    t1_2 = jnp.stack(
        [e02, jnp.where(flip2b[:, None], e12, e13), jnp.where(flip2b[:, None], e13, e12)],
        axis=1,
    )

    v_tet = jnp.repeat(valid_c, 6)
    tri0 = jnp.where(is_case2[:, None, None], t0_2, t0_13)
    tri0_ok = v_tet & (is_case13 | is_case2)
    tri1_ok = v_tet & is_case2

    tris_all = jnp.concatenate([tri0, t1_2], axis=0)
    valid_all = jnp.concatenate([tri0_ok, tri1_ok], axis=0)
    n_valid = jnp.sum(valid_all, dtype=jnp.int32)
    return tris_all, valid_all, n_valid


_marching_tets_chunk_gpu = pallax_jit(_marching_tets_chunk_core)


@pallax_jit(static_argnames=("B_m", "chunk_cap", "G"))
def _marching_tets_all_gpu(
    val_grid: jnp.ndarray,
    act_flat: jnp.ndarray,
    n_act: jnp.ndarray,
    B_m: int,
    chunk_cap: int,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Single-dispatch ``lax.fori_loop`` Marching Tets scattering directly into ``(B_m, 3)`` on GPU.

    Eliminates per-chunk host syncs, intermediate compacted chunk buffers, and ``(B_tri, B_m)``
    XLA compile-cache explosion.
    """
    B_act = int(act_flat.shape[0])
    n_chunks = B_act // chunk_cap
    gm = G - 1
    gm2 = gm * gm
    tri_vert_offs = jnp.arange(3, dtype=jnp.int32)[None, :]
    local_c = jnp.arange(chunk_cap, dtype=jnp.int32)

    def _chunk_body(c_i, carry):
        flat_v, tri_off = carry
        start = c_i * jnp.int32(chunk_cap)
        flat_c = jax.lax.dynamic_slice(act_flat, (start,), (chunk_cap,))
        valid_c = (start + local_c) < n_act
        cx = flat_c // jnp.int32(gm2)
        rem = flat_c - cx * jnp.int32(gm2)
        cy = rem // jnp.int32(gm)
        cz = rem - cy * jnp.int32(gm)

        tris_all, valid_all, n_valid = _marching_tets_chunk_core(val_grid, cx, cy, cz, valid_c)
        pos_t = jnp.cumsum(valid_all, dtype=jnp.int32) - jnp.int32(1)
        base_v = (tri_off + pos_t) * jnp.int32(3)
        dst_v = jnp.where(
            valid_all[:, None],
            base_v[:, None] + tri_vert_offs,
            jnp.int32(B_m),
        ).reshape(-1)
        flat_v = flat_v.at[dst_v].set(tris_all.reshape(-1, 3), mode="drop")
        return (flat_v, tri_off + n_valid)

    init_flat = jnp.zeros((B_m, 3), dtype=jnp.float32)
    return jax.lax.fori_loop(0, n_chunks, _chunk_body, (init_flat, jnp.int32(0)))


@pallax_jit(static_argnames=("G", "sample_rgb"), donate_argnames=("flat_v_pad",))
def _dedup_mesh_vertices_gpu(
    flat_v_pad: jnp.ndarray,
    n_real: jnp.ndarray,
    rgb_grid: jnp.ndarray,
    cov_grid: jnp.ndarray,
    G: int,
    sample_rgb: bool,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU spatial-hash vertex deduplication (60-bit x64 or 32-bit x32) + optional RGB grid sampling."""
    B_m = flat_v_pad.shape[0]
    valid = jnp.arange(B_m, dtype=jnp.int32) < n_real
    use_x64 = bool(jax.config.jax_enable_x64)
    if use_x64:
        quant = jnp.clip(jnp.rint(flat_v_pad * jnp.float32(1024.0)).astype(jnp.int64), 0, (1 << 20) - 1)
    else:
        quant = jnp.clip(jnp.rint(flat_v_pad * jnp.float32(1024.0)).astype(jnp.int32), 0, (1 << 20) - 1)

    order, seg_ids, is_first, n_uniq = _sort_and_group_quantized_coords(
        quant, valid, use_60bit_key=use_x64
    )
    inv_idx = jnp.zeros((B_m,), dtype=jnp.int32).at[order].set(seg_ids)

    dst = jnp.where(is_first, seg_ids, jnp.int32(B_m))
    verts_out = jnp.zeros((B_m, 3), dtype=jnp.float32).at[dst].set(
        flat_v_pad[order], mode="drop"
    )
    if sample_rgb:
        vi = jnp.clip(jnp.rint(verts_out).astype(jnp.int32), 0, G - 1)
        vx, vy, vz = vi[:, 0], vi[:, 1], vi[:, 2]
        v_colors = rgb_grid[vx, vy, vz]
        v_cov = cov_grid[vx, vy, vz]
    else:
        v_colors = jnp.zeros((1, 3), dtype=jnp.uint8)
        v_cov = jnp.zeros((1,), dtype=bool)
    return verts_out, inv_idx, n_uniq, v_colors, v_cov


def _marching_tets_from_flat_gpu(
    val_j: jnp.ndarray,
    act_flat_j: jnp.ndarray,
    n_act: int,
    G: int,
    *,
    total_tris: Optional[int] = None,
    rgb_grid_j: Optional[jnp.ndarray] = None,
    cov_grid_j: Optional[jnp.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Single-dispatch GPU Marching Tetrahedra + GPU vertex dedup from GPU flat active-cell indices."""
    if n_act <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), None, None

    if total_tris is None:
        total_tris = int(jax.device_get(_count_tris_for_flat_cells_gpu(val_j, act_flat_j, np.int32(n_act), G)))
    if total_tris <= 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), None, None

    M = total_tris * 3
    B_m = coarse_bucket_size(M, min_bucket=65536, factor=2)
    B_act = int(act_flat_j.shape[0])
    chunk_cap = 65536 if B_act >= 65536 else B_act
    flat_v_j, _n_t_j = _marching_tets_all_gpu(val_j, act_flat_j, np.int32(n_act), B_m, chunk_cap, G)

    has_rgb_gpu = (rgb_grid_j is not None) and (cov_grid_j is not None)
    dummy_rgb = rgb_grid_j if has_rgb_gpu else jnp.zeros((1, 1, 1, 3), dtype=jnp.uint8)
    dummy_cov = cov_grid_j if has_rgb_gpu else jnp.zeros((1, 1, 1), dtype=bool)
    verts_d, inv_d, n_u_d, vc_d, vcov_d = _dedup_mesh_vertices_gpu(
        flat_v_j, np.int32(M), dummy_rgb, dummy_cov, G, has_rgb_gpu
    )
    del flat_v_j

    v_colors: Optional[np.ndarray] = None
    v_cov: Optional[np.ndarray] = None
    if has_rgb_gpu:
        verts_h, inv_h, n_u_h, vc_h, vcov_h = jax.device_get((verts_d, inv_d, n_u_d, vc_d, vcov_d))
        n_u = int(n_u_h)
        v_colors = np.asarray(vc_h, dtype=np.uint8)[:n_u].copy()
        v_cov = np.asarray(vcov_h, dtype=bool)[:n_u]
    else:
        verts_h, inv_h, n_u_h = jax.device_get((verts_d, inv_d, n_u_d))
        n_u = int(n_u_h)
    verts = np.asarray(verts_h, dtype=np.float32)[:n_u]
    inv_idx = np.asarray(inv_h, dtype=np.int32)[:M]
    faces = inv_idx.reshape(-1, 3).astype(np.int32, copy=False)
    valid_f = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[valid_f], v_colors, v_cov


def _marching_tets_gpu(
    val_j: jnp.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    G: int,
    *,
    rgb_grid_j: Optional[jnp.ndarray] = None,
    cov_grid_j: Optional[jnp.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Chunked GPU-resident Marching Tetrahedra + GPU spatial-hash vertex dedup & RGB sampling."""
    n_act = int(cx.shape[0])
    if n_act == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), None, None

    gm = G - 1
    flat_act_np = (
        cx.astype(np.int32, copy=False) * (gm * gm)
        + cy.astype(np.int32, copy=False) * gm
        + cz.astype(np.int32, copy=False)
    )
    B_act = coarse_bucket_size(n_act, min_bucket=16384, factor=2)
    act_flat_j = jax.device_put(pad_array(flat_act_np, B_act, fill_value=0))
    return _marching_tets_from_flat_gpu(
        val_j,
        act_flat_j,
        n_act,
        G,
        rgb_grid_j=rgb_grid_j,
        cov_grid_j=cov_grid_j,
    )


@pallax_jit(static_argnames=("G",))
def _sample_rgb_at_vertices_gpu(
    rgb_grid: jnp.ndarray,
    cov_grid: jnp.ndarray,
    verts_pad: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Sample ``(rgb_grid, cov_grid)`` at mesh vertices on GPU (avoids 67 MB full-grid D2H)."""
    vi = jnp.clip(jnp.rint(verts_pad).astype(jnp.int32), 0, G - 1)
    vx, vy, vz = vi[:, 0], vi[:, 1], vi[:, 2]
    return rgb_grid[vx, vy, vz], cov_grid[vx, vy, vz]


@pallax_jit
def _nearest_rgb_small_query_gpu(
    pts: jnp.ndarray,        # (N, 3) float32
    rgb: jnp.ndarray,        # (N, 3) uint8
    queries: jnp.ndarray,    # (U, 3) float32
) -> jnp.ndarray:
    """Chunked GPU exact nearest-neighbor RGB lookup for small uncovered vertex sets."""
    def _nn_one(q):
        d2 = jnp.sum((pts - q[None, :]) ** 2, axis=-1)
        return rgb[jnp.argmin(d2)]

    return jax.vmap(_nn_one)(queries)


def _unpack_active_bitmask(packed_u32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack GPU uint32 Z-bitmask into exact lexicographic ``(cx, cy, cz)`` int32 cell coords."""
    wx, wy, ww = np.nonzero(packed_u32)
    if wx.shape[0] == 0:
        z = np.zeros((0,), dtype=np.int32)
        return z, z, z
    words = packed_u32[wx, wy, ww]
    bits = ((words[:, None] >> _BIT_SHIFTS_U32[None, :]) & np.uint32(1)) != 0
    w_idx, b_idx = np.nonzero(bits)
    cx = wx[w_idx].astype(np.int32, copy=False)
    cy = wy[w_idx].astype(np.int32, copy=False)
    cz = (ww[w_idx] * 32 + b_idx).astype(np.int32, copy=False)
    return cx, cy, cz


def _marching_tets_from_cells(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cell_vals: np.ndarray,
    G: int,
    *,
    rgb_grid_j: Optional[jnp.ndarray] = None,
    cov_grid_j: Optional[jnp.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Run vectorized Marching Tetrahedra on pre-selected active cells + optional GPU dedup/RGB."""
    if cx.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), None, None

    base_f = np.stack([cx, cy, cz], axis=-1).astype(np.float32)  # (A, 3)

    # Filter crossing tetrahedra BEFORE expanding coordinates (skips ~65% non-crossing tets!)
    tet_vals = cell_vals[:, _CUBE_TETS].reshape(-1, 4)  # (6A, 4)
    inside = tet_vals >= 0.0  # (T, 4)
    n_in = inside.sum(axis=-1, dtype=np.int8)

    tri_verts_list: List[np.ndarray] = []

    def interp_edge(coords, vals, i0, i1):
        v0 = vals[:, i0]
        v1 = vals[:, i1]
        dv = v0 - v1
        t = np.clip(v0 / np.where(np.abs(dv) > 1e-12, dv, 1.0), 0.0, 1.0)
        return coords[:, i0] * (1.0 - t[:, None]) + coords[:, i1] * t[:, None]

    def cross_dot(u, v, d):
        return (
            (u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]) * d[:, 0]
            + (u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]) * d[:, 1]
            + (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * d[:, 2]
        )

    # Case 1 (1 inside, 3 outside) & Case 3 (3 inside, 1 outside) -> 1 triangle per tet
    for target_cnt in (1, 3):
        sel = np.flatnonzero(n_in == target_cnt)
        if sel.shape[0] == 0:
            continue
        cell_i = sel // 6
        tet_k = sel - cell_i * 6
        tc = base_f[cell_i, None, :] + _TET_CORNER_OFFSETS_F32[tet_k]
        tv = tet_vals[sel]
        tin = inside[sel]
        if target_cnt == 3:
            tin = ~tin
            tv = -tv
        mask4 = (
            (tin[:, 0].astype(np.int32) << 3)
            | (tin[:, 1].astype(np.int32) << 2)
            | (tin[:, 2].astype(np.int32) << 1)
            | tin[:, 3].astype(np.int32)
        )
        order = _TET_ORDER_LUT[mask4]
        ar = np.arange(sel.shape[0])[:, None]
        tc_s = tc[ar, order]
        tv_s = tv[ar, order]
        p0 = interp_edge(tc_s, tv_s, 0, 1)
        p1 = interp_edge(tc_s, tv_s, 0, 2)
        p2 = interp_edge(tc_s, tv_s, 0, 3)
        # Ensure consistent outward winding using signed gradient direction
        dir_out = (tc_s[:, 1] + tc_s[:, 2] + tc_s[:, 3]) * np.float32(1.0 / 3.0) - tc_s[:, 0]
        if target_cnt == 3:
            dir_out = -dir_out
        flip = cross_dot(p1 - p0, p2 - p0, dir_out) < 0.0
        p1_f = np.where(flip[:, None], p2, p1)
        p2_f = np.where(flip[:, None], p1, p2)
        tri_verts_list.append(np.stack([p0, p1_f, p2_f], axis=1))  # (K, 3, 3)

    # Case 2 (2 inside, 2 outside) -> 2 triangles (quad) per tet
    sel2 = np.flatnonzero(n_in == 2)
    if sel2.shape[0] > 0:
        cell_i = sel2 // 6
        tet_k = sel2 - cell_i * 6
        tc = base_f[cell_i, None, :] + _TET_CORNER_OFFSETS_F32[tet_k]
        tv = tet_vals[sel2]
        tin = inside[sel2]
        mask4 = (
            (tin[:, 0].astype(np.int32) << 3)
            | (tin[:, 1].astype(np.int32) << 2)
            | (tin[:, 2].astype(np.int32) << 1)
            | tin[:, 3].astype(np.int32)
        )
        order = _TET_ORDER_LUT[mask4]
        ar = np.arange(sel2.shape[0])[:, None]
        tc_s = tc[ar, order]
        tv_s = tv[ar, order]
        e02 = interp_edge(tc_s, tv_s, 0, 2)
        e03 = interp_edge(tc_s, tv_s, 0, 3)
        e13 = interp_edge(tc_s, tv_s, 1, 3)
        e12 = interp_edge(tc_s, tv_s, 1, 2)
        dir_out = np.float32(0.5) * (tc_s[:, 2] + tc_s[:, 3]) - np.float32(0.5) * (tc_s[:, 0] + tc_s[:, 1])

        for qa, qb, qc in ((e02, e03, e13), (e02, e13, e12)):
            flip = cross_dot(qb - qa, qc - qa, dir_out) < 0.0
            qb_f = np.where(flip[:, None], qc, qb)
            qc_f = np.where(flip[:, None], qb, qc)
            tri_verts_list.append(np.stack([qa, qb_f, qc_f], axis=1))

    if not tri_verts_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), None, None

    all_tris = np.concatenate(tri_verts_list, axis=0)  # (F, 3, 3)
    flat_v = np.ascontiguousarray(all_tris.reshape(-1, 3), dtype=np.float32)
    M = flat_v.shape[0]
    has_rgb_gpu = (rgb_grid_j is not None) and (cov_grid_j is not None)

    v_colors: Optional[np.ndarray] = None
    v_cov: Optional[np.ndarray] = None
    use_gpu_dedup = G < 1024 and M >= 32768 and is_gpu_backend()
    if use_gpu_dedup:
        B_m = coarse_bucket_size(M, min_bucket=65536, factor=2)
        flat_p = pad_array(flat_v, B_m, fill_value=0.0)
        dummy_rgb = rgb_grid_j if has_rgb_gpu else jnp.zeros((1, 1, 1, 3), dtype=jnp.uint8)
        dummy_cov = cov_grid_j if has_rgb_gpu else jnp.zeros((1, 1, 1), dtype=bool)
        flat_j, n_j = jax.device_put((flat_p, np.int32(M)))
        verts_d, inv_d, n_u_d, vc_d, vcov_d = _dedup_mesh_vertices_gpu(
            flat_j, n_j, dummy_rgb, dummy_cov, G, has_rgb_gpu
        )
        if has_rgb_gpu:
            verts_h, inv_h, n_u_h, vc_h, vcov_h = jax.device_get((verts_d, inv_d, n_u_d, vc_d, vcov_d))
            n_u = int(n_u_h)
            v_colors = np.asarray(vc_h, dtype=np.uint8)[:n_u].copy()
            v_cov = np.asarray(vcov_h, dtype=bool)[:n_u]
        else:
            verts_h, inv_h, n_u_h = jax.device_get((verts_d, inv_d, n_u_d))
            n_u = int(n_u_h)
        verts = np.asarray(verts_h, dtype=np.float32)[:n_u]
        inv_idx = np.asarray(inv_h, dtype=np.int32)[:M]
    else:
        # Deduplicate shared vertices via 1D 60-bit spatial hash (bit-exact & ~5x faster than axis=0 unique!)
        if G < 1024:
            quant = np.clip(np.round(flat_v * 1024.0).astype(np.int64), 0, (1 << 20) - 1)
            keys = (quant[:, 0] << 40) | (quant[:, 1] << 20) | quant[:, 2]
            _, uniq_idx, inv_idx = np.unique(keys, return_index=True, return_inverse=True)
        else:
            quant = np.round(flat_v * 1024.0).astype(np.int64)
            _, uniq_idx, inv_idx = np.unique(quant, axis=0, return_index=True, return_inverse=True)
        verts = flat_v[uniq_idx].astype(np.float32, copy=False)
        if has_rgb_gpu and verts.shape[0] > 0:
            n_u = verts.shape[0]
            B_v = coarse_bucket_size(n_u, min_bucket=16384, factor=2)
            vp_j = jax.device_put(pad_array(verts, B_v, fill_value=0.0))
            vc_h, vcov_h = jax.device_get(_sample_rgb_at_vertices_gpu(rgb_grid_j, cov_grid_j, vp_j, G))
            v_colors = np.asarray(vc_h, dtype=np.uint8)[:n_u].copy()
            v_cov = np.asarray(vcov_h, dtype=bool)[:n_u]

    faces = inv_idx.reshape(-1, 3).astype(np.int32, copy=False)
    # Remove degenerate zero-area triangles
    valid_f = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[valid_f], v_colors, v_cov


def _extract_isosurface_marching_tets(
    field: np.ndarray,
    density: np.ndarray,
    isovalue: float,
    density_thresh: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Marching Tetrahedra extracting crack-free triangles from ``field == isovalue``.

    Returns ``(vertices_grid (V, 3), faces (F, 3))`` in grid coordinates.
    """
    G = field.shape[0]
    val = field - np.float32(isovalue)

    # Separable 6-op sign-change detection across X, Y, Z (2.3x less volume memory traffic!)
    pos = val >= 0.0
    px = pos[:-1] | pos[1:]
    ax = pos[:-1] & pos[1:]
    pxy = px[:, :-1] | px[:, 1:]
    axy = ax[:, :-1] & ax[:, 1:]
    active = (pxy[:, :, :-1] | pxy[:, :, 1:]) & (~(axy[:, :, :-1] & axy[:, :, 1:]))

    cx, cy, cz = np.nonzero(active)
    if cx.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    # Apply density threshold ONLY on the ~2-3% sign-crossing cells
    if density_thresh > 0.0:
        d_cell = density[cx, cy, cz].copy()
        for ox, oy, oz in _CUBE_OFFSETS[1:]:
            np.maximum(d_cell, density[cx + ox, cy + oy, cz + oz], out=d_cell)
        keep = d_cell >= density_thresh
        cx, cy, cz = cx[keep], cy[keep], cz[keep]
        if cx.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    cell_vals = np.empty((cx.shape[0], 8), dtype=np.float32)
    for k_c, (ox, oy, oz) in enumerate(_CUBE_OFFSETS):
        cell_vals[:, k_c] = val[cx + ox, cy + oy, cz + oz]
    verts, faces, _vc, _vcov = _marching_tets_from_cells(cx, cy, cz, cell_vals, G)
    return verts, faces


def poisson_surface_reconstruction(
    xyz: np.ndarray | jax.Array,
    normals: np.ndarray | jax.Array,
    rgb: Optional[np.ndarray | jax.Array] = None,
    grid_resolution: int = 128,
    screening_weight: float = 2.0,
    trim_density_percentile: float = 10.0,
    pcg_iters: int = 20,
    bbox_percentile: float = 0.5,
    out_ply: Optional[str | Path] = None,
) -> TriangleMesh:
    """Pure JAX-CUDA 3D FFT Screened Poisson Surface Reconstruction (COLMAP ``poisson_mesher``).

    Accepts either host NumPy arrays or device-resident ``jax.Array`` clouds (e.g. from
    ``fuse_dense_views(..., return_device_arrays=True)``).
    """
    G = int(grid_resolution)
    if G < 4:
        raise ValueError(f"grid_resolution must be >= 4 for Poisson meshing, got {grid_resolution}")

    # Batch-transfer device arrays cleanly when needed (preserves FP64 host bbox precision)
    if isinstance(xyz, jax.Array) or isinstance(normals, jax.Array) or isinstance(rgb, jax.Array):
        xyz_h, nrm_h, rgb_h = jax.device_get((xyz, normals, rgb))
    else:
        xyz_h, nrm_h, rgb_h = xyz, normals, rgb

    pts_raw = np.asarray(xyz_h)
    pts = pts_raw if pts_raw.dtype in (np.float32, np.float64) else pts_raw.astype(np.float64)
    nrms_raw = np.asarray(nrm_h)
    nrms = nrms_raw if nrms_raw.dtype in (np.float32, np.float64) else nrms_raw.astype(np.float32)
    rgb_arr = np.asarray(rgb_h, dtype=np.uint8) if rgb_h is not None else None

    if pts.ndim != 2 or pts.shape[1] != 3 or nrms.ndim != 2 or nrms.shape != pts.shape:
        raise ValueError(f"Expected matching (N, 3) xyz and normals, got {pts.shape} and {nrms.shape}")

    if nrms.dtype == np.float32:
        nrm_sq = np.einsum("ij,ij->i", nrms, nrms)
        if np.any(np.isinf(nrm_sq)):
            nrm_len = np.linalg.norm(nrms.astype(np.float64), axis=-1)
        else:
            nrm_len = np.sqrt(nrm_sq)
    else:
        nrm_len = np.linalg.norm(nrms, axis=-1)

    all_fin_pts = bool(np.isfinite(pts).all())
    all_fin_nrm = bool(np.isfinite(nrms).all()) and bool(np.isfinite(nrm_len).all())
    if all_fin_pts and all_fin_nrm and bool(np.all(nrm_len > 1e-8)):
        pass
    else:
        finite = (
            np.all(np.isfinite(pts), axis=-1)
            & np.all(np.isfinite(nrms), axis=-1)
            & np.isfinite(nrm_len)
            & (nrm_len > 1e-8)
        )
        if not bool(np.all(finite)):
            pts = pts[finite]
            nrms = nrms[finite]
            nrm_len = nrm_len[finite]
            if rgb_arr is not None:
                rgb_arr = rgb_arr[finite]

    if pts.shape[0] < 10:
        raise ValueError("Need at least 10 oriented points for Poisson meshing")

    if nrms.dtype == np.float32 and nrm_len.dtype == np.float32:
        nrms = nrms / nrm_len[:, None]
    else:
        nrms = (nrms / nrm_len[:, None]).astype(np.float32)

    # Robust percentile bounding box in a SINGLE percentile pass (preserves FP64 precision for FP64 UTM inputs)
    if bbox_percentile > 0.0 and pts.shape[0] >= 1000:
        bmin, bmax, q25, q75 = np.asarray(
            np.percentile(pts, [bbox_percentile, 100.0 - bbox_percentile, 25.0, 75.0], axis=0),
            dtype=np.float64,
        )
        iqr = np.maximum(q75 - q25, 1e-4)
        bmin = np.maximum(bmin, q25 - 4.0 * iqr)
        bmax = np.minimum(bmax, q75 + 4.0 * iqr)
        extent = float(np.max(bmax - bmin))
        center = 0.5 * (bmin + bmax)
        pad_extent = max(extent * 1.25, 1e-4) if np.isfinite(extent) else 1.0
        origin = center - 0.5 * pad_extent
        lo_cmp = origin.astype(pts.dtype) if pts.dtype == np.float32 else origin
        hi_cmp = (origin + pad_extent).astype(pts.dtype) if pts.dtype == np.float32 else (origin + pad_extent)
        in_box = (
            (pts[:, 0] >= lo_cmp[0]) & (pts[:, 0] <= hi_cmp[0])
            & (pts[:, 1] >= lo_cmp[1]) & (pts[:, 1] <= hi_cmp[1])
            & (pts[:, 2] >= lo_cmp[2]) & (pts[:, 2] <= hi_cmp[2])
        )
        n_in = int(np.sum(in_box))
        if n_in < pts.shape[0] and n_in >= 10:
            pts = pts[in_box]
            nrms = nrms[in_box]
            if rgb_arr is not None:
                rgb_arr = rgb_arr[in_box]
    else:
        bmin = pts.min(axis=0).astype(np.float64)
        bmax = pts.max(axis=0).astype(np.float64)
        extent = float(np.max(bmax - bmin))
        center = 0.5 * (bmin + bmax)
        pad_extent = max(extent * 1.25, 1e-4) if np.isfinite(extent) else 1.0
        origin = center - 0.5 * pad_extent

    scale = float(G - 1.0) / float(pad_extent)
    if pts.dtype == np.float32:
        pts_grid = (pts - origin.astype(np.float32)[None, :]) * np.float32(scale)
        pts_f32 = pts
    else:
        pts_grid = ((pts - origin[None, :]) * scale).astype(np.float32)
        pts_f32 = pts.astype(np.float32)

    # Power-of-2 bucket padding avoids recompiling 3D FFT Poisson when dense point count varies
    B = bucket_size(pts_grid.shape[0], min_bucket=65536)
    pts_pad, valid_pad = pad_with_mask(pts_grid, B, fill_value=1.0)
    nrms_pad = pad_array(nrms, B, fill_value=0.0)

    if rgb_arr is not None:
        rgb_pad = pad_array(rgb_arr, B, fill_value=0)
        pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j = jax.device_put(
            (pts_pad, nrms_pad, valid_pad, rgb_pad)
        )
    else:
        pts_pad_j, nrms_pad_j, valid_pad_j = jax.device_put((pts_pad, nrms_pad, valid_pad))
        rgb_pad_j = None

    eff_screen = float(screening_weight) if (np.isfinite(screening_weight) and screening_weight >= 0.0) else 2.0
    chi_j, density_j, iso_j = _solve_screened_poisson_3d_gpu(
        pts_pad_j,
        nrms_pad_j,
        valid_pad_j,
        np.float32(eff_screen),
        np.int32(max(1, int(pcg_iters))),
        G,
    )
    use_trim = trim_density_percentile > 0.0
    use_gpu_mt = G < 1024 and is_gpu_backend()

    rgb_grid_j: Optional[jnp.ndarray] = None
    cov_grid_j: Optional[jnp.ndarray] = None

    if use_gpu_mt:
        # Zero bitmask D2H, zero CPU unpack, zero cx/cy/cz H2D re-upload!
        val_j, active_j, n_act_j, total_tris_j = _poisson_active_grid_donate_gpu(
            chi_j,
            density_j,
            iso_j,
            pts_pad_j,
            valid_pad_j,
            np.float32(trim_density_percentile),
            G,
            use_trim,
        )
        del chi_j, density_j
        if rgb_pad_j is not None:
            rgb_grid_j, cov_grid_j = _splat_rgb_grid_gpu(pts_pad_j, rgb_pad_j, valid_pad_j, G)
        del pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j

        n_act_h, total_tris_h = jax.device_get((n_act_j, total_tris_j))
        n_act = int(n_act_h)
        total_tris = int(total_tris_h)
        if n_act > 0 and total_tris > 0:
            B_act = coarse_bucket_size(n_act, min_bucket=16384, factor=2)
            act_flat_j = _compact_active_cells_flat_gpu(active_j, B_act)
            del active_j
            verts_g, faces, v_colors, v_cov = _marching_tets_from_flat_gpu(
                val_j,
                act_flat_j,
                n_act,
                G,
                total_tris=total_tris,
                rgb_grid_j=rgb_grid_j,
                cov_grid_j=cov_grid_j,
            )
            del act_flat_j
        else:
            del active_j
            verts_g = np.zeros((0, 3), dtype=np.float32)
            faces = np.zeros((0, 3), dtype=np.int32)
            v_colors = None
            v_cov = None
    else:
        val_j, packed_active_j = _poisson_active_cells_donate_gpu(
            chi_j,
            density_j,
            iso_j,
            pts_pad_j,
            valid_pad_j,
            np.float32(trim_density_percentile),
            G,
            use_trim,
        )
        del chi_j, density_j
        if rgb_pad_j is not None:
            rgb_grid_j, cov_grid_j = _splat_rgb_grid_gpu(pts_pad_j, rgb_pad_j, valid_pad_j, G)
        del pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j

        # Download ONLY the ~2 MB uint32 active-cell bitmask instead of 134 MB full chi + density
        packed_np = np.asarray(jax.device_get(packed_active_j), dtype=np.uint32)
        del packed_active_j
        cx, cy, cz = _unpack_active_bitmask(packed_np)
        n_act = cx.shape[0]
        if n_act > 0:
            B_a = coarse_bucket_size(n_act, min_bucket=16384, factor=2)
            cx_j, cy_j, cz_j = jax.device_put(
                (
                    pad_array(cx, B_a, fill_value=0),
                    pad_array(cy, B_a, fill_value=0),
                    pad_array(cz, B_a, fill_value=0),
                )
            )
            cell_vals = np.asarray(
                jax.device_get(_gather_cell_vals_gpu(val_j, cx_j, cy_j, cz_j)), dtype=np.float32
            )[:n_act]
            verts_g, faces, v_colors, v_cov = _marching_tets_from_cells(
                cx, cy, cz, cell_vals, G, rgb_grid_j=rgb_grid_j, cov_grid_j=cov_grid_j
            )
        else:
            verts_g = np.zeros((0, 3), dtype=np.float32)
            faces = np.zeros((0, 3), dtype=np.int32)
            v_colors = None
            v_cov = None
    del val_j, rgb_grid_j, cov_grid_j

    verts_w = (verts_g.astype(np.float64) / scale + origin[None, :]).astype(np.float32)
    if rgb_arr is not None and verts_w.shape[0] > 0 and v_colors is not None and v_cov is not None:
        uncovered = ~v_cov
        n_unc = int(np.sum(uncovered))
        if n_unc > 0:
            if is_gpu_backend() and n_unc * pts_f32.shape[0] <= 64_000_000:
                B_p = coarse_bucket_size(pts_f32.shape[0], min_bucket=16384, factor=2)
                B_u = bucket_size(n_unc, min_bucket=64)
                pts_q_p = pad_array(pts_f32, B_p, fill_value=1.0e30)
                rgb_q_p = pad_array(rgb_arr, B_p, fill_value=0)
                unc_p = pad_array(verts_w[uncovered], B_u, fill_value=0.0)
                pts_q_j, rgb_q_j, unc_j = jax.device_put((pts_q_p, rgb_q_p, unc_p))
                v_colors[uncovered] = np.asarray(
                    jax.device_get(_nearest_rgb_small_query_gpu(pts_q_j, rgb_q_j, unc_j)), dtype=np.uint8
                )[:n_unc]
            else:
                from scipy.spatial import cKDTree

                tree = cKDTree(pts_f32)
                _, nn = tree.query(verts_w[uncovered], k=1, workers=-1)
                v_colors[uncovered] = rgb_arr[nn]

    mesh = TriangleMesh(vertices=verts_w, faces=faces, vertex_colors=v_colors)
    if out_ply is not None:
        write_mesh_ply(out_ply, mesh)
    return mesh


@pallax_jit(static_argnames=("G",))
def _solve_imls_tsdf_3d_gpu(
    pts_grid: jnp.ndarray,
    normals: jnp.ndarray,
    valid_mask: jnp.ndarray,
    trunc_voxels: jnp.ndarray,
    G: int,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure-GPU 1-pass IMLS/TSDF volumetric fusion (zero 3D FFTs, zero PCG iterations).

    Trilinearly splats ``[1, nx, ny, nz, dot(n, p)]`` onto a ``(G, G, G, 5)`` grid,
    applies a separable 5-tap binomial Gaussian filter along x/y/z, and evaluates the
    exact Gaussian-weighted Implicit Moving Least Squares signed distance
    ``chi(x) = -(n(x) . x - d(x)) / w(x)`` (positive inside, matching Poisson orientation).
    """
    finite_pt = (
        valid_mask
        & jnp.all(jnp.isfinite(pts_grid), axis=-1)
        & jnp.all(jnp.isfinite(normals), axis=-1)
    )
    pts_safe = jnp.where(finite_pt[:, None], pts_grid, jnp.float32(1.0))
    nrms_safe = jnp.where(finite_pt[:, None], normals, jnp.float32(0.0))
    vm = finite_pt.astype(jnp.float32)

    gc = jnp.clip(pts_safe, 1.0, G - 2.001)
    g0 = jnp.floor(gc).astype(jnp.int32)
    f = gc - g0.astype(jnp.float32)

    ndotp = jnp.sum(nrms_safe * gc, axis=-1, keepdims=True)
    ones_v = jnp.ones((pts_safe.shape[0], 1), dtype=jnp.float32)
    w_vals = jnp.concatenate([ones_v, nrms_safe, ndotp], axis=-1)  # (B, 5)
    grid = jnp.zeros((G, G, G, 5), dtype=jnp.float32)
    for dz in (0, 1):
        wz = f[:, 2] if dz == 1 else (1.0 - f[:, 2])
        iz = g0[:, 2] + dz
        for dy in (0, 1):
            wy = f[:, 1] if dy == 1 else (1.0 - f[:, 1])
            iy = g0[:, 1] + dy
            for dx in (0, 1):
                wx = f[:, 0] if dx == 1 else (1.0 - f[:, 0])
                ix = g0[:, 0] + dx
                w = wx * wy * wz * vm
                grid = grid.at[ix, iy, iz].add(w[:, None] * w_vals)

    # Separable 5-tap Gaussian smoothing [1, 4, 6, 4, 1] / 16 along x, y, z (zero FFTs!)
    def _blur_axis(arr: jnp.ndarray, axis: int) -> jnp.ndarray:
        p = jnp.pad(arr, [(2, 2) if i == axis else (0, 0) for i in range(arr.ndim)], mode="edge")
        sl = [slice(None)] * arr.ndim
        out = jnp.zeros_like(arr)
        for off, wt in ((0, 0.0625), (1, 0.25), (2, 0.375), (3, 0.25), (4, 0.0625)):
            sl[axis] = slice(off, off + G)
            out = out + jnp.float32(wt) * p[tuple(sl)]
        return out

    # Two 5-tap passes give sigma ~ 1.4 voxels, filling small inter-point gaps smoothly
    for _ in range(2):
        grid = _blur_axis(_blur_axis(_blur_axis(grid, 0), 1), 2)

    W = jnp.maximum(grid[..., 0], jnp.float32(0.0))
    Nx, Ny, Nz = grid[..., 1], grid[..., 2], grid[..., 3]
    D = grid[..., 4]

    coords = jnp.arange(G, dtype=jnp.float32)
    # Signed distance sdf(x) = (N . x - D) / W; negate so chi > 0 inside (matches Poisson!)
    num = D - (Nx * coords[:, None, None] + Ny * coords[None, :, None] + Nz * coords[None, None, :])
    n_len = jnp.sqrt(Nx * Nx + Ny * Ny + Nz * Nz)
    denom = jnp.maximum(n_len, jnp.maximum(W, jnp.float32(1e-6)))
    sdf_neg = num / denom
    trunc = jnp.maximum(trunc_voxels.astype(jnp.float32), jnp.float32(1.0))
    chi = jnp.where(W > jnp.float32(1e-6), jnp.clip(sdf_neg, -trunc, trunc), -trunc)
    return chi, W, jnp.float32(0.0)


def tsdf_surface_reconstruction(
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    grid_resolution: int = 128,
    trunc_voxels: float = 3.0,
    trim_density_percentile: float = 8.0,
    out_ply: Optional[str | Path] = None,
    bounding_box: Optional[Tuple[float, ...]] = None,
) -> TriangleMesh:
    """Fast pure-GPU IMLS/TSDF volumetric surface reconstruction (zero FFTs, zero CPU Qhull).

    Fuses oriented points into a 3D truncated implicit moving-least-squares volume and
    extracts a watertight colored triangle mesh entirely via GPU Marching Tetrahedra.
    """
    pts = np.asarray(xyz, dtype=np.float32)
    nrms = np.asarray(normals, dtype=np.float32)
    rgb_arr = np.asarray(rgb, dtype=np.uint8) if rgb is not None else None
    finite_mask = np.all(np.isfinite(pts), axis=-1) & np.all(np.isfinite(nrms), axis=-1)
    if not bool(np.all(finite_mask)):
        pts = pts[finite_mask]
        nrms = nrms[finite_mask]
        if rgb_arr is not None:
            rgb_arr = rgb_arr[finite_mask]
    nrm_len = np.linalg.norm(nrms, axis=-1, keepdims=True)
    valid_n = (nrm_len[:, 0] > 1e-6) & np.isfinite(nrm_len[:, 0])
    if not bool(np.all(valid_n)):
        pts = pts[valid_n]
        nrms = nrms[valid_n]
        nrm_len = nrm_len[valid_n]
        if rgb_arr is not None:
            rgb_arr = rgb_arr[valid_n]
    if pts.shape[0] < 10:
        raise ValueError("Need at least 10 finite oriented points for TSDF meshing")
    nrms = (nrms / np.maximum(nrm_len, 1e-6)).astype(np.float32, copy=False)

    G = int(grid_resolution)
    if bounding_box is not None:
        bb = tuple(float(v) for v in bounding_box)
        bmin = np.array(bb[:3], dtype=np.float64)
        bmax = np.array(bb[3:], dtype=np.float64)
        extent = float(np.max(bmax - bmin))
        center = 0.5 * (bmin + bmax)
        pad_extent = max(extent * 1.10, 1e-4) if np.isfinite(extent) else 1.0
        origin = center - 0.5 * pad_extent
    else:
        bmin = pts.min(axis=0).astype(np.float64)
        bmax = pts.max(axis=0).astype(np.float64)
        extent = float(np.max(bmax - bmin))
        center = 0.5 * (bmin + bmax)
        pad_extent = max(extent * 1.25, 1e-4) if np.isfinite(extent) else 1.0
        origin = center - 0.5 * pad_extent

    scale = float(G - 1.0) / float(pad_extent)
    pts_grid = (pts - origin.astype(np.float32)[None, :]) * np.float32(scale)
    pts_f32 = pts

    B = bucket_size(pts_grid.shape[0], min_bucket=65536)
    pts_pad, valid_pad = pad_with_mask(pts_grid, B, fill_value=1.0)
    nrms_pad = pad_array(nrms, B, fill_value=0.0)
    if rgb_arr is not None:
        rgb_pad = pad_array(rgb_arr, B, fill_value=0)
        pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j = jax.device_put(
            (pts_pad, nrms_pad, valid_pad, rgb_pad)
        )
    else:
        pts_pad_j, nrms_pad_j, valid_pad_j = jax.device_put((pts_pad, nrms_pad, valid_pad))
        rgb_pad_j = None

    chi_j, density_j, iso_j = _solve_imls_tsdf_3d_gpu(
        pts_pad_j, nrms_pad_j, valid_pad_j, np.float32(trunc_voxels), G
    )
    use_trim = trim_density_percentile > 0.0
    use_gpu_mt = G < 1024 and is_gpu_backend()
    rgb_grid_j: Optional[jnp.ndarray] = None
    cov_grid_j: Optional[jnp.ndarray] = None

    if use_gpu_mt:
        val_j, active_j, n_act_j, total_tris_j = _poisson_active_grid_donate_gpu(
            chi_j, density_j, iso_j, pts_pad_j, valid_pad_j,
            np.float32(trim_density_percentile), G, use_trim,
        )
        del chi_j, density_j
        if rgb_pad_j is not None:
            rgb_grid_j, cov_grid_j = _splat_rgb_grid_gpu(pts_pad_j, rgb_pad_j, valid_pad_j, G)
        del pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j
        n_act_h, total_tris_h = jax.device_get((n_act_j, total_tris_j))
        n_act, total_tris = int(n_act_h), int(total_tris_h)
        if n_act > 0 and total_tris > 0:
            B_act = coarse_bucket_size(n_act, min_bucket=16384, factor=2)
            act_flat_j = _compact_active_cells_flat_gpu(active_j, B_act)
            del active_j
            verts_g, faces, v_colors, v_cov = _marching_tets_from_flat_gpu(
                val_j, act_flat_j, n_act, G, total_tris=total_tris,
                rgb_grid_j=rgb_grid_j, cov_grid_j=cov_grid_j,
            )
            del act_flat_j
        else:
            del active_j
            verts_g = np.zeros((0, 3), dtype=np.float32)
            faces = np.zeros((0, 3), dtype=np.int32)
            v_colors = None
            v_cov = None
    else:
        val_j, packed_active_j = _poisson_active_cells_donate_gpu(
            chi_j, density_j, iso_j, pts_pad_j, valid_pad_j,
            np.float32(trim_density_percentile), G, use_trim,
        )
        del chi_j, density_j
        if rgb_pad_j is not None:
            rgb_grid_j, cov_grid_j = _splat_rgb_grid_gpu(pts_pad_j, rgb_pad_j, valid_pad_j, G)
        del pts_pad_j, nrms_pad_j, valid_pad_j, rgb_pad_j
        packed_np = np.asarray(jax.device_get(packed_active_j), dtype=np.uint32)
        del packed_active_j
        cx, cy, cz = _unpack_active_bitmask(packed_np)
        n_act = cx.shape[0]
        if n_act > 0:
            B_a = coarse_bucket_size(n_act, min_bucket=16384, factor=2)
            cx_j, cy_j, cz_j = jax.device_put(
                (pad_array(cx, B_a, fill_value=0), pad_array(cy, B_a, fill_value=0), pad_array(cz, B_a, fill_value=0))
            )
            cell_vals = np.asarray(
                jax.device_get(_gather_cell_vals_gpu(val_j, cx_j, cy_j, cz_j)), dtype=np.float32
            )[:n_act]
            verts_g, faces, v_colors, v_cov = _marching_tets_from_cells(
                cx, cy, cz, cell_vals, G, rgb_grid_j=rgb_grid_j, cov_grid_j=cov_grid_j
            )
        else:
            verts_g = np.zeros((0, 3), dtype=np.float32)
            faces = np.zeros((0, 3), dtype=np.int32)
            v_colors = None
            v_cov = None
    del val_j, rgb_grid_j, cov_grid_j

    verts_w = (verts_g.astype(np.float64) / scale + origin[None, :]).astype(np.float32)
    if rgb_arr is not None and verts_w.shape[0] > 0 and v_colors is not None and v_cov is not None:
        uncovered = ~v_cov
        n_unc = int(np.sum(uncovered))
        if n_unc > 0:
            if is_gpu_backend() and n_unc * pts_f32.shape[0] <= 64_000_000:
                B_p = coarse_bucket_size(pts_f32.shape[0], min_bucket=16384, factor=2)
                B_u = bucket_size(n_unc, min_bucket=64)
                pts_q_j, rgb_q_j, unc_j = jax.device_put(
                    (pad_array(pts_f32, B_p, fill_value=1.0e30), pad_array(rgb_arr, B_p, fill_value=0), pad_array(verts_w[uncovered], B_u, fill_value=0.0))
                )
                v_colors[uncovered] = np.asarray(
                    jax.device_get(_nearest_rgb_small_query_gpu(pts_q_j, rgb_q_j, unc_j)), dtype=np.uint8
                )[:n_unc]
            else:
                from scipy.spatial import cKDTree

                tree = cKDTree(pts_f32)
                _, nn = tree.query(verts_w[uncovered], k=1, workers=-1)
                v_colors[uncovered] = rgb_arr[nn]

    mesh = TriangleMesh(vertices=verts_w, faces=faces, vertex_colors=v_colors)
    if out_ply is not None:
        write_mesh_ply(out_ply, mesh)
    return mesh


# ---------------------------------------------------------------------------
# 2. Visibility-Guided 3D Delaunay Surface Reconstruction (COLMAP delaunay_mesher)
# ---------------------------------------------------------------------------

_DELAUNAY_FACE_LOCAL = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]], dtype=np.int32)


@pallax_jit
def _delaunay_visibility_gpu(
    pts_c: jnp.ndarray,            # (N_p, 3) centered points (fp64 when x64 else fp32)
    valid_n: jnp.ndarray,          # (N_p,) bool real point mask
    simplices_pad: jnp.ndarray,    # (T_p, 4) int32
    neighbors_pad: jnp.ndarray,    # (T_p, 4) int32
    valid_t: jnp.ndarray,          # (T_p,) bool
    cams_c_pad: jnp.ndarray,       # (C_p, 3) centered camera centers
    valid_cam: jnp.ndarray,        # (C_p,) bool
    ray_idx_pad: jnp.ndarray,      # (R_p,) int32 surface vertex indices for rays
    cam_of_ray_pad: jnp.ndarray,   # (R_p, 3) camera center paired with each ray
    valid_ray: jnp.ndarray,        # (R_p,) bool
    max_steps: jnp.ndarray,        # int32 scalar
    smooth_iters: jnp.ndarray,     # int32 scalar
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """GPU Delaunay edge-sliver + ray sampling + NN seeding + simplex walk + MRF smoothing + face orientation."""
    N_p = pts_c.shape[0]
    T_p = simplices_pad.shape[0]
    C_p = cams_c_pad.shape[0]
    R_p = ray_idx_pad.shape[0]
    dtype = pts_c.dtype

    tet_pts = pts_c[simplices_pad]  # (T_p, 4, 3)
    v3 = tet_pts[:, 3, :]
    a0 = tet_pts[:, 0, :] - v3
    a1 = tet_pts[:, 1, :] - v3
    a2 = tet_pts[:, 2, :] - v3
    c0 = jnp.cross(a1, a2)
    c1 = jnp.cross(a2, a0)
    c2 = jnp.cross(a0, a1)
    det = jnp.sum(a0 * c0, axis=-1)
    det_tol = 1e-18 if dtype == jnp.float64 else 1e-10
    valid_det = valid_t & (jnp.abs(det) > det_tol)
    inv_det = jnp.where(valid_det, 1.0 / jnp.where(valid_det, det, 1.0), 0.0)
    inv_m = jnp.stack([c0, c1, c2], axis=1) * inv_det[:, None, None]  # (T_p, 3, 3)

    # Compute exact max squared edge length & median over valid tetrahedra on GPU (eliminates ~28ms CPU work)
    e01 = a0 - a1
    e02 = a0 - a2
    e12 = a1 - a2
    edges_max_sq = jnp.maximum(
        jnp.maximum(jnp.maximum(jnp.sum(a0 * a0, axis=-1), jnp.sum(a1 * a1, axis=-1)), jnp.sum(a2 * a2, axis=-1)),
        jnp.maximum(jnp.maximum(jnp.sum(e01 * e01, axis=-1), jnp.sum(e02 * e02, axis=-1)), jnp.sum(e12 * e12, axis=-1)),
    )
    n_t_real = jnp.maximum(jnp.sum(valid_t, dtype=jnp.int32), jnp.int32(1))
    e_sorted = jnp.sort(jnp.where(valid_t, edges_max_sq, jnp.asarray(jnp.inf, dtype=dtype)))
    mid_hi = n_t_real // jnp.int32(2)
    mid_lo = (n_t_real - jnp.int32(1)) // jnp.int32(2)
    med_edge_sq = jnp.asarray(0.5, dtype=dtype) * (e_sorted[mid_lo] + e_sorted[mid_hi])
    med_edge = jnp.sqrt(jnp.maximum(med_edge_sq, jnp.asarray(0.0, dtype=dtype)))
    sliver_mask = valid_t & (edges_max_sq > jnp.asarray(16.0, dtype=dtype) * med_edge_sq)

    # Generate camera-to-surface free-space and behind-surface occupied query points on GPU
    p_ray = pts_c[ray_idx_pad]  # (R_p, 3)
    ray_vec = p_ray - cam_of_ray_pad
    ray_norm = jnp.sqrt(jnp.sum(ray_vec * ray_vec, axis=-1, keepdims=True))
    ray_dir = ray_vec / jnp.maximum(ray_norm, jnp.asarray(1e-8, dtype=dtype))

    free_alphas = jnp.asarray([0.25, 0.50, 0.75, 0.90], dtype=dtype)[None, :, None]
    q_free = (cam_of_ray_pad[:, None, :] + free_alphas * ray_vec[:, None, :]).reshape(-1, 3)
    valid_free = jnp.repeat(valid_ray, 4)

    behind_offs = jnp.stack(
        [jnp.asarray(0.4, dtype=dtype) * med_edge, jnp.asarray(1.1, dtype=dtype) * med_edge]
    )[None, :, None]
    q_occ = (p_ray[:, None, :] + behind_offs * ray_dir[:, None, :]).reshape(-1, 3)
    valid_occ = jnp.repeat(valid_ray, 2)
    occ_seed_v = jnp.repeat(ray_idx_pad, 2)

    # Bounding-box test + fused L2-resident FP32 nearest-vertex seeding on GPU (replaces ~19ms CPU cKDTree)
    pts_for_min = jnp.where(valid_n[:, None], pts_c, jnp.asarray(jnp.inf, dtype=dtype))
    pts_for_max = jnp.where(valid_n[:, None], pts_c, jnp.asarray(-jnp.inf, dtype=dtype))
    bmin = jnp.min(pts_for_min, axis=0)
    bmax = jnp.max(pts_for_max, axis=0)

    q_need = jnp.concatenate([cams_c_pad, q_free], axis=0)  # (C_p + 4*R_p, 3)
    Q_need = C_p + 4 * R_p
    pts_f32 = pts_c.astype(jnp.float32)
    px, py, pz = pts_f32[None, :, 0], pts_f32[None, :, 1], pts_f32[None, :, 2]
    p_norm2 = jnp.where(valid_n, jnp.sum(pts_f32 * pts_f32, axis=-1), jnp.float32(jnp.inf))
    q_need_f32 = q_need.astype(jnp.float32)
    chunk_q = 256
    n_chunks = (Q_need + chunk_q - 1) // chunk_q
    pad_q = n_chunks * chunk_q - Q_need
    q_ch = (
        jnp.pad(q_need_f32, ((0, pad_q), (0, 0))) if pad_q > 0 else q_need_f32
    ).reshape(n_chunks, chunk_q, 3)

    def _nn_chunk(qc):
        # XLA fuses 3-term dot + argmin with zero (chunk_q, N_p) HBM materialization
        dots = qc[:, 0:1] * px + qc[:, 1:2] * py + qc[:, 2:3] * pz
        return jnp.argmin(p_norm2[None, :] - jnp.float32(2.0) * dots, axis=-1).astype(jnp.int32)

    nn_need = jax.lax.map(_nn_chunk, q_ch).reshape(-1)[:Q_need]

    q_all_pad = jnp.concatenate([q_need, q_occ], axis=0)  # (Q_p, 3)
    Q_p = Q_need + 2 * R_p
    valid_q = jnp.concatenate([valid_cam, valid_free, valid_occ], axis=0)
    in_bb = valid_q & jnp.all((q_all_pad >= bmin[None, :]) & (q_all_pad <= bmax[None, :]), axis=-1)
    seed_vert_pad = jnp.where(in_bb, jnp.concatenate([nn_need, occ_seed_v], axis=0), jnp.int32(-1))

    q_free_w = jnp.concatenate(
        [
            jnp.where(valid_cam, jnp.float32(20.0), jnp.float32(0.0)),
            jnp.where(valid_free, jnp.float32(1.0), jnp.float32(0.0)),
            jnp.zeros((2 * R_p,), dtype=jnp.float32),
        ],
        axis=0,
    )
    q_occ_w = jnp.concatenate(
        [
            jnp.zeros((Q_need,), dtype=jnp.float32),
            jnp.where(valid_occ, jnp.float32(2.5), jnp.float32(0.0)),
        ],
        axis=0,
    )

    # Map each vertex strictly to a non-degenerate incident tetrahedron (matching CPU _locate_delaunay_simplices)
    default_tet = jnp.argmax(valid_det).astype(jnp.int32)
    t_ids = jnp.arange(T_p, dtype=jnp.int32)
    v2t = jnp.full((N_p,), default_tet, dtype=jnp.int32)
    for c_k in range(4):
        dst_v = jnp.where(valid_det, simplices_pad[:, c_k], jnp.int32(N_p))
        v2t = v2t.at[dst_v].set(t_ids, mode="drop")
    has_seed = seed_vert_pad >= jnp.int32(0)
    init_cur = jnp.where(has_seed, v2t[jnp.maximum(seed_vert_pad, jnp.int32(0))], jnp.int32(0))

    eps = -1e-12 if dtype == jnp.float64 else -1e-5
    init_state = DelaunayWalkState(
        step=jnp.int32(0),
        cur=init_cur,
        res=jnp.full((Q_p,), jnp.int32(-1), dtype=jnp.int32),
        alive=has_seed,
    )

    def _walk_cond(st: DelaunayWalkState) -> jnp.ndarray:
        return (st.step < max_steps) & jnp.any(st.alive)

    def _walk_body(st: DelaunayWalkState) -> DelaunayWalkState:
        d = q_all_pad - v3[st.cur]
        b012 = jnp.einsum("ij,ikj->ik", d, inv_m[st.cur])
        b0, b1, b2 = b012[:, 0], b012[:, 1], b012[:, 2]
        b3 = 1.0 - b0 - b1 - b2
        cur_ok = valid_det[st.cur]
        found = st.alive & cur_ok & (b0 >= eps) & (b1 >= eps) & (b2 >= eps) & (b3 >= eps)
        res_new = jnp.where(found, st.cur, st.res)
        still = st.alive & (~found) & cur_ok

        k = jnp.where(b1 < b0, jnp.int32(1), jnp.int32(0))
        mv = jnp.minimum(b0, b1)
        k = jnp.where(b2 < mv, jnp.int32(2), k)
        mv = jnp.minimum(mv, b2)
        k = jnp.where(b3 < mv, jnp.int32(3), k)

        nxt = neighbors_pad[st.cur, k]
        alive_new = still & (nxt >= jnp.int32(0))
        cur_new = jnp.where(alive_new, nxt, st.cur)
        return DelaunayWalkState(step=st.step + jnp.int32(1), cur=cur_new, res=res_new, alive=alive_new)

    fin_walk = jax.lax.while_loop(_walk_cond, _walk_body, init_state)
    hit_tet = jnp.where(fin_walk.res >= jnp.int32(0), fin_walk.res, jnp.int32(T_p))

    free_votes = jnp.where(valid_t & sliver_mask, jnp.float32(5.0), jnp.float32(0.0))
    free_votes = free_votes.at[hit_tet].add(q_free_w, mode="drop")
    occ_votes = jnp.zeros((T_p,), dtype=jnp.float32).at[hit_tet].add(q_occ_w, mode="drop")

    score = occ_votes - free_votes
    occupied = valid_t & (score > jnp.float32(0.0))
    strong = jnp.abs(score) > jnp.float32(3.0)
    nb_valid = neighbors_pad >= jnp.int32(0)
    nb_safe = jnp.maximum(neighbors_pad, jnp.int32(0))

    def _smooth_body(_it, occ):
        nb_occ = nb_valid & occ[nb_safe]
        nb_count = jnp.sum(nb_occ, axis=-1, dtype=jnp.int32)
        return valid_t & jnp.where(strong, occ, nb_count >= jnp.int32(2))

    occupied = jax.lax.fori_loop(0, smooth_iters, _smooth_body, occupied)

    # Extract & orient boundary faces between occupied and free/exterior tetrahedra on GPU
    face_local_j = jnp.asarray(_DELAUNAY_FACE_LOCAL, dtype=jnp.int32)
    is_bnd = occupied[:, None] & ((neighbors_pad < jnp.int32(0)) | (~occupied[nb_safe]))  # (T_p, 4)
    tri_v = simplices_pad[:, face_local_j]  # (T_p, 4, 3)
    v0 = pts_c[tri_v[:, :, 0]]
    v1 = pts_c[tri_v[:, :, 1]]
    v2 = pts_c[tri_v[:, :, 2]]
    v_opp = pts_c[simplices_pad]  # (T_p, 4, 3): vertex k is opposite face k
    n_f = jnp.cross(v1 - v0, v2 - v0)
    inward = jnp.sum(n_f * (v0 - v_opp), axis=-1) < 0.0
    tri_v_swapped = tri_v[:, :, jnp.array([0, 2, 1], dtype=jnp.int32)]
    tri_v_oriented = jnp.where(inward[:, :, None], tri_v_swapped, tri_v)
    n_bnd = jnp.sum(is_bnd, dtype=jnp.int32)
    return tri_v_oriented.reshape(-1, 3), is_bnd.reshape(-1), n_bnd


@pallax_jit(static_argnames=("B_out",))
def _compact_faces_i32_gpu(
    faces_all: jnp.ndarray,
    mask_all: jnp.ndarray,
    B_out: int,
) -> jnp.ndarray:
    """Prefix-sum compact valid ``(M, 3)`` int32 boundary faces into ``(B_out, 3)`` on GPU."""
    pos = jnp.cumsum(mask_all, dtype=jnp.int32) - jnp.int32(1)
    dst = jnp.where(mask_all, pos, jnp.int32(B_out))
    return jnp.zeros((B_out, 3), dtype=jnp.int32).at[dst].set(faces_all, mode="drop")


def _locate_delaunay_simplices(
    pts: np.ndarray,
    tet_pts: np.ndarray,
    simplices: np.ndarray,
    neighbors: np.ndarray,
    q_cams: np.ndarray,
    q_free: np.ndarray,
    q_occ: np.ndarray,
    occ_init_verts: np.ndarray,
    max_steps: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate containing tetrahedra via vectorized closed-form 3x3 inverses & visibility walk.

    Avoids SciPy's lazy ``Delaunay.transform`` construction (~450-500ms Cython per-simplex
    LAPACK loop on 75k tetrahedra) while matching ``Delaunay.find_simplex`` identically.
    """
    T = simplices.shape[0]
    v3 = tet_pts[:, 3, :]
    a0 = tet_pts[:, 0, :] - v3
    a1 = tet_pts[:, 1, :] - v3
    a2 = tet_pts[:, 2, :] - v3
    c0 = np.cross(a1, a2)
    c1 = np.cross(a2, a0)
    c2 = np.cross(a0, a1)
    det = np.einsum("ij,ij->i", a0, c0)
    valid_det = np.abs(det) > 1e-18
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

    # Pack [v3, c0/det, c1/det, c2/det] contiguously (T, 4, 3) for single-cache-line gathers
    inv_t = np.empty((T, 4, 3), dtype=np.float64)
    inv_t[:, 0, :] = v3
    inv_t[:, 1, :] = c0 * inv_det[:, None]
    inv_t[:, 2, :] = c1 * inv_det[:, None]
    inv_t[:, 3, :] = c2 * inv_det[:, None]

    # Map each vertex to an incident non-degenerate tetrahedron for O(1)-hop walk seeding
    default_tet = int(np.argmax(valid_det)) if np.any(valid_det) else 0
    v2t = np.full(pts.shape[0], default_tet, dtype=np.int32)
    valid_ids = np.nonzero(valid_det)[0].astype(np.int32)
    if valid_ids.size > 0:
        valid_s = simplices[valid_ids]
        v2t[valid_s[:, 0]] = valid_ids
        v2t[valid_s[:, 1]] = valid_ids
        v2t[valid_s[:, 2]] = valid_ids
        v2t[valid_s[:, 3]] = valid_ids

    n_cam = q_cams.shape[0]
    n_free = q_free.shape[0]
    q_all = np.concatenate([q_cams, q_free, q_occ], axis=0)
    Q = q_all.shape[0]
    res = np.full(Q, -1, dtype=np.int32)

    bmin = pts.min(axis=0)
    bmax = pts.max(axis=0)
    in_bb = np.all((q_all >= bmin) & (q_all <= bmax), axis=-1)
    active = np.nonzero(in_bb)[0]
    if active.size == 0:
        return res[:n_cam], res[n_cam : n_cam + n_free], res[n_cam + n_free :]

    occ_start = n_cam + n_free
    is_occ_act = active >= occ_start
    cur = np.empty(active.size, dtype=np.int32)
    if np.any(is_occ_act):
        cur[is_occ_act] = v2t[occ_init_verts[active[is_occ_act] - occ_start]]
    need_tree = ~is_occ_act
    if np.any(need_tree):
        from scipy.spatial import cKDTree

        pt_tree = cKDTree(pts)
        _, nn = pt_tree.query(q_all[active[need_tree]], k=1, workers=-1)
        cur[need_tree] = v2t[nn]

    q_act = q_all[active]
    eps = -1e-12
    for _ in range(max_steps):
        if active.size == 0:
            break
        t_blk = inv_t[cur]
        d = q_act - t_blk[:, 0, :]
        b012 = np.einsum("ij,ikj->ik", d, t_blk[:, 1:, :])
        b0, b1, b2 = b012[:, 0], b012[:, 1], b012[:, 2]
        b3 = 1.0 - b0 - b1 - b2
        cur_ok = valid_det[cur]
        inside = cur_ok & (b0 >= eps) & (b1 >= eps) & (b2 >= eps) & (b3 >= eps)
        if np.any(inside):
            res[active[inside]] = cur[inside]
        rem = ~inside
        if not np.any(rem):
            break
        b0r, b1r, b2r, b3r = b0[rem], b1[rem], b2[rem], b3[rem]
        k = np.where(b1r < b0r, 1, 0)
        mv = np.minimum(b0r, b1r)
        k = np.where(b2r < mv, 2, k)
        mv = np.minimum(mv, b2r)
        k = np.where(b3r < mv, 3, k)
        nxt = neighbors[cur[rem], k]
        alive = (nxt >= 0) & cur_ok[rem]
        active = active[rem][alive]
        q_act = q_act[rem][alive]
        cur = nxt[alive]

    return res[:n_cam], res[n_cam : n_cam + n_free], res[n_cam + n_free :]


def _unique_rows_3d_rounded(pts: np.ndarray) -> np.ndarray:
    """Fast C-level row deduplication on 9-decimal-rounded ``(N, 3)`` float64 via 24-byte void view."""
    rounded = np.ascontiguousarray(np.round(pts, 9), dtype=np.float64)
    # Canonicalize -0.0 -> +0.0 so byte equality matches numerical float equality identically
    rounded += 0.0
    void_view = rounded.view(np.dtype((np.void, 24))).ravel()
    _, uniq_idx = np.unique(void_view, return_index=True)
    return uniq_idx


@dataclass
class _DelaunayPrep:
    """CPU-side Delaunay triangulation payload safe to build in a background thread."""

    pts: np.ndarray
    centered: np.ndarray
    cams_c: np.ndarray
    simplices: np.ndarray
    neighbors: np.ndarray
    ray_idx: np.ndarray
    cam_of_ray: np.ndarray
    rgb: Optional[np.ndarray]
    is_empty: bool = False


def _prepare_delaunay_triangulation(
    xyz: np.ndarray,
    camera_centers: np.ndarray,
    point_cam_indices: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray] = None,
    max_input_points: int = 12000,
    seed: int = 0,
) -> _DelaunayPrep:
    """Pure-CPU / GIL-free C Qhull tetrahedralization and ray-camera pairing (zero JAX calls)."""
    pts = np.asarray(xyz, dtype=np.float64)
    cams = np.asarray(camera_centers, dtype=np.float64)
    rgb_arr = np.asarray(rgb, dtype=np.uint8) if rgb is not None else None
    pci_arr = np.asarray(point_cam_indices, dtype=np.int64) if point_cam_indices is not None else None

    finite_pts = np.all(np.isfinite(pts), axis=-1)
    if not bool(np.all(finite_pts)):
        pts = pts[finite_pts]
        if rgb_arr is not None:
            rgb_arr = rgb_arr[finite_pts]
        if pci_arr is not None:
            pci_arr = pci_arr[finite_pts]

    if cams.shape[0] > 0:
        n_cams_orig = cams.shape[0]
        finite_cams = np.all(np.isfinite(cams), axis=-1)
        if pci_arr is not None:
            in_range = (pci_arr >= 0) & (pci_arr < n_cams_orig)
            safe_pci = np.where(in_range, pci_arr, 0)
            valid_cam_mask = in_range & finite_cams[safe_pci]
            if not bool(np.all(valid_cam_mask)):
                pts = pts[valid_cam_mask]
                if rgb_arr is not None:
                    rgb_arr = rgb_arr[valid_cam_mask]
                pci_arr = pci_arr[valid_cam_mask]
            if not bool(np.all(finite_cams)):
                remap = np.full(n_cams_orig, -1, dtype=np.int64)
                remap[finite_cams] = np.arange(int(np.sum(finite_cams)), dtype=np.int64)
                pci_arr = remap[pci_arr]
        cams = cams[finite_cams]
    if cams.shape[0] == 0:
        raise ValueError("Need at least 1 finite camera center for Delaunay meshing")
    rgb = rgb_arr
    point_cam_indices = pci_arr

    N = pts.shape[0]
    if N < 10:
        raise ValueError("Need at least 10 finite 3D points for Delaunay meshing")

    def _empty_prep() -> _DelaunayPrep:
        z3 = np.zeros((0, 3), dtype=np.float64)
        z4 = np.zeros((0, 4), dtype=np.int32)
        return _DelaunayPrep(
            pts=z3,
            centered=z3,
            cams_c=z3,
            simplices=z4,
            neighbors=z4,
            ray_idx=np.zeros((0,), dtype=np.int32),
            cam_of_ray=z3,
            rgb=np.zeros((0, 3), dtype=np.uint8) if rgb is not None else None,
            is_empty=True,
        )

    # Subsample-first dedup fast path: avoids O(N log N) dedup across 60k+ points when the
    # deterministic subsample is already duplicate-free (standard fused MVS clouds), falling
    # back to exact full-cloud dedup whenever any duplicate is detected.
    if N > max_input_points:
        rng = np.random.default_rng(seed)
        sel = rng.choice(N, size=max_input_points, replace=False)
        pts_sub = pts[sel]
        uniq_sub = _unique_rows_3d_rounded(pts_sub)
        if uniq_sub.size == max_input_points:
            pts = pts_sub
            if rgb is not None:
                rgb = rgb[sel]
            if point_cam_indices is not None:
                point_cam_indices = point_cam_indices[sel]
            N = pts.shape[0]
        else:
            uniq_idx = _unique_rows_3d_rounded(pts)
            if uniq_idx.size < N:
                uniq_idx.sort()
                pts = pts[uniq_idx]
                if rgb is not None:
                    rgb = rgb[uniq_idx]
                if point_cam_indices is not None:
                    point_cam_indices = point_cam_indices[uniq_idx]
                N = pts.shape[0]
            if N < 4:
                return _empty_prep()
            if N > max_input_points:
                rng = np.random.default_rng(seed)
                sel = rng.choice(N, size=max_input_points, replace=False)
                pts = pts[sel]
                if rgb is not None:
                    rgb = rgb[sel]
                if point_cam_indices is not None:
                    point_cam_indices = point_cam_indices[sel]
                N = pts.shape[0]
    else:
        uniq_idx = _unique_rows_3d_rounded(pts)
        if uniq_idx.size < N:
            uniq_idx.sort()
            pts = pts[uniq_idx]
            if rgb is not None:
                rgb = rgb[uniq_idx]
            if point_cam_indices is not None:
                point_cam_indices = point_cam_indices[uniq_idx]
            N = pts.shape[0]
        if N < 4:
            return _empty_prep()

    # Check non-coplanar rank via O(N) 3x3 Gram eigendecomposition (30x faster than full (N,3) SVD)
    pts_center = pts.mean(axis=0, keepdims=True)
    centered = pts - pts_center
    scale_p = float(np.max(np.abs(centered)))
    if scale_p <= 1e-12:
        return _empty_prep()
    u_norm = centered / scale_p
    gram_evals = np.linalg.eigvalsh(u_norm.T @ u_norm)
    if gram_evals.size < 3 or float(gram_evals[2]) <= 0.0 or float(max(gram_evals[0], 0.0)) <= 1e-16 * float(gram_evals[2]):
        return _empty_prep()

    from scipy.spatial import Delaunay, QhullError

    try:
        tri = Delaunay(centered)
    except QhullError:
        try:
            tri = Delaunay(centered, qhull_options="QJ")
        except QhullError:
            return _empty_prep()
    simplices = tri.simplices.astype(np.int32, copy=False)  # (T, 4)
    neighbors = tri.neighbors.astype(np.int32, copy=False)  # (T, 4): opposite neighbor of vertex k (-1 on hull)
    if simplices.shape[0] == 0:
        return _empty_prep()

    cams_c = cams - pts_center
    n_rays = min(centered.shape[0], 4000)
    rng_r = np.random.default_rng(seed + 1)
    ray_idx = (
        rng_r.choice(centered.shape[0], size=n_rays, replace=False)
        if centered.shape[0] > n_rays
        else np.arange(centered.shape[0])
    ).astype(np.int32, copy=False)
    if point_cam_indices is not None:
        cam_of_ray = cams_c[point_cam_indices[ray_idx]]
    elif cams_c.shape[0] <= 256:
        # Fast BLAS distance argmin avoids cKDTree construction for small/medium camera sets
        p_r = centered[ray_idx]
        c_sq = np.einsum("ij,ij->i", cams_c, cams_c)[None, :]
        c_nn = np.argmin(c_sq - 2.0 * (p_r @ cams_c.T), axis=1)
        cam_of_ray = cams_c[c_nn]
    else:
        from scipy.spatial import cKDTree

        cam_tree = cKDTree(cams_c)
        _, c_nn = cam_tree.query(centered[ray_idx], k=1)
        cam_of_ray = cams_c[c_nn]

    return _DelaunayPrep(
        pts=pts,
        centered=centered,
        cams_c=cams_c,
        simplices=simplices,
        neighbors=neighbors,
        ray_idx=ray_idx,
        cam_of_ray=cam_of_ray,
        rgb=rgb,
        is_empty=False,
    )


def _finish_delaunay_from_prep(
    prep: _DelaunayPrep,
    *,
    smooth_iters: int = 3,
    out_ply: Optional[str | Path] = None,
) -> TriangleMesh:
    """Complete Delaunay visibility voting, MRF smoothing, boundary extraction, and optional PLY export."""
    if prep.is_empty:
        m = TriangleMesh(
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            vertex_colors=np.zeros((0, 3), dtype=np.uint8) if prep.rgb is not None else None,
        )
        if out_ply is not None:
            write_mesh_ply(out_ply, m)
        return m

    pts = prep.pts
    centered = prep.centered
    cams_c = prep.cams_c
    simplices = prep.simplices
    neighbors = prep.neighbors
    ray_idx = prep.ray_idx
    cam_of_ray = prep.cam_of_ray
    rgb = prep.rgb
    T = simplices.shape[0]

    faces_out_raw: Optional[np.ndarray] = None

    if is_gpu_backend() and T >= 4096:
        # Unit-scaled FP32 GPU visibility walk (2x lower HBM traffic on A100, 16x higher ALU on Ada/Turing)
        inv_s = 1.0 / max(float(np.max(np.abs(centered))), 1e-12)
        centered_u32 = (centered * inv_s).astype(np.float32)
        cams_u32 = (cams_c * inv_s).astype(np.float32)
        cor_u32 = (cam_of_ray * inv_s).astype(np.float32)
        B_n = coarse_bucket_size(centered.shape[0], min_bucket=4096, factor=2)
        B_t = coarse_bucket_size(T, min_bucket=16384, factor=2)
        B_c = coarse_bucket_size(cams_c.shape[0], min_bucket=16, factor=2)
        B_r = coarse_bucket_size(ray_idx.shape[0], min_bucket=4096, factor=2)

        pts_p, valid_n_p = pad_with_mask(centered_u32, B_n, fill_value=0.0)
        simp_p, valid_t_p = pad_with_mask(simplices, B_t, fill_value=0)
        nb_p = pad_array(neighbors, B_t, fill_value=-1)
        cams_p, valid_c_p = pad_with_mask(cams_u32, B_c, fill_value=0.0)
        ridx_p, valid_r_p = pad_with_mask(ray_idx, B_r, fill_value=0)
        cor_p = pad_array(cor_u32, B_r, fill_value=0.0)

        (
            pts_j,
            vn_j,
            simp_j,
            nb_j,
            vt_j,
            cams_j,
            vc_j,
            ridx_j,
            cor_j,
            vr_j,
        ) = jax.device_put(
            (pts_p, valid_n_p, simp_p, nb_p, valid_t_p, cams_p, valid_c_p, ridx_p, cor_p, valid_r_p)
        )
        faces_all_j, is_bnd_j, n_bnd_j = _delaunay_visibility_gpu(
            pts_j,
            vn_j,
            simp_j,
            nb_j,
            vt_j,
            cams_j,
            vc_j,
            ridx_j,
            cor_j,
            vr_j,
            np.int32(256),
            np.int32(max(0, int(smooth_iters))),
        )
        n_bnd = int(jax.device_get(n_bnd_j))
        if n_bnd > 0:
            B_f = coarse_bucket_size(n_bnd, min_bucket=16384, factor=2)
            faces_comp_j = _compact_faces_i32_gpu(faces_all_j, is_bnd_j, B_f)
            faces_out_raw = np.asarray(jax.device_get(faces_comp_j), dtype=np.int32)[:n_bnd]
        else:
            faces_out_raw = np.zeros((0, 3), dtype=np.int32)
    else:
        # CPU fallback: compute tet edge quality, ray-marching samples, and walk on host
        tet_pts = centered[simplices]  # (T, 4, 3)
        edge_diff = tet_pts[:, [0, 0, 0, 1, 1, 2]] - tet_pts[:, [1, 2, 3, 2, 3, 3]]
        edges_max_sq = np.max(np.einsum("ijk,ijk->ij", edge_diff, edge_diff), axis=-1)
        med_edge_sq = float(np.median(edges_max_sq))
        med_edge = float(np.sqrt(med_edge_sq))
        sliver_mask = edges_max_sq > 16.0 * med_edge_sq

        p_ray = centered[ray_idx]
        ray_vec = p_ray - cam_of_ray
        ray_dir = ray_vec / np.maximum(np.linalg.norm(ray_vec, axis=-1, keepdims=True), 1e-8)

        free_alphas = np.array([0.25, 0.50, 0.75, 0.90], dtype=np.float64)[None, :, None]
        q_free = (cam_of_ray[:, None, :] + free_alphas * ray_vec[:, None, :]).reshape(-1, 3)
        behind_offs = np.array([0.4 * med_edge, 1.1 * med_edge], dtype=np.float64)[None, :, None]
        q_occ = (p_ray[:, None, :] + behind_offs * ray_dir[:, None, :]).reshape(-1, 3)
        occ_init_verts = np.repeat(ray_idx, 2)

        cam_tets, s_free, s_occ = _locate_delaunay_simplices(
            centered, tet_pts, simplices, neighbors, cams_c, q_free, q_occ, occ_init_verts
        )

        # Accumulate camera, free-space, and behind-surface visibility votes via fast bincount
        free_votes = np.where(sliver_mask, 5.0, 0.0).astype(np.float32)
        occ_votes = np.zeros(T, dtype=np.float32)
        valid_cams = cam_tets >= 0
        if np.any(valid_cams):
            free_votes += (np.bincount(cam_tets[valid_cams], minlength=T) * 20.0).astype(np.float32)
        valid_free = s_free >= 0
        if np.any(valid_free):
            free_votes += np.bincount(s_free[valid_free], minlength=T).astype(np.float32)
        valid_occ = s_occ >= 0
        if np.any(valid_occ):
            occ_votes += (np.bincount(s_occ[valid_occ], minlength=T) * 2.5).astype(np.float32)

        # Initial binary classification (occupied = True) + MRF neighbor smoothing
        score = occ_votes - free_votes
        occupied = score > 0.0
        strong = np.abs(score) > 3.0
        nb_valid = neighbors >= 0
        nb_safe = np.maximum(neighbors, 0)
        for _ in range(smooth_iters):
            nb_occ = nb_valid & occupied[nb_safe]
            nb_count = np.sum(nb_occ, axis=-1)
            occupied = np.where(strong, occupied, nb_count >= 2)

        # Extract all shared triangular faces between an occupied tet and a free-space (or exterior) tet
        faces_list: List[np.ndarray] = []
        occ_idx = np.nonzero(occupied)[0]
        for k in range(4):
            nb = neighbors[occ_idx, k]
            is_boundary = (nb < 0) | (~occupied[np.maximum(nb, 0)])
            b_tets = occ_idx[is_boundary]
            if b_tets.shape[0] == 0:
                continue
            tri_v = simplices[b_tets][:, _DELAUNAY_FACE_LOCAL[k]]  # (B, 3)
            # Orient face outward (away from the 4th vertex of the occupied tetrahedron!)
            v0, v1, v2 = centered[tri_v[:, 0]], centered[tri_v[:, 1]], centered[tri_v[:, 2]]
            v_opp = centered[simplices[b_tets, k]]
            n_f = np.cross(v1 - v0, v2 - v0)
            inward = np.sum(n_f * (v0 - v_opp), axis=-1) < 0.0
            tri_v_oriented = np.where(inward[:, None], tri_v[:, [0, 2, 1]], tri_v)
            faces_list.append(tri_v_oriented)

        faces_out_raw = (
            np.concatenate(faces_list, axis=0).astype(np.int32)
            if faces_list
            else np.zeros((0, 3), dtype=np.int32)
        )

    if faces_out_raw.shape[0] == 0:
        mesh = TriangleMesh(pts.astype(np.float32), np.zeros((0, 3), dtype=np.int32), rgb)
    else:
        # O(N + F) LUT compaction preserving sorted vertex order identically to np.unique
        used_mask = np.zeros(pts.shape[0], dtype=bool)
        used_mask[faces_out_raw.ravel()] = True
        used_v = np.nonzero(used_mask)[0]
        remap = np.empty(pts.shape[0], dtype=np.int32)
        remap[used_v] = np.arange(used_v.size, dtype=np.int32)
        verts_out = pts[used_v].astype(np.float32)
        faces_out = remap[faces_out_raw]
        cols_out = np.asarray(rgb, dtype=np.uint8)[used_v] if rgb is not None else None
        mesh = TriangleMesh(vertices=verts_out, faces=faces_out, vertex_colors=cols_out)

    if out_ply is not None:
        write_mesh_ply(out_ply, mesh)
    return mesh


def delaunay_surface_reconstruction(
    xyz: np.ndarray | jax.Array,
    camera_centers: np.ndarray | jax.Array,
    point_cam_indices: Optional[np.ndarray] = None,
    rgb: Optional[np.ndarray | jax.Array] = None,
    max_input_points: int = 12000,
    smooth_iters: int = 3,
    out_ply: Optional[str | Path] = None,
    seed: int = 0,
) -> TriangleMesh:
    """Visibility-guided 3D Delaunay tetrahedralization meshing (COLMAP ``delaunay_mesher``).

    Classifies 3D Delaunay tetrahedra into free-space vs occupied via camera-to-surface
    visibility voting and neighbor smoothing, then extracts the oriented boundary surface.
    """
    if isinstance(xyz, jax.Array) or isinstance(camera_centers, jax.Array) or isinstance(rgb, jax.Array):
        xyz, camera_centers, rgb = jax.device_get((xyz, camera_centers, rgb))

    prep = _prepare_delaunay_triangulation(
        np.asarray(xyz),
        np.asarray(camera_centers),
        point_cam_indices=point_cam_indices,
        rgb=np.asarray(rgb) if rgb is not None else None,
        max_input_points=max_input_points,
        seed=seed,
    )
    return _finish_delaunay_from_prep(prep, smooth_iters=smooth_iters, out_ply=out_ply)


def count_meshable_points(
    xyz: np.ndarray | jax.Array,
    normals: Optional[np.ndarray | jax.Array] = None,
    *,
    method: str = "poisson",
    min_count: Optional[int] = None,
) -> int:
    """Count finite 3D points (and valid non-zero unit normals for Poisson) suitable for meshing.

    When ``min_count`` is set, scans in chunks and stops as soon as at least ``min_count``
    valid points are found (otherwise returns the exact total count).
    """
    if isinstance(xyz, jax.Array) or isinstance(normals, jax.Array):
        xyz, normals = jax.device_get((xyz, normals))
    pts_raw = np.asarray(xyz)
    pts = pts_raw if pts_raw.dtype in (np.float32, np.float64) else pts_raw.astype(np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return 0

    is_poisson = str(method).strip().lower() == "poisson"
    nrm: Optional[np.ndarray] = None
    if is_poisson:
        if normals is None:
            return 0
        nrm_raw = np.asarray(normals)
        nrm = nrm_raw if nrm_raw.dtype in (np.float32, np.float64) else nrm_raw.astype(np.float64)
        if nrm.shape != pts.shape:
            return 0

    def _count_slice(p_sl: np.ndarray, n_sl: Optional[np.ndarray]) -> int:
        finite_xyz = np.isfinite(p_sl[:, 0]) & np.isfinite(p_sl[:, 1]) & np.isfinite(p_sl[:, 2])
        if not is_poisson:
            return int(np.sum(finite_xyz))
        assert n_sl is not None
        finite_nrm = np.isfinite(n_sl[:, 0]) & np.isfinite(n_sl[:, 1]) & np.isfinite(n_sl[:, 2])
        if n_sl.dtype == np.float32:
            n2 = np.einsum("ij,ij->i", n_sl, n_sl)
            if np.any(np.isinf(n2)):
                n_ok = np.linalg.norm(n_sl.astype(np.float64), axis=-1) > 1e-8
            else:
                n_ok = n2 > np.float32(1e-16)
        else:
            n_ok = np.linalg.norm(n_sl, axis=-1) > 1e-8
        return int(np.sum(finite_xyz & finite_nrm & n_ok))

    n_total = pts.shape[0]
    if min_count is not None and min_count > 0 and n_total > 128:
        target = int(min_count)
        acc = 0
        # Fast probe on first 64 points, then exponentially growing chunks
        pos = 0
        step = max(64, target * 4)
        while pos < n_total:
            end = min(n_total, pos + step)
            acc += _count_slice(pts[pos:end], nrm[pos:end] if nrm is not None else None)
            if acc >= target:
                return acc
            pos = end
            step = min(65536, step * 4)
        return acc

    return _count_slice(pts, nrm)

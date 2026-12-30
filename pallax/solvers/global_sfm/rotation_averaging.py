"""View-graph triplet filtering, MST initialization, and SO(3) global rotation averaging."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.buckets import bucket_size, camera_bucket_size, dummy_spread
from pallax.kernels.compilation import pallax_jit
from pallax.config import GlobalSfMConfig as GlobalSfMConfig
from pallax.geometry.se3 import rodrigues_to_rotmat, rotmat_to_rodrigues, skew
from pallax.geometry.triangulation import _inv_sym_3x3
from pallax.geometry.two_view import TwoViewGeometry
from pallax.solvers.bundle_adjustment.common import _run_pcg_linear_solve
from pallax.types import x64_context


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _RotAvgCarry:
    """Internal rotation-averaging LM carry preserving edge/gravity residuals across steps."""

    it: jax.Array
    Rs: jax.Array
    r: jax.Array
    r2: jax.Array
    rg: jax.Array
    rg2: jax.Array
    lam: jax.Array
    eff_step: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _RotAvgInnerCarry:
    """Internal inner damping trial carry for SO(3) rotation averaging."""

    trial: jax.Array
    Rs: jax.Array
    r: jax.Array
    r2: jax.Array
    rg: jax.Array
    rg2: jax.Array
    lam: jax.Array
    step: jax.Array
    accepted: jax.Array


def _rot_align_vectors(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """Return minimal rotation matrix ``R`` in SO(3) satisfying ``R @ v_src == v_dst``."""
    a = np.asarray(v_src, dtype=np.float64).reshape(3)
    b = np.asarray(v_dst, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return np.eye(3, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-12:
        # 180-degree rotation around any axis orthogonal to a
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - dot) / max(s * s, 1e-24))


def _rot_err_deg_np(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip(0.5 * (np.trace(R1 @ R2.T) - 1.0), -1.0, 1.0))
    return math.degrees(math.acos(tr))


def _get_dir_R(R_map: Dict[Tuple[int, int], np.ndarray], a: int, b: int) -> np.ndarray:
    """Return relative rotation ``R_{a->b}`` from canonical ``(u<v)`` rotation dict."""
    if a < b:
        return R_map[(a, b)]
    return R_map[(b, a)].T


def _compute_triplet_stats(
    edge_rotations: Dict[Tuple[int, int], np.ndarray],
    max_triplet_err_deg: float = 8.0,
    edge_thresholds_deg: Optional[Dict[Tuple[int, int], float]] = None,
) -> Dict[Tuple[int, int], Tuple[int, int, float]]:
    """Vectorized Chiba-Nishizeki 3-cycle stats: ``{edge: (n_good, n_tot, med_err_deg)}``."""
    if not edge_rotations:
        return {}
    edge_keys = list(edge_rotations.keys())
    E = len(edge_keys)
    adj: Dict[int, Set[int]] = defaultdict(set)
    R_both = np.empty((2 * E, 3, 3), dtype=np.float64)
    dir_idx: Dict[Tuple[int, int], int] = {}
    dir_to_edge = np.empty(2 * E, dtype=np.int32)

    for e_idx, (i, j) in enumerate(edge_keys):
        adj[i].add(j)
        adj[j].add(i)
        R = edge_rotations[(i, j)]
        R_both[2 * e_idx] = R
        R_both[2 * e_idx + 1] = R.T
        dir_idx[(i, j)] = 2 * e_idx
        dir_idx[(j, i)] = 2 * e_idx + 1
        dir_to_edge[2 * e_idx] = e_idx
        dir_to_edge[2 * e_idx + 1] = e_idx

    deg = {n: len(nbs) for n, nbs in adj.items()}
    out_adj: Dict[int, Set[int]] = {
        u: {v for v in nbs if (deg[v], v) > (deg[u], u)} for u, nbs in adj.items()
    }

    tri_ij: List[int] = []
    tri_jk: List[int] = []
    tri_ki: List[int] = []
    for u, u_out in out_adj.items():
        if not u_out:
            continue
        for v in u_out:
            common = u_out & out_adj[v]
            if not common:
                continue
            d_uv = dir_idx[(u, v)]
            for w in common:
                tri_ij.append(d_uv)
                tri_jk.append(dir_idx[(v, w)])
                tri_ki.append(dir_idx[(w, u)])

    if not tri_ij:
        return dict.fromkeys(edge_keys, (0, 0, 180.0))

    tri_ij_arr = np.asarray(tri_ij, dtype=np.int32)
    tri_jk_arr = np.asarray(tri_jk, dtype=np.int32)
    tri_ki_arr = np.asarray(tri_ki, dtype=np.int32)
    collect_exact_med = E <= 4000
    e_chunks: List[np.ndarray] = []
    a_chunks: List[np.ndarray] = []
    edge_total = np.zeros(E, dtype=np.int64)
    edge_good = np.zeros(E, dtype=np.int64)
    edge_err_sum = np.zeros(E, dtype=np.float64)
    edge_th = np.array(
        [
            float(edge_thresholds_deg.get(e, max_triplet_err_deg))
            if edge_thresholds_deg is not None
            else float(max_triplet_err_deg)
            for e in edge_keys
        ],
        dtype=np.float64,
    )

    chunk = 200_000
    n_tri = tri_ij_arr.shape[0]
    for s0 in range(0, n_tri, chunk):
        s1 = min(s0 + chunk, n_tri)
        dij = tri_ij_arr[s0:s1]
        djk = tri_jk_arr[s0:s1]
        dki = tri_ki_arr[s0:s1]
        R21 = np.einsum("tij,tjk->tik", R_both[djk], R_both[dij])
        tr = np.einsum("tij,tji->t", R_both[dki], R21)
        cos_ang = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(cos_ang))
        for d_arr in (dij, djk, dki):
            e_arr = dir_to_edge[d_arr]
            th_arr = edge_th[e_arr]
            good = ang_deg <= th_arr
            edge_total += np.bincount(e_arr, minlength=E)
            edge_err_sum += np.bincount(e_arr, weights=ang_deg, minlength=E)
            if np.any(good):
                edge_good += np.bincount(e_arr[good], minlength=E)
            if collect_exact_med:
                e_chunks.append(e_arr)
                a_chunks.append(ang_deg)

    med_arr = np.full(E, 180.0, dtype=np.float64)
    nz_edges = np.nonzero(edge_total > 0)[0]
    if nz_edges.size > 0:
        if collect_exact_med and e_chunks:
            all_e = np.concatenate(e_chunks, axis=0)
            all_a = np.concatenate(a_chunks, axis=0)
            ord_ea = np.lexsort((all_a, all_e))
            sorted_a = all_a[ord_ea]
            starts = np.zeros(E + 1, dtype=np.int64)
            starts[1:] = np.cumsum(edge_total)
            s_nz = starts[nz_edges]
            c_nz = edge_total[nz_edges]
            mid1 = s_nz + (c_nz - 1) // 2
            mid2 = s_nz + c_nz // 2
            med_arr[nz_edges] = 0.5 * (sorted_a[mid1] + sorted_a[mid2])
        else:
            med_arr[nz_edges] = edge_err_sum[nz_edges] / edge_total[nz_edges].astype(np.float64)

    return {
        e: (int(edge_good[e_idx]), int(edge_total[e_idx]), float(med_arr[e_idx]))
        for e_idx, e in enumerate(edge_keys)
    }


def _filter_view_graph_triplets(
    edges: Dict[Tuple[int, int], TwoViewGeometry],
    max_triplet_err_deg: float = 8.0,
    min_consistency: float = 0.25,
) -> Dict[Tuple[int, int], TwoViewGeometry]:
    """Filter inconsistent relative-rotation edges via vectorized Chiba-Nishizeki 3-cycle check."""
    if not edges:
        return {}
    stats = _compute_triplet_stats(
        {e: tvg.R for e, tvg in edges.items()},
        max_triplet_err_deg=max_triplet_err_deg,
    )
    kept: Dict[Tuple[int, int], TwoViewGeometry] = {}
    for e, tvg in edges.items():
        n_good, n_tot, _med = stats[e]
        if n_tot < 2 or (float(n_good) / float(n_tot)) >= min_consistency:
            kept[e] = tvg
    return kept if kept else dict(edges)


def _connected_components(edges: Dict[Tuple[int, int], TwoViewGeometry]) -> List[List[int]]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    visited: Set[int] = set()
    comps: List[List[int]] = []
    for n in sorted(adj.keys()):
        if n in visited:
            continue
        comp: List[int] = []
        q = deque([n])
        visited.add(n)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(adj[u]):
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comps.append(sorted(comp))
    comps.sort(key=len, reverse=True)
    return comps


def _mst_initial_rotations(
    num_nodes: int,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    R_ij: np.ndarray,
    weights: np.ndarray,
    gravity_dirs: Optional[np.ndarray] = None,
    gravity_weights: Optional[np.ndarray] = None,
    gravity_world: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Maximum-spanning-tree initialization of global rotations (gravity-aware when available)."""
    if num_nodes == 0:
        return np.zeros((0, 3, 3), dtype=np.float64), 0
    mst_w = weights.astype(np.float64).copy()
    has_g = (
        gravity_dirs is not None
        and gravity_weights is not None
        and np.any(gravity_weights > 0.0)
    )
    g_w = (
        np.asarray(gravity_world, dtype=np.float64)
        if gravity_world is not None
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    g_w = g_w / max(float(np.linalg.norm(g_w)), 1e-12)

    if has_g:
        # Score each edge & node by pairwise gravity consistency so bad edges and bad IMUs
        # never poison MST initialization or root selection.
        g_tol_rad = np.radians(5.0)
        node_g_good = np.zeros(num_nodes, dtype=np.int32)
        node_g_tot = np.zeros(num_nodes, dtype=np.int32)
        if edge_i.shape[0] > 0:
            has_both = (gravity_weights[edge_i] > 0.0) & (gravity_weights[edge_j] > 0.0)
            if np.any(has_both):
                eb = np.nonzero(has_both)[0]
                u_b = edge_i[eb]
                v_b = edge_j[eb]
                gu_pred = np.einsum("eij,ej->ei", R_ij[eb], gravity_dirs[u_b])
                cos_err = np.clip(np.sum(gu_pred * gravity_dirs[v_b], axis=-1), -1.0, 1.0)
                ang_err = np.arccos(cos_err)
                mst_w[eb] = mst_w[eb] / (1.0 + (ang_err / g_tol_rad) ** 4)
                node_g_tot += np.bincount(u_b, minlength=num_nodes).astype(np.int32)
                node_g_tot += np.bincount(v_b, minlength=num_nodes).astype(np.int32)
                good_b = ang_err <= np.radians(10.0)
                if np.any(good_b):
                    node_g_good += np.bincount(u_b[good_b], minlength=num_nodes).astype(np.int32)
                    node_g_good += np.bincount(v_b[good_b], minlength=num_nodes).astype(np.int32)
        # A gravity reading is trusted for hard MST snapping only when consistent with neighbors
        node_g_trusted = (gravity_weights > 0.0) & (
            (node_g_tot == 0) | (node_g_good >= np.maximum(1, node_g_tot // 3))
        )
    else:
        node_g_good = np.zeros(num_nodes, dtype=np.int32)
        node_g_trusted = np.zeros(num_nodes, dtype=bool)

    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree_adj: Dict[int, List[Tuple[int, np.ndarray]]] = defaultdict(list)
    order = np.argsort(-mst_w)
    for e in order:
        u, v = int(edge_i[e]), int(edge_j[e])
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            tree_adj[u].append((v, R_ij[e]))
            tree_adj[v].append((u, R_ij[e].T))

    root = 0
    if has_g:
        g_nodes = np.nonzero(gravity_weights > 0.0)[0]
        if g_nodes.shape[0] > 0:
            # Prefer the node with the highest count of gravity-consistent incident edges
            root = int(g_nodes[int(np.argmax(node_g_good[g_nodes]))])

    Rs = np.broadcast_to(np.eye(3, dtype=np.float64), (num_nodes, 3, 3)).copy()
    visited: Set[int] = set()
    seed_order = [root] + [i for i in range(num_nodes) if i != root]
    for start_node in seed_order:
        if start_node in visited:
            continue
        if has_g and node_g_trusted[start_node]:
            # Ensure Rs[start] @ g_world == g_cam[start]  <=>  Rs[start]^T @ g_cam[start] == g_world
            Rs[start_node] = _rot_align_vectors(g_w, gravity_dirs[start_node])
        visited.add(start_node)
        q = deque([start_node])
        while q:
            u = q.popleft()
            for v, R_uv in tree_adj[u]:
                if v not in visited:
                    visited.add(v)
                    R_v = R_uv @ Rs[u]
                    if has_g and node_g_trusted[v]:
                        # Snap roll/pitch onto the exact gravity manifold while preserving MST yaw!
                        g_est_world = R_v.T @ gravity_dirs[v]
                        R_fix = _rot_align_vectors(g_est_world, g_w)
                        R_v = R_v @ R_fix.T
                    Rs[v] = R_v
                    q.append(v)
    return Rs, root


def _analytical_so3_rot_edge_jacs(
    r: jnp.ndarray,
    R_rel: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact closed-form SO(3) Jacobians (Ji, Jj) for ``r = log(R_rel^T R_j R_i^T)``."""
    theta2 = jnp.sum(r * r, axis=-1)
    theta = jnp.sqrt(jnp.maximum(theta2, 1e-24))
    K = skew(r)
    K2 = jnp.matmul(K, K)
    c_small = (1.0 / 12.0) + theta2 * ((1.0 / 720.0) + theta2 * (1.0 / 30240.0))
    half_t = 0.5 * theta
    tan_ht = jnp.tan(jnp.where(theta < 1e-3, 1e-3, half_t))
    c_gen = (1.0 - half_t / jnp.where(jnp.abs(tan_ht) > 1e-12, tan_ht, 1e-12)) / jnp.where(
        theta2 > 1e-6, theta2, 1.0
    )
    c = jnp.where(theta < 1e-3, c_small, c_gen)[:, None, None]
    eye3 = jnp.eye(3, dtype=r.dtype)[None, :, :]
    Jl_inv = eye3 - 0.5 * K + c * K2
    Jr_inv = eye3 + 0.5 * K + c * K2
    Ji = -Jr_inv
    Jj = jnp.matmul(Jl_inv, jnp.swapaxes(R_rel, -1, -2))
    return Ji, Jj


def _analytical_so3_grav_jac(Rs_c: jnp.ndarray, g_cam: jnp.ndarray) -> jnp.ndarray:
    """Exact closed-form gravity Jacobian for ``(exp([w]_x) R_i)^T g_cam - g_world``."""
    return jnp.matmul(jnp.swapaxes(Rs_c, -1, -2), skew(g_cam))


@pallax_jit(static_argnames=("use_pcg",), donate_argnames=("Rs_init",))
def _solve_global_rotations_jit(
    Rs_init: jnp.ndarray,
    ei: jnp.ndarray,
    ej: jnp.ndarray,
    R_rel: jnp.ndarray,
    w_base: jnp.ndarray,
    active_flat: jnp.ndarray,
    huber_rad: jnp.ndarray,
    g_cam: jnp.ndarray,
    g_w_base: jnp.ndarray,
    g_world: jnp.ndarray,
    g_s2: jnp.ndarray,
    yaw_anchor_H: jnp.ndarray,
    num_iters: jnp.ndarray,
    l1: jnp.ndarray,
    use_pcg: bool = False,
) -> jnp.ndarray:
    """GPU SO(3) rotation averaging with robust IRLS and optional gravity priors.

    Uses SPD Cholesky for ``use_pcg=False`` (``N_b <= 1024``) and matrix-free O(E) 3x3
    Block-Jacobi PCG for ``use_pcg=True`` (scales to 5000+ cameras with zero dense Hessian).
    """
    N_b = Rs_init.shape[0]
    D = 3 * N_b
    s2 = huber_rad * huber_rad
    idx_n = jnp.arange(N_b, dtype=jnp.int32)
    active_mask = active_flat > 0.5
    if not use_pcg:
        active_outer_mask = active_mask[:, None] & active_mask[None, :]
        inactive_diag = jnp.diag(jnp.where(active_mask, 0.0, 1.0))
    else:
        eye3 = jnp.eye(3, dtype=jnp.float64)[None, :, :]
    R_rel_T = jnp.swapaxes(R_rel, -1, -2)

    def eval_residuals(Rs_c):
        R_err = jnp.matmul(jnp.matmul(R_rel_T, Rs_c[ej]), jnp.swapaxes(Rs_c[ei], -1, -2))
        r = rotmat_to_rodrigues(R_err)
        r2 = jnp.sum(r * r, axis=-1)
        rg = jnp.einsum("nji,nj->ni", Rs_c, g_cam) - g_world[None, :]
        rg2 = jnp.sum(rg * rg, axis=-1)
        return r, r2, rg, rg2

    def eval_cost_from_res(r2, rg2, eps2):
        # Homotopy-smoothed L1 escapes zero-residual MST lock-in, then sharpens to 1e-4 rad
        # before the non-convex Geman-McClure pass.
        rho = jnp.where(l1, huber_rad * jnp.sqrt(r2 + eps2), 0.5 * s2 * r2 / (s2 + r2))
        c_edge = jnp.sum(rho * w_base)
        c_grav = jnp.sum(0.5 * g_s2 * jnp.log1p(rg2 / g_s2) * g_w_base)
        return c_edge + c_grav

    l1_eps0 = jnp.maximum(huber_rad, jnp.float64(0.25))
    r0, r20, rg0, rg20 = eval_residuals(Rs_init)

    def lm_step(state: _RotAvgCarry) -> _RotAvgCarry:
        it, Rs_c = state.it, state.Rs
        r, r2, rg, rg2 = state.r, state.r2, state.rg, state.rg2
        frac = jnp.clip(
            it.astype(jnp.float64) / jnp.maximum((num_iters - 1).astype(jnp.float64), 1.0),
            0.0,
            1.0,
        )
        eps_it = jnp.where(
            num_iters > 1,
            l1_eps0 * ((jnp.float64(1e-4) / l1_eps0) ** frac),
            jnp.float64(1e-4),
        )
        eps2 = jnp.maximum(eps_it * eps_it, jnp.float64(1e-8))
        cost0 = eval_cost_from_res(r2, rg2, eps2)
        Ji, Jj = _analytical_so3_rot_edge_jacs(r, R_rel)
        w = w_base * jnp.where(l1, huber_rad / jnp.sqrt(r2 + eps2), (s2 / (s2 + r2)) ** 2)
        wJi = Ji * w[:, None, None]
        wJj = Jj * w[:, None, None]

        # Gravity prior diagonal 3x3 blocks (zero-cost when g_w_base == 0)
        Jg = _analytical_so3_grav_jac(Rs_c, g_cam)
        wg = g_w_base / (1.0 + rg2 / g_s2)
        wJg = Jg * wg[:, None, None]
        H_g = jnp.einsum("nri,nrj->nij", wJg, Jg) + yaw_anchor_H
        g_g = jnp.einsum("nri,nr->ni", wJg, rg)

        g = jnp.zeros((N_b, 3), dtype=jnp.float64)
        g = g.at[ei].add(jnp.einsum("eri,er->ei", wJi, r))
        g = g.at[ej].add(jnp.einsum("eri,er->ei", wJj, r))
        g = g + g_g
        g_vec = jnp.where(active_mask, g.reshape(D), 0.0)

        H_diag_blk = H_g
        H_diag_blk = H_diag_blk.at[ei].add(jnp.einsum("eri,erj->eij", wJi, Ji))
        H_diag_blk = H_diag_blk.at[ej].add(jnp.einsum("eri,erj->eij", wJj, Jj))

        if use_pcg:
            diag_3 = jnp.maximum(jnp.diagonal(H_diag_blk, axis1=-2, axis2=-1), 1e-6)
        else:
            # 1 off-diagonal scatter + transpose symmetrization + compact diagonal (3x less global scatter!)
            H_off = jnp.zeros((N_b, N_b, 3, 3), dtype=jnp.float64).at[ei, ej].add(
                jnp.einsum("eri,erj->eij", wJi, Jj)
            )
            H = H_off + jnp.transpose(H_off, (1, 0, 3, 2))
            H = H.at[idx_n, idx_n].add(H_diag_blk)
            H_mat = jnp.transpose(H, (0, 2, 1, 3)).reshape(D, D)
            diag_raw = jnp.diag(H_mat)
            diag = jnp.maximum(jnp.where(jnp.isfinite(diag_raw), diag_raw, 1.0), 1e-6)
            H_active_base = jnp.where(active_outer_mask, H_mat, inactive_diag)

        def _inner_cond(ist: _RotAvgInnerCarry):
            return (ist.trial < 6) & (~ist.accepted) & ((ist.trial == 0) | (ist.lam < 1e6))

        def _inner_body(ist: _RotAvgInnerCarry) -> _RotAvgInnerCarry:
            lam_t = ist.lam
            if use_pcg:
                damp_3 = lam_t * diag_3 + 1e-12
                M_blk = H_diag_blk + damp_3[:, :, None] * eye3
                M_blk = 0.5 * (M_blk + jnp.swapaxes(M_blk, -1, -2))
                M_inv = _inv_sym_3x3(M_blk)

                def H_matvec(x):
                    xa = jnp.where(active_mask, x, 0.0).reshape(N_b, 3)
                    Jx = jnp.einsum("eri,ei->er", Ji, xa[ei]) + jnp.einsum("erj,ej->er", Jj, xa[ej])
                    out = jnp.zeros((N_b, 3), dtype=jnp.float64)
                    out = out.at[ei].add(jnp.einsum("eri,er->ei", wJi, Jx))
                    out = out.at[ej].add(jnp.einsum("eri,er->ei", wJj, Jx))
                    out = out + jnp.einsum("nij,nj->ni", H_g, xa) + damp_3 * xa
                    return jnp.where(active_mask, out.reshape(D), x)

                def precond(v):
                    va = jnp.where(active_mask, v, 0.0).reshape(N_b, 3)
                    out = jnp.einsum("nij,nj->ni", M_inv, va).reshape(D)
                    return jnp.where(active_mask, out, 0.0)

                dw, _ = _run_pcg_linear_solve(
                    H_matvec,
                    precond,
                    -g_vec,
                    active_mask,
                    jnp.float64(1e-6),
                    jnp.int32(300),
                    jnp.float64(1e-30),
                )
                chol_ok = jnp.bool_(True)
            else:
                H_damped = H_active_base + jnp.diag(jnp.where(active_mask, lam_t * diag, 0.0))
                H_damped = 0.5 * (H_damped + H_damped.T)
                L_chol = jnp.linalg.cholesky(H_damped)
                chol_ok = jnp.all(jnp.isfinite(L_chol))
                dw_raw = -jax.scipy.linalg.cho_solve((L_chol, True), g_vec)
                dw = jnp.where(active_mask, dw_raw, 0.0)

            dw_finite = chol_ok & jnp.all(jnp.isfinite(dw))
            dw_safe = jnp.where(dw_finite, dw, jnp.zeros_like(dw))
            Rs_try = jnp.matmul(rodrigues_to_rotmat(dw_safe.reshape(N_b, 3)), Rs_c)
            r1, r21, rg1, rg21 = eval_residuals(Rs_try)
            cost1 = eval_cost_from_res(r21, rg21, eps2)
            accept = dw_finite & jnp.isfinite(cost1) & (cost1 < cost0)
            step = jnp.sum(jnp.linalg.norm(dw_safe.reshape(-1, 3), axis=1)) / jnp.maximum(
                1.0, active_flat.sum() / 3.0
            )
            next_lam = jnp.where(accept, jnp.maximum(lam_t * 0.3, 1e-7), jnp.minimum(lam_t * 5.0, 1e6))
            return _RotAvgInnerCarry(
                trial=ist.trial + jnp.int32(1),
                Rs=jnp.where(accept, Rs_try, ist.Rs),
                r=jnp.where(accept, r1, ist.r),
                r2=jnp.where(accept, r21, ist.r2),
                rg=jnp.where(accept, rg1, ist.rg),
                rg2=jnp.where(accept, rg21, ist.rg2),
                lam=next_lam,
                step=jnp.where(accept, step, ist.step),
                accepted=accept,
            )

        fin_in = jax.lax.while_loop(
            _inner_cond,
            _inner_body,
            _RotAvgInnerCarry(
                trial=jnp.int32(0),
                Rs=Rs_c,
                r=r,
                r2=r2,
                rg=rg,
                rg2=rg2,
                lam=state.lam,
                step=jnp.float64(jnp.inf),
                accepted=jnp.bool_(False),
            ),
        )
        eff_step = jnp.where(
            fin_in.accepted,
            fin_in.step,
            jnp.where(fin_in.lam < 1e6, jnp.float64(jnp.inf), jnp.float64(0.0)),
        )
        return _RotAvgCarry(
            it=it + jnp.int32(1),
            Rs=fin_in.Rs,
            r=fin_in.r,
            r2=fin_in.r2,
            rg=fin_in.rg,
            rg2=fin_in.rg2,
            lam=fin_in.lam,
            eff_step=eff_step,
        )

    fin_state = jax.lax.while_loop(
        lambda st: (st.it < num_iters) & (st.eff_step > 1e-4),
        lm_step,
        _RotAvgCarry(
            it=jnp.int32(0),
            Rs=Rs_init,
            r=r0,
            r2=r20,
            rg=rg0,
            rg2=rg20,
            lam=jnp.float64(1e-3),
            eff_step=jnp.float64(jnp.inf),
        ),
    )
    return fin_state.Rs


def solve_global_rotations_gpu(
    num_nodes: int,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    R_ij: np.ndarray,
    edge_weights: Optional[np.ndarray] = None,
    num_iters: int = 5,
    huber_deg: float = 5.0,
    gravity_dirs: Optional[np.ndarray] = None,
    gravity_weights: Optional[np.ndarray] = None,
    gravity_world: Optional[np.ndarray] = None,
    gravity_huber_deg: float = 5.0,
    use_pcg: Optional[bool] = None,
    fine_huber_deg: Optional[float] = None,
    fine_iters: int = 100,
) -> np.ndarray:
    """Initialize via a maximum spanning tree, then fit L1 and Geman-McClure on SO(3).

    Supports optional per-image camera-frame gravity vectors ``gravity_dirs (N, 3)`` and
    weights ``gravity_weights (N,)`` (0 where unavailable), reducing roll/pitch drift to a
    gravity-aligned 1-DoF yaw problem while remaining robust to outlier edges and noisy IMUs.
    """
    if num_nodes == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)

    E = edge_i.shape[0]
    w_base_np = (
        np.asarray(edge_weights, dtype=np.float64)
        if edge_weights is not None
        else np.ones(E, dtype=np.float64)
    )
    g_world_np = (
        np.asarray(gravity_world, dtype=np.float64).reshape(3)
        if gravity_world is not None
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    g_world_np = g_world_np / max(float(np.linalg.norm(g_world_np)), 1e-12)

    g_dirs_clean: Optional[np.ndarray] = None
    g_w_clean: Optional[np.ndarray] = None
    has_gravity = False
    if gravity_dirs is not None:
        g_dirs_clean = np.asarray(gravity_dirs, dtype=np.float64).copy()
        gn = np.linalg.norm(g_dirs_clean, axis=-1, keepdims=True)
        valid_g = (gn[:, 0] > 1e-8) & np.all(np.isfinite(g_dirs_clean), axis=-1)
        g_dirs_clean = np.where(valid_g[:, None], g_dirs_clean / np.maximum(gn, 1e-12), g_world_np[None, :])
        if gravity_weights is not None:
            g_w_clean = np.where(valid_g, np.maximum(np.asarray(gravity_weights, dtype=np.float64), 0.0), 0.0)
        else:
            g_w_clean = np.where(valid_g, 5.0, 0.0)
        has_gravity = bool(np.any(g_w_clean > 0.0))

    Rs_init, root = _mst_initial_rotations(
        num_nodes,
        edge_i,
        edge_j,
        R_ij,
        w_base_np,
        gravity_dirs=g_dirs_clean if has_gravity else None,
        gravity_weights=g_w_clean if has_gravity else None,
        gravity_world=g_world_np,
    )
    if num_iters == 0 and fine_iters == 0:
        return Rs_init

    N_b = camera_bucket_size(num_nodes)
    E_b = bucket_size(max(E, 1), min_bucket=64)

    Rs_pad = np.broadcast_to(np.eye(3, dtype=np.float64), (N_b, 3, 3)).copy()
    Rs_pad[:num_nodes] = Rs_init
    n_pad_e = E_b - E
    e_dummy = dummy_spread(n_pad_e, num_nodes, N_b)
    ei_pad = np.concatenate([edge_i.astype(np.int32), e_dummy])
    ej_pad = np.concatenate([edge_j.astype(np.int32), e_dummy])
    R_rel_pad = np.broadcast_to(np.eye(3, dtype=np.float64), (E_b, 3, 3)).copy()
    if E > 0:
        R_rel_pad[:E] = R_ij
    w_pad = np.zeros(E_b, dtype=np.float64)
    if E > 0:
        w_pad[:E] = w_base_np / max(float(np.mean(w_base_np)), 1e-9)

    g_cam_pad = np.broadcast_to(g_world_np, (N_b, 3)).copy()
    g_w_pad = np.zeros(N_b, dtype=np.float64)
    yaw_anchor_pad = np.zeros((N_b, 3, 3), dtype=np.float64)

    active = np.zeros((N_b, 3), dtype=np.float64)
    if has_gravity and g_dirs_clean is not None and g_w_clean is not None:
        g_cam_pad[:num_nodes] = g_dirs_clean
        # Linear gravity prior weight comparable to mean-normalized edge weight (=1.0 per edge)
        # so Cauchy IRLS locks clean IMUs tightly while gracefully rejecting corrupted IMU readings.
        g_w_pad[:num_nodes] = g_w_clean
        # All real nodes active (roll/pitch anchored by gravity, 1-DoF global yaw anchored on root)
        active[:num_nodes] = 1.0
        g0 = g_dirs_clean[root]
        yaw_anchor_pad[root] = 1e-2 * np.outer(g0, g0)
    else:
        active[1:num_nodes] = 1.0

    # Chord scale for ||R^T g_cam - g_world|| = 2 sin(theta / 2)
    g_chord = 2.0 * np.sin(0.5 * np.radians(gravity_huber_deg))
    g_s2_val = max(float(g_chord * g_chord), 1e-6)

    # Exact FP64 Cholesky up to 1024 cameras (3072x3072 = 75 MB, <15 ms on GPU)
    # so narrow view-graph bridges converge without Block-Jacobi PCG stalling.
    use_pcg_exec = (N_b > 1024) if use_pcg is None else bool(use_pcg)
    # GLOMAP's rot_avg_iters=5 counts outer L1 linearizations (each solving an inner L1 subproblem);
    # expand positive L1 iteration counts to >=20 homotopy IRLS steps (~30ms on GPU) so zero-residual
    # poisoned MST bridge edges reliably escape before entering non-convex Geman-McClure.
    eff_l1_iters = max(int(num_iters), 20) if int(num_iters) > 0 else 0
    stages = [
        (iters, sigma, l1)
        for iters, sigma, l1 in ((eff_l1_iters, huber_deg, True), (fine_iters, fine_huber_deg or huber_deg, False))
        if iters > 0
    ]
    if not stages:
        return Rs_pad[:num_nodes]
    with x64_context(True):
        (
            Rs_out,
            ei_j,
            ej_j,
            R_rel_j,
            w_j,
            active_j,
            g_cam_j,
            g_w_j,
            g_world_j,
            yaw_anchor_j,
        ) = jax.device_put((
            Rs_pad,
            ei_pad,
            ej_pad,
            R_rel_pad,
            w_pad,
            active.reshape(-1),
            g_cam_pad,
            g_w_pad,
            g_world_np,
            yaw_anchor_pad,
        ))
        for iters, sigma, l1 in stages:
            Rs_out = _solve_global_rotations_jit(
                Rs_out,
                ei_j,
                ej_j,
                R_rel_j,
                w_j,
                active_j,
                np.float64(np.radians(sigma)),
                g_cam_j,
                g_w_j,
                g_world_j,
                np.float64(g_s2_val),
                yaw_anchor_j,
                np.int32(iters),
                np.bool_(l1),
                use_pcg=use_pcg_exec,
            )
        return np.asarray(jax.device_get(Rs_out), dtype=np.float64)[:num_nodes]


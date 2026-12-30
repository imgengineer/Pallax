"""Phase 7D tests: Large-scale scalability optimizations for SfM, GloMAP, and BA."""

from __future__ import annotations

from collections import defaultdict
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pallax.solvers.bundle_adjustment as ba_mod
import pallax.solvers.global_sfm as gsfm_mod
from pallax.solvers.bundle_adjustment import (
    _RIG_OBS_JAC,
    _compute_rig_obs_jacobians_batch,
    run_bundle_adjustment,
    run_rig_bundle_adjustment,
)
from pallax.geometry.camera import Camera, project_cam_points
from pallax.config import BAConfig, SfMConfig
from pallax.features import ImageFeatures
from pallax.geometry import rodrigues_to_rotmat, se3_compose, se3_transform
from pallax.solvers.global_sfm import (
    GlobalSfMConfig,
    GlobalSfMMapper,
    _align_sim3_robust,
    _filter_view_graph_triplets,
    solve_global_positioning_joint_gpu,
    solve_global_rotations_gpu,
)
from pallax.solvers.sfm import ImageMeta, IncrementalSfMMapper, register_images_into_model
from pallax.geometry.two_view import TwoViewGeometry


def _make_synthetic_sfm_scene(n_cams: int = 8, n_pts: int = 90, seed: int = 42):
    rng = np.random.default_rng(seed)
    cam = Camera(1, "SIMPLE_RADIAL", 800, 600, np.array([700.0, 400.0, 300.0, 0.02], dtype=np.float64))
    cam_u = jnp.asarray(cam.to_unified(), dtype=jnp.float64)

    pts_gt = np.column_stack(
        [
            rng.uniform(-2.0, 2.0, size=n_pts),
            rng.uniform(-1.5, 1.5, size=n_pts),
            rng.uniform(4.5, 7.5, size=n_pts),
        ]
    )
    poses_gt = {}
    metas = {}
    feats = {}
    visible_kps = {}

    for i in range(n_cams):
        iid = i + 1
        ang = -0.35 + 0.7 * (i / max(n_cams - 1, 1))
        C = np.array([2.2 * np.sin(ang), 0.12 * np.sin(2.0 * ang), 0.3 * (1.0 - np.cos(ang))])
        # Look roughly toward (0, 0, 6)
        fwd = np.array([0.0, 0.0, 6.0]) - C
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, fwd)
        right /= np.linalg.norm(right)
        up = np.cross(fwd, right)
        R = np.stack([right, up, fwd], axis=0)
        t = -R @ C
        poses_gt[iid] = (R, t)
        metas[iid] = ImageMeta(iid, f"img_{iid:03d}.jpg", 1)

        Xc = se3_transform(jnp.asarray(R), jnp.asarray(t), jnp.asarray(pts_gt))
        proj = np.asarray(project_cam_points(Xc, cam_u), dtype=np.float64)
        noise = rng.normal(0.0, 0.25, size=proj.shape)
        kps_xy = proj + noise
        kpts = np.zeros((n_pts, 4), dtype=np.float32)
        kpts[:, :2] = kps_xy.astype(np.float32)
        descs = rng.standard_normal((n_pts, 128)).astype(np.float32)
        descs /= np.linalg.norm(descs, axis=-1, keepdims=True)
        resps = np.ones((n_pts,), dtype=np.float32)
        feats[iid] = ImageFeatures(kpts, descs, resps, 800, 600)
        visible_kps[iid] = np.arange(n_pts, dtype=np.int32)

    tvgs = {}
    for i in range(n_cams):
        for j in range(i + 1, min(n_cams, i + 4)):
            ii, jj = i + 1, j + 1
            Ri, ti = poses_gt[ii]
            Rj, tj = poses_gt[jj]
            R_rel = Rj @ Ri.T
            t_rel = tj - R_rel @ ti
            t_rel = t_rel / max(np.linalg.norm(t_rel), 1e-12)
            matches = np.stack([visible_kps[ii], visible_kps[jj]], axis=-1)
            tvgs[(ii, jj)] = TwoViewGeometry(
                config_type="CALIBRATED",
                E=np.eye(3),
                F=np.eye(3),
                H=np.eye(3),
                R=R_rel,
                t=t_rel,
                inlier_matches=matches,
                inlier_mask=np.ones((matches.shape[0],), dtype=bool),
                num_inliers=int(matches.shape[0]),
                homography_inliers=0,
                median_tri_angle_deg=12.0,
            )
    return {1: cam}, metas, feats, tvgs, poses_gt, pts_gt


# ---------------------------------------------------------------------------
# 1. Incremental SfM visibility index & scoped local filtering
# ---------------------------------------------------------------------------


def _brute_force_vis(mapper: IncrementalSfMMapper, iid: int):
    vis_kps = set()
    cells = set()
    cam = mapper.cameras[mapper.image_metas[iid].camera_id]
    kpts = mapper.features[iid].keypoints[:, :2]
    for kp_u, nb_list in mapper.graph.corrs[iid].items():
        for nb_img, kp_v in nb_list:
            if nb_img in mapper.poses:
                pid = int(mapper.kp_to_pt3d[nb_img][kp_v])
                if pid >= 0 and pid in mapper.pts3d_xyz:
                    vis_kps.add(kp_u)
                    gx = int(np.clip(int(kpts[kp_u, 0] / max(cam.width, 1) * 4), 0, 3))
                    gy = int(np.clip(int(kpts[kp_u, 1] / max(cam.height, 1) * 4), 0, 3))
                    cells.add(gy * 4 + gx)
                    break
    return len(vis_kps), len(cells)


def test_observation_packing_preserves_sparse_ids_and_track_order():
    feats = {}
    metas = {}
    for iid, count in ((90, 3), (40, 0), (30, 2)):
        xy = np.column_stack([np.full(count, iid), np.arange(count)]).astype(np.float32)
        feats[iid] = ImageFeatures(xy, np.empty((count, 0)), np.ones(count), 100, 100)
        metas[iid] = ImageMeta(iid, str(iid), 1)
    mapper = IncrementalSfMMapper({1: Camera.from_default(1, 100, 100)}, metas, feats, {})
    mapper.pts3d_tracks = {51: {90: 2, 30: 0}, 28: {30: 1, 90: 0, 99: 7}}
    oi, op, ok = mapper._pack_track_observations({30: 0, 40: 1, 90: 2}, [28, 51])
    np.testing.assert_array_equal(op, [0, 0, 1, 1])
    xy = mapper._gather_obs_xy_by_img([30, 40, 90], oi, ok)
    np.testing.assert_array_equal(xy, [[30, 1], [90, 0], [90, 2], [30, 0]])
    with pytest.raises(IndexError):
        mapper._gather_obs_xy_by_img([90, 30], np.array([0]), np.array([3]))


def test_sfm_visibility_index_scoped_filter_and_register():
    cams, metas, feats, tvgs, _poses_gt, _pts_gt = _make_synthetic_sfm_scene(n_cams=8, n_pts=90, seed=11)
    cfg = SfMConfig(init_min_num_inliers=30, init_min_tri_angle_deg=4.0, abs_pose_min_num_inliers=12)
    mapper = IncrementalSfMMapper(cams, metas, feats, tvgs, config=cfg)

    assert mapper.initialize_two_view(1, 3)

    # Check exact parity between O(1) incremental index and brute-force scan
    for iid in metas:
        if iid in mapper.poses:
            assert iid not in mapper._unreg_num_vis_kpts
            continue
        bf_vis, bf_cells = _brute_force_vis(mapper, iid)
        assert mapper._unreg_num_vis_kpts[iid] == bf_vis
        assert int(np.count_nonzero(mapper._unreg_grid_counts[iid])) == bf_cells

    # Verify deletions & merges keep visibility index strictly synchronized
    pids_existing = sorted(mapper.pts3d_xyz.keys())
    p_del = pids_existing[0]
    mapper._delete_point3d(p_del)
    for iid in mapper._unreg_num_vis_kpts:
        bf_vis, bf_cells = _brute_force_vis(mapper, iid)
        assert mapper._unreg_num_vis_kpts[iid] == bf_vis
        assert int(np.count_nonzero(mapper._unreg_grid_counts[iid])) == bf_cells

    # Verify scoped _filter_observations only touches target_pt_ids
    pids_rem = sorted(mapper.pts3d_xyz.keys())
    p_bad_target, p_bad_untouched = pids_rem[0], pids_rem[1]
    mapper.pts3d_xyz[p_bad_target] = np.array([1e5, 1e5, 10.0], dtype=np.float64)
    mapper.pts3d_xyz[p_bad_untouched] = np.array([1e5, 1e5, 10.0], dtype=np.float64)
    mapper._filter_observations(target_pt_ids={p_bad_target})
    assert p_bad_target not in mapper.pts3d_xyz
    assert p_bad_untouched in mapper.pts3d_xyz
    mapper._filter_observations()
    assert p_bad_untouched not in mapper.pts3d_xyz

    # Verify rebuild matches incremental updates identically
    snap_vis = dict(mapper._unreg_num_vis_kpts)
    snap_grid = {k: v.copy() for k, v in mapper._unreg_grid_counts.items()}
    mapper._rebuild_visibility_index()
    assert mapper._unreg_num_vis_kpts == snap_vis
    for k in snap_grid:
        np.testing.assert_array_equal(mapper._unreg_grid_counts[k], snap_grid[k])

    # Full incremental reconstruction + register_images_into_model
    mapper_full = IncrementalSfMMapper(cams, metas, feats, tvgs, config=cfg)
    rec = mapper_full.reconstruct(verbose=False)
    s = rec.summary()
    assert s["num_registered_images"] == 8
    assert s["mean_reprojection_error_px"] < 1.0

    # Register held-out images 7 & 8 into a 6-image sub-model
    sub_ids = {1, 2, 3, 4, 5, 6}
    sub_mapper = IncrementalSfMMapper(
        cams,
        {k: v for k, v in metas.items() if k in sub_ids},
        {k: v for k, v in feats.items() if k in sub_ids},
        {e: v for e, v in tvgs.items() if e[0] in sub_ids and e[1] in sub_ids},
        config=cfg,
    )
    sub_rec = sub_mapper.reconstruct(verbose=False)
    ext_rec = register_images_into_model(sub_rec, cams, metas, feats, tvgs, config=cfg, refine_ba=True)
    assert len(ext_rec.images) == 8
    assert ext_rec.summary()["mean_reprojection_error_px"] < 1.0


# ---------------------------------------------------------------------------
# 2. GloMAP vectorized Chiba-Nishizeki triplet filter exact parity
# ---------------------------------------------------------------------------


def _brute_force_triplet_filter(edges, max_triplet_err_deg=8.0, min_consistency=0.25):
    adj = defaultdict(set)
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)

    def get_R(a, b):
        return edges[(a, b)].R if (a, b) in edges else edges[(b, a)].R.T

    tot, good = defaultdict(int), defaultdict(int)
    max_rad = np.radians(max_triplet_err_deg)
    for i in sorted(adj.keys()):
        for j in sorted(adj[i]):
            if j <= i:
                continue
            for k in sorted(x for x in (adj[i] & adj[j]) if x > j):
                R_loop = get_R(k, i) @ get_R(j, k) @ get_R(i, j)
                ang = float(np.arccos(np.clip(0.5 * (np.trace(R_loop) - 1.0), -1.0, 1.0)))
                for e in ((i, j), (j, k), (i, k)):
                    tot[e] += 1
                    if ang <= max_rad:
                        good[e] += 1
    kept = {e: v for e, v in edges.items() if tot.get(e, 0) < 2 or good.get(e, 0) / tot[e] >= min_consistency}
    return kept if kept else dict(edges)


def test_glomap_vectorized_triplet_filter_exact_parity():
    rng = np.random.default_rng(74)
    # Case 1: zero-triangle chain graph
    chain = {}
    for i in range(6):
        R = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.2, 3))))
        chain[(i, i + 1)] = TwoViewGeometry("CALIBRATED", np.eye(3), np.eye(3), np.eye(3), R, np.array([1.0, 0.0, 0.0]), np.zeros((0, 2), np.int32), np.zeros(0, bool), 50, 0, 10.0)
    assert set(_filter_view_graph_triplets(chain).keys()) == set(chain.keys())

    # Case 2: 40-node / ~300-edge graph with 20% corrupted relative rotations
    n = 40
    R_gt = [np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.5, 3)))) for _ in range(n)]
    edges = {}
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.38:
                if rng.random() < 0.20:
                    R_ij = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 1.2, 3))))
                else:
                    R_noise = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.02, 3))))
                    R_ij = R_noise @ R_gt[j] @ R_gt[i].T
                edges[(i, j)] = TwoViewGeometry(
                    "CALIBRATED", np.eye(3), np.eye(3), np.eye(3), R_ij,
                    np.array([1.0, 0.0, 0.0]), np.zeros((0, 2), np.int32), np.zeros(0, bool), 50, 0, 10.0,
                )
    kept_fast = _filter_view_graph_triplets(edges, max_triplet_err_deg=8.0, min_consistency=0.25)
    kept_ref = _brute_force_triplet_filter(edges, max_triplet_err_deg=8.0, min_consistency=0.25)
    assert set(kept_fast.keys()) == set(kept_ref.keys())
    assert len(kept_fast) < len(edges)


# ---------------------------------------------------------------------------
# 3. GloMAP Rotation Averaging & Joint Positioning: Cholesky vs Matrix-Free PCG
# ---------------------------------------------------------------------------


def _max_rel_rot_err_deg(R_a, R_b):
    # Align global gauge via node 0
    R_al = R_b[0].T @ R_a[0]
    errs = []
    for i in range(R_a.shape[0]):
        R_diff = (R_b[i] @ R_al).T @ R_a[i]
        ang = np.degrees(np.arccos(np.clip(0.5 * (np.trace(R_diff) - 1.0), -1.0, 1.0)))
        errs.append(float(ang))
    return max(errs)


@pytest.mark.parametrize("with_gravity", [False, True])
def test_glomap_rotation_averaging_cholesky_vs_pcg(with_gravity: bool):
    rng = np.random.default_rng(75 + int(with_gravity))
    N = 18
    R_gt = np.stack(
        [np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.4, 3)))) for _ in range(N)],
        axis=0,
    )
    ei_l, ej_l, Rij_l, w_l = [], [], [], []
    for i in range(N):
        for j in range(i + 1, min(N, i + 5)):
            noise = np.asarray(rodrigues_to_rotmat(jnp.asarray(rng.normal(0.0, 0.015, 3))))
            ei_l.append(i)
            ej_l.append(j)
            Rij_l.append(noise @ R_gt[j] @ R_gt[i].T)
            w_l.append(100.0)
    ei, ej = np.asarray(ei_l, np.int32), np.asarray(ej_l, np.int32)
    Rij = np.stack(Rij_l, axis=0)
    w = np.asarray(w_l, np.float64)

    g_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    g_dirs = np.einsum("nij,j->ni", R_gt, g_world) if with_gravity else None
    g_w = np.full(N, 5.0, dtype=np.float64) if with_gravity else None

    R_chol = solve_global_rotations_gpu(N, ei, ej, Rij, w, gravity_dirs=g_dirs, gravity_weights=g_w, use_pcg=False)
    R_pcg = solve_global_rotations_gpu(N, ei, ej, Rij, w, gravity_dirs=g_dirs, gravity_weights=g_w, use_pcg=True)

    assert _max_rel_rot_err_deg(R_chol, R_pcg) < 0.01  # < 1e-4 rad ~ 0.006 deg
    assert _max_rel_rot_err_deg(R_pcg, R_gt) < 2.0


@pytest.mark.parametrize("with_priors", [False, True])
def test_glomap_joint_positioning_cholesky_vs_pcg(with_priors: bool):
    rng = np.random.default_rng(76 + int(with_priors))
    N, P = 12, 80
    Rs = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3)).copy()
    Cs_gt = np.stack([np.array([0.8 * i, 0.2 * np.sin(i), 0.1 * i]) for i in range(N)], axis=0)
    Xs_gt = np.column_stack([rng.uniform(-2.0, 10.0, P), rng.uniform(-2.0, 2.0, P), rng.uniform(5.0, 9.0, P)])

    obs_img, obs_pt, obs_uv = [], [], []
    for p in range(P):
        for i in range(N):
            Xc = Rs[i] @ (Xs_gt[p] - Cs_gt[i])
            if Xc[2] > 1.0:
                uv = Xc[:2] / Xc[2] + rng.normal(0.0, 0.002, 2)
                obs_img.append(i)
                obs_pt.append(p)
                obs_uv.append(uv)
    oi = np.asarray(obs_img, np.int32)
    op = np.asarray(obs_pt, np.int32)
    ouv = np.asarray(obs_uv, np.float64)

    ei = np.arange(N - 1, dtype=np.int32)
    ej = np.arange(1, N, dtype=np.int32)
    t_ij = np.stack([-Rs[ej[k]] @ (Cs_gt[ej[k]] - Cs_gt[ei[k]]) for k in range(N - 1)], axis=0)
    t_ij /= np.maximum(np.linalg.norm(t_ij, axis=-1, keepdims=True), 1e-12)

    p_pos = Cs_gt if with_priors else None
    p_w = np.full((N, 3), 2.0, dtype=np.float64) if with_priors else None

    C_chol, _X_chol = solve_global_positioning_joint_gpu(
        N, Rs, oi, op, ouv, P, ei, ej, t_ij,
        pose_prior_positions=p_pos, pose_prior_weights=p_w,
        bata_iters=30, lm_iters=15, mixed_precision=False, use_pcg=False,
    )
    C_pcg, _X_pcg = solve_global_positioning_joint_gpu(
        N, Rs, oi, op, ouv, P, ei, ej, t_ij,
        pose_prior_positions=p_pos, pose_prior_weights=p_w,
        bata_iters=30, lm_iters=15, mixed_precision=False, use_pcg=True,
    )
    if with_priors:
        np.testing.assert_allclose(C_pcg, C_chol, atol=1e-2)
        assert float(np.max(np.linalg.norm(C_pcg - Cs_gt, axis=-1))) < 0.08
    else:
        s, R_al, t_al = _align_sim3_robust(C_pcg, C_chol)
        C_al = (s * (R_al @ C_pcg.T)).T + t_al[None, :]
        assert float(np.max(np.linalg.norm(C_al - C_chol, axis=-1))) < 1e-2


def test_glomap_mapper_end_to_end_pcg_and_chunked_tri(monkeypatch):
    cams, metas, feats, tvgs, _poses_gt, _pts_gt = _make_synthetic_sfm_scene(n_cams=7, n_pts=80, seed=77)
    # Force matrix-free PCG inside GlobalSfMMapper
    orig_rot = gsfm_mod.solve_global_rotations_gpu
    orig_pos = gsfm_mod.solve_global_positioning_joint_gpu
    monkeypatch.setattr(gsfm_mod, "solve_global_rotations_gpu", lambda *a, **kw: orig_rot(*a, **{**kw, "use_pcg": True}))
    monkeypatch.setattr(gsfm_mod, "solve_global_positioning_joint_gpu", lambda *a, **kw: orig_pos(*a, **{**kw, "use_pcg": True}))

    gcfg = GlobalSfMConfig(min_pair_inliers=20, max_positioning_tracks=256)
    rec = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg).reconstruct(verbose=False)
    s = rec.summary()
    assert s["num_registered_images"] == 7
    assert s["mean_reprojection_error_px"] < 1.0


# ---------------------------------------------------------------------------
# 4. BA Schur-Jacobi preconditioner, intrinsics fix, chunked Cholesky, Rig BA
# ---------------------------------------------------------------------------


def _make_rig_test_problem(camera_model: str = "OPENCV", n_frames: int = 6, n_pts: int = 60, seed: int = 81):
    rng = np.random.default_rng(seed)
    if camera_model == "OPENCV_FISHEYE":
        cam = Camera(1, "OPENCV_FISHEYE", 800, 600, np.array([500.0, 500.0, 400.0, 300.0, 0.01, -0.002, 0.001, 0.0]))
    else:
        cam = Camera(1, "OPENCV", 800, 600, np.array([700.0, 705.0, 400.0, 300.0, -0.05, 0.01, 0.001, -0.001]))
    cam_u = jnp.asarray(cam.to_unified(), dtype=jnp.float64)

    fRs_gt = np.stack([np.asarray(rodrigues_to_rotmat(jnp.array([0.05 * i, -0.08 * i, 0.02 * i]))) for i in range(n_frames)])
    fts_gt = np.stack([np.array([-0.5 * i, 0.05 * np.sin(i), 0.1 * i]) for i in range(n_frames)])
    sRs_gt = np.stack([np.eye(3), np.asarray(rodrigues_to_rotmat(jnp.array([0.02, -0.05, 0.01])))])
    sts_gt = np.array([[0.0, 0.0, 0.0], [-0.4, 0.02, 0.03]], dtype=np.float64)
    pts_gt = np.column_stack([rng.uniform(-1.5, 3.5, n_pts), rng.uniform(-1.2, 1.2, n_pts), rng.uniform(4.5, 8.0, n_pts)])

    of_l, os_l, oc_l, op_l, xy_l = [], [], [], [], []
    for f in range(n_frames):
        for s in range(2):
            Rc, tc = se3_compose(jnp.asarray(sRs_gt[s]), jnp.asarray(sts_gt[s]), jnp.asarray(fRs_gt[f]), jnp.asarray(fts_gt[f]))
            Xc = se3_transform(Rc, tc, jnp.asarray(pts_gt))
            proj = np.asarray(project_cam_points(Xc, cam_u), dtype=np.float64)
            for p in range(n_pts):
                if float(Xc[p, 2]) > 1.0:
                    of_l.append(f)
                    os_l.append(s)
                    oc_l.append(0)
                    op_l.append(p)
                    xy_l.append(proj[p])
    return (
        cam, fRs_gt, fts_gt, sRs_gt, sts_gt, pts_gt,
        np.asarray(of_l, np.int32), np.asarray(os_l, np.int32),
        np.asarray(oc_l, np.int32), np.asarray(op_l, np.int32),
        np.asarray(xy_l, np.float64),
    )


@pytest.mark.parametrize("model_name,is_bc", [("OPENCV", True), ("OPENCV_FISHEYE", False)])
def test_rig_analytical_jacobian_matches_jacfwd(model_name: str, is_bc: bool):
    jax.config.update("jax_enable_x64", True)
    cam, fRs, fts, sRs, sts, pts, of, os_, oc, op, xy = _make_rig_test_problem(model_name, n_frames=3, n_pts=10, seed=82)
    M = min(20, xy.shape[0])
    cam_u = jnp.asarray(cam.to_unified(), dtype=jnp.float64)[None, :][oc[:M]]
    Rf_m = jnp.asarray(fRs[of[:M]], dtype=jnp.float64)
    tf_m = jnp.asarray(fts[of[:M]], dtype=jnp.float64)
    Rs_m = jnp.asarray(sRs[os_[:M]], dtype=jnp.float64)
    ts_m = jnp.asarray(sts[os_[:M]], dtype=jnp.float64)
    X_m = jnp.asarray(pts[op[:M]], dtype=jnp.float64)
    xy_m = jnp.asarray(xy[:M], dtype=jnp.float64)

    Jf_a, Js_a, Jp_a = _compute_rig_obs_jacobians_batch(Rf_m, tf_m, Rs_m, ts_m, cam_u, X_m, is_brown_conrady=is_bc)
    z6 = jnp.zeros((M, 6), dtype=jnp.float64)
    z3 = jnp.zeros((M, 3), dtype=jnp.float64)
    Jf_r, Js_r, Jp_r = jax.vmap(_RIG_OBS_JAC)(Rf_m, tf_m, Rs_m, ts_m, cam_u, X_m, xy_m, z6, z6, z3)

    np.testing.assert_allclose(np.asarray(Jf_a), np.asarray(Jf_r), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(Js_a), np.asarray(Js_r), atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.asarray(Jp_a), np.asarray(Jp_r), atol=1e-9, rtol=1e-9)


def test_ba_schur_jacobi_intrinsics_chunked_and_rig_modes(monkeypatch):
    rng = np.random.default_rng(83)
    N_img, N_pts = 8, 80
    cam_gt = Camera(1, "OPENCV", 800, 600, np.array([750.0, 760.0, 400.0, 300.0, -0.04, 0.01, 0.0, 0.0]))
    cam_init = Camera(1, "OPENCV", 800, 600, np.array([715.0, 725.0, 400.0, 300.0, 0.0, 0.0, 0.0, 0.0]))
    cam_u_gt = jnp.asarray(cam_gt.to_unified(), dtype=jnp.float64)
    Rs_gt = np.stack([np.asarray(rodrigues_to_rotmat(jnp.array([0.04 * i, -0.06 * i, 0.01 * i]))) for i in range(N_img)])
    Cs_gt = np.stack([np.array([0.45 * i, 0.1 * np.sin(i), 0.0]) for i in range(N_img)])
    ts_gt = -np.einsum("nij,nj->ni", Rs_gt, Cs_gt)
    pts_gt = np.column_stack([rng.uniform(-1.0, 4.0, N_pts), rng.uniform(-1.2, 1.2, N_pts), rng.uniform(5.0, 8.5, N_pts)])

    oi_l, op_l, xy_l = [], [], []
    for i in range(N_img):
        proj = np.asarray(project_cam_points(se3_transform(jnp.asarray(Rs_gt[i]), jnp.asarray(ts_gt[i]), jnp.asarray(pts_gt)), cam_u_gt))
        for p in range(N_pts):
            oi_l.append(i)
            op_l.append(p)
            xy_l.append(proj[p] + rng.normal(0.0, 0.25, 2))
    oi, op, xy = np.asarray(oi_l, np.int32), np.asarray(op_l, np.int32), np.asarray(xy_l, np.float64)
    ts_pert = ts_gt.copy()
    ts_pert[1:] += rng.normal(0.0, 0.05, (N_img - 1, 3))
    pts_pert = pts_gt + rng.normal(0.0, 0.08, pts_gt.shape)
    ic = np.zeros(N_img, dtype=np.int32)

    cfg_chol = BAConfig(max_iterations=25, refine_focal_length=True, refine_extra_params=True, pcg_tol=1e-6)
    cfg_pcg = BAConfig(max_iterations=25, refine_focal_length=True, refine_extra_params=True, dense_schur_max_cams=0, pcg_max_iters=100, pcg_tol=1e-6)
    cfg_mf = BAConfig(max_iterations=25, refine_focal_length=True, refine_extra_params=True, matrix_free_jvp=True, pcg_max_iters=100, pcg_tol=1e-5)

    r_chol = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam_init], ic, oi, op, xy, config=cfg_chol)
    r_pcg = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam_init], ic, oi, op, xy, config=cfg_pcg)
    r_mf = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam_init], ic, oi, op, xy, config=cfg_mf)

    assert r_chol.solver_mode == "cholesky"
    assert r_pcg.solver_mode == "pcg"
    assert r_mf.solver_mode == "pcg_matrix_free"
    assert r_chol.final_rmse < 0.6
    assert abs(r_pcg.final_rmse - r_chol.final_rmse) < 5e-3
    assert abs(r_mf.final_rmse - r_chol.final_rmse) < 5e-3

    # Test chunked Cholesky point-block path (force threshold low) vs 1-shot dense Cholesky
    monkeypatch.setattr(ba_mod, "_BA_CHUNKED_SCHUR_BYTES", 0)
    monkeypatch.setattr(ba_mod, "_BA_CHUNKED_SCHUR_MIN_PTS", 1)
    monkeypatch.setattr(ba_mod, "_BA_SCHUR_POINT_CHUNK", 128)
    r_chunk = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam_init], ic, oi, op, xy, config=cfg_chol)
    assert abs(r_chunk.final_rmse - r_chol.final_rmse) < 1e-5
    np.testing.assert_allclose(r_chunk.cam_unified, r_chol.cam_unified, atol=1e-4, rtol=1e-4)

    # Rig BA in BOTH Cholesky and PCG modes
    cam_r, fRs_gt, fts_gt, sRs_gt, sts_gt, pts_r, of, os_, oc, op_r, xy_r = _make_rig_test_problem("OPENCV", n_frames=6, n_pts=60, seed=84)
    fRs_in = fRs_gt.copy()
    fts_in = fts_gt.copy()
    fts_in[1:] += rng.normal(0.0, 0.04, (5, 3))
    sRs_in = sRs_gt.copy()
    sRs_in[1] = np.asarray(rodrigues_to_rotmat(jnp.array([0.03, -0.02, 0.02]))) @ sRs_in[1]
    sts_in = sts_gt.copy()
    sts_in[1] += np.array([0.03, -0.02, 0.01])
    pts_r_in = pts_r + rng.normal(0.0, 0.06, pts_r.shape)
    rcfg = BAConfig(max_iterations=25, loss_type="linear", tol_cost=1e-9, pcg_max_iters=120)

    monkeypatch.setattr(ba_mod, "_RIG_CHOLESKY_MAX_FRAMES", 64)
    res_r_chol = run_rig_bundle_adjustment(fRs_in, fts_in, sRs_in, sts_in, pts_r_in, [cam_r], of, os_, oc, op_r, xy_r, config=rcfg)
    monkeypatch.setattr(ba_mod, "_RIG_CHOLESKY_MAX_FRAMES", 0)
    res_r_pcg = run_rig_bundle_adjustment(fRs_in, fts_in, sRs_in, sts_in, pts_r_in, [cam_r], of, os_, oc, op_r, xy_r, config=rcfg)

    assert res_r_chol.final_rmse < 0.1
    assert res_r_pcg.final_rmse < 0.1
    np.testing.assert_allclose(res_r_chol.sensor_Rs[1], sRs_gt[1], atol=1e-3)
    np.testing.assert_allclose(res_r_pcg.sensor_Rs[1], sRs_gt[1], atol=1e-3)


def test_chunked_schur_ba_unsorted_nonuniform_matches_dense(monkeypatch):
    rng = np.random.default_rng(790)
    N_img, N_pts = 16, 400
    cam = Camera.from_default(1, 800, 600, model="SIMPLE_RADIAL", focal_length=700.0)
    Rs_gt = np.stack(
        [np.asarray(rodrigues_to_rotmat(jnp.array([0.02 * np.sin(i), 0.04 * (i - 8), 0.0]))) for i in range(N_img)]
    )
    ts_gt = np.stack([np.array([-0.25 * (i - 8), 0.05 * np.cos(i), 0.0]) for i in range(N_img)])
    pts_gt = np.column_stack(
        [rng.uniform(-2.0, 2.0, N_pts), rng.uniform(-1.5, 1.5, N_pts), rng.uniform(4.5, 9.0, N_pts)]
    )
    # Highly non-uniform track lengths (2..15 obs/pt) + shuffled order to stress sorted-slice while_loop
    oi_list, op_list = [], []
    for p in range(N_pts):
        if p < 60:
            deg = 15
        elif p % 3 == 0:
            deg = 7
        else:
            deg = 2
        imgs = rng.choice(N_img, size=deg, replace=False)
        for im in imgs:
            oi_list.append(int(im))
            op_list.append(p)
    perm = rng.permutation(len(oi_list))
    oi = np.asarray(oi_list, dtype=np.int32)[perm]
    op = np.asarray(op_list, dtype=np.int32)[perm]
    cam_pts = np.einsum("nij,nj->ni", Rs_gt[oi], pts_gt[op]) + ts_gt[oi]
    xy = np.asarray(project_cam_points(jnp.asarray(cam_pts), jnp.asarray(cam.to_unified())), dtype=np.float64)
    ts_pert = ts_gt + rng.normal(0.0, 0.02, ts_gt.shape)
    ts_pert[0] = ts_gt[0]
    pts_pert = pts_gt + rng.normal(0.0, 0.05, pts_gt.shape)
    ic = np.zeros(N_img, dtype=np.int32)
    cfg = BAConfig(max_iterations=15, refine_focal_length=True, refine_extra_params=True, use_float64=True)

    r_dense = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam], ic, oi, op, xy, config=cfg)
    monkeypatch.setattr(ba_mod, "_BA_CHUNKED_SCHUR_BYTES", 0)
    monkeypatch.setattr(ba_mod, "_BA_CHUNKED_SCHUR_MIN_PTS", 1)
    monkeypatch.setattr(ba_mod, "_BA_SCHUR_POINT_CHUNK", 64)
    r_chunk = run_bundle_adjustment(Rs_gt, ts_pert, pts_pert, [cam], ic, oi, op, xy, config=cfg)

    assert abs(r_chunk.final_rmse - r_dense.final_rmse) < 1e-10
    np.testing.assert_allclose(r_chunk.pts3d, r_dense.pts3d, atol=1e-8)
    np.testing.assert_allclose(r_chunk.cam_unified, r_dense.cam_unified, atol=1e-8)

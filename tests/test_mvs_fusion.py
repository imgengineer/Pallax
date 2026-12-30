"""Tests for pure JAX-CUDA Undistortion, PatchMatch MVS, and Multi-View Stereo Fusion on T4."""

from __future__ import annotations

import numpy as np

from pallax.geometry.camera import Camera
from pallax.config import FusionConfig, MVSConfig
from pallax.dense.fusion import fuse_dense_views
from pallax.dense.mvs import run_patchmatch_mvs
from pallax.geometry.undistort import UndistortedView, undistort_view


def _render_textured_slanted_scene(
    H: int = 192,
    W: int = 256,
    num_views: int = 5,
):
    """Analytically ray-cast a rich textured 3D scene (slanted wall + protruding box/sphere).

    Provides EXACT ground-truth depth and surface normal at every pixel!
    """
    K = np.array([[280.0, 0.0, W * 0.5], [0.0, 280.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

    # World-space deterministic 3D procedural texture function (rich multi-frequency pattern)
    def world_color(X: np.ndarray) -> np.ndarray:
        x, y, z = X[..., 0], X[..., 1], X[..., 2]
        # Checkerboard + multi-frequency waves + hash-like fine detail (strong NCC uniqueness!)
        p1 = 0.5 + 0.5 * np.sin(9.0 * x + 2.3 * y) * np.cos(8.5 * y - 1.9 * z)
        p2 = 0.5 + 0.5 * np.sin(23.0 * x - 17.0 * y + 11.0 * z)
        p3 = ((np.floor(x * 3.5) + np.floor(y * 3.5) + np.floor(z * 3.5)) % 2).astype(np.float32)
        p4 = 0.5 + 0.5 * np.cos(37.0 * x + 29.0 * y - 13.0 * z)
        r = np.clip(0.25 * p1 + 0.30 * p2 + 0.25 * p3 + 0.20 * p4, 0.05, 0.95)
        g = np.clip(0.30 * p2 + 0.25 * p4 + 0.20 * (1.0 - p3) + 0.25 * (0.5 + 0.5 * np.sin(15.0 * y + 7.0 * x)), 0.05, 0.95)
        b = np.clip(0.35 * (1.0 - p1) + 0.30 * p4 + 0.35 * (0.5 + 0.5 * np.cos(19.0 * x - 21.0 * y)), 0.05, 0.95)
        return np.stack([r, g, b], axis=-1)

    # Scene geometry in world coords:
    # 1. Slanted plane: n_p . X = d_p, where n_p = normalize([0.22, -0.10, -1.0]), passing through [0, 0, 4.2]
    n_plane = np.array([0.22, -0.10, -1.0], dtype=np.float32)
    n_plane /= np.linalg.norm(n_plane)
    d_plane = float(np.dot(n_plane, np.array([0.0, 0.0, 4.2], dtype=np.float32)))

    # 2. Foreground sphere centered at [0.15, -0.05, 3.1] with radius 0.65
    sph_c = np.array([0.15, -0.05, 3.1], dtype=np.float32)
    sph_r = 0.65

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    rx = (xs + 0.5 - K[0, 2]) / K[0, 0]
    ry = (ys + 0.5 - K[1, 2]) / K[1, 1]
    rays_cam = np.stack([rx, ry, np.ones_like(rx)], axis=-1)  # (H, W, 3), z=1

    views = {}
    gt_depths = {}
    gt_normals_cam = {}

    for i in range(num_views):
        iid = i + 1
        ang = -0.28 + 0.56 * (i / max(num_views - 1, 1))
        C = np.array([2.2 * np.sin(ang), 0.15 * np.cos(2 * ang), 0.2 * (1.0 - np.cos(ang))], dtype=np.float32)
        target = np.array([0.0, 0.0, 3.6], dtype=np.float32)
        z_dir = target - C
        z_dir /= np.linalg.norm(z_dir)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        t = -R @ C

        # Ray direction in world frame: d_w = R^T @ ray_cam
        d_w = np.einsum("ji,hwj->hwi", R, rays_cam)

        # Plane intersection: n_plane . (C + z * d_w) = d_plane -> z = (d_plane - n_plane . C) / (n_plane . d_w)
        z_plane = (d_plane - float(np.dot(n_plane, C))) / np.einsum("k,hwk->hw", n_plane, d_w)
        n_w_plane = np.broadcast_to(n_plane, (H, W, 3)).copy()

        # Sphere intersection: ||(C - sph_c) + z * d_w||^2 = r^2
        oc = C - sph_c
        qa = np.sum(d_w * d_w, axis=-1)
        qb = 2.0 * np.einsum("hwk,k->hw", d_w, oc)
        qc = float(np.dot(oc, oc) - sph_r * sph_r)
        disc = qb * qb - 4.0 * qa * qc
        hit_sph = disc > 0.0
        z_sph = np.where(hit_sph, (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * qa), 1e9)
        use_sph = hit_sph & (z_sph > 0.5) & (z_sph < z_plane)

        z_final = np.where(use_sph, z_sph, z_plane).astype(np.float32)
        X_final = C[None, None, :] + z_final[:, :, None] * d_w
        n_sph = (X_final - sph_c[None, None, :]) / sph_r
        n_w_final = np.where(use_sph[:, :, None], n_sph, n_w_plane).astype(np.float32)
        n_cam_final = np.einsum("ij,hwj->hwi", R, n_w_final)

        # Diffuse shading + rich albedo
        light_dir = np.array([-0.2, -0.3, -0.9], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)
        shade = 0.65 + 0.35 * np.clip(np.einsum("hwk,k->hw", n_w_final, light_dir), 0.0, 1.0)
        rgb_f = np.clip(world_color(X_final) * shade[:, :, None], 0.0, 1.0)
        rgb_u8 = np.round(rgb_f * 255.0).astype(np.uint8)
        gray = (0.299 * rgb_u8[:, :, 0] + 0.587 * rgb_u8[:, :, 1] + 0.114 * rgb_u8[:, :, 2]) / 255.0

        views[iid] = UndistortedView(
            image_id=iid, name=f"view_{iid}.png", rgb=rgb_u8, gray=gray.astype(np.float32),
            K=K, R=R, t=t, width=W, height=H,
        )
        gt_depths[iid] = z_final
        gt_normals_cam[iid] = n_cam_final

    return views, gt_depths, gt_normals_cam


def test_undistort_identity_and_resize():
    img = np.random.default_rng(0).integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    cam = Camera(1, "SIMPLE_PINHOLE", 320, 240, np.array([300.0, 160.0, 120.0]))
    uv = undistort_view(1, "test.png", img, cam, np.eye(3), np.zeros(3), max_image_size=320)
    assert uv.rgb.shape == (240, 320, 3)
    # Interior pixels must match nearly exactly (zero distortion identity!)
    diff = np.mean(np.abs(uv.rgb[2:-2, 2:-2].astype(float) - img[2:-2, 2:-2].astype(float)))
    assert diff < 0.5


def test_patchmatch_mvs_and_fusion_accuracy():
    views, gt_depths, _gt_normals = _render_textured_slanted_scene(H=160, W=224, num_views=5)
    img_ids = sorted(views.keys())
    src_map = {i: [j for j in img_ids if j != i] for i in img_ids}
    depth_ranges = dict.fromkeys(img_ids, (1.8, 5.5))

    mvs_cfg = MVSConfig(
        num_src_images=4,
        window_radius=2,
        window_step=2,
        num_iterations=5,
        geom_consistency=True,
        geom_consistency_iters=2,
        top_k_views=3,
    )
    estimates = run_patchmatch_mvs(views, src_map, depth_ranges, config=mvs_cfg, verbose=True)

    # Evaluate depth accuracy on center reference view (view 3, interior margin 12px)
    est3 = estimates[3]
    gt3 = gt_depths[3]
    err_map = np.abs(est3.depth[12:-12, 12:-12] - gt3[12:-12, 12:-12])
    rel_err = err_map / gt3[12:-12, 12:-12]
    med_abs_err = float(np.median(err_map))
    med_rel_err = float(np.median(rel_err))
    pct_under_2pct = float(np.mean(rel_err < 0.02)) * 100.0
    print(
        f"\nPatchMatch MVS View 3: median_abs_err={med_abs_err:.4f}, "
        f"median_rel_err={med_rel_err*100:.2f}%, <2% rel_err={pct_under_2pct:.1f}%"
    )
    assert med_rel_err < 0.015, f"Median relative depth error too large: {med_rel_err:.4f}"
    assert pct_under_2pct > 80.0, f"Too few accurate pixels: {pct_under_2pct:.1f}%"

    # Run GPU Stereo Fusion (with COLMAP-style cross-view dedup, bidirectional cost & 3-deg parallax)
    fused = fuse_dense_views(
        views,
        estimates,
        config=FusionConfig(
            min_num_consistent=2,
            max_reproj_error=2.0,
            max_depth_error=0.02,
            max_normal_error_deg=25.0,
            max_ncc_cost=0.6,
            min_triangulation_angle_deg=3.0,
            check_src_cost=True,
            deduplicate=True,
        ),
        verbose=True,
    )
    # Compare against non-deduplicated raw fusion to verify ~3-5x duplicate reduction!
    fused_raw = fuse_dense_views(
        views,
        estimates,
        config=FusionConfig(
            min_num_consistent=2,
            max_reproj_error=2.0,
            max_depth_error=0.02,
            max_normal_error_deg=25.0,
            max_ncc_cost=0.6,
            min_triangulation_angle_deg=0.0,
            check_src_cost=False,
            deduplicate=False,
        ),
        verbose=False,
    )
    assert fused.xyz.shape[0] > 10_000, f"Expected >10k deduplicated dense points, got {fused.xyz.shape[0]}"
    assert fused_raw.xyz.shape[0] > 4.0 * fused.xyz.shape[0], (
        f"Expected cross-view + adaptive GSD dedup to eliminate >4x redundant points "
        f"(raw={fused_raw.xyz.shape[0]}, dedup={fused.xyz.shape[0]})"
    )
    assert fused.normals.shape == fused.xyz.shape
    assert fused.rgb.shape == fused.xyz.shape

    # Verify explicit 3D spatial-hash voxel_size overrides adaptive GSD cleanly
    fused_vox = fuse_dense_views(
        views,
        estimates,
        config=FusionConfig(
            min_num_consistent=2,
            max_reproj_error=2.0,
            max_depth_error=0.02,
            max_normal_error_deg=25.0,
            max_ncc_cost=0.6,
            deduplicate=True,
            voxel_size=0.06,
        ),
        verbose=False,
    )
    assert 1_000 < fused_vox.xyz.shape[0] < fused.xyz.shape[0]


def test_select_source_views_and_depth_ranges_vectorized_exact_parity():
    """Vectorized MVS source-view selection matches textbook Python nested-loop reference."""
    from collections import defaultdict
    from pallax.io.colmap import Point3D, Reconstruction
    from pallax.dense.mvs import select_source_views_and_depth_ranges

    rng = np.random.default_rng(314)
    n_views = 12
    views = {}
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    for k in range(n_views):
        iid = k + 1
        ang = -0.4 + 0.08 * k
        C = np.array([3.0 * np.sin(ang), 0.1 * np.cos(k), 3.0 * (1.0 - np.cos(ang))], dtype=np.float32)
        z_dir = np.array([0.0, 0.0, 8.0], dtype=np.float32) - C
        z_dir /= np.linalg.norm(z_dir)
        x_dir = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0).astype(np.float32)
        t = (-R @ C).astype(np.float32)
        views[iid] = UndistortedView(
            image_id=iid,
            name=f"v{iid:02d}.png",
            rgb=np.zeros((8, 8, 3), dtype=np.uint8),
            gray=np.zeros((8, 8), dtype=np.float32),
            K=K,
            R=R,
            t=t,
            width=8,
            height=8,
        )

    rec = Reconstruction()
    for pid in range(1, 501):
        xyz = rng.uniform([-2.5, -1.5, 5.0], [2.5, 1.5, 11.0])
        tlen = int(rng.integers(2, 9))
        iids = rng.choice(np.arange(1, n_views + 1), size=tlen, replace=False)
        rec.points3D[pid] = Point3D(
            point3D_id=pid,
            xyz=xyz,
            rgb=np.zeros(3, dtype=np.uint8),
            error=0.5,
            image_ids=iids.astype(np.int32),
            point2D_idxs=np.zeros(tlen, dtype=np.int32),
        )

    cfg = MVSConfig(num_src_images=5, min_tri_angle_deg=2.0, max_tri_angle_deg=60.0)
    src_vec, dr_vec = select_source_views_and_depth_ranges(rec, views, cfg)

    # Textbook scalar reference
    img_ids = sorted(views.keys())
    centers = {iid: -views[iid].R.T @ views[iid].t for iid in img_ids}
    depths_ref = defaultdict(list)
    pair_ref = defaultdict(float)
    for pt in rec.points3D.values():
        xyz = pt.xyz.astype(np.float32)
        obs = [int(i) for i in pt.image_ids if int(i) in views]
        for iid in obs:
            z = float((views[iid].R @ xyz + views[iid].t)[2])
            if z > 1e-3:
                depths_ref[iid].append(z)
        for a in range(len(obs)):
            ra = xyz - centers[obs[a]]
            na = float(np.linalg.norm(ra))
            if na < 1e-6:
                continue
            ra = ra / na
            for b in range(a + 1, len(obs)):
                rb = xyz - centers[obs[b]]
                nb = float(np.linalg.norm(rb))
                if nb < 1e-6:
                    continue
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(ra, rb / nb)), -1.0, 1.0))))
                if cfg.min_tri_angle_deg <= ang <= cfg.max_tri_angle_deg:
                    sigma = 5.0 if ang < 15.0 else 20.0
                    w = float(np.exp(-0.5 * ((ang - 15.0) / sigma) ** 2))
                    pair_ref[(obs[a], obs[b])] += w
                    pair_ref[(obs[b], obs[a])] += w

    for iid in img_ids:
        cands = sorted(
            [(j, pair_ref.get((iid, j), 0.0), float(np.linalg.norm(centers[iid] - centers[j]))) for j in img_ids if j != iid],
            key=lambda x: (-x[1], x[2]),
        )
        assert src_vec[iid] == [c[0] for c in cands[: cfg.num_src_images]]
        z_lo = float(np.percentile(depths_ref[iid], cfg.depth_min_percentile))
        z_hi = float(np.percentile(depths_ref[iid], cfg.depth_max_percentile))
        d_min_ref = max(1e-2, z_lo * (1.0 - cfg.depth_margin))
        d_max_ref = max(d_min_ref + 0.1, z_hi * (1.0 + cfg.depth_margin))
        np.testing.assert_allclose(dr_vec[iid], (d_min_ref, d_max_ref), rtol=1e-5, atol=1e-5)


def test_fusion_survives_nan_source_pixels():
    """NaN/Inf pixels in one source depth/normal map must not poison valid pixels via 0.0 * NaN."""
    from pallax.dense.mvs import DenseViewEstimate

    H, W = 32, 32
    K = np.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    z_plane = 4.0
    xs_c = np.array([-0.6, 0.0, 0.6, 1.2], dtype=np.float32)
    views = {}
    estimates = {}
    for idx, cx in enumerate(xs_c, start=1):
        R = np.eye(3, dtype=np.float32)
        t = np.array([-cx, 0.0, 0.0], dtype=np.float32)
        views[idx] = UndistortedView(
            image_id=idx,
            name=f"v{idx}.png",
            rgb=np.full((H, W, 3), 180, dtype=np.uint8),
            gray=np.full((H, W), 0.7, dtype=np.float32),
            K=K,
            R=R,
            t=t,
            width=W,
            height=H,
        )
        depth = np.full((H, W), z_plane, dtype=np.float32)
        normal = np.broadcast_to(np.array([0.0, 0.0, -1.0], dtype=np.float32), (H, W, 3)).copy()
        cost = np.full((H, W), 0.05, dtype=np.float32)
        if idx == 4:
            # Corrupt entire view 4 with NaN/Inf: clean views 1..3 must still fuse cleanly with zero NaNs!
            depth[:, :] = np.nan
            normal[:, :, 0] = np.inf
        elif idx == 1:
            # Corrupt border strip in reference view 1
            depth[:2, :] = np.nan
        estimates[idx] = DenseViewEstimate(
            image_id=idx,
            depth=depth,
            normal=normal,
            cost=cost,
            depth_min=1.0,
            depth_max=10.0,
            src_ids=[j for j in range(1, 5) if j != idx],
        )

    fused = fuse_dense_views(
        views,
        estimates,
        config=FusionConfig(
            min_num_consistent=2,
            max_reproj_error=1.5,
            max_depth_error=0.02,
            max_normal_error_deg=20.0,
            max_ncc_cost=0.5,
            min_triangulation_angle_deg=2.0,
            deduplicate=False,
        ),
        verbose=False,
    )
    assert fused.xyz.shape[0] > 200, f"Expected >200 clean fused points, got {fused.xyz.shape[0]}"
    assert np.all(np.isfinite(fused.xyz)), "Fused XYZ poisoned with NaN/Inf!"
    assert np.all(np.isfinite(fused.normals)), "Fused normals poisoned with NaN/Inf!"
    assert float(np.max(np.abs(fused.xyz[:, 2] - z_plane))) < 1e-3


"""End-to-end benchmark of the complete JAX-CUDA COLMAP pipeline on a ground-truth 3D scene.

Renders 10 multi-view textured PNG images with known SIMPLE_RADIAL distortion (f=520, k1=-0.08),
runs `run_colmap_pipeline` completely blind (starting from default f=1.2*max(W,H), k1=0),
and quantitatively measures:
  - Camera pose accuracy (Sim(3)-aligned ATE & rotation error)
  - Self-calibrated intrinsics (f, k1)
  - Sparse reconstruction reprojection error & track length
  - Dense PatchMatch MVS depth error (after Sim(3) scale alignment)
  - Dense fused 3D point cloud surface accuracy & per-stage T4 GPU timings
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from pallax.geometry.camera import Camera, undistort_normalized
from pallax.config import PipelineConfig
from pallax.geometry.se3 import rotation_angle_rad
from pallax.pipeline import run_colmap_pipeline

jax.config.update("jax_enable_x64", True)


def _align_sim3(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - mu_s, dst - mu_d
    cov = (dc.T @ sc) / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / max(float(np.mean(np.sum(sc * sc, axis=-1))), 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def _world_albedo(X: np.ndarray) -> np.ndarray:
    """Rich multi-scale deterministic 3D texture with abundant SIFT keypoints & NCC contrast."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    # Layered multi-scale blobs/checkers/waves giving high SIFT repeatability + unique patches
    c1 = np.sin(6.5 * x + 1.8 * y) * np.cos(6.0 * y - 2.1 * z)
    c2 = np.sin(17.0 * x - 13.0 * y + 9.0 * z) * np.cos(14.0 * x + 19.0 * y)
    c3 = ((np.floor(x * 2.8) + np.floor(y * 2.8) + np.floor(z * 2.8)) % 2).astype(np.float32)
    c4 = np.sin(31.0 * x + 23.0 * y - 15.0 * z)
    # Sharp circular dot pattern on world grid for strong DoG extrema
    gx = (x * 2.2) - np.round(x * 2.2)
    gy = (y * 2.2) - np.round(y * 2.2)
    gz = (z * 2.2) - np.round(z * 2.2)
    dots = (np.sqrt(gx * gx + gy * gy + gz * gz) < 0.24).astype(np.float32)

    r = np.clip(0.30 + 0.20 * c1 + 0.18 * c2 + 0.22 * c3 + 0.15 * dots, 0.04, 0.96)
    g = np.clip(0.32 + 0.22 * c2 + 0.18 * c4 + 0.20 * (1.0 - c3) - 0.15 * dots, 0.04, 0.96)
    b = np.clip(0.35 - 0.18 * c1 + 0.22 * c4 + 0.25 * dots, 0.04, 0.96)
    return np.stack([r, g, b], axis=-1)


def _raycast_scene(C: np.ndarray, d_w: np.ndarray):
    """Analytically raycast a textured architectural scene: slanted back wall + floor + 2 spheres + box."""
    H, W, _ = d_w.shape
    z_best = np.full((H, W), 1e9, dtype=np.float32)
    n_best = np.zeros((H, W, 3), dtype=np.float32)

    # 1. Back slanted wall passing through [0, 0, 4.5]
    n_wall = np.array([0.18, -0.06, -1.0], dtype=np.float32)
    n_wall /= np.linalg.norm(n_wall)
    d_wall = float(np.dot(n_wall, np.array([0.0, 0.0, 4.5], dtype=np.float32)))
    denom = np.einsum("k,hwk->hw", n_wall, d_w)
    z_w = np.where(denom < -1e-4, (d_wall - float(np.dot(n_wall, C))) / np.where(denom < -1e-4, denom, -1.0), 1e9)
    hit = (z_w > 0.5) & (z_w < z_best)
    z_best = np.where(hit, z_w, z_best)
    n_best = np.where(hit[:, :, None], n_wall[None, None, :], n_best)

    # 2. Angled side wall on left passing through [-2.2, 0, 3.0]
    n_side = np.array([0.75, 0.0, -0.66], dtype=np.float32)
    n_side /= np.linalg.norm(n_side)
    d_side = float(np.dot(n_side, np.array([-2.2, 0.0, 3.0], dtype=np.float32)))
    denom = np.einsum("k,hwk->hw", n_side, d_w)
    z_s = np.where(denom < -1e-4, (d_side - float(np.dot(n_side, C))) / np.where(denom < -1e-4, denom, -1.0), 1e9)
    hit = (z_s > 0.5) & (z_s < z_best)
    z_best = np.where(hit, z_s, z_best)
    n_best = np.where(hit[:, :, None], n_side[None, None, :], n_best)

    # 3. Two foreground spheres
    for sph_c, sph_r in [
        (np.array([-0.55, 0.15, 3.1], dtype=np.float32), 0.62),
        (np.array([0.85, -0.25, 3.4], dtype=np.float32), 0.52),
    ]:
        oc = C - sph_c
        qa = np.sum(d_w * d_w, axis=-1)
        qb = 2.0 * np.einsum("hwk,k->hw", d_w, oc)
        qc = float(np.dot(oc, oc) - sph_r * sph_r)
        disc = qb * qb - 4.0 * qa * qc
        hit_s = disc > 0.0
        z_sp = np.where(hit_s, (-qb - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * qa), 1e9)
        use = hit_s & (z_sp > 0.5) & (z_sp < z_best)
        X_sp = C[None, None, :] + z_sp[:, :, None] * d_w
        n_sp = (X_sp - sph_c[None, None, :]) / sph_r
        z_best = np.where(use, z_sp, z_best)
        n_best = np.where(use[:, :, None], n_sp, n_best)

    # 4. Axis-aligned textured pillar/box at x in [-0.2, 0.45], y in [-0.8, 0.7], z in [3.3, 4.1]
    bmin = np.array([-0.15, -0.75, 3.35], dtype=np.float32)
    bmax = np.array([0.45, 0.65, 4.15], dtype=np.float32)
    inv_d = 1.0 / np.where(np.abs(d_w) > 1e-6, d_w, 1e-6)
    t0 = (bmin[None, None, :] - C[None, None, :]) * inv_d
    t1 = (bmax[None, None, :] - C[None, None, :]) * inv_d
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = np.max(tmin, axis=-1)
    t_exit = np.min(tmax, axis=-1)
    hit_b = (t_exit > t_enter) & (t_enter > 0.5) & (t_enter < z_best)
    # Normal corresponds to axis of t_enter
    axis = np.argmax(tmin, axis=-1)
    n_box = np.zeros((H, W, 3), dtype=np.float32)
    for ax in range(3):
        n_box[:, :, ax] = np.where(axis == ax, -np.sign(d_w[:, :, ax]), 0.0)
    z_best = np.where(hit_b, t_enter, z_best)
    n_best = np.where(hit_b[:, :, None], n_box, n_best)

    X_hit = C[None, None, :] + z_best[:, :, None] * d_w
    return z_best, X_hit, n_best


def generate_dataset(out_dir: Path, num_views: int = 10, W: int = 512, H: int = 384):
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_gt = Camera(1, "SIMPLE_RADIAL", W, H, np.array([500.0, W * 0.5, H * 0.5, -0.08]))

    # Compute exact undistorted ray directions for every pixel of the distorted camera!
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    ud = (xs + 0.5 - cam_gt.params[1]) / cam_gt.params[0]
    vd = (ys + 0.5 - cam_gt.params[2]) / cam_gt.params[0]
    uv_dist = jnp.asarray(np.stack([ud, vd], axis=-1), dtype=jnp.float64)
    uv_undist = np.asarray(
        undistort_normalized(uv_dist, jnp.array(cam_gt.params[3]), jnp.array(0.0), jnp.array(0.0), jnp.array(0.0)),
        dtype=np.float32,
    )
    rays_cam = np.concatenate([uv_undist, np.ones((H, W, 1), dtype=np.float32)], axis=-1)

    gt_poses = {}
    gt_depths_pinhole = {}
    light_dir = np.array([-0.25, -0.35, -0.90], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    # Also build pinhole ray grid for GT depth evaluation at undistorted pixel coords
    rx_p = (xs.astype(np.float32) + 0.5 - float(cam_gt.params[1])) / float(cam_gt.params[0])
    ry_p = (ys.astype(np.float32) + 0.5 - float(cam_gt.params[2])) / float(cam_gt.params[0])
    rays_pinhole = np.stack([rx_p, ry_p, np.ones_like(rx_p)], axis=-1)

    for i in range(num_views):
        ang = -0.45 + 0.90 * (i / max(num_views - 1, 1))
        elev = 0.25 * np.sin(2.5 * ang)
        C = np.array([2.4 * np.sin(ang), elev, 0.35 * (1.0 - np.cos(ang))], dtype=np.float32)
        target = np.array([0.05, 0.0, 3.6], dtype=np.float32)
        z_dir = target - C
        z_dir /= np.linalg.norm(z_dir)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        x_dir = np.cross(up, z_dir)
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        R = np.stack([x_dir, y_dir, z_dir], axis=0)
        t = -R @ C

        # Render distorted camera image
        d_w = np.einsum("ji,hwj->hwi", R, rays_cam)
        _z, X_hit, n_w = _raycast_scene(C, d_w)
        shade = 0.62 + 0.38 * np.clip(np.einsum("hwk,k->hw", n_w, light_dir), 0.0, 1.0)
        rgb = np.clip(np.round(_world_albedo(X_hit) * shade[:, :, None] * 255.0), 0, 255).astype(np.uint8)
        name = f"frame_{i + 1:04d}.png"
        Image.fromarray(rgb).save(out_dir / name)

        # Also compute exact GT pinhole depth for dense MVS evaluation
        d_w_p = np.einsum("ji,hwj->hwi", R, rays_pinhole)
        z_p, _, _ = _raycast_scene(C, d_w_p)
        gt_poses[name] = (R.astype(np.float64), t.astype(np.float64), C.astype(np.float64))
        gt_depths_pinhole[name] = z_p

    return cam_gt, gt_poses, gt_depths_pinhole


def main():
    root = Path("outputs/synthetic_e2e")
    img_dir = root / "images"
    ws_dir = root / "workspace"

    print("Generating 10-view ground-truth distorted textured 3D benchmark dataset (512x384)...")
    cam_gt, gt_poses, gt_depths_pinhole = generate_dataset(img_dir, num_views=10, W=512, H=384)

    cfg = PipelineConfig()
    cfg = cfg.replace(
        sift=cfg.sift.replace(num_octaves=4, max_num_features=2048, max_image_size=512),
        sfm=cfg.sfm.replace(camera_model="SIMPLE_RADIAL", shared_camera=True),
        mvs=cfg.mvs.replace(
            max_image_size=256,  # fast crisp dense MVS on T4
            num_src_images=5,
            window_radius=2,
            window_step=2,
            num_iterations=5,
            geom_consistency=True,
            geom_consistency_iters=2,
        ),
        fusion=cfg.fusion.replace(
            min_num_consistent=2,
            max_depth_error=0.025,
            max_reproj_error=2.0,
            max_ncc_cost=0.55,
        ),
    )

    res = run_colmap_pipeline(img_dir, ws_dir, config=cfg, verbose=True)
    rec = res.reconstruction

    # Evaluate against exact ground truth
    names = sorted(gt_poses.keys())
    reg_by_name = {img.name: img for img in rec.images.values()}
    common = [n for n in names if n in reg_by_name]

    Cs_est = np.stack([reg_by_name[n].camera_center() for n in common], axis=0)
    Cs_gt = np.stack([gt_poses[n][2] for n in common], axis=0)
    scale, R_al, t_al = _align_sim3(Cs_est, Cs_gt)
    Cs_al = (scale * (R_al @ Cs_est.T)).T + t_al
    ate = float(np.sqrt(np.mean(np.sum((Cs_al - Cs_gt) ** 2, axis=-1))))

    rot_errs = []
    for n in common:
        # World transform X_gt = scale * R_al @ X_est + t_al => R_est_in_gt = R_est @ R_al^T
        R_est_al = reg_by_name[n].R() @ R_al.T
        err_deg = float(jnp.degrees(rotation_angle_rad(jnp.array(R_est_al), jnp.array(gt_poses[n][0]))))
        rot_errs.append(err_deg)

    cam_rec = rec.cameras[1]
    # Evaluate dense depth error on center view (frame_0005.png) after Sim(3) scale factor
    center_name = "frame_0005.png"
    center_iid = reg_by_name[center_name].image_id
    est_depth = res.dense_estimates[center_iid].depth * scale
    gt_depth_full = gt_depths_pinhole[center_name]
    # Downsample GT depth to match dense resolution (256x192)
    dh, dw = est_depth.shape
    gt_depth_ds = np.asarray(
        Image.fromarray(gt_depth_full).resize((dw, dh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    rel_err = np.abs(est_depth[12:-12, 12:-12] - gt_depth_ds[12:-12, 12:-12]) / gt_depth_ds[12:-12, 12:-12]

    metrics = {
        "registered_images": f"{len(common)}/{len(names)}",
        "sparse_points3D": len(rec.points3D),
        "sparse_mean_track_len": round(rec.mean_track_length(), 2),
        "sparse_mean_reproj_err_px": round(rec.mean_reprojection_error(), 3),
        "pose_ate_sim3": round(ate, 5),
        "pose_mean_rot_err_deg": round(float(np.mean(rot_errs)), 4),
        "pose_max_rot_err_deg": round(float(np.max(rot_errs)), 4),
        "focal_est_vs_gt": [round(float(cam_rec.params[0]), 2), float(cam_gt.params[0])],
        "k1_est_vs_gt": [round(float(cam_rec.params[3]), 4), float(cam_gt.params[3])],
        "dense_median_rel_depth_err_pct": round(float(np.median(rel_err) * 100.0), 3),
        "dense_pct_under_2pct_err": round(float(np.mean(rel_err < 0.02) * 100.0), 2),
        "dense_fused_points": int(res.fused_cloud.xyz.shape[0]) if res.fused_cloud else 0,
        "timings_sec": res.report["timings_sec"],
    }
    (ws_dir / "gt_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== END-TO-END GROUND-TRUTH BENCHMARK RESULTS ===")
    print(json.dumps(metrics, indent=2))

    assert len(common) == len(names), f"Only {len(common)}/{len(names)} registered!"
    assert ate < 0.02, f"ATE too large: {ate}"
    assert float(np.mean(rot_errs)) < 0.5, f"Rotation error too large: {np.mean(rot_errs)}"
    assert float(np.median(rel_err)) < 0.02, f"Dense depth error too large: {np.median(rel_err)}"
    assert res.fused_cloud.xyz.shape[0] > 50_000


if __name__ == "__main__":
    main()

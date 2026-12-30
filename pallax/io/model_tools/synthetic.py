"""COLMAP ``synthetic_dataset_generator`` with batched JAX projections and pair geometry."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Tuple

import numpy as np

from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np, write_reconstruction


def generate_synthetic_dataset(
    output_path: str | Path,
    num_images: int = 8,
    num_points3d: int = 200,
    width: int = 640,
    height: int = 480,
    camera_model: str = "SIMPLE_RADIAL",
    noise_px: float = 0.25,
    with_pose_priors: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """COLMAP ``synthetic_dataset_generator``: synthesize images, ``database.db``, and GT ``sparse/0``."""
    if num_images < 1 or num_points3d < 1 or min(width, height) < 5 or noise_px < 0:
        raise ValueError("Expected positive image and point counts, dimensions >= 5, and non-negative noise")
    out = Path(output_path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Synthetic output directory must be empty: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "dataset"
        summary = _generate_synthetic_dataset(
            staged, num_images, num_points3d, width, height, camera_model, noise_px, with_pose_priors, seed
        )
        staged.rename(out)
    summary["output_path"] = str(out)
    return summary


def _generate_synthetic_dataset(
    out_p: Path, num_images, num_points3d, width, height, camera_model, noise_px, with_pose_priors, seed,
) -> Dict[str, object]:
    import jax
    import jax.numpy as jnp
    from PIL import Image

    from pallax.geometry.camera import Camera, project_cam_points
    from pallax.geometry.se3 import essential_from_pose, fundamental_from_essential, se3_transform
    from pallax.geometry.two_view import TwoViewGeometry
    from pallax.io.database import ColmapDatabase, PosePrior
    from pallax.types import x64_context

    rng = np.random.default_rng(seed)
    img_dir = out_p / "images"
    sparse_dir = out_p / "sparse" / "0"
    img_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_p / "database.db"

    cam = Camera.from_default(1, width, height, model=camera_model, focal_factor=1.1)
    K_mat = cam.K_matrix()

    pts_xyz = rng.uniform([-2.0, -1.3, -1.2], [2.0, 1.3, 1.2], size=(num_points3d, 3))
    pts_rgb = rng.integers(40, 235, size=(num_points3d, 3), dtype=np.uint8)
    pts_desc = rng.normal(size=(num_points3d, 128)).astype(np.float32)
    pts_desc /= np.maximum(np.linalg.norm(pts_desc, axis=-1, keepdims=True), 1e-8)

    # Build all camera poses up front
    Rs_all = np.empty((num_images, 3, 3), dtype=np.float64)
    ts_all = np.empty((num_images, 3), dtype=np.float64)
    Cs_all = np.empty((num_images, 3), dtype=np.float64)
    for i in range(num_images):
        ang = -0.7 + 1.4 * (i / max(num_images - 1, 1))
        C = np.array([6.0 * np.sin(ang), 0.3 * np.sin(2 * ang), -6.0 * np.cos(ang)], dtype=np.float64)
        z = -C / np.linalg.norm(C)
        x = np.cross(np.array([0.0, -1.0, 0.0]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.stack([x, y, z], axis=0)
        Rs_all[i] = R
        ts_all[i] = -R @ C
        Cs_all[i] = C
    qvecs_all = rotmat_to_qvec_np(Rs_all)

    # Single batched JAX projection across all num_images x num_points3d
    with x64_context(True):
        u_cam = jnp.asarray(cam.to_unified(), dtype=jnp.float64)
        Rs_j, ts_j, pts_j = jax.device_put((Rs_all, ts_all, pts_xyz))

        def _proj_view(R_i, t_i):
            xc = se3_transform(R_i, t_i, pts_j)
            return project_cam_points(xc, u_cam), xc[:, 2]

        proj_all_j, zs_all_j = jax.vmap(_proj_view)(Rs_j, ts_j)
        proj_all_h, zs_all_h = jax.device_get((proj_all_j, zs_all_j))
    proj_all = np.asarray(proj_all_h, dtype=np.float64)
    zs_all = np.asarray(zs_all_h, dtype=np.float64)

    rec = Reconstruction(cameras={1: cam})
    gt_idx_by_img: Dict[int, Dict[int, int]] = {}
    poses_gt: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    margin = min(8, max(1, min(width, height) // 4))

    with ColmapDatabase(db_path) as db:
        db.add_camera(cam, camera_id=1)
        for i in range(num_images):
            iid = i + 1
            R, t, C = Rs_all[i], ts_all[i], Cs_all[i]
            poses_gt[iid] = (R, t, C)
            proj = proj_all[i]
            zs = zs_all[i]
            vis = np.nonzero(
                (zs > 0.2)
                & (proj[:, 0] > margin)
                & (proj[:, 0] < width - margin)
                & (proj[:, 1] > margin)
                & (proj[:, 1] < height - margin)
            )[0]
            xy = proj[vis] + rng.normal(0.0, noise_px, size=(vis.shape[0], 2))
            kpts = np.column_stack([xy, np.full(vis.shape[0], 2.0), np.zeros(vis.shape[0])]).astype(np.float32)
            descs = pts_desc[vis] + rng.normal(0.0, 0.02, size=(vis.shape[0], 128)).astype(np.float32)
            descs /= np.maximum(np.linalg.norm(descs, axis=-1, keepdims=True), 1e-8)

            # Render crisp textured synthetic PNG with painted feature blobs
            canvas = np.full((height, width, 3), 24, dtype=np.uint8)
            for k_local, p_idx in enumerate(vis):
                cx_i = int(np.clip(round(xy[k_local, 0]), 2, width - 3))
                cy_i = int(np.clip(round(xy[k_local, 1]), 2, height - 3))
                canvas[cy_i - 2 : cy_i + 3, cx_i - 2 : cx_i + 3] = pts_rgb[p_idx]
            name = f"synth_{iid:04d}.png"
            Image.fromarray(canvas).save(img_dir / name)

            db.add_image(name, 1, image_id=iid)
            db.add_keypoints(iid, kpts)
            db.add_descriptors(iid, descs)
            if with_pose_priors:
                db.add_pose_prior(PosePrior(iid, C + rng.normal(0.0, 0.02, 3), coordinate_system=1))

            gt_idx_by_img[iid] = {int(p): k for k, p in enumerate(vis)}
            rec.images[iid] = RegisteredImage(
                image_id=iid,
                name=name,
                camera_id=1,
                qvec=qvecs_all[i].copy(),
                tvec=t.copy(),
                xys=xy.copy(),
                point3D_ids=np.full(vis.shape[0], -1, dtype=np.int64),
            )

        for p_idx in range(num_points3d):
            obs_i, obs_k = [], []
            for iid in range(1, num_images + 1):
                if p_idx in gt_idx_by_img[iid]:
                    obs_i.append(iid)
                    obs_k.append(gt_idx_by_img[iid][p_idx])
            if len(obs_i) >= 2:
                pid = p_idx + 1
                rec.points3D[pid] = Point3D(
                    point3D_id=pid,
                    xyz=pts_xyz[p_idx].copy(),
                    rgb=pts_rgb[p_idx].copy(),
                    error=float(noise_px),
                    image_ids=np.array(obs_i, dtype=np.int32),
                    point2D_idxs=np.array(obs_k, dtype=np.int32),
                )
                for iid_o, k_o in zip(obs_i, obs_k):
                    rec.images[iid_o].point3D_ids[k_o] = pid

        # Collect valid pairs and compute all E/F matrices in one batched JAX call
        pair_meta = []
        R_rels = []
        t_units = []
        for i in range(1, num_images + 1):
            for j in range(i + 1, num_images + 1):
                shared = sorted(set(gt_idx_by_img[i].keys()) & set(gt_idx_by_img[j].keys()))
                if len(shared) < 15:
                    continue
                m = np.array([[gt_idx_by_img[i][p], gt_idx_by_img[j][p]] for p in shared], dtype=np.int32)
                R1, t1, _ = poses_gt[i]
                R2, t2, _ = poses_gt[j]
                R_rel = R2 @ R1.T
                t_rel = t2 - R_rel @ t1
                t_unit = t_rel / max(float(np.linalg.norm(t_rel)), 1e-12)
                pair_meta.append((i, j, m, R_rel, t_unit))
                R_rels.append(R_rel)
                t_units.append(t_unit)

        n_pairs = len(pair_meta)
        if n_pairs > 0:
            with x64_context(True):
                R_rel_j, t_unit_j, K_j = jax.device_put(
                    (np.stack(R_rels, axis=0), np.stack(t_units, axis=0), K_mat)
                )
                E_all_j = jax.vmap(essential_from_pose)(R_rel_j, t_unit_j)
                F_all_j = jax.vmap(lambda E_i: fundamental_from_essential(E_i, K_j, K_j))(E_all_j)
                E_all_h, F_all_h = jax.device_get((E_all_j, F_all_j))
            E_all = np.asarray(E_all_h, dtype=np.float64)
            F_all = np.asarray(F_all_h, dtype=np.float64)

            db.add_matches_batch((i, j, m) for i, j, m, _R, _t in pair_meta)
            eye3 = np.eye(3, dtype=np.float64)
            db.add_two_view_geometries_batch(
                (
                    i,
                    j,
                    TwoViewGeometry(
                        config_type="CALIBRATED",
                        E=E_all[idx],
                        F=F_all[idx],
                        H=eye3.copy(),
                        R=R_rel,
                        t=t_unit,
                        inlier_matches=m,
                        inlier_mask=np.ones(m.shape[0], dtype=bool),
                        num_inliers=int(m.shape[0]),
                        homography_inliers=0,
                        median_tri_angle_deg=12.0,
                    ),
                )
                for idx, (i, j, m, R_rel, t_unit) in enumerate(pair_meta)
            )
        db.commit()

    write_reconstruction(rec, sparse_dir, binary=True, text=True)
    return {
        "output_path": str(out_p),
        "num_images": num_images,
        "num_points3D": len(rec.points3D),
        "num_pairs": n_pairs,
        "camera_model": camera_model,
    }

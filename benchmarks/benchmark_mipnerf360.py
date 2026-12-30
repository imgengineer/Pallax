"""End-to-end Mip-NeRF 360 benchmark & Sim(3) GT Pose Audit for Pallax.

Runs full pure JAX-CUDA SfM (GLOMAP Global SfM and/or Incremental SfM) + optional
PatchMatch MVS + Stereo Fusion + 3D FFT Poisson Meshing on official Mip-NeRF 360
scenes (125-292 images, real 360-degree outdoor & indoor orbits), and audits
recovered camera poses & intrinsics directly against official Mip-NeRF 360
COLMAP ``sparse/0`` ground truth!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Dict

import jax
import numpy as np

from pallax.config import PipelineConfig
from pallax.data.dataloader import has_grain, has_opencv
from pallax.solvers.global_sfm import GlobalSfMConfig
from pallax.io.colmap import Reconstruction, read_reconstruction
from pallax.kernels.mosaic import has_mosaic_gpu
from pallax.pipeline import run_colmap_pipeline


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """Exact Umeyama Sim(3): dst ~= s * R @ src + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    var_s = float(np.mean(np.sum(sc * sc, axis=1)))
    cov = (dc.T @ sc) / float(src.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def audit_against_mipnerf360_gt(rec_est: Reconstruction, gt_sparse_dir: Path, img_scale_div: float = 4.0) -> Dict[str, object]:
    """Compare reconstructed poses & focal length against official Mip-NeRF 360 COLMAP GT."""
    rec_gt = read_reconstruction(gt_sparse_dir)
    gt_by_name = {Path(img.name).name: img for img in rec_gt.images.values()}
    est_by_name = {Path(img.name).name: img for img in rec_est.images.values()}

    common = sorted(set(gt_by_name.keys()) & set(est_by_name.keys()))
    if len(common) < 3:
        return {
            "num_gt_images": len(gt_by_name),
            "num_registered_images": len(est_by_name),
            "num_common_images": len(common),
            "error": "Too few common images for Sim(3) alignment",
        }

    C_est = np.stack([est_by_name[n].camera_center() for n in common], axis=0)
    C_gt = np.stack([gt_by_name[n].camera_center() for n in common], axis=0)
    R_est = np.stack([est_by_name[n].R() for n in common], axis=0)
    R_gt = np.stack([gt_by_name[n].R() for n in common], axis=0)

    scale, R_sim, t_sim = _umeyama_sim3(C_est, C_gt)
    C_aligned = scale * (C_est @ R_sim.T) + t_sim[None, :]
    pos_err = np.linalg.norm(C_aligned - C_gt, axis=-1)

    # Normalize ATE by GT camera orbit radius (mean distance to centroid) for scale-free metric
    gt_radius = float(np.mean(np.linalg.norm(C_gt - C_gt.mean(axis=0, keepdims=True), axis=-1)))

    # Rotation alignment error: R_est_aligned = R_est @ R_sim^T should equal R_gt
    rot_errs_deg = []
    for i in range(len(common)):
        R_diff = (R_est[i] @ R_sim.T) @ R_gt[i].T
        tr = float(np.clip(0.5 * (np.trace(R_diff) - 1.0), -1.0, 1.0))
        rot_errs_deg.append(float(np.degrees(np.arccos(tr))))
    rot_errs_deg_arr = np.array(rot_errs_deg, dtype=np.float64)

    # Compare focal length (accounting for images_4 4x downsampling relative to full-res GT)
    gt_cam = next(iter(rec_gt.cameras.values()))
    est_cam = next(iter(rec_est.cameras.values()))
    gt_f_scaled = float(gt_cam.params[0]) / float(img_scale_div)
    est_f = float(est_cam.params[0])
    focal_rel_err_pct = abs(est_f - gt_f_scaled) / max(gt_f_scaled, 1e-6) * 100.0

    return {
        "num_gt_images": len(gt_by_name),
        "num_registered_images": len(est_by_name),
        "num_common_images": len(common),
        "registration_rate_pct": round(100.0 * len(common) / max(len(gt_by_name), 1), 2),
        "sim3_scale": round(scale, 5),
        "gt_orbit_radius": round(gt_radius, 4),
        "ate_rmse_raw": round(float(np.sqrt(np.mean(pos_err ** 2))), 5),
        "ate_median_raw": round(float(np.median(pos_err)), 5),
        "ate_max_raw": round(float(np.max(pos_err)), 5),
        "ate_rmse_pct_of_radius": round(float(np.sqrt(np.mean(pos_err ** 2))) / max(gt_radius, 1e-9) * 100.0, 4),
        "ate_median_pct_of_radius": round(float(np.median(pos_err)) / max(gt_radius, 1e-9) * 100.0, 4),
        "rot_err_mean_deg": round(float(np.mean(rot_errs_deg_arr)), 4),
        "rot_err_median_deg": round(float(np.median(rot_errs_deg_arr)), 4),
        "rot_err_p95_deg": round(float(np.percentile(rot_errs_deg_arr, 95)), 4),
        "rot_err_max_deg": round(float(np.max(rot_errs_deg_arr)), 4),
        "gt_focal_px": round(gt_f_scaled, 2),
        "est_focal_px": round(est_f, 2),
        "focal_rel_err_pct": round(focal_rel_err_pct, 2),
    }


def make_mipnerf360_config(
    *,
    matcher: str = "vocab_tree",
    num_neighbors: int = 25,
    sift_max_size: int = 1200,
    sift_max_features: int = 4096,
    run_dense: bool = False,
    dense_max_size: int = 400,
    max_positioning_tracks: int = 2**31 - 1,
    ba_backend: str = "ceres",
) -> tuple[PipelineConfig, GlobalSfMConfig]:
    cfg = PipelineConfig()
    cfg = cfg.replace(
        sift=cfg.sift.replace(
            num_octaves=4,
            max_image_size=sift_max_size,
            max_num_features=sift_max_features,
        ),
        match=cfg.match.replace(
            mode=matcher,
            vocab_tree_num_words=256,
            vocab_tree_num_neighbors=num_neighbors,
            sequential_overlap=12,
            loop_detection=True,
            loop_detection_period=5,
            loop_detection_num_images=15,
            max_ratio=0.80,
        ),
        sfm=cfg.sfm.replace(
            camera_model="SIMPLE_PINHOLE",
            shared_camera=True,
            default_focal_factor=0.90,  # standard wide DSLR prior (~35mm eq) when EXIF stripped
            local_ba=cfg.sfm.local_ba.replace(backend=ba_backend),
            global_ba=cfg.sfm.global_ba.replace(backend=ba_backend),
        ),
        run_dense=run_dense,
        mvs=cfg.mvs.replace(
            max_image_size=dense_max_size,
            multiscale=True,
            num_src_images=5,
            window_radius=2,
            window_step=2,
            num_iterations=4,
            geom_consistency=True,
            geom_consistency_iters=1,
        ),
        fusion=cfg.fusion.replace(
            min_num_consistent=3,
            max_depth_error=0.025,
            max_reproj_error=2.0,
            max_ncc_cost=0.50,
        ),
    )

    gcfg = GlobalSfMConfig()
    gcfg = gcfg.replace(
        max_positioning_tracks=int(max_positioning_tracks) if int(max_positioning_tracks) > 0 else (2**31 - 1),
        ba_round1=gcfg.ba_round1.replace(
            backend=ba_backend,
            max_iterations=20,
            refine_focal_length=True,
            refine_extra_params=False,
            pcg_max_iters=120,
        ),
        ba_round2=gcfg.ba_round2.replace(
            backend=ba_backend,
            max_iterations=35,
            refine_focal_length=True,
            refine_extra_params=False,
            pcg_max_iters=150,
        ),
    )
    return cfg, gcfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pallax on Mip-NeRF 360")
    parser.add_argument("--data_root", type=str, default="data/mipnerf360")
    parser.add_argument("--out_root", type=str, default="outputs/mipnerf360_bench")
    parser.add_argument("--scenes", nargs="+", default=["stump", "garden", "bonsai"])
    parser.add_argument("--image_subdir", type=str, default="images_4")
    parser.add_argument("--mapper", type=str, default="global", choices=["global", "incremental"])
    parser.add_argument("--matcher", type=str, default="vocab_tree", choices=["vocab_tree", "sequential", "exhaustive"])
    parser.add_argument("--num_neighbors", type=int, default=25)
    parser.add_argument("--dense_scenes", nargs="*", default=["stump"])
    parser.add_argument("--dense_max_size", type=int, default=400)
    parser.add_argument("--max_positioning_tracks", type=int, default=2**31 - 1)
    parser.add_argument("--ba_backend", type=str, default="ceres", choices=["ceres", "caspar"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    scale_div = 4.0 if args.image_subdir == "images_4" else (2.0 if args.image_subdir == "images_2" else 1.0)

    print(
        f"[Mip-NeRF 360 Bench] JAX={jax.__version__} | Device={jax.devices()[0]} | "
        f"Mosaic={has_mosaic_gpu()} | Grain={has_grain()} | OpenCV={has_opencv()}",
        flush=True,
    )

    summary: Dict[str, object] = {
        "jax_version": jax.__version__,
        "device": str(jax.devices()[0]),
        "mosaic_gpu": has_mosaic_gpu(),
        "grain": has_grain(),
        "opencv": has_opencv(),
        "scenes": {},
    }

    for sc in args.scenes:
        sc_dir = data_root / sc
        img_dir = sc_dir / args.image_subdir
        gt_sparse = sc_dir / "sparse" / "0"
        ws_dir = out_root / f"{sc}_{args.mapper}"
        if ws_dir.exists():
            shutil.rmtree(ws_dir)

        run_dense = sc in (args.dense_scenes or [])
        cfg, gcfg = make_mipnerf360_config(
            matcher=args.matcher,
            num_neighbors=args.num_neighbors,
            run_dense=run_dense,
            dense_max_size=args.dense_max_size,
            max_positioning_tracks=args.max_positioning_tracks,
            ba_backend=args.ba_backend,
        )

        print(f"\n==================== Mip-NeRF 360: {sc} ({args.mapper}, dense={run_dense}) ====================", flush=True)
        t0 = time.perf_counter()
        res = run_colmap_pipeline(
            img_dir,
            ws_dir,
            config=cfg,
            mapper_type=args.mapper,
            mesher="poisson" if run_dense else "none",
            save_database=False,
            verbose=True,
            global_config=gcfg,
        )
        wall = time.perf_counter() - t0
        audit = audit_against_mipnerf360_gt(res.reconstruction, gt_sparse, img_scale_div=scale_div)
        print(f"[{sc} GT Audit] {json.dumps(audit, indent=2)}", flush=True)

        summary["scenes"][sc] = {
            "mapper": args.mapper,
            "matcher": args.matcher,
            "run_dense": run_dense,
            "wall_sec": round(wall, 3),
            "report": res.report,
            "gt_pose_audit": audit,
        }

    out_json = out_root / "mipnerf360_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ MIP-NERF 360 BENCHMARK SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Large-scale head-to-head benchmark: Pallax vs Official COLMAP 4.2.1 & GLOMAP.

Evaluates large real-world 360-degree scenes (185-311 images, outdoor & indoor) from
Mip-NeRF 360 on the exact same GPU with strict subprocess isolation:
  - Official COLMAP 4.2.1 CUDA (pycolmap-cuda12):
      SIFT CUDA -> VocabTree Matching (FAISS 256K, top-50) ->
        (a) Official COLMAP Incremental SfM (`incremental_mapping`)
        (b) Official GLOMAP Global SfM (`global_mapping`)
  - Pallax End-to-End (pure JAX-CUDA + Mosaic GPU):
      GPU SIFT -> GPU 2-Level VocabTree Matching (top-50) + Batched Verification ->
        (a) Pallax Global SfM (`ceres` BA)
        (b) Pallax Global SfM (`caspar` GPU PCG BA)
        (c) Pallax Incremental SfM (`mapper`)
  - Pallax Shared-Database Pure Mapper (identical Official COLMAP `database.db`):
        (a) Pallax Global SfM (`ceres` BA)
        (b) Pallax Global SfM (`caspar` GPU PCG BA)
        (c) Pallax Incremental SfM (`mapper`)

Every reconstruction is audited via Umeyama Sim(3) directly against the official
full-resolution Mip-NeRF 360 COLMAP ``sparse/0`` ground truth.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from benchmarks.benchmark_accuracy_multi_dataset import (
    _count_images,
    find_largest_binary_model,
    read_colmap_model_bin,
)


def _umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / max(src.shape[0], 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(sc * sc, axis=-1)))
    scale = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def eval_against_mipnerf_gt(
    est_poses: Dict[str, dict],
    gt_poses: Dict[str, dict],
) -> Optional[dict]:
    """Scale-invariant Umeyama Sim(3) pose & focal audit against Mip-NeRF 360 GT."""
    common = sorted(set(est_poses.keys()) & set(gt_poses.keys()))
    if len(common) < 3:
        return None
    c_est = np.stack([est_poses[n]["C"] for n in common], axis=0)
    c_gt = np.stack([gt_poses[n]["C"] for n in common], axis=0)
    s, R_al, t_al = _umeyama_sim3(c_est, c_gt)
    c_aligned = (s * (R_al @ c_est.T)).T + t_al
    pos_errs = np.linalg.norm(c_aligned - c_gt, axis=-1)

    rot_errs = []
    focal_rel_errs = []
    for n in common:
        R_est_al = est_poses[n]["R"] @ R_al.T
        R_rel = R_est_al @ gt_poses[n]["R"].T
        cos_a = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
        rot_errs.append(math.degrees(math.acos(cos_a)))
        fn_gt = gt_poses[n]["f_norm"]
        fn_est = est_poses[n]["f_norm"]
        if fn_gt > 1e-8 and fn_est > 1e-8:
            focal_rel_errs.append(abs(fn_est - fn_gt) / fn_gt * 100.0)

    rot_arr = np.array(rot_errs, dtype=np.float64)
    gt_center = np.median(c_gt, axis=0)
    gt_radius = float(np.median(np.linalg.norm(c_gt - gt_center, axis=-1)))
    if gt_radius < 1e-9:
        gt_radius = max(float(np.mean(np.linalg.norm(c_gt - gt_center, axis=-1))), 1e-9)

    ate_rmse = float(np.sqrt(np.mean(pos_errs ** 2)))
    ate_med = float(np.median(pos_errs))
    ate_p95 = float(np.percentile(pos_errs, 95))
    ate_max = float(np.max(pos_errs))

    return {
        "num_common": len(common),
        "num_gt": len(gt_poses),
        "reg_rate_pct": round(100.0 * len(common) / max(len(gt_poses), 1), 2),
        "ate_rmse_pct_radius": round(ate_rmse / gt_radius * 100.0, 4),
        "ate_median_pct_radius": round(ate_med / gt_radius * 100.0, 4),
        "ate_p95_pct_radius": round(ate_p95 / gt_radius * 100.0, 4),
        "ate_max_pct_radius": round(ate_max / gt_radius * 100.0, 4),
        "rot_median_deg": round(float(np.median(rot_arr)), 4),
        "rot_mean_deg": round(float(np.mean(rot_arr)), 4),
        "rot_p95_deg": round(float(np.percentile(rot_arr, 95)), 4),
        "rot_max_deg": round(float(np.max(rot_arr)), 4),
        "pct_rot_lt_0_1deg": round(float(np.mean(rot_arr < 0.1) * 100.0), 1),
        "pct_rot_lt_0_5deg": round(float(np.mean(rot_arr < 0.5) * 100.0), 1),
        "pct_rot_lt_1_0deg": round(float(np.mean(rot_arr < 1.0) * 100.0), 1),
        "focal_rel_err_pct": round(float(np.median(focal_rel_errs)), 3) if focal_rel_errs else None,
    }


def _count_db_pairs(db_path: Path) -> Tuple[int, int, float]:
    import sqlite3

    with sqlite3.connect(str(db_path)) as conn:
        n_imgs = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        kpt_rows = conn.execute("SELECT rows FROM keypoints").fetchall()
        mean_kpts = float(np.mean([r[0] for r in kpt_rows])) if kpt_rows else 0.0
        n_matches = conn.execute("SELECT COUNT(*) FROM matches WHERE rows > 0").fetchone()[0]
        n_tvg = conn.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
    return int(n_matches), int(n_tvg), round(mean_kpts, 1) if n_imgs > 0 else 0.0


def _worker_colmap(
    scene: str,
    img_dir: Path,
    ws_dir: Path,
    vocab_tree_path: Path,
    num_neighbors: int,
    max_image_size: int,
    max_num_features: int,
    run_inc: bool,
    out_json: Path,
) -> None:
    import pycolmap

    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "database.db"
    sparse_inc_dir = ws_dir / "sparse_inc"
    sparse_glob_dir = ws_dir / "sparse_glob"
    sparse_inc_dir.mkdir(parents=True, exist_ok=True)
    sparse_glob_dir.mkdir(parents=True, exist_ok=True)

    timings: Dict[str, float] = {}
    meta: dict = {
        "scene": scene,
        "pycolmap_version": pycolmap.__version__,
        "pycolmap_has_cuda": bool(getattr(pycolmap, "has_cuda", False)),
        "db_path": str(db_path),
    }

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "PINHOLE"
    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.max_image_size = max_image_size
    ext_opts.sift.num_octaves = 4
    ext_opts.sift.max_num_features = max_num_features

    # 1. Feature Extraction (CUDA)
    t0 = time.perf_counter()
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=pycolmap.Device.cuda,
    )
    timings["feature_extraction"] = round(time.perf_counter() - t0, 3)

    # 2. Vocab-Tree Matching + Two-View Geometric Verification (CUDA)
    match_opts = pycolmap.FeatureMatchingOptions()
    pair_opts = pycolmap.VocabTreePairingOptions()
    pair_opts.vocab_tree_path = vocab_tree_path
    pair_opts.num_images = int(num_neighbors)
    ver_opts = pycolmap.TwoViewGeometryOptions()
    ver_opts.compute_relative_pose = False
    t0 = time.perf_counter()
    pycolmap.match_vocabtree(
        database_path=str(db_path),
        matching_options=match_opts,
        pairing_options=pair_opts,
        verification_options=ver_opts,
        device=pycolmap.Device.cuda,
    )
    timings["matching_and_verification"] = round(time.perf_counter() - t0, 3)

    n_matched, n_tvg, mean_kpts = _count_db_pairs(db_path)
    meta["mean_keypoints_per_image"] = mean_kpts
    meta["num_matched_pairs"] = n_matched
    meta["num_verified_pairs"] = n_tvg
    print(
        f"[pycolmap {scene}] SIFT={timings['feature_extraction']:.2f}s ({mean_kpts:.0f} kpts/img) | "
        f"VocabTree Match+Verify={timings['matching_and_verification']:.2f}s ({n_tvg}/{n_matched} pairs)",
        flush=True,
    )

    # 3A. Official GLOMAP (pycolmap.global_mapping)
    t0 = time.perf_counter()
    try:
        glob_maps = pycolmap.global_mapping(
            database_path=str(db_path),
            image_path=str(img_dir),
            output_path=str(sparse_glob_dir),
        )
        timings["global_sfm"] = round(time.perf_counter() - t0, 3)
        if glob_maps:
            best_g = max(
                glob_maps.keys(),
                key=lambda k: (int(glob_maps[k].num_reg_images()), int(glob_maps[k].num_points3D())),
            )
            meta["glob_best_dir"] = str(sparse_glob_dir / str(best_g))
            meta["num_glob_models"] = len(glob_maps)
            print(
                f"[pycolmap {scene}] GLOMAP global_mapping: {timings['global_sfm']:.2f}s | "
                f"reg={glob_maps[best_g].num_reg_images()} pts={glob_maps[best_g].num_points3D():,}",
                flush=True,
            )
        else:
            meta["global_error"] = "no global models produced"
    except Exception as exc:
        timings["global_sfm"] = round(time.perf_counter() - t0, 3)
        meta["global_error"] = repr(exc)

    # 3B. Official COLMAP Incremental SfM (pycolmap.incremental_mapping)
    if run_inc:
        t0 = time.perf_counter()
        try:
            inc_maps = pycolmap.incremental_mapping(
                database_path=str(db_path),
                image_path=str(img_dir),
                output_path=str(sparse_inc_dir),
            )
            timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
            if inc_maps:
                best_i = max(
                    inc_maps.keys(),
                    key=lambda k: (int(inc_maps[k].num_reg_images()), int(inc_maps[k].num_points3D())),
                )
                meta["inc_best_dir"] = str(sparse_inc_dir / str(best_i))
                meta["num_inc_models"] = len(inc_maps)
                print(
                    f"[pycolmap {scene}] COLMAP incremental_mapping: {timings['incremental_sfm']:.2f}s | "
                    f"reg={inc_maps[best_i].num_reg_images()} pts={inc_maps[best_i].num_points3D():,}",
                    flush=True,
                )
            else:
                meta["inc_error"] = "no incremental models produced"
        except Exception as exc:
            timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
            meta["inc_error"] = repr(exc)

    meta["timings_sec"] = timings
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _run_jax_mappers_on_db(
    db_path: Path,
    ws_dir: Path,
    label_prefix: str,
    run_caspar: bool,
    run_inc: bool,
) -> dict:
    from pallax.config import SfMConfig
    from pallax.io.database import ColmapDatabase
    from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper
    from pallax.io.colmap import write_reconstruction
    from pallax.kernels.runtime import configure_jax_runtime
    from pallax.solvers.sfm import ImageMeta, reconstruct_multiple_models

    configure_jax_runtime(enable_x64=True)

    with ColmapDatabase(db_path) as db:
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features()
        tvgs = db.read_all_two_view_geometries()
    metas = {
        iid: ImageMeta(image_id=iid, name=name, camera_id=cid, rgb=None)
        for iid, (name, cid) in imgs.items()
    }

    out: dict = {"timings_sec": {}}

    # 1. Global SfM (Ceres BA)
    t0 = time.perf_counter()
    try:
        gcfg = GlobalSfMConfig()
        gcfg = gcfg.replace(
            ba_round1=gcfg.ba_round1.replace(backend="ceres"),
            ba_round2=gcfg.ba_round2.replace(backend="ceres"),
        )
        gmapper = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg)
        g_recs = gmapper.reconstruct_all(verbose=True)
        out["timings_sec"]["global_ceres"] = round(time.perf_counter() - t0, 3)
        if g_recs:
            best = max(g_recs, key=lambda r: (len(r.images), len(r.points3D)))
            mdir = ws_dir / f"sparse_{label_prefix}_glob_ceres" / "0"
            write_reconstruction(best, mdir, binary=True, text=False)
            out["glob_ceres_dir"] = str(mdir)
    except Exception as exc:
        out["timings_sec"]["global_ceres"] = round(time.perf_counter() - t0, 3)
        out["glob_ceres_error"] = repr(exc)

    # 2. Global SfM (CASPAR GPU PCG BA)
    if run_caspar:
        t0 = time.perf_counter()
        try:
            gcfg_c = GlobalSfMConfig()
            gcfg_c = gcfg_c.replace(
                ba_round1=gcfg_c.ba_round1.replace(backend="caspar"),
                ba_round2=gcfg_c.ba_round2.replace(backend="caspar"),
            )
            gmapper_c = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg_c)
            gc_recs = gmapper_c.reconstruct_all(verbose=True)
            out["timings_sec"]["global_caspar"] = round(time.perf_counter() - t0, 3)
            if gc_recs:
                best = max(gc_recs, key=lambda r: (len(r.images), len(r.points3D)))
                mdir = ws_dir / f"sparse_{label_prefix}_glob_caspar" / "0"
                write_reconstruction(best, mdir, binary=True, text=False)
                out["glob_caspar_dir"] = str(mdir)
        except Exception as exc:
            out["timings_sec"]["global_caspar"] = round(time.perf_counter() - t0, 3)
            out["glob_caspar_error"] = repr(exc)

    # 3. Incremental SfM
    if run_inc:
        t0 = time.perf_counter()
        try:
            scfg = SfMConfig(camera_model="PINHOLE", shared_camera=True)
            i_recs = reconstruct_multiple_models(cams, metas, feats, tvgs, config=scfg, verbose=True)
            out["timings_sec"]["incremental_sfm"] = round(time.perf_counter() - t0, 3)
            if i_recs:
                best = max(i_recs, key=lambda r: (len(r.images), len(r.points3D)))
                mdir = ws_dir / f"sparse_{label_prefix}_inc" / "0"
                write_reconstruction(best, mdir, binary=True, text=False)
                out["inc_dir"] = str(mdir)
        except Exception as exc:
            out["timings_sec"]["incremental_sfm"] = round(time.perf_counter() - t0, 3)
            out["inc_error"] = repr(exc)

    return out


def _worker_jax_e2e(
    scene: str,
    img_dir: Path,
    ws_dir: Path,
    num_neighbors: int,
    max_image_size: int,
    max_num_features: int,
    run_caspar: bool,
    run_inc: bool,
    out_json: Path,
) -> None:
    import jax
    from pallax.config import PipelineConfig
    from pallax.io.database import ColmapDatabase
    from pallax.solvers.global_sfm import GlobalSfMConfig, GlobalSfMMapper
    from pallax.io.colmap import write_reconstruction
    from pallax.kernels.mosaic import has_mosaic_gpu
    from pallax.pipeline import run_colmap_pipeline
    from pallax.solvers.sfm import ImageMeta, reconstruct_multiple_models

    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    cfg = PipelineConfig()
    cfg = cfg.replace(
        sift=cfg.sift.replace(
            num_octaves=4,
            max_image_size=max_image_size,
            max_num_features=max_num_features,
        ),
        match=cfg.match.replace(
            mode="vocab_tree",
            vocab_tree_num_words=256,
            vocab_tree_branching=16,
            vocab_tree_num_levels=2,
            vocab_tree_num_neighbors=int(num_neighbors),
            max_ratio=0.80,
        ),
        sfm=cfg.sfm.replace(camera_model="PINHOLE", shared_camera=True),
        run_dense=False,
        export_binary=True,
        export_text=False,
    )

    gcfg = GlobalSfMConfig()
    gcfg = gcfg.replace(
        ba_round1=gcfg.ba_round1.replace(backend="ceres"),
        ba_round2=gcfg.ba_round2.replace(backend="ceres"),
    )

    t_wall = time.perf_counter()
    res = run_colmap_pipeline(
        img_dir,
        ws_dir,
        config=cfg,
        mapper_type="global",
        mesher="none",
        save_database=True,
        verbose=True,
        global_config=gcfg,
    )
    wall_glob = time.perf_counter() - t_wall

    timings = {k: round(float(v), 3) for k, v in res.report.get("timings_sec", {}).items()}
    if "sparse_sfm" in timings and "global_sfm" not in timings:
        timings["global_sfm"] = timings["sparse_sfm"]
    meta: dict = {
        "scene": scene,
        "jax_version": jax.__version__,
        "mosaic_gpu": has_mosaic_gpu(),
        "glob_ceres_wall_sec": round(wall_glob, 3),
        "timings_sec": timings,
        "mean_keypoints_per_image": res.report.get("mean_keypoints_per_image"),
        "num_matched_pairs": res.report.get("num_matched_pairs"),
        "num_verified_pairs": res.report.get("num_verified_pairs"),
    }
    best_glob = max(res.all_reconstructions, key=lambda r: (len(r.images), len(r.points3D)))
    mdir_gc = ws_dir / "sparse_e2e_glob_ceres" / "0"
    write_reconstruction(best_glob, mdir_gc, binary=True, text=False)
    meta["glob_ceres_dir"] = str(mdir_gc)

    db_path = ws_dir / "database.db"
    if run_caspar or run_inc:
        with ColmapDatabase(db_path) as db:
            cams = db.read_cameras()
            imgs = db.read_images()
            feats = db.read_all_features()
            tvgs = db.read_all_two_view_geometries()
        metas = {
            iid: ImageMeta(image_id=iid, name=name, camera_id=cid, rgb=None)
            for iid, (name, cid) in imgs.items()
        }
        if run_caspar:
            t0 = time.perf_counter()
            try:
                gcfg_c = GlobalSfMConfig()
                gcfg_c = gcfg_c.replace(
                    ba_round1=gcfg_c.ba_round1.replace(backend="caspar"),
                    ba_round2=gcfg_c.ba_round2.replace(backend="caspar"),
                )
                gc_recs = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg_c).reconstruct_all(verbose=True)
                timings["global_caspar"] = round(time.perf_counter() - t0, 3)
                if gc_recs:
                    best = max(gc_recs, key=lambda r: (len(r.images), len(r.points3D)))
                    mdir = ws_dir / "sparse_e2e_glob_caspar" / "0"
                    write_reconstruction(best, mdir, binary=True, text=False)
                    meta["glob_caspar_dir"] = str(mdir)
            except Exception as exc:
                timings["global_caspar"] = round(time.perf_counter() - t0, 3)
                meta["glob_caspar_error"] = repr(exc)

        if run_inc:
            t0 = time.perf_counter()
            try:
                i_recs = reconstruct_multiple_models(cams, metas, feats, tvgs, config=cfg.sfm, verbose=True)
                timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
                if i_recs:
                    best = max(i_recs, key=lambda r: (len(r.images), len(r.points3D)))
                    mdir = ws_dir / "sparse_e2e_inc" / "0"
                    write_reconstruction(best, mdir, binary=True, text=False)
                    meta["inc_dir"] = str(mdir)
            except Exception as exc:
                timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
                meta["inc_error"] = repr(exc)

    meta["timings_sec"] = timings
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _worker_jax_shared_db(
    scene: str,
    colmap_db: Path,
    ws_dir: Path,
    run_caspar: bool,
    run_inc: bool,
    out_json: Path,
) -> None:
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    res = _run_jax_mappers_on_db(colmap_db, ws_dir, "shared", run_caspar=run_caspar, run_inc=run_inc)
    res["scene"] = scene
    res["source_db"] = str(colmap_db)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def _eval_scene(
    scene: str,
    img_dir: Path,
    gt_dir: Path,
    col_meta: dict,
    jax_meta: dict,
    shared_meta: dict,
) -> dict:
    n_in = _count_images(img_dir)
    gt_poses, gt_stats = read_colmap_model_bin(gt_dir)
    result: dict = {
        "scene": scene,
        "num_input_images": n_in,
        "gt_stats": gt_stats,
        "colmap_meta": col_meta,
        "jax_e2e_meta": jax_meta,
        "jax_shared_meta": shared_meta,
        "models": {},
    }
    model_dirs = {
        "colmap_inc": col_meta.get("inc_best_dir"),
        "colmap_glob": col_meta.get("glob_best_dir"),
        "jax_e2e_glob_ceres": jax_meta.get("glob_ceres_dir"),
        "jax_e2e_glob_caspar": jax_meta.get("glob_caspar_dir"),
        "jax_e2e_inc": jax_meta.get("inc_dir"),
        "jax_shared_glob_ceres": shared_meta.get("glob_ceres_dir"),
        "jax_shared_glob_caspar": shared_meta.get("glob_caspar_dir"),
        "jax_shared_inc": shared_meta.get("inc_dir"),
    }
    for label, d_str in model_dirs.items():
        if not d_str:
            continue
        mdir = Path(d_str)
        if not (mdir.is_dir() and (mdir / "images.bin").is_file()):
            mdir = find_largest_binary_model(mdir.parent) or mdir
        if mdir.is_dir() and (mdir / "images.bin").is_file():
            poses, stats = read_colmap_model_bin(mdir)
            gt_eval = eval_against_mipnerf_gt(poses, gt_poses)
            result["models"][label] = {"sparse": stats, "vs_gt": gt_eval}
    return result


def _print_digest(ev: dict) -> None:
    sc = ev["scene"]
    n_in = ev["num_input_images"]
    ct = ev["colmap_meta"].get("timings_sec", {})
    jt = ev["jax_e2e_meta"].get("timings_sec", {})
    st = ev["jax_shared_meta"].get("timings_sec", {})
    print(f"\n================ [{sc}] ({n_in} images) ================", flush=True)
    print(
        f"  Frontend  | COLMAP: SIFT={ct.get('feature_extraction', '-')}s, "
        f"Match+Verify={ct.get('matching_and_verification', '-')}s "
        f"({ev['colmap_meta'].get('num_verified_pairs', '-')}/{ev['colmap_meta'].get('num_matched_pairs', '-')})"
        f" | JAX: SIFT={jt.get('feature_extraction', '-')}s, "
        f"Match={jt.get('feature_matching', '-')}s + Verify={jt.get('geometric_verification', '-')}s "
        f"({ev['jax_e2e_meta'].get('num_verified_pairs', '-')}/{ev['jax_e2e_meta'].get('num_matched_pairs', '-')})",
        flush=True,
    )
    time_map = {
        "colmap_inc": ct.get("incremental_sfm"),
        "colmap_glob": ct.get("global_sfm"),
        "jax_e2e_glob_ceres": jt.get("global_sfm"),
        "jax_e2e_glob_caspar": jt.get("global_caspar"),
        "jax_e2e_inc": jt.get("incremental_sfm"),
        "jax_shared_glob_ceres": st.get("global_ceres"),
        "jax_shared_glob_caspar": st.get("global_caspar"),
        "jax_shared_inc": st.get("incremental_sfm"),
    }
    for label in (
        "colmap_inc",
        "colmap_glob",
        "jax_e2e_glob_ceres",
        "jax_e2e_glob_caspar",
        "jax_e2e_inc",
        "jax_shared_glob_ceres",
        "jax_shared_glob_caspar",
        "jax_shared_inc",
    ):
        m = ev["models"].get(label)
        t_sec = time_map.get(label)
        t_s = f"{t_sec:6.2f}s" if isinstance(t_sec, (int, float)) else "    N/A"
        if not m:
            print(f"  {label:23s} | time={t_s} | FAILED/SKIPPED", flush=True)
            continue
        sp = m["sparse"]
        gt = m["vs_gt"] or {}
        print(
            f"  {label:23s} | time={t_s} | reg={sp['num_registered_images']:3d}/{n_in} | "
            f"pts={sp['num_points3D']:7,d} | trk={sp['mean_track_length']:4.2f} | "
            f"reproj={sp['obs_mean_reproj_px']:.3f}px | "
            f"ATE={gt.get('ate_rmse_pct_radius', '-')}%R (med {gt.get('ate_median_pct_radius', '-')}%R) | "
            f"rot={gt.get('rot_median_deg', '-')}deg (p95 {gt.get('rot_p95_deg', '-')}d, max {gt.get('rot_max_deg', '-')}d) | "
            f"df={gt.get('focal_rel_err_pct', '-')}%",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["colmap", "jax_e2e", "jax_shared_db"], default=None)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--img-dir", type=Path, default=None)
    parser.add_argument("--ws-dir", type=Path, default=Path("outputs/large_bench_out"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/large_bench/mipnerf360"))
    parser.add_argument(
        "--vocab-tree",
        type=Path,
        default=Path("data/large_bench/vocab_tree_faiss_flickr100K_words256K.bin"),
    )
    parser.add_argument("--colmap-db", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--scenes", nargs="+", default=["garden", "bicycle", "bonsai", "room"])
    parser.add_argument("--num-neighbors", type=int, default=50)
    parser.add_argument("--max-image-size", type=int, default=1600)
    parser.add_argument("--max-num-features", type=int, default=4096)
    parser.add_argument("--skip-inc", action="store_true")
    parser.add_argument("--skip-shared-inc", action="store_true")
    parser.add_argument("--skip-caspar", action="store_true")
    parser.add_argument("--skip-shared", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    if args.worker == "colmap":
        _worker_colmap(
            args.scene,
            args.img_dir,
            args.ws_dir,
            args.vocab_tree,
            args.num_neighbors,
            args.max_image_size,
            args.max_num_features,
            not args.skip_inc,
            args.out_json,
        )
        return
    if args.worker == "jax_e2e":
        _worker_jax_e2e(
            args.scene,
            args.img_dir,
            args.ws_dir,
            args.num_neighbors,
            args.max_image_size,
            args.max_num_features,
            not args.skip_caspar,
            not args.skip_inc,
            args.out_json,
        )
        return
    if args.worker == "jax_shared_db":
        _worker_jax_shared_db(
            args.scene,
            args.colmap_db,
            args.ws_dir,
            not args.skip_caspar,
            not args.skip_inc,
            args.out_json,
        )
        return

    ws_root = args.ws_dir
    ws_root.mkdir(parents=True, exist_ok=True)
    summary_path = ws_root / "large_scenes_summary.json"
    summary: dict = {"scenes": {}}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {"scenes": {}}

    cache_dir = Path(os.environ.get("PALLAX_XLA_CACHE_DIR", str(Path.home() / ".cache" / "pallax_xla")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    repo_root = str(Path(__file__).resolve().parent.parent)

    jax_env = os.environ.copy()
    jax_env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    jax_env["XLA_CLIENT_MEM_FRACTION"] = "0.85"
    jax_env["PYTHONUNBUFFERED"] = "1"
    jax_env["PYTHONPATH"] = repo_root
    jax_env["PALLAX_XLA_CACHE_DIR"] = str(cache_dir)
    jax_env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)
    jax_env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    jax_env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"

    col_env = os.environ.copy()
    col_env["PYTHONUNBUFFERED"] = "1"
    col_env["PYTHONPATH"] = repo_root

    for scene in args.scenes:
        sc_ws = ws_root / scene
        eval_json = sc_ws / "eval.json"
        if args.skip_existing and eval_json.is_file():
            ev = json.loads(eval_json.read_text(encoding="utf-8"))
            summary.setdefault("scenes", {})[scene] = ev
            _print_digest(ev)
            continue

        img_dir = args.data_dir / scene / "images_4"
        gt_dir = args.data_dir / scene / "sparse" / "0"
        if not img_dir.is_dir():
            print(f"[SKIP] Missing {img_dir}", flush=True)
            continue

        sc_ws.mkdir(parents=True, exist_ok=True)
        col_ws = sc_ws / "colmap"
        jax_ws = sc_ws / "jax_e2e"
        sh_ws = sc_ws / "jax_shared"
        col_meta_p = sc_ws / "colmap_meta.json"
        jax_meta_p = sc_ws / "jax_e2e_meta.json"
        sh_meta_p = sc_ws / "jax_shared_meta.json"

        print("\n==================================================================", flush=True)
        print(f" LARGE SCENE: {scene} ({_count_images(img_dir)} images, top-{args.num_neighbors} vocab_tree)", flush=True)
        print("==================================================================", flush=True)

        # 1. Official COLMAP 4.2.1 + GLOMAP
        if args.reuse_existing and col_meta_p.is_file() and (col_ws / "database.db").is_file():
            print(f"[reuse-existing] Reusing {col_meta_p}", flush=True)
        else:
            cmd_col = [
                sys.executable, __file__,
                "--worker", "colmap",
                "--scene", scene,
                "--img-dir", str(img_dir),
                "--ws-dir", str(col_ws),
                "--vocab-tree", str(args.vocab_tree),
                "--num-neighbors", str(args.num_neighbors),
                "--max-image-size", str(args.max_image_size),
                "--max-num-features", str(args.max_num_features),
                "--out-json", str(col_meta_p),
            ]
            if args.skip_inc:
                cmd_col.append("--skip-inc")
            subprocess.run(cmd_col, env=col_env, check=False)
        col_meta = json.loads(col_meta_p.read_text()) if col_meta_p.is_file() else {"status": "failed"}

        # 2. Pallax End-to-End
        if args.reuse_existing and jax_meta_p.is_file():
            print(f"[reuse-existing] Reusing {jax_meta_p}", flush=True)
        else:
            cmd_jax = [
                sys.executable, __file__,
                "--worker", "jax_e2e",
                "--scene", scene,
                "--img-dir", str(img_dir),
                "--ws-dir", str(jax_ws),
                "--num-neighbors", str(args.num_neighbors),
                "--max-image-size", str(args.max_image_size),
                "--max-num-features", str(args.max_num_features),
                "--out-json", str(jax_meta_p),
            ]
            if args.skip_inc:
                cmd_jax.append("--skip-inc")
            if args.skip_caspar:
                cmd_jax.append("--skip-caspar")
            subprocess.run(cmd_jax, env=jax_env, check=False)
        jax_meta = json.loads(jax_meta_p.read_text()) if jax_meta_p.is_file() else {"status": "failed"}

        # 3. Pallax Shared-DB Pure Mapper (on Official COLMAP database.db)
        col_db = col_ws / "database.db"
        if args.reuse_existing and sh_meta_p.is_file():
            print(f"[reuse-existing] Reusing {sh_meta_p}", flush=True)
            shared_meta = json.loads(sh_meta_p.read_text())
        elif not args.skip_shared and col_db.is_file():
            cmd_sh = [
                sys.executable, __file__,
                "--worker", "jax_shared_db",
                "--scene", scene,
                "--colmap-db", str(col_db),
                "--ws-dir", str(sh_ws),
                "--out-json", str(sh_meta_p),
            ]
            if args.skip_inc or args.skip_shared_inc:
                cmd_sh.append("--skip-inc")
            if args.skip_caspar:
                cmd_sh.append("--skip-caspar")
            subprocess.run(cmd_sh, env=jax_env, check=False)
            shared_meta = json.loads(sh_meta_p.read_text()) if sh_meta_p.is_file() else {"status": "failed"}
        else:
            shared_meta = {"status": "skipped"}

        ev = _eval_scene(scene, img_dir, gt_dir, col_meta, jax_meta, shared_meta)
        eval_json.write_text(json.dumps(ev, indent=2), encoding="utf-8")
        summary.setdefault("scenes", {})[scene] = ev
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_digest(ev)

        # Clean bulky database.db files after evaluation
        for dbp in (col_db, jax_ws / "database.db"):
            dbp.unlink(missing_ok=True)

    print(f"\n[DONE] Large-scene summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()

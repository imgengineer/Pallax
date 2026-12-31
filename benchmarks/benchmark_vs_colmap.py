"""Head-to-head benchmark: Pallax (JAX-CUDA) vs Official COLMAP 4.2.1 (pycolmap-cuda12).

Runs on the Sceaux Castle dataset (11 real 2832x2128 DSLR photos) on the exact same GPU:
  1. Pallax Incremental + Dense MVS (Cold: fresh empty XLA cache, subprocess)
  2. Pallax Incremental + Dense MVS (Warm disk cache: fresh subprocess loading XLA cache)
  3. Pallax Incremental + Dense MVS (Warm in-process: steady-state GPU execution)
  4. Pallax Global SfM + Dense MVS + Poisson & Delaunay Meshing (Warm)
  5. Official COLMAP 4.2.1 CUDA (pycolmap): Incremental + Global (GLOMAP) + CUDA PatchMatch + Fusion + Poisson
  6. Sim(3) Pose Parity Audit comparing Pallax vs Official COLMAP binary reconstructions.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCEAUX_IMAGES = [f"100_{7100 + k}.JPG" for k in range(11)]
BASE_URL = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"


def download_sceaux_castle(img_dir: Path) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in SCEAUX_IMAGES:
        dst = img_dir / name
        if dst.exists() and dst.stat().st_size > 10_000:
            continue
        print(f"Downloading {name} ...", flush=True)
        urllib.request.urlretrieve(BASE_URL + name, dst)


def _make_jax_config():
    from pallax.config import PipelineConfig

    cfg = PipelineConfig()
    return cfg.replace(
        sift=cfg.sift.replace(num_octaves=4, max_num_features=4096, max_image_size=1200),
        match=cfg.match.replace(max_ratio=0.80, mode="exhaustive"),
        sfm=cfg.sfm.replace(camera_model="SIMPLE_RADIAL", shared_camera=True),
        mvs=cfg.mvs.replace(
            max_image_size=480,
            multiscale=True,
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


def _worker_jax_run(mode: str, img_dir: Path, ws_dir: Path, out_json: Path) -> None:
    """Isolated worker entry point executed in a clean subprocess."""
    from pallax.pipeline import run_colmap_pipeline

    cfg = _make_jax_config()
    if mode == "incremental_cold":
        if ws_dir.exists():
            shutil.rmtree(ws_dir)
        res = run_colmap_pipeline(img_dir, ws_dir, config=cfg, mapper_type="incremental", mesher="poisson", verbose=True)
        out_json.write_text(json.dumps({"cold": res.report}, indent=2), encoding="utf-8")

    elif mode == "incremental_warm_and_steady":
        # 1) Fresh process loading persistent XLA disk cache
        ws_disk = ws_dir / "warm_disk"
        if ws_disk.exists():
            shutil.rmtree(ws_disk)
        res_disk = run_colmap_pipeline(img_dir, ws_disk, config=cfg, mapper_type="incremental", mesher="poisson", verbose=True)

        # 2) Same-process steady-state execution (0 compilation overhead)
        ws_steady = ws_dir / "warm_steady"
        if ws_steady.exists():
            shutil.rmtree(ws_steady)
        res_steady = run_colmap_pipeline(img_dir, ws_steady, config=cfg, mapper_type="incremental", mesher="poisson", verbose=True)

        # 3) Global SfM + both meshers (warm disk + steady-state)
        ws_global = ws_dir / "global_warm"
        if ws_global.exists():
            shutil.rmtree(ws_global)
        res_global = run_colmap_pipeline(img_dir, ws_global, config=cfg, mapper_type="global", mesher="both", verbose=True)

        ws_global_steady = ws_dir / "global_steady"
        if ws_global_steady.exists():
            shutil.rmtree(ws_global_steady)
        res_global_steady = run_colmap_pipeline(
            img_dir, ws_global_steady, config=cfg, mapper_type="global", mesher="both", verbose=True
        )

        out_json.write_text(
            json.dumps(
                {
                    "warm_disk": res_disk.report,
                    "warm_steady": res_steady.report,
                    "global_warm": res_global.report,
                    "global_steady": res_global_steady.report,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def _run_pycolmap_benchmark(img_dir: Path, ws_dir: Path, poisson_threads: int | None = None) -> dict:
    """Run Official COLMAP 4.2.1 (pycolmap-cuda12) with matching configuration."""
    import pycolmap

    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "database.db"
    sparse_inc_dir = ws_dir / "sparse_inc"
    sparse_inc_dir.mkdir(parents=True, exist_ok=True)
    sparse_glob_dir = ws_dir / "sparse_glob"
    sparse_glob_dir.mkdir(parents=True, exist_ok=True)
    dense_dir = ws_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    meta: dict[str, object] = {
        "pycolmap_version": pycolmap.__version__,
        "pycolmap_has_cuda": bool(getattr(pycolmap, "has_cuda", False)),
    }

    # 1. Feature Extraction
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "SIMPLE_RADIAL"
    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.max_image_size = 1200
    ext_opts.sift.num_octaves = 4
    ext_opts.sift.max_num_features = 4096

    t0 = time.perf_counter()
    sift_device = "cuda"
    try:
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cuda,
        )
    except Exception as exc:
        print(f"[pycolmap] SIFT CUDA unavailable ({exc}); falling back to CPU SIFT", flush=True)
        sift_device = "cpu"
        if db_path.exists():
            db_path.unlink()
        pycolmap.extract_features(
            database_path=str(db_path),
            image_path=str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader_opts,
            extraction_options=ext_opts,
            device=pycolmap.Device.cpu,
        )
    timings["feature_extraction"] = round(time.perf_counter() - t0, 3)
    meta["sift_device"] = sift_device

    # 2. Exhaustive Feature Matching + Two-View Geometric Verification
    match_opts = pycolmap.FeatureMatchingOptions()
    t0 = time.perf_counter()
    match_device = "cuda"
    try:
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.cuda,
        )
    except Exception as exc:
        print(f"[pycolmap] Match CUDA unavailable ({exc}); falling back to CPU matching", flush=True)
        match_device = "cpu"
        pycolmap.match_exhaustive(
            database_path=str(db_path),
            matching_options=match_opts,
            device=pycolmap.Device.cpu,
        )
    timings["matching_and_verification"] = round(time.perf_counter() - t0, 3)
    meta["match_device"] = match_device

    # 3A. Incremental SfM
    t0 = time.perf_counter()
    inc_maps = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(img_dir),
        output_path=str(sparse_inc_dir),
    )
    timings["incremental_sfm"] = round(time.perf_counter() - t0, 3)
    inc_rec = inc_maps[0]
    meta["incremental_summary"] = {
        "num_registered_images": int(inc_rec.num_reg_images()),
        "num_points3D": int(inc_rec.num_points3D()),
        "mean_reprojection_error_px": float(inc_rec.compute_mean_reprojection_error()),
        "mean_track_length": float(inc_rec.compute_mean_track_length()),
    }

    # 3B. Global SfM (GLOMAP) on the same database
    t0 = time.perf_counter()
    try:
        glob_maps = pycolmap.global_mapping(
            database_path=str(db_path),
            image_path=str(img_dir),
            output_path=str(sparse_glob_dir),
        )
        timings["global_sfm"] = round(time.perf_counter() - t0, 3)
        g_rec = glob_maps[0]
        meta["global_summary"] = {
            "num_registered_images": int(g_rec.num_reg_images()),
            "num_points3D": int(g_rec.num_points3D()),
            "mean_reprojection_error_px": float(g_rec.compute_mean_reprojection_error()),
        }
    except Exception as exc:
        timings["global_sfm"] = -1.0
        meta["global_error"] = str(exc)

    # 4. Image Undistortion
    undist_opts = pycolmap.UndistortCameraOptions()
    undist_opts.max_image_size = 480
    t0 = time.perf_counter()
    pycolmap.undistort_images(
        output_path=str(dense_dir),
        input_path=str(sparse_inc_dir / "0"),
        image_path=str(img_dir),
        num_patch_match_src_images=5,
        undistort_options=undist_opts,
    )
    timings["undistortion"] = round(time.perf_counter() - t0, 3)

    # 5. CUDA PatchMatch Stereo
    pm_opts = pycolmap.PatchMatchOptions()
    pm_opts.max_image_size = 480
    pm_opts.window_radius = 2
    pm_opts.window_step = 2
    pm_opts.num_iterations = 5
    pm_opts.geom_consistency = True
    t0 = time.perf_counter()
    pycolmap.patch_match_stereo(workspace_path=str(dense_dir), options=pm_opts)
    timings["patchmatch_mvs"] = round(time.perf_counter() - t0, 3)

    # 6. Stereo Fusion
    fus_opts = pycolmap.StereoFusionOptions()
    fus_opts.max_image_size = 480
    fus_opts.min_num_pixels = 3
    fus_opts.max_reproj_error = 2.0
    fus_opts.max_depth_error = 0.025
    fused_ply = dense_dir / "fused.ply"
    t0 = time.perf_counter()
    fused_rec = pycolmap.stereo_fusion(
        output_path=str(fused_ply),
        workspace_path=str(dense_dir),
        input_type="geometric",
        options=fus_opts,
        output_type="PLY",
    )
    timings["stereo_fusion"] = round(time.perf_counter() - t0, 3)
    n_fused = int(fused_rec.num_points3D()) if fused_rec is not None else 0
    if n_fused == 0 and fused_ply.exists():
        with fused_ply.open("rb") as f:
            for _ in range(30):
                line = f.readline().decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex "):
                    n_fused = int(line.split()[-1])
                    break
    meta["dense_num_points"] = n_fused

    # 7. Poisson Meshing
    # Cap OpenMP threads to <=8 by default (unless explicitly overridden) to avoid
    # severe OpenMP thread contention in COLMAP's PoissonRecon on high-core-count
    # servers (e.g., 64-core A100 hosts where num_threads=-1 regresses from ~6.9s to ~51s).
    mesh_ply = dense_dir / "meshed-poisson.ply"
    t0 = time.perf_counter()
    try:
        poisson_opts = pycolmap.PoissonMeshingOptions()
        if poisson_threads is not None:
            poisson_opts.num_threads = int(poisson_threads)
        pycolmap.poisson_meshing(input_path=str(fused_ply), output_path=str(mesh_ply), options=poisson_opts)
        timings["poisson_meshing"] = round(time.perf_counter() - t0, 3)
        meta["poisson_num_threads"] = int(poisson_opts.num_threads)
    except Exception as exc:
        timings["poisson_meshing"] = -1.0
        meta["poisson_error"] = str(exc)

    timings["total_incremental_with_dense"] = round(
        timings["feature_extraction"]
        + timings["matching_and_verification"]
        + timings["incremental_sfm"]
        + timings["undistortion"]
        + timings["patchmatch_mvs"]
        + timings["stereo_fusion"]
        + max(0.0, timings.get("poisson_meshing", 0.0)),
        3,
    )
    meta["timings_sec"] = timings
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["incremental_cold", "incremental_warm_and_steady"], default=None)
    parser.add_argument("--img-dir", type=Path, default=Path("outputs/bench_vs_colmap/images"))
    parser.add_argument("--ws-dir", type=Path, default=Path("outputs/bench_vs_colmap"))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--skip-jax", action="store_true", help="Reuse existing jax_cold.json & jax_warm.json")
    parser.add_argument(
        "--backend",
        choices=["auto", "mosaic", "cute", "xla"],
        default=None,
        help="Optional PALLAX_KERNEL_BACKEND override for Pallax worker subprocesses",
    )
    parser.add_argument(
        "--poisson-threads",
        type=int,
        default=min(os.cpu_count() or 8, 8),
        help="OpenMP threads for COLMAP PoissonMeshingOptions (default: min(cpu_count, 8); pass -1 for COLMAP raw default)",
    )
    args = parser.parse_args()

    if args.worker is not None:
        _worker_jax_run(args.worker, args.img_dir, args.ws_dir, args.out_json)
        return

    root = args.ws_dir
    img_dir = args.img_dir
    download_sceaux_castle(img_dir)

    cache_dir = Path("/tmp/pallax_bench_xla_cache")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # Isolated Pallax subprocesses exit before pycolmap starts, so use JAX's
    # fast preallocated BFC pool (official docs 201/gpu-memory.html) instead of dynamic malloc!
    env.pop("XLA_PYTHON_CLIENT_PREALLOCATE", None)
    env["XLA_CLIENT_MEM_FRACTION"] = "0.80"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env["PALLAX_XLA_CACHE_DIR"] = str(cache_dir)
    if args.backend is not None:
        env["PALLAX_KERNEL_BACKEND"] = args.backend

    cold_json = root / "jax_cold.json"
    warm_json = root / "jax_warm.json"

    if not args.skip_jax:
        print("\n================ [1/3] Pallax COLD (Empty XLA Cache) ================", flush=True)
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "incremental_cold",
                "--img-dir",
                str(img_dir),
                "--ws-dir",
                str(root / "jax_cold_ws"),
                "--out-json",
                str(cold_json),
            ],
            env=env,
            check=True,
        )

        print("\n================ [2/3] Pallax WARM (Disk Cache + Steady-State + Global) ================", flush=True)
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "incremental_warm_and_steady",
                "--img-dir",
                str(img_dir),
                "--ws-dir",
                str(root / "jax_warm_ws"),
                "--out-json",
                str(warm_json),
            ],
            env=env,
            check=True,
        )

    print("\n================ [3/3] Official COLMAP 4.2.1 CUDA (pycolmap) ================", flush=True)
    colmap_report = _run_pycolmap_benchmark(img_dir, root / "pycolmap_ws", poisson_threads=args.poisson_threads)

    # Sim(3) pose parity audit between Pallax and Official COLMAP binary models!
    from pallax.io.colmap import read_reconstruction
    from pallax.io.model_tools import compare_reconstructions

    rec_jax_inc = read_reconstruction(root / "jax_warm_ws" / "warm_steady" / "sparse" / "0", binary=True)
    rec_jax_glob = read_reconstruction(root / "jax_warm_ws" / "global_warm" / "sparse" / "0", binary=True)
    rec_colmap_inc = read_reconstruction(root / "pycolmap_ws" / "sparse_inc" / "0", binary=True)

    parity_inc = compare_reconstructions(rec_jax_inc, rec_colmap_inc)
    parity_glob = compare_reconstructions(rec_jax_glob, rec_colmap_inc)

    cold_data = json.loads(cold_json.read_text(encoding="utf-8"))
    warm_data = json.loads(warm_json.read_text(encoding="utf-8"))

    summary = {
        "dataset": "Sceaux Castle (11 x 2832x2128 DSLR)",
        "pallax_cold": cold_data["cold"],
        "pallax_warm_disk": warm_data["warm_disk"],
        "pallax_warm_steady": warm_data["warm_steady"],
        "pallax_global_warm": warm_data["global_warm"],
        "pallax_global_steady": warm_data["global_steady"],
        "official_pycolmap_cuda": colmap_report,
        "pose_parity_jax_inc_vs_colmap": parity_inc,
        "pose_parity_jax_glob_vs_colmap": parity_glob,
    }
    final_path = root / "benchmark_vs_colmap.json"
    final_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n================ HEAD-TO-HEAD BENCHMARK SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Clean JAX-first CLI subcommands backed by :mod:`pallax.api`, :mod:`pallax.pipeline`, and :mod:`pallax.io`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

from pallax.cli.config_cli import load_config
from pallax.config import BAConfig, PipelineConfig


def _load_rec_auto(path: str | Path):
    from pallax.io.colmap import read_reconstruction

    return read_reconstruction(path, binary=None)


def _require_args(args: argparse.Namespace, action: str, *names: str) -> None:
    missing = [f"--{name}" for name in names if not getattr(args, name, None)]
    if missing:
        raise ValueError(f"pallax model {action} requires: {', '.join(missing)}")


def cmd_reconstruct(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.pipeline import run_colmap_pipeline

    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=args.preset,
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    if args.dense is not None:
        cfg = cfg.replace(run_dense=bool(args.dense))
    if args.save_config:
        cfg.to_json(args.save_config)

    res = run_colmap_pipeline(
        image_dir=args.images,
        workspace_dir=args.workspace,
        config=cfg,
        mapper_type=args.mapper,
        mesher=args.mesher,
        mask_dir=args.masks or None,
        single_camera_per_folder=bool(args.single_camera_per_folder),
        aot_cache_dir=args.aot_cache or None,
        verbose=not args.quiet,
    )
    print(
        f"[pallax] Registered {len(res.reconstruction.images)} images, "
        f"{len(res.reconstruction.points3D)} 3D points -> {args.workspace}"
    )
    return 0


def cmd_stage(stage: str, args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.pipeline import run_colmap_pipeline

    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=getattr(args, "preset", None),
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    run_extraction = stage == "extract"
    run_matching = stage == "match"
    run_sparse = stage == "sfm"
    run_dense = stage == "dense"
    cfg = cfg.replace(run_dense=run_dense)

    run_colmap_pipeline(
        image_dir=args.images,
        workspace_dir=args.workspace,
        config=cfg,
        mapper_type=getattr(args, "mapper", "incremental"),
        mesher=getattr(args, "mesher", "none" if not run_dense else "poisson"),
        mask_dir=getattr(args, "masks", None) or None,
        single_camera_per_folder=bool(getattr(args, "single_camera_per_folder", False)),
        run_extraction=run_extraction,
        run_matching=run_matching,
        run_sparse=run_sparse,
        aot_cache_dir=getattr(args, "aot_cache", None) or None,
        verbose=not args.quiet,
    )
    return 0


def cmd_ba(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.api import bundle_adjust
    from pallax.io.colmap import write_reconstruction

    ba_cfg = load_config(
        BAConfig,
        config_path=args.config,
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    rec = _load_rec_auto(args.input)
    refined, res = bundle_adjust(rec, config=ba_cfg)
    write_reconstruction(refined, args.output, binary=not args.text, text=args.text)
    print(
        f"[pallax ba] iters={res.num_iterations} "
        f"rmse: {res.initial_rmse:.3f}px -> {res.final_rmse:.3f}px -> {args.output}"
    )
    return 0


def cmd_mesh(args: argparse.Namespace, extra: Sequence[str]) -> int:
    import numpy as np

    from pallax.dense.meshing import delaunay_surface_reconstruction, poisson_surface_reconstruction
    from pallax.io.colmap import read_ply as _read_ply_xyz_normals_rgb

    if extra:
        raise ValueError(f"Unrecognized arguments for mesh: {' '.join(extra)}")
    xyz, normals, rgb = _read_ply_xyz_normals_rgb(Path(args.input))
    if args.method == "poisson":
        if normals is None:
            raise ValueError("Poisson meshing requires a PLY with vertex normals (nx, ny, nz)")
        mesh = poisson_surface_reconstruction(
            xyz,
            normals,
            rgb=rgb,
            grid_resolution=int(args.resolution),
            screening_weight=float(args.screening_weight),
            trim_density_percentile=float(args.trim),
            out_ply=args.output,
        )
    else:
        cam_centers = np.zeros((0, 3), dtype=np.float64)
        if args.sparse:
            rec = _load_rec_auto(args.sparse)
            cam_centers = rec.camera_centers()
        mesh = delaunay_surface_reconstruction(xyz, cam_centers, rgb=rgb, out_ply=args.output)
    print(f"[pallax mesh] {args.method}: V={mesh.vertices.shape[0]:,}, F={mesh.faces.shape[0]:,} -> {args.output}")
    return 0


def cmd_model(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.io import model_tools as mt
    from pallax.io.colmap import write_reconstruction

    if extra:
        raise ValueError(f"Unrecognized arguments for model: {' '.join(extra)}")
    action = args.action
    if action == "analyze":
        _require_args(args, action, "input")
        stats = mt.analyze_reconstruction(_load_rec_auto(args.input))
        print(json.dumps(stats, indent=2))
        return 0
    if action == "convert":
        _require_args(args, action, "input", "output")
        mt.convert_reconstruction(args.input, args.output, out_type=args.format.upper())
        print(f"[pallax model] Converted {args.input} -> {args.output} ({args.format.upper()})")
        return 0
    if action == "compare":
        _require_args(args, action, "input", "ref")
        metrics = mt.compare_reconstructions(_load_rec_auto(args.input), _load_rec_auto(args.ref))
        print(json.dumps(metrics, indent=2))
        return 0
    if action == "merge":
        _require_args(args, action, "input", "ref", "output")
        merged = mt.merge_reconstructions(_load_rec_auto(args.input), _load_rec_auto(args.ref))
        write_reconstruction(merged, args.output, binary=True, text=False)
        print(f"[pallax model] Merged -> {args.output} ({len(merged.images)} images, {len(merged.points3D)} pts)")
        return 0
    if action == "orient":
        _require_args(args, action, "input", "output")
        aligned = mt.align_model_orientation(_load_rec_auto(args.input))
        write_reconstruction(aligned, args.output, binary=True, text=False)
        return 0
    if action == "filter":
        _require_args(args, action, "input", "output")
        filtered = mt.filter_reconstruction_points(
            _load_rec_auto(args.input),
            min_track_len=int(args.min_track_len),
            max_reproj_error=float(args.max_reproj_error),
            min_tri_angle_deg=float(args.min_tri_angle),
        )
        write_reconstruction(filtered, args.output, binary=True, text=False)
        print(f"[pallax model] Filtered -> {len(filtered.points3D)} 3D points")
        return 0
    if action == "color":
        _require_args(args, action, "input", "images", "output")
        colored = mt.extract_colors_for_reconstruction(_load_rec_auto(args.input), args.images)
        write_reconstruction(colored, args.output, binary=True, text=False)
        return 0
    if action == "synthetic":
        _require_args(args, action, "output")
        raw_seed = getattr(args, "synthetic_seed", None)
        if raw_seed is None:
            top_seed = getattr(args, "seed", None)
            seed_val = int(top_seed) if (top_seed is not None and int(top_seed) != 0) else 42
        else:
            seed_val = int(raw_seed)
        summary = mt.generate_synthetic_dataset(
            args.output,
            num_images=int(args.num_images),
            num_points3d=int(args.num_points),
            width=int(args.width),
            height=int(args.height),
            camera_model=args.camera_model,
            seed=seed_val,
        )
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in summary.items()}, indent=2))
        return 0
    raise ValueError(f"Unknown model action '{action}'")


def cmd_export_config(args: argparse.Namespace, extra: Sequence[str]) -> int:
    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=args.preset,
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    if args.output:
        out = cfg.to_json(args.output)
        print(f"[pallax] Wrote config JSON -> {out}")
    else:
        print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def cmd_export_aot(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.kernels.aot_cache import export_pallax_aot_bundle

    if extra:
        raise ValueError(f"Unrecognized arguments for export-aot: {' '.join(extra)}")
    exported = export_pallax_aot_bundle(
        args.output,
        image_shape=(int(args.height), int(args.width)),
        desc_bucket=int(args.desc_bucket),
        pair_bucket=int(args.pair_bucket),
        pts_bucket=int(args.pts_bucket),
    )
    print(json.dumps({k: str(v) for k, v in exported.items()}, indent=2))
    return 0


def cmd_serve_control(args: argparse.Namespace, extra: Sequence[str]) -> int:
    """Pure-stdlib control client for ``pallax serve --socket SOCK --ping|--shutdown``."""
    from pallax.worker import send_worker_request

    if extra:
        raise ValueError(f"Unrecognized arguments for serve control: {' '.join(extra)}")
    if not args.socket:
        raise ValueError("pallax serve --ping/--shutdown requires --socket PATH")
    op = "shutdown" if args.shutdown else "ping"
    resp = send_worker_request(args.socket, {"op": op})
    print(json.dumps(resp, indent=2))
    return 0 if resp.get("ok") else 1


def cmd_worker_dispatch(cmd: str, args: argparse.Namespace, extra: Sequence[str]) -> int:
    """Pure-stdlib thin client forwarding CLI jobs to a running ``pallax serve`` worker."""
    from pallax.worker import discover_batch_scenes, load_batch_manifest, send_worker_request

    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=getattr(args, "preset", None),
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    if getattr(args, "dense", None) is not None:
        cfg = cfg.replace(run_dense=bool(args.dense))

    if cmd == "batch":
        if args.manifest:
            jobs = load_batch_manifest(args.manifest)
        elif args.scenes_dir and args.output_dir:
            jobs = discover_batch_scenes(args.scenes_dir, args.output_dir)
        else:
            raise ValueError("pallax batch requires --manifest PATH or both --scenes-dir DIR and --output-dir DIR")
        payload: Dict[str, object] = {
            "op": "batch",
            "jobs": jobs,
            "config": cfg.to_dict(),
            "mapper": args.mapper,
            "mesher": args.mesher,
            "continue_on_error": bool(args.continue_on_error),
            "verbose": not args.quiet,
        }
        resp = send_worker_request(args.worker, payload)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(resp, indent=2), encoding="utf-8")
        if not resp.get("ok"):
            print(f"[pallax batch --worker] FAILED: {resp.get('error', 'one or more scenes failed')}")
            return 1
        results = resp.get("results") or []
        print(
            f"[pallax batch --worker] Completed {len(results)} scenes "
            f"in {float(resp.get('elapsed_sec', 0.0)):.2f}s"
        )
        return 0

    payload = {
        "op": cmd,
        "images": str(Path(args.images).resolve()),
        "workspace": str(Path(args.workspace).resolve()),
        "config": cfg.to_dict(),
        "mapper": getattr(args, "mapper", "incremental"),
        "mesher": getattr(args, "mesher", "poisson" if cfg.run_dense else "none"),
        "masks": str(Path(args.masks).resolve()) if getattr(args, "masks", None) else None,
        "single_camera_per_folder": bool(getattr(args, "single_camera_per_folder", False)),
        "aot_cache": str(Path(args.aot_cache).resolve()) if getattr(args, "aot_cache", None) else None,
        "save_config": str(Path(args.save_config).resolve()) if getattr(args, "save_config", None) else None,
        "verbose": not args.quiet,
    }
    resp = send_worker_request(args.worker, payload)
    if not resp.get("ok"):
        raise RuntimeError(f"Worker {cmd} failed: {resp.get('error', 'unknown error')}")
    if cmd == "reconstruct":
        print(
            f"[pallax --worker] Registered {resp.get('num_images', 0)} images, "
            f"{resp.get('num_points3d', 0)} 3D points "
            f"in {float(resp.get('elapsed_sec', 0.0)):.2f}s -> {args.workspace}"
        )
    return 0


def cmd_batch(args: argparse.Namespace, extra: Sequence[str]) -> int:
    import time

    from pallax.worker import PallaxWorker, discover_batch_scenes, load_batch_manifest

    if args.manifest:
        jobs = load_batch_manifest(args.manifest)
    elif args.scenes_dir and args.output_dir:
        jobs = discover_batch_scenes(args.scenes_dir, args.output_dir)
    else:
        raise ValueError("pallax batch requires --manifest PATH or both --scenes-dir DIR and --output-dir DIR")

    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=args.preset,
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    if args.dense is not None:
        cfg = cfg.replace(run_dense=bool(args.dense))

    t0 = time.perf_counter()
    worker = PallaxWorker(
        config=cfg,
        mapper_type=args.mapper,
        mesher=args.mesher,
        aot_cache_dir=args.aot_cache or None,
        verbose=not args.quiet,
    )
    results = worker.run_batch(
        jobs,
        config=cfg,
        mapper_type=args.mapper,
        mesher=args.mesher,
        continue_on_error=bool(args.continue_on_error),
        verbose=not args.quiet,
    )
    total_sec = time.perf_counter() - t0
    ok_count = sum(1 for r in results if r.ok)
    summary = {
        "ok": ok_count == len(results),
        "total_scenes": len(results),
        "succeeded": ok_count,
        "failed": len(results) - ok_count,
        "total_elapsed_sec": round(total_sec, 4),
        "worker_stats": worker.stats(),
        "results": [r.to_dict() for r in results],
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for r in results:
        status = "OK" if r.ok else f"FAIL ({r.error})"
        print(
            f"[pallax batch] {r.name}: {status} | {r.num_images} imgs, "
            f"{r.num_points3d} pts3d, {r.elapsed_sec:.2f}s -> {r.workspace_dir}"
        )
    print(
        f"[pallax batch] Summary: {ok_count}/{len(results)} succeeded in {total_sec:.2f}s "
        f"(mean {total_sec / max(len(results), 1):.2f}s/scene)"
    )
    return 0 if ok_count == len(results) else 1


def cmd_serve(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax.worker import PallaxServer, PallaxServerPool, PallaxWorker

    if bool(args.stdio) == bool(args.socket):
        raise ValueError("pallax serve requires exactly one of --socket PATH or --stdio")

    cfg = load_config(
        PipelineConfig,
        config_path=args.config,
        preset=args.preset,
        kv_overrides=args.override,
        extra_tokens=extra,
    )
    if args.dense is not None:
        cfg = cfg.replace(run_dense=bool(args.dense))

    gpus_raw = getattr(args, "gpus", None)
    if gpus_raw:
        if args.stdio:
            raise ValueError("pallax serve --gpus requires --socket PATH (not --stdio)")
        gpu_list = [g.strip() for g in str(gpus_raw).split(",") if g.strip()]
        if not gpu_list:
            raise ValueError(f"Invalid --gpus specification: {gpus_raw!r}")
        pool = PallaxServerPool(
            gpu_list,
            socket_path=args.socket,
            config=cfg,
            mapper_type=args.mapper,
            mesher=args.mesher,
            aot_cache_dir=args.aot_cache or None,
            warmup_images=args.warmup_images or None,
            warmup_synthetic=bool(args.warmup_synthetic),
            max_requests=args.max_requests,
            quiet=bool(args.quiet),
        )
        return pool.serve_forever()

    worker = PallaxWorker(
        config=cfg,
        mapper_type=args.mapper,
        mesher=args.mesher,
        aot_cache_dir=args.aot_cache or None,
        verbose=not args.quiet,
    )
    if args.warmup_images:
        w_sec = worker.warmup(args.warmup_images, config=cfg, mapper_type=args.mapper, mesher=args.mesher)
        if not args.quiet:
            print(f"[pallax serve] Warmed up on {args.warmup_images} in {w_sec:.2f}s", flush=True)
    elif args.warmup_synthetic:
        w_sec = worker.warmup(None, config=cfg, mapper_type=args.mapper, mesher=args.mesher)
        if not args.quiet:
            print(f"[pallax serve] Synthetic warmup completed in {w_sec:.2f}s", flush=True)

    server = PallaxServer(
        worker,
        socket_path=args.socket or None,
        max_requests=args.max_requests,
        quiet=bool(args.quiet),
    )
    if args.stdio:
        return server.serve_stdio()
    return server.serve_forever()


def cmd_info(args: argparse.Namespace, extra: Sequence[str]) -> int:
    from pallax._jax_compat import ensure_flax_jax_compat

    ensure_flax_jax_compat()
    import flax
    import jax

    from pallax._version import __version__
    from pallax.data.dataloader import has_grain, has_opencv
    from pallax.kernels.backend import (
        available_kernel_backends,
        get_kernel_backend,
        resolve_kernel_backend,
    )
    from pallax.kernels.cute.runtime import (
        get_cute_dsl_version,
        get_cute_elf_cache_stats,
        has_cute_dsl,
    )
    from pallax.kernels.exec_cache import (
        get_exec_cache_dir,
        get_exec_cache_stats,
        is_exec_cache_enabled,
    )
    from pallax.kernels.mosaic import has_mosaic_gpu
    from pallax.kernels.runtime import has_cudnn_sdpa

    if extra:
        raise ValueError(f"Unrecognized arguments for info: {' '.join(extra)}")
    payload: Dict[str, object] = {
        "pallax_version": __version__,
        "jax_version": jax.__version__,
        "flax_version": flax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "backend": jax.default_backend(),
        "kernel_backend": resolve_kernel_backend(),
        "kernel_backend_preference": get_kernel_backend(),
        "available_kernel_backends": list(available_kernel_backends()),
        "mosaic_gpu": has_mosaic_gpu(),
        "cute_dsl": has_cute_dsl(),
        "cute_dsl_version": get_cute_dsl_version(),
        "exec_cache_enabled": is_exec_cache_enabled(),
        "exec_cache_dir": str(get_exec_cache_dir()),
        "exec_cache_stats": get_exec_cache_stats(),
        "cute_elf_cache_stats": get_cute_elf_cache_stats(),
        "cudnn_sdpa": has_cudnn_sdpa(),
        "grain": has_grain(),
        "opencv": has_opencv(),
    }
    print(json.dumps(payload, indent=2))
    return 0


__all__ = [
    "cmd_ba",
    "cmd_batch",
    "cmd_export_aot",
    "cmd_export_config",
    "cmd_info",
    "cmd_mesh",
    "cmd_model",
    "cmd_reconstruct",
    "cmd_serve",
    "cmd_serve_control",
    "cmd_stage",
    "cmd_worker_dispatch",
]

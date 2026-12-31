"""Schema-driven JAX-first CLI for Pallax.

Replaces legacy 51-command COLMAP INI/OptionManager boilerplate with concise
subcommands driven directly by frozen :class:`pallax.config.ConfigBase`
dataclasses and JSON configs:

  - ``reconstruct``   End-to-end sparse + dense + mesh reconstruction
  - ``extract``       Feature extraction only (SIFT / ALIKED / SuperPoint / DINO)
  - ``match``         Feature matching + two-view geometric verification
  - ``sfm``           Sparse SfM (incremental / global / hierarchical)
  - ``ba``            Standalone GPU Bundle Adjustment (CERES / CASPAR)
  - ``dense``         Undistortion + PatchMatch MVS + stereo fusion
  - ``mesh``          Screened Poisson or Delaunay surface meshing from PLY
  - ``model``         Sparse model utilities (analyze, convert, compare, merge, orient, filter, color, synthetic)
  - ``export-config`` Write default or preset ``PipelineConfig`` JSON
  - ``export-aot``    Export ahead-of-time ``.jaxaot`` StableHLO kernel bundle
  - ``info``          Print JAX / Flax / CUDA / Mosaic GPU runtime capabilities
  - ``version``       Print version string
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence, Tuple

from pallax._version import __version__
from pallax.cli.config_cli import apply_overrides, format_config_schema, load_config, parse_config_overrides
from pallax.config import PIPELINE_PRESETS

PALLAX_VERSION = __version__

ALL_SUBCOMMANDS: Tuple[str, ...] = (
    "reconstruct",
    "batch",
    "serve",
    "extract",
    "match",
    "sfm",
    "ba",
    "dense",
    "mesh",
    "model",
    "export-config",
    "export-aot",
    "info",
    "version",
    "help",
)

_NO_JAX_COMMANDS = frozenset({"help", "version", "export-config"})
_ONE_SHOT_CLI_COMMANDS = frozenset({"reconstruct", "extract", "match", "sfm", "dense", "ba", "mesh"})
_PRESETS = PIPELINE_PRESETS
_STAGE_PRESETS = tuple(p for p in PIPELINE_PRESETS if p != "romav2_dino")


def _add_config_args(
    parser: argparse.ArgumentParser,
    *,
    with_preset: bool = True,
    presets: Sequence[str] = _PRESETS,
    config_help: str = "Path to JSON config file",
) -> None:
    parser.add_argument("--config", type=str, default=None, help=config_help)
    if with_preset:
        parser.add_argument("--preset", choices=tuple(presets), default=None, help="Named PipelineConfig preset")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="Dotted config override (e.g. -o sift.max_num_features=4096); also accepts --section.field VAL",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the schema-driven Pallax CLI parser."""
    parser = argparse.ArgumentParser(
        prog="pallax",
        description="Pallax — Flax NNX & JAX-CUDA 3D Reconstruction Engine",
    )
    parser.add_argument("--seed", type=int, default=0, help="Optional NumPy random seed")
    sub = parser.add_subparsers(dest="command")

    # reconstruct
    p = sub.add_parser("reconstruct", help="End-to-end 3D reconstruction (sparse + optional dense/mesh)")
    p.add_argument("--images", required=True, help="Input image directory")
    p.add_argument("--workspace", required=True, help="Output workspace directory")
    p.add_argument("--mapper", choices=("incremental", "global", "hierarchical"), default="incremental")
    p.add_argument("--mesher", choices=("poisson", "delaunay", "tsdf", "both", "none"), default="poisson")
    p.add_argument("--dense", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable dense MVS")
    p.add_argument("--masks", type=str, default=None, help="Optional mask directory")
    p.add_argument("--single-camera-per-folder", action="store_true")
    p.add_argument("--aot-cache", type=str, default=None, help="Optional .jaxaot cache directory")
    p.add_argument("--worker", type=str, default=None, help="Unix socket of a running 'pallax serve' worker (zero-JAX client)")
    p.add_argument("--save-config", type=str, default=None, help="Save resolved PipelineConfig JSON")
    p.add_argument("-q", "--quiet", action="store_true")
    _add_config_args(p, with_preset=True)

    # batch
    pb = sub.add_parser("batch", help="Reconstruct multiple scenes in one warmed GPU process")
    pb.add_argument("--manifest", type=str, default=None, help="JSON manifest listing scene jobs")
    pb.add_argument("--scenes-dir", type=str, default=None, help="Directory containing per-scene subdirectories")
    pb.add_argument("--output-dir", type=str, default=None, help="Output parent workspace directory for --scenes-dir")
    pb.add_argument("--mapper", choices=("incremental", "global", "hierarchical"), default="incremental")
    pb.add_argument("--mesher", choices=("poisson", "delaunay", "tsdf", "both", "none"), default="poisson")
    pb.add_argument("--dense", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable dense MVS")
    pb.add_argument("--aot-cache", type=str, default=None, help="Optional .jaxaot cache directory")
    pb.add_argument("--worker", type=str, default=None, help="Unix socket of a running 'pallax serve' worker")
    pb.add_argument("--continue-on-error", action="store_true", help="Continue remaining scenes if a scene fails")
    pb.add_argument("--report", type=str, default=None, help="Optional JSON report path for batch summary")
    pb.add_argument("-q", "--quiet", action="store_true")
    _add_config_args(pb, with_preset=True)

    # serve
    psrv = sub.add_parser("serve", help="Run a resident warm-GPU Pallax worker over Unix socket or stdio JSONL")
    psrv.add_argument("--socket", type=str, default=None, help="Unix domain socket path to listen on (or query)")
    psrv.add_argument("--stdio", action="store_true", help="Serve JSONL requests over stdin/stdout instead of a Unix socket")
    psrv.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU IDs to spawn a concurrent multi-GPU PallaxServerPool (e.g. '0,1')",
    )
    psrv.add_argument("--ping", action="store_true", help="Ping a running worker at --socket and print status JSON")
    psrv.add_argument("--shutdown", action="store_true", help="Gracefully stop a running worker at --socket")
    psrv.add_argument("--warmup-images", type=str, default=None, help="Optional image directory to pre-warm exact shapes on startup")
    psrv.add_argument("--warmup-synthetic", action="store_true", help="Pre-warm JAX/GPU runtime with a tiny synthetic scene on startup")
    psrv.add_argument("--mapper", choices=("incremental", "global", "hierarchical"), default="incremental")
    psrv.add_argument("--mesher", choices=("poisson", "delaunay", "tsdf", "both", "none"), default="poisson")
    psrv.add_argument("--dense", action=argparse.BooleanOptionalAction, default=None, help="Default dense MVS setting")
    psrv.add_argument("--aot-cache", type=str, default=None, help="Optional .jaxaot cache directory")
    psrv.add_argument("--max-requests", type=int, default=None, help="Exit cleanly after handling N requests")
    psrv.add_argument("-q", "--quiet", action="store_true")
    _add_config_args(psrv, with_preset=True)

    # extract / match / sfm / dense stage runners
    for stage_name, desc in (
        ("extract", "Extract features into workspace database.db"),
        ("match", "Match features and verify two-view geometries"),
        ("sfm", "Run sparse Structure-from-Motion from workspace database"),
        ("dense", "Run undistortion, PatchMatch MVS, fusion, and optional meshing"),
    ):
        ps = sub.add_parser(stage_name, help=desc)
        ps.add_argument("--images", required=True, help="Input image directory")
        ps.add_argument("--workspace", required=True, help="Workspace directory")
        if stage_name == "sfm":
            ps.add_argument("--mapper", choices=("incremental", "global", "hierarchical"), default="incremental")
        if stage_name == "dense":
            ps.add_argument("--mesher", choices=("poisson", "delaunay", "tsdf", "both", "none"), default="poisson")
            ps.add_argument("--masks", type=str, default=None, help="Optional foreground mask directory")
        if stage_name == "extract":
            ps.add_argument("--masks", type=str, default=None, help="Optional feature mask directory")
            ps.add_argument("--single-camera-per-folder", action="store_true")
        ps.add_argument("--aot-cache", type=str, default=None)
        ps.add_argument("--worker", type=str, default=None, help="Unix socket of a running 'pallax serve' worker (zero-JAX client)")
        ps.add_argument("-q", "--quiet", action="store_true")
        _add_config_args(
            ps,
            with_preset=(stage_name in ("extract", "match")),
            presets=_STAGE_PRESETS,
        )

    # ba
    pba = sub.add_parser("ba", help="Run standalone GPU Bundle Adjustment on a sparse model")
    pba.add_argument("--input", required=True, help="Input sparse model directory")
    pba.add_argument("--output", required=True, help="Output sparse model directory")
    pba.add_argument("--text", action="store_true", help="Write COLMAP TXT instead of BIN")
    _add_config_args(pba, with_preset=False, config_help="Path to BAConfig JSON file")

    # mesh
    pm = sub.add_parser("mesh", help="Surface meshing from a PLY point cloud")
    pm.add_argument("--input", required=True, help="Input PLY point cloud")
    pm.add_argument("--output", required=True, help="Output mesh PLY")
    pm.add_argument("--method", choices=("poisson", "delaunay"), default="poisson")
    pm.add_argument("--resolution", type=int, default=128)
    pm.add_argument("--screening-weight", type=float, default=4.0)
    pm.add_argument("--trim", type=float, default=5.0)
    pm.add_argument("--sparse", type=str, default=None, help="Sparse model dir for Delaunay camera centers")

    # model
    pmod = sub.add_parser("model", help="Sparse reconstruction utilities")
    pmod.add_argument(
        "action",
        choices=("analyze", "convert", "compare", "merge", "orient", "filter", "color", "synthetic"),
        help="Model utility sub-action",
    )
    pmod.add_argument("--input", type=str, default=None, help="Input sparse model directory")
    pmod.add_argument("--output", type=str, default=None, help="Output model or dataset directory")
    pmod.add_argument("--ref", type=str, default=None, help="Reference sparse model directory (compare/merge)")
    pmod.add_argument("--images", type=str, default=None, help="Input image directory (color)")
    pmod.add_argument("--format", type=str, default="TXT", help="Output format for convert (TXT, BIN, PLY)")
    pmod.add_argument("--min-track-len", type=int, default=2, help="Minimum track length (filter)")
    pmod.add_argument("--max-reproj-error", type=float, default=4.0, help="Max reprojection error in px (filter)")
    pmod.add_argument("--min-tri-angle", type=float, default=1.5, help="Minimum triangulation angle in deg (filter)")
    pmod.add_argument("--num-images", type=int, default=8, help="Number of images to generate (synthetic)")
    pmod.add_argument("--num-points", type=int, default=200, help="Number of 3D points to generate (synthetic)")
    pmod.add_argument("--width", type=int, default=640, help="Synthetic image width in pixels")
    pmod.add_argument("--height", type=int, default=480, help="Synthetic image height in pixels")
    pmod.add_argument("--camera-model", type=str, default="SIMPLE_RADIAL", help="Camera model (synthetic)")
    pmod.add_argument(
        "--seed",
        dest="synthetic_seed",
        type=int,
        default=None,
        help="Random seed for synthetic dataset generation (default: 42)",
    )

    # export-config
    pec = sub.add_parser("export-config", help="Export resolved PipelineConfig as JSON")
    pec.add_argument("--output", type=str, default=None, help="Output JSON path (stdout if omitted)")
    _add_config_args(pec, with_preset=True)

    # export-aot
    paot = sub.add_parser("export-aot", help="Export precompiled .jaxaot StableHLO kernel bundle")
    paot.add_argument("--output", required=True, help="Output bundle directory")
    paot.add_argument("--height", type=int, default=900)
    paot.add_argument("--width", type=int, default=1200)
    paot.add_argument("--desc-bucket", type=int, default=4096)
    paot.add_argument("--pair-bucket", type=int, default=64)
    paot.add_argument("--pts-bucket", type=int, default=2048)

    # info / version / help
    sub.add_parser("info", help="Print JAX/Flax/GPU runtime capabilities")
    sub.add_parser("version", help="Print Pallax version")
    sub.add_parser("help", help="Show CLI help")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw: List[str] = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("help", "-h", "--help"):
        build_parser().print_help()
        return 0
    if raw[0] in ("version", "-v", "--version"):
        print(f"Pallax {PALLAX_VERSION} (Flax NNX & JAX-CUDA 3D Reconstruction Engine)")
        return 0

    parser = build_parser()
    args, extra = parser.parse_known_args(raw)
    cmd = args.command
    if cmd is None or cmd == "help":
        parser.print_help()
        return 0
    if cmd == "version":
        print(f"Pallax {PALLAX_VERSION} (Flax NNX & JAX-CUDA 3D Reconstruction Engine)")
        return 0

    from pallax.cli import commands as _cmds

    # Zero-JAX thin-client fast paths: dispatch directly over Unix socket without importing JAX/NumPy.
    if cmd == "serve" and (getattr(args, "ping", False) or getattr(args, "shutdown", False)):
        return _cmds.cmd_serve_control(args, extra)
    if getattr(args, "worker", None):
        return _cmds.cmd_worker_dispatch(cmd, args, extra)

    if cmd not in _NO_JAX_COMMANDS and cmd != "info":
        import os

        if cmd in _ONE_SHOT_CLI_COMMANDS and "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
            _cli_pre = os.environ.get("PALLAX_CLI_PREALLOCATE", "").strip().lower()
            if _cli_pre not in ("1", "true", "on", "yes"):
                os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

        import numpy as np

        from pallax.kernels.runtime import configure_jax_runtime

        configure_jax_runtime(enable_x64=True)
        if getattr(args, "seed", 0) > 0:
            np.random.seed(int(args.seed))

    if cmd == "reconstruct":
        return _cmds.cmd_reconstruct(args, extra)
    if cmd == "batch":
        return _cmds.cmd_batch(args, extra)
    if cmd == "serve":
        return _cmds.cmd_serve(args, extra)
    if cmd in ("extract", "match", "sfm", "dense"):
        return _cmds.cmd_stage(cmd, args, extra)
    if cmd == "ba":
        return _cmds.cmd_ba(args, extra)
    if cmd == "mesh":
        return _cmds.cmd_mesh(args, extra)
    if cmd == "model":
        return _cmds.cmd_model(args, extra)
    if cmd == "export-config":
        return _cmds.cmd_export_config(args, extra)
    if cmd == "export-aot":
        return _cmds.cmd_export_aot(args, extra)
    if cmd == "info":
        return _cmds.cmd_info(args, extra)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ALL_SUBCOMMANDS",
    "PALLAX_VERSION",
    "apply_overrides",
    "build_parser",
    "format_config_schema",
    "load_config",
    "main",
    "parse_config_overrides",
]

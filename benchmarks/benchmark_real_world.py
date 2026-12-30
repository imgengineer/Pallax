"""End-to-end benchmark of Pallax on real-world multi-view photogrammetry images (Sceaux Castle).

Downloads the open-source OpenMVG/COLMAP ``ImageDataset_SceauxCastle`` (11 real DSLR photos
of Sceaux Castle) onto the Colab VM and runs the full JAX-CUDA SfM + Dense MVS pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

from pallax.cli import main as cli_main
from pallax.cli.commands import _read_ply_xyz_normals_rgb
from pallax.config import FusionConfig, MatchConfig, MVSConfig, PipelineConfig, SfMConfig, SiftConfig
from pallax.pipeline import run_colmap_pipeline

SCEAUX_IMAGES = [
    "100_7100.JPG",
    "100_7101.JPG",
    "100_7102.JPG",
    "100_7103.JPG",
    "100_7104.JPG",
    "100_7105.JPG",
    "100_7106.JPG",
    "100_7107.JPG",
    "100_7108.JPG",
    "100_7109.JPG",
    "100_7110.JPG",
]
BASE_URL = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"


def download_sceaux_castle(img_dir: Path) -> None:
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in SCEAUX_IMAGES:
        dst = img_dir / name
        if dst.exists() and dst.stat().st_size > 10_000:
            continue
        url = BASE_URL + name
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, dst)


def main():
    root = Path("outputs/sceaux_castle")
    img_dir = root / "images"
    ws_dir = root / "workspace"

    download_sceaux_castle(img_dir)

    cfg = PipelineConfig(
        sift=SiftConfig(num_octaves=4, max_num_features=4096, max_image_size=1200),
        match=MatchConfig(max_ratio=0.80),
        sfm=SfMConfig(camera_model="SIMPLE_RADIAL", shared_camera=True),
        mvs=MVSConfig(
            max_image_size=480,
            num_src_images=5,
            window_radius=2,
            window_step=2,
            num_iterations=5,
            geom_consistency=True,
            geom_consistency_iters=2,
        ),
        fusion=FusionConfig(
            min_num_consistent=2,
            max_depth_error=0.025,
            max_reproj_error=2.0,
            max_ncc_cost=0.55,
        ),
    )

    res = run_colmap_pipeline(img_dir, ws_dir, config=cfg, verbose=True)
    print("\n=== REAL-WORLD SCEAUX CASTLE BENCHMARK REPORT ===")
    print(json.dumps(res.report, indent=2))
    cam = res.reconstruction.cameras[1]
    print(f"Recovered shared camera ({cam.model}, {cam.width}x{cam.height}): params={cam.params}")
    assert len(res.reconstruction.images) == len(SCEAUX_IMAGES)
    assert res.reconstruction.points3D and res.reconstruction.mean_reprojection_error() < 1.0
    assert res.report["dense_num_points"] > 0

    # Verify the fused dense PLY and run standalone Poisson meshing via the new CLI.
    fused_ply = ws_dir / "dense" / "fused.ply"
    xyz, _, _ = _read_ply_xyz_normals_rgb(fused_ply)
    assert len(xyz) > 0
    mesh_out = ws_dir / "dense" / "meshed_cli.ply"
    status = cli_main([
        "mesh",
        "--input",
        str(fused_ply),
        "--output",
        str(mesh_out),
        "--method",
        "poisson",
        "--resolution",
        "96",
    ])
    assert status == 0 and mesh_out.exists()


if __name__ == "__main__":
    main()

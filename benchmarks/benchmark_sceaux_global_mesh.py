"""Real-world Sceaux Castle benchmark: Global SfM + Multiscale MVS + JAX 3D FFT Poisson & Delaunay Meshing."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from pallax.config import PipelineConfig
from pallax.pipeline import run_colmap_pipeline

SCEAUX_IMAGES = [f"100_{7100 + k}.JPG" for k in range(11)]
BASE_URL = "https://raw.githubusercontent.com/openMVG/ImageDataset_SceauxCastle/master/images/"


def main():
    root = Path("outputs/sceaux_global_full")
    img_dir = root / "images"
    ws_dir = root / "workspace"
    img_dir.mkdir(parents=True, exist_ok=True)
    for name in SCEAUX_IMAGES:
        dst = img_dir / name
        if not dst.exists() or dst.stat().st_size < 10_000:
            urllib.request.urlretrieve(BASE_URL + name, dst)

    cfg = PipelineConfig()
    cfg = cfg.replace(
        sift=cfg.sift.replace(num_octaves=4, max_num_features=4096, max_image_size=1200),
        match=cfg.match.replace(
            mode="vocab_tree",
            vocab_tree_num_words=128,
            vocab_tree_num_neighbors=10,
        ),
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
    )

    res = run_colmap_pipeline(
        img_dir,
        ws_dir,
        config=cfg,
        mapper_type="global",
        mesher="both",
        save_database=True,
        verbose=True,
    )
    print("\n=== REAL-WORLD SCEAUX CASTLE (GLOBAL SfM + MULTISCALE MVS + POISSON & DELAUNAY) ===")
    print(json.dumps(res.report, indent=2))


if __name__ == "__main__":
    main()

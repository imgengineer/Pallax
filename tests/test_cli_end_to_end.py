"""End-to-end CLI workflow test exercising the schema-driven JAX-first CLI."""

from __future__ import annotations

from pathlib import Path
import tempfile

from pallax.cli import main as cli_main
from benchmarks.benchmark_synthetic_e2e import generate_dataset


def test_full_jax_first_cli_workflow():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        img_dir = root / "images"
        ws_dir = root / "workspace"
        sparse_dir = ws_dir / "sparse" / "0"
        aligned_dir = root / "sparse_aligned"
        dense_dir = ws_dir / "dense"
        fused_ply = dense_dir / "fused.ply"
        poisson_ply = root / "meshed-poisson.ply"
        delaunay_ply = root / "meshed-delaunay.ply"

        generate_dataset(img_dir, num_views=5, W=320, H=240)

        # 1. extract -> database.db
        assert cli_main([
            "extract",
            "--images", str(img_dir),
            "--workspace", str(ws_dir),
            "--sfm.camera_model", "SIMPLE_RADIAL",
            "--sfm.shared_camera", "true",
            "--sift.max_num_features", "1024",
            "--sift.max_image_size", "320",
        ]) == 0

        # 2. match (vocab_tree) -> database.db
        assert cli_main([
            "match",
            "--images", str(img_dir),
            "--workspace", str(ws_dir),
            "--match.mode", "vocab_tree",
            "--match.vocab_tree_num_words", "64",
            "--match.vocab_tree_num_neighbors", "4",
        ]) == 0

        # 3. sfm (global mapper) -> sparse/0
        assert cli_main([
            "sfm",
            "--images", str(img_dir),
            "--workspace", str(ws_dir),
            "--mapper", "global",
        ]) == 0
        assert (sparse_dir / "cameras.bin").exists()

        # 4. model analyze + orient + ba
        assert cli_main(["model", "analyze", "--input", str(sparse_dir)]) == 0
        assert cli_main([
            "model", "orient",
            "--input", str(sparse_dir),
            "--output", str(aligned_dir),
        ]) == 0
        assert (aligned_dir / "cameras.bin").exists()
        ba_dir = root / "sparse_ba"
        assert cli_main([
            "ba",
            "--input", str(aligned_dir),
            "--output", str(ba_dir),
            "--max_iterations", "10",
        ]) == 0
        assert (ba_dir / "cameras.bin").exists()

        # 5. dense (undistortion + PatchMatch MVS + stereo fusion)
        assert cli_main([
            "dense",
            "--images", str(img_dir),
            "--workspace", str(ws_dir),
            "--mesher", "none",
            "--mvs.max_image_size", "160",
            "--mvs.num_iterations", "4",
            "--mvs.geom_consistency", "true",
            "--fusion.min_num_consistent", "2",
        ]) == 0
        assert fused_ply.exists() and fused_ply.stat().st_size > 10_000

        # 6. standalone mesh (Poisson + Delaunay)
        assert cli_main([
            "mesh",
            "--input", str(fused_ply),
            "--output", str(poisson_ply),
            "--method", "poisson",
            "--resolution", "96",
        ]) == 0
        assert poisson_ply.exists() and poisson_ply.stat().st_size > 10_000

        assert cli_main([
            "mesh",
            "--input", str(fused_ply),
            "--output", str(delaunay_ply),
            "--method", "delaunay",
            "--sparse", str(dense_dir / "sparse"),
        ]) == 0
        assert delaunay_ply.exists() and delaunay_ply.stat().st_size > 10_000

"""Tests for 11-model undistortion, multiscale PatchMatch MVS, and JAX 3D FFT Poisson & Delaunay meshing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from pallax.geometry.camera import Camera
from pallax.dense.meshing import delaunay_surface_reconstruction, poisson_surface_reconstruction
from pallax.geometry.undistort import undistort_view


def test_undistort_fisheye_model():
    img = np.full((240, 320, 3), 128, dtype=np.uint8)
    img[60:180, 80:240] = [200, 120, 60]
    cam = Camera(1, "OPENCV_FISHEYE", 320, 240, np.array([220.0, 220.0, 160.0, 120.0, -0.04, 0.01, 0.0, 0.0]))
    uv = undistort_view(1, "fish.png", img, cam, np.eye(3), np.zeros(3), max_image_size=320)
    assert uv.rgb.shape == (240, 320, 3)
    assert float(np.mean(uv.rgb[100:140, 140:180, 0])) > 180.0


def test_jax_3d_fft_poisson_and_delaunay_meshing_on_sphere():
    # Sample dense oriented points on a unit sphere centered at [0, 0, 0]
    rng = np.random.default_rng(123)
    N = 12000
    pts = rng.normal(size=(N, 3))
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    normals = pts.copy()  # outward unit normals on unit sphere
    rgb = np.clip(np.round((pts * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        p_ply = Path(tmp) / "meshed-poisson.ply"
        d_ply = Path(tmp) / "meshed-delaunay.ply"

        # 1. Pure JAX-CUDA 3D FFT Screened Poisson Reconstruction
        mesh_p = poisson_surface_reconstruction(
            pts, normals, rgb=rgb, grid_resolution=96, screening_weight=2.0,
            trim_density_percentile=5.0, pcg_iters=20, out_ply=p_ply,
        )
        assert p_ply.exists() and p_ply.stat().st_size > 10_000
        assert mesh_p.vertices.shape[0] > 1000 and mesh_p.faces.shape[0] > 2000
        radii = np.linalg.norm(mesh_p.vertices, axis=-1)
        rad_mae = float(np.mean(np.abs(radii - 1.0)))
        print(
            f"\nJAX 3D-FFT Screened Poisson on Unit Sphere: "
            f"V={mesh_p.vertices.shape[0]}, F={mesh_p.faces.shape[0]}, radius MAE={rad_mae:.4f}"
        )
        assert rad_mae < 0.04, f"Poisson surface radius error too high: {rad_mae}"

        # 2. Visibility-Guided 3D Delaunay Surface Reconstruction
        # Place 16 cameras orbiting outside the sphere at radius 3.0
        cams = []
        for k in range(16):
            phi = np.pi * (0.25 + 0.5 * (k % 2))
            theta = 2.0 * np.pi * (k / 16.0)
            cams.append([3.0 * np.sin(phi) * np.cos(theta), 3.0 * np.cos(phi), 3.0 * np.sin(phi) * np.sin(theta)])
        cams_arr = np.array(cams, dtype=np.float64)

        mesh_d = delaunay_surface_reconstruction(
            pts[:2500], cams_arr, rgb=rgb[:2500], max_input_points=2500, out_ply=d_ply
        )
        assert d_ply.exists() and d_ply.stat().st_size > 10_000
        assert mesh_d.vertices.shape[0] > 500 and mesh_d.faces.shape[0] > 1000
        print(f"Delaunay Visibility Mesher on Unit Sphere: V={mesh_d.vertices.shape[0]}, F={mesh_d.faces.shape[0]}")


def test_poisson_meshing_survives_nonfinite_inputs_and_preserves_colors():
    """Screened Poisson 2-FFT PCG + GPU RGB splat must filter NaN/Inf points and preserve surface colors."""
    rng = np.random.default_rng(77)
    N = 10000
    pts = rng.normal(size=(N, 3)).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    normals = pts.copy()
    rgb = np.clip(np.round((pts * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Inject corrupted NaN / Inf rows
    pts_bad = pts.copy()
    nrms_bad = normals.copy()
    pts_bad[:10] = np.nan
    pts_bad[10:20] = np.inf
    nrms_bad[20:30] = np.nan

    mesh = poisson_surface_reconstruction(
        pts_bad,
        nrms_bad,
        rgb=rgb,
        grid_resolution=96,
        screening_weight=2.0,
        trim_density_percentile=5.0,
        pcg_iters=20,
    )
    assert mesh.vertices.shape[0] > 1000 and mesh.faces.shape[0] > 2000
    assert np.all(np.isfinite(mesh.vertices))
    assert mesh.vertex_colors is not None and mesh.vertex_colors.shape == mesh.vertices.shape
    radii = np.linalg.norm(mesh.vertices, axis=-1)
    assert float(np.mean(np.abs(radii - 1.0))) < 0.04
    expected_rgb = np.clip((mesh.vertices * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    color_mae = float(np.mean(np.abs(mesh.vertex_colors.astype(np.float32) - expected_rgb)))
    assert color_mae < 15.0, f"GPU RGB splat vertex color error too large: {color_mae:.2f}"


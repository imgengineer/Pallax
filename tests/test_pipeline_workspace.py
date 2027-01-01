"""Regression tests for resuming, atomic DB rebuilds, masks, rig folders, and workspace invariants."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3

import numpy as np
import pytest
from PIL import Image

from pallax.cli import main
from pallax.config import BAConfig, GlobalSfMConfig, HierarchicalSfMConfig, PipelineConfig, SfMConfig
from pallax.dense.mvs import load_view_mask
from pallax.features import ImageMeta
from pallax.geometry.undistort import undistort_reconstruction
from pallax.io.colmap import read_reconstruction
from pallax.io.database import ColmapDatabase, image_ids_to_pair_id, rebuild_database
from pallax.io.model_tools import generate_synthetic_dataset
from pallax.kernels.runtime import configure_jax_runtime
from pallax.pipeline import run_colmap_pipeline
from pallax.solvers.global_sfm import GlobalSfMMapper, convert_pose_priors_to_cartesian, mapper
from pallax.solvers.hierarchical import _refine_reconstruction_ba
from pallax.solvers.sfm import IncrementalSfMMapper


@pytest.fixture
def workspace(tmp_path):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=3, num_points3d=40, width=160, height=120, with_pose_priors=True)
    return tmp_path / "database.db"


def test_resume_without_replacing_database(workspace):
    root = workspace.parent
    (root / "images/synth_0001.png").write_bytes(b"not an image")
    before = workspace.read_bytes()
    cfg = PipelineConfig(run_dense=False)
    run_colmap_pipeline(
        root / "images", root, config=cfg,
        run_extraction=False, run_matching=False, run_sparse=False, verbose=False,
    )
    assert workspace.read_bytes() == before
    report = json.loads((root / "report.json").read_text())
    assert report["num_verified_pairs"] == 3
    assert "feature_extraction" not in report["timings_sec"]
    assert "feature_matching" not in report["timings_sec"]

    run_colmap_pipeline(
        root / "images", root, config=cfg,
        run_extraction=False, run_matching=True, run_sparse=False, verbose=False,
    )
    with ColmapDatabase(workspace) as db:
        assert len(db.read_pose_priors()) == 3
        assert len(db.read_all_matches()) == 3


def test_failed_rebuild_preserves_database_and_wal(workspace):
    before = workspace.read_bytes()
    with pytest.raises(RuntimeError, match="boom"):
        with rebuild_database(workspace) as db:
            db.clean("matches")
            raise RuntimeError("boom")
    assert workspace.read_bytes() == before

    # Confirm WAL mode database can be rebuilt cleanly without corruption
    with closing(sqlite3.connect(workspace)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    from pallax.geometry.camera import Camera

    with rebuild_database(workspace) as db:
        db.add_camera(Camera.from_default(1, 160, 120), camera_id=1)
        db.add_image("new.png", 1)
    with ColmapDatabase(workspace, read_only=True) as db:
        assert any(name == "new.png" for name, _cid in db.read_images().values())


def test_mapper_seed_options(workspace, monkeypatch):
    cfg = SfMConfig(
        init_image_id1=3,
        init_image_id2=1,
        init_max_error=0.5,
        init_num_trials=1,
        init_max_forward_motion=0.6,
        init_max_reg_trials=1,
        random_seed=17,
    )
    with ColmapDatabase(workspace, read_only=True) as db:
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features(include_descriptors=False)
        pairs = db.read_all_two_view_geometries()
    metas = {iid: ImageMeta(iid, name, cid) for iid, (name, cid) in imgs.items()}

    def estimate(x1, x2, matches, c1, c2, config, **kwargs):
        np.testing.assert_array_equal(matches, pairs[1, 3].inlier_matches[:, ::-1])
        assert config.max_epipolar_error == 0.5 and config.seed == 17
        return pairs[1, 3]

    monkeypatch.setattr("pallax.solvers.sfm.estimate_two_view_geometry", estimate)
    seed = pairs[1, 3]
    seed.t = np.array([0.8, 0.0, 0.6])
    seed.median_tri_angle_deg = 20.0
    inc = IncrementalSfMMapper(cams, metas, feats, pairs, cfg)
    assert inc.select_initial_pair() is None
    seed.t = np.array([1.0, 0.0, 0.0])
    seed.median_tri_angle_deg = 4.0
    assert inc.select_initial_pair() is None
    seed.median_tri_angle_deg = 4.01
    assert inc.select_initial_pair_candidates() == [(3, 1)]
    assert list(inc._seed_thresholds()) == [(100, 16.0), (50, 16.0), (50, 8.0), (25, 8.0), (25, 4.0)]

    inc2 = IncrementalSfMMapper(cams, metas, feats, pairs, cfg.replace(init_image_id2=99))
    assert inc2.select_initial_pair() is None


def test_official_database_without_relative_poses(tmp_path):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=5, num_points3d=160, noise_px=0.05)
    path = tmp_path / "database.db"
    with ColmapDatabase(path) as db:
        original = db.read_all_two_view_geometries()
        db.conn.execute("UPDATE two_view_geometries SET qvec=NULL, tvec=NULL")
        db.conn.execute(
            "UPDATE two_view_geometries SET config=3, E=NULL WHERE pair_id=?",
            (image_ids_to_pair_id(1, 2),),
        )
        stored = db.read_all_two_view_geometries()
        assert all(g.R is None and g.t is None for g in stored.values())
    before = path.read_bytes()
    for mtype in ("incremental", "global"):
        res = run_colmap_pipeline(
            tmp_path / "images", tmp_path,
            config=PipelineConfig(run_dense=False),
            mapper_type=mtype,
            run_extraction=False, run_matching=False, run_sparse=True,
            verbose=False,
        )
        rec = res.reconstruction
        assert len(rec.images) == 5 and len(rec.points3D) >= 100
        for (i, j), g in original.items():
            np.testing.assert_allclose(rec.images[j].R() @ rec.images[i].R().T, g.R, atol=0.015)
    assert path.read_bytes() == before


def test_hierarchical_fixed_intrinsics(tmp_path):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=6, num_points3d=180, noise_px=0.1, seed=7)
    with ColmapDatabase(tmp_path / "database.db") as db:
        cam = db.read_cameras()[1]
        cam.prior_focal_length = True
        cam.params[0] *= 1.015
        cam.params[-1] = 0.005
        db.add_camera(cam, camera_id=1)

    fixed_ba = BAConfig(refine_focal_length=False, refine_principal_point=False, refine_extra_params=False)
    sfm_cfg = SfMConfig(local_ba=fixed_ba, global_ba=fixed_ba)
    h_cfg = HierarchicalSfMConfig(sfm_config=sfm_cfg, merge_ba_config=fixed_ba)
    res = run_colmap_pipeline(
        tmp_path / "images", tmp_path,
        config=PipelineConfig(sfm=sfm_cfg, run_dense=False),
        mapper_type="hierarchical",
        hierarchical_config=h_cfg,
        run_extraction=False, run_matching=False, run_sparse=True,
        verbose=False,
    )
    np.testing.assert_array_equal(res.reconstruction.cameras[1].params, cam.params)


def test_skip_global_positioning_uses_camera_priors(tmp_path, monkeypatch):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=5, num_points3d=120, with_pose_priors=True)
    path = tmp_path / "database.db"
    with ColmapDatabase(path, read_only=True) as db:
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features(include_descriptors=False)
        tvgs = db.read_all_two_view_geometries()
        priors = db.read_pose_priors()
    metas = {iid: ImageMeta(iid, name, cid) for iid, (name, cid) in imgs.items()}
    cart_priors = convert_pose_priors_to_cartesian({i: (p.position, p.coordinate_system) for i, p in priors.items()})

    def unexpected(*args, **kwargs):
        pytest.fail("Global positioning should be skipped")

    monkeypatch.setattr("pallax.solvers.global_sfm.solve_global_positioning_joint_gpu", unexpected)
    gcfg = GlobalSfMConfig(
        skip_global_positioning=True,
        skip_rotation_averaging=True,
        ba_num_iterations=0,
    )
    rec = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg, pose_priors=cart_priors).reconstruct(verbose=False)
    assert len(rec.images) == 5
    for i, im in rec.images.items():
        np.testing.assert_allclose(im.camera_center(), priors[i].position, atol=1e-8)


def test_global_mapper_respects_ba_controls(workspace, monkeypatch):
    with ColmapDatabase(workspace) as db:
        cam = db.read_cameras()[1]
        cam.prior_focal_length = True
        db.add_camera(cam, camera_id=1)
        cams = db.read_cameras()
        imgs = db.read_images()
        feats = db.read_all_features(include_descriptors=False)
        tvgs = db.read_all_two_view_geometries()
    metas = {iid: ImageMeta(iid, name, cid) for iid, (name, cid) in imgs.items()}

    calls = []
    solve = mapper.run_bundle_adjustment

    def record(*args, **kwargs):
        calls.append(kwargs["config"])
        return solve(*args, **kwargs)

    monkeypatch.setattr(mapper, "run_bundle_adjustment", record)
    fixed_ba = BAConfig(max_iterations=7, refine_focal_length=False, refine_extra_params=False)
    for n_ba in (0, 2):
        calls.clear()
        gcfg = GlobalSfMConfig(
            ba_num_iterations=n_ba,
            ba_round1=fixed_ba,
            ba_round2=fixed_ba,
        )
        rec = GlobalSfMMapper(cams, metas, feats, tvgs, config=gcfg).reconstruct(verbose=False)
        assert len(calls) == n_ba
        assert all(c.max_iterations == 7 and not c.refine_focal_length and not c.refine_extra_params for c in calls)
        assert rec.points3D
        np.testing.assert_array_equal(rec.cameras[1].params, cam.params)


@pytest.mark.parametrize("hierarchical", [False, True])
def test_principal_point_only_writeback(tmp_path, hierarchical):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=8, num_points3d=150, noise_px=0)
    rec = read_reconstruction(tmp_path / "sparse/0")
    cam = rec.cameras[1]
    expected = cam.params.copy()
    cam.params[1:3] += [10, -6]
    cfg = BAConfig(
        max_iterations=50,
        tol_cost=1e-11,
        refine_focal_length=False,
        refine_principal_point=True,
        refine_extra_params=False,
    )
    if hierarchical:
        _refine_reconstruction_ba(rec, cfg)
    else:
        images = list(rec.images.values())
        points = list(rec.points3D.values())
        tracks = [dict(zip(p.image_ids, p.point2D_idxs)) for p in points]
        csr = mapper._tracks_to_csr(tracks, {im.image_id: i for i, im in enumerate(images)})
        cache = cam.to_unified()[None, :]
        result = mapper.GlobalSfMMapper._pack_and_run_ba(
            np.stack([im.R() for im in images]),
            np.stack([im.tvec for im in images]),
            np.stack([p.xyz for p in points]),
            csr,
            cfg,
            [cam],
            np.zeros(len(images), np.int32),
            np.concatenate([im.xys for im in images]),
            np.cumsum([0] + [len(im.xys) for im in images[:-1]]),
            cache,
            None,
            None,
        )
        np.testing.assert_array_equal(cache[0], result.cam_unified[0])
        np.testing.assert_array_equal(cam.to_unified(), result.cam_unified[0])
    np.testing.assert_allclose(cam.params, expected, atol=1e-3)


@pytest.mark.parametrize("model", ["PINHOLE", "SIMPLE_RADIAL"])
def test_undistorted_observations_match_output_camera(tmp_path, model):
    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=3, num_points3d=60, camera_model=model, noise_px=0)
    rec = read_reconstruction(tmp_path / "sparse/0")
    expected = {i: im.xys / 2 for i, im in rec.images.items()}
    if model == "SIMPLE_RADIAL":
        cam = rec.cameras[1]
        cam.params[-1] = 0.15
        for im in rec.images.values():
            delta = im.xys - cam.params[1:3]
            im.xys += delta * cam.params[-1] * np.sum((delta / cam.params[0]) ** 2, axis=1, keepdims=True)
    undistort_reconstruction(rec, tmp_path / "images", max_image_size=320, output_dir=tmp_path / "dense")
    result = read_reconstruction(tmp_path / "dense/sparse")
    for iid, im in result.images.items():
        np.testing.assert_array_equal(im.point3D_ids, rec.images[iid].point3D_ids)
        np.testing.assert_allclose(im.xys, expected[iid], atol=1e-5)


def test_sift_masks_and_single_camera_per_folder(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    texture = np.random.default_rng(6).integers(0, 256, (192, 256), np.uint8)
    for folder in ("cam0", "cam1"):
        (images / folder).mkdir(parents=True)
        (masks / folder).mkdir(parents=True)
        for name in ("a.png", "b.png"):
            Image.fromarray(texture).save(images / folder / name)
    # Zero out cam0/a.png completely via mask; keep right half of cam0/b.png
    Image.fromarray(np.zeros((192, 256), np.uint8)).save(masks / "cam0/a.png.png")
    half = np.zeros((192, 256), np.uint8)
    half[:, 128:] = 255
    Image.fromarray(half).save(masks / "cam0/b.png.png")

    ws = tmp_path / "ws"
    assert main([
        "extract",
        "--images", str(images),
        "--workspace", str(ws),
        "--masks", str(masks),
        "--single-camera-per-folder",
        "--sift.first_octave", "0",
        "--sift.max_num_features", "256",
    ]) == 0

    with ColmapDatabase(ws / "database.db", read_only=True) as db:
        imgs = db.read_images()
        assert len(db.read_cameras()) == 2
        by_name = {name: (iid, cid) for iid, (name, cid) in imgs.items()}
        assert by_name["cam0/a.png"][1] == by_name["cam0/b.png"][1]
        assert by_name["cam1/a.png"][1] == by_name["cam1/b.png"][1]
        assert by_name["cam0/a.png"][1] != by_name["cam1/a.png"][1]
        assert len(db.read_keypoints(by_name["cam0/a.png"][0])) == 0
        assert 0 < len(db.read_keypoints(by_name["cam0/b.png"][0])) < len(db.read_keypoints(by_name["cam1/a.png"][0]))

    # Verify load_view_mask utility directly
    m_arr = load_view_mask(masks, "cam0/b.png", 192, 256)
    assert m_arr is not None and m_arr.shape == (192, 256) and not bool(m_arr[:, :128].any()) and bool(m_arr[:, 128:].all())


def test_compact_meta_rgb_bounds_large_dataset_memory() -> None:
    from pallax.pipeline import _compact_meta_rgb

    big = np.full((2400, 3200, 3), 123, dtype=np.uint8)
    kept = _compact_meta_rgb(big, keep_full=True)
    assert kept is big

    thumb = _compact_meta_rgb(big, keep_full=False)
    assert thumb is not None
    assert thumb.base is None  # independent copy, does not retain 23 MB parent buffer
    assert thumb.flags["C_CONTIGUOUS"]
    assert max(thumb.shape[:2]) <= 256
    assert thumb.nbytes < 250_000
    assert int(thumb[0, 0, 0]) == 123
    assert _compact_meta_rgb(None, keep_full=False) is None


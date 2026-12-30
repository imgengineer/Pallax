"""Tests for COLMAP SQLite database compatibility, EXIF sensor DB, and WGS84-to-ENU."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from pallax.geometry.camera import Camera
from pallax.cli import main
from pallax.io.database import ColmapDatabase, PosePrior, image_ids_to_pair_id, merge_databases
from pallax.data.exif import lookup_sensor_width_mm, parse_exif_metadata, wgs84_to_enu
from pallax.geometry.two_view import TwoViewGeometry


def test_exif_sensor_db_and_wgs84_to_enu():
    assert lookup_sensor_width_mm("Canon", "Canon EOS 5D Mark IV") == 36.0
    assert lookup_sensor_width_mm("Apple", "iPhone 15 Pro") == 9.8
    assert lookup_sensor_width_mm("KODAK", "Z712 IS") == 5.76

    # 1 arcsecond north (~30.87m) and ~1 arcsecond east at equator
    lla = np.array(
        [
            [0.0, 0.0, 10.0],
            [1.0 / 3600.0, 0.0, 10.0],
            [0.0, 1.0 / 3600.0, 25.0],
        ]
    )
    enu = wgs84_to_enu(lla)
    np.testing.assert_allclose(enu[0], [0.0, 0.0, 0.0], atol=1e-9)
    assert 30.5 < enu[1, 1] < 31.2 and abs(enu[1, 0]) < 1e-6
    assert 30.5 < enu[2, 0] < 31.2 and abs(enu[2, 2] - 15.0) < 0.05


def test_exif_focal_and_camera_sharing(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for i, focal in enumerate([35, 35, 50]):
        exif = Image.Exif()
        exif[271], exif[272], exif[41989] = "Canon", "Canon EOS 5D", focal
        Image.new("RGB", (80, 60)).save(images / f"{i}.jpg", exif=exif)
    ws_auto = tmp_path / "ws_auto"
    assert main([
        "extract", "--images", str(images), "--workspace", str(ws_auto),
        "--sfm.shared_camera", "false", "--sift.first_octave", "0",
    ]) == 0
    with ColmapDatabase(ws_auto / "database.db", read_only=True) as db:
        cams = db.read_cameras()
        assert len(cams) == 2
        np.testing.assert_allclose(cams[1].params[0], 35 * 100 / 43.27)
        assert cams[1].prior_focal_length

    ws_shared = tmp_path / "ws_shared"
    assert main([
        "extract", "--images", str(images), "--workspace", str(ws_shared),
        "--sfm.shared_camera", "true", "--sift.first_octave", "0",
    ]) == 0
    with ColmapDatabase(ws_shared / "database.db", read_only=True) as db:
        assert len(db.read_cameras()) == 1

    exif = Image.Exif()
    exif[271], exif[272], exif[37386] = "Canon", "Canon EOS 5D", 28
    exif[41486], exif[41488] = 2000, 3
    Image.new("RGB", (80, 60)).save(images / "plane.jpg", exif=exif)
    data = parse_exif_metadata(str(images / "plane.jpg"), 4000, 3000)
    assert data.focal_length_px == 5600


def test_colmap_sqlite_database_roundtrip_and_merge():
    with tempfile.TemporaryDirectory() as tmp:
        db1_p = Path(tmp) / "db1.db"
        db2_p = Path(tmp) / "db2.db"
        merged_p = Path(tmp) / "merged.db"

        cam1 = Camera(1, "OPENCV_FISHEYE", 1280, 720, np.array([500.0, 500.0, 640.0, 360.0, -0.04, 0.01, 0.0, 0.0]), True)
        with ColmapDatabase(db1_p) as db:
            cid = db.add_camera(cam1)
            i1 = db.add_image("a.jpg", cid)
            i2 = db.add_image("b.jpg", cid)
            kpts = np.array([[100.5, 200.25, 3.2, 0.75], [300.0, 150.0, 1.8, -1.1]], dtype=np.float32)
            descs = np.abs(np.random.default_rng(0).normal(size=(2, 128))).astype(np.float32)
            descs /= np.linalg.norm(descs, axis=-1, keepdims=True)
            db.add_keypoints(i1, kpts)
            db.add_keypoints(i2, kpts)
            db.add_descriptors(i1, descs)
            db.add_descriptors(i2, descs)
            db.add_pose_prior(PosePrior(i1, np.array([1.0, 2.0, 3.0])))
            matches = np.array([[0, 0], [1, 1]], dtype=np.int32)
            db.add_matches(i1, i2, matches)
            tvg = TwoViewGeometry(
                config_type="CALIBRATED",
                E=np.eye(3),
                F=np.eye(3),
                H=np.eye(3),
                R=np.eye(3),
                t=np.array([1.0, 0.0, 0.0]),
                inlier_matches=matches,
                inlier_mask=np.ones(2, dtype=bool),
                num_inliers=2,
                homography_inliers=0,
                median_tri_angle_deg=15.0,
            )
            db.add_two_view_geometry(i1, i2, tvg)
            db.commit()

            # Read back and verify fidelity
            cams = db.read_cameras()
            assert cams[cid].model == "OPENCV_FISHEYE"
            np.testing.assert_allclose(cams[cid].params, cam1.params, atol=1e-12)
            kp_rd = db.read_keypoints(i1)
            np.testing.assert_allclose(kp_rd, kpts, atol=1e-5)
            d_rd = db.read_descriptors(i1)
            cos_sim = np.sum(d_rd * descs, axis=-1)
            assert np.all(cos_sim > 0.999)
            priors = db.read_pose_priors()
            np.testing.assert_allclose(priors[i1].position, [1.0, 2.0, 3.0])
            tvgs = db.read_all_two_view_geometries()
            assert (i1, i2) in tvgs and tvgs[(i1, i2)].num_inliers == 2

        with ColmapDatabase(db2_p) as db:
            cid = db.add_camera(Camera.from_default(1, 640, 480, "SIMPLE_RADIAL"))
            db.add_image("c.jpg", cid)
            db.commit()

        stats = merge_databases(db1_p, db2_p, merged_p)
        assert stats["cameras"] == 2
        assert stats["images"] == 3
        assert stats["matches"] == 1
        assert stats["two_view_geometries"] == 1

        with ColmapDatabase(merged_p) as db:
            db.clean("matches")
            assert db.stats()["matches"] == 0
            assert db.stats()["keypoints"] == 2


def test_bulk_feature_read_and_subset_queries(tmp_path):
    with ColmapDatabase(tmp_path / "scene.db") as db:
        db.add_camera(Camera.from_default(1, 160, 120), camera_id=1)
        for i in (1, 8, 30, 101):
            db.add_image(f"{i}.jpg", 1, i)
        db.add_keypoints(1, np.ones((2, 4)))
        db.add_keypoints(8, np.empty((0, 4)))
        db.add_descriptors(1, np.eye(2, 128, dtype=np.uint8))
        db.add_descriptors(30, -np.eye(3, 256, dtype=np.float32))
        traces = []
        db.conn.set_trace_callback(traces.append)
        feats = db.read_all_features()
        db.conn.set_trace_callback(None)
        assert len(traces) == 1
        for i in (1, 8, 30, 101):
            np.testing.assert_array_equal(feats[i].keypoints, db.read_keypoints(i))
            np.testing.assert_array_equal(feats[i].descriptors, db.read_descriptors(i))
        assert db.read_all_features(image_ids=[]) == {}
        db.conn.set_trace_callback(traces.append)
        subset = db.read_all_features(image_ids={1, 101}, include_descriptors=False)
        db.conn.set_trace_callback(None)
        assert set(subset) == {1, 101}
        assert "descriptors" not in traces[-1].lower()
        assert subset[1].descriptors.size == 0
        np.testing.assert_array_equal(subset[1].keypoints, feats[1].keypoints)


def test_missing_pose_roundtrip_and_merge(tmp_path):
    from pallax.io.model_tools import generate_synthetic_dataset
    from pallax.kernels.runtime import configure_jax_runtime

    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=3, num_points3d=40)
    with ColmapDatabase(tmp_path / "database.db") as db:
        db.conn.execute("UPDATE two_view_geometries SET qvec=NULL, tvec=NULL, H=NULL WHERE pair_id=?",
                        (image_ids_to_pair_id(2, 3),))
    with ColmapDatabase(tmp_path / "other.db"):
        pass
    merged = tmp_path / "merged.db"
    merge_databases(tmp_path / "database.db", tmp_path / "other.db", merged)
    with ColmapDatabase(merged, read_only=True) as db:
        pairs = db.read_all_two_view_geometries()
        assert pairs[1, 2].R is not None and pairs[1, 2].t is not None
        assert pairs[2, 3].R is None and pairs[2, 3].t is None and pairs[2, 3].H is None


def test_filtered_pair_read_handles_non_contiguous_ids(tmp_path):
    from pallax.io.model_tools import generate_synthetic_dataset
    from pallax.kernels.runtime import configure_jax_runtime

    configure_jax_runtime()
    generate_synthetic_dataset(tmp_path, num_images=4, num_points3d=40)
    with ColmapDatabase(tmp_path / "database.db", read_only=True) as db:
        ids = {1, 3, 4}
        pairs = db.read_all_two_view_geometries(image_ids=ids)
        assert set(pairs) == {(1, 3), (1, 4), (3, 4)}
        assert db.count_pairs(ids) == db.count_pairs(ids, verified=True) == 3
        assert db.count_pairs([]) == 0
        assert db.linked_image_ids() == {1, 2, 3, 4}
        assert set(db.read_all_matches(image_ids=ids)) == set(pairs)
        assert not db.read_all_two_view_geometries(image_ids=[])
        for pair, tvg in db.read_all_two_view_geometries().items():
            if pair in pairs:
                np.testing.assert_array_equal(pairs[pair].R, tvg.R)
                np.testing.assert_array_equal(pairs[pair].inlier_matches, tvg.inlier_matches)

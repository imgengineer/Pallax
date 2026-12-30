"""Tests for pure JAX-CUDA SIFT/RootSIFT extraction & GPU matching on T4."""

from __future__ import annotations

import cv2
import numpy as np

from pallax.config import MatchConfig, SiftConfig
from pallax.features import extract_sift_from_gray
from pallax.features.matching import match_descriptors


def _make_textured_image(h: int = 384, w: int = 512, seed: int = 0) -> np.ndarray:
    """Create a rich multi-scale textured grayscale image (blobs, checker patches, circles)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.5, dtype=np.float32)

    # Smooth multi-frequency texture
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img += 0.15 * np.sin(xx * 0.05) * np.cos(yy * 0.04)

    # Distinct blobs and corners at multiple scales
    for _ in range(80):
        cx = int(rng.integers(30, w - 30))
        cy = int(rng.integers(30, h - 30))
        rad = int(rng.integers(4, 18))
        val = float(rng.choice([0.05, 0.95]))
        cv2.circle(img, (cx, cy), rad, val, -1, lineType=cv2.LINE_AA)
    for _ in range(35):
        x0 = int(rng.integers(20, w - 60))
        y0 = int(rng.integers(20, h - 60))
        bw = int(rng.integers(10, 36))
        bh = int(rng.integers(10, 36))
        val = float(rng.uniform(0.1, 0.9))
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), val, -1)

    img = cv2.GaussianBlur(img, (3, 3), 0.7)
    return np.clip(img, 0.0, 1.0)


def test_sift_rotation_and_scale_matching():
    img1 = _make_textured_image(384, 512, seed=42)
    h, w = img1.shape

    # Apply known 2D similarity transform (rotation + scale + translation)
    angle_deg = 23.0
    scale = 0.88
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, scale)
    M[0, 2] += 18.0
    M[1, 2] -= 12.0
    img2 = cv2.warpAffine(img1, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    cfg = SiftConfig(num_octaves=4, max_num_features=2048, root_sift=True)
    f1 = extract_sift_from_gray(img1, cfg)
    f2 = extract_sift_from_gray(img2, cfg)

    assert f1.keypoints.shape[0] > 150, f"Too few keypoints in img1: {f1.keypoints.shape[0]}"
    assert f2.keypoints.shape[0] > 150, f"Too few keypoints in img2: {f2.keypoints.shape[0]}"
    assert f1.descriptors.shape[1] == 128
    # Descriptors should be unit L2 norm
    norms = np.linalg.norm(f1.descriptors, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    matches = match_descriptors(f1.descriptors, f2.descriptors, MatchConfig(max_ratio=0.8))
    assert matches.shape[0] > 60, f"Too few matches under rotation+scale: {matches.shape[0]}"

    # Verify geometric accuracy of matched keypoints under known transform M
    pts1 = f1.keypoints[matches[:, 0], :2]
    pts2 = f2.keypoints[matches[:, 1], :2]
    pts1_h = np.concatenate([pts1, np.ones((pts1.shape[0], 1))], axis=-1)
    pts2_gt = (M @ pts1_h.T).T
    errs = np.linalg.norm(pts2 - pts2_gt, axis=-1)
    inlier_ratio = float(np.mean(errs < 3.0))
    median_err = float(np.median(errs))
    print(f"\nSIFT matches={matches.shape[0]}, inlier_ratio(<3px)={inlier_ratio:.3f}, median_err={median_err:.3f}px")
    assert inlier_ratio > 0.75, f"Low geometric inlier ratio: {inlier_ratio:.3f}"
    assert median_err < 1.5, f"Median keypoint localization error too large: {median_err:.3f}px"

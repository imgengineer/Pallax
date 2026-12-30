"""Tests for DSP-SIFT, masks, VocabTree GPU retrieval, spatial, transitive & guided matching."""

from __future__ import annotations

import cv2
import numpy as np

from pallax.config import MatchConfig, SiftConfig
from pallax.features import extract_sift_from_gray
from pallax.features.matching import (
    VocabTreeGPU,
    generate_image_pairs,
    guided_match_descriptors,
    match_descriptors,
    transitive_match_pairs,
)


def _textured_img(seed: int, h: int = 256, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 0.5, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img += 0.15 * np.sin(xx * 0.06 + seed) * np.cos(yy * 0.05)
    for _ in range(60):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        rad = int(rng.integers(4, 14))
        cv2.circle(img, (cx, cy), rad, float(rng.choice([0.05, 0.95])), -1, lineType=cv2.LINE_AA)
    return np.clip(cv2.GaussianBlur(img, (3, 3), 0.6), 0.0, 1.0)


def test_dsp_sift_and_binary_mask_and_guided_matching():
    img1 = _textured_img(10)
    h, w = img1.shape
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 18.0, 0.92)
    M[0, 2] += 10.0
    img2 = cv2.warpAffine(img1, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Test binary mask excludes left half
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:, w // 2 :] = 255
    cfg = SiftConfig(num_octaves=3, max_num_features=1024, domain_size_pooling=True, dsp_num_scales=4)
    f_masked = extract_sift_from_gray(img1, cfg, mask=mask)
    assert f_masked.keypoints.shape[0] > 30
    assert float(np.min(f_masked.keypoints[:, 0])) >= w // 2 - 2

    # Test DSP-SIFT matching + homography-guided matching
    f1 = extract_sift_from_gray(img1, cfg)
    f2 = extract_sift_from_gray(img2, cfg)
    raw = match_descriptors(f1.descriptors, f2.descriptors, MatchConfig(max_ratio=0.80))
    assert raw.shape[0] > 40

    H_gt = np.vstack([M, [0.0, 0.0, 1.0]])
    guided = guided_match_descriptors(
        f1.keypoints,
        f1.descriptors,
        f2.keypoints,
        f2.descriptors,
        H_gt,
        max_geom_error=3.0,
        use_homography=True,
        config=MatchConfig(max_ratio=0.90),
    )
    print(f"\nDSP-SIFT raw={raw.shape[0]}, H-guided={guided.shape[0]}")
    assert guided.shape[0] >= raw.shape[0]


def test_vocab_tree_spatial_sequential_and_transitive_matchers():
    # Create 2 distinct visual clusters (images 1..4 from scene A, 5..8 from scene B)
    base_a = _textured_img(101)
    base_b = _textured_img(202)
    h, w = base_a.shape
    cfg = SiftConfig(num_octaves=3, max_num_features=512)
    feats = {}
    for k in range(4):
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), (k - 1.5) * 4.0, 1.0)
        M[0, 2] += k * 4.0
        feats[k + 1] = extract_sift_from_gray(cv2.warpAffine(base_a, M, (w, h), borderMode=cv2.BORDER_REFLECT), cfg)
        feats[k + 5] = extract_sift_from_gray(cv2.warpAffine(base_b, M, (w, h), borderMode=cv2.BORDER_REFLECT), cfg)

    # 1. VocabTree GPU retrieval should cluster 1..4 together and 5..8 together!
    vt = VocabTreeGPU(num_words=64, num_iters=10, seed=0)
    vt.fit_and_index(feats)
    nbs_1 = vt.retrieve_for_image(1, num_neighbors=3)
    nbs_5 = vt.retrieve_for_image(5, num_neighbors=3)
    print(f"\nVocabTree top-3 for img1 (cluster A): {nbs_1}, for img5 (cluster B): {nbs_5}")
    assert sum(1 for x in nbs_1 if x in (2, 3, 4)) >= 2
    assert sum(1 for x in nbs_5 if x in (6, 7, 8)) >= 2

    # 2. Spatial matcher pairs nearby cameras only
    priors = {
        1: (np.array([0.0, 0.0, 0.0]), 1),
        2: (np.array([1.0, 0.0, 0.0]), 1),
        3: (np.array([2.0, 0.0, 0.0]), 1),
        4: (np.array([500.0, 0.0, 0.0]), 1),
    }
    sp_pairs = generate_image_pairs(
        [1, 2, 3, 4],
        config=MatchConfig(mode="spatial", spatial_max_num_neighbors=2, spatial_max_distance=10.0),
        pose_priors=priors,
    )
    assert (1, 2) in sp_pairs and (2, 3) in sp_pairs
    assert all(4 not in p for p in sp_pairs)

    # 3. Transitive matcher expands (1,2) + (2,3) -> (1,3)
    m12 = np.column_stack([np.arange(30), np.arange(30)]).astype(np.int32)
    m23 = np.column_stack([np.arange(30), np.arange(30)]).astype(np.int32)
    expanded = transitive_match_pairs({(1, 2): m12, (2, 3): m23}, min_shared_tracks=15)
    assert (1, 3) in expanded and expanded[(1, 3)].shape[0] == 30

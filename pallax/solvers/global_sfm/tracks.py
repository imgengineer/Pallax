"""Union-Find track construction, conflict-free extension & compact int32 CSR track storage."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from pallax.geometry.two_view import TwoViewGeometry

# ---------------------------------------------------------------------------
# Track Building, Selection & Multi-View GPU Triangulation
# ---------------------------------------------------------------------------


def _build_consistent_tracks(
    comp_ids: Set[int],
    edges: Dict[Tuple[int, int], TwoViewGeometry],
) -> List[Dict[int, int]]:
    """Build conflict-free multi-view tracks ordered by verified edge strength.

    Strongest pairs merge first and any single false match that would link two
    existing tracks sharing an image is skipped rather than destroying both tracks.
    """
    return _extend_tracks_conflict_free([], comp_ids, edges)


def _extend_tracks_conflict_free(
    base_tracks: List[Dict[int, int]],
    comp_ids: Set[int],
    extra_edges: Dict[Tuple[int, int], TwoViewGeometry],
) -> List[Dict[int, int]]:
    """Extend conflict-free base tracks with extra verified edges without corrupting existing tracks.

    Uses a flat ``int32`` keypoint-offset Union-Find with direct per-root track dicts so
    singleton merges allocate zero temporary sets and avoid 64-bit bigint dict hashing.
    """
    if not extra_edges:
        return base_tracks

    # Collect all image IDs and per-image max keypoint index to build flat compact node IDs
    all_imgs: Set[int] = set(comp_ids)
    for tr in base_tracks:
        all_imgs.update(tr.keys())
    if not all_imgs:
        return []

    img_list = sorted(all_imgs)
    img_to_loc = {iid: idx for idx, iid in enumerate(img_list)}
    n_imgs = len(img_list)
    max_kp = [-1] * n_imgs

    for tr in base_tracks:
        for iid, kidx in tr.items():
            loc = img_to_loc[iid]
            if kidx > max_kp[loc]:
                max_kp[loc] = int(kidx)

    # Process stronger verified edges first so clean planar/facade links merge ahead of weaker pairs
    sorted_edges = sorted(
        (
            (i, j, tvg)
            for (i, j), tvg in extra_edges.items()
            if i in comp_ids and j in comp_ids and i != j and tvg.inlier_matches.shape[0] > 0
        ),
        key=lambda item: int(item[2].num_inliers),
        reverse=True,
    )
    for i, j, tvg in sorted_edges:
        m = tvg.inlier_matches
        li = img_to_loc[i]
        lj = img_to_loc[j]
        mi = int(m[:, 0].max())
        mj = int(m[:, 1].max())
        if mi > max_kp[li]:
            max_kp[li] = mi
        if mj > max_kp[lj]:
            max_kp[lj] = mj

    offsets = [0] * n_imgs
    total_nodes = 0
    for loc in range(n_imgs):
        offsets[loc] = total_nodes
        if max_kp[loc] >= 0:
            total_nodes += max_kp[loc] + 1
    if total_nodes == 0:
        return []

    # parent[node] == -1 means untouched singleton; otherwise points toward root in comp_track
    parent = [-1] * total_nodes
    comp_track: Dict[int, Dict[int, int]] = {}

    for tr in base_tracks:
        if len(tr) < 2:
            continue
        it = iter(tr.items())
        i0, k0 = next(it)
        root = offsets[img_to_loc[i0]] + int(k0)
        parent[root] = root
        tr_copy: Dict[int, int] = {int(i0): int(k0)}
        for iid, kidx in it:
            ii = int(iid)
            kk = int(kidx)
            parent[offsets[img_to_loc[ii]] + kk] = root
            tr_copy[ii] = kk
        comp_track[root] = tr_copy

    for i, j, tvg in sorted_edges:
        ii = int(i)
        jj = int(j)
        off_i = offsets[img_to_loc[ii]]
        off_j = offsets[img_to_loc[jj]]
        for ki, kj in tvg.inlier_matches.tolist():
            na = off_i + ki
            nb = off_j + kj
            pa = parent[na]
            pb = parent[nb]

            if pa == -1:
                if pb == -1:
                    # Two untouched singletons -> create 2-view track directly
                    parent[na] = na
                    parent[nb] = na
                    comp_track[na] = {ii: ki, jj: kj}
                else:
                    # Singleton na + existing track rb
                    rb = pb
                    prb = parent[rb]
                    while prb != rb:
                        gp = parent[prb]
                        parent[rb] = gp
                        rb = gp
                        prb = parent[rb]
                    parent[nb] = rb
                    tr_b = comp_track[rb]
                    if ii not in tr_b:
                        parent[na] = rb
                        tr_b[ii] = ki
            elif pb == -1:
                # Existing track ra + singleton nb
                ra = pa
                pra = parent[ra]
                while pra != ra:
                    gp = parent[pra]
                    parent[ra] = gp
                    ra = gp
                    pra = parent[ra]
                parent[na] = ra
                tr_a = comp_track[ra]
                if jj not in tr_a:
                    parent[nb] = ra
                    tr_a[jj] = kj
            else:
                # Both already in tracks
                ra = pa
                pra = parent[ra]
                while pra != ra:
                    gp = parent[pra]
                    parent[ra] = gp
                    ra = gp
                    pra = parent[ra]
                parent[na] = ra

                rb = pb
                prb = parent[rb]
                while prb != rb:
                    gp = parent[prb]
                    parent[rb] = gp
                    rb = gp
                    prb = parent[rb]
                parent[nb] = rb

                if ra == rb:
                    continue
                tr_a = comp_track[ra]
                tr_b = comp_track[rb]
                if tr_a.keys().isdisjoint(tr_b):
                    if len(tr_a) < len(tr_b):
                        ra, rb = rb, ra
                        tr_a, tr_b = tr_b, tr_a
                    parent[rb] = ra
                    tr_a.update(tr_b)
                    del comp_track[rb]

    return [tr for tr in comp_track.values() if len(tr) >= 2]


@dataclass
class _TrackCSR:
    """Flat CSR track storage eliminating Python dict traversal in hot loops."""

    starts: np.ndarray    # int64[T + 1]
    obs_img: np.ndarray   # int32[M] local image index in [0, N)
    obs_kidx: np.ndarray  # int32[M] keypoint index in that image

    @property
    def num_tracks(self) -> int:
        return max(0, int(self.starts.shape[0]) - 1)

    @property
    def num_obs(self) -> int:
        return int(self.obs_img.shape[0])


def _empty_track_csr() -> _TrackCSR:
    return _TrackCSR(
        np.zeros((1,), dtype=np.int64),
        np.zeros((0,), dtype=np.int32),
        np.zeros((0,), dtype=np.int32),
    )


def _tracks_to_csr(
    tracks: List[Dict[int, int]],
    id_to_idx: Dict[int, int],
) -> _TrackCSR:
    """Pack ``list[dict[image_id, kidx]]`` into sorted-by-image-id CSR arrays."""
    t_num = len(tracks)
    if t_num == 0:
        return _empty_track_csr()
    starts = np.zeros((t_num + 1,), dtype=np.int64)
    obs_i_l: List[int] = []
    obs_k_l: List[int] = []
    for ti, tr in enumerate(tracks):
        items = sorted((id_to_idx[iid], kidx) for iid, kidx in tr.items())
        for img_i, kidx in items:
            obs_i_l.append(img_i)
            obs_k_l.append(kidx)
        starts[ti + 1] = len(obs_i_l)
    return _TrackCSR(
        starts=starts,
        obs_img=np.asarray(obs_i_l, dtype=np.int32),
        obs_kidx=np.asarray(obs_k_l, dtype=np.int32),
    )


def _csr_to_tracks(
    csr: _TrackCSR,
    comp_ids: Sequence[int],
) -> List[Dict[int, int]]:
    """Convert ``_TrackCSR`` back to Python dicts (only on rare weak-camera relocalization)."""
    t_num = csr.num_tracks
    if t_num == 0:
        return []
    starts = csr.starts
    oi_l = csr.obs_img.tolist()
    ok_l = csr.obs_kidx.tolist()
    return [
        {int(comp_ids[oi_l[m]]): int(ok_l[m]) for m in range(int(starts[t]), int(starts[t + 1]))}
        for t in range(t_num)
    ]


def _select_positioning_tracks(
    tracks: List[Dict[int, int]],
    comp_ids: Sequence[int],
    max_tracks: int,
) -> List[Dict[int, int]]:
    """Select up to ``max_tracks`` longest, camera-balanced tracks for Joint Positioning."""
    if len(tracks) <= max_tracks:
        return tracks
    # Sort descending by track length so multi-view tracks (len >= 3) anchor global scale first
    order = sorted(range(len(tracks)), key=lambda i: len(tracks[i]), reverse=True)
    # First ensure every camera has balanced representation, then fill remaining quota by length
    min_per_cam = max(32, max_tracks // max(len(comp_ids), 1))
    cam_counts: Dict[int, int] = defaultdict(int)
    chosen_idx: List[int] = []
    chosen_set: Set[int] = set()

    for idx in order:
        if len(chosen_idx) >= max_tracks:
            break
        tr = tracks[idx]
        if any(cam_counts[iid] < min_per_cam for iid in tr):
            chosen_idx.append(idx)
            chosen_set.add(idx)
            for iid in tr:
                cam_counts[iid] += 1

    if len(chosen_idx) < max_tracks:
        for idx in order:
            if len(chosen_idx) >= max_tracks:
                break
            if idx not in chosen_set:
                chosen_idx.append(idx)
                chosen_set.add(idx)

    return [tracks[i] for i in chosen_idx]

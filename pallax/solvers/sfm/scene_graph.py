"""Contiguous 3D point storage and verified two-view correspondence graph for SfM."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pallax.geometry.two_view import TwoViewGeometry


class _ContiguousPointDict(dict):
    """``dict[int, np.ndarray]`` mirrored into a growable ``(cap, 3)`` float64 buffer.

    Preserves 100% ``dict`` semantics (including direct external mutations like
    ``mapper.pts3d_xyz[pid] = xyz``) while enabling C-speed vectorized gathers
    ``pts3d_xyz.gather(pids_arr)`` across hundreds of thousands of candidates.
    """

    def __init__(self, initial_cap: int = 8192) -> None:
        super().__init__()
        self._buf = np.zeros((max(int(initial_cap), 64), 3), dtype=np.float64)

    def _ensure_cap(self, pid: int) -> None:
        if pid >= self._buf.shape[0]:
            new_cap = self._buf.shape[0]
            while new_cap <= pid:
                new_cap *= 2
            new_buf = np.zeros((new_cap, 3), dtype=np.float64)
            new_buf[: self._buf.shape[0]] = self._buf
            self._buf = new_buf

    def __setitem__(self, pid: int, xyz: np.ndarray) -> None:
        arr = np.asarray(xyz, dtype=np.float64)
        if pid >= 0:
            self._ensure_cap(pid)
            self._buf[pid] = arr
        super().__setitem__(pid, arr)

    def update(self, *args, **kwargs) -> None:
        if args:
            other = args[0]
            items = other.items() if hasattr(other, "items") else other
            for k, v in items:
                self[k] = v
        for k, v in kwargs.items():
            self[k] = v

    def gather(self, pids: np.ndarray) -> np.ndarray:
        return self._buf[pids]

    def batch_update(self, pids: np.ndarray, xyzs: np.ndarray) -> None:
        if pids.size == 0:
            return
        # Single contiguous copy + C-level dict.update avoids per-point array copies & bytecode loops
        arr = np.array(xyzs, dtype=np.float64, copy=True)
        max_p = int(np.max(pids))
        if max_p >= 0:
            self._ensure_cap(max_p)
            self._buf[pids] = arr
        super().update(zip(pids.tolist(), arr))


class SceneGraph:
    """Verified two-view correspondence graph (COLMAP CorrespondenceGraph)."""

    def __init__(
        self,
        two_view_geoms: Dict[Tuple[int, int], TwoViewGeometry],
    ) -> None:
        self.pairs: Dict[Tuple[int, int], TwoViewGeometry] = {}
        self.neighbors: Dict[int, Set[int]] = defaultdict(set)
        self._num_corrs: Dict[int, int] = defaultdict(int)
        # Lazy corrs[img_i][kp_i] -> List[(img_j, kp_j)]; hot paths use _get_edge_flat / num_correspondences
        self._corrs: Optional[Dict[int, Dict[int, List[Tuple[int, int]]]]] = None

        for (i, j), tvg in two_view_geoms.items():
            self.pairs[i, j] = tvg
            self.neighbors[i].add(j)
            self.neighbors[j].add(i)
            n_m = int(tvg.inlier_matches.shape[0])
            if n_m > 0:
                self._num_corrs[i] += n_m
                self._num_corrs[j] += n_m

    def num_correspondences(self, img_id: int) -> int:
        """Return total verified two-view inlier correspondences incident to ``img_id``."""
        return self._num_corrs.get(img_id, 0)

    @property
    def corrs(self) -> Dict[int, Dict[int, List[Tuple[int, int]]]]:
        """Lazily materialized per-keypoint correspondence adjacency ``corrs[img_i][kp_i]``."""
        if self._corrs is None:
            corrs_map: Dict[int, Dict[int, List[Tuple[int, int]]]] = defaultdict(
                lambda: defaultdict(list)
            )
            by_img: Dict[int, List[Tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
            for (i, j), tvg in self.pairs.items():
                m = tvg.inlier_matches
                if m.shape[0] > 0:
                    by_img[i].append((j, m[:, 0], m[:, 1]))
                    by_img[j].append((i, m[:, 1], m[:, 0]))
            for img_id, parts in by_img.items():
                k_self = np.concatenate([p[1] for p in parts])
                k_nb = np.concatenate([p[2] for p in parts])
                img_nb = np.concatenate(
                    [np.full(p[1].shape[0], p[0], dtype=np.int32) for p in parts]
                )
                order = np.argsort(k_self, kind="stable")
                ks_s = k_self[order]
                split_idx = np.nonzero(ks_s[1:] != ks_s[:-1])[0] + 1
                starts = np.empty(split_idx.size + 1, dtype=np.intp)
                starts[0] = 0
                starts[1:] = split_idx
                ends = np.empty(split_idx.size + 1, dtype=np.intp)
                ends[:-1] = split_idx
                ends[-1] = ks_s.size
                pairs_flat = list(zip(img_nb[order].tolist(), k_nb[order].tolist()))
                corrs_map[img_id] = defaultdict(
                    list,
                    zip(
                        ks_s[starts].tolist(),
                        (pairs_flat[s:e] for s, e in zip(starts.tolist(), ends.tolist())),
                    ),
                )
            self._corrs = corrs_map
        return self._corrs

    @corrs.setter
    def corrs(self, value: Dict[int, Dict[int, List[Tuple[int, int]]]]) -> None:
        self._corrs = value

    def get_pair(self, i: int, j: int) -> Tuple[Optional[TwoViewGeometry], bool]:
        """Return ``(tvg, flipped)`` where ``flipped=True`` if stored as ``(j, i)``."""
        if (i, j) in self.pairs:
            return self.pairs[(i, j)], False
        if (j, i) in self.pairs:
            return self.pairs[(j, i)], True
        return None, False

    def get_pair_matches(self, i: int, j: int) -> np.ndarray:
        """Return ``(K, 2)`` inlier matches ordered as ``[kp_in_i, kp_in_j]``."""
        tvg, flipped = self.get_pair(i, j)
        if tvg is None:
            return np.zeros((0, 2), dtype=np.int32)
        return tvg.inlier_matches[:, ::-1] if flipped else tvg.inlier_matches

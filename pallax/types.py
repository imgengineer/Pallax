"""Registered immutable JAX PyTree containers for geometry, solvers, MVS, and meshing.

Every state dataclass in this module is registered via
``@jax.tree_util.register_dataclass`` and frozen (``@dataclass(frozen=True)``) so
it passes natively through ``jax.jit``, ``jax.vmap``, ``jax.grad``,
``jax.lax.while_loop``, ``jax.lax.scan``, and ``jax.sharding`` without fragile
positional tuple unpacking.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np


def x64_context(enabled: bool = True) -> AbstractContextManager[None]:
    """Return a scoped ``jax.enable_x64(True)`` context when ``enabled`` is True, else ``nullcontext()``.

    Prevents temporary FP64 geometry/BA calls from leaking global ``jax_enable_x64``
    state into downstream FP32 workloads.
    """
    return jax.enable_x64(True) if enabled else nullcontext()


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Sim3Transform:
    """Registered JAX PyTree for 3D similarity transform ``X' = scale * R @ X + t``."""

    scale: jax.Array  # (...) scalar or batched positive scale
    R: jax.Array      # (..., 3, 3) SO(3) rotation
    t: jax.Array      # (..., 3) translation

    def apply_points(self, pts: jax.Array) -> jax.Array:
        """Transform world points ``(..., 3)`` via ``scale * R @ pts + t``."""
        s = jnp.asarray(self.scale)[..., None]
        return s * jnp.einsum("...ij,...j->...i", self.R, pts) + self.t

    def apply_poses(self, poses: "PoseState") -> "PoseState":
        """Transform world-to-camera poses under world-frame ``X' = s R X + t``."""
        Rt = jnp.swapaxes(self.R, -1, -2)
        R_new = jnp.matmul(poses.Rs, Rt)
        s = jnp.asarray(self.scale, dtype=poses.ts.dtype)[..., None]
        t_new = s * poses.ts - jnp.einsum("...ij,...j->...i", R_new, self.t)
        return PoseState(Rs=R_new, ts=t_new)

    def compose(self, other: "Sim3Transform") -> "Sim3Transform":
        """Compose ``self o other``: ``s = s1*s2, R = R1@R2, t = s1*(R1@t2) + t1``."""
        s = self.scale * other.scale
        R = jnp.matmul(self.R, other.R)
        t = jnp.asarray(self.scale)[..., None] * jnp.einsum("...ij,...j->...i", self.R, other.t) + self.t
        return Sim3Transform(scale=s, R=R, t=t)

    def inverse(self) -> "Sim3Transform":
        """Invert Sim(3) transform with double-where AD-safe division."""
        s = jnp.asarray(self.scale)
        ok = jnp.abs(s) > 1e-12
        inv_s = jnp.where(ok, 1.0 / jnp.where(ok, s, 1.0), 1.0)
        Rt = jnp.swapaxes(self.R, -1, -2)
        t_inv = -inv_s[..., None] * jnp.einsum("...ij,...j->...i", Rt, self.t)
        return Sim3Transform(scale=inv_s, R=Rt, t=t_inv)

    def replace(self, **changes: Any) -> "Sim3Transform":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PoseState:
    """Batched world-to-camera SE(3) poses ``X_cam = R @ X_world + t``."""

    Rs: jax.Array  # (..., 3, 3)
    ts: jax.Array  # (..., 3)

    def camera_centers(self) -> jax.Array:
        """Return camera centers ``C = -R^T @ t`` in world coordinates."""
        return -jnp.einsum("...ji,...j->...i", self.Rs, self.ts)

    def transform(self, pts: jax.Array) -> jax.Array:
        """Transform world points ``(..., 3)`` into camera coordinates."""
        return jnp.einsum("...ij,...j->...i", self.Rs, pts) + self.ts

    def compose(self, other: "PoseState") -> "PoseState":
        """Compose ``self o other``: ``R = R1 @ R2``, ``t = R1 @ t2 + t1``."""
        R = jnp.matmul(self.Rs, other.Rs)
        t = jnp.einsum("...ij,...j->...i", self.Rs, other.ts) + self.ts
        return PoseState(Rs=R, ts=t)

    def inverse(self) -> "PoseState":
        """Invert SE(3) poses: ``(R^T, -R^T t)``."""
        Rt = jnp.swapaxes(self.Rs, -1, -2)
        return PoseState(Rs=Rt, ts=-jnp.einsum("...ij,...j->...i", Rt, self.ts))

    def relative_to(self, other: "PoseState") -> "PoseState":
        """Return relative pose ``other o self^-1`` mapping camera coords of ``self`` into ``other``."""
        return other.compose(self.inverse())

    def apply_sim3(
        self,
        scale: jax.Array | float,
        R_align: jax.Array,
        t_align: jax.Array,
    ) -> "PoseState":
        """Transform poses under world-frame Sim(3) ``X' = scale * R_align @ X + t_align``."""
        sim3 = Sim3Transform(
            scale=jnp.asarray(scale, dtype=self.Rs.dtype),
            R=jnp.asarray(R_align, dtype=self.Rs.dtype),
            t=jnp.asarray(t_align, dtype=self.ts.dtype),
        )
        return sim3.apply_poses(self)

    @classmethod
    def from_qvec_tvec(cls, qvecs: jax.Array, tvecs: jax.Array) -> "PoseState":
        """Construct a ``PoseState`` from Hamilton quaternions ``(..., 4)`` and translations ``(..., 3)``."""
        from pallax.geometry.se3 import qvec_to_rotmat

        return cls(Rs=qvec_to_rotmat(qvecs), ts=jnp.asarray(tvecs))

    def __len__(self) -> int:
        if self.Rs.ndim < 3:
            raise TypeError("len() of unbatched PoseState")
        return int(self.Rs.shape[0])

    def __getitem__(self, idx: Any) -> "PoseState":
        return PoseState(Rs=self.Rs[idx], ts=self.ts[idx])

    def replace(self, **changes: Any) -> "PoseState":
        return replace(self, **changes)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("keypoints", "descriptors", "responses", "valid_mask"),
    meta_fields=("width", "height"),
)
@dataclass(frozen=True)
class FeatureSet:
    """Registered JAX PyTree representation of extracted local features (single or batched)."""

    keypoints: jax.Array    # (..., K, 4) float32 [x, y, scale, ori]
    descriptors: jax.Array  # (..., K, D) float32
    responses: jax.Array    # (..., K) float32
    valid_mask: jax.Array   # (..., K) bool
    width: int = 0
    height: int = 0

    def replace(self, **changes: Any) -> "FeatureSet":
        return replace(self, **changes)

    @classmethod
    def from_image_features(
        cls,
        feat: Any,
        *,
        pad_to: Optional[int] = None,
    ) -> "FeatureSet":
        """Pack a host ``ImageFeatures`` object into an on-device ``FeatureSet`` PyTree."""
        kpts = np.asarray(feat.keypoints, dtype=np.float32)
        descs = np.asarray(feat.descriptors, dtype=np.float32)
        resps = np.asarray(feat.responses, dtype=np.float32)
        n = int(kpts.shape[0])
        desc_dim = int(descs.shape[1]) if descs.ndim == 2 else 0
        if pad_to is not None and int(pad_to) > n:
            p = int(pad_to)
            k_pad = np.zeros((p, kpts.shape[1] if kpts.ndim == 2 else 4), dtype=np.float32)
            d_pad = np.zeros((p, desc_dim), dtype=np.float32)
            r_pad = np.zeros((p,), dtype=np.float32)
            m_pad = np.zeros((p,), dtype=bool)
            if n > 0:
                k_pad[:n] = kpts
                d_pad[:n] = descs
                r_pad[:n] = resps
                m_pad[:n] = True
            kpts, descs, resps, mask = k_pad, d_pad, r_pad, m_pad
        else:
            mask = np.ones((n,), dtype=bool)
        k_j, d_j, r_j, m_j = jax.device_put((kpts, descs, resps, mask))
        return cls(
            keypoints=k_j,
            descriptors=d_j,
            responses=r_j,
            valid_mask=m_j,
            width=int(feat.width),
            height=int(feat.height),
        )

    def to_image_features(self) -> Any:
        """Convert an unbatched ``FeatureSet`` PyTree back to host ``ImageFeatures``."""
        from pallax.features.sift import ImageFeatures

        k_h, d_h, r_h, m_h = jax.device_get(
            (self.keypoints, self.descriptors, self.responses, self.valid_mask)
        )
        m_np = np.asarray(m_h, dtype=bool)
        k_np = np.asarray(k_h, dtype=np.float32)
        d_np = np.asarray(d_h, dtype=np.float32)
        r_np = np.asarray(r_h, dtype=np.float32)
        if not bool(np.all(m_np)):
            k_np = k_np[m_np]
            d_np = d_np[m_np]
            r_np = r_np[m_np]
        return ImageFeatures(
            keypoints=k_np,
            descriptors=d_np,
            responses=r_np,
            width=int(self.width),
            height=int(self.height),
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MatchSet:
    """Registered JAX PyTree representation of matched keypoint index pairs."""

    indices: jax.Array     # (..., M, 2) int32
    scores: jax.Array      # (..., M) float32
    valid_mask: jax.Array  # (..., M) bool

    def replace(self, **changes: Any) -> "MatchSet":
        return replace(self, **changes)

    @classmethod
    def from_numpy(
        cls,
        matches: np.ndarray,
        *,
        scores: Optional[np.ndarray] = None,
        pad_to: Optional[int] = None,
    ) -> "MatchSet":
        """Pack host ``(M, 2)`` match indices into an on-device ``MatchSet`` PyTree."""
        idx_arr = np.asarray(matches, dtype=np.int32).reshape(-1, 2)
        m = int(idx_arr.shape[0])
        sc_arr = (
            np.asarray(scores, dtype=np.float32).reshape(m)
            if scores is not None
            else np.ones((m,), dtype=np.float32)
        )
        if pad_to is not None and int(pad_to) > m:
            p = int(pad_to)
            i_pad = np.zeros((p, 2), dtype=np.int32)
            s_pad = np.zeros((p,), dtype=np.float32)
            v_pad = np.zeros((p,), dtype=bool)
            if m > 0:
                i_pad[:m] = idx_arr
                s_pad[:m] = sc_arr
                v_pad[:m] = True
            idx_arr, sc_arr, mask = i_pad, s_pad, v_pad
        else:
            mask = np.ones((m,), dtype=bool)
        i_j, s_j, v_j = jax.device_put((idx_arr, sc_arr, mask))
        return cls(indices=i_j, scores=s_j, valid_mask=v_j)

    def to_numpy(self) -> np.ndarray:
        """Convert an unbatched ``MatchSet`` PyTree back to compact ``(M_valid, 2)`` int32 NumPy array."""
        i_h, v_h = jax.device_get((self.indices, self.valid_mask))
        idx_np = np.asarray(i_h, dtype=np.int32)
        v_np = np.asarray(v_h, dtype=bool)
        return idx_np[v_np] if not bool(np.all(v_np)) else idx_np


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SceneState:
    """Pure-JAX array representation of a sparse 3D scene for jit/vmap/grad & BA.

    Bridges cleanly to and from COLMAP-style ``Reconstruction`` objects without
    coupling core JAX optimization to SQLite or Python dicts.
    """

    Rs: jax.Array           # (N_img, 3, 3)
    ts: jax.Array           # (N_img, 3)
    points3d: jax.Array     # (N_pts, 3)
    cam_unified: jax.Array  # (N_cam, UNIFIED_DIM)
    img_cam_idx: jax.Array  # (N_img,) int32
    obs_img: jax.Array      # (M,) int32
    obs_cam: jax.Array      # (M,) int32
    obs_pt: jax.Array       # (M,) int32
    obs_xy: jax.Array       # (M, 2)
    obs_mask: jax.Array     # (M,)

    @property
    def poses(self) -> PoseState:
        return PoseState(Rs=self.Rs, ts=self.ts)

    def project_observations(self) -> Tuple[jax.Array, jax.Array]:
        """Differentiably project all observations, returning ``(proj_xy (M, 2), depths (M,))``."""
        from pallax.geometry.camera import project_cam_points
        from pallax.geometry.se3 import se3_transform

        pts_cam = se3_transform(self.Rs[self.obs_img], self.ts[self.obs_img], self.points3d[self.obs_pt])
        proj = project_cam_points(pts_cam, self.cam_unified[self.obs_cam])
        return proj, pts_cam[:, 2]

    def reprojection_errors(self) -> Tuple[jax.Array, jax.Array]:
        """Differentiably compute AD-safe Euclidean reprojection errors ``(errs (M,), depths (M,))``."""
        from pallax.geometry.se3 import safe_norm

        proj, depths = self.project_observations()
        errs = safe_norm(proj - self.obs_xy, axis=-1) * self.obs_mask
        return errs, depths

    def replace(self, **changes: Any) -> "SceneState":
        return replace(self, **changes)

    @classmethod
    def from_reconstruction(
        cls,
        rec: Any,
        *,
        dtype: Any = None,
    ) -> Tuple["SceneState", Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        """Pack a ``Reconstruction`` into a pure-JAX ``SceneState`` plus ID mappings.

        Returns ``(scene_state, image_ids, point_ids, camera_ids)``.
        Explicit ``dtype="float64"`` / ``np.float64`` is preserved via scoped
        ``x64_context(True)`` without mutating global ``jax_enable_x64``.
        """
        if dtype is None:
            want_x64 = bool(jax.config.jax_enable_x64)
            np_dtype = np.float64 if want_x64 else np.float32
        else:
            np_dtype = np.dtype(dtype)
            want_x64 = np_dtype == np.float64

        (
            Rs,
            ts,
            pts,
            cam_u,
            img_cam_idx,
            obs_img,
            obs_cam,
            obs_pt,
            obs_xy,
            img_ids,
            pt_ids,
            cam_ids,
        ) = pack_reconstruction_arrays(rec, dtype=np_dtype)
        obs_mask = np.ones((obs_img.shape[0],), dtype=np_dtype)

        with x64_context(want_x64):
            (
                Rs_j,
                ts_j,
                pts_j,
                cam_u_j,
                img_cam_j,
                obs_img_j,
                obs_cam_j,
                obs_pt_j,
                obs_xy_j,
                obs_mask_j,
            ) = jax.device_put(
                (Rs, ts, pts, cam_u, img_cam_idx, obs_img, obs_cam, obs_pt, obs_xy, obs_mask)
            )
        state = cls(
            Rs=Rs_j,
            ts=ts_j,
            points3d=pts_j,
            cam_unified=cam_u_j,
            img_cam_idx=img_cam_j,
            obs_img=obs_img_j,
            obs_cam=obs_cam_j,
            obs_pt=obs_pt_j,
            obs_xy=obs_xy_j,
            obs_mask=obs_mask_j,
        )
        return state, img_ids, pt_ids, cam_ids

    def to_reconstruction(
        self,
        template: Any,
        img_ids: Sequence[int],
        pt_ids: Sequence[int],
        cam_ids: Sequence[int],
        *,
        point_errors: Optional[np.ndarray | jax.Array] = None,
    ) -> Any:
        """Unpack this ``SceneState`` back into a COLMAP ``Reconstruction`` using ``template`` metadata."""
        if isinstance(point_errors, jax.Array):
            Rs_h, ts_h, pts_h, cam_u_h, err_h = jax.device_get(
                (self.Rs, self.ts, self.points3d, self.cam_unified, point_errors)
            )
            pt_errs_np: Optional[np.ndarray] = np.asarray(err_h, dtype=np.float64)
        else:
            Rs_h, ts_h, pts_h, cam_u_h = jax.device_get(
                (self.Rs, self.ts, self.points3d, self.cam_unified)
            )
            pt_errs_np = np.asarray(point_errors, dtype=np.float64) if point_errors is not None else None
        return unpack_reconstruction_arrays(
            template,
            np.asarray(Rs_h, dtype=np.float64),
            np.asarray(ts_h, dtype=np.float64),
            np.asarray(pts_h, dtype=np.float64),
            np.asarray(cam_u_h, dtype=np.float64),
            img_ids,
            pt_ids,
            cam_ids,
            point_errors=pt_errs_np,
        )


def pack_reconstruction_arrays(
    rec: Any,
    *,
    dtype: Any = np.float64,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Tuple[int, ...],
    Tuple[int, ...],
    Tuple[int, ...],
]:
    """Pack a ``Reconstruction`` into dense host NumPy arrays via vectorized C gathers (zero GPU round-trips)."""
    from pallax.geometry.camera import UNIFIED_DIM
    from pallax.geometry.se3 import qvec_to_rotmat_np

    np_dtype = np.dtype(dtype)
    img_ids = tuple(sorted(rec.images.keys()))
    pt_ids = tuple(sorted(rec.points3D.keys()))
    cam_ids = tuple(sorted(rec.cameras.keys()))
    cam_to_idx = {cid: i for i, cid in enumerate(cam_ids)}

    n_img = len(img_ids)
    n_pts = len(pt_ids)
    img_objs = [rec.images[i] for i in img_ids]
    pt_objs = [rec.points3D[p] for p in pt_ids]

    if n_img > 0:
        qvecs = np.stack([im.qvec for im in img_objs], axis=0)
        Rs = qvec_to_rotmat_np(qvecs).astype(np_dtype, copy=False)
        ts = np.stack([im.tvec for im in img_objs], axis=0).astype(np_dtype, copy=False)
        img_cam_idx = np.fromiter(
            (cam_to_idx[im.camera_id] for im in img_objs), dtype=np.int32, count=n_img
        )
    else:
        Rs = np.zeros((0, 3, 3), dtype=np_dtype)
        ts = np.zeros((0, 3), dtype=np_dtype)
        img_cam_idx = np.zeros((0,), dtype=np.int32)

    pts = (
        np.stack([p.xyz for p in pt_objs], axis=0).astype(np_dtype, copy=False)
        if n_pts > 0
        else np.zeros((0, 3), dtype=np_dtype)
    )
    cam_u = (
        np.stack([rec.cameras[c].to_unified() for c in cam_ids], axis=0).astype(np_dtype, copy=False)
        if cam_ids
        else np.zeros((0, UNIFIED_DIM), dtype=np_dtype)
    )

    if n_img == 0 or n_pts == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        return Rs, ts, pts, cam_u, img_cam_idx, empty_i, empty_i.copy(), empty_i.copy(), np.zeros((0, 2), dtype=np_dtype), img_ids, pt_ids, cam_ids

    track_lens = np.fromiter(
        (min(len(p.image_ids), len(p.point2D_idxs)) for p in pt_objs),
        dtype=np.int64,
        count=n_pts,
    )
    total_raw = int(track_lens.sum())
    if total_raw == 0:
        empty_i = np.zeros((0,), dtype=np.int32)
        return Rs, ts, pts, cam_u, img_cam_idx, empty_i, empty_i.copy(), empty_i.copy(), np.zeros((0, 2), dtype=np_dtype), img_ids, pt_ids, cam_ids

    raw_iids = np.concatenate(
        [np.asarray(p.image_ids[:tl], dtype=np.int64) for p, tl in zip(pt_objs, track_lens.tolist()) if tl > 0]
    )
    raw_kidxs = np.concatenate(
        [np.asarray(p.point2D_idxs[:tl], dtype=np.int64) for p, tl in zip(pt_objs, track_lens.tolist()) if tl > 0]
    )
    raw_pt = np.repeat(np.arange(n_pts, dtype=np.int32), track_lens)

    img_ids_arr = np.asarray(img_ids, dtype=np.int64)
    pos = np.searchsorted(img_ids_arr, raw_iids)
    in_range = pos < n_img
    pos_safe = np.where(in_range, pos, 0)
    valid_img = in_range & (img_ids_arr[pos_safe] == raw_iids)

    kp_counts = np.fromiter((int(im.xys.shape[0]) for im in img_objs), dtype=np.int64, count=n_img)
    kp_offsets = np.empty(n_img, dtype=np.int64)
    kp_offsets[0] = 0
    if n_img > 1:
        np.cumsum(kp_counts[:-1], out=kp_offsets[1:])

    valid_kp = valid_img & (raw_kidxs >= 0) & (raw_kidxs < kp_counts[pos_safe])
    obs_img = pos_safe[valid_kp].astype(np.int32, copy=False)
    obs_cam = img_cam_idx[obs_img]
    obs_pt = raw_pt[valid_kp]
    valid_kidxs = raw_kidxs[valid_kp]

    if obs_img.size > 0:
        all_xys = np.concatenate(
            [np.asarray(im.xys, dtype=np_dtype).reshape(-1, 2) for im in img_objs if im.xys.shape[0] > 0],
            axis=0,
        )
        obs_xy = np.ascontiguousarray(all_xys[kp_offsets[obs_img] + valid_kidxs], dtype=np_dtype)
    else:
        obs_xy = np.zeros((0, 2), dtype=np_dtype)

    return Rs, ts, pts, cam_u, img_cam_idx, obs_img, obs_cam, obs_pt, obs_xy, img_ids, pt_ids, cam_ids


def unpack_reconstruction_arrays(
    template: Any,
    Rs: np.ndarray,
    ts: np.ndarray,
    pts3d: np.ndarray,
    cam_unified: np.ndarray,
    img_ids: Sequence[int],
    pt_ids: Sequence[int],
    cam_ids: Sequence[int],
    *,
    point_errors: Optional[np.ndarray] = None,
) -> Any:
    """Rebuild a ``Reconstruction`` from dense refined host arrays plus ``template`` metadata."""
    from pallax.geometry.camera import Camera
    from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np

    Rs_arr = np.asarray(Rs, dtype=np.float64)
    ts_arr = np.asarray(ts, dtype=np.float64)
    pts_arr = np.asarray(pts3d, dtype=np.float64)
    cam_u_arr = np.asarray(cam_unified, dtype=np.float64)

    new_cams = {}
    for k, cid in enumerate(cam_ids):
        orig_cam = template.cameras[cid]
        new_cams[cid] = Camera.from_unified(
            cid,
            orig_cam.model,
            orig_cam.width,
            orig_cam.height,
            cam_u_arr[k],
            prior_focal_length=orig_cam.prior_focal_length,
        )

    n_img = len(img_ids)
    qvecs = None
    if n_img > 0:
        try:
            cand = rotmat_to_qvec_np(Rs_arr)
            if cand.shape == (n_img, 4):
                qvecs = cand
        except Exception:
            qvecs = None

    new_imgs = {}
    for k, iid in enumerate(img_ids):
        orig_img = template.images[iid]
        qv = qvecs[k].copy() if qvecs is not None else rotmat_to_qvec_np(Rs_arr[k])
        new_imgs[iid] = RegisteredImage(
            image_id=iid,
            name=orig_img.name,
            camera_id=orig_img.camera_id,
            qvec=qv,
            tvec=ts_arr[k].copy(),
            xys=orig_img.xys.copy(),
            point3D_ids=orig_img.point3D_ids.copy(),
        )

    new_pts = {}
    for k, pid in enumerate(pt_ids):
        orig_pt = template.points3D[pid]
        err_val = (
            float(point_errors[k])
            if (point_errors is not None and np.isfinite(point_errors[k]))
            else orig_pt.error
        )
        new_pts[pid] = Point3D(
            point3D_id=pid,
            xyz=pts_arr[k].copy(),
            rgb=orig_pt.rgb.copy(),
            error=err_val,
            image_ids=orig_pt.image_ids.copy(),
            point2D_idxs=orig_pt.point2D_idxs.copy(),
        )

    return Reconstruction(cameras=new_cams, images=new_imgs, points3D=new_pts)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PCGState:
    """Registered JAX PyTree state for Preconditioned Conjugate Gradient loops."""

    k: jax.Array
    x: jax.Array
    r: jax.Array
    z: jax.Array
    p: jax.Array
    rz: jax.Array

    def replace(self, **changes: Any) -> "PCGState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LMInnerState:
    """Registered JAX PyTree state for inner Levenberg-Marquardt damping trials."""

    trial: jax.Array
    Rs: jax.Array
    ts: jax.Array
    pts: jax.Array
    cam_u: jax.Array
    r: jax.Array
    w: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    nu: jax.Array
    aux: jax.Array
    accepted: jax.Array
    converged: jax.Array

    def replace(self, **changes: Any) -> "LMInnerState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class BAOuterState:
    """Registered JAX PyTree state for outer Bundle Adjustment LM loops (CERES & CASPAR)."""

    it: jax.Array
    Rs: jax.Array
    ts: jax.Array
    pts: jax.Array
    cam_u: jax.Array
    r: jax.Array
    w: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    nu: jax.Array
    aux: jax.Array
    done: jax.Array

    def replace(self, **changes: Any) -> "BAOuterState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RigBAState:
    """Registered JAX PyTree state for Multi-Camera Rig Bundle Adjustment outer LM loop."""

    it: jax.Array
    frame_Rs: jax.Array
    frame_ts: jax.Array
    sensor_Rs: jax.Array
    sensor_ts: jax.Array
    pts: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    done: jax.Array

    def replace(self, **changes: Any) -> "RigBAState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RigLMInnerState:
    """Registered JAX PyTree state for Multi-Camera Rig BA inner LM damping trials."""

    trial: jax.Array
    frame_Rs: jax.Array
    frame_ts: jax.Array
    sensor_Rs: jax.Array
    sensor_ts: jax.Array
    pts: jax.Array
    cost: jax.Array
    rmse: jax.Array
    lam: jax.Array
    accepted: jax.Array
    converged: jax.Array

    def replace(self, **changes: Any) -> "RigLMInnerState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class RotAvgLMState:
    """Registered JAX PyTree state for Global Rotation Averaging IRLS/LM loop."""

    it: jax.Array
    Rs: jax.Array
    lam: jax.Array
    eff_step: jax.Array

    def replace(self, **changes: Any) -> "RotAvgLMState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GlobalPosLMState:
    """Registered JAX PyTree state for Joint Global Positioning LM loop."""

    it: jax.Array
    C: jax.Array
    X: jax.Array
    scales: jax.Array
    lam: jax.Array
    small_cnt: jax.Array
    stalled: jax.Array

    def replace(self, **changes: Any) -> "GlobalPosLMState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class HomographyLMState:
    """Registered JAX PyTree state for outer 8-DoF Soft-L1 Homography LM loop."""

    H: jax.Array
    res: jax.Array
    sq: jax.Array
    cost: jax.Array
    lam: jax.Array
    done: jax.Array

    def replace(self, **changes: Any) -> "HomographyLMState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class HomographyTrialState:
    """Registered JAX PyTree state for inner Homography LM damping trials."""

    H: jax.Array
    res: jax.Array
    sq: jax.Array
    cost: jax.Array
    lam: jax.Array
    accepted: jax.Array
    step_small: jax.Array

    def replace(self, **changes: Any) -> "HomographyTrialState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PnPLMState:
    """Registered JAX PyTree state for 6-DoF Huber-weighted PnP LM refinement loop."""

    R: jax.Array
    t: jax.Array
    lam: jax.Array

    def replace(self, **changes: Any) -> "PnPLMState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SampsonLMState:
    """Registered JAX PyTree state for 5-DoF Sampson relative-pose LM refinement loop."""

    R: jax.Array
    t: jax.Array
    lam: jax.Array

    def replace(self, **changes: Any) -> "SampsonLMState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TwoViewRansacState:
    """Registered JAX PyTree carry for adaptive multi-round two-view RANSAC loops."""

    model: jax.Array
    inliers: jax.Array
    best_cost: jax.Array
    num_inliers: jax.Array
    done_iters: jax.Array
    rng_key: jax.Array

    def replace(self, **changes: Any) -> "TwoViewRansacState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SiftRefineState:
    """Registered JAX PyTree state for 3D Taylor subpixel SIFT extremum refinement."""

    s: jax.Array
    y: jax.Array
    x: jax.Array
    dx: jax.Array
    dy: jax.Array
    ds: jax.Array
    ok: jax.Array

    def replace(self, **changes: Any) -> "SiftRefineState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PatchMatchState:
    """Registered JAX PyTree state for PatchMatch MVS red-black iteration loops."""

    depth: jax.Array   # (..., H, W) float32; red-black packed (2, H, W_half) in MVS
    normal: jax.Array  # (..., H, W, 3) float32; red-black packed (2, H, W_half, 3) in MVS
    cost: jax.Array    # (..., H, W) float32; red-black packed (2, H, W_half) in MVS
    rng_key: jax.Array

    def replace(self, **changes: Any) -> "PatchMatchState":
        return replace(self, **changes)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PoissonPCGState:
    """Registered JAX PyTree state for Screened Poisson 3D FFT PCG loop."""

    k: jax.Array
    x: jax.Array
    r: jax.Array
    p: jax.Array
    rz: jax.Array

    def replace(self, **changes: Any) -> "PoissonPCGState":
        return replace(self, **changes)


__all__ = [
    "BAOuterState",
    "FeatureSet",
    "GlobalPosLMState",
    "HomographyLMState",
    "HomographyTrialState",
    "LMInnerState",
    "MatchSet",
    "PCGState",
    "PatchMatchState",
    "PnPLMState",
    "PoissonPCGState",
    "PoseState",
    "RigBAState",
    "RigLMInnerState",
    "RotAvgLMState",
    "SampsonLMState",
    "SceneState",
    "SiftRefineState",
    "Sim3Transform",
    "TwoViewRansacState",
    "pack_reconstruction_arrays",
    "unpack_reconstruction_arrays",
    "x64_context",
]

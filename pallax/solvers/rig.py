"""Multi-camera rigid rig configuration, database persistence, and GPU Rig Bundle Adjustment.

Matches official COLMAP ``rig_configurator`` and ``rig_bundle_adjuster``:
  - Parses & exports official COLMAP ``rig_config.json`` (both 3.x ``rel_qvec``/``rel_tvec``
    and 4.x ``cam_from_rig`` schemas).
  - Groups synchronized multi-camera frames by image prefix + frame suffix.
  - Estimates initial sensor-from-rig extrinsics from an existing sparse reconstruction
    when not provided in the rig config.
  - Runs GPU Sparse Schur-Complement Rig BA (``run_rig_bundle_adjustment``) optimizing
    shared rig-frame poses, sensor extrinsics, and 3D scene points jointly.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pallax.solvers.bundle_adjustment import run_rig_bundle_adjustment
from pallax.geometry.camera import Camera
from pallax.config import BAConfig
from pallax.io.database import ColmapDatabase, RigSensorRecord
from pallax.geometry.se3 import qvec_to_rotmat_np
from pallax.io.colmap import Point3D, Reconstruction, RegisteredImage, rotmat_to_qvec_np


@dataclass
class RigCameraSpec:
    """One camera sensor mounted on a rigid multi-camera rig."""

    camera_id: int
    image_prefix: str
    rel_R: np.ndarray  # (3, 3) float64: sensor_from_rig rotation (X_cam = rel_R @ X_rig + rel_t)
    rel_t: np.ndarray  # (3,) float64: sensor_from_rig translation
    has_extrinsics: bool = True


@dataclass
class RigSpec:
    """Rigid multi-camera rig definition (one reference camera + mounted sensors)."""

    ref_camera_id: int
    cameras: List[RigCameraSpec]
    rig_id: int = 1

    def sensor_by_camera_id(self, camera_id: int) -> Optional[RigCameraSpec]:
        for c in self.cameras:
            if c.camera_id == camera_id:
                return c
        return None


def load_rig_config_json(path: str | Path) -> List[RigSpec]:
    """Load official COLMAP ``rig_config.json`` (3.x or 4.x format) into ``List[RigSpec]``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]
    rigs: List[RigSpec] = []
    for idx, entry in enumerate(raw):
        ref_cid = int(entry.get("ref_camera_id", entry.get("ref_sensor_id", 1)))
        cams: List[RigCameraSpec] = []
        for c_ent in entry.get("cameras", []):
            cid = int(c_ent["camera_id"])
            prefix = str(c_ent.get("image_prefix", ""))
            q_raw = c_ent.get("rel_qvec", c_ent.get("cam_from_rig_rotation", None))
            t_raw = c_ent.get("rel_tvec", c_ent.get("cam_from_rig_translation", None))
            if cid == ref_cid and q_raw is None and t_raw is None:
                rel_R = np.eye(3, dtype=np.float64)
                rel_t = np.zeros(3, dtype=np.float64)
                has_ext = True
            elif q_raw is not None and t_raw is not None:
                q_arr = np.asarray(q_raw, dtype=np.float64).reshape(4)
                q_arr = q_arr / max(float(np.linalg.norm(q_arr)), 1e-12)
                rel_R = qvec_to_rotmat_np(q_arr)
                rel_t = np.asarray(t_raw, dtype=np.float64).reshape(3)
                has_ext = True
            else:
                rel_R = np.eye(3, dtype=np.float64)
                rel_t = np.zeros(3, dtype=np.float64)
                has_ext = False
            cams.append(RigCameraSpec(cid, prefix, rel_R, rel_t, has_extrinsics=has_ext))
        rigs.append(RigSpec(ref_camera_id=ref_cid, cameras=cams, rig_id=idx + 1))
    return rigs


def save_rig_config_json(rigs: List[RigSpec], path: str | Path) -> Path:
    """Save ``List[RigSpec]`` in official COLMAP ``rig_config.json`` format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for rig in rigs:
        cams_json = []
        for c in rig.cameras:
            q = rotmat_to_qvec_np(c.rel_R)
            cams_json.append(
                {
                    "camera_id": int(c.camera_id),
                    "image_prefix": c.image_prefix,
                    "rel_qvec": [float(v) for v in q],
                    "rel_tvec": [float(v) for v in c.rel_t],
                }
            )
        payload.append({"ref_camera_id": int(rig.ref_camera_id), "cameras": cams_json})
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def group_rig_frames(
    images_info: Dict[int, Tuple[str, int]],
    rigs: List[RigSpec],
) -> Tuple[Dict[int, Tuple[int, int, str]], Dict[Tuple[int, str], Dict[int, int]]]:
    """Map images to synchronized rig frames.

    Parameters
    ----------
    images_info : ``{image_id: (image_name, camera_id)}``
    rigs : ``List[RigSpec]``

    Returns
    -------
    img_to_rig : ``{image_id: (rig_idx, sensor_idx, frame_key)}``
    frames : ``{(rig_idx, frame_key): {sensor_idx: image_id}}``
    """
    img_to_rig: Dict[int, Tuple[int, int, str]] = {}
    frames: Dict[Tuple[int, str], Dict[int, int]] = defaultdict(dict)

    # Sort explicit prefixes longest-first so "cam10/" always matches before "cam1/".
    prefix_matchers: List[Tuple[int, int, int, str, int]] = []
    fallback_matchers: List[Tuple[int, int, int]] = []
    for r_idx, rig in enumerate(rigs):
        for s_idx, c_spec in enumerate(rig.cameras):
            if c_spec.image_prefix:
                prefix_matchers.append(
                    (-len(c_spec.image_prefix), r_idx, s_idx, c_spec.image_prefix, c_spec.camera_id)
                )
            else:
                fallback_matchers.append((r_idx, s_idx, c_spec.camera_id))
    prefix_matchers.sort()

    for iid, (name, cid) in sorted(images_info.items()):
        matched = False
        # Prefer exact (prefix + camera_id) match first, then prefix-only match.
        for require_cam_match in (True, False):
            for _neg_len, r_idx, s_idx, prefix, spec_cid in prefix_matchers:
                if not name.startswith(prefix):
                    continue
                if require_cam_match and spec_cid != cid:
                    continue
                frame_key = name[len(prefix) :]
                if s_idx in frames[(r_idx, frame_key)]:
                    continue
                img_to_rig[iid] = (r_idx, s_idx, frame_key)
                frames[(r_idx, frame_key)][s_idx] = iid
                matched = True
                break
            if matched:
                break
        if not matched:
            # Fallback match by camera_id + basename when no explicit prefix is configured
            for r_idx, s_idx, spec_cid in fallback_matchers:
                if spec_cid == cid:
                    frame_key = Path(name).name
                    if s_idx in frames[(r_idx, frame_key)]:
                        continue
                    img_to_rig[iid] = (r_idx, s_idx, frame_key)
                    frames[(r_idx, frame_key)][s_idx] = iid
                    matched = True
                    break
    return img_to_rig, frames


def estimate_rig_metric_scale(
    camera_centers: Dict[int, np.ndarray],
    frames: Dict[Tuple[int, str], Dict[int, int]],
    rigs: List[RigSpec],
) -> Optional[float]:
    """Estimate median metric scale factor ``d_rig / d_rec`` across calibrated intra-frame rig baselines."""
    scale_ratios: List[float] = []
    for (r_idx, _fkey), smap in frames.items():
        rig = rigs[r_idx]
        s_items = [(s_i, iid) for s_i, iid in sorted(smap.items()) if iid in camera_centers]
        if len(s_items) < 2:
            continue
        for a_i in range(len(s_items)):
            sa, iida = s_items[a_i]
            spec_a = rig.cameras[sa]
            if not spec_a.has_extrinsics:
                continue
            Ca_rig = -spec_a.rel_R.T @ spec_a.rel_t
            Ca_rec = camera_centers[iida]
            for b_i in range(a_i + 1, len(s_items)):
                sb, iidb = s_items[b_i]
                spec_b = rig.cameras[sb]
                if not spec_b.has_extrinsics:
                    continue
                Cb_rig = -spec_b.rel_R.T @ spec_b.rel_t
                d_metric = float(np.linalg.norm(Cb_rig - Ca_rig))
                d_rec = float(np.linalg.norm(camera_centers[iidb] - Ca_rec))
                if d_metric > 1e-6 and d_rec > 1e-6:
                    scale_ratios.append(d_metric / d_rec)
    if not scale_ratios:
        return None
    s_med = float(np.median(scale_ratios))
    if not (np.isfinite(s_med) and s_med > 1e-6):
        return None
    return s_med


def estimate_rig_extrinsics_from_reconstruction(
    rec: Reconstruction,
    rigs: List[RigSpec],
) -> List[RigSpec]:
    """Estimate missing ``cam_from_rig`` extrinsics by averaging over shared rig frames in ``rec``."""
    images_info = {iid: (img.name, img.camera_id) for iid, img in rec.images.items()}
    _img_to_rig, frames = group_rig_frames(images_info, rigs)

    updated_rigs: List[RigSpec] = []
    for r_idx, rig in enumerate(rigs):
        if not rig.cameras:
            updated_rigs.append(RigSpec(rig.ref_camera_id, [], rig_id=rig.rig_id))
            continue
        ref_s_idx: Optional[int] = None
        for s_idx, cs in enumerate(rig.cameras):
            if cs.camera_id == rig.ref_camera_id:
                ref_s_idx = s_idx
                break
        if ref_s_idx is None:
            raise ValueError(
                f"Rig {rig.rig_id}: ref_camera_id={rig.ref_camera_id} not found in rig cameras "
                f"{[c.camera_id for c in rig.cameras]}"
            )
        ref_spec = rig.cameras[ref_s_idx]
        ref_has_non_id = ref_spec.has_extrinsics and (
            not np.allclose(ref_spec.rel_R, np.eye(3), atol=1e-9)
            or not np.allclose(ref_spec.rel_t, np.zeros(3), atol=1e-9)
        )

        new_cams: List[RigCameraSpec] = []
        for s_idx, cs in enumerate(rig.cameras):
            if s_idx == ref_s_idx:
                new_cams.append(
                    RigCameraSpec(cs.camera_id, cs.image_prefix, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), True)
                )
                continue
            if cs.has_extrinsics:
                if ref_has_non_id:
                    # Express calibrated sibling relative to ref sensor frame:
                    # X_cam = R_s X_rig + t_s, X_ref = R_ref X_rig + t_ref
                    # => X_cam = (R_s R_ref^T) X_ref + (t_s - R_s R_ref^T t_ref)
                    rel_R_n = cs.rel_R @ ref_spec.rel_R.T
                    rel_t_n = cs.rel_t - rel_R_n @ ref_spec.rel_t
                else:
                    rel_R_n = cs.rel_R.copy()
                    rel_t_n = cs.rel_t.copy()
                new_cams.append(
                    RigCameraSpec(cs.camera_id, cs.image_prefix, rel_R_n, rel_t_n, True)
                )
                continue

            Rs_obs, ts_obs = [], []
            for (rf_idx, _fkey), sensor_map in frames.items():
                if rf_idx != r_idx:
                    continue
                if ref_s_idx in sensor_map and s_idx in sensor_map:
                    img_ref = rec.images[sensor_map[ref_s_idx]]
                    img_cur = rec.images[sensor_map[s_idx]]
                    R_ref, t_ref = img_ref.R(), img_ref.tvec
                    R_cur, t_cur = img_cur.R(), img_cur.tvec
                    # X_cur = R_s @ (R_ref @ X_w + t_ref) + t_s => R_s = R_cur @ R_ref^T, t_s = t_cur - R_s @ t_ref
                    R_s = R_cur @ R_ref.T
                    t_s = t_cur - R_s @ t_ref
                    if np.all(np.isfinite(R_s)) and np.all(np.isfinite(t_s)):
                        Rs_obs.append(R_s)
                        ts_obs.append(t_s)

            if Rs_obs:
                # Project mean rotation onto SO(3) via SVD + median translation
                R_mean = np.mean(np.stack(Rs_obs, axis=0), axis=0)
                U, _, Vt = np.linalg.svd(R_mean)
                R_est = U @ Vt
                if np.linalg.det(R_est) < 0:
                    U[:, 2] *= -1.0
                    R_est = U @ Vt
                t_est = np.median(np.stack(ts_obs, axis=0), axis=0)
                new_cams.append(RigCameraSpec(cs.camera_id, cs.image_prefix, R_est, t_est, True))
            else:
                new_cams.append(RigCameraSpec(cs.camera_id, cs.image_prefix, cs.rel_R.copy(), cs.rel_t.copy(), False))
        updated_rigs.append(RigSpec(rig.ref_camera_id, new_cams, rig_id=rig.rig_id))
    return updated_rigs


def configure_database_rigs(
    db_path: str | Path,
    rigs: List[RigSpec],
    reconstruction: Optional[Reconstruction] = None,
) -> List[RigSpec]:
    """COLMAP ``rig_configurator``: write rig sensor extrinsics into ``database.db``."""
    resolved = estimate_rig_extrinsics_from_reconstruction(reconstruction, rigs) if reconstruction is not None else rigs
    with ColmapDatabase(db_path) as db:
        db.clear_rigs()
        for rig in resolved:
            recs = [
                RigSensorRecord(
                    sensor_id=c.camera_id,
                    qvec=rotmat_to_qvec_np(c.rel_R),
                    tvec=c.rel_t.copy(),
                )
                for c in rig.cameras
            ]
            db.add_rig(rig.ref_camera_id, recs, rig_id=rig.rig_id)
        db.commit()
    return resolved


def run_rig_bundle_adjustment_on_reconstruction(
    rec: Reconstruction,
    rigs: List[RigSpec],
    refine_extrinsics: bool = True,
    config: Optional[BAConfig] = None,
) -> Tuple[Reconstruction, List[RigSpec]]:
    """COLMAP ``rig_bundle_adjuster``: optimize multi-camera rig frames, extrinsics, and 3D points on GPU."""
    resolved_rigs = estimate_rig_extrinsics_from_reconstruction(rec, rigs)
    images_info = {iid: (img.name, img.camera_id) for iid, img in rec.images.items()}
    _img_to_rig, frames = group_rig_frames(images_info, resolved_rigs)

    out = Reconstruction(
        cameras={
            cid: Camera(c.camera_id, c.model, c.width, c.height, c.params.copy(), c.prior_focal_length)
            for cid, c in rec.cameras.items()
        },
        images={
            iid: RegisteredImage(
                img.image_id,
                img.name,
                img.camera_id,
                img.qvec.copy(),
                img.tvec.copy(),
                img.xys.copy(),
                img.point3D_ids.copy(),
            )
            for iid, img in rec.images.items()
        },
        points3D={
            pid: Point3D(
                pt.point3D_id,
                pt.xyz.copy(),
                pt.rgb.copy(),
                pt.error,
                pt.image_ids.copy(),
                pt.point2D_idxs.copy(),
            )
            for pid, pt in rec.points3D.items()
        },
    )

    refined_rigs: List[RigSpec] = []
    for r_idx, rig in enumerate(resolved_rigs):
        if not rig.cameras:
            refined_rigs.append(rig)
            continue

        ref_s_idx: Optional[int] = None
        for s_idx, cs in enumerate(rig.cameras):
            if cs.camera_id == rig.ref_camera_id:
                ref_s_idx = s_idx
                break
        if ref_s_idx is None:
            refined_rigs.append(rig)
            continue

        # Only include sensors that have valid extrinsics so unestimated sensors are never
        # forced to identity or used to invert frame poses.
        est_sensors = {s_idx for s_idx, cs in enumerate(rig.cameras) if cs.has_extrinsics}
        rig_frames: List[Tuple[str, Dict[int, int]]] = []
        for (rf_i, fkey), smap in sorted(frames.items()):
            if rf_i != r_idx:
                continue
            valid_smap = {s_i: iid for s_i, iid in smap.items() if s_i in est_sensors}
            if valid_smap:
                rig_frames.append((fkey, valid_smap))
        if len(rig_frames) < 2:
            refined_rigs.append(rig)
            continue

        sensor_Rs = np.stack([c.rel_R for c in rig.cameras], axis=0)
        sensor_ts = np.stack([c.rel_t for c in rig.cameras], axis=0)

        # Infer initial rig frame pose (R_f, t_f) per synchronized timestamp
        F = len(rig_frames)
        frame_Rs = np.zeros((F, 3, 3), dtype=np.float64)
        frame_ts = np.zeros((F, 3), dtype=np.float64)
        img_to_fs: Dict[int, Tuple[int, int]] = {}
        for f_idx, (_fkey, smap) in enumerate(rig_frames):
            # Prefer reference sensor; otherwise invert a calibrated sensor via its extrinsics
            if ref_s_idx in smap:
                img_r = out.images[smap[ref_s_idx]]
                frame_Rs[f_idx] = img_r.R()
                frame_ts[f_idx] = img_r.tvec.copy()
            else:
                s0, iid0 = next(iter(sorted(smap.items())))
                img0 = out.images[iid0]
                R_s, t_s = sensor_Rs[s0], sensor_ts[s0]
                # R_0 = R_s @ R_f => R_f = R_s^T @ R_0; t_0 = R_s @ t_f + t_s => t_f = R_s^T @ (t_0 - t_s)
                frame_Rs[f_idx] = R_s.T @ img0.R()
                frame_ts[f_idx] = R_s.T @ (img0.tvec - t_s)
            for s_idx, iid in smap.items():
                img_to_fs[iid] = (f_idx, s_idx)

        # Pack observations belonging to this rig (and track whether each point is rig-exclusive)
        pt_ids = sorted(out.points3D.keys())
        used_pids: List[int] = []
        used_pid_rig_only: List[bool] = []
        obs_f, obs_s, obs_c, obs_p, obs_xy = [], [], [], [], []
        cam_ids = sorted(out.cameras.keys())
        cam_to_idx = {cid: k for k, cid in enumerate(cam_ids)}
        cam_list = [out.cameras[cid] for cid in cam_ids]

        for pid in pt_ids:
            pt = out.points3D[pid]
            if not np.all(np.isfinite(pt.xyz)):
                continue
            rig_obs = [
                (int(iid), int(kidx))
                for iid, kidx in zip(pt.image_ids, pt.point2D_idxs)
                if int(iid) in img_to_fs and 0 <= int(kidx) < out.images[int(iid)].xys.shape[0]
            ]
            if len(rig_obs) < 2:
                continue
            has_non_rig = any(int(iid) not in img_to_fs for iid in pt.image_ids)
            p_i = len(used_pids)
            used_pids.append(pid)
            used_pid_rig_only.append(not has_non_rig)
            for iid, kidx in rig_obs:
                fi, si = img_to_fs[iid]
                obs_f.append(fi)
                obs_s.append(si)
                obs_c.append(cam_to_idx[out.images[iid].camera_id])
                obs_p.append(p_i)
                obs_xy.append(out.images[iid].xys[kidx])

        if len(used_pids) < 4:
            refined_rigs.append(rig)
            continue

        pts_init = np.stack([out.points3D[pid].xyz for pid in used_pids], axis=0)
        res = run_rig_bundle_adjustment(
            frame_Rs,
            frame_ts,
            sensor_Rs,
            sensor_ts,
            pts_init,
            cam_list,
            np.array(obs_f, dtype=np.int32),
            np.array(obs_s, dtype=np.int32),
            np.array(obs_c, dtype=np.int32),
            np.array(obs_p, dtype=np.int32),
            np.asarray(obs_xy, dtype=np.float64),
            refine_sensor_extrinsics=refine_extrinsics,
            ref_sensor_idx=ref_s_idx,
            config=config or BAConfig(max_iterations=30),
        )

        if not (
            np.all(np.isfinite(res.frame_Rs))
            and np.all(np.isfinite(res.frame_ts))
            and np.all(np.isfinite(res.sensor_Rs))
            and np.all(np.isfinite(res.sensor_ts))
            and np.all(np.isfinite(res.pts3d))
        ):
            refined_rigs.append(rig)
            continue

        # Write refined rig poses & 3D points back into Reconstruction
        for iid, (fi, si) in img_to_fs.items():
            R_cam = res.sensor_Rs[si] @ res.frame_Rs[fi]
            t_cam = res.sensor_Rs[si] @ res.frame_ts[fi] + res.sensor_ts[si]
            out.images[iid].qvec = rotmat_to_qvec_np(R_cam)
            out.images[iid].tvec = t_cam.copy()
        all_images_in_rig = len(img_to_fs) == len(out.images)
        for p_i, pid in enumerate(used_pids):
            if all_images_in_rig or used_pid_rig_only[p_i]:
                out.points3D[pid].xyz = res.pts3d[p_i].copy()

        new_cams = [
            RigCameraSpec(
                c.camera_id,
                c.image_prefix,
                res.sensor_Rs[si].copy() if c.has_extrinsics else c.rel_R.copy(),
                res.sensor_ts[si].copy() if c.has_extrinsics else c.rel_t.copy(),
                c.has_extrinsics,
            )
            for si, c in enumerate(rig.cameras)
        ]
        refined_rigs.append(RigSpec(rig.ref_camera_id, new_cams, rig_id=rig.rig_id))

    return out, refined_rigs

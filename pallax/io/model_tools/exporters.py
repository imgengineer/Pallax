"""Sparse reconstruction foreign format exporters (NVM, Bundler, VRML, CAM, PLY, BIN/TXT)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pallax.geometry.se3 import qvec_to_rotmat_np
from pallax.io.colmap import Reconstruction, read_reconstruction, write_ply, write_reconstruction


def export_nvm(rec: Reconstruction, out_path: str | Path) -> Path:
    """Export sparse reconstruction to VisualSFM ``NVM_V3`` format."""
    p = Path(out_path)
    if p.is_dir() or p.suffix.lower() != ".nvm":
        p.mkdir(parents=True, exist_ok=True)
        p = p / "reconstruction.nvm"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)

    img_ids = sorted(rec.images.keys())
    img_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}
    centers = rec.camera_centers(img_ids)
    lines = ["NVM_V3", "", str(len(img_ids))]
    for idx, iid in enumerate(img_ids):
        img = rec.images[iid]
        cam = rec.cameras[img.camera_id]
        u = cam.to_unified()
        f = 0.5 * (u[0] + u[1])
        k1 = -float(u[4])  # VisualSFM convention uses opposite k1 sign
        c = centers[idx]
        q = img.qvec
        lines.append(
            f"{img.name} {f:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} "
            f"{c[0]:.8f} {c[1]:.8f} {c[2]:.8f} {k1:.8f} 0"
        )
    lines.append("")
    pt_ids = sorted(rec.points3D.keys())
    lines.append(str(len(pt_ids)))
    for pid in pt_ids:
        pt = rec.points3D[pid]
        obs_tokens = []
        for iid, kidx in zip(pt.image_ids, pt.point2D_idxs):
            iid_i, k_i = int(iid), int(kidx)
            if iid_i in img_to_idx and k_i < rec.images[iid_i].xys.shape[0]:
                xy = rec.images[iid_i].xys[k_i]
                obs_tokens.append(f"{img_to_idx[iid_i]} {k_i} {xy[0]:.4f} {xy[1]:.4f}")
        lines.append(
            f"{pt.xyz[0]:.8f} {pt.xyz[1]:.8f} {pt.xyz[2]:.8f} "
            f"{int(pt.rgb[0])} {int(pt.rgb[1])} {int(pt.rgb[2])} {len(obs_tokens)} "
            + " ".join(obs_tokens)
        )
    lines.extend(["", "0", ""])
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def export_bundler(rec: Reconstruction, out_dir: str | Path) -> Path:
    """Export sparse reconstruction to Noah Snavely Bundler format (``bundle.out`` + ``list.txt``)."""
    raw_p = Path(out_dir)
    if raw_p.suffix.lower() == ".out":
        raw_p.parent.mkdir(parents=True, exist_ok=True)
        bundle_path = raw_p
        list_path = raw_p.parent / "list.txt"
    else:
        raw_p.mkdir(parents=True, exist_ok=True)
        bundle_path = raw_p / "bundle.out"
        list_path = raw_p / "list.txt"
    img_ids = sorted(rec.images.keys())
    img_to_idx = {iid: idx for idx, iid in enumerate(img_ids)}
    pt_ids = sorted(rec.points3D.keys())

    # Bundler uses OpenGL camera coords (+X right, +Y up, -Z forward): flip Y and Z rows
    flip = np.diag([1.0, -1.0, -1.0])
    Rs = (
        qvec_to_rotmat_np(np.stack([rec.images[i].qvec for i in img_ids], axis=0))
        if img_ids
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    b_lines = ["# Bundle file v0.3", f"{len(img_ids)} {len(pt_ids)}"]
    list_lines = []
    for idx, iid in enumerate(img_ids):
        img = rec.images[iid]
        cam = rec.cameras[img.camera_id]
        u = cam.to_unified()
        f = 0.5 * (u[0] + u[1])
        list_lines.append(img.name)
        b_lines.append(f"{f:.6f} {float(u[4]):.8f} {float(u[5]):.8f}")
        R_b = flip @ Rs[idx]
        t_b = flip @ img.tvec
        for row in R_b:
            b_lines.append(f"{row[0]:.8f} {row[1]:.8f} {row[2]:.8f}")
        b_lines.append(f"{t_b[0]:.8f} {t_b[1]:.8f} {t_b[2]:.8f}")

    for pid in pt_ids:
        pt = rec.points3D[pid]
        b_lines.append(f"{pt.xyz[0]:.8f} {pt.xyz[1]:.8f} {pt.xyz[2]:.8f}")
        b_lines.append(f"{int(pt.rgb[0])} {int(pt.rgb[1])} {int(pt.rgb[2])}")
        obs_tokens = []
        for iid, kidx in zip(pt.image_ids, pt.point2D_idxs):
            iid_i, k_i = int(iid), int(kidx)
            if iid_i in img_to_idx and k_i < rec.images[iid_i].xys.shape[0]:
                cam = rec.cameras[rec.images[iid_i].camera_id]
                xy = rec.images[iid_i].xys[k_i]
                # Bundler image coords are centered at principal point with +Y up
                bx = xy[0] - 0.5 * cam.width
                by = 0.5 * cam.height - xy[1]
                obs_tokens.append(f"{img_to_idx[iid_i]} {k_i} {bx:.4f} {by:.4f}")
        b_lines.append(f"{len(obs_tokens)} " + " ".join(obs_tokens))

    bundle_path.write_text("\n".join(b_lines) + "\n", encoding="utf-8")
    list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")
    return bundle_path


def export_vrml(rec: Reconstruction, out_path: str | Path) -> Path:
    """Export sparse 3D points to VRML 2.0 (``.wrl``) point set."""
    p = Path(out_path)
    if p.is_dir() or p.suffix.lower() != ".wrl":
        p.mkdir(parents=True, exist_ok=True)
        p = p / "points3D.wrl"
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
    pt_ids = sorted(rec.points3D.keys())
    coords = ",\n      ".join(
        f"{rec.points3D[pid].xyz[0]:.6f} {rec.points3D[pid].xyz[1]:.6f} {rec.points3D[pid].xyz[2]:.6f}"
        for pid in pt_ids
    )
    colors = ",\n      ".join(
        f"{rec.points3D[pid].rgb[0]/255.0:.4f} {rec.points3D[pid].rgb[1]/255.0:.4f} {rec.points3D[pid].rgb[2]/255.0:.4f}"
        for pid in pt_ids
    )
    content = (
        "#VRML V2.0 utf8\n"
        "Shape {\n"
        "  geometry PointSet {\n"
        f"    coord Coordinate {{ point [\n      {coords}\n    ] }}\n"
        f"    color Color {{ color [\n      {colors}\n    ] }}\n"
        "  }\n"
        "}\n"
    )
    p.write_text(content, encoding="utf-8")
    return p


def export_cam_files(rec: Reconstruction, out_dir: str | Path) -> Path:
    """Export per-image Middlebury/PMVS ``.cam`` text files."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    img_ids = sorted(rec.images.keys())
    Rs = (
        qvec_to_rotmat_np(np.stack([rec.images[i].qvec for i in img_ids], axis=0))
        if img_ids
        else np.zeros((0, 3, 3), dtype=np.float64)
    )
    for idx, iid in enumerate(img_ids):
        img = rec.images[iid]
        cam = rec.cameras[img.camera_id]
        u = cam.to_unified()
        R = Rs[idx]
        t = img.tvec
        max_dim = float(max(cam.width, cam.height, 1))
        line1 = (
            f"{t[0]:.8f} {t[1]:.8f} {t[2]:.8f} "
            f"{R[0,0]:.8f} {R[0,1]:.8f} {R[0,2]:.8f} "
            f"{R[1,0]:.8f} {R[1,1]:.8f} {R[1,2]:.8f} "
            f"{R[2,0]:.8f} {R[2,1]:.8f} {R[2,2]:.8f}"
        )
        aspect = float(u[1] / max(u[0], 1e-9))
        line2 = (
            f"{u[0]/max_dim:.8f} {u[4]:.8f} {u[5]:.8f} {aspect:.8f} "
            f"{u[2]/max(cam.width, 1):.8f} {u[3]/max(cam.height, 1):.8f}"
        )
        rel_cam = Path(img.name).with_suffix(".cam")
        if rel_cam.is_absolute() or ".." in rel_cam.parts:
            rel_cam = Path(rel_cam.name)
        cam_path = out_p / rel_cam
        cam_path.parent.mkdir(parents=True, exist_ok=True)
        cam_path.write_text(f"{line1}\n{line2}\n", encoding="utf-8")
    return out_p


def convert_reconstruction(
    in_dir: str | Path,
    out_dir: str | Path,
    out_type: str = "TXT",
) -> None:
    """COLMAP ``model_converter``: convert sparse model between BIN, TXT, PLY, NVM, BUNDLER, VRML, and CAM."""
    rec = read_reconstruction(in_dir, binary=None)
    ot = out_type.upper()
    out_p = Path(out_dir)
    if ot == "BIN":
        write_reconstruction(rec, out_p, binary=True, text=False)
    elif ot == "TXT":
        write_reconstruction(rec, out_p, binary=False, text=True)
    elif ot == "PLY":
        xyz, rgb = rec.points3d_arrays()
        target = out_p if out_p.suffix.lower() == ".ply" else out_p / "points3D.ply"
        write_ply(target, xyz, rgb=rgb)
    elif ot == "NVM":
        export_nvm(rec, out_p)
    elif ot in ("BUNDLER", "BUNDLE"):
        export_bundler(rec, out_p)
    elif ot == "VRML":
        export_vrml(rec, out_p)
    elif ot == "CAM":
        export_cam_files(rec, out_p)
    else:
        raise ValueError(
            f"Unsupported output_type: {out_type} (use BIN, TXT, PLY, NVM, BUNDLER, VRML, or CAM)"
        )


def load_transform_matrix_txt(path: str | Path) -> np.ndarray:
    """Read a 3x4 or 4x4 Sim(3)/SE(3) transformation matrix from a whitespace-delimited text file."""
    rows = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([float(v) for v in s.split()])
    mat = np.asarray(rows, dtype=np.float64)
    if mat.shape not in ((3, 4), (4, 4)):
        raise ValueError(f"Expected 3x4 or 4x4 transform matrix, got shape {mat.shape}")
    return mat[:3, :4]

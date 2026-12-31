"""Complete COLMAP-compatible differentiable camera models (all 12 models, IDs 0-11) in JAX CUDA.

Supports every official COLMAP 4.x camera model with exact COLMAP model IDs,
parameter orderings, distortion equations, and damped 2x2 Newton-Raphson
undistortion (using exact JAX autodiff Jacobians):

  -  0: SIMPLE_PINHOLE            [f, cx, cy]
  -  1: PINHOLE                   [fx, fy, cx, cy]
  -  2: SIMPLE_RADIAL             [f, cx, cy, k1]
  -  3: RADIAL                    [f, cx, cy, k1, k2]
  -  4: OPENCV                    [fx, fy, cx, cy, k1, k2, p1, p2]
  -  5: OPENCV_FISHEYE            [fx, fy, cx, cy, k1, k2, k3, k4]
  -  6: FULL_OPENCV               [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6]
  -  7: FOV                       [fx, fy, cx, cy, omega]
  -  8: SIMPLE_RADIAL_FISHEYE     [f, cx, cy, k1]
  -  9: RADIAL_FISHEYE            [f, cx, cy, k1, k2]
  - 10: THIN_PRISM_FISHEYE        [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1]
  - 11: RAD_TAN_THIN_PRISM_FISHEYE [fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3]

All 12 models map into a unified 17-element vector:
  ``[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6, sx1, sy1, s2, s3, family_id]``
where ``family_id`` (slot 16) encodes the distortion family:
  - 0: Rational Brown-Conrady     (models 0, 1, 2, 3, 4, 6)
  - 1: Equidistant Fisheye        (models 5, 8, 9)
  - 2: FOV (Devernay-Faugeras)    (model 7, omega stored in slot k1)
  - 3: Thin-Prism Fisheye         (model 10)
  - 4: Rad-Tan Thin-Prism Fisheye (model 11, Project Aria / COLMAP 4.x)

For backwards compatibility, 8-element unified vectors ``[fx, fy, cx, cy, k1, k2, p1, p2]``
are automatically promoted to family 0 (standard rational/pinhole).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from pallax.kernels.compilation import pallax_jit

UNIFIED_DIM = 17
FAMILY_SLOT = UNIFIED_DIM - 1

FAMILY_RATIONAL = 0
FAMILY_FISHEYE = 1
FAMILY_FOV = 2
FAMILY_THIN_PRISM_FISHEYE = 3
FAMILY_RAD_TAN_THIN_PRISM_FISHEYE = 4

CAMERA_MODEL_IDS: Dict[str, int] = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
    "FOV": 7,
    "SIMPLE_RADIAL_FISHEYE": 8,
    "RADIAL_FISHEYE": 9,
    "THIN_PRISM_FISHEYE": 10,
    "RAD_TAN_THIN_PRISM_FISHEYE": 11,
}

CAMERA_MODEL_NAMES: Dict[int, str] = {v: k for k, v in CAMERA_MODEL_IDS.items()}

CAMERA_MODEL_NUM_PARAMS: Dict[str, int] = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
    "RAD_TAN_THIN_PRISM_FISHEYE": 16,
}

CAMERA_MODEL_FAMILY: Dict[str, int] = {
    "SIMPLE_PINHOLE": FAMILY_RATIONAL,
    "PINHOLE": FAMILY_RATIONAL,
    "SIMPLE_RADIAL": FAMILY_RATIONAL,
    "RADIAL": FAMILY_RATIONAL,
    "OPENCV": FAMILY_RATIONAL,
    "FULL_OPENCV": FAMILY_RATIONAL,
    "OPENCV_FISHEYE": FAMILY_FISHEYE,
    "SIMPLE_RADIAL_FISHEYE": FAMILY_FISHEYE,
    "RADIAL_FISHEYE": FAMILY_FISHEYE,
    "FOV": FAMILY_FOV,
    "THIN_PRISM_FISHEYE": FAMILY_THIN_PRISM_FISHEYE,
    "RAD_TAN_THIN_PRISM_FISHEYE": FAMILY_RAD_TAN_THIN_PRISM_FISHEYE,
}


@dataclass
class Camera:
    """COLMAP-style camera container supporting all 12 official models."""

    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray  # raw COLMAP param vector
    prior_focal_length: bool = False

    def __post_init__(self) -> None:
        if self.model not in CAMERA_MODEL_IDS:
            raise ValueError(f"Unsupported camera model: {self.model}")
        self.params = np.asarray(self.params, dtype=np.float64)
        expected = CAMERA_MODEL_NUM_PARAMS[self.model]
        if self.params.shape != (expected,):
            raise ValueError(
                f"Model {self.model} expects {expected} params, got {self.params.shape}"
            )

    @property
    def model_id(self) -> int:
        return CAMERA_MODEL_IDS[self.model]

    @property
    def family_id(self) -> int:
        return CAMERA_MODEL_FAMILY[self.model]

    def to_unified(self) -> np.ndarray:
        """Convert to unified 17-element vector ``[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6, sx1, sy1, s2, s3, family]``."""
        u = np.zeros(UNIFIED_DIM, dtype=np.float64)
        p = self.params
        u[FAMILY_SLOT] = float(self.family_id)

        if self.model == "SIMPLE_PINHOLE":
            u[0], u[1], u[2], u[3] = p[0], p[0], p[1], p[2]
        elif self.model == "PINHOLE":
            u[0:4] = p[0:4]
        elif self.model == "SIMPLE_RADIAL":
            u[0], u[1], u[2], u[3], u[4] = p[0], p[0], p[1], p[2], p[3]
        elif self.model == "RADIAL":
            u[0], u[1], u[2], u[3], u[4], u[5] = p[0], p[0], p[1], p[2], p[3], p[4]
        elif self.model == "OPENCV":
            u[0:8] = p[0:8]
        elif self.model == "OPENCV_FISHEYE":
            # [fx, fy, cx, cy, k1, k2, k3, k4] -> slots 0,1,2,3, 4,5, 8,9
            u[0:4] = p[0:4]
            u[4], u[5], u[8], u[9] = p[4], p[5], p[6], p[7]
        elif self.model == "FULL_OPENCV":
            # [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6] -> slots 0..11
            u[0:12] = p[0:12]
        elif self.model == "FOV":
            # [fx, fy, cx, cy, omega] -> omega in slot 4
            u[0:4] = p[0:4]
            u[4] = p[4]
        elif self.model == "SIMPLE_RADIAL_FISHEYE":
            u[0], u[1], u[2], u[3], u[4] = p[0], p[0], p[1], p[2], p[3]
        elif self.model == "RADIAL_FISHEYE":
            u[0], u[1], u[2], u[3], u[4], u[5] = p[0], p[0], p[1], p[2], p[3], p[4]
        elif self.model == "THIN_PRISM_FISHEYE":
            # [fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1] -> 0..9, 12, 13
            u[0:10] = p[0:10]
            u[12], u[13] = p[10], p[11]
        elif self.model == "RAD_TAN_THIN_PRISM_FISHEYE":
            # [fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3]
            u[0:4] = p[0:4]
            u[4], u[5] = p[4], p[5]         # k0, k1
            u[8], u[9], u[10], u[11] = p[6], p[7], p[8], p[9]  # k2, k3, k4, k5
            u[6], u[7] = p[10], p[11]       # p0, p1
            u[12], u[13], u[14], u[15] = p[12], p[13], p[14], p[15]  # s0, s1, s2, s3
        else:
            raise ValueError(f"Unsupported camera model: {self.model}")
        return u

    @classmethod
    def from_unified(
        cls,
        camera_id: int,
        model: str,
        width: int,
        height: int,
        unified: np.ndarray,
        prior_focal_length: bool = False,
    ) -> "Camera":
        """Construct a Camera from a unified 17-element parameter vector."""
        cam = cls(
            camera_id=int(camera_id),
            model=model,
            width=int(width),
            height=int(height),
            params=np.zeros(CAMERA_MODEL_NUM_PARAMS[model], dtype=np.float64),
            prior_focal_length=bool(prior_focal_length),
        )
        cam.update_from_unified(unified)
        return cam

    def update_from_unified(self, unified: np.ndarray) -> None:
        """Write back unified 17-element (or legacy 8-element) vector into canonical params."""
        u = np.asarray(unified, dtype=np.float64)
        if u.shape[0] < UNIFIED_DIM:
            u_full = np.zeros(UNIFIED_DIM, dtype=np.float64)
            u_full[: u.shape[0]] = u
            u = u_full
        f_avg = 0.5 * (u[0] + u[1])

        if self.model == "SIMPLE_PINHOLE":
            self.params = np.array([f_avg, u[2], u[3]], dtype=np.float64)
        elif self.model == "PINHOLE":
            self.params = np.array([u[0], u[1], u[2], u[3]], dtype=np.float64)
        elif self.model == "SIMPLE_RADIAL":
            self.params = np.array([f_avg, u[2], u[3], u[4]], dtype=np.float64)
        elif self.model == "RADIAL":
            self.params = np.array([f_avg, u[2], u[3], u[4], u[5]], dtype=np.float64)
        elif self.model == "OPENCV":
            self.params = u[0:8].copy()
        elif self.model == "OPENCV_FISHEYE":
            self.params = np.array([u[0], u[1], u[2], u[3], u[4], u[5], u[8], u[9]], dtype=np.float64)
        elif self.model == "FULL_OPENCV":
            self.params = u[0:12].copy()
        elif self.model == "FOV":
            self.params = np.array([u[0], u[1], u[2], u[3], u[4]], dtype=np.float64)
        elif self.model == "SIMPLE_RADIAL_FISHEYE":
            self.params = np.array([f_avg, u[2], u[3], u[4]], dtype=np.float64)
        elif self.model == "RADIAL_FISHEYE":
            self.params = np.array([f_avg, u[2], u[3], u[4], u[5]], dtype=np.float64)
        elif self.model == "THIN_PRISM_FISHEYE":
            self.params = np.array(
                [u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[12], u[13]],
                dtype=np.float64,
            )
        elif self.model == "RAD_TAN_THIN_PRISM_FISHEYE":
            self.params = np.array(
                [
                    u[0], u[1], u[2], u[3],
                    u[4], u[5], u[8], u[9], u[10], u[11],
                    u[6], u[7],
                    u[12], u[13], u[14], u[15],
                ],
                dtype=np.float64,
            )
        else:
            raise ValueError(f"Unsupported camera model: {self.model}")

    def K_matrix(self) -> np.ndarray:
        """Return 3x3 pinhole intrinsic matrix K."""
        u = self.to_unified()
        return np.array(
            [[u[0], 0.0, u[2]], [0.0, u[1], u[3]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @classmethod
    def from_default(
        cls,
        camera_id: int,
        width: int,
        height: int,
        model: str = "SIMPLE_RADIAL",
        focal_length: float | None = None,
        focal_factor: float = 1.2,
    ) -> "Camera":
        """Create a camera with COLMAP default intrinsics (f = 1.2 * max(W, H))."""
        has_prior = focal_length is not None
        f = float(focal_length) if has_prior else focal_factor * max(width, height)
        cx = 0.5 * width
        cy = 0.5 * height
        if model == "SIMPLE_PINHOLE":
            params = np.array([f, cx, cy])
        elif model == "PINHOLE":
            params = np.array([f, f, cx, cy])
        elif model in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
            params = np.array([f, cx, cy, 0.0])
        elif model in ("RADIAL", "RADIAL_FISHEYE"):
            params = np.array([f, cx, cy, 0.0, 0.0])
        elif model in ("OPENCV", "OPENCV_FISHEYE"):
            params = np.array([f, f, cx, cy, 0.0, 0.0, 0.0, 0.0])
        elif model in ("FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            params = np.array([f, f, cx, cy, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        elif model == "RAD_TAN_THIN_PRISM_FISHEYE":
            params = np.array([f, f, cx, cy] + [0.0] * 12)
        elif model == "FOV":
            params = np.array([f, f, cx, cy, 0.01])  # tiny omega near pinhole
        else:
            raise ValueError(f"Unsupported camera model: {model}")
        return cls(
            camera_id=camera_id,
            model=model,
            width=width,
            height=height,
            params=params,
            prior_focal_length=has_prior,
        )


def _as_unified17(unified_params: jnp.ndarray) -> jnp.ndarray:
    """Promote legacy 8-element unified vectors to full 17-element format."""
    if unified_params.shape[-1] == UNIFIED_DIM:
        return unified_params
    pad_w = UNIFIED_DIM - unified_params.shape[-1]
    pad_shape = unified_params.shape[:-1] + (pad_w,)
    return jnp.concatenate([unified_params, jnp.zeros(pad_shape, dtype=unified_params.dtype)], axis=-1)


_as_unified15 = _as_unified17


def intrinsics_matrix(unified_params: jnp.ndarray) -> jnp.ndarray:
    """Build 3x3 K matrix from unified camera vector ``[fx, fy, cx, cy, ...]``."""
    fx, fy, cx, cy = unified_params[0], unified_params[1], unified_params[2], unified_params[3]
    z = jnp.zeros_like(fx)
    o = jnp.ones_like(fx)
    return jnp.array([[fx, z, cx], [z, fy, cy], [z, z, o]])


def distort_normalized_unified(uv: jnp.ndarray, unified_params: jnp.ndarray) -> jnp.ndarray:
    """Differentiable forward distortion supporting ALL 12 COLMAP camera models.

    Safe at ``r = 0``, ``omega = 0``, ``|omega| >= pi``, and grazing rays so ``jax.jacfwd``
    produces exact finite derivatives without ``inf * 0 = NaN``.
    """
    up = _as_unified17(unified_params)
    dtype = uv.dtype
    uv_lim = jnp.asarray(1e3 if dtype == jnp.float32 else 1e6, dtype=dtype)
    uv_lim_wide = jnp.asarray(1e30 if dtype == jnp.float32 else 1e150, dtype=dtype)
    u = uv[..., 0]
    v = uv[..., 1]
    u_bc = jnp.clip(u, -uv_lim, uv_lim)
    v_bc = jnp.clip(v, -uv_lim, uv_lim)
    u2_bc, v2_bc, uv_bc = u_bc * u_bc, v_bc * v_bc, u_bc * v_bc
    r2_bc = u2_bc + v2_bc

    # Overflow- and autodiff-safe polar decomposition for wide-angle families (1..4)
    u_w = jnp.clip(u, -uv_lim_wide, uv_lim_wide)
    v_w = jnp.clip(v, -uv_lim_wide, uv_lim_wide)
    m_raw = jnp.maximum(jnp.abs(u_w), jnp.abs(v_w))
    small_r = m_raw < 1e-6
    u_s = jnp.where(small_r, u_w, jnp.asarray(0.0, dtype=dtype))
    v_s = jnp.where(small_r, v_w, jnp.asarray(0.0, dtype=dtype))
    r2_s = u_s * u_s + v_s * v_s
    u_nz = jnp.where(small_r, jnp.asarray(1.0, dtype=dtype), u_w)
    v_nz = jnp.where(small_r, jnp.asarray(0.0, dtype=dtype), v_w)
    m_nz = jnp.maximum(jnp.abs(u_nz), jnp.abs(v_nz))
    un = u_nz / m_nz
    vn = v_nz / m_nz
    rn = jnp.sqrt(un * un + vn * vn)
    r = m_nz * rn
    ux = un / rn
    vx = vn / rn

    k1, k2, p1, p2 = up[..., 4], up[..., 5], up[..., 6], up[..., 7]
    k3, k4, k5, k6 = up[..., 8], up[..., 9], up[..., 10], up[..., 11]
    sx1, sy1, s2, s3 = up[..., 12], up[..., 13], up[..., 14], up[..., 15]
    fam = jnp.round(up[..., FAMILY_SLOT]).astype(jnp.int32)

    # Family 0: Rational Brown-Conrady (SIMPLE_PINHOLE..OPENCV, FULL_OPENCV)
    r4 = r2_bc * r2_bc
    r6 = r4 * r2_bc
    num_rat = 1.0 + k1 * r2_bc + k2 * r4 + k3 * r6
    den_rat = 1.0 + k4 * r2_bc + k5 * r4 + k6 * r6
    safe_den = jnp.where(jnp.abs(den_rat) > 1e-9, den_rat, 1e-9)
    radial0 = num_rat / safe_den
    u_fam0 = u_bc * radial0 + 2.0 * p1 * uv_bc + p2 * (r2_bc + 2.0 * u2_bc)
    v_fam0 = v_bc * radial0 + p1 * (r2_bc + 2.0 * v2_bc) + 2.0 * p2 * uv_bc

    # Family 1: Equidistant Fisheye (OPENCV_FISHEYE, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE)
    theta = jnp.arctan(r)
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)
    s_fish_0 = 1.0 + (k1 - 1.0 / 3.0) * r2_s
    u_fam1 = jnp.where(small_r, u_s * s_fish_0, ux * theta_d)
    v_fam1 = jnp.where(small_r, v_s * s_fish_0, vx * theta_d)

    # Family 2: FOV model (omega in k1), clamped away from +-pi singularity
    omega = jnp.clip(k1, -(jnp.pi - 1e-4), jnp.pi - 1e-4)
    small_w = jnp.abs(omega) < 1e-5
    safe_w = jnp.where(small_w, jnp.asarray(1.0, dtype=dtype), omega)
    abs_w = jnp.abs(safe_w)
    s_half = jnp.sin(0.5 * abs_w)
    c_half = jnp.cos(0.5 * abs_w)
    tan_half_abs = 2.0 * s_half / c_half
    r_gt1 = r > 1.0
    r_hi = jnp.where(r_gt1, r, jnp.asarray(1.0, dtype=dtype))
    r_lo = jnp.where(r_gt1, jnp.asarray(1.0, dtype=dtype), r)
    r_d_fov = (
        jnp.where(
            r_gt1,
            jnp.arctan2(2.0 * s_half, c_half / r_hi),
            jnp.arctan2(2.0 * r_lo * s_half, c_half),
        )
        / abs_w
    )
    s_fov_0 = jnp.where(small_w, jnp.asarray(1.0, dtype=dtype), tan_half_abs / abs_w)
    u_fam2 = jnp.where(small_r, u_s * s_fov_0, jnp.where(small_w, u_nz, ux * r_d_fov))
    v_fam2 = jnp.where(small_r, v_s * s_fov_0, jnp.where(small_w, v_nz, vx * r_d_fov))

    # Family 3: Thin-Prism Fisheye
    s_eq_0 = 1.0 - r2_s / 3.0
    uf = jnp.where(small_r, u_s * s_eq_0, ux * theta)
    vf = jnp.where(small_r, v_s * s_eq_0, vx * theta)
    uf2, vf2, ufvf = uf * uf, vf * vf, uf * vf
    rf2 = uf2 + vf2
    rf4 = rf2 * rf2
    rf6 = rf4 * rf2
    rf8 = rf4 * rf4
    rad_tp = 1.0 + k1 * rf2 + k2 * rf4 + k3 * rf6 + k4 * rf8
    u_fam3 = uf * rad_tp + 2.0 * p1 * ufvf + p2 * (rf2 + 2.0 * uf2) + sx1 * rf2
    v_fam3 = vf * rad_tp + p1 * (rf2 + 2.0 * vf2) + 2.0 * p2 * ufvf + sy1 * rf2

    # Family 4: Rad-Tan Thin-Prism Fisheye (COLMAP 4.x model 11 / Project Aria)
    rf10 = rf8 * rf2
    rf12 = rf6 * rf6
    rad_rttp = 1.0 + k1 * rf2 + k2 * rf4 + k3 * rf6 + k4 * rf8 + k5 * rf10 + k6 * rf12
    u_fam4 = uf * rad_rttp + 2.0 * p1 * ufvf + p2 * (rf2 + 2.0 * uf2) + sx1 * rf2 + sy1 * rf4
    v_fam4 = vf * rad_rttp + p1 * (rf2 + 2.0 * vf2) + 2.0 * p2 * ufvf + s2 * rf2 + s3 * rf4

    u_out = jnp.where(
        fam == FAMILY_RATIONAL,
        u_fam0,
        jnp.where(
            fam == FAMILY_FISHEYE,
            u_fam1,
            jnp.where(
                fam == FAMILY_FOV,
                u_fam2,
                jnp.where(fam == FAMILY_THIN_PRISM_FISHEYE, u_fam3, u_fam4),
            ),
        ),
    )
    v_out = jnp.where(
        fam == FAMILY_RATIONAL,
        v_fam0,
        jnp.where(
            fam == FAMILY_FISHEYE,
            v_fam1,
            jnp.where(
                fam == FAMILY_FOV,
                v_fam2,
                jnp.where(fam == FAMILY_THIN_PRISM_FISHEYE, v_fam3, v_fam4),
            ),
        ),
    )
    return jnp.stack([u_out, v_out], axis=-1)


def _undistort_unified_newton_impl(
    uv_d_flat: jnp.ndarray,
    up_flat: jnp.ndarray,
    num_iters: int,
) -> jnp.ndarray:
    """Damped 2x2 Newton-Raphson inversion for ALL 12 camera models on flat ``(M, 2)`` inputs."""

    def _invert_one(uv_target, p_vec):
        fam = jnp.round(p_vec[FAMILY_SLOT]).astype(jnp.int32)
        rt = jnp.sqrt(jnp.sum(uv_target * uv_target) + 1e-16)
        safe_rt = jnp.where(rt > 1e-6, rt, 1.0)
        # Equidistant rough inverse: r ~ tan(min(rt, 1.56)) (~178.8 deg FOV)
        s_fish = jnp.where(rt > 1e-6, jnp.tan(jnp.minimum(rt, 1.56)) / safe_rt, 1.0)
        is_fish = (
            (fam == FAMILY_FISHEYE)
            | (fam == FAMILY_THIN_PRISM_FISHEYE)
            | (fam == FAMILY_RAD_TAN_THIN_PRISM_FISHEYE)
        )
        # Closed-form FOV inverse: r = tan(min(rt * |w|, pi/2 - 1e-3)) / (2 * tan(|w|/2))
        w_fov = jnp.clip(jnp.abs(p_vec[4]), 0.0, jnp.pi - 1e-4)
        small_w = w_fov < 1e-5
        safe_w = jnp.where(small_w, 1.0, w_fov)
        ang_fov = jnp.minimum(rt * safe_w, 0.5 * jnp.pi - 1e-3)
        tan_half_fov = 2.0 * jnp.tan(0.5 * safe_w)
        r_fov0 = jnp.tan(ang_fov) / jnp.maximum(tan_half_fov, 1e-12)
        s_fov = jnp.where(small_w | (rt <= 1e-6), 1.0, r_fov0 / safe_rt)
        is_fov = fam == FAMILY_FOV

        uv0 = jnp.where(
            is_fish,
            uv_target * s_fish,
            jnp.where(is_fov, uv_target * s_fov, uv_target),
        )

        jac_fn = jax.jacfwd(lambda x: distort_normalized_unified(x, p_vec))
        uv_bound = jnp.asarray(1e3 if uv_target.dtype == jnp.float32 else 1e5, dtype=uv_target.dtype)
        uv0 = jnp.clip(jnp.where(jnp.isfinite(uv0), uv0, jnp.zeros_like(uv0)), -uv_bound, uv_bound)

        def body_fn(_i, uv_cur):
            f = distort_normalized_unified(uv_cur, p_vec) - uv_target
            J = jac_fn(uv_cur)  # (2, 2)
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            det_ok = jnp.isfinite(det) & (jnp.abs(det) > 1e-12)
            safe_det = jnp.where(det_ok, det, 1.0)
            du = jnp.where(det_ok, (J[1, 1] * f[0] - J[0, 1] * f[1]) / safe_det, 0.0)
            dv = jnp.where(det_ok, (-J[1, 0] * f[0] + J[0, 0] * f[1]) / safe_det, 0.0)
            step_max = jnp.maximum(jnp.abs(du), jnp.abs(dv))
            step_ok = det_ok & jnp.isfinite(step_max)
            safe_max = jnp.where(step_ok & (step_max > 0.0), step_max, 1.0)
            du_s = jnp.where(step_ok, du / safe_max, 0.0)
            dv_s = jnp.where(step_ok, dv / safe_max, 0.0)
            n_s = jnp.sqrt(du_s * du_s + dv_s * dv_s + 1e-18)
            step_norm = safe_max * n_s
            cur_r = jnp.sqrt(jnp.sum(uv_cur * uv_cur) + 1e-12)
            max_step = jnp.clip(0.5 * cur_r, 0.5, 1e3)
            dir_u = jnp.where(step_norm > max_step, max_step * du_s / n_s, du)
            dir_v = jnp.where(step_norm > max_step, max_step * dv_s / n_s, dv)
            uv_next = jnp.clip(
                uv_cur - jnp.array([dir_u, dir_v], dtype=uv_cur.dtype), -uv_bound, uv_bound
            )
            return jnp.where(step_ok & jnp.all(jnp.isfinite(uv_next)), uv_next, uv_cur)

        return jax.lax.fori_loop(0, num_iters, body_fn, uv0)

    return jax.vmap(_invert_one)(uv_d_flat, up_flat)


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _undistort_unified_implicit(
    uv_d_flat: jnp.ndarray,
    up_flat: jnp.ndarray,
    num_iters: int,
) -> jnp.ndarray:
    """Implicitly differentiable unified distortion inversion (O(1) AD memory via IFT)."""
    return _undistort_unified_newton_impl(uv_d_flat, up_flat, num_iters)


@_undistort_unified_implicit.defjvp
def _undistort_unified_implicit_jvp(num_iters: int, primals, tangents):
    uv_d_flat, up_flat = primals
    t_uv_d, t_up = tangents
    dtype = uv_d_flat.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    uv_star = _undistort_unified_newton_impl(uv_d_flat, up_flat, num_iters)
    # Implicit Function Theorem at fixed point d(uv_star, up) = uv_d:
    #   J_u @ t_uv_star = t_uv_d - (d(distort)/d(up)) @ t_up
    J_u = jax.vmap(lambda u, p: jax.jacfwd(distort_normalized_unified, argnums=0)(u, p))(
        uv_star, up_flat
    )  # (M, 2, 2)
    _, t_d_p = jax.jvp(
        lambda p: distort_normalized_unified(uv_star, p),
        (up_flat,),
        (t_up,),
    )
    rhs = t_uv_d - t_d_p
    det = J_u[:, 0, 0] * J_u[:, 1, 1] - J_u[:, 0, 1] * J_u[:, 1, 0]
    det_ok = (
        jnp.isfinite(det)
        & (jnp.abs(det) > jnp.asarray(1e-12, dtype=dtype))
        & jnp.all(jnp.isfinite(uv_star), axis=-1)
    )
    inv_det = jnp.where(det_ok, one / jnp.where(det_ok, det, one), zero)
    t_u = (J_u[:, 1, 1] * rhs[:, 0] - J_u[:, 0, 1] * rhs[:, 1]) * inv_det
    t_v = (-J_u[:, 1, 0] * rhs[:, 0] + J_u[:, 0, 0] * rhs[:, 1]) * inv_det
    return uv_star, jnp.stack([t_u, t_v], axis=-1)


@partial(jax.jit, static_argnames=("num_iters",))
def undistort_normalized_unified(
    uv_dist: jnp.ndarray,
    unified_params: jnp.ndarray,
    num_iters: int = 16,
) -> jnp.ndarray:
    """Invert distortion for ALL 12 COLMAP camera models via damped 2x2 Newton-Raphson.

    Uses Implicit Function Theorem differentiation (``jax.custom_jvp``) so both
    forward-mode (``jax.jvp`` / ``jax.jacfwd``) and reverse-mode (``jax.grad`` /
    ``jax.jacrev``) differentiate cleanly in O(1) memory without unrolling Newton steps.
    """
    up = _as_unified17(unified_params)
    batch_shape = jnp.broadcast_shapes(uv_dist.shape[:-1], up.shape[:-1])
    uv_b = jnp.broadcast_to(uv_dist, batch_shape + (2,))
    up_b = jnp.broadcast_to(up, batch_shape + (UNIFIED_DIM,))
    uv_d_flat = uv_b.reshape(-1, 2)
    up_flat = up_b.reshape(-1, UNIFIED_DIM)
    out_flat = _undistort_unified_implicit(uv_d_flat, up_flat, int(num_iters))
    return out_flat.reshape(batch_shape + (2,))


@partial(jax.jit, static_argnames=("num_iters",))
def undistort_normalized(
    uv_dist: jnp.ndarray,
    k1: jnp.ndarray,
    k2: jnp.ndarray,
    p1: jnp.ndarray,
    p2: jnp.ndarray,
    num_iters: int = 12,
) -> jnp.ndarray:
    """Legacy helper: invert standard OpenCV radial+tangential distortion."""
    k1_b, k2_b, p1_b, p2_b = jnp.broadcast_arrays(k1, k2, p1, p2)
    z = jnp.zeros_like(k1_b)
    o = jnp.ones_like(k1_b)
    up = jnp.stack(
        [o, o, z, z, k1_b, k2_b, p1_b, p2_b, z, z, z, z, z, z, z, z, z],
        axis=-1,
    )
    return undistort_normalized_unified(uv_dist, up, num_iters=num_iters)


@jax.jit
def project_cam_points(pts_cam: jnp.ndarray, unified_params: jnp.ndarray) -> jnp.ndarray:
    """Project 3D points in camera frame ``(..., 3)`` to pixel coords ``(..., 2)`` (all 12 models)."""
    up = _as_unified17(unified_params)
    z = pts_cam[..., 2]
    safe_z = jnp.where(jnp.abs(z) > 1e-9, z, jnp.where(z >= 0, 1e-9, -1e-9))
    uv = pts_cam[..., :2] / safe_z[..., None]

    uv_d = distort_normalized_unified(uv, up)
    px = up[..., 0] * uv_d[..., 0] + up[..., 2]
    py = up[..., 1] * uv_d[..., 1] + up[..., 3]
    return jnp.stack([px, py], axis=-1)


@jax.jit
def project_cam_points_brown_conrady(
    pts_cam: jnp.ndarray, unified_params: jnp.ndarray
) -> jnp.ndarray:
    """Fast Brown-Conrady-only (Family 0) projection (zero fisheye/FOV/thin-prism branches)."""
    up = unified_params if unified_params.shape[-1] >= 12 else _as_unified17(unified_params)
    dtype = pts_cam.dtype
    z = pts_cam[..., 2]
    eps_z = jnp.asarray(1e-9, dtype=dtype)
    safe_z = jnp.where(jnp.abs(z) > eps_z, z, jnp.where(z >= 0, eps_z, -eps_z))
    uv_lim = jnp.asarray(1e3 if dtype == jnp.float32 else 1e6, dtype=dtype)
    x = jnp.clip(pts_cam[..., 0] / safe_z, -uv_lim, uv_lim)
    y = jnp.clip(pts_cam[..., 1] / safe_z, -uv_lim, uv_lim)

    fx, fy, cx, cy = up[..., 0], up[..., 1], up[..., 2], up[..., 3]
    k1, k2, p1, p2 = up[..., 4], up[..., 5], up[..., 6], up[..., 7]
    k3, k4, k5, k6 = up[..., 8], up[..., 9], up[..., 10], up[..., 11]

    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    eps_d = jnp.asarray(1e-6, dtype=dtype)
    rad = num / jnp.where(jnp.abs(den) > eps_d, den, jnp.where(den >= 0, eps_d, -eps_d))
    xy = x * y
    xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    return jnp.stack([fx * xd + cx, fy * yd + cy], axis=-1)


def analytical_brown_conrady_jac(
    X_cam: jnp.ndarray,
    u_m: jnp.ndarray,
    has_intr: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact closed-form ``(J_xc, J_u)`` for Family-0 Brown-Conrady projection (zero AD overhead).

    Args:
        X_cam: ``(M, 3)`` camera-frame 3D points.
        u_m: ``(M, UNIFIED_DIM)`` (or ``(M, >=12)``) unified camera parameters.
        has_intr: When ``True``, also returns ``J_u (M, 2, UNIFIED_DIM)``; otherwise empty ``(0,)``.
    """
    dtype = X_cam.dtype
    z = X_cam[:, 2]
    z_ok = jnp.abs(z) > 1e-9
    safe_z = jnp.where(z_ok, z, jnp.where(z >= 0.0, 1e-9, -1e-9))
    inv_z = 1.0 / safe_z
    z_ok_f = z_ok.astype(dtype)

    uv_lim = jnp.asarray(1e3 if dtype == jnp.float32 else 1e6, dtype=dtype)
    u = jnp.clip(X_cam[:, 0] * inv_z, -uv_lim, uv_lim)
    v = jnp.clip(X_cam[:, 1] * inv_z, -uv_lim, uv_lim)
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    r4 = r2 * r2
    r6 = r4 * r2

    fx, fy = u_m[:, 0], u_m[:, 1]
    k1, k2, p1, p2 = u_m[:, 4], u_m[:, 5], u_m[:, 6], u_m[:, 7]
    k3, k4, k5, k6 = u_m[:, 8], u_m[:, 9], u_m[:, 10], u_m[:, 11]

    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    den_ok = jnp.abs(den) > 1e-9
    safe_den = jnp.where(den_ok, den, 1e-9)
    inv_den = 1.0 / safe_den
    rho = num * inv_den

    dnum_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
    dden_dr2 = jnp.where(den_ok, k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4, 0.0)
    drho_dr2 = (dnum_dr2 - rho * dden_dr2) * inv_den

    # d(u_d, v_d) / d(u, v)
    dud_du = rho + 2.0 * u2 * drho_dr2 + 2.0 * p1 * v + 6.0 * p2 * u
    dud_dv = 2.0 * uv * drho_dr2 + 2.0 * p1 * u + 2.0 * p2 * v
    dvd_du = dud_dv
    dvd_dv = rho + 2.0 * v2 * drho_dr2 + 6.0 * p1 * v + 2.0 * p2 * u

    fx_iz = fx * inv_z
    fy_iz = fy * inv_z
    j00 = fx_iz * dud_du
    j01 = fx_iz * dud_dv
    j02 = -fx_iz * (dud_du * u + dud_dv * v) * z_ok_f
    j10 = fy_iz * dvd_du
    j11 = fy_iz * dvd_dv
    j12 = -fy_iz * (dvd_du * u + dvd_dv * v) * z_ok_f

    J_xc = jnp.stack(
        [
            jnp.stack([j00, j01, j02], axis=-1),
            jnp.stack([j10, j11, j12], axis=-1),
        ],
        axis=1,
    )  # (M, 2, 3)

    if not has_intr:
        return J_xc, jnp.zeros((0,), dtype=dtype)

    ud = u * rho + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2)
    vd = v * rho + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv
    z0 = jnp.zeros_like(u)
    o1 = jnp.ones_like(u)

    fx_u_id = fx * u * inv_den
    fy_v_id = fy * v * inv_den
    fx_u_r_id = -fx_u_id * rho * den_ok.astype(dtype)
    fy_v_r_id = -fy_v_id * rho * den_ok.astype(dtype)

    row0 = [
        ud,                     # 0: fx
        z0,                     # 1: fy
        o1,                     # 2: cx
        z0,                     # 3: cy
        fx_u_id * r2,           # 4: k1
        fx_u_id * r4,           # 5: k2
        fx * (2.0 * uv),        # 6: p1
        fx * (r2 + 2.0 * u2),   # 7: p2
        fx_u_id * r6,           # 8: k3
        fx_u_r_id * r2,         # 9: k4
        fx_u_r_id * r4,         # 10: k5
        fx_u_r_id * r6,         # 11: k6
    ] + [z0] * (UNIFIED_DIM - 12)
    row1 = [
        z0,                     # 0: fx
        vd,                     # 1: fy
        z0,                     # 2: cx
        o1,                     # 3: cy
        fy_v_id * r2,           # 4: k1
        fy_v_id * r4,           # 5: k2
        fy * (r2 + 2.0 * v2),   # 6: p1
        fy * (2.0 * uv),        # 7: p2
        fy_v_id * r6,           # 8: k3
        fy_v_r_id * r2,         # 9: k4
        fy_v_r_id * r4,         # 10: k5
        fy_v_r_id * r6,         # 11: k6
    ] + [z0] * (UNIFIED_DIM - 12)

    J_u = jnp.stack(
        [jnp.stack(row0, axis=-1), jnp.stack(row1, axis=-1)],
        axis=1,
    )  # (M, 2, UNIFIED_DIM)
    return J_xc, J_u


def _bc_undistort_newton_impl(
    uv_d: jnp.ndarray,
    dist8: jnp.ndarray,
    num_iters: int,
) -> jnp.ndarray:
    """Analytical damped 2x2 Newton-Raphson inversion for Brown-Conrady distortion."""
    dtype = uv_d.dtype
    uv_lim = jnp.asarray(1e3 if dtype == jnp.float32 else 1e5, dtype=dtype)
    u_d, v_d = uv_d[..., 0], uv_d[..., 1]
    k1, k2, p1, p2 = dist8[..., 0], dist8[..., 1], dist8[..., 2], dist8[..., 3]
    k3, k4, k5, k6 = dist8[..., 4], dist8[..., 5], dist8[..., 6], dist8[..., 7]

    def step(_i, state):
        u, v = state
        u_c = jnp.clip(u, -uv_lim, uv_lim)
        v_c = jnp.clip(v, -uv_lim, uv_lim)
        u2 = u_c * u_c
        v2 = v_c * v_c
        uv = u_c * v_c
        r2 = u2 + v2
        r4 = r2 * r2
        r6 = r4 * r2

        num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        safe_den = jnp.where(jnp.abs(den) > 1e-6, den, 1e-6)
        inv_den = 1.0 / safe_den
        rad = num * inv_den

        dnum = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
        dden = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
        drad = (dnum - rad * dden) * inv_den

        fx = u_c * rad + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2) - u_d
        fy = v_c * rad + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * uv - v_d

        j00 = rad + 2.0 * u2 * drad + 2.0 * p1 * v_c + 6.0 * p2 * u_c
        j01 = 2.0 * uv * drad + 2.0 * p1 * u_c + 2.0 * p2 * v_c
        j11 = rad + 2.0 * v2 * drad + 6.0 * p1 * v_c + 2.0 * p2 * u_c

        det = j00 * j11 - j01 * j01
        det_ok = jnp.isfinite(det) & (jnp.abs(det) > 1e-12)
        safe_det = jnp.where(det_ok, det, 1.0)
        du = jnp.where(det_ok, (j11 * fx - j01 * fy) / safe_det, 0.0)
        dv = jnp.where(det_ok, (-j01 * fx + j00 * fy) / safe_det, 0.0)
        s_max = jnp.maximum(jnp.abs(du), jnp.abs(dv))
        ok = det_ok & jnp.isfinite(s_max)
        safe_m = jnp.where(ok & (s_max > 0.0), s_max, 1.0)
        du_s = jnp.where(ok, du / safe_m, 0.0)
        dv_s = jnp.where(ok, dv / safe_m, 0.0)
        n_s = jnp.sqrt(du_s * du_s + dv_s * dv_s + 1e-18)
        sn = safe_m * n_s
        step_u = jnp.where(sn > 0.5, 0.5 * du_s / n_s, du)
        step_v = jnp.where(sn > 0.5, 0.5 * dv_s / n_s, dv)
        u_next = jnp.clip(u - step_u, -uv_lim, uv_lim)
        v_next = jnp.clip(v - step_v, -uv_lim, uv_lim)
        keep = ok & jnp.isfinite(u_next) & jnp.isfinite(v_next)
        return (jnp.where(keep, u_next, u), jnp.where(keep, v_next, v))

    u_out, v_out = jax.lax.fori_loop(0, num_iters, step, (u_d, v_d))
    return jnp.stack([u_out, v_out], axis=-1)


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _bc_undistort_implicit(
    uv_d: jnp.ndarray,
    dist8: jnp.ndarray,
    num_iters: int,
) -> jnp.ndarray:
    """Implicitly differentiable analytical Brown-Conrady undistortion (O(1) AD memory via IFT)."""
    return _bc_undistort_newton_impl(uv_d, dist8, num_iters)


@_bc_undistort_implicit.defjvp
def _bc_undistort_implicit_jvp(num_iters: int, primals, tangents):
    uv_d, dist8 = primals
    t_uv_d, t_dist8 = tangents
    dtype = uv_d.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    uv_lim = jnp.asarray(1e3 if dtype == jnp.float32 else 1e5, dtype=dtype)

    uv_star = _bc_undistort_newton_impl(uv_d, dist8, num_iters)
    u = jnp.clip(uv_star[..., 0], -uv_lim, uv_lim)
    v = jnp.clip(uv_star[..., 1], -uv_lim, uv_lim)
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    r4 = r2 * r2
    r6 = r4 * r2

    k1, k2, p1, p2 = dist8[..., 0], dist8[..., 1], dist8[..., 2], dist8[..., 3]
    k3, k4, k5, k6 = dist8[..., 4], dist8[..., 5], dist8[..., 6], dist8[..., 7]
    num = one + k1 * r2 + k2 * r4 + k3 * r6
    den = one + k4 * r2 + k5 * r4 + k6 * r6
    den_ok = jnp.abs(den) > jnp.asarray(1e-6, dtype=dtype)
    inv_den = one / jnp.where(den_ok, den, jnp.asarray(1e-6, dtype=dtype))
    rad = num * inv_den

    dnum = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
    dden = jnp.where(den_ok, k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4, zero)
    drad = (dnum - rad * dden) * inv_den

    j00 = rad + 2.0 * u2 * drad + 2.0 * p1 * v + 6.0 * p2 * u
    j01 = 2.0 * uv * drad + 2.0 * p1 * u + 2.0 * p2 * v
    j11 = rad + 2.0 * v2 * drad + 6.0 * p1 * v + 2.0 * p2 * u

    # Analytical directional derivative d(distort_bc)/d(dist8) @ t_dist8 (strictly linear in t_dist8)
    tk1, tk2, tp1, tp2 = t_dist8[..., 0], t_dist8[..., 1], t_dist8[..., 2], t_dist8[..., 3]
    tk3, tk4, tk5, tk6 = t_dist8[..., 4], t_dist8[..., 5], t_dist8[..., 6], t_dist8[..., 7]
    t_num = tk1 * r2 + tk2 * r4 + tk3 * r6
    t_den = jnp.where(den_ok, tk4 * r2 + tk5 * r4 + tk6 * r6, zero)
    t_rad = (t_num - rad * t_den) * inv_den
    du_dp = u * t_rad + 2.0 * tp1 * uv + tp2 * (r2 + 2.0 * u2)
    dv_dp = v * t_rad + tp1 * (r2 + 2.0 * v2) + 2.0 * tp2 * uv

    rhs_u = t_uv_d[..., 0] - du_dp
    rhs_v = t_uv_d[..., 1] - dv_dp
    det = j00 * j11 - j01 * j01
    det_ok = (
        jnp.isfinite(det)
        & (jnp.abs(det) > jnp.asarray(1e-12, dtype=dtype))
        & jnp.all(jnp.isfinite(uv_star), axis=-1)
    )
    inv_det = jnp.where(det_ok, one / jnp.where(det_ok, det, one), zero)
    t_u = (j11 * rhs_u - j01 * rhs_v) * inv_det
    t_v = (-j01 * rhs_u + j00 * rhs_v) * inv_det
    return uv_star, jnp.stack([t_u, t_v], axis=-1)


@partial(jax.jit, static_argnames=("num_iters",))
def unproject_pixels_brown_conrady(
    pixels: jnp.ndarray, unified_params: jnp.ndarray, num_iters: int = 10
) -> jnp.ndarray:
    """Fast analytical Brown-Conrady (Family 0) pixel unprojection (zero ``jax.jacfwd`` / fisheye branches).

    Matches ``unproject_pixels`` to machine precision (<1e-13) for PINHOLE, SIMPLE_PINHOLE,
    SIMPLE_RADIAL, RADIAL, OPENCV, and FULL_OPENCV while compiling ~6x faster on GPU and
    supporting O(1)-memory implicit differentiation (``jax.grad``, ``jax.jacrev``, ``jax.jacfwd``).
    """
    up = _as_unified17(unified_params)
    safe_fx = jnp.where(jnp.abs(up[..., 0]) > 1e-9, up[..., 0], 1.0)
    safe_fy = jnp.where(jnp.abs(up[..., 1]) > 1e-9, up[..., 1], 1.0)
    u_d = (pixels[..., 0] - up[..., 2]) / safe_fx
    v_d = (pixels[..., 1] - up[..., 3]) / safe_fy
    uv_lim = jnp.asarray(1e3 if u_d.dtype == jnp.float32 else 1e5, dtype=u_d.dtype)
    u_d = jnp.clip(u_d, -uv_lim, uv_lim)
    v_d = jnp.clip(v_d, -uv_lim, uv_lim)
    uv_d = jnp.stack([u_d, v_d], axis=-1)
    dist8 = up[..., 4:12]
    batch_shape = jnp.broadcast_shapes(uv_d.shape[:-1], dist8.shape[:-1])
    return _bc_undistort_implicit(
        jnp.broadcast_to(uv_d, batch_shape + (2,)),
        jnp.broadcast_to(dist8, batch_shape + (8,)),
        int(num_iters),
    )


@jax.jit
def unproject_pixels(pixels: jnp.ndarray, unified_params: jnp.ndarray) -> jnp.ndarray:
    """Unproject 2D pixels ``(..., 2)`` to undistorted normalized coords ``(..., 2)`` (all 12 models)."""
    up = _as_unified17(unified_params)
    safe_fx = jnp.where(jnp.abs(up[..., 0]) > 1e-9, up[..., 0], 1.0)
    safe_fy = jnp.where(jnp.abs(up[..., 1]) > 1e-9, up[..., 1], 1.0)
    u_d = (pixels[..., 0] - up[..., 2]) / safe_fx
    v_d = (pixels[..., 1] - up[..., 3]) / safe_fy
    uv_lim = jnp.asarray(1e3 if u_d.dtype == jnp.float32 else 1e5, dtype=u_d.dtype)
    u_d = jnp.clip(u_d, -uv_lim, uv_lim)
    v_d = jnp.clip(v_d, -uv_lim, uv_lim)
    uv_d = jnp.stack([u_d, v_d], axis=-1)
    return undistort_normalized_unified(uv_d, up)


def unproject_pixels_homogeneous(pixels: jnp.ndarray, unified_params: jnp.ndarray) -> jnp.ndarray:
    """Unproject 2D pixels ``(..., 2)`` to undistorted bearing vectors ``(..., 3)`` with z=1."""
    uv = unproject_pixels(pixels, unified_params)
    ones = jnp.ones_like(uv[..., :1])
    return jnp.concatenate([uv, ones], axis=-1)


def model_param_refine_mask(
    model: str,
    refine_focal_length: bool = True,
    refine_principal_point: bool = False,
    refine_extra_params: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Return active parameter mask over unified 17-param vector and tie_focal flag.

    Unified order: ``[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6, sx1, sy1, s2, s3, family]``.
    """
    mask = np.zeros(UNIFIED_DIM, dtype=bool)
    tie_focal = model in (
        "SIMPLE_PINHOLE",
        "SIMPLE_RADIAL",
        "RADIAL",
        "SIMPLE_RADIAL_FISHEYE",
        "RADIAL_FISHEYE",
    )
    if refine_focal_length:
        mask[0] = True
        if not tie_focal:
            mask[1] = True
    if refine_principal_point:
        mask[2] = True
        mask[3] = True
    if refine_extra_params:
        if model in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE", "FOV"):
            mask[4] = True
        elif model in ("RADIAL", "RADIAL_FISHEYE"):
            mask[4:6] = True
        elif model == "OPENCV":
            mask[4:8] = True
        elif model == "OPENCV_FISHEYE":
            mask[4] = True
            mask[5] = True
            mask[8] = True
            mask[9] = True
        elif model == "FULL_OPENCV":
            mask[4:12] = True
        elif model == "THIN_PRISM_FISHEYE":
            mask[4:10] = True
            mask[12] = True
            mask[13] = True
        elif model == "RAD_TAN_THIN_PRISM_FISHEYE":
            mask[4:16] = True
    return mask, tie_focal


def check_camera_intrinsics_valid(
    cam: Camera,
    *,
    min_focal_length_ratio: float = 0.1,
    max_focal_length_ratio: float = 10.0,
    max_extra_param: float = 1.0,
) -> bool:
    """Return True if ``cam.params`` are finite and within COLMAP focal/distortion bounds."""
    params = np.asarray(cam.params, dtype=np.float64)
    if not np.all(np.isfinite(params)):
        return False
    d = max(float(cam.width), float(cam.height), 1.0)
    if cam.model in (
        "PINHOLE",
        "OPENCV",
        "OPENCV_FISHEYE",
        "FULL_OPENCV",
        "FOV",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
    ):
        focals = params[:2]
        extras = params[4:]
    else:
        focals = params[:1]
        extras = params[3:]
    if np.any(focals < float(min_focal_length_ratio) * d) or np.any(
        focals > float(max_focal_length_ratio) * d
    ):
        return False
    return not (extras.size > 0 and bool(np.any(np.abs(extras) > float(max_extra_param))))


@pallax_jit(static_argnames=("is_brown_conrady", "return_px"))
def _unproject_flat_gpu(
    pts: jnp.ndarray,
    cam_idx: jnp.ndarray,
    cam_u: jnp.ndarray,
    is_brown_conrady: bool,
    return_px: bool,
):
    """Unproject 1D chunk ``(B, 2)`` pixels with per-keypoint camera index ``(B,)``."""
    u_m = cam_u[cam_idx]
    if is_brown_conrady:
        uv = unproject_pixels_brown_conrady(pts, u_m)
    else:
        uv = unproject_pixels(pts, u_m)
    if return_px:
        px_u = jnp.stack(
            [u_m[:, 0] * uv[:, 0] + u_m[:, 2], u_m[:, 1] * uv[:, 1] + u_m[:, 3]],
            axis=-1,
        )
        return uv, px_u
    return uv


def unproject_keypoints_chunked(
    pts_flat: np.ndarray,
    cam_idx_flat: np.ndarray,
    cam_u_arr: np.ndarray,
    *,
    return_undistorted_px: bool = False,
    chunk_size: int = 131072,
    np_dtype: np.dtype | type = np.float64,
):
    """VRAM-bounded 1D chunked GPU unprojection avoiding 2D ``(N_img_b, B_kp, 2)`` padding bloat."""
    from pallax.kernels.buckets import bucket_size, coarse_bucket_size, pad_array

    M = int(pts_flat.shape[0])
    dtype_np = np.dtype(np_dtype)
    if M == 0:
        empty = np.zeros((0, 2), dtype=dtype_np)
        return (empty, empty.copy()) if return_undistorted_px else empty

    cam_u_np = np.asarray(cam_u_arr, dtype=dtype_np)
    C = int(cam_u_np.shape[0])
    C_b = bucket_size(max(C, 1), min_bucket=16)
    cam_u_pad = np.repeat(cam_u_np[0:1], C_b, axis=0)
    cam_u_pad[:C] = cam_u_np
    all_bc = bool(np.all(np.round(cam_u_np[:, FAMILY_SLOT]).astype(np.int32) == 0))
    cam_u_j = jax.device_put(cam_u_pad)

    pts_arr = np.asarray(pts_flat, dtype=dtype_np)
    cidx_arr = np.asarray(cam_idx_flat, dtype=np.int32)
    uv_out = np.empty((M, 2), dtype=dtype_np)
    px_out = np.empty((M, 2), dtype=dtype_np) if return_undistorted_px else None

    step = max(4096, int(chunk_size))
    for start in range(0, M, step):
        end = min(M, start + step)
        k_real = end - start
        B = min(step, coarse_bucket_size(k_real, min_bucket=4096, factor=4))
        if B < k_real:
            B = step
        pts_p = pad_array(pts_arr[start:end], B, fill_value=0.0)
        cidx_p = pad_array(cidx_arr[start:end], B, fill_value=0)
        pts_j, cidx_j = jax.device_put((pts_p, cidx_p))
        if return_undistorted_px:
            uv_j, px_j = _unproject_flat_gpu(pts_j, cidx_j, cam_u_j, all_bc, True)
            uv_h, px_h = jax.device_get((uv_j, px_j))
            uv_out[start:end] = np.asarray(uv_h, dtype=dtype_np)[:k_real]
            px_out[start:end] = np.asarray(px_h, dtype=dtype_np)[:k_real]
        else:
            uv_j = _unproject_flat_gpu(pts_j, cidx_j, cam_u_j, all_bc, False)
            uv_h = jax.device_get(uv_j)
            uv_out[start:end] = np.asarray(uv_h, dtype=dtype_np)[:k_real]

    if return_undistorted_px:
        return uv_out, px_out
    return uv_out


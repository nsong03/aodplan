"""The moving tweezer: an astigmatic Gaussian beam whose foci follow the chirp.

A chirped AOD acts as a cylindrical lens. For a crossed pair, each axis has its own
lens, and in the tweezer plane its focus shifts along the beam by

    Z_x = s_x (F / v) dX/dt,      Z_y = s_y (F / v) dY/dt

(Lu, Song et al., Optica Quantum 4, 241 (2026)), where F is the objective focal length, v the
acoustic velocity, dX/dt the tweezer velocity along that axis and s = +-1 a sign set
by the AOD orientation. Equal shifts are a plain defocus; unequal shifts are
astigmatism. The trap potential of a beam with foci at z = Z_x (for its x profile)
and z = Z_y (for its y profile) is

    U = -U0 (w0 / w_x(z)) (w0 / w_y(z)) exp(-2 x^2 / w_x^2 - 2 y^2 / w_y^2),
    w_x(z) = w0 sqrt(1 + ((z - Z_x) / z_R)^2),   likewise for y.
"""

from __future__ import annotations

import numpy as np

from .params import AOD, Tweezer

__all__ = ["focal_shifts", "potential", "force", "peak_depth_fraction"]


def focal_shifts(vx, vy, aod: AOD):
    """Focal shifts (Z_x, Z_y) in meters for tweezer velocity (vx, vy) in m/s.
    Four counter-chirped AODs (`params.FourAOD`) cancel them (`aod.lens_fraction`)."""
    k = aod.focus_per_velocity * aod.lens_fraction
    return aod.lens_sign[0] * k * np.asarray(vx), aod.lens_sign[1] * k * np.asarray(vy)


def _terms(rel, zx, zy, tw: Tweezer, depth: float):
    x, y, z = rel[..., 0], rel[..., 1], rel[..., 2]
    w2 = tw.waist**2
    ax = (z - zx) / tw.z_r
    ay = (z - zy) / tw.z_r
    qx = 1.0 + ax * ax
    qy = 1.0 + ay * ay
    u = -depth / np.sqrt(qx * qy) * np.exp(-2 * x * x / (w2 * qx) - 2 * y * y / (w2 * qy))
    return x, y, ax, ay, qx, qy, w2, u


def potential(rel, zx=0.0, zy=0.0, tw: Tweezer | None = None, depth: float | None = None):
    """Trap potential (J) at positions `rel` (..., 3) relative to the tweezer center."""
    tw = tw or Tweezer()
    return _terms(np.asarray(rel, float), zx, zy, tw, tw.depth if depth is None else depth)[-1]


def force(rel, zx=0.0, zy=0.0, tw: Tweezer | None = None, depth: float | None = None):
    """Force -grad U (N), shape (..., 3), and the potential (J)."""
    tw = tw or Tweezer()
    x, y, ax, ay, qx, qy, w2, u = _terms(np.asarray(rel, float), zx, zy, tw,
                                        tw.depth if depth is None else depth)
    zr = tw.z_r
    dudx = u * (-4 * x / (w2 * qx))
    dudy = u * (-4 * y / (w2 * qy))
    dudz = u * (-ax / (zr * qx) - ay / (zr * qy)
                + 4 * x * x * ax / (w2 * zr * qx * qx) + 4 * y * y * ay / (w2 * zr * qy * qy))
    return -np.stack([dudx, dudy, dudz], axis=-1), u


def peak_depth_fraction(zx, zy, tw: Tweezer | None = None) -> float:
    """Deepest on-axis potential of the astigmatic beam, relative to U0.

    Equal focal shifts (pure defocus) keep the full depth, just moved along z.
    Unequal shifts lower it: a separation of 2 z_R halves it.
    """
    tw = tw or Tweezer()
    lo, hi = min(zx, zy) - 3 * tw.z_r, max(zx, zy) + 3 * tw.z_r
    z = np.linspace(lo, hi, 2001)
    q = (1 + ((z - zx) / tw.z_r) ** 2) * (1 + ((z - zy) / tw.z_r) ** 2)
    return float(1 / np.sqrt(q.min()))

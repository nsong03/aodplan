"""Wave-optics check of the moving tweezer, straight from the RF waveforms.

The transport simulation treats the tweezer as a Gaussian beam with a chirp-dependent
focus. Here the focal field is computed without that approximation, following the
supplement of Lu, Song et al. (2026), Eqs. S7-S11: the acoustic wave under the beam at
time t is the RF played a little earlier, at t -+ u / v for a point u across the beam,
and the tweezer is the Fourier transform of the resulting pupil. All orders are
included: deflection, lens, coma. Weak drive, flat diffraction efficiency and an ideal
4f relay (`FourAOD.mismatch` is ignored) are assumed.
"""

from __future__ import annotations

import numpy as np

from ..physics.params import DEFAULT_CONFIG, PhysicsConfig
from .four_aod import FourAODProgram

__all__ = ["axis_profile"]


def axis_profile(program, x, z, t: float, axis: str = "x", tone: int = 0,
                 config: PhysicsConfig = DEFAULT_CONFIG, n_pupil: int = 801) -> np.ndarray:
    """Intensity |E(x, z)|^2 of one axis of one tweezer at time t, relative to the
    focus of the resting tweezer.

    x : positions along the axis (m), from the tweezer's commanded position.
    z : axial positions (m).
    The tweezer's intensity is the product of its x and y profiles.
    Returns an array (len(z), len(x)).
    """
    aod, tw = config.aod, config.tweezer
    lam, F, v = tw.wavelength, aod.focal_length, aod.acoustic_velocity
    R = lam * F / (np.pi * tw.waist)                     # 1/e^2 radius in the AOD
    u = np.linspace(-2.5 * R, 2.5 * R, n_pupil)
    second = program.cols if axis == "x" else program.rows

    def phase(prog, k, sign):
        """Phase of tone k across the beam, without the constant part and the tilt."""
        ph = prog.phases(t - sign * u / v)[:, k]
        f = prog.frequencies([t])[0, k]
        return ph - ph[n_pupil // 2] + sign * 2 * np.pi * f * u / v

    total = phase(second, tone, +1)
    if isinstance(program, FourAODProgram):
        total = total + phase(program.ax if axis == "x" else program.ay, 0, -1)
    pupil = np.exp(-(u / R) ** 2) * np.exp(-1j * total)
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float))
    k = 2 * np.pi / lam
    kernel = np.exp(-1j * k / F * np.outer(x, u))
    # sign of z chosen so that the chirp focuses at Z = +(lambda F^2 / v^2) df/dt
    curve = np.exp(1j * k / (2 * F**2) * np.outer(z, u**2))
    field = (curve[:, None, :] * pupil * kernel[None, :, :]).sum(-1)
    return np.abs(field) ** 2 / np.exp(-(u / R) ** 2).sum() ** 2

"""What a passing tweezer does to an atom sitting in a static trap.

A moving tweezer (depth U, waist w) that passes a static atom at closest distance b
and speed u gives it a sideways kick. In the impulse approximation,

    dp = U (4 b / w^2) exp(-2 b^2 / w^2) (w / u) sqrt(pi / 2),

and the energy the atom keeps is dp^2 / 2m times exp(-omega^2 tau^2 / 2), where
omega is the static trap frequency and tau = w / (sqrt(2) u) the duration of the
pass: slow passes are adiabatic and leave little energy behind. A pass closer than
`Losses.collision_distance` is not a kick but a capture, and the static atom is lost.

The closest approach of a tweezer to a site is found on each straight segment of
the path; the speed there comes from the path's ramp profile (zero at waypoints).
"""

from __future__ import annotations

import numpy as np

from .params import DEFAULT_CONFIG, KB, PhysicsConfig
from .trajectory import PROFILES, Path

__all__ = ["closest_approach", "pass_heating", "static_disturbance"]

_TAU = np.linspace(0, 1, 2001)
_S = {name: prof(_TAU)[0] for name, prof in PROFILES.items()}


def closest_approach(path: Path, sites_rc: np.ndarray, pitch: float):
    """Closest distance (m) of the path to each site and the tweezer speed (m/s)
    there. `sites_rc` are (row, col) offsets relative to the path's start."""
    sites = np.atleast_2d(np.asarray(sites_rc, float))
    best_d = np.full(len(sites), np.inf)
    best_u = np.zeros(len(sites))
    for a, b, T in zip(path.waypoints[:-1], path.waypoints[1:], path.durations, strict=True):
        d = b - a
        L2 = float(d @ d)
        lam = np.clip(((sites - a) @ d) / L2, 0.0, 1.0)
        dist = np.linalg.norm(sites - (a + lam[:, None] * d), axis=1) * pitch
        tau = np.interp(lam, _S[path.profile], _TAU)
        speed = np.sqrt(L2) * pitch * PROFILES[path.profile](tau)[1] / T
        better = dist < best_d
        best_d[better] = dist[better]
        best_u[better] = speed[better]
    return best_d, best_u


def pass_heating(b, u, config: PhysicsConfig = DEFAULT_CONFIG) -> np.ndarray:
    """Energy (J) a static atom keeps from one pass at distance b (m), speed u (m/s)."""
    b = np.asarray(b, float)
    u = np.maximum(np.asarray(u, float), 1e-9)
    tw, st, m = config.tweezer, config.lattice.trap, config.mass
    w = tw.waist
    dp = tw.depth * (4 * b / w**2) * np.exp(-2 * b * b / w**2) * (w / u) * np.sqrt(np.pi / 2)
    tau = w / (np.sqrt(2) * u)
    omega = st.radial_frequency(m)
    return dp * dp / (2 * m) * np.exp(-0.5 * (omega * tau) ** 2)


def static_disturbance(path: Path, tweezer_offsets: np.ndarray, static_rc: np.ndarray,
                       config: PhysicsConfig = DEFAULT_CONFIG, reach_sites: float = 1.5):
    """Effect of all tweezers of an aperture on the static atoms near their paths.

    tweezer_offsets : (K, 2) start sites (row, col) of the aperture's tweezers.
    static_rc       : (S, 2) sites of static atoms (not part of the move).
    Returns (heating in kelvin (S,), captured (S,) bool, capturing tweezer index
    (S,), -1 if none).
    """
    pitch = config.lattice.pitch
    static_rc = np.atleast_2d(np.asarray(static_rc, float)).reshape(-1, 2)
    heat = np.zeros(len(static_rc))
    captured = np.zeros(len(static_rc), bool)
    who = -np.ones(len(static_rc), int)
    if len(static_rc) == 0:
        return heat, captured, who
    lo = path.waypoints.min(0) - reach_sites
    hi = path.waypoints.max(0) + reach_sites
    for k, off in enumerate(np.asarray(tweezer_offsets, float)):
        rel = static_rc - off
        near = np.all((rel >= lo) & (rel <= hi), axis=1)
        if not near.any():
            continue
        # a tweezer's own start and end sites are pickup and landing, not passes
        end = np.round(path.waypoints[-1])
        near &= ~np.all(rel == 0, axis=1) & ~np.all(rel == end, axis=1)
        if not near.any():
            continue
        idx = np.nonzero(near)[0]
        d, u = closest_approach(path, rel[idx], pitch)
        heat[idx] += pass_heating(d, u, config) / (3 * KB)
        cap = d < config.losses.collision_distance
        newly = idx[cap & ~captured[idx]]
        captured[newly] = True
        who[newly] = k
    return heat, captured, who

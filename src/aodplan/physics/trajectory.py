"""Tweezer trajectories: piecewise minimum-jerk paths through the lattice.

A move is a sequence of straight segments between waypoints (in lattice units,
relative to the start site). The tweezer starts and stops at rest on every
waypoint, and each segment follows the minimum-jerk profile

    s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5,   tau = t / T_segment,

which has zero velocity and acceleration at both ends. Segment durations scale as
the square root of their length (the time-optimal scaling at a fixed peak
acceleration), normalised to the move's total duration.

Path kinds, for a shift (dr, dc):

    "L"        lift half a site diagonally, column leg, row leg, set down
               (the fast model's path: legs run between rows and columns)
    "straight" lift half a site, one straight segment, set down (both AODs chirp
               together). The lift (one of the eight half-site offsets) is chosen
               to keep the straight segment as far from lattice sites as possible:
               a 45-degree line through plaquette centres would run over sites,
               so a diagonal move lifts along one axis only.
    "direct"   one straight segment from start to end with no lift
               (free space, or for single-site hops)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["min_jerk", "Path", "make_path", "PATH_KINDS", "clearance", "best_lift"]

PATH_KINDS = ("L", "straight", "direct")


def min_jerk(tau):
    """(s, ds/dtau, d2s/dtau2, d3s/dtau3) of the minimum-jerk profile."""
    tau = np.clip(np.asarray(tau, float), 0.0, 1.0)
    t2, t3 = tau * tau, tau * tau * tau
    s = 10 * t3 - 15 * t3 * tau + 6 * t3 * t2
    v = 30 * t2 - 60 * t3 + 30 * t2 * t2
    a = 60 * tau - 180 * t2 + 120 * t3
    j = 60 - 360 * tau + 360 * t2
    return s, v, a, j


@dataclass(frozen=True)
class Path:
    """A piecewise minimum-jerk path.

    waypoints : (K + 1, 2) array of (row, col) offsets in lattice units.
    durations : (K,) segment durations (s).
    """

    waypoints: np.ndarray
    durations: np.ndarray

    @property
    def duration(self) -> float:
        return float(np.sum(self.durations))

    @property
    def lengths(self) -> np.ndarray:
        """Segment lengths in lattice units."""
        return np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1)

    @property
    def length(self) -> float:
        return float(self.lengths.sum())

    def state(self, t, pitch: float, angle: float = 0.0):
        """Position, velocity and acceleration (each (..., 2) as (x, y) in SI units,
        in the AOD frame) at times t. With angle 0, x follows columns and y rows;
        `angle` (degrees) rotates the lattice relative to the AOD axes."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        T = self.durations[k]
        tau = (t - edges[k]) / T
        s, v, a, _ = min_jerk(tau)
        p0 = self.waypoints[k]
        d = self.waypoints[k + 1] - p0
        pos_rc = p0 + d * s[..., None]
        vel_rc = d * (v / T)[..., None]
        acc_rc = d * (a / T**2)[..., None]
        th = np.deg2rad(angle)
        cs, sn = np.cos(th), np.sin(th)

        def xy(v):
            r, c = v[..., 0], v[..., 1]
            return np.stack([c * cs - r * sn, c * sn + r * cs], axis=-1) * pitch

        return xy(pos_rc), xy(vel_rc), xy(acc_rc)

    def peak_speed(self, pitch: float) -> float:
        """Largest tweezer speed along the path (m/s)."""
        return float(np.max(1.875 * self.lengths * pitch / self.durations, initial=0.0))


def clearance(a, b, exclude=()) -> float:
    """Smallest distance (in sites) from segment a-b to any lattice site not in
    `exclude`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    lo = np.floor(np.minimum(a, b)) - 1
    hi = np.ceil(np.maximum(a, b)) + 1
    rr, cc = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
    sites = np.stack([rr.ravel(), cc.ravel()], 1)
    for e in exclude:
        sites = sites[~np.all(sites == np.asarray(e), axis=1)]
    d = b - a
    L2 = float(d @ d)
    lam = np.clip(((sites - a) @ d) / L2, 0, 1) if L2 > 0 else np.zeros(len(sites))
    return float(np.min(np.linalg.norm(sites - (a + lam[:, None] * d), axis=1)))


def best_lift(dr: int, dc: int) -> tuple[float, float]:
    """The half-site lift that keeps a straight (dr, dc) segment clearest of sites."""
    cands = [(r, c) for r in (-0.5, 0.0, 0.5) for c in (-0.5, 0.0, 0.5) if (r, c) != (0, 0)]

    def score(h):
        seg = clearance(h, (dr + h[0], dc + h[1]), exclude=[(0, 0), (dr, dc)])
        toward = (np.sign(h[0]) == np.sign(dr)) + (np.sign(h[1]) == np.sign(dc))
        return (round(seg, 6), toward, -abs(h[0]) - abs(h[1]))

    return max(cands, key=score)


def _hop(d: int) -> float:
    return 0.5 if d >= 0 else -0.5


def make_path(dr: int, dc: int, kind: str = "L", duration: float = 100e-6) -> Path:
    """The path of a move by (dr, dc) sites. See the module docstring for kinds."""
    if kind not in PATH_KINDS:
        raise ValueError(f"kind must be one of {PATH_KINDS}")
    if kind == "direct":
        pts = [(0.0, 0.0), (float(dr), float(dc))]
    else:
        hr, hc = _hop(dr), _hop(dc)
        pts = [(0.0, 0.0), (hr, hc)]
        if kind == "L":
            if dc:
                pts.append((hr, dc + hc))
            if dr:
                pts.append((dr + hr, dc + hc))
        else:
            hr, hc = best_lift(dr, dc)
            pts = [(0.0, 0.0), (hr, hc)]
            if dr or dc:
                pts.append((dr + hr, dc + hc))
        pts.append((float(dr), float(dc)))
    wp = np.array(pts, float)
    lengths = np.linalg.norm(np.diff(wp, axis=0), axis=1)
    keep = lengths > 1e-12
    wp = np.concatenate([wp[:1], wp[1:][keep]])
    lengths = lengths[keep]
    if len(lengths) == 0:
        raise ValueError("a move must go somewhere")
    w = np.sqrt(lengths)
    return Path(wp, duration * w / w.sum())

"""Classical Monte Carlo of atoms carried by a moving tweezer.

Each atom is a point particle in the potential of the moving AOD tweezer (an
astigmatic Gaussian whose foci follow the chirp, see `beam`) plus the static traps
of the lattice sites it flies past. We integrate Newton's equations with velocity
Verlet, starting from thermal positions and velocities, and at the end check whether
each atom is still bound to the tweezer and how much energy it gained.

Energies are measured from the bottom of the trap, so a thermal atom has on average
E = 3 k_B T in the harmonic approximation; we report temperatures as E / (3 k_B).
The static traps at the move's own start and end sites are left out: the handoffs
there are a separate loss channel (`Losses.transfer_survival`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import beam
from .params import DEFAULT_CONFIG, KB, PhysicsConfig
from .trajectory import Path

__all__ = ["TransportResult", "sample_thermal", "sample_energy", "nearby_static_sites",
           "simulate_transport", "simulate_depth_change"]


@dataclass
class TransportResult:
    """Outcome of one transport simulation.

    survived    : (N,) bool, still bound to the tweezer at the end and with less
                  energy than the static trap it is dropped into can hold.
    energy_in   : (N,) initial energy above the trap bottom (J).
    energy_out  : (N,) final energy above the trap bottom (J); nan if lost.
    max_defocus : largest mean focal shift during the move (m).
    max_astig   : largest focal-shift difference |Z_x - Z_y| (m).
    trace       : optional (times, mean position, focal shifts) for plotting.
    """

    survived: np.ndarray
    energy_in: np.ndarray
    energy_out: np.ndarray
    max_defocus: float
    max_astig: float
    trace: dict | None = None

    @property
    def survival(self) -> float:
        return float(self.survived.mean())

    @property
    def temperature_in(self) -> np.ndarray:
        return self.energy_in / (3 * KB)

    @property
    def temperature_out(self) -> np.ndarray:
        return self.energy_out / (3 * KB)

    def mean_temperature_out(self) -> float:
        t = self.temperature_out[self.survived]
        return float(t.mean()) if t.size else float("nan")


def sample_thermal(temperatures, config: PhysicsConfig = DEFAULT_CONFIG, rng=None):
    """Thermal positions and velocities in a static tweezer, one atom per entry of
    `temperatures` (K). Harmonic sampling, rejecting unbound draws.
    Returns (pos (N, 3), vel (N, 3), energy above trap bottom (N,))."""
    rng = np.random.default_rng(rng)
    T = np.atleast_1d(np.asarray(temperatures, float))
    m, tw = config.mass, config.tweezer
    wr, wz = tw.radial_frequency(m), tw.axial_frequency(m)
    pos = np.empty((len(T), 3))
    vel = np.empty((len(T), 3))
    todo = np.arange(len(T))
    for _ in range(100):
        if todo.size == 0:
            break
        kt = KB * T[todo]
        sx = np.sqrt(kt / (m * wr**2))
        sz = np.sqrt(kt / (m * wz**2))
        sv = np.sqrt(kt / m)
        p = rng.normal(size=(todo.size, 3)) * np.stack([sx, sx, sz], 1)
        v = rng.normal(size=(todo.size, 3)) * sv[:, None]
        e = 0.5 * m * (v**2).sum(1) + beam.potential(p, tw=tw)
        ok = e < -0.02 * tw.depth
        pos[todo[ok]], vel[todo[ok]] = p[ok], v[ok]
        todo = todo[~ok]
    if todo.size:
        raise RuntimeError("temperature too high to sample bound atoms")
    energy = 0.5 * m * (vel**2).sum(1) + beam.potential(pos, tw=tw) + tw.depth
    return pos, vel, energy


def sample_energy(temperatures, config: PhysicsConfig = DEFAULT_CONFIG, rng=None):
    """Positions and velocities of atoms with a definite energy, one atom per entry of
    `temperatures`: each gets exactly E = 3 k_B T above the trap bottom, split at random
    between the three axes and between potential and kinetic energy.

    Use it for an atom whose energy is already known (after an earlier move, say). A
    thermal draw (`sample_thermal`) would give it a new random energy, as if it had
    thermalised, which a single trapped atom does not do.
    Returns (pos (N, 3), vel (N, 3), energy above trap bottom (N,))."""
    rng = np.random.default_rng(rng)
    E = 3 * KB * np.atleast_1d(np.asarray(temperatures, float))
    m, tw = config.mass, config.tweezer
    if np.any(E >= 0.98 * tw.depth):
        raise ValueError("energy above the trap depth")
    n = rng.normal(size=(len(E), 6))
    n /= np.linalg.norm(n, axis=1)[:, None]
    wr, wz = tw.radial_frequency(m), tw.axial_frequency(m)
    a = np.sqrt(2 * E / m)[:, None]
    p, v = a * n[:, :3] / np.array([wr, wr, wz]), a * n[:, 3:]

    def energy(s):
        s = s[:, None]
        return (0.5 * m * ((s * v) ** 2).sum(1) + beam.potential(s * p, tw=tw) + tw.depth)

    # the real trap is softer than the harmonic one: stretch until the energy is E
    lo, hi = np.full(len(E), 0.5), np.ones(len(E))
    while np.any(short := energy(hi) < E):
        hi = np.where(short, 1.5 * hi, hi)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        above = energy(mid) > E
        lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
    s = 0.5 * (lo + hi)
    return s[:, None] * p, s[:, None] * v, energy(s)


def nearby_static_sites(path: Path, radius_sites: float = 1.6, exclude_ends: bool = True):
    """Lattice sites (row, col offsets) within `radius_sites` of the path."""
    pts = []
    for a, b in zip(path.waypoints[:-1], path.waypoints[1:], strict=True):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) * 8)) + 1)
        pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    pts = np.concatenate(pts)
    lo = np.floor(pts.min(0) - radius_sites).astype(int)
    hi = np.ceil(pts.max(0) + radius_sites).astype(int)
    rr, cc = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
    sites = np.stack([rr.ravel(), cc.ravel()], 1)
    d = np.sqrt(((sites[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(1)
    keep = d <= radius_sites
    if exclude_ends:
        end = np.round(path.waypoints[-1]).astype(int)
        keep &= ~np.all(sites == 0, axis=1) & ~np.all(sites == end, axis=1)
    return sites[keep]


def _integrate_numpy(r, v, X, zx, zy, sites, reach, dt, m, u0, w0, zr, su0, sw0, szr):
    """Velocity Verlet for all atoms along the precomputed tweezer track X (steps, 2).
    Returns final positions, velocities and the mean position at every step."""
    from types import SimpleNamespace

    tw = SimpleNamespace(depth=u0, waist=w0, z_r=zr)
    st = SimpleNamespace(depth=su0, waist=sw0, z_r=szr)

    def accel(r, k):
        rel = r.copy()
        rel[:, :2] -= X[k]
        f, _ = beam.force(rel, zx[k], zy[k], tw)
        if len(sites):
            # only static traps near the tweezer matter (bound atoms stay close to it)
            near = sites[np.hypot(sites[:, 0] - X[k, 0], sites[:, 1] - X[k, 1]) < reach]
            if len(near):
                rel_s = np.empty((r.shape[0], len(near), 3))
                rel_s[..., :2] = r[:, None, :2] - near[None, :, :]
                rel_s[..., 2] = r[:, None, 2]
                fs, _ = beam.force(rel_s, 0.0, 0.0, st)
                f = f + fs.sum(1)
        return f / m

    mean = np.empty((len(X), 3))
    mean[0] = r.mean(0)
    a = accel(r, 0)
    for k in range(1, len(X)):
        r += v * dt + 0.5 * a * dt * dt
        a_new = accel(r, k)
        v += 0.5 * (a + a_new) * dt
        a = a_new
        mean[k] = r.mean(0)
    return r, v, mean


def _make_numba():
    """The same integrator compiled with numba, or None if numba is not installed or
    AODPLAN_NO_NUMBA is set. About 10 times faster; same trajectories to rounding."""
    import os

    if os.environ.get("AODPLAN_NO_NUMBA"):
        return None
    try:
        from numba import njit
    except ImportError:
        return None

    @njit(cache=True)
    def one(x, y, z, zx, zy, u0, w0, zr):
        w2 = w0 * w0
        ax, ay = (z - zx) / zr, (z - zy) / zr
        qx, qy = 1.0 + ax * ax, 1.0 + ay * ay
        u = -u0 / np.sqrt(qx * qy) * np.exp(-2 * x * x / (w2 * qx) - 2 * y * y / (w2 * qy))
        gx = u * (-4 * x / (w2 * qx))
        gy = u * (-4 * y / (w2 * qy))
        gz = u * (-ax / (zr * qx) - ay / (zr * qy) + 4 * x * x * ax / (w2 * zr * qx * qx)
                  + 4 * y * y * ay / (w2 * zr * qy * qy))
        return -gx, -gy, -gz

    @njit(cache=True)
    def integrate(r, v, X, zx, zy, sites, reach, dt, m, u0, w0, zr, su0, sw0, szr):
        n, steps, ns = r.shape[0], X.shape[0], sites.shape[0]
        mean = np.zeros((steps, 3))
        acc = np.zeros((n, 3))
        near = np.empty(ns, np.int64)
        for k in range(steps):
            c = 0
            for s in range(ns):
                if np.hypot(sites[s, 0] - X[k, 0], sites[s, 1] - X[k, 1]) < reach:
                    near[c] = s
                    c += 1
            for i in range(n):
                if k:
                    for d in range(3):
                        r[i, d] += v[i, d] * dt + 0.5 * acc[i, d] * dt * dt
                fx, fy, fz = one(r[i, 0] - X[k, 0], r[i, 1] - X[k, 1], r[i, 2],
                                 zx[k], zy[k], u0, w0, zr)
                for q in range(c):
                    s = near[q]
                    hx, hy, hz = one(r[i, 0] - sites[s, 0], r[i, 1] - sites[s, 1], r[i, 2],
                                     0.0, 0.0, su0, sw0, szr)
                    fx, fy, fz = fx + hx, fy + hy, fz + hz
                new = (fx / m, fy / m, fz / m)
                for d in range(3):
                    if k:
                        v[i, d] += 0.5 * (acc[i, d] + new[d]) * dt
                    acc[i, d] = new[d]
                    mean[k, d] += r[i, d] / n
        return r, v, mean

    return integrate


_integrate_numba = _make_numba()


def simulate_transport(path: Path, temperatures, config: PhysicsConfig = DEFAULT_CONFIG,
                       rng=None, static_traps: bool = True, record: bool = False,
                       lens=None, ensemble: str = "thermal") -> TransportResult:
    """Carry thermal atoms along `path` and report survival and heating.

    temperatures : initial temperature of each simulated atom (K); an int n means n
                   atoms at the configured initial temperature.
    static_traps : include the static traps of lattice sites near the path.
    record       : keep a trace of the mean atom position and the focal shifts.
    lens         : optional function (zx, zy) -> (zx, zy) applied to the chirp
                   focal shifts, for experiments; for example
                   `lambda zx, zy: ((zx + zy) / 2,) * 2` keeps only the defocus.
    ensemble     : "thermal": each atom is drawn from a thermal distribution at its
                   temperature (freshly loaded atoms). "energy": each atom has exactly
                   the energy 3 k_B T (atoms whose energy is known from earlier moves).
    """
    if ensemble not in ("thermal", "energy"):
        raise ValueError(f"ensemble must be 'thermal' or 'energy', got {ensemble!r}")
    rng = np.random.default_rng(rng)
    if np.isscalar(temperatures) and float(temperatures).is_integer() and temperatures >= 1:
        temperatures = np.full(int(temperatures), config.losses.initial_temperature)
    sample = sample_thermal if ensemble == "thermal" else sample_energy
    pos, vel, e_in = sample(temperatures, config, rng)
    m, tw, aod = config.mass, config.tweezer, config.aod
    pitch = config.lattice.pitch
    angle = config.lattice.angle
    wr = tw.radial_frequency(m)
    dt0 = 2 * np.pi / wr / config.numerics.steps_per_period
    n_steps = max(8, int(np.ceil(path.duration / dt0)))
    dt = path.duration / n_steps

    if static_traps:
        sites = nearby_static_sites(path)
        s_xy = config.lattice.to_xy(sites) if len(sites) else np.zeros((0, 2))
    else:
        s_xy = np.zeros((0, 2))
    s_tw = config.lattice.trap
    reach = 4.0 * max(tw.waist, s_tw.waist)

    # the tweezer's track, evaluated once for all steps
    times = np.arange(n_steps + 1) * dt
    X, V, _ = path.state(times, pitch, angle)
    zx, zy = beam.focal_shifts(V[:, 0], V[:, 1], aod)
    if lens is not None:
        pairs = np.array([lens(a, b) for a, b in zip(zx, zy, strict=True)], float)
        zx, zy = pairs[:, 0], pairs[:, 1]
    max_def = float(np.abs(0.5 * (zx[1:] + zy[1:])).max())
    max_ast = float(np.abs(zx[1:] - zy[1:]).max())
    integrate = _integrate_numba if _integrate_numba is not None else _integrate_numpy
    r, v, mean = integrate(pos.copy(), vel.copy(), X, zx, zy, s_xy, reach, dt, m,
                           tw.depth, tw.waist, tw.z_r, s_tw.depth, s_tw.waist, s_tw.z_r)
    trace = ({"t": times[1:], "x": mean[1:, 0], "y": mean[1:, 1], "z": mean[1:, 2],
              "zx": zx[1:], "zy": zy[1:]} if record else None)

    X_end, _, _ = path.state(path.duration, pitch, angle)
    rel = r.copy()
    rel[:, 0] -= X_end[0]
    rel[:, 1] -= X_end[1]
    e_bound = 0.5 * m * (v**2).sum(1) + beam.potential(rel, tw=tw)
    # the atom must stay bound to the tweezer, and be cold enough for the static trap
    # it is dropped into (a shallower trap holds less energy)
    e_rel = e_bound + tw.depth
    survived = (e_bound < 0) & (e_rel < config.lattice.trap.depth)
    e_out = np.where(survived, e_rel, np.nan)
    return TransportResult(survived, e_in, e_out, max_def, max_ast, trace)


def simulate_depth_change(depth, duration: float, temperatures,
                          config: PhysicsConfig = DEFAULT_CONFIG, rng=None) -> TransportResult:
    """Atoms in a tweezer that stays put while its depth changes.

    depth        : function t (s) -> depth relative to the configured U0, for t in
                   [0, duration]; it should end at 1 (survival and temperature are
                   judged in the full-depth trap). A dip from a phase jump, a flicker
                   or an amplitude ramp, for example (`aodplan.rf.correction`).
    temperatures : initial temperature of each atom (K); an int n means n atoms at
                   the configured initial temperature.
    Returns a `TransportResult` (no focal shifts, no static traps): survived means
    still bound at the end.
    """
    rng = np.random.default_rng(rng)
    if np.isscalar(temperatures) and float(temperatures).is_integer() and temperatures >= 1:
        temperatures = np.full(int(temperatures), config.losses.initial_temperature)
    pos, vel, e_in = sample_thermal(temperatures, config, rng)
    m, tw = config.mass, config.tweezer
    dt0 = 2 * np.pi / tw.radial_frequency(m) / config.numerics.steps_per_period
    n_steps = max(8, int(np.ceil(duration / dt0)))
    dt = duration / n_steps

    def accel(r, t):
        f, _ = beam.force(r, 0.0, 0.0, tw, depth=tw.depth * float(depth(t)))
        return f / m

    r, v = pos.copy(), vel.copy()
    a = accel(r, 0.0)
    for k in range(1, n_steps + 1):
        r += v * dt + 0.5 * a * dt * dt
        a_new = accel(r, k * dt)
        v += 0.5 * (a + a_new) * dt
        a = a_new
    e_bound = 0.5 * m * (v**2).sum(1) + beam.potential(r, tw=tw)
    survived = e_bound < 0
    e_out = np.where(survived, e_bound + tw.depth, np.nan)
    return TransportResult(survived, e_in, e_out, 0.0, 0.0, None)

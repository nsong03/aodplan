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

__all__ = ["TransportResult", "sample_thermal", "nearby_static_sites", "simulate_transport",
           "simulate_depth_change"]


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


def simulate_transport(path: Path, temperatures, config: PhysicsConfig = DEFAULT_CONFIG,
                       rng=None, static_traps: bool = True, record: bool = False,
                       lens=None) -> TransportResult:
    """Carry thermal atoms along `path` and report survival and heating.

    temperatures : initial temperature of each simulated atom (K); an int n means n
                   atoms at the configured initial temperature.
    static_traps : include the static traps of lattice sites near the path.
    record       : keep a trace of the mean atom position and the focal shifts.
    lens         : optional function (zx, zy) -> (zx, zy) applied to the chirp
                   focal shifts, for experiments; for example
                   `lambda zx, zy: ((zx + zy) / 2,) * 2` keeps only the defocus.
    """
    rng = np.random.default_rng(rng)
    if np.isscalar(temperatures) and float(temperatures).is_integer() and temperatures >= 1:
        temperatures = np.full(int(temperatures), config.losses.initial_temperature)
    pos, vel, e_in = sample_thermal(temperatures, config, rng)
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

    def accel(r, t):
        X, V, _ = path.state(t, pitch, angle)
        zx, zy = beam.focal_shifts(V[0], V[1], aod)
        if lens is not None:
            zx, zy = lens(zx, zy)
        rel = r.copy()
        rel[:, 0] -= X[0]
        rel[:, 1] -= X[1]
        f, _ = beam.force(rel, zx, zy, tw)
        if len(s_xy):
            # only static traps near the tweezer matter (bound atoms stay close to it)
            near = s_xy[np.hypot(s_xy[:, 0] - X[0], s_xy[:, 1] - X[1]) < reach]
            if len(near):
                rel_s = np.empty((r.shape[0], len(near), 3))
                rel_s[..., 0] = r[:, None, 0] - near[None, :, 0]
                rel_s[..., 1] = r[:, None, 1] - near[None, :, 1]
                rel_s[..., 2] = r[:, None, 2]
                fs, _ = beam.force(rel_s, 0.0, 0.0, s_tw)
                f = f + fs.sum(1)
        return f / m, zx, zy

    r = pos.copy()
    v = vel.copy()
    a, zx, zy = accel(r, 0.0)
    max_def = max_ast = 0.0
    trace = {"t": [], "x": [], "y": [], "z": [], "zx": [], "zy": []} if record else None
    for k in range(1, n_steps + 1):
        t = k * dt
        r += v * dt + 0.5 * a * dt * dt
        a_new, zx, zy = accel(r, t)
        v += 0.5 * (a + a_new) * dt
        a = a_new
        max_def = max(max_def, abs(0.5 * (zx + zy)))
        max_ast = max(max_ast, abs(zx - zy))
        if record:
            trace["t"].append(t)
            for key, val in (("x", r[:, 0].mean()), ("y", r[:, 1].mean()), ("z", r[:, 2].mean()),
                             ("zx", float(zx)), ("zy", float(zy))):
                trace[key].append(val)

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
    if record:
        trace = {k: np.asarray(val) for k, val in trace.items()}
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

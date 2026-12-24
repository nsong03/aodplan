"""Schedulers: choose each move's path and duration.

A planner decides *which* atoms move where. A scheduler decides *how*: the path the
tweezers take (see `physics.trajectory`) and how long the move lasts. Faster is
better for the clock but worse for the atoms, so the default scheduler picks the
duration with the lowest expected cost on the move's measured survival curve.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..core.moves import RectMove
from ..core.timing import DEFAULT_HARDWARE, Hardware
from ..physics.dynamics import simulate_transport
from ..physics.kernel import (
    MODEL_VERSION,
    KernelCache,
    canonical_shift,
    default_cache_dir,
    quantize_duration,
)
from ..physics.params import DEFAULT_CONFIG, PhysicsConfig
from ..physics.trajectory import Path, make_path

__all__ = ["ScheduledMove", "Scheduler", "TimeLawScheduler", "SurvivalScheduler"]


@dataclass(frozen=True)
class ScheduledMove:
    """A move with its path kind and duration (transport only, handoffs excluded)."""

    move: RectMove
    kind: str
    duration: float

    @property
    def path(self) -> Path:
        return make_path(self.move.dr, self.move.dc, self.kind, self.duration)


class Scheduler(ABC):
    """Assigns a path kind and duration to each move."""

    @abstractmethod
    def schedule(self, move: RectMove, occ: np.ndarray | None = None,
                 temps: np.ndarray | None = None) -> ScheduledMove:
        """Schedule one move given the current occupancy and atom temperatures."""


class TimeLawScheduler(Scheduler):
    """The fast model's timing: each leg of an L-path takes sqrt((n + 1) pitch / a).

    With `factor` > 1 every move is slowed down by that factor.
    """

    def __init__(self, hardware: Hardware = DEFAULT_HARDWARE, factor: float = 1.0,
                 kind: str = "L"):
        self.hardware, self.factor, self.kind = hardware, factor, kind

    def schedule(self, move, occ=None, temps=None):
        hw = self.hardware
        t = sum(np.sqrt((abs(n) + hw.half_hop) * hw.lattice_pitch / hw.max_accel)
                for n in (move.dr, move.dc) if n)
        return ScheduledMove(move, self.kind, quantize_duration(self.factor * t))


@dataclass
class SurvivalScheduler(Scheduler):
    """Durations from the measured survival curve of each kind of move.

    For each motion class (path kind, shift) it measures, once, the transport survival
    S(T) of thermal clouds at a few temperatures (`temps`) on a grid of durations T with
    a Monte Carlo, and caches the curves. A move is then given

    * rule "cost" (default): the duration that minimises the expected cost
      T + loss_cost x (sum over the carried atoms of 1 - S(T), interpolated between the
      curves of the two temperatures around the atom's), where
      loss_cost is the time a lost atom is worth (default 10 ms, the grading's cost of
      a defect). This is robust to survival curves that level off below any fixed
      target, as long moves through a lattice do.
    * rule "target": the shortest duration with S >= target on every curve that the
      carried atoms need, at that duration and the next one on the grid.

    Temperatures are the ones a controller predicts (`ArrayState.expected`), not the
    simulated energies.

    Among the allowed path kinds it takes the cheaper, and it never uses a straight
    path that would capture a static atom.

    reference_temperature : the lowest temperature (K), used for atoms that are colder or
                            of unknown temperature; default: what an image leaves
                            (20 uK).
    temps                 : temperatures of the measured clouds, in units of the lowest.
    probe_atoms           : Monte Carlo atoms per point of a survival curve.
    refine_atoms          : atoms at the points that decide a choice (the chosen
                            duration and the one before it): the chosen point is
                            then known to about 1 / refine_atoms.
    t_min, t_max, n_grid  : the duration grid (geometric).
    cache_file            : JSON file keeping the curves between runs; by default
                            in the kernel cache folder (`physics.kernel.default_cache_dir`).
    """

    config: PhysicsConfig = DEFAULT_CONFIG
    rule: str = "cost"
    loss_cost: float = 10e-3
    target: float = 0.999
    reference_temperature: float | None = None
    kinds: tuple[str, ...] = ("L", "straight")
    probe_atoms: int = 96
    refine_atoms: int = 384
    t_min: float = 40e-6
    t_max: float = 1.2e-3
    n_grid: int = 14
    cache_file: str | None = None
    kernels: KernelCache | None = field(default=None, repr=False)
    temps: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
    _curves: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        import json
        import os

        if self.rule not in ("cost", "target"):
            raise ValueError("rule must be 'cost' or 'target'")
        directory = default_cache_dir()
        if self.cache_file is None and directory:
            span = ("" if (self.t_min, self.t_max) == (40e-6, 1.2e-3)
                    else f"_{self.t_min * 1e6:.0f}_{self.t_max * 1e6:.0f}")
            self.cache_file = os.path.join(
                directory,
                f"curves_v{MODEL_VERSION}_{self.config.key()}_{self._ref():.2e}"
                f"_{self.probe_atoms}_{self.refine_atoms}_{self.n_grid}{span}.jsonl")
        if self.cache_file and os.path.exists(self.cache_file):
            with open(self.cache_file) as f:
                for line in f:
                    try:
                        (kind, dr, dc, tb), new = json.loads(line)
                    except ValueError:              # cut short by an interrupted run
                        continue
                    new, key = np.array(new, float), (kind, dr, dc, tb)
                    old = self._curves.get(key, new)
                    self._curves[key] = np.where(new[1] > old[1], new, old)

    def _save(self, key) -> None:
        """Append one survival curve to `cache_file`. Several processes can share the
        file: on loading, the entry with the most simulated atoms counts."""
        import json
        import os

        if not self.cache_file:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_file)), exist_ok=True)
        with open(self.cache_file, "a") as f:
            f.write(json.dumps([key, self._curves[key].tolist()]) + "\n")

    def _ref(self) -> float:
        L = self.config.losses
        return self.reference_temperature or L.initial_temperature + L.image_heating

    def grid(self) -> np.ndarray:
        """The durations at which survival curves are measured."""
        g = np.geomspace(self.t_min, self.t_max, self.n_grid)
        return np.array([quantize_duration(t) for t in g])

    def _bin(self, temp) -> float:
        """The first measured temperature at or above `temp` (the highest if none is)."""
        grid = self._ref() * np.asarray(self.temps)
        if temp is None or not np.isfinite(temp):
            return float(grid[0])
        return float(grid[min(np.searchsorted(grid, temp * (1 - 1e-9)), len(grid) - 1)])

    def _weights(self, temps) -> dict:
        """Atoms at `temps` shared out between the measured temperatures around each:
        {temperature: number of atoms, not whole in general}."""
        grid = self._ref() * np.asarray(self.temps)
        x = np.clip(np.interp(np.ravel(temps), grid, np.arange(len(grid))), 0, len(grid) - 1)
        lo = np.minimum(x.astype(int), len(grid) - 2)
        w = np.bincount(lo, 1 - (x - lo), len(grid)) + np.bincount(lo + 1, x - lo, len(grid))
        return {float(grid[k]): float(w[k]) for k in np.nonzero(w > 1e-9)[0]}

    def curve(self, kind: str, dr: int, dc: int, temp: float | None = None) -> np.ndarray:
        """Survival at each duration of `grid()`, measured at `temp` rounded up to one of
        the scheduler's temperatures (the lowest by default)."""
        dr, dc = canonical_shift(dr, dc)
        tb = self._bin(temp)
        key = (kind, dr, dc, round(tb * 1e6, 3))
        if key not in self._curves:
            surv = [self._probe(kind, dr, dc, T, tb, self.probe_atoms, 1) for T in self.grid()]
            self._curves[key] = np.array([surv, [self.probe_atoms] * len(surv)], float)
            self._save(key)
        return self._curves[key][0]

    def _probe(self, kind, dr, dc, T, tb, n, seed) -> float:
        """Survival of n thermal atoms at `tb`, leaving out those with more energy than a
        static trap holds: such atoms were lost before the move."""
        res = simulate_transport(make_path(dr, dc, kind, T), np.full(n, tb), self.config,
                                 rng=seed)
        held = res.energy_in < self.config.lattice.trap.depth
        return float(res.survived[held].mean())

    def _refine(self, kind, dr, dc, temp, j) -> None:
        """Add Monte Carlo atoms at grid point j, up to refine_atoms in all."""
        dr, dc = canonical_shift(dr, dc)
        tb = self._bin(temp)
        key = (kind, dr, dc, round(tb * 1e6, 3))
        S, n = self._curves[key]
        extra = int(self.refine_atoms - n[j])
        if extra <= 0:
            return
        s_new = self._probe(kind, dr, dc, self.grid()[j], tb, extra, 2 + int(n[j]))
        S[j] = (S[j] * n[j] + s_new * extra) / (n[j] + extra)
        n[j] += extra
        self._save(key)

    def choose(self, kind: str, dr: int, dc: int, temp=None,
               n_carried: int = 1) -> tuple[float, float]:
        """(duration, expected cost in seconds) for this move.

        temp : temperature expected of the carried atoms (K): one number for all
               `n_carried` of them, or an array with one entry per atom. None: the
               scheduler's lowest."""
        if temp is None or np.ndim(temp) == 0:
            bins = {b: n_carried * w for b, w in
                    self._weights(self._ref() if temp is None else temp).items()}
        else:
            bins = self._weights(temp)
        g = self.grid()
        key = (kind, *canonical_shift(dr, dc))
        for _ in range(len(g)):
            i = self._pick(g, self._losses(kind, dr, dc, bins))
            todo = []
            for b in bins:
                S, n = self._curves[(*key, round(b * 1e6, 3))]
                todo += [(b, j) for j in (i - 1, i)
                         if j >= 0 and n[j] < self.refine_atoms and S[j] >= 0.5]
            if not todo:
                break
            for b, j in todo:
                self._refine(kind, dr, dc, b, j)
        losses = self._losses(kind, dr, dc, bins)
        i = self._pick(g, losses)
        return float(g[i]), float(g[i] + self.loss_cost * losses[0][i])

    def _losses(self, kind, dr, dc, bins) -> tuple[np.ndarray, np.ndarray]:
        """(expected number of atoms lost, survival on the worst curve) at each duration."""
        curves = {b: self.curve(kind, dr, dc, b) for b in bins}
        return (sum(n * (1 - curves[b]) for b, n in bins.items()),
                np.min(list(curves.values()), axis=0))

    def _pick(self, g, losses) -> int:
        lost, S = losses
        if self.rule == "cost":
            return int(np.argmin(g + self.loss_cost * lost))
        ok = (S >= self.target) & (np.append(S[1:], S[-1]) >= self.target)
        return int(np.argmax(ok)) if ok.any() else int(np.argmax(S))

    def fastest(self, kind: str, dr: int, dc: int, temp: float | None = None) -> float:
        """The duration chosen for one atom at `temp`."""
        return self.choose(kind, dr, dc, temp)[0]

    def schedule(self, move, occ=None, temps=None):
        window = (slice(move.r0, move.r0 + move.M), slice(move.c0, move.c0 + move.N))
        n, expected = move.M * move.N, None
        if occ is not None:
            n = max(1, int(occ[window].sum()))
        if temps is not None and np.isfinite(temps[window]).any():
            expected = temps[window][np.isfinite(temps[window])]
        kinds = self.kinds if (move.dr and move.dc) else self.kinds[:1]
        if occ is not None and len(kinds) > 1:
            kinds = tuple(k for k in kinds if k == "L" or not self._captures(move, k, occ))
        options = {k: self.choose(k, move.dr, move.dc, expected, n) for k in kinds}
        best = min(options, key=lambda k: (options[k][1], k != "L"))
        return ScheduledMove(move, best, options[best][0])

    def _captures(self, move, kind, occ) -> bool:
        """Would this path pass close enough to a static atom to capture it?"""
        from ..physics.nearpass import static_disturbance

        static = occ.copy()
        static[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N] = False
        sites = np.argwhere(static)
        if len(sites) == 0:
            return False
        ii, jj = np.mgrid[0:move.M, 0:move.N]
        offsets = np.stack([move.r0 + ii.ravel(), move.c0 + jj.ravel()], 1)
        path = make_path(move.dr, move.dc, kind, 1e-4)
        return bool(static_disturbance(path, offsets, sites, self.config)[1].any())

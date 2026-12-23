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
from ..physics.kernel import (
    MODEL_VERSION,
    KernelCache,
    build_kernel,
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

    For each motion class (path kind, shift) and temperature bin it measures, once,
    the transport survival S(T) on a grid of durations T with a Monte Carlo, and
    caches the curve. A move is then given

    * rule "cost" (default): the duration that minimises the expected cost
      T + n_carried x loss_cost x (1 - S(T)), where loss_cost is the time a lost atom
      is worth (default 10 ms, the grading's cost of a defect). This is robust to
      survival curves that level off below any fixed target, as long moves through
      a lattice do.
    * rule "target": the shortest duration with S >= target at that duration and the
      next one on the grid.

    Among the allowed path kinds it takes the cheaper, and it never uses a straight
    path that would capture a static atom.

    reference_temperature : temperature at which survival is measured (K); default
                            twice the loading temperature. When the carried atoms'
                            temperatures are known, the hottest one's bin is used
                            instead (the reference times 1, 2, 4, ...).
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
                f"_{self.probe_atoms}_{self.refine_atoms}_{self.n_grid}{span}.json")
        if self.cache_file and os.path.exists(self.cache_file):
            with open(self.cache_file) as f:
                for k, v in json.load(f).items():
                    kind, dr, dc, tb = k.split(",")
                    self._curves[(kind, int(dr), int(dc), float(tb))] = np.array(v, float)

    def save(self) -> None:
        """Write the survival curves to `cache_file`."""
        import json
        import os

        if not self.cache_file:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_file)), exist_ok=True)
        data = {}
        if os.path.exists(self.cache_file):          # keep what other processes added
            try:
                with open(self.cache_file) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
        data.update({",".join(str(x) for x in k): v.tolist() for k, v in self._curves.items()})
        tmp = f"{self.cache_file}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.cache_file)

    def _ref(self) -> float:
        return self.reference_temperature or 2 * self.config.losses.initial_temperature

    def grid(self) -> np.ndarray:
        """The durations at which survival curves are measured."""
        g = np.geomspace(self.t_min, self.t_max, self.n_grid)
        return np.array([quantize_duration(t) for t in g])

    def _bin(self, temp) -> float:
        ref = self._ref()
        if temp is None or not np.isfinite(temp) or temp <= ref:
            return ref
        return ref * 2.0 ** int(np.ceil(np.log2(temp / ref)))

    def curve(self, kind: str, dr: int, dc: int, temp: float | None = None) -> np.ndarray:
        """Survival at each duration of `grid()` for atoms at `temp` (binned)."""
        dr, dc = canonical_shift(dr, dc)
        tb = self._bin(temp)
        key = (kind, dr, dc, round(tb * 1e6, 3))
        if key not in self._curves:
            surv = [self._probe(kind, dr, dc, T, tb, self.probe_atoms, 1) for T in self.grid()]
            self._curves[key] = np.array([surv, [self.probe_atoms] * len(surv)], float)
            self.save()
        return self._curves[key][0]

    def _probe(self, kind, dr, dc, T, tb, n, seed) -> float:
        return float(build_kernel(kind, dr, dc, T, self.config, n_atoms=n, temps=[tb],
                                  seed=seed).survival[0])

    def _refine(self, kind, dr, dc, temp, j) -> None:
        """Add Monte Carlo atoms at grid point j, up to refine_atoms in all."""
        dr, dc = canonical_shift(dr, dc)
        tb = self._bin(temp)
        S, n = self._curves[(kind, dr, dc, round(tb * 1e6, 3))]
        extra = int(self.refine_atoms - n[j])
        if extra <= 0:
            return
        s_new = self._probe(kind, dr, dc, self.grid()[j], tb, extra, 2 + int(n[j]))
        S[j] = (S[j] * n[j] + s_new * extra) / (n[j] + extra)
        n[j] += extra
        self.save()

    def choose(self, kind: str, dr: int, dc: int, temp: float | None = None,
               n_carried: int = 1) -> tuple[float, float]:
        """(duration, expected cost in seconds) for this move."""
        g = self.grid()
        for _ in range(len(g)):
            S = self.curve(kind, dr, dc, temp)
            i = self._pick(g, S, n_carried)
            dr_, dc_ = canonical_shift(dr, dc)
            n = self._curves[(kind, dr_, dc_, round(self._bin(temp) * 1e6, 3))][1]
            todo = [j for j in (i - 1, i) if j >= 0 and n[j] < self.refine_atoms and S[j] >= 0.5]
            if not todo:
                break
            for j in todo:
                self._refine(kind, dr, dc, temp, j)
        S = self.curve(kind, dr, dc, temp)
        i = self._pick(g, S, n_carried)
        return float(g[i]), float(g[i] + n_carried * self.loss_cost * (1 - S[i]))

    def _pick(self, g, S, n_carried) -> int:
        if self.rule == "cost":
            return int(np.argmin(g + n_carried * self.loss_cost * (1 - S)))
        ok = (S >= self.target) & (np.append(S[1:], S[-1]) >= self.target)
        return int(np.argmax(ok)) if ok.any() else int(np.argmax(S))

    def fastest(self, kind: str, dr: int, dc: int, temp: float | None = None) -> float:
        """The duration chosen for one atom at `temp`."""
        return self.choose(kind, dr, dc, temp)[0]

    def schedule(self, move, occ=None, temps=None):
        hottest, n = None, move.M * move.N
        if occ is not None:
            n = max(1, int(occ[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N].sum()))
        if temps is not None:
            window = temps[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N]
            if np.isfinite(window).any():
                hottest = float(np.nanmax(window))
        kinds = self.kinds if (move.dr and move.dc) else self.kinds[:1]
        if occ is not None and len(kinds) > 1:
            kinds = tuple(k for k in kinds if k == "L" or not self._captures(move, k, occ))
        options = {k: self.choose(k, move.dr, move.dc, hottest, n) for k in kinds}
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

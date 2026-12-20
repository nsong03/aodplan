"""Schedulers: choose each move's path and duration.

A planner decides *which* atoms move where. A scheduler decides *how*: the path the
tweezers take (see `physics.trajectory`) and how long the move lasts. Faster is
better for the clock but worse for the atoms, so the default scheduler picks the
shortest duration whose transport survival meets a target.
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
    """The shortest duration whose transport survival reaches `target`.

    For each motion class (path kind, shift) it searches a duration grid, probing
    survival at `reference_temperature` with a small Monte Carlo, and remembers the
    answer. Among the allowed path kinds it takes the fastest.

    target                : transport survival to reach (handoffs not included).
    reference_temperature : temperature at which survival is judged (K); default
                            twice the loading temperature, since atoms warm up.
    kinds                 : path kinds to consider ("L", "straight").
    probe_atoms           : Monte Carlo atoms per probe.
    cache_file            : optional JSON file remembering the fastest durations
                            between runs (one per physics configuration and target).
    kernels               : unused; kept for compatibility.

    When the temperatures of the carried atoms are known, survival is judged at the
    hottest carried atom's temperature, rounded up to a bin (the reference
    temperature times 1, 2, 4, 8, ...), so hot atoms get slower moves.
    """

    config: PhysicsConfig = DEFAULT_CONFIG
    target: float = 0.999
    reference_temperature: float | None = None
    kinds: tuple[str, ...] = ("L", "straight")
    probe_atoms: int = 64
    t_min: float = 20e-6
    t_max: float = 3e-3
    cache_file: str | None = None
    kernels: KernelCache | None = field(default=None, repr=False)
    _best: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        import json
        import os

        if self.cache_file is None and os.environ.get("AODPLAN_KERNEL_DIR"):
            self.cache_file = os.path.join(
                os.environ["AODPLAN_KERNEL_DIR"],
                f"schedule_v{MODEL_VERSION}_{self.config.key()}_{self.target}_{self._ref():.2e}.json")
        if self.cache_file and os.path.exists(self.cache_file):
            with open(self.cache_file) as f:
                for k, (t, ok) in json.load(f).items():
                    parts = k.split(",")
                    key = ((parts[0], int(parts[1]), int(parts[2]))
                           + tuple(float(x) for x in parts[3:]))
                    self._best[key] = (float(t), bool(ok))

    def save(self) -> None:
        """Write the remembered durations to `cache_file`."""
        import json
        import os

        if not self.cache_file:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_file)), exist_ok=True)
        tmp = self.cache_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump({",".join(str(x) for x in k): v for k, v in self._best.items()}, f)
        os.replace(tmp, self.cache_file)

    def _ref(self) -> float:
        return self.reference_temperature or 2 * self.config.losses.initial_temperature

    def _grid(self) -> np.ndarray:
        g = [self.t_min]
        while g[-1] < self.t_max:
            g.append(quantize_duration(g[-1] * 1.12 + 5e-6))
        return np.array(g)

    def _survives(self, kind, dr, dc, T, temp) -> bool:
        k = build_kernel(kind, dr, dc, T, self.config, n_atoms=self.probe_atoms,
                         temps=[temp], seed=1)
        return k.survival[0] >= self.target

    def _bin(self, temp) -> float:
        ref = self._ref()
        if temp is None or not np.isfinite(temp) or temp <= ref:
            return ref
        return ref * 2.0 ** int(np.ceil(np.log2(temp / ref)))

    def fastest(self, kind: str, dr: int, dc: int, temp: float | None = None) -> float:
        """Shortest duration on the grid meeting the target (t_max if none does) for
        atoms at `temp` (default: the reference temperature)."""
        tb = self._bin(temp)
        hot = (round(tb * 1e6, 3),) if tb != self._ref() else ()
        key = (kind, *canonical_shift(dr, dc)) + hot
        if key not in self._best:
            grid = self._grid()
            lo, hi = 0, len(grid) - 1
            if tb != self._ref():   # never faster than for colder atoms
                lo = int(np.searchsorted(grid, self.fastest(kind, dr, dc) - 1e-12))
            if not self._survives(kind, key[1], key[2], grid[hi], tb):
                self._best[key] = (grid[hi], False)
            else:
                while lo < hi:  # first grid duration that survives
                    mid = (lo + hi) // 2
                    if self._survives(kind, key[1], key[2], grid[mid], tb):
                        hi = mid
                    else:
                        lo = mid + 1
                self._best[key] = (grid[lo], True)
            if self.cache_file:
                self.save()
        return self._best[key][0]

    def schedule(self, move, occ=None, temps=None):
        hottest = None
        if temps is not None:
            window = temps[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N]
            if np.isfinite(window).any():
                hottest = float(np.nanmax(window))
        kinds = self.kinds if (move.dr and move.dc) else self.kinds[:1]
        if occ is not None and len(kinds) > 1:
            kinds = tuple(k for k in kinds if k == "L" or not self._captures(move, k, occ))
        best = min(kinds, key=lambda k: (self.fastest(k, move.dr, move.dc, hottest), k != "L"))
        return ScheduledMove(move, best, self.fastest(best, move.dr, move.dc, hottest))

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

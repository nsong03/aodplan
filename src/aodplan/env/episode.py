"""The physics referee: run a planner shot by shot and grade it by what happens to
the atoms.

One shot (an *episode*):

1. Load the array at random and take an image.
2. The planner plans on the image (any `Planner`, unchanged from the fast model).
3. Each move is scheduled (path kind, duration), compiled to RF tones, and
   executed on the real atoms:
     pickup handoff -> passing tweezers disturb static atoms -> transport
     (Monte Carlo kernel per carried atom) -> landing -> drop-off handoff ->
     vacuum loss for everyone during the move.
   Losses are sampled, so later moves act on the atoms that are really there.
4. Image again. If the target is not full and rounds remain, plan again.
5. Grade: fill, defects, losses by cause, time, temperatures, cost.

Every atom carries its own energy, written as the temperature E / (3 k_B). It is
drawn from a thermal distribution at loading, kept from move to move, and raised by
handoffs, transport and passing tweezers. An atom with more energy than its trap is deep
is lost. Images and cooling cycles (`physics.Cooling`) bring the atoms back down.

Alongside, the state keeps what a controller could know: `expected`, the temperature
predicted for each atom from the moves made so far. The scheduler and the decision to cool
use that prediction, never the simulated energies.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..core.grid import Grid
from ..core.moves import RectMove, legalize
from ..core.target import Target
from ..physics.kernel import KernelCache
from ..physics.nearpass import static_disturbance
from ..physics.params import DEFAULT_CONFIG, KB, PhysicsConfig
from .scheduler import ScheduledMove, Scheduler, SurvivalScheduler

__all__ = ["ArrayState", "MoveLog", "GradeWeights", "EpisodeResult", "Environment",
           "execute_move", "cooling_cycle", "needs_cooling", "realizable_moves"]

LOSS_CAUSES = ("transfer", "transport", "capture", "collision", "eviction", "offgrid",
               "boiled", "vacuum", "imaging")


@dataclass
class ArrayState:
    """Where the atoms are and how hot they are (nan where empty).

    temp     : the simulated energy of each atom, as E / (3 k_B) in K.
    expected : the temperature a controller would predict for it.
    """

    occ: np.ndarray
    temp: np.ndarray
    expected: np.ndarray | None = None

    def __post_init__(self):
        if self.expected is None:
            self.expected = self.temp.copy()

    @classmethod
    def load(cls, grid: Grid, temperature: float, rng=None) -> ArrayState:
        """Freshly loaded atoms. With `rng` their energies follow a thermal
        distribution; without it all are exactly 3 k_B T."""
        state = cls(grid.occ.copy(), np.where(grid.occ, float(temperature), np.nan))
        if rng is not None:
            state.cool(temperature, rng)
        return state

    def cool(self, temperature: float, rng, remaining: float = 0.0) -> None:
        """Cool every atom toward a thermal distribution at `temperature` (mean energy
        3 k_B T), keeping the fraction `remaining` of its present excess."""
        fresh = temperature * rng.gamma(3.0, 1.0 / 3.0, size=int(self.occ.sum()))
        a, on = remaining, self.occ
        self.temp[on] = a * self.temp[on] + (1 - a) * fresh
        self.expected[on] = a * self.expected[on] + (1 - a) * temperature

    def remove(self, mask) -> int:
        n = int((self.occ & mask).sum())
        self.occ &= ~mask
        self.temp[mask] = np.nan
        self.expected[mask] = np.nan
        return n

    def clear(self, r: int, c: int) -> None:
        self.occ[r, c] = False
        self.temp[r, c] = self.expected[r, c] = np.nan

    @property
    def n_atoms(self) -> int:
        return int(self.occ.sum())


@dataclass
class MoveLog:
    """What one executed move did."""

    scheduled: ScheduledMove
    time: float
    carried: int
    delivered: int
    lost: Counter


def execute_move(state: ArrayState, sm: ScheduledMove, kernels: KernelCache,
                 config: PhysicsConfig, rng) -> MoveLog:
    """Apply one scheduled move to the atoms, sampling every loss."""
    mv, L = sm.move, config.losses
    H, W = state.occ.shape
    lost: Counter = Counter()
    win_r, win_c = slice(mv.r0, mv.r0 + mv.M), slice(mv.c0, mv.c0 + mv.N)

    # 1. pickup: every atom under the aperture is lifted
    carried = state.occ[win_r, win_c].copy()
    ctemp = state.temp[win_r, win_c].copy()
    state.occ[win_r, win_c] = False
    cexp = state.expected[win_r, win_c].copy()
    state.temp[win_r, win_c] = np.nan
    state.expected[win_r, win_c] = np.nan
    n_carried = int(carried.sum())
    ok = rng.random(carried.shape) < L.transfer_survival
    lost["transfer"] += int((carried & ~ok).sum())
    carried &= ok
    ctemp = np.where(carried, ctemp + L.transfer_heating, np.nan)
    cexp += L.transfer_heating

    # 2. the tweezers pass static atoms: kicks and captures
    path = sm.path
    ii, jj = np.mgrid[0:mv.M, 0:mv.N]
    offsets = np.stack([mv.r0 + ii.ravel(), mv.c0 + jj.ravel()], 1)
    static = np.argwhere(state.occ)
    if len(static):
        heat, cap, who = static_disturbance(path, offsets, static, config)
        state.temp[static[:, 0], static[:, 1]] += heat
        state.expected[static[:, 0], static[:, 1]] += heat
        for (r, c), k in zip(static[cap], who[cap], strict=True):
            state.clear(r, c)
            lost["capture"] += 1
            a, b = divmod(int(k), mv.N)
            if carried[a, b]:          # the capturing tweezer already held an atom
                carried[a, b] = False
                ctemp[a, b] = np.nan
                lost["collision"] += 1

    # 3. transport: one kernel for the whole aperture, sampled per atom
    if carried.any():
        kernel = kernels.get(sm.kind, mv.dr, mv.dc, sm.duration)
        alive, new = kernel.apply(ctemp[carried], rng)
        cexp = kernel.expected(cexp)
        lost["transport"] += int((~alive).sum())
        idx = np.argwhere(carried)
        carried[idx[~alive, 0], idx[~alive, 1]] = False
        ctemp[carried] = new[alive]
        ctemp[~carried] = np.nan

    # 4. landing
    dr, dc = mv.r0 + ii + mv.dr, mv.c0 + jj + mv.dc
    on_grid = (dr >= 0) & (dr < H) & (dc >= 0) & (dc < W)
    lost["offgrid"] += int((carried & ~on_grid).sum())
    delivered = 0
    for a, b in zip(ii.ravel(), jj.ravel(), strict=True):
        if not on_grid[a, b]:
            continue
        r, c = dr[a, b], dc[a, b]
        resident = state.occ[r, c]
        if carried[a, b]:
            if resident:               # two atoms in one trap: both lost
                state.clear(r, c)
                lost["collision"] += 2
            elif rng.random() < L.transfer_survival:
                state.occ[r, c] = True
                state.temp[r, c] = ctemp[a, b] + L.transfer_heating
                state.expected[r, c] = cexp[a, b] + L.transfer_heating
                delivered += 1
            else:
                lost["transfer"] += 1
        elif resident:                 # an empty tweezer lands on an atom
            if L.empty_landing == "evict" or rng.random() > L.transfer_survival:
                state.clear(r, c)
                lost["eviction"] += 1
            else:
                state.temp[r, c] += L.transfer_heating
                state.expected[r, c] += L.transfer_heating

    # 5. atoms with more energy than the trap is deep boil off; vacuum loss for everyone
    depth_t = config.lattice.trap.depth / (3 * KB)
    lost["boiled"] += state.remove(state.occ & (np.nan_to_num(state.temp) > depth_t))
    t_move = sm.duration + L.transfer_time
    p_vac = np.exp(-t_move / L.vacuum_lifetime)
    lost["vacuum"] += state.remove(state.occ & (rng.random(state.occ.shape) > p_vac))
    return MoveLog(sm, t_move, n_carried, delivered, lost)


def cooling_cycle(state: ArrayState, config: PhysicsConfig, rng) -> int:
    """One cooling cycle on all atoms. Returns the number lost to the vacuum meanwhile."""
    C = config.cooling
    state.cool(C.temperature, rng, C.remaining)
    p_vac = np.exp(-C.duration / config.losses.vacuum_lifetime)
    return state.remove(state.occ & (rng.random(state.occ.shape) > p_vac))


def needs_cooling(state: ArrayState, move: RectMove, config: PhysicsConfig) -> bool:
    """Whether an atom this move would lift is expected at the cooling threshold or hotter."""
    if config.cooling.threshold is None:
        return False
    window = state.expected[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N]
    return bool(np.any(window >= config.cooling.threshold))      # nan (empty): False


def realizable_moves(move: RectMove, occ: np.ndarray, config: PhysicsConfig) -> list:
    """The moves the AODs can actually make for a planned rectangle move.

    When the lattice is aligned with the AODs, a rectangle of sites is a tone grid
    and the move is made as planned. In a rotated lattice (`Lattice.angle` not a
    multiple of 90) the tones of a rectangle make extra tweezers on other sites
    (`rf.MoveProgram.extra_tweezers`), so each atom is moved on its own, the one
    furthest along the move first so that no atom lands on one still waiting.
    """
    if config.lattice.axis_aligned:
        return [move]
    win = occ[move.r0:move.r0 + move.M, move.c0:move.c0 + move.N]
    sites = np.argwhere(win) + [move.r0, move.c0]
    lead = sites @ np.array([move.dr, move.dc])
    order = np.argsort(-lead, kind="stable")
    return [RectMove(int(r), int(c), 1, 1, move.dr, move.dc) for r, c in sites[order]]


@dataclass(frozen=True)
class GradeWeights:
    """How an episode is turned into one cost (lower is better), in milliseconds.

    per_defect      : cost of each empty target site at the end (ms); about one
                      extra image-and-rearrange round by default.
    per_microkelvin : cost per uK of mean target temperature (ms).
    planning        : include the planner's measured run time.
    """

    per_defect: float = 10.0
    per_microkelvin: float = 0.0
    planning: bool = False


DEFAULT_WEIGHTS = GradeWeights()


@dataclass
class EpisodeResult:
    """Everything one shot did."""

    n_target: int
    filled: int
    rounds: int
    n_moves: int
    motion_time: float          # moves including handoffs (s)
    image_time: float
    planning_time: float
    lost: Counter
    target_temps: np.ndarray    # temperatures of the atoms in the target at the end (K)
    final: ArrayState = field(repr=False)
    logs: list = field(default_factory=list, repr=False)
    coolings: int = 0           # cooling cycles between moves
    cooling_time: float = 0.0   # time they took (s)

    @property
    def defects(self) -> int:
        return self.n_target - self.filled

    @property
    def success(self) -> bool:
        return self.defects == 0

    @property
    def fill_fraction(self) -> float:
        return self.filled / self.n_target

    @property
    def time(self) -> float:
        """Rearrangement time: motion, imaging and cooling (s)."""
        return self.motion_time + self.image_time + self.cooling_time

    @property
    def atoms_lost(self) -> int:
        return int(sum(self.lost.values()))

    @property
    def mean_temperature(self) -> float:
        return float(np.mean(self.target_temps)) if self.target_temps.size else float("nan")

    def cost(self, w: GradeWeights = DEFAULT_WEIGHTS) -> float:
        t = self.time + (self.planning_time if w.planning else 0.0)
        temp = 0.0 if np.isnan(self.mean_temperature) else self.mean_temperature * 1e6
        return t * 1e3 + w.per_defect * self.defects + w.per_microkelvin * temp

    def summary(self, w: GradeWeights = DEFAULT_WEIGHTS) -> dict:
        out = {"success": self.success, "fill": self.fill_fraction, "defects": self.defects,
               "rounds": self.rounds, "moves": self.n_moves, "time_ms": self.time * 1e3,
               "motion_ms": self.motion_time * 1e3, "coolings": self.coolings,
               "cooling_ms": self.cooling_time * 1e3, "planning_s": self.planning_time,
               "atoms_lost": self.atoms_lost, "temp_uK": self.mean_temperature * 1e6,
               "cost": self.cost(w)}
        out.update({f"lost_{k}": int(self.lost.get(k, 0)) for k in LOSS_CAUSES})
        return out

    def __repr__(self) -> str:
        return (f"EpisodeResult({'success' if self.success else f'{self.defects} defects'}, "
                f"{self.rounds} rounds, {self.n_moves} moves, {self.time * 1e3:.1f} ms, "
                f"{self.atoms_lost} lost, {self.mean_temperature * 1e6:.0f} uK)")


class Environment:
    """Runs episodes under the physics model.

    config    : physics parameters.
    scheduler : picks path kinds and durations (default: `SurvivalScheduler`).
    rounds    : maximum image-and-rearrange rounds.
    kernels   : transport kernel cache (share one across episodes).
    """

    def __init__(self, config: PhysicsConfig = DEFAULT_CONFIG, scheduler: Scheduler | None = None,
                 rounds: int = 3, kernels: KernelCache | None = None,
                 weights: GradeWeights = DEFAULT_WEIGHTS):
        self.config = config
        self.kernels = kernels or KernelCache(config)
        self.scheduler = scheduler or SurvivalScheduler(config, kernels=self.kernels)
        if isinstance(self.scheduler, SurvivalScheduler) and self.scheduler.kernels is None:
            self.scheduler.kernels = self.kernels
        self.rounds = rounds
        self.weights = weights

    def image(self, state: ArrayState, rng) -> int:
        L = self.config.losses
        n = state.remove(state.occ & (rng.random(state.occ.shape) > L.image_survival))
        state.cool(L.initial_temperature + L.image_heating, rng)
        p_vac = np.exp(-L.image_time / L.vacuum_lifetime)
        n += state.remove(state.occ & (rng.random(state.occ.shape) > p_vac))
        return n

    def run(self, grid: Grid, target: Target, planner, seed: int | None = None,
            keep_logs: bool = False) -> EpisodeResult:
        """One shot: plan, execute, image, repeat.

        Images draw from their own random stream, so the k-th image of a shot
        loses the same sites whatever the planner did before it (common random
        numbers). Comparing planners on the same seeds then measures what the
        planners did, not which atoms the camera happened to lose: the paired
        difference between two planners is several times less noisy.
        """
        move_seq, image_seq, load_seq = np.random.SeedSequence(seed).spawn(3)
        rng = np.random.default_rng(move_seq)
        image_rng = np.random.default_rng(image_seq)
        L = self.config.losses
        state = ArrayState.load(grid, L.initial_temperature, np.random.default_rng(load_seq))
        lost: Counter = Counter()
        logs, n_moves, coolings, motion, plan_t, rounds = [], 0, 0, 0.0, 0.0, 0
        lost["imaging"] += self.image(state, image_rng)
        image_time = L.image_time
        for _ in range(self.rounds):
            observed = Grid(state.occ.copy())
            if target.is_filled(observed) or not target.is_feasible(observed):
                break
            rounds += 1
            t0 = time.perf_counter()
            moves = legalize(planner.solve(observed, target)
                             if hasattr(planner, "solve") else planner(observed, target))
            plan_t += time.perf_counter() - t0
            for planned in moves:
                for mv in realizable_moves(planned, state.occ, self.config):
                    if needs_cooling(state, mv, self.config):
                        lost["vacuum"] += cooling_cycle(state, self.config, rng)
                        coolings += 1
                    sm = self.scheduler.schedule(mv, state.occ, state.expected)
                    log = execute_move(state, sm, self.kernels, self.config, rng)
                    lost.update(log.lost)
                    motion += log.time
                    n_moves += 1
                    if keep_logs:
                        logs.append(log)
            lost["imaging"] += self.image(state, image_rng)
            image_time += L.image_time
        in_target = state.occ & target.mask
        return EpisodeResult(target.n_required, int(in_target.sum()), rounds, n_moves, motion,
                             image_time, plan_t, lost, state.temp[in_target], state, logs,
                             coolings, coolings * self.config.cooling.duration)

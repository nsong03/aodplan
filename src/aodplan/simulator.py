"""Run a plan move by move and score it.

The simulator is the referee. Planners propose moves; the simulator applies the
rules in :mod:`aodplan.core.physics` and records, for every move, what happened,
how long it took and what it cost.

Examples
--------
>>> from aodplan import Grid, Target, RectMove, simulate
>>> grid = Grid.from_text('''
... ##..
... ....
... ''')
>>> target = Target.block(grid.shape, 1, 2, anchor=(1, 2))
>>> result = simulate(grid, target, [RectMove(0, 0, 1, 2, dr=1, dc=2)])
>>> result.success, result.n_moves, result.atoms_lost
(True, 1, 0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .core.cost import DEFAULT_WEIGHTS, CostWeights, move_distance
from .core.grid import Grid
from .core.moves import AnyMove, LineMove, ParallelMove, RectMove, legalize
from .core.physics import MoveOutcome, apply_move
from .core.target import Target
from .core.timing import DEFAULT_HARDWARE, Hardware, move_time

__all__ = ["MoveRecord", "Result", "Simulator", "simulate"]


@dataclass(frozen=True)
class MoveRecord:
    """One executed move and its effect."""

    index: int
    move: RectMove
    outcome: MoveOutcome
    distance: float          # lattice sites, including half-spacing hops
    time_s: float            # seconds
    n_filled_after: int      # target sites filled after this move


@dataclass
class Result:
    """The outcome of a whole plan.

    The main numbers are properties: :attr:`success`, :attr:`cost`,
    :attr:`time_s`, :attr:`n_moves`, :attr:`atoms_lost`. :meth:`summary` returns
    them all as a dict.
    """

    initial: Grid
    final: Grid
    target: Target
    records: list[MoveRecord] = field(repr=False)
    weights: CostWeights = DEFAULT_WEIGHTS
    hardware: Hardware = DEFAULT_HARDWARE

    # -- outcome ---------------------------------------------------------------

    @property
    def n_filled(self) -> int:
        return self.target.n_filled(self.final)

    @property
    def fill_fraction(self) -> float:
        return self.target.fill_fraction(self.final)

    @property
    def success(self) -> bool:
        """True if every target site holds an atom at the end."""
        return self.n_filled == self.target.n_required

    # -- counts ----------------------------------------------------------------

    @property
    def n_moves(self) -> int:
        return len(self.records)

    @property
    def total_distance(self) -> float:
        return float(sum(r.distance for r in self.records))

    @property
    def atoms_lost(self) -> int:
        return sum(r.outcome.lost for r in self.records)

    @property
    def collisions(self) -> int:
        return sum(r.outcome.collisions for r in self.records)

    @property
    def evictions(self) -> int:
        return sum(r.outcome.evictions for r in self.records)

    @property
    def offgrid(self) -> int:
        return sum(r.outcome.offgrid for r in self.records)

    @property
    def atoms_per_move(self) -> float:
        """Mean number of atoms placed per move."""
        return float(np.mean([r.outcome.placed for r in self.records])) if self.records else 0.0

    @property
    def time_s(self) -> float:
        """Total execution time in seconds (moves run one after another)."""
        return float(sum(r.time_s for r in self.records))

    # -- cost ------------------------------------------------------------------

    @property
    def load_cost(self) -> float:
        return self.weights.c_load * self.n_moves

    @property
    def move_cost(self) -> float:
        return self.weights.c_move * self.total_distance

    @property
    def kill_cost(self) -> float:
        return self.weights.c_kill * self.atoms_lost

    @property
    def penalty(self) -> float:
        return self.weights.w_invalid * (self.target.n_required - self.n_filled)

    @property
    def cost(self) -> float:
        """Total cost (see :mod:`aodplan.core.cost`)."""
        return self.load_cost + self.move_cost + self.kill_cost + self.penalty

    def summary(self) -> dict:
        """The headline numbers as a flat dict (handy for tables)."""
        return {
            "success": self.success, "fill": self.fill_fraction, "cost": self.cost,
            "n_moves": self.n_moves, "time_ms": 1e3 * self.time_s,
            "distance": self.total_distance, "atoms_lost": self.atoms_lost,
            "collisions": self.collisions, "evictions": self.evictions,
            "offgrid": self.offgrid, "atoms_per_move": self.atoms_per_move,
            "load_cost": self.load_cost, "move_cost": self.move_cost,
            "kill_cost": self.kill_cost,
        }

    def __repr__(self) -> str:
        status = "filled" if self.success else f"{self.fill_fraction:.1%} filled"
        return (f"Result({status}, {self.n_moves} moves, {1e3 * self.time_s:.2f} ms, "
                f"{self.atoms_lost} atoms lost, cost {self.cost:,.0f})")


class Simulator:
    """Step through a plan one move at a time.

    Use :func:`simulate` to run a whole plan at once; use this class when you want
    to look at the array between moves.

    Parameters
    ----------
    grid : Grid
        Initial occupancy (copied; the original is never changed).
    target : Target
    weights : CostWeights, optional
    hardware : Hardware, optional
    """

    def __init__(self, grid: Grid, target: Target, weights: CostWeights = DEFAULT_WEIGHTS,
                 hardware: Hardware = DEFAULT_HARDWARE):
        if grid.shape != target.shape:
            raise ValueError(f"grid {grid.shape} and target {target.shape} differ in shape")
        self.initial = grid.copy()
        self.grid = grid.copy()
        self.target = target
        self.weights = weights
        self.hardware = hardware
        self.records: list[MoveRecord] = []

    def step(self, move: RectMove) -> MoveRecord:
        """Apply one hardware move and record it."""
        if not isinstance(move, RectMove):
            raise TypeError("the simulator runs RectMoves; legalize line moves first "
                            "(aodplan.legalize)")
        outcome = apply_move(self.grid, move)
        rec = MoveRecord(index=len(self.records), move=move, outcome=outcome,
                         distance=move_distance(move, self.weights.half_hop),
                         time_s=move_time(move, self.hardware),
                         n_filled_after=self.target.n_filled(self.grid))
        self.records.append(rec)
        return rec

    def run(self, moves: Iterable[RectMove]) -> Result:
        """Apply every move in order and return the :class:`Result`."""
        for mv in moves:
            self.step(mv)
        return self.result()

    def result(self) -> Result:
        """The :class:`Result` for the moves applied so far."""
        return Result(self.initial, self.grid.copy(), self.target, list(self.records),
                      self.weights, self.hardware)


def simulate(grid: Grid, target: Target, moves: Sequence[AnyMove],
             weights: CostWeights = DEFAULT_WEIGHTS, hardware: Hardware = DEFAULT_HARDWARE,
             line_moves: str = "split") -> Result:
    """Run a plan and score it.

    Parameters
    ----------
    grid, target : Grid, Target
    moves : sequence of RectMove or LineMove
    weights, hardware : optional
    line_moves : {"split", "expand", "error"}
        What to do with :class:`~aodplan.core.moves.LineMove` objects. ``"split"``
        and ``"expand"`` convert them with :func:`~aodplan.core.moves.legalize`;
        ``"error"`` refuses them.
    """
    moves = list(moves)
    if any(isinstance(m, (LineMove, ParallelMove)) for m in moves):
        if line_moves == "error":
            raise TypeError("plan contains idealized moves; legalize them or pass "
                            "line_moves='split'")
        moves = legalize(moves, mode=line_moves)
    return Simulator(grid, target, weights, hardware).run(moves)

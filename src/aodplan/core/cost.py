"""The cost of a plan.

Every planner is scored by the same formula:

    cost = c_load * (number of moves)
         + c_move * (total distance)
         + c_kill * (atoms lost)
         + w_invalid * (target sites left empty)

* ``c_load`` is the fixed price of a move: switching tweezers on and off and
  handing atoms between the AOD and the static array.
* ``c_move`` prices distance. A move's distance is ``|dr| + |dc|`` sites plus one
  spacing per leg for the half-spacing hops. It is paid once per move, however many
  atoms ride along, which is why wide moves are cheap per atom.
* ``c_kill`` prices every atom lost to a collision, an eviction or the edge.
* ``w_invalid`` is a large penalty that makes an unfinished plan lose to any
  finished one.

The defaults (10, 1, 10) are the weights of the aodplan blog-post benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

from .moves import LineMove, ParallelMove, RectMove

__all__ = ["CostWeights", "move_distance"]


@dataclass(frozen=True)
class CostWeights:
    """Weights of the cost function (dimensionless)."""

    c_load: float = 10.0
    c_move: float = 1.0
    c_kill: float = 10.0
    w_invalid: float = 1e6
    half_hop: float = 1.0


DEFAULT_WEIGHTS = CostWeights()


def move_distance(mv: RectMove | LineMove | ParallelMove, half_hop: float = 1.0) -> float:
    """Distance of one move in lattice sites, including the half-spacing hops.

    For a :class:`~aodplan.core.moves.ParallelMove` it is the longest atom's
    distance, since all its atoms travel at once.
    """
    if isinstance(mv, RectMove):
        return abs(mv.dr) + abs(mv.dc) + half_hop * mv.n_legs
    if isinstance(mv, ParallelMove):
        return mv.span + half_hop * mv.n_legs
    return abs(mv.offset) + half_hop

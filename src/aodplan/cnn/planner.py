"""The CNN as a planner: predict a matching, then route it with the standard router."""

from __future__ import annotations

from importlib import resources

import numpy as np

from ..core.grid import Grid
from ..core.target import Target
from ..planners._batching import batch_moves
from ..planners.assignment import route_assignment
from ..planners.base import Planner
from .data import encode, straight_matching
from .decode import DecodeStats, decode
from .infer import CNN

__all__ = ["CNNPlanner", "pretrained", "teacher_plan", "PRETRAINED"]

PRETRAINED = "assign_c32.npz"


def pretrained(name: str = PRETRAINED) -> CNN:
    """The CNN weights shipped with the package."""
    path = resources.files("aodplan.cnn") / "weights" / name
    with resources.as_file(path) as p:
        return CNN.load(p)


class CNNPlanner(Planner):
    """Plan with the assignment CNN.

    The network predicts where each atom should go; `decode` makes that a valid
    matching; the `assignment` planner's router and batching turn the matching into
    moves. Only the matching step is learned, so the plan quality measures how good
    the network's matching is.

    model        : a `CNN` (default: the pretrained weights).
    int8         : run the integer datapath instead of floating point.
    bend_penalty : decoder preference for straight moves (see `decode`).
    """

    name = "cnn"
    kind = "line"
    description = "CNN matching (FPGA-style network) routed like `assignment`"

    def __init__(self, model: CNN | None = None, int8: bool = False,
                 bend_penalty: float = 2.0):
        self.model = model if model is not None else pretrained()
        self.int8 = int8
        self.bend_penalty = bend_penalty
        self.last_stats: DecodeStats | None = None

    def match(self, grid: Grid, target: Target):
        """The decoded (atom, site) pairs for one instance."""
        out = self.model.forward(encode(grid, target), int8=self.int8)
        pairs, self.last_stats = decode(grid, target, out, self.bend_penalty)
        return pairs

    def plan(self, grid: Grid, target: Target):
        if not target.is_feasible(grid):
            raise ValueError("infeasible: not enough atoms")
        return _route(grid, target, self.match(grid, target))


def _route(grid: Grid, target: Target, pairs):
    raw = route_assignment(grid, target, pairs, allow_repair=True)
    return batch_moves(grid, raw, window=None if len(raw) <= 1500 else 400)


def teacher_plan(grid: Grid, target: Target):
    """The plan the CNN is trained to imitate: the teacher's matching, routed the
    same way as the CNN's (line moves; legalize before simulating)."""
    return _route(grid, target, straight_matching(grid, target))


def as_array(pairs) -> np.ndarray:
    """Pairs as an (n, 4) int array [r, c, site_r, site_c] (handy for comparisons)."""
    return np.array([[*a, *b] for a, b in pairs], dtype=int).reshape(-1, 4)

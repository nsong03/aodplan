"""aodplan: a test bench for rearranging atoms with acousto-optic deflectors.

Quick start
-----------
>>> import aodplan as ap
>>> grid = ap.Grid.random(20, 60, p=0.55, seed=0)
>>> target = ap.Target.block(grid.shape, rows=8, cols=60, anchor="bottom")
>>> moves = ap.get_planner("net_fly").solve(grid, target)
>>> result = ap.simulate(grid, target, moves)
>>> result.success
True

The pieces
----------
* :mod:`aodplan.core`: the rules (grid, target, moves, losses, time, cost).
* :mod:`aodplan.simulator`: runs a plan and scores it.
* :mod:`aodplan.planners`: the planner interface and the built-in planners.
* :mod:`aodplan.benchmark`: standard tasks and a benchmark runner.
* :mod:`aodplan.viz`: pictures and animations (needs matplotlib).
"""

from . import waveform  # noqa: E402, F401  (aodplan.waveform)
from .cnn.planner import CNNPlanner as _CNNPlanner  # noqa: E402
from .cnn.policy import CNNFlowPlanner as _CNNFlowPlanner  # noqa: E402
from .cnn.policy import CNNPolicyPlanner as _CNNPolicyPlanner  # noqa: E402
from .core import (
                   DEFAULT_HARDWARE,
                   DEFAULT_WEIGHTS,
                   Axis,
                   CostWeights,
                   Grid,
                   Hardware,
                   LineMove,
                   MoveOutcome,
                   ParallelMove,
                   RectMove,
                   Target,
                   apply_move,
                   expand_to_block,
                   is_contiguous,
                   legalize,
                   line_to_rect,
                   move_distance,
                   move_outcome,
                   move_time,
                   split_parallel,
                   split_to_blocks,
                   target_gain,
                   track_identity,
                   trim_to_carried,
)
from .planners import (
                   FunctionPlanner,
                   Planner,
                   available_planners,
                   check_planner,
                   get_planner,
                   planner_info,
                   register_planner,
)
from .simulator import MoveRecord, Result, Simulator, simulate

register_planner("cnn", kind="line")(_CNNPlanner)
register_planner("cnn_policy", kind="rect")(_CNNPolicyPlanner)
register_planner("cnn_flow", kind="rect")(_CNNFlowPlanner)

__version__ = "2.7.0"

__all__ = [
    "Grid", "Target", "Axis", "RectMove", "LineMove", "ParallelMove", "legalize",
    "split_to_blocks", "split_parallel",
    "expand_to_block", "line_to_rect", "is_contiguous", "MoveOutcome", "move_outcome",
    "apply_move", "target_gain", "trim_to_carried", "track_identity", "Hardware",
    "DEFAULT_HARDWARE", "move_time", "CostWeights", "DEFAULT_WEIGHTS", "move_distance",
    "Simulator", "simulate", "Result", "MoveRecord", "Planner", "FunctionPlanner",
    "register_planner", "get_planner", "available_planners", "planner_info",
    "check_planner", "__version__",
]

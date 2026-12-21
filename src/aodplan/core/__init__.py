"""The rules of the game: atoms, targets, moves, losses, time and cost."""

from .cost import DEFAULT_WEIGHTS, CostWeights, move_distance
from .grid import Grid
from .moves import (
                    AnyMove,
                    Axis,
                    LineMove,
                    ParallelMove,
                    RectMove,
                    expand_to_block,
                    is_contiguous,
                    legalize,
                    line_to_rect,
                    split_parallel,
                    split_to_blocks,
)
from .physics import (
                    MoveOutcome,
                    apply_move,
                    move_outcome,
                    target_gain,
                    track_identity,
                    trim_to_carried,
)
from .target import Target
from .timing import DEFAULT_HARDWARE, Hardware, leg_time, move_time

__all__ = [
    "Grid", "Target", "Axis", "RectMove", "LineMove", "ParallelMove", "AnyMove",
    "legalize", "split_to_blocks", "split_parallel", "expand_to_block", "line_to_rect",
    "is_contiguous",
    "MoveOutcome", "move_outcome", "apply_move", "target_gain", "trim_to_carried",
    "track_identity", "Hardware", "DEFAULT_HARDWARE", "leg_time", "move_time",
    "CostWeights", "DEFAULT_WEIGHTS", "move_distance",
]

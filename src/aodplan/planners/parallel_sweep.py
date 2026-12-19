"""
Parallel-sweep solver -- optimized for maximum move parallelism (batch width).

This is a deployment-oriented solver whose objective is WIDE MOVES: each AOD move
should carry as many atoms as possible, minimizing the number of distinct
hardware operations. It targets the axis where the assignment solver is weak
(assignment batches ~1.1 atoms/move) and where the AOD's native
whole-line-in-one-shot capability pays off.

The mechanism is SYNCHRONIZED SINGLE-STEP SWEEPS (the parallelism idea behind
the Tetris/PSCA family, arXiv:2209.08038 / 2210.10364, taken to its limit here):
every atom that can move one step toward the target corner does so at once, and
all atoms sharing a source line fuse into a single move. Unlike full-offset
packing (which scatters offsets and batches poorly, ~1.4 atoms/move), lockstep
sweeps make whole frontiers of atoms move together, and the batch width GROWS
with array size -- measured ~3.4 at 16x16, ~5.8 at 30x30, ~8.5 at 50x50, and
larger at 100x100.

Structure:
  PHASE 1  column feed   -- sweep atoms LEFT toward the block's column span so
                            block columns are supplied (wide COL sweeps).
  PHASE 2  column pack    -- sweep atoms UP within columns into the block rows
                            (wide ROW sweeps).
  PHASE 3  settle         -- alternate the two until stable; re-feeds surplus.
  PHASE 4  gather (few)   -- a minimal single-atom fill for the handful of holes
                            that lockstep sweeps strand, so the block reaches
                            100%. Because it touches few atoms, it barely dents
                            the overall batch width.

The design trade-off is explicit and intentional: lockstep sweeps use MORE total
moves than direct-routed assignment (each atom advances one step per pass), but
each move is far WIDER. If the deployed hardware cost is dominated by the number
of AOD operations (not total atom-distance), or you want to exploit the FPGA's
parallel-move path, this is the solver to use. Its per-move logic (shift a
frontier one step) is also simple and fixed -- friendlier to on-chip
implementation than Hungarian.

`dop` caps atoms per move (degree of parallelism); None = unlimited. With a cap,
a wide move splits into ceil(width/dop) moves.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ..core.target import Target
from ._line_model import apply_line_move, line_move_is_legal


def _sweep_up(grid: Grid, moves: list[LineMove], dop: int | None) -> bool:
    """One synchronized up-sweep: every atom with an empty cell above moves up
    one. Atoms in the same source row fuse into one ROW move (split by dop)."""
    by_row: dict[int, list[int]] = defaultdict(list)
    for r in range(1, grid.n_rows):
        row = grid.occ[r]
        above = grid.occ[r - 1]
        for c in range(grid.n_cols):
            if row[c] and not above[c]:
                by_row[r].append(c)
    made = False
    for r, cols in sorted(by_row.items()):
        chunks = ([cols] if dop is None
                  else [cols[i:i + dop] for i in range(0, len(cols), dop)])
        for ch in chunks:
            mv = LineMove(Axis.ROW, tuple(ch), r, -1)
            if line_move_is_legal(grid, mv)[0]:
                apply_line_move(grid, mv); moves.append(mv); made = True
    return made


def _sweep_left(grid: Grid, moves: list[LineMove], dop: int | None) -> bool:
    """One synchronized left-sweep: every atom with an empty cell to its left
    moves left one. Atoms in the same source column fuse into one COL move."""
    by_col: dict[int, list[int]] = defaultdict(list)
    for c in range(1, grid.n_cols):
        for r in range(grid.n_rows):
            if grid.occ[r, c] and not grid.occ[r, c - 1]:
                by_col[c].append(r)
    made = False
    for c, rows in sorted(by_col.items()):
        chunks = ([rows] if dop is None
                  else [rows[i:i + dop] for i in range(0, len(rows), dop)])
        for ch in chunks:
            mv = LineMove(Axis.COL, tuple(ch), c, -1)
            if line_move_is_legal(grid, mv)[0]:
                apply_line_move(grid, mv); moves.append(mv); made = True
    return made


def _gather_remaining(grid: Grid, target: Target,
                      moves: list[LineMove]) -> None:
    """Fill the few block holes lockstep sweeps leave, one atom at a time. Kept
    minimal so it barely affects overall batch width."""
    from .assignment import _route_atom

    block = target.mask
    empties = [(int(r), int(c)) for (r, c) in np.argwhere(block & ~grid.occ)]
    empties.sort(key=lambda rc: (-rc[0], -rc[1]))
    for (er, ec) in empties:
        if grid.occ[er, ec]:
            continue
        donors = np.argwhere(grid.occ & ~block)
        if len(donors) == 0:
            return
        d = np.abs(donors[:, 0] - er) + np.abs(donors[:, 1] - ec)
        src = donors[int(np.argmin(d))]
        _route_atom(grid, (int(src[0]), int(src[1])), (er, ec), moves)


def parallel_sweep_solve(grid: Grid, target: Target,
                         dop: int | None = None,
                         max_settle: int = 200) -> list[LineMove]:
    """Max-parallelism solver: wide synchronized sweeps + minimal gather.

    Returns single-line/batched moves (already wide); batch afterward only fuses
    the rare cross-line coincidences. Does not mutate `grid`.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < "
                         f"{target.n_required} block sites")

    work = grid.copy()
    moves: list[LineMove] = []

    # PHASE 1: feed block columns (sweep left)
    while _sweep_left(work, moves, dop):
        pass
    # PHASE 2: pack columns up into the block
    while _sweep_up(work, moves, dop):
        pass
    # PHASE 3: settle -- alternate until nothing moves
    for _ in range(max_settle):
        a = _sweep_left(work, moves, dop)
        b = _sweep_up(work, moves, dop)
        if not (a or b):
            break
    # PHASE 4: minimal single-atom gather for stranded holes
    _gather_remaining(work, target, moves)

    return moves


def parallel_sweep_solve_batched(grid: Grid, target: Target,
                                 dop: int | None = None,
                                 window: int | None = None) -> list[LineMove]:
    """Parallel-sweep solve, then fuse any remaining compatible moves. Sweeps are
    already wide, so this mainly cleans up the gather tail."""
    from ._batching import batch_moves
    raw = parallel_sweep_solve(grid, target, dop=dop)
    if window is None:
        window = None if len(raw) <= 2000 else 500
    return batch_moves(grid, raw, window=window)

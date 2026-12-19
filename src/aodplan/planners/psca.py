"""
Parallel Sort-and-Compression (PSCA) solver.

Implements the multi-tweezer rearrangement algorithm of Tian et al.,
"Parallel assembly of arbitrary defect-free atom arrays with a multi-tweezer
algorithm" (arXiv:2209.08038), independently proposed as the "Tetris algorithm"
by Wang et al. (arXiv:2210.10364). This is the state-of-the-art AOD-parallel
method: it is used (per-quadrant) in the 6100-qubit array (arXiv:2403.12021) and
is the basis for the HiPARS library behind AtomFlow.

WHY PSCA (vs our earlier compression and assignment solvers). Pure compression
slides atoms toward the corner but ignores that a column may not START with
enough atoms to fill its target -- so atoms have to shuffle sideways in extra
moves. PSCA fixes this with a dedicated ROW-SORTING phase that first balances
atoms across columns (each column ends with at least the atoms it needs), THEN
compresses each column independently. Because both phases move whole lines in
parallel and never swap atom order (collision-free by construction), PSCA's move
count scales SUBLINEARLY -- ~N^0.48 vs ~N^1.16 for LSAP/assignment in the paper.

Adapted to our task. Our target is the top-left side x side block; each target
column j in [0, side) needs exactly `side` atoms (rows 0..side-1). The algorithm:

  PHASE 1 -- ROW SORTING (balance columns):
    Repeatedly, for rows processed by a "closest to half-filled first" heuristic,
    shift atoms horizontally so surplus atoms move from columns that have more
    than they need toward columns that have fewer. Each row's shifts that share
    (source column, offset) batch into one AOD move (a COL move in our types:
    atoms change column, lines are the row indices). Order within a row is
    preserved. Continues until every target column holds >= `side` atoms (or no
    further progress).

  PHASE 2 -- COLUMN COMPRESSION (fill the block):
    Each target column independently compresses its atoms up to rows 0..side-1.
    Atoms in different columns sharing (source row, offset) batch into one ROW
    move. Order preserved, collision-free.

  PHASE 3 -- deficiency resolution:
    If row sorting could not fully balance (rare; happens when atoms are locally
    scarce), a final gather pulls surplus atoms from outside the block into any
    remaining empty block sites, guaranteeing a full block.

Degree of parallelism (DOP). The paper caps the number of tweezers per move; a
move of k atoms with DOP<k splits into ceil(k/DOP) moves. We expose `dop`
(default None = unlimited) to match that knob; it trades move count for hardware
homogeneity, and here only affects the reported move count.

Returns single-line-or-batched LineMove lists; batch afterward to fuse further.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ..core.target import Target
from ._line_model import apply_line_move, line_move_is_legal


def _emit_col_move(grid, rows, src_col, offset, moves, dop=None):
    """Emit one or more COL moves (atoms change column) for `rows` at `src_col`
    shifting by `offset`, respecting DOP. Applies to grid; returns success."""
    if offset == 0 or not rows:
        return False
    rows = sorted(rows)
    groups = ([rows] if dop is None
              else [rows[i:i + dop] for i in range(0, len(rows), dop)])
    any_ok = False
    for grp in groups:
        mv = LineMove(Axis.COL, tuple(grp), src_col, offset)
        ok, _ = line_move_is_legal(grid, mv)
        if ok:
            apply_line_move(grid, mv); moves.append(mv); any_ok = True
    return any_ok


def _emit_row_move(grid, cols, src_row, offset, moves, dop=None):
    """Emit ROW moves (atoms change row) for `cols` at `src_row` shifting by
    `offset`, respecting DOP."""
    if offset == 0 or not cols:
        return False
    cols = sorted(cols)
    groups = ([cols] if dop is None
              else [cols[i:i + dop] for i in range(0, len(cols), dop)])
    any_ok = False
    for grp in groups:
        mv = LineMove(Axis.ROW, tuple(grp), src_row, offset)
        ok, _ = line_move_is_legal(grid, mv)
        if ok:
            apply_line_move(grid, mv); moves.append(mv); any_ok = True
    return any_ok


def _column_needs(grid: Grid, side: int) -> np.ndarray:
    """How many more atoms each target column needs (>=0) or has spare (<0),
    counting atoms currently anywhere in that column vs the `side` it must hold.
    """
    have = grid.occ[:, :side].sum(axis=0)          # atoms in each target column
    return side - have                              # +ve = deficient


def _row_sort_pass(grid: Grid, target: Target, moves, dop=None) -> bool:
    """One sweep of row sorting toward balancing target columns. Returns True if
    any move was made.

    For each row (half-filled first), move surplus atoms from spare columns
    toward deficient target columns by horizontal shifts. We do it greedily and
    conservatively: within a row, for each deficient target column that has an
    empty cell in this row, pull the nearest atom in the same row from the
    surplus side one step toward it. Atoms sharing (src_col, offset) in the row
    fuse; order is preserved.
    """
    side = target.side
    n_rows, n_cols = grid.n_rows, grid.n_cols
    needs = _column_needs(grid, side)              # per target column
    if (needs <= 0).all():
        return False

    # row order: closest to half-filled first (paper's heuristic)
    fill = grid.occ.sum(axis=1) / n_cols
    row_order = sorted(range(n_rows), key=lambda r: abs(fill[r] - 0.5))

    moved = False
    for r in row_order:
        # recompute needs as we go (moves change balance)
        needs = _column_needs(grid, side)
        # deficient target columns that are empty in this row and could receive
        for j in range(side):
            if needs[j] <= 0:
                continue
            if grid.occ[r, j]:
                continue
            # find nearest atom in this row to the right of j (surplus reservoir
            # is to the right / outside block); shift it one step left toward j
            # by moving the atom immediately handling one hop.
            src = None
            for c in range(j + 1, n_cols):
                if grid.occ[r, c] and not grid.occ[r, c - 1]:
                    src = c
                    break
            if src is not None:
                if _emit_col_move(grid, [r], src, -1, moves, dop):
                    moved = True
    return moved


def _column_compress(grid: Grid, target: Target, moves, dop=None) -> None:
    """Compress each target column's atoms up into rows 0..side-1. Atoms in
    different columns sharing (source row, offset) fuse into one ROW move."""
    moved = True
    while moved:
        moved = False
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for c in range(grid.n_cols):
            col_atoms = [r for r in range(grid.n_rows) if grid.occ[r, c]]
            for target_row, cur_row in enumerate(col_atoms):
                if cur_row != target_row:
                    groups[(cur_row, target_row - cur_row)].append(c)
                    break
        for (src, off), cols in groups.items():
            if _emit_row_move(grid, cols, src, off, moves, dop):
                moved = True


def _gather_into_block(grid: Grid, target: Target, moves) -> None:
    """Fill any remaining empty block sites with surplus atoms (deficiency
    resolution). Reuses the corner-aware single-atom router."""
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


def psca_solve(grid: Grid, target: Target,
               dop: int | None = None, max_sort_passes: int = 200) -> list[LineMove]:
    """PSCA: row-sort to balance columns, compress columns, resolve deficiency.

    dop : degree of parallelism (max atoms per move); None = unlimited.
    Returns single-line/batched moves. Does not mutate `grid`.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < "
                         f"{target.n_required} block sites")

    work = grid.copy()
    moves: list[LineMove] = []

    # PHASE 1: row sorting until columns balanced or no progress
    for _ in range(max_sort_passes):
        if not _row_sort_pass(work, target, moves, dop):
            break

    # PHASE 2: column compression into the block
    _column_compress(work, target, moves, dop)

    # PHASE 3: resolve any residual deficiency
    _gather_into_block(work, target, moves)

    return moves


def psca_solve_batched(grid: Grid, target: Target,
                       dop: int | None = None,
                       window: int | None = None) -> list[LineMove]:
    """PSCA solve, then fuse compatible moves."""
    from ._batching import batch_moves
    raw = psca_solve(grid, target, dop=dop)
    if window is None:
        window = None if len(raw) <= 1500 else 400
    return batch_moves(grid, raw, window=window)

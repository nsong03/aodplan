"""
Compression solver -- a QRM-style baseline (arXiv:2411.12401).

This implements the compression / sorting family used by the state-of-the-art
FPGA rearrangement work (QRM, AtomFlow), as an alternative to the
assignment-based solver. It exists to be a faithful, literature-grounded BASELINE
so the assignment + CNN approach can be benchmarked against the method these
papers actually use.

WHY COMPRESSION (vs assignment). The AOD shifts whole rows/columns in one move,
so moving a line of atoms in lockstep is one hardware operation regardless of how
many atoms ride it. Compression exploits this by sliding atoms toward the target
corner in synchronized sweeps, rather than routing each atom to an individually
optimal site (which scatters the per-move offsets and destroys parallelism).
QRM's paper chooses compression for exactly this reason.

QRM specifics adapted here. QRM compresses toward the array CENTRE using a
quadrant split (4 quadrants flipped so each target corner aligns, one schedule
reused 4x for FPGA parallelism). Our target block is TOP-LEFT anchored, which is
precisely ONE quadrant of QRM -- so we run the single-quadrant compression:
column compaction (slide atoms up toward row 0) then row compaction (slide left
toward col 0), each sweep moving atoms in lockstep grouped by shared
(axis, source line, offset).

Completeness. Pure two-pass compression can leave the block a few atoms short
(atoms stranded outside the block after packing). A final gather pass pulls any
surplus atoms outside the block in to fill the remaining holes, so the solver
reaches 100% fill like the assignment baseline. This gather is the analogue of
QRM/AtomFlow's "resolve deficiencies" step.

Two variants:
  compress_solve         : full-offset packing (each atom moves toward its packed
                           slot in as few steps as possible; fewer total moves).
  compress_solve_sync    : synchronized single-step sweeps (each pass shifts the
                           whole frontier one step; more moves but wider batches,
                           closer to QRM's lockstep picture).
Both return single-line-or-batched LineMove lists a later pass can further fuse.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ..core.target import Target
from ._line_model import apply_line_move, line_move_is_legal

# --------------------------------------------------------------------------
# packing primitives
# --------------------------------------------------------------------------

def _pack_columns_up(grid: Grid, moves: list[LineMove]) -> None:
    """Slide atoms up within each column so each column packs toward row 0.

    Full-offset: the k-th atom from the top of a column goes to row k. Atoms in
    different columns that share (source row, offset) move in one batched LineMove.
    Processed top-down so no atom overtakes another.
    """
    moved = True
    while moved:
        moved = False
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for c in range(grid.n_cols):
            col_atoms = [r for r in range(grid.n_rows) if grid.occ[r, c]]
            for target_row, cur_row in enumerate(col_atoms):
                if cur_row != target_row:
                    groups[(cur_row, target_row - cur_row)].append(c)
                    break            # topmost misplaced atom in this column
        for (src, off), cols in groups.items():
            mv = LineMove(Axis.ROW, tuple(sorted(cols)), src, off)
            ok, _ = line_move_is_legal(grid, mv)
            if ok:
                apply_line_move(grid, mv); moves.append(mv); moved = True


def _pack_rows_left(grid: Grid, moves: list[LineMove]) -> None:
    """Slide atoms left within each row so each row packs toward col 0.

    Full-offset; atoms in different rows sharing (source col, offset) batch into
    one LineMove.
    """
    moved = True
    while moved:
        moved = False
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for r in range(grid.n_rows):
            row_atoms = [c for c in range(grid.n_cols) if grid.occ[r, c]]
            for target_col, cur_col in enumerate(row_atoms):
                if cur_col != target_col:
                    groups[(cur_col, target_col - cur_col)].append(r)
                    break
        for (src, off), rows in groups.items():
            mv = LineMove(Axis.COL, tuple(sorted(rows)), src, off)
            ok, _ = line_move_is_legal(grid, mv)
            if ok:
                apply_line_move(grid, mv); moves.append(mv); moved = True


def _sync_sweep(grid: Grid, moves: list[LineMove], up: bool) -> None:
    """One family of synchronized single-step sweeps toward row 0 (up=True) or
    col 0 (up=False). Each pass shifts every atom with an empty cell in the
    target direction one step; atoms sharing a source line batch into one LineMove.
    Wider batches, more passes than full-offset packing.
    """
    moved = True
    while moved:
        moved = False
        if up:
            by_row: dict[int, list[int]] = defaultdict(list)
            for r in range(1, grid.n_rows):
                for c in range(grid.n_cols):
                    if grid.occ[r, c] and not grid.occ[r - 1, c]:
                        by_row[r].append(c)
            for r, cols in by_row.items():
                mv = LineMove(Axis.ROW, tuple(cols), r, -1)
                ok, _ = line_move_is_legal(grid, mv)
                if ok:
                    apply_line_move(grid, mv); moves.append(mv); moved = True
        else:
            by_col: dict[int, list[int]] = defaultdict(list)
            for c in range(1, grid.n_cols):
                for r in range(grid.n_rows):
                    if grid.occ[r, c] and not grid.occ[r, c - 1]:
                        by_col[c].append(r)
            for c, rows in by_col.items():
                mv = LineMove(Axis.COL, tuple(rows), c, -1)
                ok, _ = line_move_is_legal(grid, mv)
                if ok:
                    apply_line_move(grid, mv); moves.append(mv); moved = True


# --------------------------------------------------------------------------
# deficiency resolution (gather surplus atoms into remaining block holes)
# --------------------------------------------------------------------------

def _gather_into_block(grid: Grid, target: Target,
                       moves: list[LineMove]) -> None:
    """Fill any remaining empty block sites by routing surplus atoms (outside the
    block) into them, one atom at a time via a two-leg path. This is the
    "resolve deficiencies" step; it guarantees a full block after compression.

    Reuses the same corner-aware idea as the assignment router but only for the
    handful of leftover holes, so it adds few moves.
    """
    from .assignment import _route_atom

    block = target.mask
    empties = [(int(r), int(c)) for (r, c) in np.argwhere(block & ~grid.occ)]
    if not empties:
        return
    # nearest surplus donor for each empty, filled from bottom-right of block out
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


# --------------------------------------------------------------------------
# public solvers
# --------------------------------------------------------------------------

def compress_solve(grid: Grid, target: Target) -> list[LineMove]:
    """QRM-style compression: pack columns up, pack rows left, then resolve any
    deficiency. Full-offset packing (fewer total moves). Returns single-line /
    batched moves; batch afterward to fuse further. Does not mutate `grid`.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < "
                         f"{target.n_required} block sites")
    work = grid.copy()
    moves: list[LineMove] = []
    _pack_columns_up(work, moves)
    _pack_rows_left(work, moves)
    _gather_into_block(work, target, moves)
    return moves


def compress_solve_sync(grid: Grid, target: Target) -> list[LineMove]:
    """Compression via synchronized single-step sweeps (wider batches, more
    passes; closest to QRM's lockstep picture), then resolve deficiency.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < "
                         f"{target.n_required} block sites")
    work = grid.copy()
    moves: list[LineMove] = []
    _sync_sweep(work, moves, up=True)
    _sync_sweep(work, moves, up=False)
    _gather_into_block(work, target, moves)
    return moves


def compress_solve_batched(grid: Grid, target: Target,
                           sync: bool = False,
                           window: int | None = None) -> list[LineMove]:
    """Compression solve, then fuse compatible moves. `sync` selects the
    synchronized-sweep variant.
    """
    from ._batching import batch_moves
    raw = (compress_solve_sync(grid, target) if sync
           else compress_solve(grid, target))
    if window is None:
        window = None if len(raw) <= 1500 else 400
    return batch_moves(grid, raw, window=window)

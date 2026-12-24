"""
Simplified ports of three published rearrangement algorithms, named
<first-author><year>_<algorithm>:

  wang2023_tetris  -- Wang et al., "Accelerating the Assembly of Defect-Free
                      Atomic Arrays with Maximum Parallelisms", Phys. Rev.
                      Applied 19, 054032 (2023). The "Tetris" algorithm: an
                      FPGA-oriented, row-by-row parallel sort then column
                      compression.

  zhang2025_pcfa   -- Zhang et al., "A Fast Rearrangement Method for Defect-Free
                      Atom Arrays", Photonics 12, 117 (2025). The Parallel
                      Compression Filling Algorithm (PCFA): row-compress ->
                      fill gaps (richest row feeds emptiest) -> eject excess.

  li2025_ppm       -- Li et al., "Rapid parallel atomic array assembly via
                      reduced path-planning algorithm", Optics Express 33, 50034
                      (2025). The PPM algorithm: reduced Hungarian position
                      matching with a diagonal penalty, then parallel
                      row/column path planning.

SHARED HARDWARE MODEL. All three papers assume a 2D-AOD that moves atoms one ROW
or one COLUMN at a time -- a single move selects a line and shifts the atoms on it
in parallel by a shared offset. This matches our `LineMove` primitive exactly (a
single source line, atoms shifted together), so these implementations use the
existing move/scoring infrastructure. (Notably, this confirms the line-based move
model rather than a 2D row x column "rectangle grab".)

Each solver returns a list of `LineMove` and reaches 100% fill; batch afterward to
fuse compatible moves as with the other solvers.

Fidelity note. These ports keep each algorithm's main steps but shift one line by
one offset at a time, so they need many more moves than the papers report (360
against 35 for Li et al. at 1,024 atoms, for example; docs/literature.md). Cite them
as "<name>-style".
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ..core.target import Target
from ._line_model import apply_line_move, line_move_is_legal

# ==========================================================================
# shared helpers (row/column parallel moves)
# ==========================================================================

def _emit_row_line(grid, cols, src_row, offset, moves):
    """One ROW move: atoms at (src_row, c) for c in cols shift to (src_row+offset,
    c). All share axis/src/offset -> one parallel move."""
    if offset == 0 or not cols:
        return False
    mv = LineMove(Axis.ROW, tuple(sorted(cols)), src_row, offset)
    if line_move_is_legal(grid, mv)[0]:
        apply_line_move(grid, mv)
        moves.append(mv)
        return True
    return False


def _emit_col_line(grid, rows, src_col, offset, moves):
    """One COL move: atoms at (r, src_col) for r in rows shift to (r,
    src_col+offset)."""
    if offset == 0 or not rows:
        return False
    mv = LineMove(Axis.COL, tuple(sorted(rows)), src_col, offset)
    if line_move_is_legal(grid, mv)[0]:
        apply_line_move(grid, mv)
        moves.append(mv)
        return True
    return False


def _pack_row_left(grid, r, side_limit, moves):
    """Compress atoms in row r toward column 0 (into columns 0..). Each pass moves
    the atoms sharing an offset together; repeats until packed. Returns nothing.
    """
    moved = True
    while moved:
        moved = False
        atoms = [c for c in range(grid.n_cols) if grid.occ[r, c]]
        groups = defaultdict(list)
        for slot, c in enumerate(atoms):
            if c != slot:
                groups[c - slot].append(c)  # offset (negative = left) -> src cols... but src differs
                break
        # move the single topmost-misplaced atom's run: simpler + always legal
        for slot, c in enumerate(atoms):
            if c != slot:
                if _emit_col_line(grid, [r], c, slot - c, moves):
                    moved = True
                break


def _gather_into_block(grid, target, moves):
    """Fill remaining empty block cells one atom at a time from nearest surplus.
    Guarantees 100% fill; used as the deficiency-resolution tail."""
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


# ==========================================================================
# Wang 2023 -- Tetris (row-sort then column-compress)
# ==========================================================================

def wang2023_tetris(grid: Grid, target: Target) -> list[LineMove]:
    """Tetris algorithm (Wang et al. 2023): balance columns by row-sorting so
    each target column holds >= the atoms it needs, then compress columns into
    the block. Row/column parallel moves throughout. Deficiency resolved at the
    end for 100% fill.

    This is the maximum-parallelism, FPGA-oriented member of the sort-and-
    compress family (closely related to PSCA). Does not mutate `grid`.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} < {target.n_required}")

    work = grid.copy()
    moves: list[LineMove] = []
    side = target.side
    H, W = work.n_rows, work.n_cols

    # PHASE 1 -- row sorting to balance columns: for each target column deficient
    # in atoms, pull an atom into it from within the same row (horizontal shift),
    # feeding deficient columns from surplus columns. Prioritize as the paper does.
    for _ in range(H * W):
        need = side - work.occ[:, :side].sum(axis=0)  # per target column
        if (need <= 0).all():
            break
        progressed = False
        # process rows closest to half-filled first (paper heuristic)
        fill = work.occ.sum(axis=1) / W
        for r in sorted(range(H), key=lambda rr: abs(fill[rr] - 0.5)):
            need = side - work.occ[:, :side].sum(axis=0)
            for j in range(side):
                if need[j] <= 0 or work.occ[r, j]:
                    continue
                # nearest atom to the right in this row that can slide left to j
                src = None
                for c in range(j + 1, W):
                    if work.occ[r, c] and not work.occ[r, c - 1]:
                        src = c
                        break
                if src is not None and _emit_col_line(work, [r], src, -1, moves):
                    progressed = True
        if not progressed:
            break

    # PHASE 2 -- column compression: pack each column up into the block rows.
    moved = True
    while moved:
        moved = False
        groups = defaultdict(list)
        for c in range(W):
            col_atoms = [r for r in range(H) if work.occ[r, c]]
            for slot, r in enumerate(col_atoms):
                if r != slot:
                    groups[(r, slot - r)].append(c)
                    break
        for (src, off), cols in groups.items():
            if _emit_row_line(work, cols, src, off, moves):
                moved = True

    # PHASE 3 -- deficiency resolution
    _gather_into_block(work, target, moves)
    return moves


# ==========================================================================
# Zhang 2025 -- PCFA (Parallel Compression Filling Algorithm)
# ==========================================================================

def zhang2025_pcfa(grid: Grid, target: Target) -> list[LineMove]:
    """PCFA (Zhang et al. 2025): (1) ensure enough atoms; (2) row compression --
    push atoms in each row toward column 0; (3) fill gaps -- rows short of `side`
    atoms receive atoms from the richest rows (richest feeds emptiest); (4) eject
    excess. Row/column parallel moves. Reaches 100% fill.

    Difference from Tetris: PCFA compresses rows FIRST (horizontal), then fills
    row deficiencies from other rows vertically, rather than balancing columns
    first. Does not mutate `grid`.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} < {target.n_required}")

    work = grid.copy()
    moves: list[LineMove] = []
    side = target.side
    H, W = work.n_rows, work.n_cols

    # STEP 2 -- row compression: compress every row's atoms toward column 0.
    for r in range(H):
        _pack_row_left(work, r, side, moves)

    # STEP 3 -- fill the gap: each target row 0..side-1 needs `side` atoms in
    # columns 0..side-1. Rows short of that pull atoms down from atom-rich rows
    # (rows below, or surplus rows), richest-feeds-emptiest, in parallel columns.
    for _ in range(H * W):
        # count atoms currently in the target columns of each row
        row_fill = work.occ[:, :side].sum(axis=1)
        deficient = [r for r in range(side) if row_fill[r] < side]
        if not deficient:
            break
        # emptiest target row first
        deficient.sort(key=lambda r: row_fill[r])
        progressed = False
        for r in deficient:
            # empty target columns in this row
            empty_cols = [c for c in range(side) if not work.occ[r, c]]
            if not empty_cols:
                continue
            # for each empty target cell, pull nearest atom from below in same col
            for c in empty_cols:
                src_r = None
                for rr in range(r + 1, H):
                    if work.occ[rr, c] and not work.occ[rr - 1, c]:
                        # ensure moving up to r is clear (r..rr-1 empty in col c)
                        if all(not work.occ[k, c] for k in range(r, rr)):
                            src_r = rr
                            break
                if src_r is not None and _emit_row_line(work, [c], src_r, r - src_r, moves):
                    progressed = True
        if not progressed:
            break

    # STEP 4 -- deficiency resolution (analogue of eject/refill for full block)
    _gather_into_block(work, target, moves)
    return moves


# ==========================================================================
# Li 2025 -- PPM (reduced Hungarian matching + parallel path planning)
# ==========================================================================

def _ppm_cost_matrix(donors, sites, L, diag_penalty=True):
    """PPM cost: Manhattan distance plus a constant L penalty for diagonal moves
    (both coordinates differ), so same-row / same-column matches are preferred
    (the AOD moves those in parallel; diagonals it cannot)."""
    D = np.abs(donors[:, None, 0] - sites[None, :, 0]) \
        + np.abs(donors[:, None, 1] - sites[None, :, 1])
    if diag_penalty:
        diag = (donors[:, None, 0] != sites[None, :, 0]) \
             & (donors[:, None, 1] != sites[None, :, 1])
        D = D + diag * L
    return D


def li2025_ppm(grid: Grid, target: Target) -> list[LineMove]:
    """PPM (Li et al. 2025): reduced Hungarian position matching with a diagonal
    penalty, then parallel row/column path planning.

    Position matching (P): match alpha (atoms outside the block) to beta (empty
    block sites) only -- already-correct atoms are skipped (the paper's "reduced
    position matching"). Cost is Manhattan + L*[diagonal], favoring same-row/col
    pairings that the AOD can move in parallel.

    Path planning + move (P, M): each matched atom moves horizontally then
    vertically (or directly, if aligned). Atoms sharing a source line and offset
    fuse into one parallel move. Collisions are avoided by ordering moves so
    destinations are cleared first, with a repair fallback for any residual
    conflicts (the paper's trajectory-correction / target-exchange, realized here
    via ordered routing + single-atom repair). Does not mutate `grid`.
    """
    from scipy.optimize import linear_sum_assignment

    from .assignment import _route_atom

    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} < {target.n_required}")

    work = grid.copy()
    moves: list[LineMove] = []
    block = target.mask
    L = max(work.n_rows, work.n_cols)  # diagonal penalty >= max dimension

    # reduced matching: alpha = occupied outside block, beta = empty inside block
    donors = np.argwhere(work.occ & ~block)
    sites = np.argwhere(block & ~work.occ)
    if len(sites) == 0:
        return moves
    if len(donors) < len(sites):
        raise ValueError("not enough donor atoms for reduced matching")

    C = _ppm_cost_matrix(donors, sites, L, diag_penalty=True)
    ri, ci = linear_sum_assignment(C)  # rows=donors, cols=sites (rectangular ok)
    pairs = [((int(donors[r][0]), int(donors[r][1])),
              (int(sites[c][0]), int(sites[c][1]))) for r, c in zip(ri, ci)]

    # path planning + parallel move: route each atom horizontally then vertically.
    # Order so that atoms already in a target column settle first, reducing
    # collisions; use the shared corner-aware router (handles legality + repair).
    # Sort by descending distance so long hauls move before their lanes fill.
    pairs.sort(key=lambda p: -(abs(p[0][0]-p[1][0]) + abs(p[0][1]-p[1][1])))
    for (ar, ac), (sr, sc) in pairs:
        _route_atom(work, (ar, ac), (sr, sc), moves)

    # any residual empties (from a rare routing conflict) -> gather
    _gather_into_block(work, target, moves)
    return moves


# ==========================================================================
# batched convenience wrappers
# ==========================================================================

def _batched(solver, grid, target, window):
    from ._batching import batch_moves
    raw = solver(grid, target)
    if window is None:
        window = None if len(raw) <= 2000 else 500
    return batch_moves(grid, raw, window=window)


def wang2023_tetris_batched(grid, target, window=None):
    return _batched(wang2023_tetris, grid, target, window)


def zhang2025_pcfa_batched(grid, target, window=None):
    return _batched(zhang2025_pcfa, grid, target, window)


def li2025_ppm_batched(grid, target, window=None):
    return _batched(li2025_ppm, grid, target, window)

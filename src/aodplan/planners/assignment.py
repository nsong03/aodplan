"""
Compaction solver.

Produces a near-optimal move sequence that gathers atoms into the top-left
X*X block. Strategy:

  1. ASSIGN. Compute which atoms fill which block sites via the optimal
     min-cost (Hungarian, Manhattan) assignment. This is the distance-optimal
     pairing and also the CNN's training target, so solver and model share a
     notion of "optimal".

  2. ROUTE. Realize the assignment with legal moves. Each assigned atom must
     travel from its source to its block site. Under the half-spacing model a
     single atom can always reach its destination in at most two axis-aligned
     moves (one column shift + one row shift), bypassing static atoms via the
     gap. We route column-first then row, applying to a live grid so the block
     fills without conflicts, and emit single-line moves that a later batching
     pass fuses into wide parallel moves.

This is the reference "near-optimal" solver used to generate solved runs. It is
assignment-optimal in total distance; the routing adds moves but not extra
travel beyond the assignment (each atom moves exactly its Manhattan distance,
split across <=2 moves). Batching then amortizes the per-move loading cost.

Public entry points:
  solve(grid, target)          -> list[LineMove]   (routed, unbatched)
  solve_batched(grid, target)  -> list[LineMove]   (routed + fused)
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ..core.target import Target
from ._line_model import apply_line_move, line_move_is_legal


class Solver(Protocol):
    def __call__(self, grid: Grid, target: Target) -> list[LineMove]: ...


def optimal_assignment(grid: Grid, target: Target):
    """Near-optimal assignment of atoms to block sites, computed efficiently.

    Reduced formulation: atoms already inside the block STAY (moving a correctly
    placed atom only wastes moves), so we solve the assignment only for the atoms
    that must move -- donors OUTSIDE the block -- against the block sites still
    EMPTY. This is both faster (a much smaller matrix; ~37x at 100x100) and more
    correct than assigning all atoms to all sites, since it never relocates an
    atom that is already in place.

    Returns (moving_pairs, stay_count):
      moving_pairs : list of (atom_rc, site_rc) tuples for atoms that must move
      stay_count   : number of atoms already in the block that stay put
    Both coordinates are (row, col) int tuples. When the block is feasible,
    len(moving_pairs) + stay_count == block sites.
    """
    from scipy.optimize import linear_sum_assignment

    block = target.mask
    in_block = grid.occ & block
    stay_count = int(in_block.sum())

    need_rc = np.argwhere(block & ~grid.occ)      # empty block sites to fill
    donor_rc = np.argwhere(grid.occ & ~block)     # atoms outside the block

    if len(need_rc) == 0:
        return [], stay_count
    if len(donor_rc) == 0:
        return [], stay_count

    d = (np.abs(donor_rc[:, 0][:, None] - need_rc[:, 0][None, :])
         + np.abs(donor_rc[:, 1][:, None] - need_rc[:, 1][None, :]))
    ri, ci = linear_sum_assignment(d)             # donors x needs (rectangular)
    pairs = [((int(donor_rc[a][0]), int(donor_rc[a][1])),
              (int(need_rc[b][0]), int(need_rc[b][1]))) for a, b in zip(ri, ci)]
    return pairs, stay_count


def _try_leg(grid: Grid, axis: Axis, line: int, src: int, dst: int,
             moves: list[LineMove]) -> bool:
    """Attempt one straight leg; apply and record if legal. Returns success."""
    if dst == src:
        return True
    mv = LineMove(axis, (line,), src, dst - src)
    ok, _ = line_move_is_legal(grid, mv)
    if not ok:
        return False
    apply_line_move(grid, mv)
    moves.append(mv)
    return True


def _route_atom(grid: Grid, src_rc, dst_rc, moves: list[LineMove]) -> bool:
    """LineMove one atom from src to dst via axis-aligned legs, corner-aware.

    An L-shaped two-leg route has a CORNER cell the atom rests on between legs;
    that corner must be empty. We try both corners (horizontal-first via corner
    (sr,dc), vertical-first via corner (dr,sc)). If both corners are occupied, we
    detour through an empty staging column to the right of the block, which is
    guaranteed to have free cells (the grid holds only ~block-sized atoms and the
    staging region is sparse). Applies to the live grid; returns True on success.

    Under the half-spacing model straight legs never collide with static atoms in
    transit, so only leg destinations (corners and the final site) must be free.
    """
    sr, sc = int(src_rc[0]), int(src_rc[1])
    dr, dc = int(dst_rc[0]), int(dst_rc[1])

    if (sr, sc) == (dr, dc):
        return True

    # Option A: horizontal first, corner (sr, dc)
    if not grid.occ[sr, dc] or dc == sc:
        trial: list[LineMove] = []
        if _try_leg(grid, Axis.COL, sr, sc, dc, trial) and \
           _try_leg(grid, Axis.ROW, dc, sr, dr, trial):
            moves.extend(trial)
            return True
        _undo(grid, trial)

    # Option B: vertical first, corner (dr, sc)
    if not grid.occ[dr, sc] or dr == sr:
        trial = []
        if _try_leg(grid, Axis.ROW, sc, sr, dr, trial) and \
           _try_leg(grid, Axis.COL, dr, sc, dc, trial):
            moves.extend(trial)
            return True
        _undo(grid, trial)

    # Option C: detour through an empty staging cell. Find a free column to the
    # right (or any free cell in row sr outside the block) to use as a corner.
    n_cols = grid.n_cols
    for stage_c in range(n_cols - 1, dc, -1):
        if not grid.occ[sr, stage_c] and not grid.occ[dr, stage_c]:
            trial = []
            # sr,sc -> sr,stage_c -> dr,stage_c -> dr,dc
            if (_try_leg(grid, Axis.COL, sr, sc, stage_c, trial) and
                    _try_leg(grid, Axis.ROW, stage_c, sr, dr, trial) and
                    _try_leg(grid, Axis.COL, dr, stage_c, dc, trial)):
                moves.extend(trial)
                return True
            _undo(grid, trial)

    return False


def _undo(grid: Grid, applied: list[LineMove]) -> None:
    """Reverse a list of already-applied moves (for backtracking a failed route)."""
    for mv in reversed(applied):
        inv = LineMove(mv.axis, mv.lines, mv.src + mv.offset, -mv.offset)
        apply_line_move(grid, inv)


def route_assignment(grid: Grid, target: Target,
                     pairs: list, allow_repair: bool = True) -> list[LineMove]:
    """Route a given atom->site assignment into legal moves, corner-aware.

    Takes ANY list of (donor_rc, site_rc) pairs -- from the Hungarian solver OR
    from a model's decoded prediction -- and realizes it with legal moves on a
    copy of `grid`. Returns the move list (single-line; batch afterward).

    Shared by `compact_solve` (exact assignment) and the model path (predicted
    assignment). Fills empty block sites from the bottom-right outward so atoms
    arriving from the sparse staging region don't cross freshly placed ones.

    If `allow_repair` is True and the given pairs leave block sites empty (a
    predicted assignment may be incomplete or route-blocked), a final pass fills
    any remaining empty block sites using the Hungarian assignment on whatever
    donors are still available. This makes a model's output a valid full solution
    even when its predictions are imperfect -- the cost then reflects how much
    repair was needed. Set allow_repair=False to score the raw prediction alone.

    Does not mutate `grid`.
    """
    work = grid.copy()
    moves: list[LineMove] = []

    order = sorted(pairs, key=lambda p: (-p[1][0], -p[1][1]))
    unrouted = []
    for src_rc, dst_rc in order:
        # skip a pair whose destination is already filled (e.g. two predictions
        # collided on one site) or whose source no longer holds an atom
        if work.occ[dst_rc[0], dst_rc[1]] and (dst_rc != src_rc):
            continue
        if not work.occ[src_rc[0], src_rc[1]]:
            continue
        if not _route_atom(work, src_rc, dst_rc, moves):
            unrouted.append((src_rc, dst_rc))

    for _ in range(3):
        if not unrouted:
            break
        still = []
        for src_rc, dst_rc in unrouted:
            if work.occ[dst_rc[0], dst_rc[1]] and (dst_rc != src_rc):
                continue
            if not work.occ[src_rc[0], src_rc[1]]:
                continue
            if not _route_atom(work, src_rc, dst_rc, moves):
                still.append((src_rc, dst_rc))
        unrouted = still

    if allow_repair:
        # fill any still-empty block sites with a fresh Hungarian assignment on
        # the remaining donors (atoms outside the block)
        remaining_pairs, _ = optimal_assignment(work, target)
        if remaining_pairs:
            r_order = sorted(remaining_pairs, key=lambda p: (-p[1][0], -p[1][1]))
            for _ in range(4):
                if not r_order:
                    break
                still = []
                for src_rc, dst_rc in r_order:
                    if work.occ[dst_rc[0], dst_rc[1]] and (dst_rc != src_rc):
                        continue
                    if not work.occ[src_rc[0], src_rc[1]]:
                        continue
                    if not _route_atom(work, src_rc, dst_rc, moves):
                        still.append((src_rc, dst_rc))
                r_order = still

    return moves


def compact_solve(grid: Grid, target: Target) -> list[LineMove]:
    """Reference assignment-based compaction solver. Returns single-line moves.

    Atoms already in the block stay; only donor atoms outside the block are
    routed to empty block sites (the reduced, near-optimal assignment). Works on
    a copy; input grid is not mutated.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < "
                         f"{target.n_required} block sites")

    moving_pairs, _ = optimal_assignment(grid, target)
    # allow_repair is a no-op here (the Hungarian assignment is complete) but
    # harmless; kept for a single routing path.
    return route_assignment(grid, target, moving_pairs, allow_repair=True)


def solve(grid: Grid, target: Target) -> list[LineMove]:
    """Default solver entry point (assignment-based compaction)."""
    return compact_solve(grid, target)


def solve_batched(grid: Grid, target: Target,
                  window: int | None = None) -> list[LineMove]:
    """Solve, then fuse single-line moves into wide parallel AOD moves."""
    from ._batching import batch_moves
    raw = compact_solve(grid, target)
    if window is None:
        window = None if len(raw) <= 1500 else 400
    return batch_moves(grid, raw, window=window)

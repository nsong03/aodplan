"""Rectangle planners: fly solid blocks of atoms into empty blocks of the target.

Because transit is free (fly-through), a solid ``M x N`` block of atoms can be
flown anywhere in one move; only its landing sites need to be empty. Both
planners below repeat one idea: find a large empty rectangle in the target, find
a solid rectangle of atoms of the same shape, and fly one onto the other.

* :func:`rect_fly_hybrid` searches shapes from large to small for each move and
  never loses an atom except in the last few single-atom moves.
* :func:`rect_fly_fast` chooses each move from just two largest-rectangle scans,
  so it is much faster on large arrays but less careful.
"""

from __future__ import annotations

import numpy as np

from ..core.grid import Grid
from ..core.moves import RectMove
from ..core.physics import apply_move, move_outcome, target_gain
from ..core.target import Target
from ._geometry import largest_true_rectangle, solid_source_of_shape

__all__ = ["rect_fly_hybrid", "rect_fly_fast"]


def _nearest_single(occ: np.ndarray, empty_block: np.ndarray,
                    donors: np.ndarray) -> RectMove | None:
    """A 1x1 move from the donor nearest to the first empty target site."""
    er, ec = (int(v) for v in np.argwhere(empty_block)[0])
    dd = np.argwhere(donors)
    if len(dd) == 0:
        return None
    dist = np.abs(dd[:, 0] - er) + np.abs(dd[:, 1] - ec)
    sr, sc = dd[int(np.argmin(dist))]
    return RectMove(int(sr), int(sc), 1, 1, er - int(sr), ec - int(sc))


def rect_fly_hybrid(grid: Grid, target: Target, max_iter: int = 100_000) -> list[RectMove]:
    """Widest clean move first: largest solid rectangle that fits the largest hole.

    Each step finds the largest empty rectangle in the target, then tries shapes
    from that size down, flying the first solid block of atoms (preferably from
    outside the target) that fills target sites without losing any atom. If no
    rectangle works, it moves the nearest single atom into the first hole.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} atoms < {target.n_required} sites")
    work = grid.copy()
    block = target.mask
    side = target.side
    moves: list[RectMove] = []
    guard = 0

    while (block & ~work.occ).any() and guard < max_iter:
        guard += 1
        empty_block = block & ~work.occ

        # 1) the largest hole, matched with a solid source of the largest shape that exists
        _, er, ec, eM, eN = largest_true_rectangle(empty_block)
        best_mv, best_gain = None, 0
        for M in range(min(eM, side), 0, -1):
            for N in range(min(eN, side), 0, -1):
                if M * N <= best_gain:
                    break
                forbidden = np.zeros_like(block)
                forbidden[er:er + M, ec:ec + N] = True
                src = solid_source_of_shape(work.occ, M, N, forbidden | block)
                if src is None:
                    src = solid_source_of_shape(work.occ, M, N, forbidden)
                if src is None:
                    continue
                sr, sc = src
                mv = RectMove(sr, sc, M, N, er - sr, ec - sc)
                # rank by target sites gained, not atoms placed: a source inside the
                # target places atoms without progress (see target_gain)
                gain = target_gain(work, mv, block)
                if move_outcome(work, mv).lost == 0 and gain > 0 and gain > best_gain:
                    best_mv, best_gain = mv, gain
                    break        # largest first: the first hit is best for this M
            if best_mv is not None and best_gain >= eN:
                break

        if best_mv is not None:
            apply_move(work, best_mv)
            moves.append(best_mv)
            continue

        # 2) fall back to the nearest single atom
        mv = _nearest_single(work.occ, empty_block, work.occ & ~block)
        if mv is None:
            break
        apply_move(work, mv)
        moves.append(mv)

    return moves


def rect_fly_fast(grid: Grid, target: Target, max_moves: int = 500_000) -> list[RectMove]:
    """Fast greedy: fly the overlap of the largest hole and the largest solid donor block.

    Each step takes the largest empty rectangle in the target and the largest solid
    rectangle of atoms outside it, and flies the part of the second that fits the
    first. If that would lose atoms or place none, it moves the nearest single atom
    instead.
    """
    work = grid.copy()
    block = np.asarray(target.mask, dtype=bool)
    moves: list[RectMove] = []
    guard = 0

    while (block & ~work.occ).any() and guard < max_moves:
        guard += 1
        empty_block = block & ~work.occ
        donors = work.occ & ~block

        ea, er, ec, eM, eN = largest_true_rectangle(empty_block)
        sa, sr, sc, sM, sN = largest_true_rectangle(donors)
        if ea == 0 or sa == 0:
            break

        M, N = min(eM, sM), min(eN, sN)
        mv = (RectMove(sr, sc, M, N, er - sr, ec - sc) if M > 0 and N > 0
              else _nearest_single(work.occ, empty_block, donors))
        if mv is None:
            break
        out = move_outcome(work, mv)
        if out.placed == 0 or out.lost > 0:
            mv = _nearest_single(work.occ, empty_block, donors)   # a clean 1x1 instead
            if mv is None or move_outcome(work, mv).placed == 0:
                break
        apply_move(work, mv)
        moves.append(mv)

    return moves

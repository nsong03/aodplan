"""What a move does to the atoms: the landing rules.

When a :class:`~aodplan.core.moves.RectMove` runs:

1. **Pick-up.** Every site in the aperture gets a tweezer, so every atom in the
   aperture is lifted, whether the planner wanted it or not.
2. **Transit.** The tweezers ride half a spacing off the lattice, so nothing
   happens on the way (fly-through).
3. **Landing.** Each tweezer lands on its destination site:

   * carried atom onto an empty site: the atom is **placed**;
   * carried atom onto an occupied site: **collision**, both atoms are lost;
   * empty tweezer onto an occupied site: **eviction**, the resident is lost
     (two overlapping traps push it out);
   * carried atom past the edge of the array: **off-grid**, the atom is lost.

A destination inside the aperture's own source window is never a collision: that
atom was lifted by the same move and is out of the way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid
from .moves import RectMove

__all__ = ["MoveOutcome", "move_outcome", "apply_move", "target_gain",
           "trim_to_carried", "track_identity"]


@dataclass(frozen=True)
class MoveOutcome:
    """What one move did.

    Attributes
    ----------
    placed : int
        Carried atoms that landed safely.
    collisions : int
        Carried atoms that landed on another atom (each one loses 2 atoms).
    evictions : int
        Empty tweezers that landed on an atom (each one loses 1 atom).
    offgrid : int
        Carried atoms that left the array (each one loses 1 atom).
    """

    placed: int
    collisions: int
    evictions: int
    offgrid: int

    @property
    def lost(self) -> int:
        """Total atoms lost."""
        return 2 * self.collisions + self.evictions + self.offgrid

    @property
    def carried(self) -> int:
        """Atoms the move picked up."""
        return self.placed + self.collisions + self.offgrid


# -- the model, in window coordinates -----------------------------------------

def _clipped_window(arr: np.ndarray, r0: int, c0: int, M: int, N: int):
    """The ``M x N`` window of ``arr`` at ``(r0, c0)``, and a mask of which cells are on the array.

    Cells off the array read as False/0.
    """
    H, W = arr.shape
    rows = np.arange(r0, r0 + M)
    cols = np.arange(c0, c0 + N)
    rin = (rows >= 0) & (rows < H)
    cin = (cols >= 0) & (cols < W)
    out = np.zeros((M, N), dtype=arr.dtype)
    if rin.any() and cin.any():
        out[np.ix_(rin, cin)] = arr[np.ix_(rows[rin], cols[cin])]
    return out, (rin[:, None] & cin[None, :])


def _masks(grid: Grid, mv: RectMove):
    """Per-tweezer masks over the aperture, in window coordinates.

    Returns ``(carried, dst_occ, resident, on_grid)``:

    * ``carried``: the tweezer picks up an atom.
    * ``dst_occ``: its destination holds an atom (False off the array).
    * ``resident``: its destination holds an atom that this move is *not* lifting.
      That atom is lost on landing, whether or not the tweezer carries one.
    * ``on_grid``: its destination is on the array.
    """
    r0, c0, M, N, dr, dc = mv.r0, mv.c0, mv.M, mv.N, mv.dr, mv.dc
    carried = grid.occ[r0:r0 + M, c0:c0 + N].copy()
    dst_occ, on_grid = _clipped_window(grid.occ, r0 + dr, c0 + dc, M, N)
    i = np.arange(M)[:, None] + dr
    j = np.arange(N)[None, :] + dc
    in_src = (i >= 0) & (i < M) & (j >= 0) & (j < N)
    return carried, dst_occ, dst_occ & ~in_src & on_grid, on_grid


def _shift_window(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """``b[i, j] = a[i - dr, j - dc]`` inside the window, False elsewhere."""
    M, N = a.shape
    out = np.zeros_like(a)
    si0, si1 = max(0, -dr), min(M, M - dr)
    sj0, sj1 = max(0, -dc), min(N, N - dc)
    if si1 > si0 and sj1 > sj0:
        out[max(0, dr):min(M, M + dr), max(0, dc):min(N, N + dc)] = a[si0:si1, sj0:sj1]
    return out


def _outcome(carried, resident, on_grid) -> MoveOutcome:
    return MoveOutcome(
        placed=int(np.count_nonzero(carried & on_grid & ~resident)),
        collisions=int(np.count_nonzero(carried & resident)),
        evictions=int(np.count_nonzero(resident & ~carried)),
        offgrid=int(np.count_nonzero(carried & ~on_grid)),
    )


def _check_aperture(grid: Grid, mv: RectMove) -> None:
    if mv.r0 < 0 or mv.c0 < 0 or mv.r0 + mv.M > grid.n_rows or mv.c0 + mv.N > grid.n_cols:
        raise ValueError(f"{mv} picks up outside the {grid.n_rows}x{grid.n_cols} array")


# -- public API ---------------------------------------------------------------

def move_outcome(grid: Grid, mv: RectMove) -> MoveOutcome:
    """What ``mv`` would do to ``grid``, without changing it."""
    _check_aperture(grid, mv)
    carried, _, resident, on_grid = _masks(grid, mv)
    return _outcome(carried, resident, on_grid)


def apply_move(grid: Grid, mv: RectMove) -> MoveOutcome:
    """Run ``mv`` on ``grid`` in place and return what it did."""
    _check_aperture(grid, mv)
    carried, _, resident, on_grid = _masks(grid, mv)
    out = _outcome(carried, resident, on_grid)
    land = carried & on_grid & ~resident
    occ = grid.occ
    r0, c0, M, N, dr, dc = mv.r0, mv.c0, mv.M, mv.N, mv.dr, mv.dc
    occ[r0:r0 + M, c0:c0 + N] = False            # lift everything in the aperture
    ii, jj = np.nonzero(resident)                # residents under the landing are lost
    occ[r0 + ii + dr, c0 + jj + dc] = False
    ii, jj = np.nonzero(land)                    # survivors land
    occ[r0 + ii + dr, c0 + jj + dc] = True
    return out


def target_gain(grid: Grid, mv: RectMove, mask: np.ndarray) -> int:
    """Change in the number of filled target sites if ``mv`` runs.

    ``gain = filled - vacated - swept``: target sites newly filled, minus target
    sites the move empties by lifting their atom, minus target atoms lost on
    landing. A move with ``gain <= 0`` makes no progress, even if it places atoms.
    """
    carried, dst_occ, resident, on_grid = _masks(grid, mv)
    r0, c0, M, N, dr, dc = mv.r0, mv.c0, mv.M, mv.N, mv.dr, mv.dc
    blk = np.asarray(mask, dtype=bool)
    land = carried & on_grid & ~resident
    blk_src = blk[r0:r0 + M, c0:c0 + N]
    blk_dst, _ = _clipped_window(blk, r0 + dr, c0 + dc, M, N)
    refill = _shift_window(land, dr, dc)      # source cells that another tweezer refills
    filled = int(np.count_nonzero(land & ~dst_occ & blk_dst))
    vacated = int(np.count_nonzero(carried & ~refill & blk_src))
    swept = int(np.count_nonzero(resident & blk_dst))
    return filled - vacated - swept


def trim_to_carried(grid: Grid, mv: RectMove) -> RectMove:
    """Shrink the aperture to the smallest rectangle holding the atoms it carries.

    Empty border rows and columns deliver nothing, and each of their tweezers can
    evict an atom on landing, so trimming them is never worse. Interior holes stay:
    the aperture must remain a rectangle.
    """
    sub = grid.occ[mv.r0:mv.r0 + mv.M, mv.c0:mv.c0 + mv.N]
    if not sub.any():
        return mv
    rows = np.flatnonzero(sub.any(axis=1))
    cols = np.flatnonzero(sub.any(axis=0))
    i0, i1, j0, j1 = int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])
    if i0 == 0 and j0 == 0 and i1 == mv.M - 1 and j1 == mv.N - 1:
        return mv
    return RectMove(mv.r0 + i0, mv.c0 + j0, i1 - i0 + 1, j1 - j0 + 1, mv.dr, mv.dc)


def track_identity(grid: Grid, moves) -> np.ndarray:
    """Follow individual atoms through a plan.

    Atoms are numbered in ``np.argwhere(grid.occ)`` order. Returns an array of the
    grid's shape holding, at each site, the number of the atom that ends there
    (-1 for empty). Losses follow the same rules as :func:`apply_move`.
    """
    work = grid.copy()
    ident = -np.ones(work.occ.shape, dtype=int)
    for k, (r, c) in enumerate(np.argwhere(work.occ)):
        ident[r, c] = k
    for mv in moves:
        carried, _, resident, on_grid = _masks(work, mv)
        r0, c0, M, N, dr, dc = mv.r0, mv.c0, mv.M, mv.N, mv.dr, mv.dc
        land = carried & on_grid & ~resident
        lifted = ident[r0:r0 + M, c0:c0 + N].copy()
        ident[r0:r0 + M, c0:c0 + N] = -1
        ii, jj = np.nonzero(resident)
        ident[r0 + ii + dr, c0 + jj + dc] = -1
        ii, jj = np.nonzero(land)
        ident[r0 + ii + dr, c0 + jj + dc] = lifted[ii, jj]
        apply_move(work, mv)
    return ident

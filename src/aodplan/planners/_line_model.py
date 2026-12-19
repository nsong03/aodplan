"""The idealized line-move model the line planners plan in.

Line planners think in :class:`~aodplan.core.moves.LineMove` objects and keep
their own working copy of the grid. These two functions are the rules they
assume while planning: a move is fine as long as every source holds an atom and
no atom lands on a site that stays occupied. The simulator never uses this
model; it scores the legalized rectangles instead.
"""

from __future__ import annotations

from ..core.grid import Grid
from ..core.moves import Axis, LineMove

__all__ = ["apply_line_move", "line_move_is_legal"]


def apply_line_move(grid: Grid, move: LineMove) -> None:
    """Apply ``move`` in place. Assumes it is legal (see :func:`line_move_is_legal`)."""
    for (fr, fc), (tr, tc) in move.endpoints():
        if not grid.occ[fr, fc]:
            raise ValueError(f"{move}: source ({fr},{fc}) is empty")
        grid.occ[fr, fc] = False
        grid.occ[tr, tc] = True


def line_move_is_legal(grid: Grid, move: LineMove,
                       check_transit: bool = False) -> tuple[bool, str]:
    """Check ``move`` against ``grid``. Returns ``(ok, reason)``.

    Always checked: destinations on the array, sources occupied, no destination
    held by an atom that is not moving, no two atoms landing on one site.
    With ``check_transit=True`` a moving atom may also not pass over an occupied
    site (strict on-lattice transit instead of fly-through).
    """
    n_rows, n_cols = grid.n_rows, grid.n_cols
    src_cells = {ep[0] for ep in move.endpoints()}
    dst_cells: set[tuple[int, int]] = set()

    for (fr, fc), (tr, tc) in move.endpoints():
        if not (0 <= tr < n_rows and 0 <= tc < n_cols):
            return False, f"dest ({tr},{tc}) out of bounds"
        if not grid.occ[fr, fc]:
            return False, f"source ({fr},{fc}) empty"

        if check_transit:
            step = 1 if move.offset > 0 else -1
            if move.axis is Axis.COL:
                path = [(fr, c) for c in range(fc + step, tc + step, step)]
            else:
                path = [(r, fc) for r in range(fr + step, tr + step, step)]
            for cell in path:
                if cell not in src_cells and grid.occ[cell]:
                    return False, f"transit blocked at {cell}"

        if (tr, tc) in dst_cells:
            return False, f"two atoms land on ({tr},{tc})"
        if grid.occ[tr, tc] and (tr, tc) not in src_cells:
            return False, f"dest ({tr},{tc}) occupied by non-participant"
        dst_cells.add((tr, tc))

    return True, "ok"

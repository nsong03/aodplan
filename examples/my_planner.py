"""A planner of your own, in a file of its own: a starting point.

Try it without touching the package:

    python -c "import aodplan as ap; ap.check_planner('examples/my_planner.py:nearest_first')"
    python scripts/evaluate.py --referee fast --task zone --size 20 60 --rows 8 --load 0.55 \
        --planners net_fly examples/my_planner.py:nearest_first --shots 10
    python scripts/evaluate.py --task zone --size 12 24 --rows 5 --load 0.55 \
        --planners net_fly examples/my_planner.py:nearest_first --shots 100 --workers 2
    python scripts/distill.py --teacher examples/my_planner.py:nearest_first --out runs/mine

See docs/adding-a-planner.md for the whole path.
"""

import numpy as np

from aodplan import RectMove, apply_move


def nearest_first(grid, target, max_moves=100_000):
    """Fill the holes in order, each with the nearest atom outside the target.

    A planner is a function (grid, target, **params) -> list of moves. It must not
    change `grid` (work on a copy) and it must fill the target. Parameters become
    spec arguments: "examples/my_planner.py:nearest_first(max_moves=50)".
    """
    work, mask, moves = grid.copy(), target.mask, []
    while (mask & ~work.occ).any() and len(moves) < max_moves:
        hr, hc = np.argwhere(mask & ~work.occ)[0]
        donors = np.argwhere(work.occ & ~mask)
        r, c = donors[np.abs(donors - [hr, hc]).sum(axis=1).argmin()]
        move = RectMove(int(r), int(c), 1, 1, int(hr - r), int(hc - c))
        apply_move(work, move)           # keep your own copy of the array up to date
        moves.append(move)
    return moves

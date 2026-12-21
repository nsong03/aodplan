"""An operational planner in a file of its own, to start from (Tutorial 19).

    from aodplan import ops
    ops.Machine().run("examples/my_ops.py:nearest_then_gravity", rounds=300)

    python scripts/operate.py --planners staged examples/my_ops.py:nearest_then_gravity
"""
import numpy as np

from aodplan.ops import Budget, GridMove


def nearest_then_gravity(view, max_tones=16):
    """Each hole from the nearest spare; then atoms down through the reservoir."""
    budget, spare, moves = Budget(view), view.spares(), []
    L, T = view.layout, view.durations
    for b, (lo, hi) in enumerate(L.bands):
        # 1. holes in this band, data first, each from the nearest spare
        sr, sc = np.nonzero(spare[:, lo:hi])
        sc = sc + lo
        for r, c in view.holes:
            if not lo <= c < hi or len(sr) == 0:
                continue
            k = int(np.argmin(T[np.abs(sr - r), np.abs(sc - c)]))
            mv = GridMove.single(sr[k], sc[k], r - sr[k], c - sc[k])
            if budget.take(mv, b):
                moves.append(mv)
                spare[sr[k], sc[k]] = False
                sr, sc = np.delete(sr, k), np.delete(sc, k)
        # 2. gravity: for each reservoir row from the bottom, pull atoms down
        #    from the row above, one tone-grid move per pair of rows
        top, bottom = L.zones["reservoir"]
        for r in range(bottom - 1, top - 1, -1):
            above = r - 1
            cols = [c for c in range(lo, hi)
                    if spare[above, c] and not view.occ[r, c]][:max_tones]
            if not cols:
                continue
            mv = GridMove((above,), tuple(cols), 1, 0)
            if not budget.take(mv, b):
                break
            moves.append(mv)
            for c in cols:
                spare[above, c] = False
    return moves

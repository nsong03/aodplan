"""Turn the network's output into a valid atom-to-site matching.

The network gives, for each atom outside the target, a predicted landing site and a
probability that the atom is used. Decoding is deliberately simple and fast:

1. keep the n most confident atoms, where n is the number of empty target sites;
2. go through them from most to least confident; each takes a free target site
   near its predicted landing, preferring a site straight along its row or column
   (a bent move pays `bend_penalty` extra sites).

The preference matters because the network's small sideways errors would otherwise
turn straight moves into L-shaped ones, which the router cannot batch as well.
The result always fills every empty target site, so no fallback solver is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..core.grid import Grid
from ..core.target import Target

__all__ = ["DecodeStats", "decode"]


@dataclass
class DecodeStats:
    """How far the decoded matching had to stray from the raw prediction."""

    n_pairs: int
    exact: int            # pairs whose site is exactly the rounded prediction
    mean_snap: float      # mean distance (sites) from prediction to assigned site
    max_snap: float


def decode(grid: Grid, target: Target, out: np.ndarray, bend_penalty: float = 2.0,
           candidates: int = 12):
    """Return (pairs, stats). `out` is the (3, H, W) network output.

    bend_penalty : extra distance (sites) charged for a site that is neither in the
                   atom's row nor in its column. 0 means simply the nearest site.
    candidates   : how many nearby free sites to consider per atom.
    """
    donors = np.argwhere(grid.occ & ~target.mask)
    holes = np.argwhere(target.mask & ~grid.occ)
    n = len(holes)
    if n == 0 or len(donors) == 0:
        return [], DecodeStats(0, 0, 0.0, 0.0)
    if len(donors) < n:
        raise ValueError("not enough atoms to fill the target")

    logit = out[2][donors[:, 0], donors[:, 1]]
    landing = donors + np.stack([out[0][donors[:, 0], donors[:, 1]],
                                 out[1][donors[:, 0], donors[:, 1]]], axis=1)
    chosen = np.argsort(-logit, kind="stable")[:n]

    tree = cKDTree(holes)
    free = np.ones(n, dtype=bool)
    pairs, snaps, exact = [], [], 0
    for i in chosen:
        k = candidates
        while True:
            dist, idx = tree.query(landing[i], k=min(k, n))
            idx = np.atleast_1d(idx)
            dist = np.atleast_1d(dist)
            ok = free[idx]
            if ok.any():
                cand, dd = idx[ok], dist[ok]
                bent = np.minimum(np.abs(holes[cand, 0] - donors[i, 0]),
                                  np.abs(holes[cand, 1] - donors[i, 1])) > 0
                best = int(np.argmin(dd + bend_penalty * bent))
                j = cand[best]
                snaps.append(float(dd[best]))
                break
            if k >= n:
                raise RuntimeError("no free site left")  # cannot happen
            k *= 4
        free[j] = False
        site = tuple(int(v) for v in holes[j])
        exact += site == tuple(int(v) for v in np.round(landing[i]))
        pairs.append(((int(donors[i, 0]), int(donors[i, 1])), site))
    snaps = np.asarray(snaps)
    return pairs, DecodeStats(len(pairs), int(exact), float(snaps.mean()), float(snaps.max()))

"""Shared pieces of the literature planners in :mod:`.single_tweezer` and
:mod:`.multi_tweezer`.

Coordinates are ``(row, col)``. Every planner keeps its own copy of the occupancy
and updates it with :func:`apply_single` or :func:`apply_parallel` as it plans, so
later decisions see the array the earlier moves left behind.
"""

from __future__ import annotations

import numpy as np

from ..core.moves import ParallelMove, RectMove

Cell = tuple[int, int]


# -- moves --------------------------------------------------------------------

def single(src: Cell, dst: Cell) -> RectMove:
    """One atom from `src` to `dst`: a 1x1 tweezer on an L-path."""
    return RectMove(src[0], src[1], 1, 1, dst[0] - src[0], dst[1] - src[1])


def apply_single(occ: np.ndarray, src: Cell, dst: Cell) -> None:
    if src == dst:
        return
    assert occ[src] and not occ[dst], (src, dst)
    occ[src] = False
    occ[dst] = True


def apply_parallel(occ: np.ndarray, pairs) -> None:
    """All atoms of `pairs` leave, then all land."""
    pairs = [(a, b) for a, b in pairs if a != b]
    for a, _ in pairs:
        assert occ[a], a
        occ[a] = False
    for _, b in pairs:
        assert not occ[b], b
        occ[b] = True


def parallel(pairs) -> ParallelMove:
    return ParallelMove(tuple((tuple(a), tuple(b)) for a, b in pairs))


def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# -- paths --------------------------------------------------------------------

def l_path(src: Cell, dst: Cell, col_first: bool = True) -> list[Cell]:
    """Lattice sites from `src` to `dst` (both included) along an L.

    ``col_first`` goes along the row first (the column index changes first), as a
    :class:`RectMove` does.
    """
    (r, c), (r2, c2) = src, dst
    out = [(r, c)]
    legs = [(0, c2 - c), (r2 - r, 0)] if col_first else [(r2 - r, 0), (0, c2 - c)]
    for dr, dc in legs:
        n = abs(dr) + abs(dc)
        sr, sc = (np.sign(dr), np.sign(dc))
        for _ in range(n):
            r, c = r + int(sr), c + int(sc)
            out.append((r, c))
    return out


def obstacles(occ: np.ndarray, path: list[Cell]) -> list[Cell]:
    """Occupied sites strictly inside `path`."""
    return [p for p in path[1:-1] if occ[p]]


def domino(occ: np.ndarray, path: list[Cell]) -> list[tuple[Cell, Cell]]:
    """Barredo et al.'s rule for a blocked path: the obstacle nearest the target
    moves into the target, each earlier obstacle into the next one's site, and the
    source atom into the first obstacle's site. Every leg is obstacle-free.

    Returns the legs in execution order (it does not change `occ`).
    """
    obs = obstacles(occ, path)
    chain = [path[0]] + obs + [path[-1]]
    return [(chain[i - 1], chain[i]) for i in range(len(chain) - 1, 0, -1)]


def bfs_free_path(occ: np.ndarray, src: Cell, dst: Cell) -> list[Cell] | None:
    """Shortest 4-connected path from `src` to `dst` through empty sites (A*-like
    routing around obstacles); None if there is none."""
    H, W = occ.shape
    prev = {src: None}
    frontier = [src]
    while frontier:
        nxt = []
        for r, c in frontier:
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in prev:
                    continue
                if (nr, nc) != dst and occ[nr, nc]:
                    continue
                prev[(nr, nc)] = (r, c)
                if (nr, nc) == dst:
                    path = [dst]
                    while path[-1] != src:
                        path.append(prev[path[-1]])
                    return path[::-1]
                nxt.append((nr, nc))
        frontier = nxt
    return None


# -- 1D assignment ------------------------------------------------------------

def exact_1d(sources: list[int], targets: list[int]) -> list[tuple[int, int]]:
    """Distance-minimizing matching of every target to a distinct source on a line.

    Needs ``len(sources) >= len(targets)``. The optimum is order-preserving, so a
    dynamic program over the sorted lists finds it in O(n m) (the 'exact 1D
    algorithm' of Cimring et al. 2023, here solved by DP instead of their linear
    two-pass method; the matching it returns has the same total distance).
    Returns ``[(source, target), ...]``.
    """
    S = sorted(sources)
    T = sorted(targets)
    n, m = len(S), len(T)
    if m == 0:
        return []
    if n < m:
        raise ValueError("fewer sources than targets")
    INF = 1 << 60
    # dp[i][j]: best cost matching the first j targets within the first i sources
    dp = np.full((n + 1, m + 1), INF, dtype=np.int64)
    dp[:, 0] = 0
    for i in range(1, n + 1):
        lo = max(1, m - (n - i))
        hi = min(i, m)
        for j in range(lo, hi + 1):
            take = dp[i - 1, j - 1] + abs(S[i - 1] - T[j - 1])
            skip = dp[i - 1, j]
            dp[i, j] = take if take < skip else skip
    out = []
    i, j = n, m
    while j > 0:
        if dp[i, j] == dp[i - 1, j] and i - 1 >= j:
            i -= 1
        else:
            out.append((S[i - 1], T[j - 1]))
            i -= 1
            j -= 1
    return out[::-1]


def line_moves(pairs_1d: list[tuple[int, int]], fixed: int, axis: str,
               split_directions: bool = True) -> list[list[tuple[Cell, Cell]]]:
    """Turn a 1D matching on one column (``axis="col"``, `fixed` is the column) or
    one row (``axis="row"``) into groups of 2D pairs, one group per direction.
    """
    def cell(x):
        return (x, fixed) if axis == "col" else (fixed, x)

    up = [(cell(s), cell(t)) for s, t in pairs_1d if t < s]
    down = [(cell(s), cell(t)) for s, t in pairs_1d if t > s]
    if not split_directions:
        return [g for g in [up + down] if g]
    return [g for g in (up, down) if g]


# -- assignment ---------------------------------------------------------------

def lsap(cost: np.ndarray) -> list[tuple[int, int]]:
    """Rows matched to columns, minimizing the total cost (rows <= columns)."""
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(cost)
    return list(zip(r.tolist(), c.tolist(), strict=True))


def target_layers(mask: np.ndarray) -> np.ndarray:
    """Layer index of every target site: 0 on the target's border (next to a
    non-target site or the edge), 1 inside that, and so on (-1 off the target)."""
    H, W = mask.shape
    layer = np.full((H, W), -1, dtype=int)
    rest = mask.copy()
    k = 0
    while rest.any():
        pad = np.pad(rest, 1, constant_values=False)
        inner = (pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:])
        border = rest & ~inner
        layer[border] = k
        rest = rest & inner
        k += 1
    return layer


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    """``(r0, r1, c0, c1)`` inclusive bounds of the target."""
    rs, cs = np.nonzero(mask)
    return int(rs.min()), int(rs.max()), int(cs.min()), int(cs.max())


def cells(mask: np.ndarray) -> list[Cell]:
    return [tuple(map(int, x)) for x in np.argwhere(mask)]

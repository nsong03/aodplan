"""Published single-tweezer rearrangement algorithms.

Each moves one atom at a time with one mobile tweezer. In the papers the tweezer
travels along lattice links and must not pass over an occupied trap ("type-2"
moves, Barredo et al. 2016), so a blocked path is split into several moves
(:func:`._lit.domino`). These planners keep that rule when they plan, so their
move counts are the papers' own; the referee here then scores the moves with its
own transit model (the tweezer passes between sites, so blocking does not matter
there).

=========================  =========================================================
name                       source
=========================  =========================================================
``barredo2016``            shortest-moves-first, obstacles split (Barredo 2016)
``ohl_de_mello2019``       shortest-move heuristic, growing search distance (2019)
``schymik2020_compression``  centre-out compression for compact targets (2020)
``schymik2020_lsap1``      LSAP on distance, split, merged (Schymik 2020)
``schymik2020_lsap2``      LSAP on distance squared, reordered (Schymik 2020)
``sheng2021_asa``          centre-out layers, routed around obstacles (Sheng 2021)
``sheng2021_hca``          heuristic cluster algorithm (Sheng 2021)
``elsabeh2023_aro``        assignment, rerouting, ordering (El Sabeh 2023)
=========================  =========================================================

Full citations are in ``docs/planners.md``.
"""

from __future__ import annotations

import numpy as np

from ..core.grid import Grid
from ..core.moves import RectMove
from ..core.target import Target
from ._lit import (
    apply_single,
    cells,
    domino,
    l_path,
    lsap,
    manhattan,
    obstacles,
    single,
    target_layers,
)

__all__ = ["barredo2016", "ohl_de_mello2019", "schymik2020_compression",
           "schymik2020_lsap1", "schymik2020_lsap2", "sheng2021_asa", "sheng2021_hca",
           "elsabeh2023_aro"]


def _run_legs(occ, legs, out):
    for a, b in legs:
        if a == b:
            continue
        apply_single(occ, a, b)
        out.append(single(a, b))


def _out_of_place(occ, mask):
    return cells(occ & ~mask), cells(mask & ~occ)


# -- Barredo et al. 2016 --------------------------------------------------------

def barredo2016(grid: Grid, target: Target) -> list[RectMove]:
    """Shortest-moves-first (Barredo et al., Science 354, 1021 (2016)).

    Every out-of-place atom is paired with an empty target site, shortest pairs
    first, one pair per atom and per site. Moves run in that order; a move whose
    lattice path crosses filled traps is split into obstacle-free moves
    (obstacle into the target, source into the obstacle's place).
    """
    occ = grid.occ.copy()
    mask = target.mask
    src, dst = _out_of_place(occ, mask)
    if not src or not dst:
        return []
    S = np.array(src)
    E = np.array(dst)
    D = np.abs(S[:, None, 0] - E[None, :, 0]) + np.abs(S[:, None, 1] - E[None, :, 1])
    order = np.argsort(D, axis=None, kind="stable")
    used_s = np.zeros(len(S), bool)
    used_e = np.zeros(len(E), bool)
    pairs = []
    for k in order:
        i, j = divmod(int(k), len(E))
        if used_s[i] or used_e[j]:
            continue
        used_s[i] = used_e[j] = True
        pairs.append((src[i], dst[j]))
        if len(pairs) == len(E):
            break
    out: list[RectMove] = []
    for s, t in pairs:
        if not occ[s] or occ[t]:
            continue
        _run_legs(occ, domino(occ, l_path(s, t)), out)
    return out


# -- Ohl de Mello et al. 2019 ---------------------------------------------------

def ohl_de_mello2019(grid: Grid, target: Target) -> list[RectMove]:
    """Shortest-move heuristic with a growing search distance (Ohl de Mello et
    al., PRL 122, 203601 (2019); as described by Sheng et al. 2021 for HPFA).

    The search distance starts at one site. Each empty target site takes a
    reservoir atom within that distance, choosing the one whose path (either L)
    crosses the fewest atoms; blocked paths are split as in Barredo et al. The
    distance grows until every site is filled.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    out: list[RectMove] = []
    empty = cells(mask & ~occ)
    d = 1
    while empty and d <= H + W:
        left = []
        for t in empty:
            if occ[t]:
                continue
            res = cells(occ & ~mask)
            best = None
            for a in res:
                dist = manhattan(a, t)
                if dist > d:
                    continue
                for col_first in (True, False):
                    path = l_path(a, t, col_first)
                    key = (len(obstacles(occ, path)), dist, a, not col_first)
                    if best is None or key < best[0]:
                        best = (key, path)
            if best is None:
                left.append(t)
                continue
            _run_legs(occ, domino(occ, best[1]), out)
        empty = left
        d += 1
    return out


# -- Schymik et al. 2020 --------------------------------------------------------

def _centre_out(mask):
    """Target sites from the centre outwards: deepest layer first, then by
    distance from the centroid."""
    layer = target_layers(mask)
    rs, cs = np.nonzero(mask)
    rc, cc = rs.mean(), cs.mean()
    sites = cells(mask)
    return sorted(sites, key=lambda p: (-layer[p], abs(p[0] - rc) + abs(p[1] - cc), p))


def schymik2020_compression(grid: Grid, target: Target) -> list[RectMove]:
    """Compression for compact targets (Schymik et al., PRA 102, 063107 (2020)).

    Target sites are filled in a fixed order, from the centre outwards layer by
    layer. Each takes the closest atom not yet in the assembled region (which can
    be an atom on a target site not yet processed). Every atom moves at most once,
    so there are at most N moves.
    """
    occ = grid.occ.copy()
    assembled = np.zeros_like(occ)
    out: list[RectMove] = []
    for t in _centre_out(target.mask):
        if occ[t]:
            assembled[t] = True
            continue
        free = np.argwhere(occ & ~assembled)
        if len(free) == 0:
            break
        d = np.abs(free[:, 0] - t[0]) + np.abs(free[:, 1] - t[1])
        a = tuple(map(int, free[int(np.argmin(d))]))
        apply_single(occ, a, t)
        out.append(single(a, t))
        assembled[t] = True
    return out


def _replay_ok(occ0, legs):
    """True if `legs` run one by one with each source occupied, each target
    empty and no filled trap on any path (the papers' type-2 rule)."""
    occ = occ0.copy()
    for a, b in legs:
        if not occ[a] or occ[b] or obstacles(occ, l_path(a, b)):
            return False
        occ[a] = False
        occ[b] = True
    return True


def schymik2020_lsap1(grid: Grid, target: Target) -> list[RectMove]:
    """LSAP1 (Schymik et al. 2020): assignment that minimizes the total distance
    between out-of-place atoms and empty target sites, moves sorted shortest
    first, blocked moves split, then pairs of moves that pick the same atom up
    twice merged back into one when that adds no collision."""
    occ = grid.occ.copy()
    mask = target.mask
    src, dst = _out_of_place(occ, mask)
    if not src or not dst:
        return []
    S, E = np.array(src), np.array(dst)
    C = np.abs(E[:, None, 0] - S[None, :, 0]) + np.abs(E[:, None, 1] - S[None, :, 1])
    pairs = [(src[j], dst[i]) for i, j in lsap(C)]
    pairs.sort(key=lambda p: (manhattan(*p), p))
    legs = []
    work = occ.copy()
    for s, t in pairs:
        if not work[s] or work[t]:
            continue
        for a, b in domino(work, l_path(s, t)):
            apply_single(work, a, b)
            legs.append((a, b))
    # merge: leg i ends where a later leg j starts (the same atom picked up again)
    i = 0
    while i < len(legs):
        merged = True
        while merged:
            merged = False
            a, b = legs[i]
            for j in range(i + 1, len(legs)):
                if legs[j][0] == b:
                    trial = legs[:i] + [(a, legs[j][1])] + legs[i + 1:j] + legs[j + 1:]
                    if _replay_ok(occ, trial):
                        legs = trial
                        merged = True
                    break
                if b in legs[j]:
                    break
        i += 1
    out: list[RectMove] = []
    _run_legs(occ, legs, out)
    return out


def schymik2020_lsap2(grid: Grid, target: Target, max_passes: int = 50) -> list[RectMove]:
    """LSAP2 (Schymik et al. 2020): assignment of all atoms to all target sites
    that minimizes the sum of squared distances (favouring short moves), then
    reordering: a move is postponed to the end of the list while its target is
    filled, a trap on its path is filled, or its target lies on the path of a
    later move. A deadlock (never seen by the authors) is broken by splitting the
    first move."""
    occ = grid.occ.copy()
    mask = target.mask
    A = cells(occ)
    T = cells(mask)
    if len(A) < len(T):
        return []
    Aa, Ta = np.array(A), np.array(T)
    C = (np.abs(Ta[:, None, 0] - Aa[None, :, 0]) + np.abs(Ta[:, None, 1] - Aa[None, :, 1])) ** 2
    todo = [(A[j], T[i]) for i, j in lsap(C) if A[j] != T[i]]
    out: list[RectMove] = []
    for _ in range(max_passes):
        if not todo:
            break
        nxt = []
        progressed = False
        for k, (s, t) in enumerate(todo):
            path = l_path(s, t)
            later = {p for s2, t2 in todo[k + 1:] for p in l_path(s2, t2)[1:-1]}
            if occ[t] or obstacles(occ, path) or t in later or not occ[s]:
                nxt.append((s, t))
                continue
            apply_single(occ, s, t)
            out.append(single(s, t))
            progressed = True
        todo = nxt
        if not progressed and todo:
            s, t = todo.pop(0)
            if occ[s] and not occ[t]:
                _run_legs(occ, domino(occ, l_path(s, t)), out)
    for s, t in todo:                       # anything left: split and run
        if occ[s] and not occ[t]:
            _run_legs(occ, domino(occ, l_path(s, t)), out)
    _fill_holes(occ, mask, out)             # sources displaced by a split: nearest atom
    return out


def _fill_holes(occ, mask, out):
    """Fill any target site still empty from the nearest atom outside the target,
    splitting a blocked path."""
    for t in cells(mask & ~occ):
        res = np.argwhere(occ & ~mask)
        if len(res) == 0:
            return
        d = np.abs(res[:, 0] - t[0]) + np.abs(res[:, 1] - t[1])
        a = tuple(map(int, res[int(np.argmin(d))]))
        _run_legs(occ, domino(occ, l_path(a, t)), out)


# -- Sheng et al. 2021 ----------------------------------------------------------

def _fill_from_reservoir(occ, mask, t, out):
    """Fill site `t` with the reservoir atom nearest along an obstacle-free path
    (routed around atoms); if every reservoir atom is cut off, take the nearest by
    distance and split its blocked path."""
    H, W = occ.shape
    seen = {t}
    frontier = [t]
    while frontier:
        nxt = []
        for r, c in frontier:
            for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in seen:
                    continue
                seen.add((nr, nc))
                if occ[nr, nc]:
                    if not mask[nr, nc]:
                        apply_single(occ, (nr, nc), t)
                        out.append(single((nr, nc), t))
                        return True
                    continue
                nxt.append((nr, nc))
        frontier = nxt
    res = np.argwhere(occ & ~mask)
    if len(res) == 0:
        return False
    d = np.abs(res[:, 0] - t[0]) + np.abs(res[:, 1] - t[1])
    a = tuple(map(int, res[int(np.argmin(d))]))
    _run_legs(occ, domino(occ, l_path(a, t)), out)
    return True


def sheng2021_asa(grid: Grid, target: Target) -> list[RectMove]:
    """ASA, the A*-like centre-out algorithm of Sheng et al., PRR 3, 023008 (2021).

    Target sites are sorted into layers from the reservoir inwards and filled in
    reverse order, centre first. Each empty site takes the nearest reservoir atom
    and routes it around obstacles along a shortest free path."""
    occ = grid.occ.copy()
    mask = target.mask
    layer = target_layers(mask)
    out: list[RectMove] = []
    for t in sorted(cells(mask), key=lambda p: (-layer[p], p)):
        if not occ[t]:
            if not _fill_from_reservoir(occ, mask, t, out):
                break
    return out


def _regions(empty_mask):
    """4-connected components of `empty_mask`."""
    H, W = empty_mask.shape
    lab = np.full((H, W), -1, int)
    regs = []
    for r, c in np.argwhere(empty_mask):
        if lab[r, c] >= 0:
            continue
        k = len(regs)
        stack = [(int(r), int(c))]
        lab[r, c] = k
        reg = []
        while stack:
            p = stack.pop()
            reg.append(p)
            for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if 0 <= q[0] < H and 0 <= q[1] < W and empty_mask[q] and lab[q] < 0:
                    lab[q] = k
                    stack.append(q)
        regs.append(reg)
    return regs, lab


def _free_depth(occ, mask):
    """Breadth-first distance of every empty target site from the reservoir
    (the sites outside the target), stepping through empty target sites only;
    -1 where no such path exists (a closed region)."""
    H, W = occ.shape
    depth = np.full((H, W), -1, int)
    frontier = []
    for r, c in np.argwhere(mask & ~occ):
        r, c = int(r), int(c)
        if any(0 <= q[0] < H and 0 <= q[1] < W and not mask[q]
               for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))):
            depth[r, c] = 0
            frontier.append((r, c))
    k = 0
    while frontier:
        k += 1
        nxt = []
        for r, c in frontier:
            for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= q[0] < H and 0 <= q[1] < W and mask[q] and not occ[q] and depth[q] < 0:
                    depth[q] = k
                    nxt.append(q)
        frontier = nxt
    return depth


def _open_one_closed_region(occ, mask, out):
    """Open one closed region: move the atoms that wall it off, along the
    shortest chain to an open region or the reservoir, into the region (each such
    move fills one of its holes). Returns False if there is no closed region."""
    H, W = occ.shape
    outside = ~mask
    depth = _free_depth(occ, mask)
    regs, lab = _regions(mask & ~occ)
    closed = None
    for k, reg in enumerate(regs):
        if all(depth[p] < 0 for p in reg):
            closed = (k, reg)
            break
    if closed is None:
        return False
    k, reg = closed
    prev = {p: None for p in reg}
    frontier = list(reg)
    end = None
    while frontier and end is None:
        nxt = []
        for p in frontier:
            for q in ((p[0] + 1, p[1]), (p[0] - 1, p[1]), (p[0], p[1] + 1), (p[0], p[1] - 1)):
                if not (0 <= q[0] < H and 0 <= q[1] < W) or q in prev:
                    continue
                if outside[q] or (lab[q] >= 0 and lab[q] != k):
                    end = p
                    break
                if occ[q] and mask[q]:
                    prev[q] = p
                    nxt.append(q)
            if end is not None:
                break
        frontier = nxt
    if end is None or end in reg:
        return False
    chain = []
    p = end
    while p is not None and p not in reg:
        chain.append(p)
        p = prev[p]
    for o in chain[::-1]:                    # wall atoms, nearest the region first
        holes = [h for h in reg if not occ[h]]
        if not holes:
            break
        h = min(holes, key=lambda h: (manhattan(h, o), h))
        apply_single(occ, o, h)
        out.append(single(o, h))
    return True


def sheng2021_hca(grid: Grid, target: Target) -> list[RectMove]:
    """HCA, the heuristic cluster algorithm of Sheng et al. (2021).

    Empty target sites are grouped into regions. A region is open if it touches
    the reservoir (the sites outside the target), closed otherwise. A closed
    region is opened by moving the atoms that wall it off, along the shortest
    chain to an open region or the reservoir, into the region itself (each such
    move also fills a defect). Open regions are then filled from the reservoir,
    the site farthest from it first, along obstacle-free paths.

    The paper gives the idea but not every rule. Two choices here are this
    package's: the wall chain is the one with the fewest atoms (breadth-first),
    and "farthest" is the distance through empty sites, recomputed after each
    fill, so filling a site never cuts another off.
    """
    occ = grid.occ.copy()
    mask = target.mask
    out: list[RectMove] = []
    for _ in range(int(mask.sum())):        # 1. open every closed region
        if not _open_one_closed_region(occ, mask, out):
            break
    for _ in range(4 * int(mask.sum()) + 4):  # 2. fill, farthest first
        if occ[mask].all():
            break
        depth = _free_depth(occ, mask)
        holes = np.argwhere((mask & ~occ) & (depth >= 0))
        if len(holes) == 0:
            if not _open_one_closed_region(occ, mask, out):
                break
            continue
        far = holes[np.argmax(depth[holes[:, 0], holes[:, 1]])]
        if not _fill_from_reservoir(occ, mask, (int(far[0]), int(far[1])), out):
            break
    _fill_holes(occ, mask, out)
    return out


# -- El Sabeh et al. 2023 -------------------------------------------------------

def _reroute(occ, s, t):
    """Among the shortest lattice paths from `s` to `t`, one that crosses the
    fewest atoms (dynamic programming over the monotone paths)."""
    (r0, c0), (r1, c1) = s, t
    sr = 1 if r1 >= r0 else -1
    sc = 1 if c1 >= c0 else -1
    nr, nc = abs(r1 - r0) + 1, abs(c1 - c0) + 1
    f = np.zeros((nr, nc), int)
    for i in range(nr):
        for j in range(nc):
            p = (r0 + sr * i, c0 + sc * j)
            here = int(occ[p]) if (i, j) not in ((0, 0), (nr - 1, nc - 1)) else 0
            if i and j:
                best = min(f[i - 1, j], f[i, j - 1])
            elif i:
                best = f[i - 1, j]
            elif j:
                best = f[i, j - 1]
            else:
                best = 0
            f[i, j] = best + here
    path = []
    i, j = nr - 1, nc - 1
    while True:
        path.append((r0 + sr * i, c0 + sc * j))
        if i == 0 and j == 0:
            break
        if i and (not j or f[i - 1, j] <= f[i, j - 1]):
            i -= 1
        else:
            j -= 1
    return path[::-1]


def elsabeh2023_aro(grid: Grid, target: Target, max_rounds: int = 4) -> list[RectMove]:
    """The assignment-rerouting-ordering algorithm (El Sabeh et al., PRA 108,
    023108 (2023)), simplified where noted.

    1. Assignment of all atoms to all target sites minimizing the total distance,
       with ties broken toward leaving atoms in place (the isolation step).
    2. Rerouting: each path becomes the shortest lattice path crossing the fewest
       atoms.
    3. Ordering: path j goes before path i when j's source lies on i's path or
       target, or i's target lies on j's path or source; paths run in a
       topological order of that graph.
    4. A move still blocked when its turn comes is split (the obstruction solver).

    Simplification: the paper's polynomial cycle-breaking procedure is replaced by
    keeping the listed order inside a cycle and splitting blocked moves.
    """
    occ = grid.occ.copy()
    mask = target.mask
    A = cells(occ)
    T = cells(mask)
    if len(A) < len(T):
        return []
    Aa, Ta = np.array(A), np.array(T)
    D = np.abs(Ta[:, None, 0] - Aa[None, :, 0]) + np.abs(Ta[:, None, 1] - Aa[None, :, 1])
    C = D * 1000 + (D > 0)                       # distance first, then fewest moved atoms
    pairs = [(A[j], T[i]) for i, j in lsap(C) if A[j] != T[i]]
    paths = [_reroute(occ, s, t) for s, t in pairs]
    n = len(paths)
    src_at = {p[0]: k for k, p in enumerate(paths)}
    on_path: dict = {}
    for k, p in enumerate(paths):
        for q in p[1:-1]:
            on_path.setdefault(q, []).append(k)
    before = [set() for _ in range(n)]          # before[i]: paths that must precede i
    for i, p in enumerate(paths):
        for q in p[1:]:
            j = src_at.get(q)
            if j is not None and j != i:
                before[i].add(j)
        for j in on_path.get(p[-1], []):
            if j != i:
                before[i].add(j)
    order, done = [], [False] * n
    remaining = list(range(n))
    while remaining:
        ready = [i for i in remaining if all(done[j] for j in before[i])]
        if not ready:
            ready = [remaining[0]]
        for i in ready:
            done[i] = True
            order.append(i)
        rs = set(ready)
        remaining = [i for i in remaining if i not in rs]
    out: list[RectMove] = []
    todo = [paths[i] for i in order]
    for _ in range(max_rounds):
        left = []
        for p in todo:
            s, t = p[0], p[-1]
            if not occ[s] or occ[t]:
                left.append(p)
                continue
            if obstacles(occ, p):
                _run_legs(occ, domino(occ, p), out)
            else:
                apply_single(occ, s, t)
                out.append(single(s, t))
        todo = left
        if not todo:
            break
    # whatever is still unfilled: nearest free atom (rare)
    for t in cells(mask & ~occ):
        free = np.argwhere(occ & ~mask)
        if len(free) == 0:
            break
        d = np.abs(free[:, 0] - t[0]) + np.abs(free[:, 1] - t[1])
        a = tuple(map(int, free[int(np.argmin(d))]))
        apply_single(occ, a, t)
        out.append(single(a, t))
    return out

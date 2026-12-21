"""Published multi-tweezer (parallel AOD) rearrangement algorithms.

These planners emit :class:`~aodplan.core.moves.ParallelMove` objects: one per AOD
operation as each paper counts it (one pick-up, all atoms moved together, one
put-down), even where the paper's tweezers move by different amounts or sit on
rows and columns that are not adjacent. The benchmark records that count as
``ideal_moves``; :func:`~aodplan.core.moves.legalize` then splits each operation
into the rigid, gap-free rectangles this package's hardware can do, and the
referee scores those.

==========================  ==========================================================
name                        source
==========================  ==========================================================
``endres2016``              1D: all loaded tweezers slide together (Endres 2016)
``ebadi2021``               pre-sort, then parallel column scans (Ebadi 2021)
``cimring2023_redrec``      redistribution-reconfiguration (Cimring 2023)
``afiouni2025_bird``        bird: many-to-one column filling (Afiouni 2025)
``zhu2024_pca``             parallel compression by layers (Zhu 2024)
``savola2025_atlas``        ATLAS planning phase (Savola and Paler 2025)
``sturm2026``               alternating 1D passes (Sturm et al. 2026)
``harle2026_parhungarian``  Hungarian, moves parallelized by rounds (Harle 2026)
``harle2026_parlbap``       the same with a bottleneck assignment (Harle 2026)
==========================  ==========================================================

Full citations are in ``docs/planners.md``.
"""

from __future__ import annotations

import numpy as np

from ..core.grid import Grid
from ..core.moves import ParallelMove, RectMove
from ..core.target import Target
from ._lit import (
    apply_parallel,
    apply_single,
    bbox,
    cells,
    domino,
    exact_1d,
    l_path,
    lsap,
    manhattan,
    parallel,
    single,
)

__all__ = ["endres2016", "ebadi2021", "cimring2023_redrec", "afiouni2025_bird",
           "zhu2024_pca", "savola2025_atlas", "sturm2026", "harle2026_parhungarian",
           "harle2026_parlbap"]

Move = ParallelMove | RectMove


def _emit(occ, pairs, out):
    pairs = [(a, b) for a, b in pairs if a != b]
    if pairs:
        apply_parallel(occ, pairs)
        out.append(parallel(pairs))


def _by_direction(pairs, axis):
    """Pairs moving toward lower and toward higher index along `axis` (0: rows)."""
    return ([p for p in pairs if p[1][axis] < p[0][axis]],
            [p for p in pairs if p[1][axis] > p[0][axis]])


def _fill_rest(occ, mask, out):
    """Any target site still empty takes the nearest atom outside the target,
    one at a time (the post-processing step several papers use)."""
    for t in sorted(cells(mask & ~occ)):
        free = np.argwhere(occ & ~mask)
        if len(free) == 0:
            return
        d = np.abs(free[:, 0] - t[0]) + np.abs(free[:, 1] - t[1])
        a = tuple(map(int, free[int(np.argmin(d))]))
        apply_single(occ, a, t)
        out.append(single(a, t))


def _solve_line(occ, idx, axis, targets, safe=True):
    """Exact 1D matching of the atoms on one column (`axis="col"`) or row to
    `targets` (positions along that line). Atoms not chosen stay put; if one of
    them sits on a target, it takes that target instead (no move), so nothing
    lands on a resting atom. Returns 2D pairs."""
    line = occ[:, idx] if axis == "col" else occ[idx, :]
    srcs = [int(x) for x in np.nonzero(line)[0]]
    if len(srcs) < len(targets):
        return None
    m = dict((t, s) for s, t in exact_1d(srcs, targets))
    if safe:
        chosen = set(m.values())
        for t in targets:
            if line[t] and t not in chosen:
                old = m[t]
                m[t] = t
                chosen.discard(old)
                chosen.add(t)
    def cell(x):
        return (x, idx) if axis == "col" else (idx, x)
    return [(cell(s), cell(t)) for t, s in m.items() if s != t]


# -- Endres et al. 2016 ---------------------------------------------------------

def endres2016(grid: Grid, target: Target) -> list[Move]:
    """Endres et al., Science 354, 1024 (2016): in a 1D array, empty tweezers are
    switched off and every loaded one slides toward the start of the target until
    they stack at the original spacing, all in one frequency sweep.

    Works row by row: each row's atoms stack from that row's first target site in
    the sweep direction (toward the side of the row the target sits on).
    """
    occ = grid.occ.copy()
    out: list[Move] = []
    W = occ.shape[1]
    for r in range(occ.shape[0]):
        ts = np.nonzero(target.mask[r])[0]
        if len(ts) == 0:
            continue
        atoms = [int(c) for c in np.nonzero(occ[r])[0]]
        left = ts[0] <= W - 1 - ts[-1]
        if left:
            dest = [int(ts[0]) + k for k in range(len(atoms))]
        else:
            atoms = atoms[::-1]
            dest = [int(ts[-1]) - k for k in range(len(atoms))]
        pairs = [((r, a), (r, d)) for a, d in zip(atoms, dest, strict=True)
                 if 0 <= d < W]
        _emit(occ, pairs, out)
    return out


# -- Ebadi et al. 2021 ----------------------------------------------------------

def ebadi2021(grid: Grid, target: Target, max_scans: int = 400) -> list[Move]:
    """The multi-tweezer protocol of Ebadi et al., Nature 595, 227 (2021)
    (Methods, "Rearrangement Algorithm"); Tian et al. call it MTA1.

    1. Pre-sorting: each column short of atoms takes, from the side with the larger
       total surplus, the nearest atoms on rows where it has an empty trap, all in
       one parallel horizontal move.
    2. Ejection is skipped, as in the paper's first of two rounds.
    3. Parallel sorting within columns: the i-th highest atoms are matched to the
       i-th highest target sites (the exact 1D matching picks which atoms when a
       column has more than it needs). A row of tweezers scans up the array
       moving one atom per column, then down, repeating until every atom is home;
       an atom moves as far as it can without passing another.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    need = mask.sum(axis=0)
    out: list[Move] = []
    for _ in range(4 * W):
        count = occ.sum(axis=0)
        deficient = [j for j in range(W) if count[j] < need[j]]
        if not deficient:
            break
        progressed = False
        for j in deficient:
            count = occ.sum(axis=0)
            deficit = int(need[j] - count[j])
            if deficit <= 0:
                continue
            surplus = np.maximum(count - need, 0)
            sl, sr = int(surplus[:j].sum()), int(surplus[j + 1:].sum())
            if sl == 0 and sr == 0:
                continue
            step = -1 if sl >= sr else 1
            cand = []
            for r in range(H):
                if occ[r, j]:
                    continue
                c = j + step
                while 0 <= c < W and not occ[r, c]:
                    c += step
                if 0 <= c < W:
                    cand.append((abs(c - j), r, c))
            cand.sort()
            take = cand[:min(deficit, max(sl, sr))]
            pairs = [((r, c), (r, j)) for _, r, c in take]
            if pairs:
                _emit(occ, pairs, out)
                progressed = True
        if not progressed:
            break
    # column sorting by scans
    goal = {}
    for c in range(W):
        trows = [int(r) for r in np.nonzero(mask[:, c])[0]]
        if not trows:
            continue
        srcs = [int(r) for r in np.nonzero(occ[:, c])[0]]
        if len(srcs) < len(trows):
            continue
        for s, t in exact_1d(srcs, trows):
            goal[(s, c)] = t
    pos = dict(goal)                              # current (row, col) -> goal row
    for _ in range(max_scans):
        moved = False
        for up in (True, False):
            pairs = []
            for c in range(W):
                mine = sorted((r for (r, cc) in pos if cc == c), reverse=not up)
                for r in mine:
                    g = pos[(r, c)]
                    if (g < r) if up else (g > r):
                        step = -1 if up else 1
                        y = r + step
                        while y != g + step and not occ[y, c]:
                            y += step
                        y -= step
                        if y != r:
                            pairs.append(((r, c), (y, c)))
                        break
            if pairs:
                _emit(occ, pairs, out)
                for a, b in pairs:
                    pos[b] = pos.pop(a)
                moved = True
        if not moved:
            break
    _fill_rest(occ, mask, out)
    return out


# -- Cimring et al. 2023 (red-rec) ----------------------------------------------

def cimring2023_redrec(grid: Grid, target: Target) -> list[Move]:
    """The redistribution-reconfiguration algorithm (Cimring et al., PRA 108,
    023107 (2023); Alg. 1 and Sec. IV).

    Columns with exactly the atoms they need are solved first with the exact 1D
    algorithm (one parallel move per column). Then, while a column is short,
    the closest donor-receiver pair (adjacent pairs that settle the receiver
    first, then adjacent pairs, then distant pairs that can exchange the most) is
    solved by a redistribution sequence: the donor's target atoms are reconfigured
    and its surplus atoms, farthest from the target first, moved to the nearest
    distribution rows (rows with nothing between the two columns) in one parallel
    move; the surplus atoms then shift across to the receiver in one parallel
    move, and the receiver is solved once it has enough. Remaining columns are
    solved at the end.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    trows = [[int(r) for r in np.nonzero(mask[:, c])[0]] for c in range(W)]
    need = np.array([len(t) for t in trows])
    out: list[Move] = []
    solved = [False] * W

    def imb(c):
        return int(occ[:, c].sum()) - int(need[c])

    def solve(c):
        pairs = _solve_line(occ, c, "col", trows[c])
        if pairs is not None:
            _emit(occ, pairs, out)
            solved[c] = True

    for c in range(W):
        if need[c] and imb(c) == 0:
            solve(c)
    for _ in range(4 * W * H):
        receivers = [c for c in range(W) if imb(c) < 0]
        if not receivers:
            break
        best = None
        for r in receivers:
            for d in range(W):
                if imb(d) <= 0 or d == r:
                    continue
                lo, hi = min(d, r), max(d, r)
                rows = [y for y in range(H) if y not in trows[d] and not occ[y, r]
                        and not occ[y, lo + 1:hi].any()]
                k = min(imb(d), -imb(r), len(rows))
                if k == 0:
                    continue
                adj = hi - lo == 1
                key = (0 if adj and imb(d) + imb(r) >= 0 else 1 if adj else 2,
                       -k if not adj else 0, hi - lo, d, r)
                if best is None or key < best[0]:
                    best = (key, d, r, rows, k)
        if best is None:
            break
        _, d, r, rows, k = best
        if solved[d]:
            keep = []
        else:
            keep = _solve_line(occ, d, "col", trows[d]) or []
        leaving = {a[0] for a, _ in keep}
        tset = set(trows[d])
        storage = [int(y) for y in np.nonzero(occ[:, d])[0]
                   if int(y) not in tset and int(y) not in leaving]
        mid = (min(trows[d]) + max(trows[d])) / 2 if trows[d] else H / 2
        storage.sort(key=lambda y: (-abs(y - mid), y))     # farthest from the target first
        free_rows = list(rows)
        redis = []
        for y in storage:                       # atoms already on a free row go as they are
            if len(redis) < k and y in free_rows:
                redis.append((y, y))
                free_rows.remove(y)
        for y in storage:
            if len(redis) == k:
                break
            if any(y == a for a, _ in redis):
                continue
            ok = [z for z in free_rows if not occ[z, d] or z in leaving]
            if not ok:
                break
            row = min(ok, key=lambda z: (abs(z - y), z))
            free_rows.remove(row)
            redis.append((y, row))
        pairs = list(keep) + [((y, d), (row, d)) for y, row in redis if y != row]
        _emit(occ, pairs, out)
        solved[d] = True
        _emit(occ, [((row, d), (row, r)) for _, row in redis], out)
        if imb(r) >= 0:
            solve(r)
    for c in range(W):
        if need[c] and not solved[c] and imb(c) >= 0:
            solve(c)
    _fill_rest(occ, mask, out)
    return out


# -- Afiouni et al. 2025 (bird) -------------------------------------------------

def afiouni2025_bird(grid: Grid, target: Target, batch: bool = True) -> list[Move]:
    """The bird algorithm (Afiouni et al., PRA 112, 023109 (2025), Alg. 2).

    Columns with zero or positive surplus are solved with the exact 1D algorithm.
    Then the leftmost short column is solved many-to-one: every atom in the
    reservoir region (above or below the target rows) of any other column is
    mapped onto this column at the position that has the same Manhattan distance
    to its target region, and the generalized exact 1D matching picks the best
    atoms; among equivalent atoms the nearest column's is used. Repeat left to
    right. With ``batch=True`` (the paper's batching routine restricted to one
    column and one direction), each column's own moves go out as one parallel
    move per direction; atoms brought in from other columns move one at a time
    (an L-path: across in the reservoir row, then along the column).

    Needs a target that is one centred block (the paper's center-compact case).
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    r0, r1, c0, c1 = bbox(mask)
    trows = [[int(r) for r in np.nonzero(mask[:, c])[0]] for c in range(W)]
    need = np.array([len(t) for t in trows])
    out: list[Move] = []
    solved = [False] * W

    def emit_col(pairs):
        if not pairs:
            return
        if batch:
            for grp in _by_direction(pairs, 0):
                _emit(occ, grp, out)
        else:
            for a, b in pairs:
                apply_single(occ, a, b)
                out.append(single(a, b))

    for c in range(W):
        if need[c] and occ[:, c].sum() >= need[c]:
            emit_col(_solve_line(occ, c, "col", trows[c]))
            solved[c] = True
    for _ in range(W):
        short = [c for c in range(W) if need[c] and not solved[c]]
        if not short:
            break
        C = short[0]
        own = [int(y) for y in np.nonzero(occ[:, C])[0]]
        tokens = []                              # (virtual row, distance, real cell)
        for c2 in range(W):
            if c2 == C:
                continue
            dist = abs(c2 - C)
            for y in np.nonzero(occ[:, c2])[0]:
                y = int(y)
                if y < r0:
                    tokens.append((y - dist, dist, (y, c2)))
                elif y > r1:
                    tokens.append((y + dist, dist, (y, c2)))
        srcs = [(y, 0, (y, C)) for y in own] + tokens
        if len(srcs) < need[C]:
            break
        pos = [s[0] for s in srcs]
        match = exact_1d(pos, trows[C])
        pool: dict[int, list] = {}
        for s in sorted(srcs, key=lambda s: (s[1], s[2])):
            pool.setdefault(s[0], []).append(s)
        own_pairs, foreign = [], []
        for v, t in match:
            s = pool[v].pop(0)
            if s[1] == 0:
                own_pairs.append(((s[2][0], C), (t, C)))
            else:
                foreign.append((s[2], (t, C)))
        # an own atom left resting on a target row takes that row
        dests = {p[1]: ("own", p) for p in own_pairs}
        dests.update({p[1]: ("far", p) for p in foreign})
        chosen = {p[0] for p in own_pairs}
        tset = set(trows[C])
        for y in own:
            cell = (y, C)
            if cell not in chosen and y in tset and cell in dests:
                kind, p = dests.pop(cell)
                (own_pairs if kind == "own" else foreign).remove(p)
        emit_col([p for p in own_pairs if p[0] != p[1]])
        for a, b in sorted(foreign, key=lambda p: manhattan(*p)):
            if occ[a] and not occ[b]:
                apply_single(occ, a, b)
                out.append(single(a, b))
        solved[C] = True
    _fill_rest(occ, mask, out)
    return out


# -- Zhu et al. 2024 (PCA) ------------------------------------------------------

def zhu2024_pca(grid: Grid, target: Target) -> list[Move]:
    """The parallel compression algorithm (Zhu, Long, Pu and Luo, arXiv:2212.03047
    v3 (2024), Sec. III).

    The whole array is cut into square layers around the target's centre, numbered
    0, 1, 2, ... from the inside out (layer 0 is the central site, or 2x2 block).
    From layer 1 outward, every layer is a source: on each of its four sides (top,
    left, bottom, right), every atom that can travel straight inward, without
    crossing an atom, to an empty target site of the triangular quarter facing that
    side is carried in by one 1D array of tweezers (one capture, releases at
    different stops): one parallel move per side. The target is thus compressed
    from the centre out. Afterwards each remaining hole takes the nearest atom
    outside the target, one at a time, on an L-path.

    Needs a square target.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    r0, r1, c0, c1 = bbox(mask)
    L = r1 - r0 + 1
    if c1 - c0 + 1 != L or mask[r0:r1 + 1, c0:c1 + 1].sum() != L * L:
        raise ValueError("zhu2024_pca needs a square target")
    h = 0.0 if L % 2 else 0.5
    rc, cc = (r0 + r1) / 2, (c0 + c1) / 2

    def ring(r, c):
        return int(round(max(abs(r - rc), abs(c - cc)) - h))

    def section(r, c):
        i, j = r - r0, c - c0
        top, bottom, left, right = i, L - 1 - i, j, L - 1 - j
        m = min(top, bottom, left, right)
        return ("top" if top == m else "bottom" if bottom == m else
                "left" if left == m else "right")

    K = max(ring(0, 0), ring(0, W - 1), ring(H - 1, 0), ring(H - 1, W - 1))
    steps = {"top": (1, 0), "bottom": (-1, 0), "left": (0, 1), "right": (0, -1)}
    out: list[Move] = []
    for k in range(1, K + 1):
        top_r = int(round(rc - k - h))
        bot_r = int(round(rc + k + h))
        lef_c = int(round(cc - k - h))
        rig_c = int(round(cc + k + h))
        sides = {
            "top": [(top_r, c) for c in range(lef_c + 1, rig_c)],
            "left": [(r, lef_c) for r in range(top_r + 1, bot_r)],
            "bottom": [(bot_r, c) for c in range(lef_c + 1, rig_c)],
            "right": [(r, rig_c) for r in range(top_r + 1, bot_r)],
        }
        for side in ("top", "left", "bottom", "right"):
            dr, dc = steps[side]
            pairs = []
            for r, c in sides[side]:
                if not (0 <= r < H and 0 <= c < W) or not occ[r, c]:
                    continue
                if side in ("top", "bottom") and not c0 <= c <= c1:
                    continue
                if side in ("left", "right") and not r0 <= r <= r1:
                    continue
                y, x = r + dr, c + dc
                dest = None
                while 0 <= y < H and 0 <= x < W and not occ[y, x] and ring(y, x) < k:
                    if mask[y, x]:
                        if section(y, x) != side:
                            break
                        dest = (y, x)
                    y, x = y + dr, x + dc
                if dest is not None:
                    pairs.append(((r, c), dest))
            _emit(occ, pairs, out)
    _fill_rest(occ, mask, out)
    return out


# -- Savola and Paler 2025 (ATLAS) ----------------------------------------------

def _centre_line(occ, idx, axis, lo, hi, out):
    """ATLAS centering of one target row (axis="row") or column: split at the
    centre; on each side the atoms are packed toward the centre into the target
    span, closest atom first. One parallel move for the line."""
    line = occ[idx, :] if axis == "row" else occ[:, idx]
    n = len(line)
    mid = (lo + hi) // 2
    pairs = []
    left_slots = list(range(mid, lo - 1, -1))
    left_atoms = [x for x in range(mid, -1, -1) if line[x]]
    for a, s in zip(left_atoms, left_slots, strict=False):
        pairs.append((a, s))
    right_slots = list(range(mid + 1, hi + 1))
    right_atoms = [x for x in range(mid + 1, n) if line[x]]
    for a, s in zip(right_atoms, right_slots, strict=False):
        pairs.append((a, s))
    cellf = (lambda x: (idx, x)) if axis == "row" else (lambda x: (x, idx))
    _emit(occ, [(cellf(a), cellf(s)) for a, s in pairs if a != s], out)


def savola2025_atlas(grid: Grid, target: Target, cycles: int = 4,
                     second_cycles: int = 3) -> list[Move]:
    """The planning phase of ATLAS (Savola and Paler, arXiv:2511.16303 (2025),
    Sec. 3.1), with the target given instead of sized from the atom budget.

    Row-wise centering (each target row packs its atoms toward its centre, one
    batch per row), column-wise centering (the same per target column), then up to
    four spread-and-squeeze cycles (in each row above and below the target band,
    atoms within the band slide outward to the band's edges, then column-wise
    centering again), corner-block moves (atoms in the four corner blocks shift
    toward the band in one batch if nothing collides, else in pairs or alone,
    followed by column-wise centering), a second spread-and-squeeze (up to three
    cycles) and finally single-atom defect repair from outside the target band.

    Needs a rectangular target.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    r0, r1, c0, c1 = bbox(mask)
    out: list[Move] = []

    def rows_pass():
        for r in range(r0, r1 + 1):
            _centre_line(occ, r, "row", c0, c1, out)

    def cols_pass():
        for c in range(c0, c1 + 1):
            _centre_line(occ, c, "col", r0, r1, out)

    def spread():
        n0 = len(out)
        mid = (c0 + c1) // 2
        for r in list(range(0, r0)) + list(range(r1 + 1, H)):
            pairs = []
            la = [c for c in range(c0, mid + 1) if occ[r, c]]
            pairs += [((r, a), (r, c0 + k)) for k, a in enumerate(la)]
            ra = [c for c in range(c1, mid, -1) if occ[r, c]]
            pairs += [((r, a), (r, c1 - k)) for k, a in enumerate(ra)]
            _emit(occ, pairs, out)
        return len(out) > n0

    def filled():
        return bool(occ[mask].all())

    rows_pass()
    cols_pass()
    for _ in range(cycles):
        if filled():
            break
        if not spread():
            break
        n0 = len(out)
        cols_pass()
        if len(out) == n0:
            break
    if not filled():
        corners = {
            "tl": (range(0, r0), range(0, c0), c0),
            "tr": (range(0, r0), range(c1 + 1, W), -(W - 1 - c1)),
            "bl": (range(r1 + 1, H), range(0, c0), c0),
            "br": (range(r1 + 1, H), range(c1 + 1, W), -(W - 1 - c1)),
        }

        def corner_pairs(names):
            pairs = []
            for nm in names:
                rr, cc, dc = corners[nm]
                for r in rr:
                    for c in cc:
                        if occ[r, c]:
                            pairs.append(((r, c), (r, c + dc)))
            srcs = {a for a, _ in pairs}
            ok = all(0 <= b[1] < W and (not occ[b] or b in srcs) for _, b in pairs)
            return pairs if ok else None

        for group in (["tl", "tr", "bl", "br"], ["tl", "tr"], ["bl", "br"],
                      ["tl", "bl"], ["tr", "br"], ["tl"], ["tr"], ["bl"], ["br"]):
            if not any(occ[r, c] for nm in group for r in corners[nm][0] for c in corners[nm][1]):
                continue
            p = corner_pairs(group)
            if p:
                _emit(occ, p, out)
        cols_pass()
        for _ in range(second_cycles):
            if filled() or not spread():
                break
            cols_pass()
    if not filled():
        band = np.zeros_like(mask)
        band[r0:r1 + 1, :] = True
        band[:, c0:c1 + 1] = True
        for t in sorted(cells(mask & ~occ)):
            free = np.argwhere(occ & ~mask)
            if len(free) == 0:
                break
            d = np.abs(free[:, 0] - t[0]) + np.abs(free[:, 1] - t[1])
            a = tuple(map(int, free[int(np.argmin(d))]))
            apply_single(occ, a, t)
            out.append(single(a, t))
    return out


# -- Sturm et al. 2026 ----------------------------------------------------------

def _match_line(atoms, slots):
    """Order-preserving nearest matching between atom positions and slots on one
    line, whichever list is shorter."""
    if not atoms or not slots:
        return []
    if len(atoms) >= len(slots):
        return exact_1d(atoms, slots)
    return [(a, s) for s, a in exact_1d(slots, atoms)]


def sturm2026(grid: Grid, target: Target, passes: int = 6) -> list[Move]:
    """The parallelized assembly of Sturm, Mittenbuehler, Gollerthan, Schlosser and
    Birkl, arXiv:2608.12021 (2026), Sec. III A.

    Deterministic alternating passes reduce the 2D problem to 1D matchings, each
    a greedy nearest, order-preserving assignment, executed as parallel moves
    along one line in each of the four directions. If a column crossing the target
    lacks atoms, row-wise passes first move surplus atoms into those columns
    (rows nearest the target centre first); then each target column is sorted.
    Surplus atoms stay in bands around the target.
    """
    occ = grid.occ.copy()
    mask = target.mask
    H, W = occ.shape
    r0, r1, c0, c1 = bbox(mask)
    need = mask.sum(axis=0)
    trows = [[int(r) for r in np.nonzero(mask[:, c])[0]] for c in range(W)]
    out: list[Move] = []
    for _ in range(passes):
        deficit = need - occ.sum(axis=0)
        if (deficit > 0).any():
            rc = (r0 + r1) / 2
            for r in sorted(range(H), key=lambda y: (abs(y - rc), y)):
                deficit = need - occ.sum(axis=0)
                if not (deficit > 0).any():
                    break
                surplus = -deficit
                atoms = [c for c in range(W) if occ[r, c] and surplus[c] > 0]
                slots = [c for c in range(W) if not occ[r, c] and deficit[c] > 0]
                m = _match_line(atoms, slots)
                # respect each source column's surplus
                taken: dict[int, int] = {}
                pairs = []
                for a, s in sorted(m, key=lambda p: abs(p[0] - p[1])):
                    if taken.get(a, 0) < surplus[a] and taken.get(-s - 1, 0) < 1:
                        taken[a] = taken.get(a, 0) + 1
                        taken[-s - 1] = 1
                        pairs.append(((r, a), (r, s)))
                for grp in _by_direction(pairs, 1):
                    _emit(occ, grp, out)
        for c in range(c0, c1 + 1):
            pairs = _solve_line(occ, c, "col", trows[c])
            if pairs is None:
                continue
            for grp in _by_direction(pairs, 0):
                _emit(occ, grp, out)
        if occ[mask].all():
            break
    _fill_rest(occ, mask, out)
    return out


# -- Harle et al. 2026 (atommovr) -----------------------------------------------

def _rounds(occ, chains, out):
    """ParHungarian's scheduler: each round takes the next leg of every chain,
    keeps one leg per destination (and none onto an occupied site), and runs the
    kept legs together."""
    chains = [list(c) for c in chains if c]
    for _ in range(10 * (len(chains) + 1)):
        chains = [c for c in chains if c]
        if not chains:
            break
        used_src, used_dst, pairs = set(), set(), []
        for c in chains:
            a, b = c[0]
            if (occ[a] and not occ[b] and a not in used_src and b not in used_dst
                    and b not in used_src and a not in used_dst):
                used_src.add(a)
                used_dst.add(b)
                pairs.append((a, b))
                c.pop(0)
        if not pairs:
            c = chains[0]
            a, b = c[0]
            if occ[a] and not occ[b]:
                pairs = [(a, b)]
            c.pop(0)
        _emit(occ, pairs, out)


def _chains_for(occ, pairs):
    work = occ.copy()
    chains = []
    for s, t in pairs:
        legs = domino(work, l_path(s, t))
        chains.append(legs)
        for a, b in legs:
            if work[a] and not work[b]:
                work[a], work[b] = False, True
    return chains


def harle2026_parhungarian(grid: Grid, target: Target) -> list[Move]:
    """ParHungarian (Harle, Chen, Bao and Bernien, Quantum 10, 2177 (2026),
    App. B.1): the Hungarian matching of excess atoms to target vacancies
    (Euclidean cost), shortest direct paths, blocked paths split into 'domino'
    legs, and the legs scheduled in rounds that run one leg per path at once."""
    occ = grid.occ.copy()
    mask = target.mask
    src, dst = cells(occ & ~mask), cells(mask & ~occ)
    if not dst or len(src) < len(dst):
        return []
    S, E = np.array(src, float), np.array(dst, float)
    C = np.hypot(E[:, None, 0] - S[None, :, 0], E[:, None, 1] - S[None, :, 1])
    pairs = [(src[j], dst[i]) for i, j in lsap(C)]
    out: list[Move] = []
    _rounds(occ, _chains_for(occ, pairs), out)
    _fill_rest(occ, mask, out)
    return out


def harle2026_parlbap(grid: Grid, target: Target) -> list[Move]:
    """ParallelLBAP (Harle et al. 2026, atommovr): as ParHungarian, but the
    matching first minimizes the longest single distance (the linear bottleneck
    assignment problem, which bounds the time of a parallel move), then the total
    distance among matchings with that bottleneck."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    occ = grid.occ.copy()
    mask = target.mask
    src, dst = cells(occ & ~mask), cells(mask & ~occ)
    if not dst or len(src) < len(dst):
        return []
    S, E = np.array(src, float), np.array(dst, float)
    C = np.hypot(E[:, None, 0] - S[None, :, 0], E[:, None, 1] - S[None, :, 1])
    vals = np.unique(C)
    lo, hi = 0, len(vals) - 1
    while lo < hi:                               # smallest feasible bottleneck
        midx = (lo + hi) // 2
        g = csr_matrix(C <= vals[midx] + 1e-9)
        m = maximum_bipartite_matching(g, perm_type="column")
        if (m >= 0).sum() == len(dst):
            hi = midx
        else:
            lo = midx + 1
    cap = vals[lo]
    C2 = np.where(C <= cap + 1e-9, C, C.max() * len(dst) + 1e6)
    pairs = [(src[j], dst[i]) for i, j in lsap(C2)]
    out: list[Move] = []
    _rounds(occ, _chains_for(occ, pairs), out)
    _fill_rest(occ, mask, out)
    return out

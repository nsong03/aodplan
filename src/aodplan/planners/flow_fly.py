"""flow_fly: value each move by the work it saves, not only by the holes it fills.

`net_fly` takes, at every step, the move with the most target sites gained per
unit cost. That rule cannot see two kinds of good move:

* **Moves that bring holes closer to the atoms.** A hole deep inside the target
  costs a long move to fill. Sliding the line of atoms between it and the edge of
  the target one site toward it fills it and leaves a hole at the edge instead,
  where it is cheap to fill. The move gains no target site, so `net_fly` never
  makes it.
* **Which hole to fill first.** Filling a hole next to the reservoir and filling a
  deep one count the same for `net_fly`, although the deep one is the one that
  will be expensive later.

flow_fly scores moves with a *potential*, an estimate of the work left:

    Phi = sum over empty target sites h of  c_load + c_move * (D(h) + 2)

where D(h) is the distance from h to the nearest atom outside the target, so each
term is the price of filling that hole on its own. A move is worth the drop in Phi
it causes, and flow_fly takes the move with the largest drop per unit cost:

    score = (Phi before - Phi after) / (c_load + c_move * distance
                                        + c_kill * atoms lost + c_carry * target atoms carried)

With every term of Phi set to 1 this is `net_fly`'s rule. Filling a hole lowers
Phi by its own term; moving a hole toward the reservoir lowers it by the distance
saved; bringing reservoir atoms closer to the target lowers it too.

**Candidates.** Three families, each checked exactly (the move is applied to a
copy and Phi recomputed):

1. `net_fly`'s search: every source position for a ladder of destination windows,
   found by cross-correlation, now weighted by each hole's term of Phi;
2. *conveyors*: a line of atoms slid along its row or column into the gap of holes
   in front of it (at most `max_gap` sites);
3. *gravity windows*: a wide window shifted one site toward a run of holes, which
   moves every hole in it one site toward the reservoir at the price of one move.

The approximate scores of all candidates are ranked together and the best
`n_exact` are checked exactly.

**Carrying target atoms is a risk.** The fast model's rules lose an atom only to a
collision, but on the hardware every handoff can drop one (0.1% each, two per
move). On a small array a lost target atom usually costs a whole extra
image-and-rearrange round, unless one is needed anyway. `c_carry` prices each
target atom a move picks up or puts down. The default, ``"auto"``, is
`carry_price(n_target)`: about 3 on a hundred target sites, falling to zero on
arrays so large that a repair round is certain (see `carry_price`). Set
``c_carry=0`` to plan purely for the fast model's lossless rules.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_cdt

from ..core.grid import Grid
from ..core.moves import RectMove
from ..core.physics import apply_move, trim_to_carried
from ..core.target import Target
from ._geometry import largest_true_rectangle
from .net_fly import _box_sum, _Correlator, _shape_ladder

__all__ = ["flow_fly", "fill_values", "potential", "carry_price", "score_move"]

# Directions the atoms come from, seen from a hole: up, down, left, right.
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def carry_price(n_target: int, scale: float = 5.0) -> float:
    """Default price of carrying one target atom, for a target of `n_target` sites.

    A lost target atom costs an extra round only if the round would otherwise have
    been the last. Every image keeps each atom with probability
    s = image_survival * exp(-image_time / vacuum_lifetime) (0.9947 with the
    default physics), so the chance that no target atom is lost in the final image
    is s ** n_target. The price is ``scale * s ** n_target``: 3.6 for 64 sites, 2.6
    for 120, 0.4 for 480 and zero for thousands, where some atom is lost in every
    image and a repair round is certain anyway. The scale was set under the physics
    referee: on 64- and 120-site targets, prices of 2 to 3.5 work best (a price of
    0, the fast model's optimum, costs 3 ms per shot on 64 sites).
    """
    from ..physics.params import DEFAULT_CONFIG

    L = DEFAULT_CONFIG.losses
    s = L.image_survival * np.exp(-L.image_time / L.vacuum_lifetime)
    return float(scale * s ** int(n_target))


def fill_values(occ: np.ndarray, block: np.ndarray, c_load: float = 10.0,
                c_move: float = 1.0) -> np.ndarray:
    """Price of filling each site on its own: c_load + c_move * (D + 2).

    D is the city-block distance to the nearest atom outside the target (the two
    extra sites are the half-site hops of a two-leg move).
    """
    donors = occ & ~block
    if donors.any():
        D = distance_transform_cdt(~donors, metric="taxicab").astype(float)
    else:
        D = np.full(occ.shape, 10.0 * sum(occ.shape))
    return c_load + c_move * (D + 2.0)


def potential(occ: np.ndarray, block: np.ndarray, c_load: float = 10.0,
              c_move: float = 1.0) -> float:
    """Estimated work left: the sum of `fill_values` over the empty target sites."""
    return float(fill_values(occ, block, c_load, c_move)[block & ~occ].sum())


def _runs(mask: np.ndarray, sr: int, sc: int) -> np.ndarray:
    """run[r, c]: consecutive True cells starting at (r, c), stepping by (sr, sc)."""
    H, W = mask.shape
    run = np.zeros((H, W), int)
    if sr:
        prev = np.zeros(W, int)
        for r in (range(H) if sr < 0 else range(H - 1, -1, -1)):
            prev = np.where(mask[r], prev + 1, 0)
            run[r] = prev
    else:
        prev = np.zeros(H, int)
        for c in (range(W) if sc < 0 else range(W - 1, -1, -1)):
            prev = np.where(mask[:, c], prev + 1, 0)
            run[:, c] = prev
    return run


def _conveyors(occ, block, V, n_best, c_load, c_move, c_carry, max_gap):
    """Slide the line of atoms in front of each hole into it, along a row or column.

    From a hole, step away from it over the gap of empty sites (at most
    `max_gap`), then over the run of atoms behind the gap; the move shifts that run
    by the gap's length toward the hole. Returns (approximate score, move) pairs.
    """
    H, W = occ.shape
    hole = block & ~occ
    out = []
    for sr, sc in _DIRS:
        gap_run = _runs(~occ, sr, sc)
        atom_run = _runs(occ, sr, sc)
        rr, cc = np.nonzero(hole)
        g = np.minimum(gap_run[rr, cc], max_gap)
        ar, ac = rr + sr * g, cc + sc * g                 # first atom behind the gap
        ok = (ar >= 0) & (ar < H) & (ac >= 0) & (ac < W)
        rr, cc, g, ar, ac = rr[ok], cc[ok], g[ok], ar[ok], ac[ok]
        k = atom_run[ar, ac]
        ok = k > 0
        rr, cc, g, ar, ac, k = rr[ok], cc[ok], g[ok], ar[ok], ac[ok], k[ok]
        if len(rr) == 0:
            continue
        er, ec = ar + sr * (k - 1), ac + sc * (k - 1)       # far end of the run
        gain = V[rr, cc] * np.minimum(g, k) / g - np.where(block[er, ec], V[er, ec], 0.0)
        n_tgt = block[ar, ac].astype(int) + 1               # rough: atoms that matter
        score = gain / (c_load + c_move * (g + 1) + c_carry * n_tgt)
        for i in np.argsort(-score, kind="stable")[:n_best]:
            if score[i] <= 0:
                break
            r0, c0 = min(ar[i], er[i]), min(ac[i], ec[i])
            M, N = (int(k[i]), 1) if sr else (1, int(k[i]))
            out.append((float(score[i]), RectMove(int(r0), int(c0), M, N,
                                                   int(-sr * g[i]), int(-sc * g[i]))))
    return out


def _gravity_windows(occ, block, n_best):
    """Shift a window one site toward a run of holes along the target's edge side.

    For every run of holes along a row (column), the window spans the run's
    columns (rows) from the run to one site outside the target, on each side;
    shifting it one site toward the run fills the run from the window's nearest
    line and moves every hole in the window one site outward. Returns
    (approximate score, move) pairs ranked by window area.
    """
    H, W = occ.shape
    hole = block & ~occ
    brs, bcs = np.nonzero(block)
    top, bot, left, right = brs.min(), brs.max(), bcs.min(), bcs.max()
    along_row = _runs(hole, 0, 1)
    along_col = _runs(hole, 1, 0)
    row_starts = np.argwhere(hole & ~np.pad(hole, ((0, 0), (1, 0)))[:, :-1])
    col_starts = np.argwhere(hole & ~np.pad(hole, ((1, 0), (0, 0)))[:-1, :])
    out = []
    for r, c in row_starts:
        L = int(along_row[r, c])
        r0 = max(0, top - 1)
        if r > r0:                                    # atoms come from above
            out.append((L * (r - r0), RectMove(int(r0), int(c), int(r - r0), L, 1, 0)))
        r1 = min(H - 1, bot + 1)
        if r1 > r:                                    # from below
            out.append((L * (r1 - r), RectMove(int(r + 1), int(c), int(r1 - r), L, -1, 0)))
    for r, c in col_starts:
        L = int(along_col[r, c])
        c0 = max(0, left - 1)
        if c > c0:                                    # from the left
            out.append((L * (c - c0), RectMove(int(r), int(c0), L, int(c - c0), 0, 1)))
        c1 = min(W - 1, right + 1)
        if c1 > c:                                    # from the right
            out.append((L * (c1 - c), RectMove(int(r), int(c + 1), L, int(c1 - c), 0, -1)))
    out.sort(key=lambda p: -p[0])
    return out[:n_best]


def flow_fly(grid: Grid, target: Target, c_load: float = 10.0, c_move: float = 1.0,
             c_kill: float = 10.0, c_carry: float | str = "auto", top_k: int = 6,
             n_shapes: int = 5, n_dst: int = 3, n_conv: int = 8, n_grav: int = 8,
             max_gap: int = 4, n_exact: int = 24, max_moves: int = 100_000) -> list[RectMove]:
    """Greedy planner: at each step, the move that lowers the work left the most per unit cost.

    Parameters
    ----------
    grid, target : Grid, Target
    c_load, c_move, c_kill : float
        Move cost weights, as in the fast model's cost formula.
    c_carry : float or "auto"
        Price of each target atom a move picks up or sets down (see the module
        docstring and `carry_price`).
    top_k, n_shapes, n_dst : int
        `net_fly`'s search budget.
    n_conv, n_grav, max_gap : int
        Conveyor and gravity-window candidates per step (per direction for
        conveyors), and the longest gap a conveyor closes in one move.
    n_exact : int
        Candidates per step checked exactly, from the best approximate scores.
    max_moves : int
        Safety limit on the number of moves.

    Returns
    -------
    list of RectMove
        A plan that fills the target. ``grid`` is not changed.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} < {target.n_required}")
    block = np.asarray(target.mask, dtype=bool)
    if c_carry == "auto":
        c_carry = carry_price(int(block.sum()))
    c_carry = float(c_carry)

    work = grid.copy()
    H, W = work.occ.shape
    brs, bcs = np.where(block)
    bM = int(brs.max() - brs.min() + 1)
    bN = int(bcs.max() - bcs.min() + 1)
    moves: list[RectMove] = []

    def checked(mv: RectMove, phi0: float):
        return score_move(work, mv, block, phi0, c_load, c_move, c_kill, c_carry)

    while (block & ~work.occ).any() and len(moves) < max_moves:
        occ = work.occ
        empty_block = block & ~occ
        V = fill_values(occ, block, c_load, c_move)
        phi0 = float(V[empty_block].sum())
        occ_f = occ.astype(float)
        empty_f = empty_block.astype(float)
        holes_v = np.where(empty_block, V, 0.0)
        occ_blk_v = np.where(occ & block, V, 0.0)
        occ_blk_f = (occ & block).astype(float)
        corr = _Correlator(occ_f)
        _, _, _, eM, eN = largest_true_rectangle(empty_block)

        cands: list[tuple[float, RectMove]] = []
        for (M, N) in _shape_ladder(eM, eN, bM, bN, n_shapes, H, W):
            hv = _box_sum(holes_v, M, N)
            if hv.size == 0:
                continue
            obv = _box_sum(occ_blk_v, M, N)        # value of target atoms in a window
            occ_box = _box_sum(occ_f, M, N)        # atoms in a window
            ob_box = _box_sum(occ_blk_f, M, N)     # target atoms in a window
            ranked = (hv - obv).ravel()
            for didx in np.argsort(-ranked, kind="stable")[:min(n_dst, ranked.size)]:
                if ranked[didx] <= 0:
                    break
                er, ec = (int(v) for v in np.unravel_index(didx, hv.shape))
                win = (slice(er, er + M), slice(ec, ec + N))
                filled_v = corr(holes_v[win])      # value of holes filled, per source
                if filled_v.size == 0:
                    continue
                collided = corr(occ_f[win])
                delivered = corr(empty_f[win])
                rows, cols = np.indices(filled_v.shape)
                dr, dc = er - rows, ec - cols
                dist = np.abs(dr) + np.abs(dc) + (dr != 0) + (dc != 0)
                # residents under the landing window are lost whatever arrives; target
                # atoms lifted out of the source window leave holes behind
                drop = filled_v - obv[er, ec] - obv
                cost = (c_load + c_move * dist + c_kill * (collided + occ_box[er, ec])
                        + c_carry * (ob_box + delivered))
                score = np.where(drop > 0, drop / cost, -np.inf)
                score[(dr == 0) & (dc == 0)] = -np.inf
                for idx in np.argsort(-score.ravel(), kind="stable")[:min(top_k, score.size)]:
                    if not np.isfinite(score.flat[idx]):
                        break
                    a, b = (int(v) for v in np.unravel_index(idx, score.shape))
                    cands.append((float(score[a, b]), RectMove(a, b, M, N, er - a, ec - b)))
        if n_conv:
            cands += _conveyors(occ, block, V, n_conv, c_load, c_move, c_carry, max_gap)
        cands.sort(key=lambda p: -p[0])
        checks = cands[:n_exact] + (_gravity_windows(occ, block, n_grav) if n_grav else [])

        best = None
        for _, mv in checks:
            s, mv = checked(mv, phi0)
            if s > 0 and (best is None or s > best[0]):
                best = (s, mv)
        if best is None:                           # always progresses
            mv = _nearest_single(occ, block, empty_block)
            if mv is None:
                break
            best = (0.0, mv)
        apply_move(work, best[1])
        moves.append(best[1])
    return moves


def score_move(grid: Grid, mv: RectMove, block: np.ndarray, phi0: float | None = None,
               c_load: float = 10.0, c_move: float = 1.0, c_kill: float = 10.0,
               c_carry: float = 0.0) -> tuple[float, RectMove]:
    """flow_fly's exact score of one move: drop in `potential` per unit cost.

    The move is first trimmed to the atoms it carries (`trim_to_carried`); returns
    ``(score, trimmed move)``. `phi0` is the potential of `grid` (computed if not
    given). Other planners can use this to rank their own candidates the way
    flow_fly does (the CNN policy does, with ``score="potential"``).
    """
    H, W = grid.occ.shape
    if phi0 is None:
        phi0 = potential(grid.occ, block, c_load, c_move)
    mv = trim_to_carried(grid, mv)
    src = grid.occ[mv.r0:mv.r0 + mv.M, mv.c0:mv.c0 + mv.N]
    ii, jj = np.nonzero(src)
    r, c = ii + mv.r0, jj + mv.c0
    tr, tc = r + mv.dr, c + mv.dc
    on = (tr >= 0) & (tr < H) & (tc >= 0) & (tc < W)
    lands_in = np.zeros(len(r), bool)
    lands_in[on] = block[tr[on], tc[on]]
    n_tgt = int((block[r, c] | lands_in).sum())
    after = grid.copy()
    out = apply_move(after, mv)
    drop = phi0 - potential(after.occ, block, c_load, c_move)
    cost = (c_load + c_move * (abs(mv.dr) + abs(mv.dc) + mv.n_legs)
            + c_kill * out.lost + c_carry * n_tgt)
    return drop / cost, mv


def _nearest_single(occ, block, empty_block):
    """1x1 move of the nearest atom outside the target into the first hole."""
    er, ec = (int(v) for v in np.argwhere(empty_block)[0])
    donors = np.argwhere(occ & ~block)
    if len(donors) == 0:
        donors = np.argwhere(occ & ~empty_block)
        if len(donors) == 0:
            return None
    d = np.abs(donors[:, 0] - er) + np.abs(donors[:, 1] - ec)
    sr, sc = donors[int(d.argmin())]
    return RectMove(int(sr), int(sc), 1, 1, er - int(sr), ec - int(sc))

"""`relay`: an operational planner built around the referee's real bottleneck.

Measured on `staged` (docs/operation.md): its refill moves already take about as
long as the fastest possible ones (0.28 ms per hole against a floor of 0.27 ms with
every lane stocked), yet at a 0.55 ms window it uses only 0.40 ms of each band's
window per round and falls behind. A band's window is a bin, refills are items of
0.13-0.41 ms, and filling them one by one, data first, nearest spare first, leaves
gaps no refill fits in. Restocking the lanes one atom per move costs as much as the
refills themselves.

`relay` attacks both:

1. **Refills as a knapsack.** In each band, every hole has a few candidate spares,
   each with its own duration (the table is not monotonic in distance: 12 sites can
   be faster than 8). A hole is worth the drop in the next round's logical error of
   its patch if it is filled (a data hole about three times an ancilla hole, more in
   a patch that already has holes). A multiple-choice knapsack over the window picks
   the holes and the spares that save the most error in the time there is.
2. **Restocking as a relay.** Each spare site is worth the refill time it saves
   (how much faster it is than the next-best source for the qubits it serves, times
   their loss rates). With the window left over, `relay` restocks the most valuable
   empty sites with the cheapest moves: a lane column is pushed down by one site
   with a single move that lifts the whole run of spares above its lowest gap (a
   conveyor, 0.13 ms per gap at any depth); lane rows are filled from the reservoir
   with one tone per empty site.
3. **Background.** During the round, atoms move down through the reservoir toward
   the patches, and from the loading zone into the reservoir.
"""

from __future__ import annotations

import numpy as np

from .engine import OperationalPlanner, OpView
from .layout import ANCILLA, DATA, LANE, LOADING, RESERVOIR
from .moves import GridMove
from .params import CodeModel
from .planners import Budget, register_op_planner

__all__ = ["RelayPlanner", "spare_values"]

_CACHE: dict = {}


def spare_values(view: OpView) -> np.ndarray:
    """Value of keeping each spare site stocked (s): for every qubit whose fastest
    source (all spare sites stocked) is that site, its loss rate per round times
    the time saved against its second-fastest source. Zero for sites no qubit
    needs."""
    return _context(view)["w"]


def _context(view: OpView) -> dict:
    L, P = view.layout, view.params
    key = (id(L), id(view.durations), P.loss_data, P.loss_ancilla, P.transfer_time)
    if key in _CACHE:
        return _CACHE[key]
    T, tt = view.durations, P.transfer_time
    H, W = L.shape
    spare_slot = np.isin(L.slot, (LANE, RESERVOIR, LOADING))
    lam = np.where(L.slot == DATA, P.loss_data, np.where(L.slot == ANCILLA, P.loss_ancilla, 0.0))
    w = np.zeros((H, W))
    bands = []
    for lo, hi in L.bands:
        qr, qc = np.nonzero(spare_slot[:, lo:hi])
        qc = qc + lo
        lr, lc = np.nonzero(L.live[:, lo:hi])
        lc = lc + lo
        D = T[np.abs(lr[:, None] - qr[None]), np.abs(lc[:, None] - qc[None])] + tt
        order = np.argsort(D, axis=1)
        idx = np.arange(len(lr))
        t1, t2 = D[idx, order[:, 0]], D[idx, order[:, 1]]
        np.add.at(w, (qr[order[:, 0]], qc[order[:, 0]]), lam[lr, lc] * (t2 - t1 + 1e-6))
        cols = np.zeros(W, bool)
        cols[lo:hi] = True
        bands.append(cols)
    lane_cols = [c for c in range(W)
                 if (L.slot[L.zones["computation"][0]:, c] == LANE).all()]
    lane_rows = [r for r in range(L.zones["computation"][0], H) if (L.slot[r] == LANE).all()]
    top = L.zones["computation"][0]
    source_row = np.array([(r < top or r in lane_rows) and not L.live[r].any() for r in range(H)])
    ctx = {"w": w, "bands": bands, "lane_cols": lane_cols, "lane_rows": lane_rows,
           "source_row": source_row,
           "code": CodeModel(L.patches[0].d), "spare_slot": spare_slot,
           "alive": (L, T)}     # the key holds their ids: keep them from being reused
    _CACHE.clear()
    _CACHE[key] = ctx
    return ctx


@register_op_planner("relay")
class RelayPlanner(OperationalPlanner):
    """Knapsack refills, conveyor restocking, background reservoir flow.

    k_sources : candidate spares per hole in the knapsack.
    dt        : time resolution of the knapsack (s).
    restock   : restock lanes with the window left over.
    max_tones : most tones on either AOD axis in one move (None: no limit, as the
                referee sets none).
    """

    name = "relay"

    def __init__(self, k_sources: int = 4, dt: float = 2.5e-6, restock: bool = True,
                 background: bool = True, max_tones: int | None = None):
        self.k = k_sources
        self.dt = dt
        self.restock = restock
        self.background = background
        self.max_tones = max_tones or 10**6
        self.max_items = 40                      # holes per band the knapsack looks at

    # -- planning --------------------------------------------------------------------

    def plan(self, view: OpView) -> list[GridMove]:
        ctx = _context(view)
        L = view.layout
        budget = Budget(view)
        spare = view.spares()
        occ = view.occ.copy()
        moves: list[GridMove] = []
        values = self._hole_values(view, ctx)
        hole_band = L.band_of(view.holes[:, 1]) if len(view.holes) else np.zeros(0, int)
        for b, cols in enumerate(ctx["bands"]):
            sel = np.nonzero(hole_band == b)[0]
            sel = sel[np.argsort(-values[sel], kind="stable")]
            if len(sel):
                self._refill(view, b, cols, view.holes[sel], values[sel], spare, occ,
                             budget, moves)
            if self.restock:
                self._restock(view, ctx, b, cols, spare, occ, budget, moves)
            if self.background:
                self._gravity(view, ctx, b, cols, spare, occ, budget, moves)
        return moves

    def _hole_values(self, view, ctx):
        """Drop in the next round's logical error of each hole's patch if it is filled."""
        L, P, code = view.layout, view.params, ctx["code"]
        if not len(view.holes):
            return np.zeros(0)
        p = P.pauli_error + (view.window or 0.0) / P.t2
        pid = L.patch[view.holes[:, 0], view.holes[:, 1]]
        is_data = L.slot[view.holes[:, 0], view.holes[:, 1]] == DATA
        n = len(L.patches)
        md = np.bincount(pid[is_data], minlength=n)
        ma = np.bincount(pid[~is_data], minlength=n)
        now = code.logical_error(p, md[pid], ma[pid])
        after = code.logical_error(p, md[pid] - is_data, ma[pid] - (~is_data))
        # a small floor keeps holes worth filling where the fit saturates (p_L = 0.5)
        return np.asarray(now - after, float) + 1e-12 * np.where(is_data, 3.0, 1.0)

    def _refill(self, view, b, cols, holes, values, spare, occ, budget, moves):
        """Multiple-choice knapsack over the band's window: which holes, which spares,
        and which holes to fill together with one tone-grid move."""
        T, tt = view.durations, view.params.transfer_time
        cap = budget.fg[b]
        if not np.isfinite(cap):
            cap = 10e-3
        nbin = int(cap / self.dt)
        sr, sc = np.nonzero(spare & cols[None, :])
        if nbin <= 0 or not len(sr):
            return
        top = min(len(holes), self.max_items)      # holes sorted by value
        singles = []
        for (r, c) in holes[:top]:
            t = T[np.abs(sr - r), np.abs(sc - c)] + tt
            k = min(self.k, len(t))
            best = np.argpartition(t, k - 1)[:k]
            best = best[np.argsort(t[best])]
            singles.append([(float(t[j]), GridMove.single(sr[j], sc[j], r - sr[j], c - sc[j]))
                            for j in best])
        lines = self._line_options(view, cols, holes, values, spare, T, tt, cap)
        items = [([i], values[i], singles[i]) for i in range(top)]
        value, chosen = self._knapsack(items, nbin)
        merged: set = set()
        for t, idx, mv in lines[:16]:                  # merge a line if it pays
            if merged & set(idx):
                continue
            trial = [it for it in items if not set(it[0]) & set(idx)]
            trial.append((list(idx), float(values[list(idx)].sum()), [(t, mv)]))
            v2, ch2 = self._knapsack(trial, nbin)
            if v2 > value * (1 + 1e-9):
                items, value, chosen = trial, v2, ch2
                merged |= set(idx)
        used = np.zeros_like(spare)
        for it, o in sorted(chosen, key=lambda x: -x[0][1]):
            _, _, opts = it
            for _t, mv in opts[o:] + opts[:o]:
                src = [(r, c) for r in mv.rows for c in mv.cols]
                if any(used[x] or not spare[x] for x in src):
                    continue
                if budget.take(mv, b):
                    moves.append(mv)
                    for (r, c) in src:
                        used[r, c] = True
                        spare[r, c] = False
                        occ[r, c] = False
                        occ[r + mv.dr, c + mv.dc] = True
                    break

    def _knapsack(self, items, nbin):
        """Best total value of items within nbin time bins, each item taking one of
        its options or none. Returns (value, [(item, option index)])."""
        dp = np.zeros(nbin + 1)
        choice = np.full((len(items), nbin + 1), -1, np.int16)
        steps = []
        for i, (_, v, opts) in enumerate(items):
            new = dp.copy()
            st = []
            for o, (t, _) in enumerate(opts):
                s = int(np.ceil(t / self.dt))
                st.append(s)
                if s > nbin:
                    continue
                cand = dp[: nbin + 1 - s] + v
                better = cand > new[s:] + 1e-30
                new[s:][better] = cand[better]
                choice[i, s:][better] = o
            steps.append(st)
            dp = new
        chosen, j = [], nbin
        for i in range(len(items) - 1, -1, -1):
            o = int(choice[i, j])
            if o >= 0:
                chosen.append((items[i], o))
                j -= steps[i][o]
        return float(dp[nbin]), chosen

    @staticmethod
    def _line_options(view, cols, holes, values, spare, T, tt, cap):
        """Moves that fill two or more holes at once: holes in one row from one
        source row (one row tone), holes in one column from one source column."""
        out = []
        H = view.layout.shape[0]
        band_cols = np.nonzero(cols)[0]
        rows_all = np.arange(H)
        by_row: dict = {}
        by_col: dict = {}
        for i, (r, c) in enumerate(holes):
            by_row.setdefault(int(r), []).append(i)
            by_col.setdefault(int(c), []).append(i)
        for r, idx in by_row.items():
            if len(idx) < 2:
                continue
            cs = holes[idx, 1]
            have = spare[:, cs]
            have[r] = False
            t = T[np.abs(rows_all - r), 0] + tt
            gain = have @ values[idx]
            ok = (have.sum(1) >= 2) & (t <= cap)
            if not ok.any():
                continue
            s = int(np.argmax(np.where(ok, gain / t, -1)))
            pick = [idx[j] for j in np.nonzero(have[s])[0]]
            mv = GridMove((s,), tuple(int(holes[i][1]) for i in pick), r - s, 0)
            out.append((float(t[s]), tuple(pick), mv))
        for c, idx in by_col.items():
            if len(idx) < 2:
                continue
            rs = holes[idx, 0]
            have = spare[np.ix_(rs, band_cols)].T
            have[band_cols == c] = False
            t = T[0, np.abs(band_cols - c)] + tt
            gain = have @ values[idx]
            ok = (have.sum(1) >= 2) & (t <= cap)
            if not ok.any():
                continue
            j = int(np.argmax(np.where(ok, gain / t, -1)))
            pick = [idx[x] for x in np.nonzero(have[j])[0]]
            s = int(band_cols[j])
            mv = GridMove(tuple(int(holes[i][0]) for i in pick), (s,), 0, c - s)
            out.append((float(t[j]), tuple(pick), mv))
        out.sort(key=lambda x: -float(values[list(x[1])].sum()) / x[0])
        return out

    # -- restocking ------------------------------------------------------------------

    def _restock(self, view, ctx, b, cols, spare, occ, budget, moves):
        """Fill the most valuable empty spare sites with the window left over."""
        L, T, tt = view.layout, view.durations, view.params.transfer_time
        w = ctx["w"]
        top = L.zones["computation"][0]
        while True:
            left = budget.fg[b]
            best = None
            # conveyors: shift everything above an empty stretch of a lane column down
            for c in ctx["lane_cols"]:
                if cols[c]:
                    cand = self._column_shift(occ[:, c], w[:, c], top, T, tt, left,
                                              self.max_tones)
                    if cand is not None and (best is None or cand[0] > best[0]):
                        rows, k = cand[1], cand[2]
                        best = (cand[0], GridMove(rows, (c,), k, 0))
            # lane rows (and the reservoir's bottom rows) from a row above, one tone per site
            for r in ctx["lane_rows"]:
                need = (~occ[r]) & cols & (w[r] > 0)
                if not need.any():
                    continue
                cs = np.nonzero(need)[0]
                for s in range(r - 1, -1, -1):
                    if not ctx["source_row"][s]:
                        continue
                    have = cs[spare[s, cs]][: self.max_tones]
                    if not len(have):
                        continue
                    t = T[r - s, 0] + tt
                    if t > left:
                        continue
                    lost = w[s, have].sum() if s >= top else 0.0   # the reservoir refills itself
                    gain = float(w[r, have].sum() - lost)
                    if gain > 0 and (best is None or gain / t > best[0]):
                        best = (gain / t, GridMove((s,), tuple(int(x) for x in have), r - s, 0))
            if best is None or not budget.take(best[1], b):
                return
            self._apply(best[1], spare, occ, moves)

    @staticmethod
    def _column_shift(col_occ, col_w, top, T, tt, left, max_tones=10**6,
                      ks=(1, 2, 3, 4, 6, 8, 12, 16, 24)):
        """Best (gain per second, rows lifted, shift) for moving every atom above an
        empty stretch of a column down by k sites; None if nothing gains.

        Every atom above the stretch is lifted, so each lands on a site that is empty
        or that another lifted atom has left: the move is collision-free at any
        depth. With a tone limit only the lowest atoms are lifted; the others sit
        above every target, so that stays collision-free. Reservoir and loading sites
        count as free (they refill in the background)."""
        H = len(col_occ)
        w = np.where(np.arange(H) >= top, col_w, 0.0)
        best = None
        y = top
        while y < H:
            if col_occ[y]:
                y += 1
                continue
            a = y
            while y < H and not col_occ[y]:
                y += 1
            b = y - 1                                   # empty stretch a..b
            above = np.nonzero(col_occ[:a])[0][-max_tones:]
            if not len(above) or w[a:b + 1].max() <= 0:
                continue
            for k in ks + (b - a + 1,):
                if k > b - a + 1:
                    continue
                t = T[k, 0] + tt
                if t > left:
                    continue
                new = col_occ.copy()
                new[above] = False
                new[above + k] = True
                gain = float((w * (new.astype(float) - col_occ)).sum())
                if gain > 0 and (best is None or gain / t > best[0]):
                    best = (gain / t, tuple(int(r) for r in above), k)
        return best

    def _gravity(self, view, ctx, b, cols, spare, occ, budget, moves):
        """During the round: atoms down through the reservoir, loading zone first."""
        L, T, tt = view.layout, view.durations, view.params.transfer_time
        lo, hi = L.zones["reservoir"]
        w = ctx["w"]
        for r in range(hi - 1, lo - 1, -1):
            if budget.bg[b] <= 0:
                return
            need = (~occ[r]) & cols
            if not need.any():
                continue
            cs = np.nonzero(need)[0]
            best = None
            for s in range(r - 1, -1, -1):
                have = cs[spare[s, cs]]
                if not len(have):
                    continue
                t = T[r - s, 0] + tt
                score = (len(have) + float((w[r, have] - w[s, have]).sum()) * 1e6) / t
                if best is None or score > best[0]:
                    best = (score, GridMove((s,), tuple(int(x) for x in have), r - s, 0))
            if best is None or budget.bg[b] < view.move_time(best[1]):
                continue
            if budget.take(best[1], b):
                self._apply(best[1], spare, occ, moves)

    @staticmethod
    def _apply(mv, spare, occ, moves):
        moves.append(mv)
        src = [(r, c) for r in mv.rows for c in mv.cols if occ[r, c]]
        for r, c in src:
            occ[r, c] = False
            spare[r, c] = False
        for r, c in src:
            occ[r + mv.dr, c + mv.dc] = True

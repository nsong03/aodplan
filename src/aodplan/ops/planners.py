"""Operational planners: which atoms to move after each round, and where.

After every round the referee hands the planner an `OpView`: the occupancy, the
holes it detected in data and ancilla slots (data first), and the time each AOD band
has. The planner returns `GridMove`s; the referee runs each band's moves in order and
skips any that no longer fit. Moves that stay inside the loading zone and the
reservoir can also run during the round (`OpView.background`).

Registered planners:

* `idle`: moves nothing (holes stay until the end).
* `refill_nearest`: fills each hole from the nearest spare, one atom per move.
* `refill_lines`: fills holes along rows and columns with tone grids, several
  atoms per move, and falls back to single L-moves.
* `staged`: `refill_lines`, then keeps the supply near the patches: refills empty
  lane sites from the reservoir and moves fresh atoms from the loading zone into
  the reservoir with the time left, and during the round.

Write your own as a subclass of `OperationalPlanner`, or as a function
`plan(view) -> list[GridMove]`; `get_op_planner` takes specs as the Preparation
registry does ("refill_lines(max_rows=4)", "my_file.py:my_plan").
"""

from __future__ import annotations

import numpy as np

from ..planners.base import load_object, parse_spec
from .engine import OperationalPlanner, OpView
from .layout import DATA, LANE, LOADING, RESERVOIR
from .moves import GridMove

__all__ = ["register_op_planner", "get_op_planner", "available_op_planners", "Budget",
           "IdlePlanner", "NearestRefill", "LineRefill", "StagedPlanner"]

_REGISTRY: dict = {}


def register_op_planner(name: str):
    """Decorator registering an `OperationalPlanner` subclass or a function
    `plan(view, **params)` under `name`."""
    def deco(obj):
        _REGISTRY[name] = obj
        return obj
    return deco


class FunctionOpPlanner(OperationalPlanner):
    """An operational planner from a function `fn(view, **params) -> moves`."""

    def __init__(self, name, fn, **params):
        self.name, self.fn, self.params = name, fn, params

    def plan(self, view):
        return list(self.fn(view, **self.params))


def get_op_planner(spec, **params) -> OperationalPlanner:
    """An operational planner from a name, `name(k=v)`, or `file.py:fn` / `module:fn`."""
    if isinstance(spec, OperationalPlanner):
        return spec
    head, spec_params = parse_spec(spec)
    params = {**spec_params, **params}
    obj = load_object(head) if ":" in head else _REGISTRY.get(head)
    if obj is None:
        raise KeyError(f"unknown operational planner {head!r}; available: "
                       f"{', '.join(available_op_planners())}")
    if isinstance(obj, OperationalPlanner):
        planner = obj
    elif isinstance(obj, type) and issubclass(obj, OperationalPlanner):
        planner = obj(**params)
    elif callable(obj):
        planner = FunctionOpPlanner(head.rsplit(":", 1)[-1], obj, **params)
    else:
        raise TypeError(f"{head} is not an operational planner")
    if spec != head or ":" in head:
        planner.name = spec
    return planner


def available_op_planners() -> list[str]:
    return list(_REGISTRY)


# -- shared machinery ---------------------------------------------------------------


class Budget:
    """Time left in each band, foreground (the window) and background (the round)."""

    def __init__(self, view: OpView):
        n = len(view.layout.bands)
        inf = float("inf")
        self.fg = np.full(n, inf if view.window is None else view.window)
        self.bg = np.full(n, view.background or 0.0)
        self.view = view

    def take(self, mv: GridMove, band: int) -> bool:
        """Charge `mv` to its band if it fits (background first when it may run
        then); False if it does not fit."""
        t = self.view.move_time(mv)
        if self.view.is_background(mv) and self.bg[band] >= t:
            self.bg[band] -= t
            return True
        if self.fg[band] >= t:
            self.fg[band] -= t
            return True
        return False

    def fits(self, mv: GridMove, band: int) -> bool:
        t = self.view.move_time(mv)
        return (self.view.is_background(mv) and self.bg[band] >= t) or self.fg[band] >= t


def _band_masks(view):
    W = view.layout.shape[1]
    cols = np.arange(W)
    return [(cols >= lo) & (cols < hi) for lo, hi in view.layout.bands]


def _single_moves(view, holes, spare, band_cols, budget, band, moves):
    """Fill each hole in turn from the spare with the shortest move."""
    sr, sc = np.nonzero(spare & band_cols[None, :])
    alive = np.ones(len(sr), bool)
    T = view.durations
    for r, c in holes:
        if not alive.any():
            break
        t = np.where(alive, T[np.abs(sr - r), np.abs(sc - c)], np.inf)
        k = int(np.argmin(t))
        mv = GridMove.single(sr[k], sc[k], r - sr[k], c - sc[k])
        if budget.take(mv, band):
            moves.append(mv)
            alive[k] = False
            spare[sr[k], sc[k]] = False
    return moves


@register_op_planner("idle")
class IdlePlanner(OperationalPlanner):
    """Moves nothing: holes stay open."""

    name = "idle"

    def plan(self, view):
        return []


@register_op_planner("refill_nearest")
class NearestRefill(OperationalPlanner):
    """Fills each hole (data first) from the nearest spare in its band, one atom per
    move, until the band's time runs out."""

    name = "refill_nearest"

    def plan(self, view):
        budget = Budget(view)
        spare = view.spares()
        bands = view.layout.band_of(view.holes[:, 1]) if len(view.holes) else []
        moves: list[GridMove] = []
        for b, cols in enumerate(_band_masks(view)):
            mine = [tuple(h) for h, hb in zip(view.holes, bands, strict=True) if hb == b]
            _single_moves(view, mine, spare, cols, budget, b, moves)
        return moves


@register_op_planner("refill_lines")
class LineRefill(OperationalPlanner):
    """Fills holes with straight tone-grid moves: holes in one row from spares in
    one source row (one tone row, a tone per hole column), or holes in one column
    from one source column. Each step takes the move with the most weighted holes
    per second (a data hole counts `data_weight`); holes no straight move reaches
    get single L-moves.

    max_tones : most tones on the moving AOD (holes per move).
    """

    name = "refill_lines"

    def __init__(self, data_weight: float = 3.0, max_tones: int = 16):
        self.data_weight = data_weight
        self.max_tones = max_tones

    def plan(self, view, budget: Budget | None = None, spare=None):
        budget = budget or Budget(view)
        spare = view.spares() if spare is None else spare
        L = view.layout
        holes = [tuple(h) for h in view.holes]
        if not holes:
            return []
        bands = L.band_of(np.array([c for _, c in holes]))
        masks = _band_masks(view)
        T = view.durations
        tt = view.params.transfer_time
        moves: list[GridMove] = []
        for b, cols in enumerate(masks):
            open_ = {h for h, hb in zip(holes, bands, strict=True) if hb == b}
            while open_:
                best = self._best(open_, spare, cols, T, tt, L, budget.fg[b])
                if best is None or not budget.take(best[1], b):
                    break
                score, mv, served = best
                moves.append(mv)
                for (r, c) in mv_sources(mv):
                    spare[r, c] = False
                open_ -= served
            rest = sorted(open_, key=lambda h: L.slot[h] != DATA)
            _single_moves(view, rest, spare, cols, budget, b, moves)
        return moves

    def _w(self, L, h):
        return self.data_weight if L.slot[h] == DATA else 1.0

    def _best(self, open_, spare, cols, T, tt, L, t_left):
        best = None
        by_row: dict = {}
        by_col: dict = {}
        for h in open_:
            by_row.setdefault(h[0], []).append(h)
            by_col.setdefault(h[1], []).append(h)
        # holes in row r, spares in a source row s: move rows {s}, cols {c}, by (r - s, 0)
        for r, hs in by_row.items():
            cs = np.array([c for _, c in hs])
            w = np.array([self._w(L, h) for h in hs])
            have = spare[:, cs]                                    # (rows, k)
            have[r] = False
            t = T[np.abs(np.arange(len(have)) - r), 0] + tt
            have[t > t_left] = False
            gain = have @ w
            if not gain.any():
                continue
            s = int(np.argmax(np.where(gain > 0, gain / t, -1)))
            pick = [i for i in np.nonzero(have[s])[0]][: self.max_tones]
            score = float(w[pick].sum() / t[s])
            if best is None or score > best[0]:
                mv = GridMove((s,), tuple(int(cs[i]) for i in pick), r - s, 0)
                best = (score, mv, {hs[i] for i in pick})
        # holes in column c, spares in a source column s (in the band)
        band_cols = np.nonzero(cols)[0]
        for c, hs in by_col.items():
            rs = np.array([r for r, _ in hs])
            w = np.array([self._w(L, h) for h in hs])
            have = spare[np.ix_(rs, band_cols)].T                  # (cols, k)
            have[band_cols == c] = False
            t = T[0, np.abs(band_cols - c)] + tt
            have[t > t_left] = False
            gain = have @ w
            if not gain.any():
                continue
            j = int(np.argmax(np.where(gain > 0, gain / t, -1)))
            pick = [i for i in np.nonzero(have[j])[0]][: self.max_tones]
            score = float(w[pick].sum() / t[j])
            if best is None or score > best[0]:
                s = int(band_cols[j])
                mv = GridMove(tuple(int(rs[i]) for i in pick), (s,), 0, c - s)
                best = (score, mv, {hs[i] for i in pick})
        return best


def mv_sources(mv: GridMove):
    return [(r, c) for r in mv.rows for c in mv.cols]


@register_op_planner("staged")
class StagedPlanner(OperationalPlanner):
    """`refill_lines`, then restocking with the time left: empty lane sites are
    refilled from the reservoir and the loading zone, and atoms are moved down
    through the reservoir toward the patches, lowest rows first. Moves inside the
    loading zone and the reservoir also run during the round.

    restock_lanes     : refill lane sites.
    restock_reservoir : move loading-zone atoms into the reservoir.
    """

    name = "staged"

    def __init__(self, data_weight: float = 3.0, max_tones: int = 16,
                 restock_lanes: bool = True, restock_reservoir: bool = True):
        self.refill = LineRefill(data_weight, max_tones)
        self.max_tones = max_tones
        self.restock_lanes = restock_lanes
        self.restock_reservoir = restock_reservoir

    def plan(self, view):
        budget = Budget(view)
        spare = view.spares()
        moves = self.refill.plan(view, budget, spare)
        L = view.layout
        free = ~view.occ & ~L.live
        for b, cols in enumerate(_band_masks(view)):
            if self.restock_lanes:
                self._fill(view, budget, b, cols, spare, free, L.slot == LANE,
                           np.isin(L.slot, (RESERVOIR, LOADING)), moves)
            if self.restock_reservoir:
                self._fill(view, budget, b, cols, spare, free, L.slot == RESERVOIR,
                           np.isin(L.slot, (RESERVOIR, LOADING)), moves, inside=True)
        return moves

    def _fill(self, view, budget, b, cols, spare, free, dest, src, moves, inside=False):
        """Straight downward tone-grid moves from rows of `src` to empty sites of
        `dest`. `inside`: the moves stay in the reservoir and loading zone (they may
        run during the round), and the lowest rows of `dest` are filled first."""
        T = view.durations
        tt = view.params.transfer_time
        H = view.layout.shape[0]
        need = dest & free & cols[None, :]
        rows = np.arange(H)
        while need.any():
            best = None
            t_left = max(budget.fg[b], budget.bg[b]) if inside else budget.fg[b]
            for r in np.unique(np.nonzero(need)[0])[::-1]:
                cs = np.nonzero(need[r])[0]
                have = spare[:, cs] & src[:, cs]
                t = T[np.abs(rows - r), 0] + tt
                have[(rows >= r) | (t > t_left)] = False
                gain = have.sum(1)
                if not gain.any():
                    continue
                s = int(np.argmax(np.where(gain > 0, gain / t, -1)))
                pick = np.nonzero(have[s])[0][: self.max_tones]
                score = len(pick) / t[s]
                if best is None or score > best[0]:
                    best = (score, GridMove((s,), tuple(int(cs[i]) for i in pick), r - s, 0))
                if inside:
                    break
            if best is None or not budget.take(best[1], b):
                return
            mv = best[1]
            moves.append(mv)
            for c in mv.cols:
                spare[mv.rows[0], c] = False
                free[mv.rows[0], c] = True
                need[mv.rows[0] + mv.dr, c] = False
                free[mv.rows[0] + mv.dr, c] = False
                # the delivered atom is a spare at its new place, but not for this round

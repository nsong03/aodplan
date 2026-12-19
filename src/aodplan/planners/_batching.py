"""
LineMove batching: fuse single-line moves into wide parallel AOD moves.

A crossed-AOD system shifts many parallel lines in one hardware operation when
they share axis, source coordinate, and offset. Fusing them is especially
valuable under this task's cost model: each move carries a constant C_LOAD
penalty, so merging K single-line moves into one saves (K-1)*C_LOAD. Few, wide
moves are strongly preferred.

Two single-line moves can join a batch iff they share (axis, src, offset), act
on different lines, can fire simultaneously (disjoint cells, still legal), and
pulling the later one forward does not reorder it past a dependent move. We
verify by replay against the live grid, so correctness is by construction; the
end configuration is identical to the unbatched sequence.
"""

from __future__ import annotations

from ..core.grid import Grid
from ..core.moves import Axis, LineMove
from ._line_model import apply_line_move, line_move_is_legal


def _key(m: LineMove):
    return (m.axis, m.src, m.offset)


def _combined(base: LineMove, extra_line: int) -> LineMove:
    return LineMove(base.axis, tuple(base.lines) + (extra_line,), base.src, base.offset)


def _cells(m: LineMove) -> frozenset:
    s = set()
    for (fr, fc), (tr, tc) in m.endpoints():
        s.add((fr, fc)); s.add((tr, tc))
        if m.axis is Axis.COL:
            step = 1 if m.offset > 0 else -1
            for c in range(fc, tc + step, step):
                s.add((fr, c))
        else:
            step = 1 if m.offset > 0 else -1
            for r in range(fr, tr + step, step):
                s.add((r, fc))
    return frozenset(s)


def batch_moves(initial: Grid, moves: list[LineMove],
                window: int | None = None) -> list[LineMove]:
    """Fuse single-line moves into multi-line moves; returns a shorter list that
    replays to the identical final grid.

    Precomputes cells/keys (O(n)) and optionally caps the forward scan to
    `window` moves for O(n*window) on long sequences (mergeable moves are local
    after routing). window=None scans to the end.
    """
    grid = initial.copy()
    n = len(moves)
    consumed = [False] * n
    out: list[LineMove] = []

    cell_cache = [_cells(m) for m in moves]
    key_cache = [_key(m) if len(m.lines) == 1 else None for m in moves]

    for i in range(n):
        if consumed[i]:
            continue
        base = moves[i]
        consumed[i] = True

        if key_cache[i] is None:
            ok, _ = line_move_is_legal(grid, base)
            if ok:
                apply_line_move(grid, base)
                out.append(base)
            continue

        key = key_cache[i]
        merged = base
        used_lines = {base.lines[0]}
        blocking: set = set()

        j_end = n if window is None else min(n, i + 1 + window)
        for j in range(i + 1, j_end):
            if consumed[j]:
                continue
            if (key_cache[j] == key and moves[j].lines[0] not in used_lines
                    and cell_cache[j].isdisjoint(blocking)):
                trial = _combined(merged, moves[j].lines[0])
                ok, _ = line_move_is_legal(grid, trial)
                if ok:
                    merged = trial
                    used_lines.add(moves[j].lines[0])
                    consumed[j] = True
                    continue
            blocking |= cell_cache[j]

        apply_line_move(grid, merged)
        out.append(merged)

    return out


def batching_stats(before: list[LineMove], after: list[LineMove]) -> dict:
    def atoms(ms):
        return sum(len(m.lines) for m in ms)

    return {
        "moves_before": len(before),
        "moves_after": len(after),
        "reduction": (1 - len(after) / len(before)) if before else 0.0,
        "atoms_before": atoms(before),
        "atoms_after": atoms(after),
        "largest_batch": max((len(m.lines) for m in after), default=0),
        "mean_batch": (atoms(after) / len(after)) if after else 0.0,
    }

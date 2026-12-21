"""The moves an AOD can make.

A pair of crossed AODs makes one tweezer wherever an active column tone meets an
active row tone. Moving the tones moves every tweezer together, so a single
operation always carries a whole grid of tweezers rigidly.

Our hardware rule is that the active tones form a gap-free band on each axis.
The moving tweezers are therefore a solid rectangle: :class:`RectMove`. It is the
only move the simulator executes.

:class:`LineMove` is the idealized move many published planners assume: one site
on each of an arbitrary set of rows (or columns), shifted together. When the set
has gaps the hardware cannot do it in one step, and :func:`legalize` turns it
into the equivalent rectangles.

:class:`ParallelMove` is the most general idealized move: any set of atoms, each
with its own destination, picked up and put down together. It is how many
published multi-tweezer algorithms describe one AOD operation (tones that move by
different amounts, or rows and columns that are not adjacent). :func:`legalize`
splits it into rigid rectangles, ordered so that no atom lands on one that has not
left yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Union

__all__ = ["Axis", "RectMove", "LineMove", "ParallelMove", "AnyMove", "legalize",
           "split_to_blocks", "split_parallel", "expand_to_block", "line_to_rect",
           "is_contiguous"]


class Axis(Enum):
    """Direction a :class:`LineMove` shifts its atoms."""

    ROW = "row"   # atoms change row (move vertically); a "line" is a column
    COL = "col"   # atoms change column (move horizontally); a "line" is a row


@dataclass(frozen=True)
class RectMove:
    """Pick up the ``M x N`` block of sites at ``(r0, c0)`` and shift it by ``(dr, dc)``.

    The block is a solid rectangle of tweezers: rows ``r0 .. r0+M-1`` and columns
    ``c0 .. c0+N-1``. Every site in it gets a tweezer, whether or not it holds an
    atom.

    The move follows an L-shaped path: first the column shift ``dc`` (one axis
    ramps), then the row shift ``dr`` (the other axis ramps). On each leg the
    tweezers ride half a lattice spacing off the static sites, so they pass between
    other atoms without touching them. Atoms are picked up once at the start and put
    down once at the end.
    """

    r0: int
    c0: int
    M: int
    N: int
    dr: int
    dc: int

    def __post_init__(self):
        if self.M < 1 or self.N < 1:
            raise ValueError(f"aperture must be at least 1x1, got {self.M}x{self.N}")

    @property
    def rows(self) -> range:
        """Source rows."""
        return range(self.r0, self.r0 + self.M)

    @property
    def cols(self) -> range:
        """Source columns."""
        return range(self.c0, self.c0 + self.N)

    @property
    def n_legs(self) -> int:
        """Number of straight legs in the L-path (0, 1 or 2)."""
        return int(self.dr != 0) + int(self.dc != 0)

    def legs(self) -> list[tuple[int, int]]:
        """Leg displacements in the order they are played: ``(0, dc)`` then ``(dr, 0)``."""
        out = []
        if self.dc != 0:
            out.append((0, self.dc))
        if self.dr != 0:
            out.append((self.dr, 0))
        return out

    def source_cells(self) -> list[tuple[int, int]]:
        """Every site of the aperture, row by row."""
        return [(r, c) for r in self.rows for c in self.cols]

    def waypoints(self, r: int, c: int) -> list[tuple[int, int]]:
        """Start, corner and end of the L-path for the tweezer that starts at ``(r, c)``."""
        pts = [(r, c), (r, c + self.dc), (r + self.dr, c + self.dc)]
        out = [pts[0]]
        for p in pts[1:]:
            if p != out[-1]:
                out.append(p)
        return out

    def __repr__(self) -> str:
        return (f"RectMove({self.M}x{self.N} at ({self.r0}, {self.c0}), "
                f"shift ({self.dr:+d}, {self.dc:+d}))")


@dataclass(frozen=True)
class LineMove:
    """Idealized move: shift site ``src`` of every line in ``lines`` by ``offset``.

    For ``axis == Axis.COL`` the lines are rows and each atom goes from
    ``(line, src)`` to ``(line, src + offset)``. For ``axis == Axis.ROW`` the lines
    are columns and each atom goes from ``(src, line)`` to ``(src + offset, line)``.

    The lines may be any set. If they have gaps, the move is not one hardware
    operation; use :func:`legalize`.
    """

    axis: Axis
    lines: tuple[int, ...]
    src: int
    offset: int

    def endpoints(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """``[((r, c) start, (r, c) end), ...]`` for each line."""
        if self.axis is Axis.COL:
            return [((ln, self.src), (ln, self.src + self.offset)) for ln in self.lines]
        return [((self.src, ln), (self.src + self.offset, ln)) for ln in self.lines]

    def __repr__(self) -> str:
        a = "COL" if self.axis is Axis.COL else "ROW"
        return f"LineMove({a}, lines={self.lines}, {self.src}->{self.src + self.offset})"


@dataclass(frozen=True)
class ParallelMove:
    """Idealized move: every atom ``src`` goes to its own ``dst``, all at once.

    ``pairs`` is a tuple of ``((r, c), (r2, c2))``. Published multi-tweezer
    algorithms often count one such operation as one move even when its atoms
    travel different distances or sit on rows and columns that are not adjacent.
    The hardware here moves only rigid, gap-free rectangles, so :func:`legalize`
    splits it (:func:`split_parallel`).
    """

    pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...]

    def __post_init__(self):
        pairs = tuple((tuple(map(int, a)), tuple(map(int, b))) for a, b in self.pairs
                      if tuple(a) != tuple(b))
        object.__setattr__(self, "pairs", pairs)

    @property
    def span(self) -> int:
        """Longest Manhattan distance any atom travels."""
        return max((abs(b[0] - a[0]) + abs(b[1] - a[1]) for a, b in self.pairs), default=0)

    @property
    def n_legs(self) -> int:
        """Legs of the longest atom's L-path (0, 1 or 2)."""
        best = max(self.pairs, key=lambda p: abs(p[1][0] - p[0][0]) + abs(p[1][1] - p[0][1]),
                   default=None)
        if best is None:
            return 0
        (r, c), (r2, c2) = best
        return int(r2 != r) + int(c2 != c)

    def __len__(self) -> int:
        return len(self.pairs)

    def __repr__(self) -> str:
        return f"ParallelMove({len(self.pairs)} atoms, longest {self.span})"


AnyMove = Union[RectMove, LineMove, ParallelMove]


# -- turning line moves into hardware moves -----------------------------------

def _runs(values: list[int]) -> list[list[int]]:
    """Split sorted integers into maximal runs of consecutive values."""
    out, run = [], [values[0]]
    for v in values[1:]:
        if v == run[-1] + 1:
            run.append(v)
        else:
            out.append(run)
            run = [v]
    out.append(run)
    return out


def _block(axis: Axis, run: list[int], src: int, offset: int) -> RectMove:
    lo, n = run[0], len(run)
    if axis is Axis.COL:              # lines are rows; atoms move along the row
        return RectMove(lo, src, n, 1, 0, offset)
    return RectMove(src, lo, 1, n, offset, 0)


def is_contiguous(mv: LineMove) -> bool:
    """True if ``mv.lines`` has no gaps, so ``mv`` is one hardware move."""
    ls = sorted(mv.lines)
    return bool(ls) and ls[-1] - ls[0] + 1 == len(ls)


def line_to_rect(mv: LineMove) -> RectMove:
    """The :class:`RectMove` equal to a gap-free line move."""
    if not is_contiguous(mv):
        raise ValueError(f"{mv} has gaps; use split_to_blocks or expand_to_block")
    return _block(mv.axis, sorted(mv.lines), mv.src, mv.offset)


def split_to_blocks(mv: LineMove) -> list[RectMove]:
    """One rectangle per gap-free run of lines.

    The same atoms reach the same places and nothing else is picked up, but each
    run is a separate move.
    """
    return [_block(mv.axis, run, mv.src, mv.offset) for run in _runs(sorted(mv.lines))]


def expand_to_block(mv: LineMove) -> RectMove:
    """One rectangle spanning all the lines, gaps included.

    One move instead of several, but it also picks up any atom sitting in the gaps.
    """
    ls = sorted(mv.lines)
    return _block(mv.axis, list(range(ls[0], ls[-1] + 1)), mv.src, mv.offset)


def split_parallel(mv: ParallelMove) -> list[RectMove]:
    """Rigid rectangles that carry out a :class:`ParallelMove`, in a safe order.

    Atoms that share a displacement and sit in a gap-free run of a row become one
    rectangle; identical runs on consecutive rows merge. The rectangles hold only
    atoms the move lists, so no empty tweezer is switched on. They are ordered so
    that a rectangle whose destination overlaps another's source goes after it;
    within that, the paper's order is kept. A cycle (two blocks that would swap)
    cannot be split this way; its blocks keep their listed order.
    """
    if not mv.pairs:
        return []
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for (r, c), (r2, c2) in mv.pairs:
        groups.setdefault((r2 - r, c2 - c), []).append((r, c))
    blocks: list[RectMove] = []
    for (dr, dc), srcs in groups.items():
        rows: dict[int, list[int]] = {}
        for r, c in srcs:
            rows.setdefault(r, []).append(c)
        runs = []                                   # (r, c0, n)
        for r in sorted(rows):
            cs = sorted(set(rows[r]))
            for run in _runs(cs):
                runs.append((r, run[0], len(run)))
        open_: dict[tuple[int, int], list[int]] = {}  # (c0, n) -> [r0, M]
        done = []
        for r, c0, n in runs:
            key = (c0, n)
            cur = open_.get(key)
            if cur is not None and cur[0] + cur[1] == r:
                cur[1] += 1
            else:
                if cur is not None:
                    done.append((cur[0], c0, cur[1], n))
                open_[key] = [r, 1]
        for (c0, n), (r0, m) in open_.items():
            done.append((r0, c0, m, n))
        for r0, c0, m, n in sorted(done):
            blocks.append(RectMove(r0, c0, m, n, dr, dc))
    return _order_blocks(blocks)


def _order_blocks(blocks: list[RectMove]) -> list[RectMove]:
    """Topological order: a block goes after every block whose source it lands on."""
    n = len(blocks)
    if n <= 1:
        return blocks
    owner: dict[tuple[int, int], int] = {}
    for i, b in enumerate(blocks):
        for cell in b.source_cells():
            owner[cell] = i
    after: list[set[int]] = [set() for _ in range(n)]   # i must wait for j
    for i, b in enumerate(blocks):
        for r, c in b.source_cells():
            j = owner.get((r + b.dr, c + b.dc))
            if j is not None and j != i:
                after[i].add(j)
    order, placed = [], [False] * n
    remaining = list(range(n))
    while remaining:
        progressed = False
        nxt = []
        for i in remaining:
            if all(placed[j] for j in after[i]):
                order.append(i)
                placed[i] = True
                progressed = True
            else:
                nxt.append(i)
        if not progressed:                           # a cycle: keep listed order
            order.append(nxt[0])
            placed[nxt[0]] = True
            nxt = nxt[1:]
        remaining = nxt
    return [blocks[i] for i in order]


def legalize(moves: Iterable[AnyMove], mode: str = "split") -> list[RectMove]:
    """Turn any mix of line and rectangle moves into hardware moves.

    Parameters
    ----------
    moves : iterable of RectMove or LineMove
    mode : {"split", "expand"}
        How to handle a line move with gaps (see :func:`split_to_blocks` and
        :func:`expand_to_block`). Rectangle moves pass through unchanged.
    """
    if mode not in ("split", "expand"):
        raise ValueError(f"mode must be 'split' or 'expand', got {mode!r}")
    out: list[RectMove] = []
    for mv in moves:
        if isinstance(mv, RectMove):
            out.append(mv)
        elif isinstance(mv, LineMove):
            out.extend(split_to_blocks(mv) if mode == "split" else [expand_to_block(mv)])
        elif isinstance(mv, ParallelMove):
            out.extend(split_parallel(mv))
        else:
            raise TypeError(f"not a move: {mv!r}")
    return out

"""Export plans to atommovr (optional; needs ``atommovr`` installed).

atommovr (Harle, Chen, Bao & Bernien, Quantum 10, 2177 (2026)) moves atoms one
lattice site per round. A :class:`~aodplan.core.moves.RectMove` becomes ``|dc|``
column rounds followed by ``|dr|`` row rounds over the same block of tweezers.

atommovr plays by different rules: carried atoms collide with any atom they pass
over (no fly-through), a moving empty tweezer picks up atoms it reaches, and an
empty tweezer landing on an atom does no harm. An aodplan plan therefore does
not, in general, succeed in atommovr. See ``docs/atommovr.md``.
"""

from __future__ import annotations

from typing import Iterable

from ..core.moves import RectMove, legalize

__all__ = ["to_atommovr_rounds"]


def to_atommovr_rounds(moves: Iterable, shape: tuple[int, int]) -> list[list]:
    """Convert a plan to atommovr's ``move_set`` (a list of rounds of ``Move`` objects).

    Line moves are legalized first. Tweezers that leave the array are kept for the
    round in which they leave and dropped afterwards.
    """
    try:
        from atommovr.utils.Move import Move
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("to_atommovr_rounds needs atommovr installed") from exc

    n_rows, n_cols = shape
    out: list[list] = []
    for mv in legalize(moves):
        assert isinstance(mv, RectMove)
        rows = [r for r in mv.rows if 0 <= r < n_rows]
        cols = [c for c in mv.cols if 0 <= c < n_cols]
        step = (mv.dc > 0) - (mv.dc < 0)
        for _ in range(abs(mv.dc)):
            if not rows or not cols:
                break
            out.append([Move(r, c, r, c + step) for r in rows for c in cols])
            cols = [c + step for c in cols if 0 <= c + step < n_cols]
        step = (mv.dr > 0) - (mv.dr < 0)
        for _ in range(abs(mv.dr)):
            if not rows or not cols:
                break
            out.append([Move(r, c, r + step, c) for r in rows for c in cols])
            rows = [r + step for r in rows if 0 <= r + step < n_rows]
    return out

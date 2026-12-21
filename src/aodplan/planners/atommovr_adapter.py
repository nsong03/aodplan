"""Planners that run the authors' own code from atommovr (optional dependency).

atommovr (Harle, Chen, Bao and Bernien, Quantum 10, 2177 (2026); MIT licence) is
the reference open-source implementation of Balance & Compact for AODs and of the
authors' Generalized Balance. Its plans are lists of rounds; each round moves every
listed atom by one site at once. Rounds in which no atom is newly picked up (every
move continues an atom that moved in the round before) belong to the same AOD
operation, so a run of such rounds becomes one
:class:`~aodplan.core.moves.ParallelMove` from where its atoms were picked up to
where they were put down. atommovr also lists the empty tweezers of each AOD grid;
they carry nothing, and here an empty tweezer that lands on an atom would evict it,
so only tweezers that carry an atom are kept.

Install atommovr from its repository to use them:
``pip install "atommovr @ git+https://github.com/bernienlab/atommovr"``.
"""

from __future__ import annotations

import numpy as np

from ..core.grid import Grid
from ..core.moves import ParallelMove
from ..core.target import Target

__all__ = ["rounds_to_parallel", "vala2005_bc", "harle2026_genbalance"]


def rounds_to_parallel(rounds, occ: np.ndarray | None = None) -> list[ParallelMove]:
    """atommovr rounds (lists of ``Move``) -> ParallelMoves, one per pick-up.

    With the initial occupancy `occ`, moves of empty tweezers are dropped.
    """
    occ = None if occ is None else np.array(occ, dtype=bool)
    out: list[ParallelMove] = []
    cur: dict[tuple[int, int], tuple[int, int]] | None = None   # position -> start
    last: set[tuple[int, int]] = set()

    def flush():
        if cur:
            pm = ParallelMove(tuple((s, p) for p, s in cur.items()))
            if pm.pairs:
                out.append(pm)

    for rnd in rounds:
        moves = [((m.from_row, m.from_col), (m.to_row, m.to_col)) for m in rnd
                 if (m.from_row, m.from_col) != (m.to_row, m.to_col)]
        if occ is not None:
            moves = [(a, b) for a, b in moves if occ[a]]
            for a, _ in moves:
                occ[a] = False
            for _, b in moves:
                occ[b] = True
        if not moves:
            continue
        if cur is not None and all(a in last for a, _ in moves):
            starts = {a: cur.pop(a) for a, _ in moves}
            for a, b in moves:
                cur[b] = starts[a]
        else:
            flush()
            cur = {b: a for a, b in moves}
        last = {b for _, b in moves}
    flush()
    return out


def _run(grid: Grid, target: Target, algo) -> list[ParallelMove]:
    try:
        from atommovr.utils.AtomArray import AtomArray
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "this planner runs atommovr's code; install it with pip install "
            "'atommovr @ git+https://github.com/bernienlab/atommovr'") from exc
    H, W = grid.shape
    arr = AtomArray([H, W])
    arr.matrix[:, :, 0] = grid.occ.astype(np.uint8)
    arr.target = target.mask.astype(np.uint8).reshape(H, W, 1)
    _final, rounds, _ok = algo.get_moves(arr)
    return rounds_to_parallel(rounds, grid.occ)


def vala2005_bc(grid: Grid, target: Target) -> list[ParallelMove]:
    """Balance & Compact (Vala et al., PRA 71, 032324 (2005); first proposed for
    an addressable optical lattice), as implemented for crossed AODs by atommovr
    (its BCv2 class): balance atoms between halves of the array recursively by
    parallel one-site shifts, then compact each line toward the target.
    Centred targets."""
    from atommovr.algorithms.single_species import BCv2

    return _run(grid, target, BCv2())


def harle2026_genbalance(grid: Grid, target: Target) -> list[ParallelMove]:
    """Generalized Balance (atommovr, Harle et al. 2026): alternating row-balance
    and column-balance passes. Described in the atommovr code, not in the paper."""
    from atommovr.algorithms.single_species import GeneralizedBalance

    return _run(grid, target, GeneralizedBalance())

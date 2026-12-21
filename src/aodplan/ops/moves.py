"""Sparse tone-grid moves: the moves an AOD pair actually makes.

Each AOD carries a set of RF tones; tweezers sit where a row tone meets a column
tone. With any set of rows R and any set of columns C, that is the product R x C,
not necessarily contiguous. A `GridMove` lifts every atom at R x C, shifts all
tweezers by (dr, dc), and sets them down. A planner that works next to live qubits
needs this: a contiguous rectangle over a patch would lift its ancillas along with
its data atoms.

Rules (the fast model's, extended to sparse grids):

* every atom under a tweezer is lifted;
* a tweezer that carries an atom and is set down on an atom that this move did not
  lift destroys both (two atoms in one trap);
* an empty tweezer set down on an atom hands it back to its trap, as at any
  drop-off: the atom stays;
* an atom carried off the array is lost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["GridMove", "MoveResult", "apply_grid_move"]


@dataclass(frozen=True)
class GridMove:
    """Tweezers at rows x cols, shifted by (dr, dc)."""

    rows: tuple[int, ...]
    cols: tuple[int, ...]
    dr: int
    dc: int

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(int(r) for r in self.rows))
        object.__setattr__(self, "cols", tuple(int(c) for c in self.cols))
        if not self.rows or not self.cols:
            raise ValueError("a GridMove needs at least one row and one column")

    @classmethod
    def single(cls, r: int, c: int, dr: int, dc: int) -> GridMove:
        return cls((r,), (c,), dr, dc)

    @classmethod
    def from_rect(cls, mv) -> GridMove:
        """A contiguous `RectMove` as a tone grid."""
        return cls(tuple(range(mv.r0, mv.r0 + mv.M)), tuple(range(mv.c0, mv.c0 + mv.N)),
                   mv.dr, mv.dc)

    @property
    def n_tweezers(self) -> int:
        return len(self.rows) * len(self.cols)

    @property
    def n_legs(self) -> int:
        return int(self.dr != 0) + int(self.dc != 0)

    @property
    def distance(self) -> int:
        return abs(self.dr) + abs(self.dc)

    def sources(self) -> tuple[np.ndarray, np.ndarray]:
        rr, cc = np.meshgrid(self.rows, self.cols, indexing="ij")
        return rr.ravel(), cc.ravel()

    @property
    def all_cols(self) -> tuple[int, ...]:
        """Columns the move touches, at the start and the end."""
        return tuple(sorted(set(self.cols) | {c + self.dc for c in self.cols}))


@dataclass
class MoveResult:
    """What a move did: where atoms were lifted from and set down, what was lost."""

    lifted: list
    landed: list
    lost_collision: list      # sites whose atom was destroyed on landing (both atoms)
    lost_offgrid: int


def apply_grid_move(occ: np.ndarray, mv: GridMove, keep=None) -> MoveResult:
    """Run `mv` on the occupancy `occ` in place.

    keep : optional boolean array, one entry per tweezer (row-major over rows x
           cols), False where the carried atom is lost in transit (sampled by the
           caller); None keeps every atom.
    """
    H, W = occ.shape
    rr, cc = mv.sources()
    carried = occ[rr, cc].copy()
    if keep is not None:
        survives = carried & np.asarray(keep, bool)
    else:
        survives = carried.copy()
    lifted = [(int(r), int(c)) for r, c, a in zip(rr, cc, carried, strict=True) if a]
    occ[rr, cc] = False
    tr, tc = rr + mv.dr, cc + mv.dc
    on = (tr >= 0) & (tr < H) & (tc >= 0) & (tc < W)
    lost_offgrid = int((survives & ~on).sum())
    landed, collisions = [], []
    for r, c, a, ok in zip(tr, tc, survives, on, strict=True):
        if not (ok and a):
            continue
        if occ[r, c]:                         # a resident that this move did not lift
            occ[r, c] = False
            collisions.append((int(r), int(c)))
        else:
            occ[r, c] = True
            landed.append((int(r), int(c)))
    return MoveResult(lifted, landed, collisions, lost_offgrid)

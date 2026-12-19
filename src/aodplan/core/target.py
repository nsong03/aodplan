"""Where the atoms should end up."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid

__all__ = ["Target"]

_ANCHORS = ("topleft", "top", "center", "bottom")


@dataclass(frozen=True, eq=False)
class Target:
    """A set of sites that must all hold an atom.

    Atoms outside the target are allowed; they are simply left where they are.

    Parameters
    ----------
    mask : array_like of bool, shape (n_rows, n_cols)
        True at every target site.
    """

    mask: np.ndarray

    def __post_init__(self):
        m = np.array(self.mask, dtype=bool)
        if m.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {m.shape}")
        if not m.any():
            raise ValueError("target has no sites")
        m.flags.writeable = False
        object.__setattr__(self, "mask", m)

    # -- construction --------------------------------------------------------

    @classmethod
    def block(cls, shape: tuple[int, int], rows: int, cols: int,
              anchor: str | tuple[int, int] = "bottom") -> Target:
        """A filled ``rows x cols`` rectangle inside an array of ``shape``.

        ``anchor`` places it: ``"bottom"`` (bottom edge, centred left to right),
        ``"top"``, ``"center"``, ``"topleft"``, or an explicit ``(r0, c0)``.
        """
        n_rows, n_cols = shape
        if rows > n_rows or cols > n_cols:
            raise ValueError(f"{rows}x{cols} block does not fit in {n_rows}x{n_cols}")
        if anchor == "topleft":
            r0, c0 = 0, 0
        elif anchor == "top":
            r0, c0 = 0, (n_cols - cols) // 2
        elif anchor == "center":
            r0, c0 = (n_rows - rows) // 2, (n_cols - cols) // 2
        elif anchor == "bottom":
            r0, c0 = n_rows - rows, (n_cols - cols) // 2
        elif isinstance(anchor, (tuple, list)) and len(anchor) == 2:
            r0, c0 = int(anchor[0]), int(anchor[1])
        else:
            raise ValueError(f"anchor must be one of {_ANCHORS} or (r0, c0), got {anchor!r}")
        mask = np.zeros(shape, dtype=bool)
        mask[r0:r0 + rows, c0:c0 + cols] = True
        if mask.sum() != rows * cols:
            raise ValueError(f"block at ({r0}, {c0}) runs off the array")
        return cls(mask)

    @classmethod
    def square(cls, shape: tuple[int, int], side: int,
               anchor: str | tuple[int, int] = "center") -> Target:
        """A ``side x side`` block (centred by default)."""
        return cls.block(shape, side, side, anchor)

    # -- properties ----------------------------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.mask.shape

    @property
    def n_required(self) -> int:
        """Number of target sites."""
        return int(self.mask.sum())

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """``(r0, c0, height, width)`` of the smallest box around the target."""
        rows = np.flatnonzero(self.mask.any(axis=1))
        cols = np.flatnonzero(self.mask.any(axis=0))
        return (int(rows[0]), int(cols[0]), int(rows[-1] - rows[0] + 1),
                int(cols[-1] - cols[0] + 1))

    @property
    def side(self) -> int:
        """The longer side of :attr:`bbox` (some planners cap searches with it)."""
        _, _, h, w = self.bbox
        return max(h, w)

    # -- checks against a grid -----------------------------------------------

    def is_feasible(self, grid: Grid) -> bool:
        """True if the grid holds at least as many atoms as there are target sites."""
        return grid.n_atoms >= self.n_required

    def n_filled(self, grid: Grid) -> int:
        """Number of target sites that hold an atom."""
        return int((grid.occ & self.mask).sum())

    def fill_fraction(self, grid: Grid) -> float:
        return self.n_filled(grid) / self.n_required

    def is_filled(self, grid: Grid) -> bool:
        return self.n_filled(grid) == self.n_required

    def __repr__(self) -> str:
        r0, c0, h, w = self.bbox
        solid = "block" if self.n_required == h * w else "region"
        return (f"Target({solid} of {self.n_required} sites, bbox {h}x{w} at ({r0}, {c0}), "
                f"in {self.shape[0]}x{self.shape[1]})")

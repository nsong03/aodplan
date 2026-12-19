"""Which tweezer sites hold an atom."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Grid"]


@dataclass
class Grid:
    """Occupancy of a rectangular tweezer array.

    ``occ[r, c]`` is True when site (row ``r``, column ``c``) holds an atom. Rows
    run top to bottom and columns left to right, as in an image of the array.

    Parameters
    ----------
    occ : array_like of bool, shape (n_rows, n_cols)
    """

    occ: np.ndarray

    def __post_init__(self):
        self.occ = np.asarray(self.occ, dtype=bool)
        if self.occ.ndim != 2:
            raise ValueError(f"Grid must be 2-D, got shape {self.occ.shape}")

    # -- construction --------------------------------------------------------

    @classmethod
    def random(cls, n_rows: int, n_cols: int, p: float = 0.6,
               seed: int | None = None) -> Grid:
        """Stochastic loading: each site holds an atom with probability ``p``."""
        rng = np.random.default_rng(seed)
        return cls(rng.random((n_rows, n_cols)) < p)

    @classmethod
    def empty(cls, n_rows: int, n_cols: int) -> Grid:
        """An array with no atoms."""
        return cls(np.zeros((n_rows, n_cols), dtype=bool))

    @classmethod
    def from_text(cls, text: str) -> Grid:
        """Build a grid from a picture: ``#`` or ``o`` is an atom, ``.`` is empty.

        Examples
        --------
        >>> Grid.from_text('''
        ... #.#
        ... .##
        ... ''').n_atoms
        4
        """
        rows = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("all rows must have the same length")
        return cls(np.array([[ch in "#o" for ch in r] for r in rows]))

    # -- properties ----------------------------------------------------------

    @property
    def n_rows(self) -> int:
        return self.occ.shape[0]

    @property
    def n_cols(self) -> int:
        return self.occ.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.occ.shape

    @property
    def n_atoms(self) -> int:
        return int(self.occ.sum())

    def copy(self) -> Grid:
        return Grid(self.occ.copy())

    def is_occupied(self, r: int, c: int) -> bool:
        return bool(self.occ[r, c])

    def to_text(self) -> str:
        """The inverse of :meth:`from_text`."""
        return "\n".join("".join("#" if v else "." for v in row) for row in self.occ)

    def __repr__(self) -> str:
        fill = self.n_atoms / self.occ.size if self.occ.size else 0.0
        return f"Grid({self.n_rows}x{self.n_cols}, {self.n_atoms} atoms, {fill:.0%} filled)"

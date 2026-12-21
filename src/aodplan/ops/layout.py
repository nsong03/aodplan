"""Where everything sits in an error-corrected machine.

The array is split into three zones, top to bottom:

* **loading zone**: fresh atoms arrive here at random (extraction from a lattice
  reservoir, `MachineParams.reload_every` and `load_p`);
* **reservoir**: spare atoms waiting to be used;
* **computation zone**: surface-code patches, one per logical qubit, separated by
  one-site gaps. The gap rows and columns (and any columns left over at the right)
  are *lanes*: spare atoms parked there are a few sites from every patch.

A distance-d rotated surface-code patch occupies (2d + 1) x (2d + 1) sites. In patch
coordinates the d x d data atoms sit at odd rows and odd columns, the d^2 - 1
ancillas at even rows and even columns (the (d - 1)^2 bulk stabilizers and 2(d - 1)
weight-two boundary stabilizers), and the sites at odd rows and even columns stay
empty: a transversal gate parks the data atoms of another patch there, one site
from their partners.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

__all__ = ["EMPTY", "DATA", "ANCILLA", "LANE", "RESERVOIR", "LOADING", "SLOT_NAMES", "Patch",
           "MachineLayout"]

EMPTY, DATA, ANCILLA, LANE, RESERVOIR, LOADING = 0, 1, 2, 3, 4, 5
SLOT_NAMES = {EMPTY: "empty", DATA: "data", ANCILLA: "ancilla", LANE: "lane",
              RESERVOIR: "reservoir", LOADING: "loading"}
LIVE = (DATA, ANCILLA)
SPARE = (LANE, RESERVOIR, LOADING)


@dataclass(frozen=True)
class Patch:
    """One logical qubit: a distance-d patch with its top-left corner at (r0, c0)."""

    index: int
    r0: int
    c0: int
    d: int

    @property
    def size(self) -> int:
        return 2 * self.d + 1

    @property
    def data_rows(self) -> tuple[int, ...]:
        return tuple(self.r0 + 2 * i + 1 for i in range(self.d))

    @property
    def data_cols(self) -> tuple[int, ...]:
        return tuple(self.c0 + 2 * j + 1 for j in range(self.d))

    def ancilla_sites(self) -> list[tuple[int, int]]:
        d, out = self.d, []
        for i in range(d - 1):
            for j in range(d - 1):
                out.append((2 * i + 2, 2 * j + 2))
        for j in range(d - 1):
            if j % 2 == 0:
                out.append((0, 2 * j + 2))          # top boundary
            else:
                out.append((2 * d, 2 * j + 2))      # bottom boundary
        for i in range(d - 1):
            if i % 2 == 1:
                out.append((2 * i + 2, 0))          # left boundary
            else:
                out.append((2 * i + 2, 2 * d))      # right boundary
        return [(self.r0 + a, self.c0 + b) for a, b in out]


class MachineLayout:
    """Slots of every site: which role an atom there plays.

    shape   : (rows, cols) of the array.
    slot    : int array of slot codes (`EMPTY`, `DATA`, `ANCILLA`, `LANE`,
              `RESERVOIR`, `LOADING`).
    patch   : index of the patch each site belongs to (-1 outside patches).
    patches : the `Patch` objects, row by row.
    bands   : column range of each AOD band (one per group of patch columns).
    """

    def __init__(self, shape, slot, patch, patches, bands, zones):
        self.shape = tuple(shape)
        self.slot = slot
        self.patch = patch
        self.patches = patches
        self.bands = bands
        self.zones = zones

    @classmethod
    def standard(cls, d: int = 11, rows: int = 100, cols: int = 100, loading_rows: int = 10,
                 reservoir_rows: int = 18, n_patches: int | None = None, gap: int = 1,
                 bands: int = 4) -> MachineLayout:
        """Loading zone, reservoir and a grid of patches filling the rest.

        n_patches limits the number of patches (row by row); the rest of the
        computation zone becomes lanes. `bands` groups the patch columns into
        that many AOD bands (it must divide the number of patch columns).
        """
        H, W = rows, cols
        slot = np.full((H, W), EMPTY, np.int8)
        patch = np.full((H, W), -1, np.int16)
        top = loading_rows + reservoir_rows
        slot[:loading_rows] = LOADING
        slot[loading_rows:top] = RESERVOIR
        slot[top:] = LANE
        pitch = 2 * d + 1 + gap
        n_rows, n_cols = (H - top + gap) // pitch, (W + gap) // pitch
        if n_rows < 1 or n_cols < 1:
            raise ValueError("array too small for one patch")
        patches = []
        for pr in range(n_rows):
            for pc in range(n_cols):
                if n_patches is not None and len(patches) >= n_patches:
                    break
                p = Patch(len(patches), top + pr * pitch, pc * pitch, d)
                patches.append(p)
                win = (slice(p.r0, p.r0 + p.size), slice(p.c0, p.c0 + p.size))
                slot[win] = EMPTY
                patch[win] = p.index
                rr = np.array(p.data_rows)
                cc = np.array(p.data_cols)
                slot[np.ix_(rr, cc)] = DATA
                for r, c in p.ancilla_sites():
                    slot[r, c] = ANCILLA
        if n_cols % bands:
            raise ValueError(f"bands ({bands}) must divide the {n_cols} patch columns")
        per = n_cols // bands
        edges = [b * per * pitch for b in range(bands)] + [W]
        band_ranges = [(edges[b], edges[b + 1]) for b in range(bands)]
        zones = {"loading": (0, loading_rows), "reservoir": (loading_rows, top),
                 "computation": (top, H)}
        return cls((H, W), slot, patch, patches, band_ranges, zones)

    # -- queries --------------------------------------------------------------------

    def mask(self, *slots) -> np.ndarray:
        return np.isin(self.slot, slots)

    @cached_property
    def live(self) -> np.ndarray:
        """Sites that must hold an atom: data and ancilla slots."""
        return self.mask(*LIVE)

    @cached_property
    def spare_slots(self) -> np.ndarray:
        """Sites where spare atoms may wait: lanes, reservoir, loading zone."""
        return self.mask(*SPARE)

    def band_of(self, cols) -> np.ndarray:
        cols = np.asarray(cols)
        out = np.zeros(cols.shape, int)
        for b, (lo, hi) in enumerate(self.bands):
            out[(cols >= lo) & (cols < hi)] = b
        return out

    def interleave_shift(self, a: int, b: int) -> tuple[int, int]:
        """Shift that puts patch a's data atoms on empty sites next to patch b's.

        Patches side by side: one column to the right of each of b's data atoms, a
        one-leg move. One above the other: one row below each, also one leg. Any
        other pair: one column to the right (two legs)."""
        pa, pb = self.patches[a], self.patches[b]
        dr, dc = pb.r0 - pa.r0, pb.c0 - pa.c0
        if dc == 0 and dr != 0:
            return dr + 1, 0
        return dr, dc + 1

    def neighbor_pairs(self) -> list[tuple[int, int]]:
        """Pairs of patches next to each other (same patch row or column, adjacent)."""
        pos = {(p.r0, p.c0): p.index for p in self.patches}
        rows = sorted({p.r0 for p in self.patches})
        cols = sorted({p.c0 for p in self.patches})
        out = []
        for p in self.patches:
            i, j = rows.index(p.r0), cols.index(p.c0)
            if j + 1 < len(cols) and (p.r0, cols[j + 1]) in pos:
                out.append((p.index, pos[(p.r0, cols[j + 1])]))
            if i + 1 < len(rows) and (rows[i + 1], p.c0) in pos:
                out.append((p.index, pos[(rows[i + 1], p.c0)]))
        return out

    def counts(self) -> dict:
        return {SLOT_NAMES[k]: int((self.slot == k).sum()) for k in SLOT_NAMES}

    def __repr__(self) -> str:
        d = self.patches[0].d if self.patches else 0
        c = self.counts()
        return (f"MachineLayout({self.shape[0]}x{self.shape[1]}, {len(self.patches)} patches "
                f"of d={d}: {c['data']} data + {c['ancilla']} ancilla slots, {c['lane']} lane, "
                f"{c['reservoir']} reservoir, {c['loading']} loading sites)")

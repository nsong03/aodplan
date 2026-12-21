"""How long a move takes and how often it drops an atom, from the physics referee.

`scripts/build_transport_table.py` runs the physics referee's `SurvivalScheduler` on
L-path moves through the lattice for leg lengths of 0 to 96 sites and stores, for
each, a duration and the survival measured there (`transport_default.json`).
`TransportTable` interpolates in it, so the operational referee times thousands of
moves per second with durations measured by the full Monte Carlo, without running it
for each move.

A running machine moves next to live qubits, so the table prefers durations at which
the Monte Carlo sees no transport loss (at most one atom of 384); the loss left there
is below what the Monte Carlo resolves, so it is a hardware parameter
(`MachineParams.transport_survival`) and the table adds none (`excess_loss` is 0).
Where the loss-free duration is much longer than a nearly loss-free one (long moves,
which cross many lattice sites at speeds that heat the atom), the table takes the
faster one and keeps its measured loss: the choice minimises duration + 50 ms x loss.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

__all__ = ["TransportTable", "default_table"]


class TransportTable:
    """Duration and survival of an L-path move with legs |dr| and |dc| (in sites)."""

    def __init__(self, grid, duration, loss, meta=None):
        self.grid = np.asarray(grid, float)
        self._dur = np.asarray(duration, float)
        self._loss = np.asarray(loss, float)
        self.meta = meta or {}

    @classmethod
    def from_json(cls, data: dict) -> TransportTable:
        grid = data["grid"]
        n = len(grid)
        idx = {g: i for i, g in enumerate(grid)}
        dur = np.zeros((n, n))
        loss = np.zeros((n, n))
        for e in data["entries"]:
            i, j = idx[e["a"]], idx[e["b"]]
            plateau = e.get("plateau", e["survival"] >= data.get("target", 1.0))
            for a, b in ((i, j), (j, i)):
                dur[a, b] = e["duration"]
                loss[a, b] = 0.0 if plateau else 1.0 - e["survival"]
        meta = {k: v for k, v in data.items() if k != "entries"}
        return cls(grid, dur, loss, meta)

    def _interp(self, table, dr, dc):
        a = np.minimum(np.abs(np.asarray(dr, float)), self.grid[-1])
        b = np.minimum(np.abs(np.asarray(dc, float)), self.grid[-1])
        ia = np.clip(np.searchsorted(self.grid, a, side="right") - 1, 0, len(self.grid) - 2)
        ib = np.clip(np.searchsorted(self.grid, b, side="right") - 1, 0, len(self.grid) - 2)
        ta = (a - self.grid[ia]) / (self.grid[ia + 1] - self.grid[ia])
        tb = (b - self.grid[ib]) / (self.grid[ib + 1] - self.grid[ib])
        return ((1 - ta) * (1 - tb) * table[ia, ib] + ta * (1 - tb) * table[ia + 1, ib]
                + (1 - ta) * tb * table[ia, ib + 1] + ta * tb * table[ia + 1, ib + 1])

    def duration(self, dr, dc):
        """Transport time of the move (s), without the handoffs."""
        return self._interp(self._dur, dr, dc)

    def excess_loss(self, dr, dc):
        """Transport loss the Monte Carlo measures beyond the plateau (0 on it)."""
        return np.clip(self._interp(self._loss, dr, dc), 0.0, 1.0)

    def survival(self, dr, dc, plateau_survival: float = 1.0):
        """Probability that a carried atom survives the transport."""
        return plateau_survival * (1.0 - self.excess_loss(dr, dc))

    def matrix(self, H: int, W: int) -> np.ndarray:
        """durations[|dr|, |dc|] for every shift on an H x W array (s)."""
        a, b = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        return self.duration(a, b)


@lru_cache(maxsize=1)
def default_table() -> TransportTable:
    """The table measured with the default physics (`transport_default.json`)."""
    path = resources.files("aodplan.ops") / "transport_default.json"
    return TransportTable.from_json(json.loads(path.read_text()))

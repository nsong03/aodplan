"""The gate schedule: how often logical gates move whole patches of atoms.

No algorithm is compiled or simulated here. For the atoms, what matters is how many
patches there are and how often a gate moves one, so the workload is a random
schedule: at the start of every logical time step (one step = d rounds), a few
transversal CNOTs between random pairs of neighboring patches.

`circuit_size(n)` gives a scale for the number of patches and the length of a run:
the leading-order cost of Beauregard's modular-exponentiation circuit for an n-bit
modulus (Gidney and Ekera 2021, Table 1): 2n + 3 logical qubits and a measurement
depth of 144 n^3 lg n. It sets the default 12 patches (11 plus one for the
magic-state supply) and the 202,752-round reference length at d = 11.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log2

import numpy as np

__all__ = ["circuit_size", "GateWorkload"]


def circuit_size(n_bits: int) -> dict:
    """Leading-order cost of Beauregard's circuit for an n-bit modulus."""
    lg = log2(n_bits)
    return {"n_bits": n_bits, "logical_qubits": 2 * n_bits + 3,
            "toffolis": int(round(576 * n_bits ** 3 * lg ** 2)),
            "measurement_depth": int(round(144 * n_bits ** 3 * lg))}


@dataclass(frozen=True)
class GateWorkload:
    """A random schedule of transversal CNOTs between neighboring patches.

    n_bits         : sets the number of patches and the reference length through
                     `circuit_size`.
    cnots_per_step : transversal CNOTs at the start of each logical step.
    magic_patch    : add one patch for the magic-state supply.
    """

    n_bits: int = 4
    cnots_per_step: int = 1
    magic_patch: bool = True

    @property
    def resources(self) -> dict:
        return circuit_size(self.n_bits)

    @property
    def n_patches(self) -> int:
        return self.resources["logical_qubits"] + int(self.magic_patch)

    def rounds(self, d: int) -> int:
        """Surface-code rounds of the reference length: one logical step is d rounds."""
        return self.resources["measurement_depth"] * d

    def step(self, rng: np.random.Generator, pairs=None) -> list[tuple[int, int]]:
        """(source, target) patch pairs for one logical step, disjoint.

        pairs : the pairs a gate may join (`MachineLayout.neighbor_pairs()`); None:
                any two patches."""
        if pairs is None:
            n = self.n_patches
            pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        out, used = [], set()
        for i in rng.permutation(len(pairs)):
            a, b = pairs[i]
            if a in used or b in used:
                continue
            if rng.random() < 0.5:
                a, b = b, a
            out.append((int(a), int(b)))
            used |= {a, b}
            if len(out) == self.cnots_per_step:
                break
        return out

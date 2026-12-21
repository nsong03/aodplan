"""What the machine computes: a Shor-style schedule of logical gates.

Running Shor's algorithm in full would need a compiler from the circuit to
surface-code operations. For the atoms, what matters is how many logical qubits
there are, how long the run lasts, and how often logical gates move patches. So
the workload keeps the size of the real problem and replaces the gate order by a
random schedule with the same density:

* `shor_resources(n)`: logical qubits, Toffoli count and measurement depth of
  Beauregard's circuit for an n-bit modulus, from the leading terms in Gidney and
  Ekera (2021), Table 1: 2n + 3 qubits, 576 n^3 lg^2 n Toffolis (plus T/2), and a
  measurement depth of 144 n^3 lg n. For n = 4 (factoring 15) the leading terms
  overestimate, so treat them as the scale of the run.
* `ShorWorkload`: at the start of every logical time step (one step = d rounds), a
  few transversal CNOTs between random pairs of neighboring patches (a compiler
  places the partners of a gate next to each other). One extra patch stands in for
  the magic-state supply, so T gates show up as CNOTs with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log2

import numpy as np

__all__ = ["shor_resources", "ShorWorkload"]


def shor_resources(n_bits: int) -> dict:
    """Leading-order cost of Beauregard's circuit for an n-bit modulus."""
    lg = log2(n_bits)
    return {"n_bits": n_bits, "logical_qubits": 2 * n_bits + 3,
            "toffolis": int(round(576 * n_bits ** 3 * lg ** 2)),
            "measurement_depth": int(round(144 * n_bits ** 3 * lg))}


@dataclass(frozen=True)
class ShorWorkload:
    """A random schedule with the size of Shor's algorithm for an n-bit modulus.

    n_bits         : size of the modulus (4 factors 15, 5 factors 21).
    cnots_per_step : transversal CNOTs at the start of each logical step.
    magic_patch    : add one patch for the magic-state supply.
    """

    n_bits: int = 4
    cnots_per_step: int = 1
    magic_patch: bool = True

    @property
    def resources(self) -> dict:
        return shor_resources(self.n_bits)

    @property
    def n_patches(self) -> int:
        return self.resources["logical_qubits"] + int(self.magic_patch)

    def rounds(self, d: int) -> int:
        """Surface-code rounds of the whole run: one logical step is d rounds."""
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

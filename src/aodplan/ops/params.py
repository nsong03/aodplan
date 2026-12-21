"""Parameters of a running error-corrected machine: hardware presets and the code model.

Two hardware presets, both per surface-code round:

* `TODAY`: numbers measured on neutral-atom machines in 2024-2025.
* `PROJECTED`: the same machine with the 3-5x lower physical error that Bluvstein
  et al. (2025) estimate is within reach, and faster rounds.

Sources (see docs/operation.md for the full list):

* Bluvstein et al., Nature 649, 39 (2025), arXiv:2506.20661: 4.45 ms per surface-code
  round (2.57 ms of it moving ancillas between zones), CZ fidelity 99.6%, about 1%
  ancilla loss per round from transfers and moves, 0.24% loss per loss-resolved
  readout, coherence 1-2 s, error budget of a Rydberg CZ (0.11% from Rydberg decay),
  at least 80% of leakage ending as atom loss, a further 3-5x error reduction
  estimated to be within reach.
* Chiu et al., Nature 646, 1075 (2025), arXiv:2506.20660: 300,000 atoms per second
  extracted into tweezers from lattice reservoirs (each extraction < 2 ms, a fresh
  reservoir every 150 ms), vacuum lifetime over 150 s, T2 of 1.1-1.3 s during
  continuous operation.
* Manetsch et al., arXiv:2403.12021: 22.9 min vacuum lifetime, T2 = 12.6 s with
  dynamical decoupling, four AOD regions planned for a 6,000-atom machine.
* Gidney and Ekera, Quantum 5, 433 (2021): logical error per round of about
  10^-ceil(d/2 + 1) at p = 1e-3, i.e. 0.1 (p / 1%)^((d+1)/2).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = ["MachineParams", "TODAY", "PROJECTED", "CodeModel"]


@dataclass(frozen=True)
class MachineParams:
    """Hardware of an error-corrected neutral-atom machine, per surface-code round.

    qec_round          : fixed time of one round of stabilizer measurement (gates,
                         ancilla motion and readout) (s).
    refill_window      : AOD time available after each round to replace lost atoms
                         before the next round starts (s). None: the machine waits
                         for the planner, and longer refills make rounds longer.
    pauli_error        : physical error per qubit per round, before the idling that
                         refills add.
    loss_data          : probability that a data atom is lost in one round.
    loss_ancilla       : the same for an ancilla (it is also measured every round).
    t2                 : coherence time; idling for t adds an error t / t2 (s).
    vacuum_lifetime    : background-gas lifetime of every atom (s).
    transfer_survival  : survival of one handoff between a static trap and a moving
                         tweezer (two per move).
    transport_survival : survival of a carried atom on a move at a duration where the
                         physics referee measures no transport loss (the loss there is
                         below its Monte Carlo resolution); see `TransportTable`.
    transfer_time      : time of the two handoffs of a move (s).
    detect             : probability that a lost data atom is detected in the round it
                         happens (loss-detection units); ancillas are read out every
                         round with loss-resolved imaging, so their losses always are.
    background         : moves that stay inside the loading zone and the reservoir may
                         also run during the round (the AODs are free then, and those
                         moves pass over no qubit).
    reload_every       : rounds between extractions of fresh atoms into the loading
                         zone.
    load_p             : probability that an empty loading-zone site gets an atom in
                         one extraction.
    aod_regions        : independent AOD pairs, each serving one band of patch
                         columns; moves in different bands run in parallel, and a
                         move may not leave its band.
    """

    name: str
    qec_round: float
    refill_window: float | None
    pauli_error: float
    loss_data: float
    loss_ancilla: float
    t2: float
    vacuum_lifetime: float
    transfer_survival: float = 0.999
    transport_survival: float = 0.9995
    transfer_time: float = 15e-6
    detect: float = 1.0
    background: bool = True
    reload_every: int = 5
    load_p: float = 0.5
    aod_regions: int = 4

    def replace(self, **changes) -> MachineParams:
        return replace(self, **changes)

    def loss_per_round(self, slot_loss: float, round_time: float) -> float:
        """Per-round loss of an atom: its own channel plus vacuum over the round."""
        return 1.0 - (1.0 - slot_loss) * np.exp(-round_time / self.vacuum_lifetime)


# Per CZ gate, about 0.1% of the atoms are lost: the Rydberg-decay part of the CZ
# error budget (0.11%), most of which ends as loss. A surface-code round has four
# CZ gates per qubit; ancillas also move between zones (about 1% loss per round in
# Bluvstein et al.) and are read out (0.24%). Handoff and transport survival are
# Manetsch et al.'s 99.81% (AOD to SLM) and 99.953% (610 um in 1.6 ms).
TODAY = MachineParams(
    name="today", qec_round=4.45e-3, refill_window=1.0e-3, pauli_error=5e-3,
    loss_data=4 * 1e-3, loss_ancilla=4 * 1e-3 + 1e-2 + 2.4e-3, t2=1.2, vacuum_lifetime=150.0,
    transfer_survival=0.998, transport_survival=0.9995)

# Three to five times lower error and loss, rounds of 1 ms, the 22.9 min vacuum
# lifetime and 12.6 s T2 of Manetsch et al., and handoffs at 99.95%. Ancillas stay in
# place (the layout interleaves them with the data), so they lose no atoms to zone
# moves; they are still read out every round (0.1% loss per readout).
PROJECTED = MachineParams(
    name="projected", qec_round=1.0e-3, refill_window=1.0e-3, pauli_error=1e-3,
    loss_data=4 * 3e-4, loss_ancilla=4 * 3e-4 + 1e-3, t2=12.6, vacuum_lifetime=1370.0,
    transfer_survival=0.9995, transport_survival=0.9999)


@dataclass(frozen=True)
class CodeModel:
    """Logical error of a distance-d surface-code patch per round.

    p_L = prefactor (p / threshold) ** ((d_eff + 1) / 2), the usual fit (0.1 and 1%
    give Gidney and Ekera's 10^-ceil(d/2+1) at p = 1e-3). Missing atoms shorten the
    effective distance: d_eff = d - (missing data atoms) - (missing ancillas) / 2.
    That is a conservative proxy (a missing data atom on a shortest logical operator
    shortens it by one; elsewhere a decoder with superstabilizers loses less).

    The losses of `MachineParams.loss_data` and `loss_ancilla` are part of the
    physical error p. Extra erasures (atoms destroyed by moves, data atoms lost in a
    transversal gate) count as missing atoms in the round they happen in.
    """

    distance: int = 11
    threshold: float = 0.01
    prefactor: float = 0.1

    def logical_error(self, p, missing_data=0, missing_ancilla=0):
        d_eff = np.maximum(self.distance - np.asarray(missing_data)
                           - 0.5 * np.asarray(missing_ancilla), 0.0)
        p = np.minimum(np.asarray(p, float), self.threshold)
        return np.minimum(self.prefactor * (p / self.threshold) ** ((d_eff + 1) / 2), 0.5)

    def distance_for(self, p: float, patch_rounds, budget: float = 0.5) -> int | None:
        """Smallest odd distance whose summed logical error over `patch_rounds`
        patch-rounds stays below `budget`. `patch_rounds` may be a function of the
        distance (a run takes more rounds at larger d). None if none up to 51 does."""
        for d in range(3, 53, 2):
            n = patch_rounds(d) if callable(patch_rounds) else patch_rounds
            code = CodeModel(d, self.threshold, self.prefactor)
            if float(code.logical_error(p)) * n <= budget:
                return d
        return None

"""The operational referee: a machine running error correction, round after round.

Each surface-code round:

1. **Losses.** Every atom may be lost: data and ancilla atoms with their per-round
   probabilities (`MachineParams.loss_data`, `loss_ancilla`), every atom to the
   vacuum over the round.
2. **Logical gates.** At the start of each logical step (every d rounds) the
   workload's transversal CNOTs move the data atoms of a patch next to those of a
   neighboring patch and back. Every planner pays the same for these.
3. **Detection.** Ancilla losses are seen at readout; data losses with probability
   `detect` (an undetected loss is found in a later round).
4. **Refill.** The planner sees the occupancy and the detected holes and returns
   `GridMove`s. The referee times each move with the transport table, runs each AOD
   band's moves one after the other within the refill window (moves that stay in
   the loading zone and the reservoir may use the next round's time instead), skips
   moves that do not fit, refuses moves that would lift a qubit, leave their band
   or set an atom down on an empty site inside a patch, and samples handoff and
   transport losses.
5. **Reload.** Every `reload_every` rounds, fresh atoms appear in the loading zone.

The logical error of each patch in a round follows `CodeModel` from the atoms that
are missing when the round starts (holes left open by the last refill), the idle
time that gates and refills add to the round, and the extra erasures: live atoms
destroyed by moves and data atoms lost in transversal gates. A run extrapolates the
mean logical error per round to the length of the whole algorithm: its success
probability, its duration and the expected time to a correct answer.

Random streams: losses, detection, reloads, the gate schedule and the initial
filling each have their own stream, drawn the same way whatever the planner does,
so planners compared on one seed face the same losses (common random numbers).
Move losses have a stream of their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import ANCILLA, DATA, EMPTY, LANE, LOADING, RESERVOIR, SPARE, MachineLayout
from .moves import GridMove, apply_grid_move
from .params import PROJECTED, CodeModel, MachineParams
from .transport import TransportTable, default_table
from .workload import ShorWorkload

__all__ = ["OpView", "OperationalPlanner", "Machine", "RunResult"]


class OpView:
    """What a planner sees after a round: occupancy, holes, and how long moves take.

    occ        : believed occupancy (an undetected loss still looks occupied).
    holes      : (k, 2) array of detected holes in data and ancilla slots, data first.
    layout     : the `MachineLayout`.
    params     : the `MachineParams`.
    window     : AOD time per band for this refill (s), or None (no limit).
    background : AOD time per band during the next round, for moves that stay in
                 the loading zone and the reservoir (s); 0 if not allowed.
    gates      : the transversal gates of this round, as (source, target) patches.
    round      : number of the round.
    """

    def __init__(self, occ, holes, layout, params, table, durations, window, background,
                 gates, rnd):
        self.occ = occ
        self.holes = holes
        self.layout = layout
        self.params = params
        self.table = table
        self.durations = durations
        self.window = window
        self.background = background
        self.gates = gates
        self.round = rnd
        self._top = layout.zones["computation"][0]

    def spares(self, slots=SPARE) -> np.ndarray:
        """Occupied sites in the given spare slots (default: lanes, reservoir, loading)."""
        return self.occ & np.isin(self.layout.slot, slots)

    def move_time(self, mv: GridMove) -> float:
        """Duration of a move, handoffs included (s)."""
        return float(self.durations[abs(mv.dr), abs(mv.dc)]) + self.params.transfer_time

    def move_survival(self, mv: GridMove) -> float:
        """Probability that an atom carried by the move arrives."""
        P = self.params
        return P.transfer_survival ** 2 * float(self.table.survival(mv.dr, mv.dc,
                                                                   P.transport_survival))

    def band(self, mv: GridMove) -> int | None:
        """The AOD band a move runs in, or None if it leaves its band."""
        b = set(self.layout.band_of(mv.all_cols).tolist())
        return b.pop() if len(b) == 1 else None

    def is_background(self, mv: GridMove) -> bool:
        """True if the move stays inside the loading zone and the reservoir."""
        return max(max(mv.rows), max(mv.rows) + mv.dr) < self._top


class OperationalPlanner:
    """Base class: `plan(view)` returns the refill moves for one round, in order."""

    name = "operational_planner"

    def plan(self, view: OpView) -> list[GridMove]:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r}>"


@dataclass
class RunResult:
    """Per-round record of one run, and its summary."""

    planner: str
    d: int
    n_patches: int
    workload_rounds: int
    warmup: int
    rounds: dict = field(repr=False)

    def _tail(self, key):
        return np.asarray(self.rounds[key])[self.warmup:]

    def summary(self) -> dict:
        t = self._tail("time")
        lam = self._tail("logical_error")
        det = self._tail("holes_data") + self._tail("holes_ancilla")
        left = self._tail("left_data") + self._tail("left_ancilla")
        lost = self._tail("lost")
        moves = self._tail("moves")
        n_full = self.workload_rounds
        lam_mean = float(lam.mean())
        success = float(np.exp(-lam_mean * n_full))
        wall = float(t.mean() * n_full)
        return {
            "rounds": len(t), "round_ms": 1e3 * float(t.mean()),
            "round_ms_p95": 1e3 * float(np.percentile(t, 95)),
            "losses_per_round": float(lost.mean()),
            "holes_seen": float(det.mean()),
            "unfilled_data": float(self._tail("left_data").mean()),
            "unfilled_ancilla": float(self._tail("left_ancilla").mean()),
            "filled_fraction": float(1 - left.sum() / max(det.sum(), 1)),
            "moves_per_round": float(moves.mean()),
            "atoms_per_move": float(self._tail("delivered").sum() / max(moves.sum(), 1)),
            "skipped_moves": float(self._tail("skipped").mean()),
            "invalid_moves": int(self._tail("invalid").sum()),
            "live_destroyed": int(self._tail("live_destroyed").sum()),
            "lost_in_moves": float(self._tail("lost_in_moves").mean()),
            "spares_min": int(self._tail("spares").min()),
            "spares_end": int(self._tail("spares")[-1]),
            "logical_error_per_round": lam_mean,
            "algorithm_rounds": n_full, "success": success, "wall_s": wall,
            "tts_s": wall / success if success > 0 else float("inf"),
        }


class Machine:
    """A surface-code machine with a layout, hardware parameters and a workload.

    layout   : `MachineLayout` (default: `MachineLayout.standard`, d = code distance).
    params   : `MachineParams` (default `PROJECTED`).
    code     : `CodeModel`; its distance must match the layout's patches.
    workload : `ShorWorkload` (default: Shor for a 4-bit modulus).
    table    : `TransportTable` (default: measured with the default physics).
    start    : initial filling of (lanes, reservoir, loading zone).
    """

    def __init__(self, layout: MachineLayout | None = None, params: MachineParams = PROJECTED,
                 code: CodeModel | None = None, workload: ShorWorkload | None = None,
                 table: TransportTable | None = None, start=(1.0, 0.6, 0.5)):
        self.workload = workload or ShorWorkload()
        self.code = code or CodeModel(11)
        self.layout = layout or MachineLayout.standard(d=self.code.distance,
                                                       n_patches=self.workload.n_patches,
                                                       bands=params.aod_regions)
        if self.layout.patches[0].d != self.code.distance:
            raise ValueError("layout patches and CodeModel have different distances")
        self.params = params
        self.table = table or default_table()
        self.durations = self.table.matrix(*self.layout.shape)
        self.start = start

    def initial_state(self, rng) -> np.ndarray:
        L = self.layout
        occ = L.live.copy()
        for slot, p in zip((LANE, RESERVOIR, LOADING), self.start, strict=True):
            m = L.slot == slot
            occ[m] = rng.random(int(m.sum())) < p
        return occ

    def run(self, planner, rounds: int = 1000, seed: int = 0, warmup: int = 0) -> RunResult:
        """Run `rounds` surface-code rounds with `planner` (an `OperationalPlanner`
        or a spec, see `ops.get_op_planner`). Rounds before `warmup` are left out
        of the summary."""
        from .planners import get_op_planner

        planner = get_op_planner(planner)
        L, P, code = self.layout, self.params, self.code
        H, W = L.shape
        streams = np.random.SeedSequence(seed).spawn(6)
        s_loss, s_move, s_load, s_work, s_init, s_det = (np.random.default_rng(x)
                                                         for x in streams)
        occ = self.initial_state(s_init)
        undetected = np.zeros((H, W), bool)
        slot, live, patch_id = L.slot, L.live, L.patch
        n_p = len(L.patches)
        is_data, is_anc = slot == DATA, slot == ANCILLA
        spare_slots = np.isin(slot, SPARE)
        slot_loss = np.where(is_data, P.loss_data, np.where(is_anc, P.loss_ancilla, 0.0))
        n_bands = len(L.bands)
        rec = {k: [] for k in ("time", "logical_error", "lost", "holes_data", "holes_ancilla",
                               "open_data", "open_ancilla", "left_data", "left_ancilla",
                               "moves", "delivered", "skipped", "invalid", "live_destroyed",
                               "lost_in_moves", "spares", "spares_near", "refill_time")}
        near = np.isin(slot, (LANE,))
        last_round = P.qec_round + (P.refill_window or 0.0)
        steps: list = []
        pairs = L.neighbor_pairs()
        for k in range(rounds):
            # holes open at the start of the round shorten the code distance
            miss = live & ~occ
            md = np.bincount(patch_id[miss & is_data], minlength=n_p)
            ma = np.bincount(patch_id[miss & is_anc], minlength=n_p)
            # 1. losses (own stream: the same field for every planner)
            p_site = 1.0 - (1.0 - slot_loss) * np.exp(-last_round / P.vacuum_lifetime)
            lost = occ & (s_loss.random((H, W)) < p_site)
            occ &= ~lost
            seen = (s_det.random((H, W)) < P.detect) | is_anc
            undetected |= lost & is_data & ~seen
            undetected &= ~(seen & ~lost)              # earlier losses found this round
            undetected &= ~occ
            t_round = P.qec_round
            extra_d = np.zeros(n_p)                    # erasures beyond the loss budget
            extra_a = np.zeros(n_p)
            lost_moves = 0
            # 2. logical gates at the start of each logical step
            gates = []
            if k % code.distance == 0:
                steps = self.workload.step(s_work, pairs)
                gates = steps
                for a, b in steps:
                    t, erased, lm = self._transversal(occ, a, b, s_move)
                    t_round += t
                    lost_moves += lm
                    extra_d += erased
            # 3. holes the planner knows about
            holes_mask = live & ~occ & ~undetected
            hd, ha = int((holes_mask & is_data).sum()), int((holes_mask & is_anc).sum())
            holes = np.argwhere(holes_mask)
            order = np.argsort(~is_data[holes[:, 0], holes[:, 1]], kind="stable")
            bg = P.qec_round if P.background else 0.0
            view = OpView(occ | undetected, holes[order], L, P, self.table, self.durations,
                          P.refill_window, bg, list(gates), k)
            moves = planner.plan(view)
            # 4. run the moves band by band within the window (and the round)
            fg_cap = np.inf if P.refill_window is None else P.refill_window
            fg_used = np.zeros(n_bands)
            bg_left = np.full(n_bands, bg)
            n_exec = n_skip = n_inv = delivered = destroyed = 0
            for mv in moves:
                b = view.band(mv)
                rr, cc = mv.sources()
                if (b is None or rr.min() < 0 or cc.min() < 0 or rr.max() >= H
                        or cc.max() >= W or (occ[rr, cc] & live[rr, cc]).any()
                        or self._parks_in_patch(occ, rr, cc, mv)):
                    n_inv += 1                         # leaves its band or the array,
                    continue                           # lifts a qubit, or parks in a patch
                t = view.move_time(mv)
                if view.is_background(mv) and bg_left[b] + 1e-12 >= t:
                    bg_left[b] -= t
                elif fg_used[b] + t <= fg_cap + 1e-12:
                    fg_used[b] += t
                else:
                    n_skip += 1
                    continue
                keep = s_move.random(len(rr)) < view.move_survival(mv)
                lost_moves += int((occ[rr, cc] & ~keep).sum())
                res = apply_grid_move(occ, mv, keep)
                n_exec += 1
                delivered += sum(1 for x in res.landed if live[x])
                for x in res.lost_collision:
                    if live[x]:
                        destroyed += 1
                        (extra_d if is_data[x] else extra_a)[patch_id[x]] += 1
            busy = float(fg_used.max(initial=0.0))
            t_round += busy if P.refill_window is None else P.refill_window
            # logical error of this round: open holes and extra erasures, idling
            p_eff = P.pauli_error + (t_round - P.qec_round) / P.t2
            lam = float(code.logical_error(p_eff, md + extra_d, ma + extra_a).sum())
            # 5. reload
            if P.reload_every and k % P.reload_every == 0:
                fresh = s_load.random((H, W)) < P.load_p     # same field for every planner
                occ |= fresh & (slot == LOADING)
            left = live & ~occ
            rec["time"].append(t_round)
            rec["logical_error"].append(lam)
            rec["lost"].append(int((lost & live).sum()))
            rec["holes_data"].append(hd)
            rec["holes_ancilla"].append(ha)
            rec["open_data"].append(int(md.sum()))
            rec["open_ancilla"].append(int(ma.sum()))
            rec["left_data"].append(int((left & is_data).sum()))
            rec["left_ancilla"].append(int((left & is_anc).sum()))
            rec["moves"].append(n_exec)
            rec["delivered"].append(delivered)
            rec["skipped"].append(n_skip)
            rec["invalid"].append(n_inv)
            rec["live_destroyed"].append(destroyed)
            rec["lost_in_moves"].append(lost_moves)
            rec["spares"].append(int((occ & spare_slots).sum()))
            rec["spares_near"].append(int((occ & near).sum()))
            rec["refill_time"].append(busy)
            last_round = t_round
        name = getattr(planner, "name", str(planner))
        return RunResult(name, code.distance, n_p, self.workload.rounds(code.distance), warmup,
                         rec)

    def _parks_in_patch(self, occ, rr, cc, mv) -> bool:
        """True if the move would set an atom down on an empty site inside a patch.

        Those sites are reserved for the data atoms of a gate partner, and an atom
        parked there would sit inside the Rydberg blockade range of the qubits
        around it. Atoms may cross patches in transit, and may land on holes."""
        H, W = self.layout.shape
        carried = occ[rr, cc]
        tr, tc = rr[carried] + mv.dr, cc[carried] + mv.dc
        on = (tr >= 0) & (tr < H) & (tc >= 0) & (tc < W)
        tr, tc = tr[on], tc[on]
        return bool(((self.layout.patch[tr, tc] >= 0) & (self.layout.slot[tr, tc] == EMPTY)).any())

    def _transversal(self, occ, a, b, rng):
        """Move patch a's data atoms next to patch b's and back (a transversal CNOT).

        Returns (time, data atoms of each patch erased, atoms lost in transit)."""
        L, P = self.layout, self.params
        pa = L.patches[a]
        dr, dc = L.interleave_shift(a, b)
        out = GridMove(pa.data_rows, pa.data_cols, dr, dc)
        back = GridMove(tuple(r + dr for r in pa.data_rows), tuple(c + dc for c in pa.data_cols),
                        -dr, -dc)
        t, lost = 0.0, 0
        erased = np.zeros(len(L.patches))
        surv = P.transfer_survival ** 2 * float(self.table.survival(dr, dc, P.transport_survival))
        for mv in (out, back):
            rr, cc = mv.sources()
            keep = rng.random(len(rr)) < surv
            dropped = int((occ[rr, cc] & ~keep).sum())
            lost += dropped
            erased[a] += dropped
            res = apply_grid_move(occ, mv, keep)
            for x in res.lost_collision:            # an atom parked where it lands
                erased[a] += 1
                if L.slot[x] == DATA:
                    erased[L.patch[x]] += 1
            t += float(self.table.duration(dr, dc)) + P.transfer_time
        return t, erased, lost

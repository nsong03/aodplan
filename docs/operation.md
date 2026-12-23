# Operation: replacing lost atoms while a computation runs

aodplan has two benchmarks.

| | Preparation | Operational |
|---|---|---|
| question | how fast can an array be filled? | can a running machine be kept supplied? |
| state | a random loading | a computation in progress, losing atoms every round |
| moves | contiguous rectangles (`RectMove`) | sparse tone grids (`GridMove`) next to live qubits |
| time | the planner's total time | a fixed window after each round, per AOD band |
| referee | fast model, or the physics referee | `aodplan.ops.Machine`, timed by the physics referee's transport table |
| cost | time plus defects (`Benchmark`, `PhysicsBenchmark`) | qubit sites still empty after the refills, per round |
| code | `aodplan.benchmark`, `aodplan.env` | `aodplan.ops` |

No quantum algorithm or decoder is simulated: logical gates are a random schedule,
and the logical error is a scaling formula. Tutorials 17-19 walk through the model, a
long run and the benchmark. This page lists the model, its parameters and their sources, and the
assumptions.

## The machine

`MachineLayout.standard()`: a 100 x 100 array (10,000 sites).

* **Loading zone**, rows 0-9: fresh atoms arrive every `reload_every` rounds, each
  empty site filled with probability `load_p` (extraction from a lattice reservoir, as
  in Chiu et al. 2025).
* **Reservoir**, rows 10-27: spare atoms.
* **Computation zone**, rows 28-99: 3 x 4 rotated surface-code patches of distance
  d = 11, each (2d + 1) x (2d + 1) = 23 x 23 sites, one site apart. Data atoms sit at
  odd rows and columns, ancillas at even rows and columns (the (d - 1)^2 bulk
  stabilizers and 2(d - 1) weight-two boundary stabilizers), 241 atoms per patch.
  The sites at odd rows and even columns stay empty: a transversal CNOT parks the
  data atoms of a neighboring patch there.
* **Lanes**: the gap rows and columns between patches, and the columns at the right,
  hold spares a few sites from every qubit (852 sites).
* **Bands**: four AOD pairs, each serving the columns of one patch column (Manetsch et
  al. plan four AOD regions). Bands run in parallel; a move may not leave its band.

The 12 patches hold 2,892 live atoms. With the spares,
the machine holds about 6,000 atoms on 10,000 sites.

## A round

1. **Losses**: data and ancilla atoms with their per-round probabilities, every atom
   to the vacuum.
2. **Logical gates**: every d rounds (one logical step), the workload's transversal
   CNOTs move the data atoms of a patch onto the empty sites next to a neighbor's
   (one leg) and back. The same for every planner.
3. **Detection**: ancilla losses are seen at readout (loss-resolved imaging); data
   losses with probability `detect` (loss-detection units, Perrin et al. 2025).
4. **Refill**: the planner returns `GridMove`s. Each band runs its moves one after the
   other within `refill_window`; moves that stay in the loading zone and the reservoir
   may instead use the next round's time (`background`), when the AODs are idle and
   the moves pass over no qubit. Moves that do not fit are skipped. Moves are refused
   if they would lift a live qubit, leave their band, or set an atom down on an empty
   site inside a patch: those sites are reserved for the data atoms of a gate
   partner, and an atom parked there would sit inside the Rydberg blockade range of
   the qubits around it. Atoms may cross patches in transit and land on holes.
5. **Reload** of the loading zone.

### Moves

A `GridMove(rows, cols, dr, dc)` is the product of a set of row tones and a set of
column tones: tweezers at every (r, c) in rows x cols, shifted by (dr, dc). It lifts
every atom there. A tweezer that brings an atom onto an occupied site destroys both;
an empty tweezer set down on an atom hands it back to its trap; atoms carried off the
array are lost. A move takes the transport table's duration plus `transfer_time`, and
each carried atom survives with `transfer_survival`^2 x `transport_survival` x (1 -
the table's excess loss).

### The transport table

`scripts/build_transport_table.py` runs the physics referee's `SurvivalScheduler`
(tutorials 11-13) on L-path moves with leg lengths of 0-96 sites. Each survival
curve is refined to 384 Monte Carlo atoms wherever it may be high. Survival of at
least 0.997 (at most one atom lost of 384) counts as loss-free: the loss left there is
below the Monte Carlo's resolution and is the hardware's `transport_survival`. The
table keeps, per pair of legs, the duration that minimises duration + 50 ms x
(measured loss, or 0 if loss-free): loss-free unless a nearly loss-free duration is
much faster, as for long moves, which cross many lattice sites at speeds that heat
the atom. One-leg moves of up to 48 sites take 0.1-0.4 ms; most two-leg moves of more
than a few sites take 0.5-1.1 ms, some up to 3 ms. Rebuild the table after changing
the physics.

### Logical error

`CodeModel`: a distance-d patch fails in a round with probability
p_L = 0.1 (p / 1%)^((d_eff + 1)/2), the usual fit (Gidney and Ekera's
10^-ceil(d/2+1) at p = 0.1%), with

* p = `pauli_error` + (time the round spent on gates and refills) / T2;
* d_eff = d - (missing data atoms) - (missing ancillas) / 2, counting the holes open
  when the round starts and the extra erasures of the round (live atoms destroyed by
  moves, data atoms lost in a transversal gate).

The per-round losses themselves are part of p (they are part of the measured gate
errors). The d_eff rule is a conservative proxy: a missing data atom on a shortest
logical operator shortens it by one, but a decoder that knows where the atom is
missing (superstabilizers) loses less elsewhere.

### Grading

After a warmup, a run reports two means per round:

    cost     = qubit sites (data + ancilla) still empty after the refills
    failures = logical error from `CodeModel`, summed over patches, x N

N = 202,752 rounds is a fixed reference length (below). It only sets the scale of
`failures`: well below 1 is good, far above 1 means the machine cannot be kept running.

## The workload: random logical gates

We do not compile or simulate a quantum algorithm. The number of patches and the
reference length are taken from a published resource estimate, to have a realistic scale.

Beauregard's circuit for an n-bit modulus needs 2n + 3 logical qubits and a
measurement depth of 144 n^3 lg n (leading terms of Table 1 in Gidney and Ekera 2021);
the leading terms overestimate a circuit this small, so treat them as its scale. For
n = 4: 11 logical qubits and 18,432 logical steps. One more patch stands in for the
magic-state supply. A step is d rounds, so the reference length is 18,432 x 11 =
202,752 rounds at d = 11.

`GateWorkload` draws a random
schedule: one transversal CNOT per logical step, between two neighboring patches (a
compiler places the partners of a gate next to each other). The atoms see what
matters: how many qubits, for how long, and how often whole patches move.

Distance: at p = 0.1% the summed failures over 12 patches and the whole run fall below
0.5 at d = 11 (0.24 with no missing atoms and no waiting). At p = 0.2% it takes
d = 17; at today's 0.5%, d = 41.

## Parameters

Two presets, per surface-code round.

| | `TODAY` | `PROJECTED` |
|---|---|---|
| round (fixed: gates, readout) | 4.45 ms | 1 ms |
| refill window per band | 1 ms | 1 ms |
| physical error p | 0.5% | 0.1% |
| data loss per round | 0.4% | 0.12% |
| ancilla loss per round | 1.64% | 0.22% |
| T2 | 1.2 s | 12.6 s |
| vacuum lifetime | 150 s | 1,370 s |
| handoff survival | 99.8% | 99.95% |
| transport survival (loss-free durations) | 99.95% | 99.99% |
| detection of data losses | 100% | 100% |
| reload | every 5 rounds, 50% | every 5 rounds, 50% |

Where the numbers come from:

* Round time, ancilla motion and loss, readout: [Bluvstein et al., Nature 649, 39
  (2025)](https://doi.org/10.1038/s41586-025-09848-5). A surface-code round of
  4.45 ms, 2.57 ms of it moving ancillas between zones; about 1% ancilla loss per
  round from transfers and moves; 0.24% loss per loss-resolved readout; CZ fidelity
  99.6%, with 0.11% of the CZ error from Rydberg decay, most of which ends as loss;
  coherence 1-2 s; a further 3-5x reduction of error estimated to be within reach.
  The article has a publisher correction (10.1038/s41586-026-10108-3) that we could
  not open; check the numbers against the corrected version.
* CZ fidelity in parallel: [Evered et al., Nature 622, 268
  (2023)](https://doi.org/10.1038/s41586-023-06481-y), 99.5% on 60 atoms.
* Continuous reloading: [Chiu et al., Nature 646, 1075
  (2025)](https://doi.org/10.1038/s41586-025-09596-6). A 3,000-qubit array kept
  running for over two hours; 300,000 atoms per second extracted into tweezers from
  lattice reservoirs; vacuum lifetime over 150 s; T2 about 1.1-1.3 s during
  operation.
* Large arrays and moves: [Manetsch et al., Nature 647, 60
  (2025)](https://doi.org/10.1038/s41586-025-09641-4). 6,100 atoms in 11,998 sites;
  vacuum lifetime 22.9 min; T2 = 12.6 s with dynamical decoupling; 99.81% survival of
  an AOD-to-SLM handoff; 99.953% for a 610 um move in 1.6 ms; four AOD regions
  planned.
* Erasures: [Wu et al., Nat. Commun. 13, 4657
  (2022)](https://doi.org/10.1038/s41467-022-32094-6), a surface-code threshold of
  4.15% for erasures against 0.937% for Pauli errors.
* Loss detection: [Perrin et al., Quantum 9, 1884
  (2025)](https://doi.org/10.22331/q-2025-10-13-1884).
* Resources and the logical-error fit: [Gidney and Ekera, Quantum 5, 433
  (2021)](https://doi.org/10.22331/q-2021-04-15-433).

Per round, data atoms see four CZ gates at about 0.1% loss each (0.4% today, 0.12%
projected); ancillas add readout (0.24% today, 0.1% projected) and, today, the 1% of
zone moves. The projected machine keeps ancillas in place, so it has no zone-move
loss.

## Assumptions

* Ancillas stay in place, interleaved with the data; only refills and transversal
  gates move atoms in the computation zone.
* All losses of the round happen before the refill; holes refilled after the round
  in which they appear cost nothing beyond their share of p.
* Every loss is detected at once unless `detect` < 1 (ancillas: always).
* A moving tweezer may pass over occupied sites (as in the Preparation fast model);
  only where it is set down matters.
* Moves in the reservoir and loading zone may run during the round; nothing in the
  computation zone moves then.
* The schedule of logical gates is random, with the size of the real algorithm; the
  logical error is the fit above, not a decoder.

## Planners

| name | what it does |
|---|---|
| `idle` | nothing (holes stay open) |
| `refill_nearest` | each hole, data first, from the nearest spare in its band, one atom per move |
| `refill_lines` | straight tone-grid moves that fill several holes in a row or column, the most holes per second first; single moves for the rest |
| `staged` | `refill_lines`, then restocks the lanes from the reservoir and moves atoms down through the reservoir with the time left and during the round |
| `relay` | refills as a multiple-choice knapsack over each band's window (holes valued by the drop in their patch's logical error, a few candidate spares each, lines of holes as one move); restocks the most valuable spare sites with collision-free column shifts and lane-row fills; moves atoms down the reservoir during the round |

Write your own as a function `plan(view, **params) -> list[GridMove]` or a subclass
of `OperationalPlanner`, and run it by spec: `"my_ops.py:my_plan(k=3)"`. The `OpView`
gives the believed occupancy, the detected holes (data first), the layout, the
parameters, the durations and the window; `Budget(view)` keeps track of each band's
time. Tutorial 19 writes one.

## Bounds

What no planner can beat on this machine (Tutorial 20):

* **Refill work.** With every spare site stocked, the fastest refill of a qubit is
  the shortest move from any spare site in its band: 0.13 ms next to a lane, up to
  0.41 ms in the middle of a patch, 0.27 ms on average. Weighted by loss rates, each
  band faces about 1.2 holes and 0.33 ms of refill work per round. Below a window of
  about 0.33 ms no planner that fills one hole per move keeps up, even with free
  restocking.
* **Error.** If every hole were refilled before the next round, the expected
  failures would be those of the physical error plus idling (window and gates):
  0.396 at 1 ms, 0.355 at 0.75 ms, 0.324 at 0.55 ms, 0.317 at 0.5 ms. This leaves
  out data atoms lost in gates, which every planner pays, so it is a strict bound.

## Running the benchmark

```python
from aodplan import ops
from aodplan.benchmark import compare

table = ops.OperationalBenchmark(["refill_lines", "staged", "my_ops.py:my_plan"],
                                 "refill_1000us", n_shots=4).run()
compare(table, baseline="staged", metric="failures")
```

or `python scripts/operate.py --planners refill_lines staged --task refill_750us`.

Tasks (`ops.OPERATIONAL_TASKS`):

* `refill_1000us`: the projected machine with a 1 ms refill window, 2,000 rounds per shot
  (the first 200 are warmup);
* `refill_750us`: the same with a 0.75 ms window, so shorter rounds if the planner
  keeps up;
* `refill_550us`: a 0.55 ms window, where only a planner that packs refills and
  restocks cheaply keeps up;
* `refill_today`: today's machine, 400 rounds, for reference: losses outpace any
  refill, and the error is too high for d = 11.

Results are in [results.md](results.md#operational).

# aodplan

A test bench for atom-rearrangement algorithms with crossed acousto-optic deflectors
(AODs), graded by simulated physics.

![net_fly filling the 50 x 200 storage zone](tutorials/figures/net_fly_storage_zone.gif)

## The problem

A neutral-atom quantum computer keeps its qubits in single atoms held by optical
tweezers. Each tweezer catches an atom only about half the time. So before every
computation we image the array, plan a set of moves, and shuffle the atoms into a
defect-free target with moving tweezers made by a pair of crossed AODs.

Crossed AODs are not a set of independent hands:

* Each moving tweezer sits where an RF tone on one axis meets a tone on the other,
  so the tweezers form a rigid rectangle.
* Every chirped tone also acts as a lens. A moving tweezer is astigmatic and rises
  out of the focal plane.
* Its path through the lattice passes static traps and the atoms in them.

How an algorithm copes with all this decides how long rearrangement takes and how
many atoms survive it.

## Two referees

**Fast model** (v1, `aodplan.simulate`). Moves are solid rectangles, transit is free
(fly-through), landings have rule-based outcomes, and the time and cost come from
formulas ([docs/rules.md](docs/rules.md)). It runs in milliseconds, so use it for
quick algorithm tests.

**Physics referee** (v2, `aodplan.env`). It grades a planner by what happens to the
atoms ([docs/physics.md](docs/physics.md)):

1. load the array at random and image it;
2. plan with any planner;
3. schedule each move's path and duration, the one with the lowest expected cost on
   that move's measured survival curve;
4. compile RF tones, storing only frequencies and phases;
5. simulate every carried atom in the moving, astigmatic tweezer (Monte Carlo
   kernels, cached), plus static-atom kicks, captures, collisions, handoffs and
   vacuum loss, sampling every loss;
6. image again and re-plan for the next feedback round;
7. grade: fill, losses by cause, time, temperature, cost.

## Two benchmarks

**Preparation**: how fast can a planner fill an array from a random loading? Graded
by either referee above (`Benchmark`, `PhysicsBenchmark`).

**Operational** (`aodplan.ops`): can a planner keep a running machine supplied? A
10,000-site machine runs Shor's algorithm for 15 on 12 surface-code patches of
distance 11 and loses about five atoms per round. After each 1 ms round the planner
has a fixed window of AOD time per band to move spares into the holes with sparse
tone grids, without touching a live qubit. Losses, gates, refills and reloads are
simulated round by round, moves are timed by the physics referee's transport table,
and the logical error per round is extrapolated to the 202,752 rounds of the
algorithm: the cost is the expected time to a correct answer. Parameters come from
recent experiments (Bluvstein et al. 2025, Chiu et al. 2025, Manetsch et al. 2025):
see [docs/operation.md](docs/operation.md).

```python
from aodplan import ops
run = ops.Machine().run("staged", rounds=2000, warmup=200)
run.summary()["tts_s"]          # expected seconds to a correct answer of Shor for 15
```

## Install

```bash
git clone https://github.com/nsong03/aodplan
cd aodplan
pip install -e ".[tutorials]"     # ".[dev]" for tests, ".[cnn]" to train networks
```

Python 3.10 or later. The core needs only numpy and scipy.

## Quick start

```python
import aodplan as ap
from aodplan.env import Environment

grid = ap.Grid.random(12, 16, p=0.6, seed=0)
target = ap.Target.block(grid.shape, rows=5, cols=10, anchor="center")
planner = ap.get_planner("net_fly")

print(ap.simulate(grid, target, planner.solve(grid, target)))   # fast model
print(Environment().run(grid, target, planner, seed=1))         # physics referee
```

Any planner, including one in a file of your own (`"my_planners.py:fn"`), can be
checked with `ap.check_planner`, tested under both referees, benchmarked with
`Benchmark` (fast model) or `PhysicsBenchmark` (physics), and distilled into a CNN.
See [Adding a planner](#adding-a-planner).

## What the physics says about crossed AODs

Defaults follow Lu, Song *et al.*, [Optica Quantum 4, 241 (2026)](https://doi.org/10.1364/opticaq.583554): 87Rb, 808 nm, U0 = h·20 MHz,
w0 = 1.1 µm, F = 6.5 mm, v = 650 m/s.

* **Chirps are lenses.** Each axis's focus shifts by (F/v) × tweezer speed: here
  10 µm per m/s, against a 4.7 µm Rayleigh range.
* **A crossed pair of two AODs.** Ramping one AOD shifts only its own axis's focus:
  astigmatism plus defocus. Ramping both at the same rate (a diagonal move) shifts
  both foci together: the tweezer rises out of the plane a little, with no
  astigmatism. Ramping them in opposite directions gives pure astigmatism.
* **Reach diagonal targets diagonally.** Going to a site 30 µm away in both x and y,
  driving both AODs at once keeps every atom in 150 µs. The L-path (one axis, then
  the other) needs 300 µs (Tutorial 11's grid of durations; 140 and 270 µs on a
  10 µs grid).
* **Which is gentler depends on the distance.** At equal path length and duration,
  long moves (60 µm and more) survive far better when both AODs are ramped: 120 µm
  in 200 µs keeps every atom, against none when one AOD is ramped. One ramped AOD
  makes defocus and astigmatism together, and it is the combination that loses
  atoms; either part alone is survivable. Short fast moves lasting about one axial
  trap period (70 µs) are the exception: there, dragging the atom along the beam
  heats it, and the in-plane diagonal is gentler.
* **Turn the array 45 degrees** (`Lattice(angle=45)`) and lattice rows run along the
  clean diagonal. A 20-site move along a row in 250 µs then keeps 98% of the atoms,
  against 44% in an aligned array. The catch: a lattice rectangle is no longer a
  tone grid (a row of 4 atoms needs 16 tweezers), so atoms move one at a time.
  Planners that move few atoms at a time gain 1.4 to 2.8 ms of motion per shot;
  those built on wide parallel moves lose.
* **Straight paths need shallow static traps.** Clean diagonal lanes pass 1.06 µm
  from sites. Static traps as deep as the moving tweezer pull atoms out of them.
* **The physical speed limit** is two and a half to almost four times slower than
  the fast model's time law, and moving faster loses atoms and forces extra rounds.
* **Ramp shape.** Because the lens grows with speed, a frequency ramp with a lower
  peak speed than minimum jerk (cubic, cosine) keeps every atom 5 to 15% sooner,
  despite its jump in acceleration (`make_path(..., profile=...)`).

## What the RF drive needs

* **Phases.** Schroeder phases hold the peak-to-average power ratio of N tones near
  5.6 dB; iterative clipping (`rf.correction.optimize_phases`) gets 4.2 to 4.7 dB and
  weaker ghosts. Because every tone of an axis is swept together, phases chosen at
  rest stay good through the move.
* **Amplitudes.** Across a 30 MHz band (about 80 sites at 371 kHz per site) the
  diffraction efficiency varies by tens of percent. Camera feedback on each AOD's
  amplitudes (`feedback_equalize`) removes all of the non-uniformity that is a
  product of a row and a column factor, and no more (`separable_floor`).
* **Continuity.** A jump in an RF phase crosses the beam in the AOD's aperture time
  (4.7 µs, about half a radial trap period) and swings the tweezer sideways: one
  jump of π/2 heats atoms from 15 µK to about 290 µK. The tone programs here are
  phase-continuous; an AWG sequence must carry its phases over too.

## Planners

| Name | Idea |
|---|---|
| `flow_fly` | each step, the move that lowers an estimate of the work left the most per unit cost; also slides holes toward the reservoir, and prices carried target atoms |
| `net_fly` | each step, the move with the most target gain per unit cost; holey apertures and lossy moves allowed |
| `rect_fly_hybrid`, `rect_fly_fast` | fly the largest solid block of atoms into the largest hole |
| `assignment` | minimum-distance atom-to-site matching, routed and batched |
| `compression`, `psca`, `parallel_sweep` | column and row compression and sweeps |
| `wang2023_tetris`, `zhang2025_pcfa`, `li2025_ppm` | reimplementations of published planners |
| 19 more published algorithms (2.5) | one tweezer: `barredo2016`, `ohl_de_mello2019`, `schymik2020_*` (3), `sheng2021_asa`, `sheng2021_hca`, `elsabeh2023_aro`; several: `endres2016`, `ebadi2021`, `cimring2023_redrec`, `afiouni2025_bird`, `zhu2024_pca`, `savola2025_atlas`, `sturm2026`, `harle2026_parhungarian`, `harle2026_parlbap`; and atommovr's own `vala2005_bc`, `harle2026_genbalance` |
| `cnn` | an FPGA-style CNN predicts the matching, routed like `assignment` |
| `cnn_policy`, `cnn_flow` | an FPGA-style CNN imitates `net_fly` (`flow_fly`) one move at a time (`aodplan.cnn.policy`) |

Sources: [docs/planners.md](docs/planners.md). Each published planner is
benchmarked on the scenario its paper designed it for (`aodplan.scenarios`):
[docs/literature.md](docs/literature.md).

## Adding a planner

```python
import aodplan as ap
ap.check_planner("my_planners.py:my_planner")    # fills targets? legal? deterministic?
```

```bash
python scripts/evaluate.py --referee fast --planners net_fly my_planners.py:my_planner \
    --task zone --size 20 60 --rows 8 --load 0.55 --shots 20      # fast model
python scripts/evaluate.py --planners net_fly my_planners.py:my_planner \
    --task zone --size 12 24 --rows 5 --load 0.55 --shots 400     # physics referee
python scripts/distill.py --teacher my_planners.py:my_planner --out runs/mine   # a CNN
```

A planner is a function `fn(grid, target, **params) -> moves` in a file of your own,
referred to by a spec (`"file.py:fn"`, `"fn_name(k=3)"`) anywhere a planner name
goes. `evaluate.py` ends with a paired comparison (mean difference per shot and its
standard error). [docs/adding-a-planner.md](docs/adding-a-planner.md) has the
whole path, what to watch for, and how `flow_fly` was built with it; Tutorial 16
runs it on small arrays. Start from [examples/my_planner.py](examples/my_planner.py).

## Results

Under the physics referee: mean cost in ms (time plus 10 ms per defect), paired
shots (200 on the aligned tasks, 100 on the rotated one).

| Planner | Square 14 x 14, 8 x 8 target | Storage zone 12 x 24, 5-row target | Same zone, array at 45° |
|---|---:|---:|---:|
| `flow_fly` | **28.8** | 40.5 | 45.7 |
| `net_fly` | 30.1 | 43.3 | 48.7 |
| `net_fly(c_kill=10)` | 28.9 | **39.8** | 45.1 |
| `cnn_policy` | 30.8 | 43.6 | **43.8** |
| `cnn_flow` | 30.6 | 44.0 | 44.1 |
| `li2025_ppm` | 30.6 | 47.1 | 45.8 |
| `assignment` | 33.6 | 49.7 | 48.4 |
| `rect_fly_hybrid` | 33.4 | 52.5 | 69.0 |

Images dominate the clock on arrays this small, so planners that lose fewer atoms,
and need fewer feedback rounds, win. `flow_fly` beats `net_fly` by 1.3 to 3.0 ms
per shot (3 to 4 standard errors), but `net_fly` with the same price on lost atoms
(`net_fly(c_kill=10)`) does as well. Paired standard errors are 0.3 to 1.2 ms here;
see [docs/results.md](docs/results.md).

Under the fast model, `flow_fly` is the cheapest planner on the full-size tasks:
6.9% below `net_fly` on the 50 x 200 storage zone (18 of 20 shots cheapest of all)
and 21% below on the 100 x 100 square (every shot), and 4.9% and 18.6% below
`net_fly(c_kill=10)`.

## Operational results

Shor's algorithm for 15 on the projected machine, 8 paired shots of 2,000 rounds per
task. Each cell gives the expected logical failures over the whole algorithm and the
expected time to a correct answer (run until it succeeds). The floor is what a
planner would reach if every hole were refilled before the next round.

| Planner | `shor15` (1 ms window) | `shor15_fast` (0.75 ms) | `shor15_tight` (0.55 ms) |
|---|---|---|---|
| `relay` | **0.404**, **10.4 min** | **0.376**, **8.9 min** | **0.439**, **8.4 min** |
| `staged` | 0.405, 10.4 min | 0.384, 9.0 min | 851, never |
| `examples/my_ops.py:nearest_then_gravity` | 0.453, 11.0 min | 1,263, never | 24,473, never |
| `refill_lines` | 0.524, 11.8 min | 10.9, 3 x 10^5 min | 23,711, never |
| `refill_nearest` | 0.630, 13.5 min | 21,432, never | 26,031, never |
| floor (no holes ever) | 0.396, 10.4 min | 0.355, 8.7 min | 0.324, 7.5 min |

* At 1 ms the window is generous and `relay` and `staged` both sit within 2% of the
  floor. The planner that only refills empties the lanes between the patches and
  then reaches 20-70 rows for every hole.
* A shorter window shortens the algorithm only if the planner keeps up. `staged`
  falls behind at 0.6 ms with time left in its window: it fills holes one
  by one and leaves gaps no refill fits in. `relay` packs each band's window as a
  knapsack (holes valued by the drop in their patch's logical error, a few candidate
  spares each, lines of holes as one tone-grid move) and restocks a lane with one
  short move at any depth. It keeps up to 0.55 ms (8.4 min, 19% faster than at 1 ms)
  on every seed, and at 0.5 ms on two seeds of four; `staged` keeps up to 0.65 ms.
* Each band faces about 0.33 ms of refill work per round even with every lane full,
  so no planner that fills one hole per move can keep up below that.

See [docs/results.md](docs/results.md#operational) and Tutorial 20.

## Scaling up (AWS)

```bash
export AODPLAN_KERNEL_DIR=/shared/kernels    # kernels and schedules, shared by all workers

python scripts/make_traces.py --teacher net_fly --instances 50000 --size 16 48 \
    --workers 32 --out data/net_fly                         # policy training data
python scripts/train_policy.py --data data/net_fly --epochs 30 --out runs/policy
python scripts/evaluate.py --planners net_fly cnn_policy --policy runs/policy/policy.npz \
    --size 16 --side 10 --shots 500 --workers 32 --out results/eval.csv

python scripts/distill.py --teacher flow_fly --instances 50000 --size 16 48 \
    --workers 32 --epochs 40 --physics 500 --out runs/flow_fly   # all of the above in one
```

## Tutorials

The fast model and the planners:

1. [Atoms, tweezers and AODs](tutorials/01_atoms_tweezers_and_aods.ipynb)
2. [The rules of a move](tutorials/02_the_rules_of_a_move.ipynb)
3. [Time and cost](tutorials/03_time_and_cost.ipynb)
4. [Writing a planner](tutorials/04_writing_a_planner.ipynb)
5. [Benchmarking](tutorials/05_benchmarking.ipynb)
6. [net_fly on a large array](tutorials/06_net_fly_on_a_large_array.ipynb)
7. [Ghost tweezers](tutorials/07_ghost_tweezers.ipynb)
8. [A CNN for the FPGA](tutorials/08_a_cnn_for_the_fpga.ipynb)

The physics referee:

9. [From moves to RF waveforms](tutorials/09_rf_waveforms.ipynb)
10. [Chirps are lenses](tutorials/10_acoustic_lensing.ipynb)
11. [Carrying atoms: survival and heating](tutorials/11_transport_survival.ipynb)
12. [Paths through the lattice](tutorials/12_paths_through_the_lattice.ipynb)
13. [The physics referee](tutorials/13_the_physics_referee.ipynb)
14. [A CNN policy trained on net_fly](tutorials/14_cnn_policy.ipynb)
15. [A diagonal array](tutorials/15_a_diagonal_array.ipynb)

Your own planner:

16. [From idea to a trained CNN](tutorials/16_adding_a_planner.ipynb)

Operation:

17. [A running machine](tutorials/17_a_running_machine.ipynb)
18. [Replacing lost atoms while Shor's algorithm runs](tutorials/18_resorting_during_shor.ipynb)
19. [The Operational benchmark](tutorials/19_the_operational_benchmark.ipynb)
20. [An operational planner near the bound](tutorials/20_a_planner_near_the_bound.ipynb)

Published algorithms:

21. [Published algorithms on their own scenarios](tutorials/21_published_algorithms.ipynb)

The RF drive:

22. [Driving the AODs: phases, amplitudes and continuity](tutorials/22_driving_the_aods.ipynb)

## Layout

```
src/aodplan/
  core/          fast-model rules: grid, target, moves, landing, time, cost
  simulator.py   fast-model referee
  planners/      Planner interface, registry, built-in planners
  benchmark.py   tasks and the fast-model benchmark
  physics/       parameters, astigmatic tweezer, trajectories, Monte Carlo, kernels,
                 near-pass heating
  rf/            tone programs (frequency, phase, amplitude, ramp), ghost tweezers,
                 phase and amplitude correction, phase-jump heating
  env/           scheduler, episode (execution, feedback, grading), physics benchmark
  cnn/           FPGA-style networks: matching CNN and move policy, numpy/int8 inference
  ops/           operation: machine layout, sparse tone-grid moves, transport table,
                 hardware presets, Shor workload, operational referee, planners and
                 the Operational benchmark
  viz.py         pictures and animations
scripts/         evaluation, distillation (traces + training + comparison), the
                 Operational benchmark, the transport table
examples/        a Preparation planner and an operational planner in files of their own
tests/           unit tests, pinned plans, golden numbers, tutorial runs
docs/            rules, physics (with units and conventions), planners, adding a
                 planner, operation, results, published algorithms, hardware notes
```

## Tests

```bash
pytest -m "not slow"     # about a minute
pytest -m slow           # full-size regression and all tutorials
```

## Versions

* **v2 (this branch):** the physics referee, RF compilation, the CNN move policy,
  rotated arrays, `flow_fly` and the add-a-planner workflow; since 2.3, operation
  and the Operational benchmark; since 2.4, `relay`; since 2.5, 19 more published
  algorithms and their papers' scenarios; since 2.6, ramp profiles and RF drive
  control (phases, equalization, phase continuity).
* **v1** (branch `v1`): the fast-model test bench, ghost-tweezer model and matching
  CNN.

## License

MIT. See [LICENSE](LICENSE).

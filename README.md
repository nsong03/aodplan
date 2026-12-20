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

Any function or `Planner` subclass registered with `@ap.register_planner` can be
tested under both referees, and benchmarked with `Benchmark` (fast model) or
`PhysicsBenchmark` (physics).

## What the physics says about crossed AODs

Defaults follow Lu, Song *et al.*, arXiv:2510.11451: 87Rb, 808 nm, U0 = h·20 MHz,
w0 = 1.1 µm, F = 6.5 mm, v = 650 m/s.

* **Chirps are lenses.** Each axis's focus shifts by (F/v) × tweezer speed: here
  10 µm per m/s, against a 4.7 µm Rayleigh range.
* **A crossed pair of two AODs.** Ramping one AOD shifts only its own axis's focus:
  astigmatism plus defocus. Ramping both at the same rate (a diagonal move) shifts
  both foci together: the tweezer rises out of the plane a little, with no
  astigmatism. Ramping them in opposite directions gives pure astigmatism.
* **Reach diagonal targets diagonally.** Going to a site 30 µm away in both x and y,
  driving both AODs at once keeps every atom in 150 µs. The L-path (one axis, then
  the other) needs 300 µs.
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

## Planners

| Name | Idea |
|---|---|
| `net_fly` | each step, the move with the most target gain per unit cost; holey apertures and lossy moves allowed |
| `rect_fly_hybrid`, `rect_fly_fast` | fly the largest solid block of atoms into the largest hole |
| `assignment` | minimum-distance atom-to-site matching, routed and batched |
| `compression`, `psca`, `parallel_sweep` | column and row compression and sweeps |
| `wang2023_tetris`, `zhang2025_pcfa`, `li2025_ppm` | reimplementations of published planners |
| `cnn` | an FPGA-style CNN predicts the matching, routed like `assignment` |
| `cnn_policy` | an FPGA-style CNN imitates `net_fly` one move at a time (`aodplan.cnn.policy`) |

Sources: [docs/planners.md](docs/planners.md).

## Results

Under the physics referee: mean cost in ms (time plus 10 ms per defect), 10 paired
shots per task.

| Planner | Square 14 x 14, 8 x 8 target | Storage zone 12 x 24, 5-row target | Same zone, array at 45° |
|---|---:|---:|---:|
| `li2025_ppm` | **25.7** | 44.1 | 45.3 |
| `net_fly` | 32.7 | 40.2 | 46.9 |
| `cnn_policy` | 34.4 | **39.5** | **41.1** |
| `assignment` | 33.2 | 42.5 | 44.1 |
| `rect_fly_hybrid` | 38.5 | 47.9 | 69.0 |

Images dominate the clock on arrays this small, so planners that lose fewer atoms,
and need fewer feedback rounds, win. The CNN policy stays within 5% of `net_fly`
on the aligned tasks; differences of a few ms are within the noise of 10 shots.
Under the fast model `net_fly` is the cheapest on every shot of the full-size tasks.
Full tables and caveats: [docs/results.md](docs/results.md).

## Scaling up (AWS)

```bash
export AODPLAN_KERNEL_DIR=/shared/kernels    # kernels and schedules, shared by all workers

python scripts/make_traces.py --teacher net_fly --instances 50000 --size 16 48 \
    --workers 32 --out data/net_fly                         # policy training data
python scripts/train_policy.py --data data/net_fly --epochs 30 --out runs/policy
python scripts/evaluate.py --planners net_fly cnn_policy --policy runs/policy/policy.npz \
    --size 16 --side 10 --shots 500 --workers 32 --out results/eval.csv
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

## Layout

```
src/aodplan/
  core/          fast-model rules: grid, target, moves, landing, time, cost
  simulator.py   fast-model referee
  planners/      Planner interface, registry, built-in planners
  benchmark.py   tasks and the fast-model benchmark
  physics/       parameters, astigmatic tweezer, trajectories, Monte Carlo, kernels,
                 near-pass heating
  rf/            tone programs (frequency and phase) and ghost tweezers
  env/           scheduler, episode (execution, feedback, grading), physics benchmark
  cnn/           FPGA-style networks: matching CNN and move policy, numpy/int8 inference
  viz.py         pictures and animations
scripts/         trace generation, training and evaluation for large runs
tests/           unit tests, pinned plans, golden numbers, tutorial runs
docs/            rules, physics, planners, results, hardware notes
```

## Tests

```bash
pytest -m "not slow"     # about a minute
pytest -m slow           # full-size regression and all tutorials
```

## Versions

* **v2 (this branch):** the physics referee, RF compilation and the CNN move policy.
* **v1** (branch `v1`): the fast-model test bench, ghost-tweezer model and matching
  CNN.

## License

MIT. See [LICENSE](LICENSE).

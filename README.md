# aodplan

A test bench for planning atom rearrangement with acousto-optic deflectors (AODs).

![net_fly filling the 50 x 200 storage zone](tutorials/figures/net_fly_storage_zone.gif)

## The problem

A neutral-atom quantum computer keeps its qubits in single atoms held by optical
tweezers. Each tweezer catches an atom only about half the time, so before every
computation we take a picture of the array, plan a set of moves, and shuffle the
atoms into a defect-free target with a second set of moving tweezers made by a pair
of crossed AODs.

An AOD is not a set of independent hands. Each moving tweezer sits where an RF
tone on one axis meets an RF tone on the other, so the tweezers always form a grid,
and the whole grid moves together. How a planner works around that decides how
long rearrangement takes and how many atoms survive it.

## What aodplan does

aodplan lets you write a planner, run it, and compare it with others under one set
of rules:

* **Moves are solid rectangles of tweezers** (`RectMove`). The active tones on each
  axis form a gap-free comb, so a move picks up every atom in its rectangle.
* **Transit is free.** Moving tweezers ride half a lattice spacing off the static
  sites, so they pass between other atoms ("fly-through").
* **Landing has consequences.** A carried atom landing on an atom loses both; an
  empty tweezer landing on an atom evicts it; an atom carried off the array is
  lost.
* **Time** is a fixed transfer time plus `sqrt(distance)` per leg of the L-shaped
  path, and **cost** charges per move, per distance and per lost atom.

The details are in [docs/rules.md](docs/rules.md).

## Install

```bash
git clone https://github.com/nsong03/aodplan
cd aodplan
pip install -e ".[tutorials]"      # or ".[viz]" for plots only, ".[dev]" for tests
```

Python 3.10 or later. The core needs only numpy and scipy. Training the CNN needs
PyTorch (`".[cnn]"`); running the pretrained one does not.

## Quick start

```python
import aodplan as ap

grid = ap.Grid.random(50, 200, p=0.55, seed=0)                    # random loading
target = ap.Target.block(grid.shape, rows=20, cols=200, anchor="bottom")

moves = ap.get_planner("net_fly").solve(grid, target)              # plan
result = ap.simulate(grid, target, moves)                          # run and score
print(result)
# Result(filled, 927 moves, 176.93 ms, 99 atoms lost, cost 30,870)
```

Writing your own planner takes a function:

```python
@ap.register_planner("my_planner")
def my_planner(grid, target):
    work, moves = grid.copy(), []
    ...                                    # choose a move, ap.apply_move(work, move)
    return moves
```

and comparing planners takes a benchmark:

```python
from aodplan.benchmark import Benchmark, Task

bench = Benchmark(["my_planner", "net_fly", "li2025_ppm"], Task.storage_zone(), n_shots=10)
print(Benchmark.summarize(bench.run()))
```

## Planners

| Name | Idea |
|---|---|
| `net_fly` | each step, the move with the most target gain per unit cost; holey apertures and lossy moves allowed |
| `rect_fly_hybrid`, `rect_fly_fast` | fly the largest solid block of atoms into the largest hole |
| `assignment` | optimal atom-to-site assignment, routed and batched |
| `compression`, `psca`, `parallel_sweep` | column and row compression and sweeps |
| `wang2023_tetris`, `zhang2025_pcfa`, `li2025_ppm` | reimplementations of published planners |
| `cnn` | a small FPGA-style network predicts the matching, routed like `assignment` |

Sources and details: [docs/planners.md](docs/planners.md).

## Results

Mean cost over paired random loadings, default weights (lower is better):

| Planner | Storage zone, 50 x 200 | Centred square, 100 x 100 |
|---|---:|---:|
| `net_fly` | **30,004** (173 ms) | **23,706** (138 ms) |
| `li2025_ppm` | 52,577 (272 ms) | 39,424 (209 ms) |
| `assignment` | 62,805 (309 ms) | 47,525 (245 ms) |
| `cnn` | 68,602 (332 ms) | 59,162 (296 ms) |
| `rect_fly_hybrid` | 94,566 (394 ms) | 59,827 (296 ms) |

`net_fly` was the cheapest on every shot. The full tables, and what they do and
don't show, are in [docs/results.md](docs/results.md).

## The hardware layer

**Ghost tweezers** (`aodplan.waveform`). The AOD and its RF amplifier saturate, which
mixes the RF tones. Third-order products land back on the lattice as faint extra
tweezers, up to N - 1 sites past each edge of an aperture N sites wide. The module
computes the exact spectrum for a drive calibrated by its two-tone IM3 level, draws
the 2D pattern of a move, and adds up the ghost light a plan puts on atoms that are
not moving:

```python
from aodplan import waveform as wf

report = wf.ghost_exposure(grid, moves, wf.AODDrive(im3_dbc=-30, phases="schroeder"),
                           target=target)
print(report.target_summary())
```

**A CNN for an FPGA** (`aodplan.cnn`). A small, fully convolutional network (3 x 3
convolutions and ReLU only, so fixed latency on any array size) predicts which atom
goes to which target site. A greedy decoder makes the prediction a valid matching,
and the `assignment` planner's router turns it into moves. Inference runs in numpy,
in floating point or with an int8 integer datapath, and the int8 weights export for
HLS:

```python
from aodplan.cnn import CNNPlanner

moves = CNNPlanner().solve(grid, target)     # pretrained weights
```

## Tutorials

Eight notebooks build up from the basics to `net_fly` on a 50 x 200 array, then add
the hardware layer:

1. [Atoms, tweezers and AODs](tutorials/01_atoms_tweezers_and_aods.ipynb)
2. [The rules of a move](tutorials/02_the_rules_of_a_move.ipynb)
3. [Time and cost](tutorials/03_time_and_cost.ipynb)
4. [Writing a planner](tutorials/04_writing_a_planner.ipynb)
5. [Benchmarking](tutorials/05_benchmarking.ipynb)
6. [net_fly on a large array](tutorials/06_net_fly_on_a_large_array.ipynb)
7. [Ghost tweezers](tutorials/07_ghost_tweezers.ipynb)
8. [A CNN for the FPGA](tutorials/08_a_cnn_for_the_fpga.ipynb)

## Layout

```
src/aodplan/
  core/          the rules: grid, target, moves, physics, timing, cost
  simulator.py   runs and scores plans
  planners/      Planner interface, registry, built-in planners
  benchmark.py   tasks and the benchmark runner
  waveform.py    RF tones, tweezer patterns and ghost tweezers
  cnn/           the FPGA-style CNN: data, training, numpy/int8 inference, planner
  viz.py         pictures and animations
  interop/       optional export to atommovr
tests/           unit tests, move-for-move checks against the original code,
                 golden full-size numbers, tutorial runs
tutorials/       the notebooks
benchmarks/      benchmark script and results
docs/            rules, planners, results, atommovr comparison
```

## Tests

```bash
pytest -m "not slow"     # seconds
pytest -m slow           # full-size regression and tutorials, a few minutes
```

## License

MIT. See [LICENSE](LICENSE).

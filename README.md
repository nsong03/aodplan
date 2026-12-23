# aodplan

Plan, simulate and compare atom rearrangement with acousto-optic deflectors (AODs).

![Atoms being sorted into the bottom of a 50 x 200 array](tutorials/figures/net_fly_storage_zone.gif)

Optical tweezers load atoms at random, with about half the sites filled. Before an
experiment, atoms have to be moved into a defect-free pattern. aodplan is a Python
package for working on that step:

* 33 rearrangement algorithms, most of them reimplemented from published papers;
* a simulation of the moves: RF waveforms, moving tweezers, atom heating and loss;
* two kinds of hardware: a crossed AOD pair, and four AODs that cancel the chirp lens;
* benchmarks that run every algorithm on the same random loadings.

Everything here is simulation. Nothing has been calibrated against, or run on, a
specific experiment.

## Contents

[Install](#install) ·
[Quick start](#quick-start) ·
[Physical limitations of crossed AODs](#physical-limitations-of-crossed-aods) ·
[Four-AOD architecture](#four-aod-architecture) ·
[RF waveforms](#rf-waveforms) ·
[Implemented algorithms](#implemented-rearrangement-algorithms) ·
[Add your own](#how-to-add-a-custom-algorithm) ·
[Simulation](#how-the-simulation-works) ·
[Results](#results) ·
[Refilling lost atoms](#refilling-lost-atoms) ·
[Assumptions](#assumptions-and-limits) ·
[Tutorials](#tutorials)

## Install

```bash
git clone https://github.com/nsong03/aodplan
cd aodplan
pip install -e ".[tutorials]"
```

Python 3.10 or later. Use `".[dev]"` to run the tests and `".[cnn]"` to train networks.

## Quick start

```python
import aodplan as ap
from aodplan.env import Environment
from aodplan.physics import FOUR_AOD_CONFIG

grid = ap.Grid.random(12, 16, p=0.6, seed=0)               # random loading
target = ap.Target.block(grid.shape, rows=5, cols=10, anchor="center")
planner = ap.get_planner("net_fly(c_kill=10)")

print(Environment().run(grid, target, planner, seed=1))                 # crossed AODs
print(Environment(FOUR_AOD_CONFIG).run(grid, target, planner, seed=1))  # four AODs
```

`Environment` images the array, plans, moves the atoms, and repeats for up to three
rounds. It reports defects, lost atoms, time and temperature.

## Physical limitations of crossed AODs

* **Tweezers move as a rigid rectangle.** Each AOD plays a set of RF tones, and there is
  a tweezer at every crossing of a column tone and a row tone. Every atom under the
  rectangle is picked up.
* **A frequency sweep is also a lens.** Moving a tweezer at speed u shifts that axis's
  focus by (F/v)·u: 10 µm per m/s here, against a 4.7 µm Rayleigh range. Sweeping one
  AOD makes the tweezer astigmatic; sweeping both equally only lifts it out of plane.
* **The lens limits the speed.** A 60 µm move along one axis needs about 165 µs to keep
  99% of the atoms. Without the lens it would need about 70 µs.
* **Turned arrays break the rectangle.** At 45° to the AODs, a block of sites is no
  longer a grid of tones, so atoms have to be moved one at a time.
* **Amplifier and AOD saturation make ghost tweezers.** Tone phases decide how bright
  they are.
* **The RF band limits the field.** A 30 MHz band covers about 80 sites at 3 µm spacing.

Numbers are for ⁸⁷Rb in 808 nm tweezers, h × 20 MHz deep with a 1.1 µm waist, F = 6.5 mm
and v = 650 m/s, following Lu, Song *et al.*,
[Optica Quantum 4, 241 (2026)](https://doi.org/10.1364/opticaq.583554).

## Four-AOD architecture

Two AODs per axis with counter-propagating sound waves cancel the chirp lens (same
paper). aodplan covers in-plane 2D moves only, with two rules per axis:

* position ∝ f_B − f_A, so sweep the two AODs in opposite directions;
* keep f_A + f_B constant, so the lenses cancel.

The first AODs play one tone each; the second ones play one tone per column or row. The
tweezers are still a rigid rectangle, so every algorithm runs unchanged.

| Shortest move that keeps 99% of the atoms | Crossed pair | Four AODs |
|---|---:|---:|
| 30 µm along one axis | 125 µs | 50 µs |
| 60 µm along one axis | 165 µs | 70 µs |
| 120 µm along one axis | 240 µs | 100 µs |
| 60 µm along both axes | 160 µs | 80 µs |

This compares both at equal trap depth. Four AODs in series pass less light, and shallower
tweezers lose part of the gain. The first pair also has a narrower band. See
[docs/architectures.md](docs/architectures.md).

## RF waveforms

```python
from aodplan.physics import FOUR_AOD_CONFIG, make_path
from aodplan.rf import compile_move

move = ap.RectMove(r0=4, c0=5, M=2, N=3, dr=6, dc=8)       # 2 x 3 atoms, down 6, right 8
path = make_path(move.dr, move.dc, "L", duration=200e-6)
program = compile_move(move, path, FOUR_AOD_CONFIG)

t, waves = program.sample(625e6)        # {"Ax": ..., "Bx": ..., "Ay": ..., "By": ...}
program.tweezers(t[::1000], FOUR_AOD_CONFIG)   # positions and focal shifts, from the RF
```

Leave out `FOUR_AOD_CONFIG` for a crossed pair. `aodplan.rf.correction` has tools for tone
phases, amplitude equalization and phase continuity.

## Implemented rearrangement algorithms

| Kind | Names |
|---|---|
| One tweezer at a time | `barredo2016`, `ohl_de_mello2019`, `schymik2020_compression`, `schymik2020_lsap1`, `schymik2020_lsap2`, `sheng2021_asa`, `sheng2021_hca`, `elsabeh2023_aro` |
| Many tweezers at a time | `endres2016`, `ebadi2021`, `psca`, `wang2023_tetris`, `cimring2023_redrec`, `zhu2024_pca`, `compression`, `zhang2025_pcfa`, `li2025_ppm`, `afiouni2025_bird`, `savola2025_atlas`, `sturm2026`, `harle2026_parhungarian`, `harle2026_parlbap`, `parallel_sweep`, `assignment` |
| Through [atommovr](https://github.com/bernienlab/atommovr) | `vala2005_bc`, `harle2026_genbalance` |
| Written for this package | `flow_fly`, `net_fly`, `rect_fly_hybrid`, `rect_fly_fast` |
| Small neural networks | `cnn`, `cnn_policy`, `cnn_flow` |

Papers and DOIs are in [docs/planners.md](docs/planners.md). The published algorithms are
our reimplementations. Where a paper leaves a rule open we made a choice, and the
docstring says which.

## How to add a custom algorithm

An algorithm is a function that takes the array and the target and returns moves:

```python
# my_planners.py
import numpy as np
import aodplan as ap

def nearest_first(grid, target):
    """Fill each empty target site from the nearest atom outside the target."""
    occ, moves = grid.occ.copy(), []
    for r, c in np.argwhere(target.mask & ~occ):
        atoms = np.argwhere(occ & ~target.mask)
        a, b = atoms[np.abs(atoms - [r, c]).sum(1).argmin()]
        moves.append(ap.RectMove(a, b, 1, 1, r - a, c - b))   # row, col, height, width, shift
        occ[a, b], occ[r, c] = False, True
    return moves
```

```bash
python -c "import aodplan as ap; ap.check_planner('my_planners.py:nearest_first')"
python scripts/evaluate.py --planners flow_fly my_planners.py:nearest_first \
    --task zone --size 12 24 --rows 5 --load 0.55 --shots 100 --arch four
```

`check_planner` tests that it fills targets with legal moves. `evaluate.py` compares it
with the others on the same loadings. More in
[docs/adding-a-planner.md](docs/adding-a-planner.md) and Tutorial 16.

## How the simulation works

For each shot: load and image the array, plan, choose a duration for every move, compile
the RF tones, follow the atoms, image again.

* Carried atoms are followed classically (Monte Carlo) in the moving tweezer and the
  static traps they pass.
* Each move gets the duration with the lowest expected cost: its time plus 10 ms per atom
  expected to be lost.
* Handoffs, imaging, collisions, kicks to nearby atoms and background gas also cost atoms.
* The score is the total time plus 10 ms per empty target site.

A 10,000-site shot takes a few minutes the first time, while survival curves are
computed, and seconds to a minute or two after that, plus planning (about 30 s for `flow_fly`). Curves are
kept in `~/.cache/aodplan`. For quick checks, `ap.simulate` scores a plan in
milliseconds with a formula instead of atoms ([docs/rules.md](docs/rules.md)). It has no
temperature and can rank algorithms differently, so use the full simulation for results.

## Results

Full simulation, 3 shots per entry. Score is total time in ms plus 10 ms per empty target site;
lower is better. Each cell is crossed pair → four AODs.

| | 50 × 200 array, fill the bottom 20 rows | 100 × 100 array, fill the central 60 × 60 |
|---|---:|---:|
| `net_fly(c_kill=10)` | 758 → 490 | 671 → 435 |
| `li2025_ppm` | 1,091 → 642 | 849 → 530 |
| `assignment` | 1,257 → 709 | 1,102 → 583 |
| `sturm2026` | 1,567 → 840 | 1,008 → 637 |
| `cimring2023_redrec` | 1,535 → 807 | 2,959 → 1,184 |
| `flow_fly` | 1,359 → 689 | 3,328 → 1,892 |

* Four AODs cut the motion time by about half on arrays this size, for every algorithm.
* `net_fly`, with a higher price on lost atoms (`c_kill=10`), scores best on both.
* The four-AOD gain needs full trap depth. With 40% less, it disappears on small arrays.

More tables, and each published algorithm on the array its paper used:
[docs/results.md](docs/results.md), [docs/literature.md](docs/literature.md).

## Refilling lost atoms

`aodplan.ops` asks a different question: atoms are lost while an experiment runs, so how
little AOD time is enough to keep replacing them? It simulates a 10,000-site array
holding 12 surface-code patches, round by round: random losses, randomly scheduled
transversal gates, and a fixed time window for refills. It does not simulate a quantum
algorithm or a decoder.

| Mean empty qubit sites per round | 1 ms window | 0.75 ms | 0.55 ms |
|---|---:|---:|---:|
| `relay` | 0.17 | 0.66 | 3.9 |
| `staged` | 0.21 | 0.97 | 36 |
| `refill_nearest` | 3.0 | 197 | 320 |

About five atoms are lost per round, at assumed loss rates several times better than
today's. See [docs/operation.md](docs/operation.md).

## Assumptions and limits

* Classical atoms, Gaussian tweezers, ideal imaging, fixed loss per handoff.
* Moves are rigid rectangles. If your AODs can move tones independently, line-based
  algorithms will do better than they do here.
* The hardware numbers come from one paper and typical values, not from a calibration.
  Set your own in `PhysicsConfig`.
* The neural networks were trained on small arrays and do worse on large ones.

## Tutorials

| | |
|---|---|
| Basics | [1 AODs and tweezers](tutorials/01_atoms_tweezers_and_aods.ipynb) · [2 Rules of a move](tutorials/02_the_rules_of_a_move.ipynb) · [3 Time and cost](tutorials/03_time_and_cost.ipynb) · [4 Writing a planner](tutorials/04_writing_a_planner.ipynb) · [5 Benchmarking](tutorials/05_benchmarking.ipynb) · [6 A large array](tutorials/06_net_fly_on_a_large_array.ipynb) |
| Hardware | [7 Ghost tweezers](tutorials/07_ghost_tweezers.ipynb) · [9 RF waveforms](tutorials/09_rf_waveforms.ipynb) · [10 The chirp lens](tutorials/10_acoustic_lensing.ipynb) · [22 Driving the AODs](tutorials/22_driving_the_aods.ipynb) · [23 Four AODs](tutorials/23_four_aods.ipynb) |
| Moving atoms | [11 Survival and heating](tutorials/11_transport_survival.ipynb) · [12 Paths through the lattice](tutorials/12_paths_through_the_lattice.ipynb) · [13 The full simulation](tutorials/13_the_physics_referee.ipynb) · [15 A turned array](tutorials/15_a_diagonal_array.ipynb) |
| Algorithms | [16 Your own algorithm](tutorials/16_adding_a_planner.ipynb) · [21 Published algorithms](tutorials/21_published_algorithms.ipynb) · [8](tutorials/08_a_cnn_for_the_fpga.ipynb), [14 Neural networks](tutorials/14_cnn_policy.ipynb) |
| Refilling | [17 The machine](tutorials/17_a_running_machine.ipynb) · [18 Replacing lost atoms](tutorials/18_refilling_lost_atoms.ipynb) · [19 The benchmark](tutorials/19_the_operational_benchmark.ipynb) · [20 A better planner](tutorials/20_a_planner_near_the_bound.ipynb) |

## Citing

See [CITATION.cff](CITATION.cff). If you use the chirp-lens or four-AOD model, please cite
Lu, Song *et al.* (2026). MIT license.

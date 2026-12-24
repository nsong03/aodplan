# aodplan

aodplan is a Python package for studying how to sort neutral atoms into a defect-free array
with moving optical tweezers. It contains rearrangement algorithms, a simulation of the
acousto-optic deflectors (AODs) that carry the atoms, and benchmarks that put the two
together.

![Atoms being sorted into the bottom of a 50 x 200 array](tutorials/figures/net_fly_storage_zone.gif)

*A 50 × 200 array, loaded at random, being sorted into its bottom 20 rows.*

## Background

Neutral-atom experiments hold single atoms in arrays of optical tweezers, which are tightly
focused laser beams. Loading is random: each tweezer ends up with one atom or none, and only
about half of them are filled. Most experiments need a block of sites with no gaps, so
every run starts with the same three steps:

1. **Image** the array to see which sites are filled (about 10 ms).
2. **Plan** a list of moves that fills the target sites with the atoms that are there.
3. **Move** the atoms with a second set of tweezers, steered by AODs (about 0.1 ms or more
   per move).

Some atoms are lost along the way, so the cycle is usually repeated once or twice.

The difficulty is in how steps 2 and 3 depend on each other. AODs can carry many atoms at
once, but not in any pattern you like, and atoms moved too fast fall out of their
tweezers. A plan that looks short on paper can take many more moves on real hardware, or
lose the atoms it was supposed to deliver. aodplan therefore scores an algorithm by
simulating what its moves do to the atoms.

A run of the package goes through these stages:

| Stage | What happens | Module |
|---|---|---|
| Algorithm (a "planner") | takes the image and the target, returns a list of moves | `aodplan.planners` |
| RF waveforms | each move becomes a set of frequency sweeps for the AODs | `aodplan.rf` |
| Atom simulation | atoms are followed through the moving tweezers; some heat up or are lost | `aodplan.physics` |
| Full shot | image, plan, move, image again, and score the result | `aodplan.env` |

Everything here is simulation. It has not been calibrated against, or run on, a specific
experiment.

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/nsong03/aodplan
cd aodplan
pip install -e ".[tutorials]"
```

Use `".[dev]"` to run the tests and `".[cnn]"` to train the neural networks.

## A first example

This loads a 12 × 16 array at random, asks for a filled 5 × 10 block in the middle, and
simulates one full shot:

```python
import aodplan as ap
from aodplan.env import Environment

grid = ap.Grid.random(12, 16, p=0.6, seed=0)
target = ap.Target.block(grid.shape, rows=5, cols=10, anchor="center")
planner = ap.get_planner("net_fly(c_kill=10)")

print(Environment().run(grid, target, planner, seed=1))
# EpisodeResult(success, 1 rounds, 12 moves, 22.1 ms, 2 lost, 21 uK)
```

The target was filled in one round of 12 moves. Of the 22.1 ms, 20 ms are two camera images
and 2.1 ms are motion. Two atoms were lost. The atoms in the target end at 21 µK, because the
light used for the last image also cools them.

`net_fly` is one of the algorithms described [below](#implemented-rearrangement-algorithms),
and `c_kill=10` sets how strongly it avoids losing atoms.

## Physical limitations of the crossed-AOD architecture

The standard way to move atoms is with two AODs at right angles. An AOD deflects a laser beam
by an angle set by the frequency of the RF tone driving it, so changing the frequency moves the
tweezer: by 8 µm per MHz with the optics assumed here. One AOD sets the column positions
and the other sets the row positions. This simple picture has three consequences that shape
every algorithm in the package.

**Tweezers move as a rigid rectangle.** Playing several tones on each AOD makes a tweezer at
every crossing of a column tone and a row tone. A move therefore picks up everything under a
rectangle of sites, and shifts all of it by the same amount. Moving a scattered subset of
atoms, or moving atoms by different distances, takes several moves.

![A 2 by 3 rectangle of atoms is picked up, moved between the static atoms, and dropped](docs/figures/one_move.png)

*One move. The rectangle travels half a site off the lattice, so it passes between the atoms
that stay behind.*

**A moving tweezer is out of focus.** While the RF frequency is being swept, the sound wave in
the AOD has a slightly different frequency on each side of the beam. That makes the AOD act as
a weak cylindrical lens. It shifts the focus along that axis by 10 µm for every m/s of
speed, compared with a Rayleigh range of 4.7 µm. Sweeping one AOD makes the tweezer
astigmatic. Sweeping both equally keeps it round but lifts it out of the plane.

**The lens sets the speed limit.** An atom moved too fast is lost because its tweezer becomes
too weak to hold it. In our simulations a 60 µm move along one axis needs about 165 µs to
keep 99% of the atoms. Without the lens it would need about 70 µs.

There are also some practical limits. A 30 MHz RF band covers about 80 sites at 3 µm spacing.
Saturation in the amplifier or the AOD mixes the tones and creates weak extra "ghost"
tweezers. If the array is turned 45° to the AODs, a block of sites is no longer a grid of
tones, and atoms have to be moved one at a time.

The numbers are for ⁸⁷Rb in 808 nm tweezers with a depth of h × 20 MHz and a waist of
1.1 µm. They follow Lu, Song *et al.*,
[Optica Quantum 4, 241 (2026)](https://doi.org/10.1364/opticaq.583554). The model is
described in [docs/physics.md](docs/physics.md).

## A four-AOD architecture

The same paper shows how to remove the lens: use two AODs per axis instead of one, and sweep
them in opposite directions. The position depends on the *difference* between the two
frequencies, while the lens depends on how fast their *sum* changes. If one frequency goes up
as the other goes down, the tweezer moves and its focus stays where it is.

aodplan implements this for moves in the plane of the array. On each axis the first AOD
plays a single tone and the second plays one tone per column (or row). The tweezers still
form a rigid rectangle, so every algorithm runs on it unchanged. To use it, pass its
configuration to the environment:

```python
from aodplan.physics import FOUR_AOD_CONFIG

print(Environment(FOUR_AOD_CONFIG).run(grid, target, planner, seed=1))
# EpisodeResult(success, 1 rounds, 12 moves, 21.4 ms, 2 lost, 21 uK)
```

The images still take 20 ms, but the motion drops from 2.1 to 1.4 ms. For longer moves the
difference is larger:

| Shortest move that keeps 99% of the atoms | Crossed pair | Four AODs |
|---|---:|---:|
| 30 µm along one axis | 125 µs | 50 µs |
| 60 µm along one axis | 165 µs | 70 µs |
| 120 µm along one axis | 240 µs | 100 µs |
| 60 µm along both axes | 160 µs | 80 µs |

This comparison assumes tweezers of equal depth. In practice four AODs pass less light than
two, and shallower tweezers lose part of the gain. Details are in
[docs/architectures.md](docs/architectures.md).

## How a shot is simulated

`Environment` runs the whole cycle and samples every loss at random, as an experiment would:

1. Load the array at random and image it.
2. Give the image to the planner and get back a list of moves.
3. Choose a duration for each move. Slower moves lose fewer atoms, so the simulation picks
   the duration that minimises the time plus 10 ms for each atom expected to be lost.
4. Carry out the moves. Carried atoms are followed classically (Monte Carlo) through the
   moving tweezer and the static traps they pass. Handoffs between traps, collisions, kicks to
   nearby atoms and background gas can also cost atoms.
5. Cool when needed. Each move heats the atoms it carries. When an atom that is about to move
   is expected to be at 80 µK or more, the AODs pause for a 2 ms cooling cycle.
6. Image again. If the target still has gaps, go back to step 2, for up to three rounds.

The **score** is the total time in milliseconds plus 10 ms for every target site left empty.
Lower is better. An empty site costs about as much as the extra image needed to find and
fix it. The planner's own computing time is not counted. The cooling time and threshold are
based on published measurements ([docs/physics.md](docs/physics.md#cooling-between-moves)).

The first shot on a 10,000-site array takes a few minutes, because the simulation has to
compute how well atoms survive each kind of move. The results are saved in
`~/.cache/aodplan`, and later shots take from about a second to a minute or two, plus the
planner's own time.

There is also a much faster check, `ap.simulate(grid, target, moves)`, which prices a plan with a
formula instead of following atoms ([docs/rules.md](docs/rules.md)). It takes milliseconds
and is handy while developing an algorithm. It ignores heating, though, and can rank
algorithms differently, so all results below use the full simulation.

## Implemented rearrangement algorithms

The package has 33 planners. Most are published algorithms that we reimplemented or ported, so that
they can be compared on the same hardware model. Most names give the first author and year of
the paper.

| Kind | Names |
|---|---|
| Move one atom at a time | `barredo2016`, `ohl_de_mello2019`, `schymik2020_compression`, `schymik2020_lsap1`, `schymik2020_lsap2`, `sheng2021_asa`, `sheng2021_hca`, `elsabeh2023_aro` |
| Move many atoms at a time | `endres2016`, `ebadi2021`, `psca`, `wang2023_tetris`, `cimring2023_redrec`, `zhu2024_pca`, `compression`, `zhang2025_pcfa`, `li2025_ppm`, `afiouni2025_bird`, `savola2025_atlas`, `sturm2026`, `harle2026_parhungarian`, `harle2026_parlbap`, `assignment` |
| Run through [atommovr](https://github.com/bernienlab/atommovr) | `vala2005_bc`, `harle2026_genbalance` |
| Written for this package | `net_fly`, `flow_fly`, `rect_fly_hybrid`, `rect_fly_fast`, `parallel_sweep` |
| Small neural networks | `cnn`, `cnn_policy`, `cnn_flow` |

Many of the parallel papers count a step as one move even if its atoms sit in scattered rows
or travel different distances. A crossed AOD pair cannot do that, so aodplan splits such steps
into rigid rectangles before running them.

Our own algorithms start from the rectangle instead. `net_fly` looks for the rectangle whose
atoms best line up with the holes in the target, makes that move, and repeats. `flow_fly`
also makes moves that fill nothing right away but bring spare atoms closer to the
remaining holes.

Papers and DOIs are listed in [docs/planners.md](docs/planners.md). Where a paper leaves a
detail open we had to choose, and the planner's docstring says what we chose.

## Results

We ran six planners on two 10,000-site tasks, each with a crossed AOD pair and with four AODs:
filling the bottom 20 rows of a 50 × 200 array, and the central 60 × 60 block of a
100 × 100 array. The table shows the score for crossed pair → four AODs, averaged over 10 shots:

| | 50 × 200 array | 100 × 100 array |
|---|---:|---:|
| `net_fly(c_kill=10)` | 647 → 474 | 603 → 406 |
| `flow_fly` | 686 → 494 | 649 → 432 |
| `li2025_ppm` | 906 → 596 | 737 → 494 |
| `sturm2026` | 949 → 575 | 797 → 489 |
| `cimring2023_redrec` | 954 → 576 | 906 → 538 |
| `assignment` | 1,067 → 650 | 940 → 525 |

* **Two rectangle planners lead.** `net_fly(c_kill=10)` scores best on both arrays, with
  `flow_fly` 4% to 8% behind.
* **Four AODs roughly halve the motion time** (43% to 53% less) for all six planners. This
  needs tweezers of full depth: with 40% less, `flow_fly` kept less than half of that gain on
  the small arrays where we tested it.
* **Moving fewer atoms fewer times pays.** On the 100 × 100 array `flow_fly` picks up an atom
  about 12,000 times per shot, against 1,700 for `net_fly`. Its atoms get hot, and it needs 28
  cooling cycles, 57 ms, where `net_fly` needs one.
* **No planner fills every site at this size.** They end with 16 to 25 empty sites out of
  about 4,000, which is roughly what the last image alone loses.

Smaller arrays with more shots, and each published algorithm on the array its paper used, are
in [docs/results.md](docs/results.md) and [docs/literature.md](docs/literature.md).

## How to add a custom algorithm

A planner is a function that takes the array and the target and returns a list of moves.
`RectMove(row, col, height, width, down, right)` picks up a rectangle whose top-left site is
`(row, col)` and shifts it. This one moves single atoms:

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
        moves.append(ap.RectMove(a, b, 1, 1, r - a, c - b))
        occ[a, b], occ[r, c] = False, True
    return moves
```

First check that it always fills the target with legal moves, then compare it with other
planners on the same random loadings:

```bash
python -c "import aodplan as ap; ap.check_planner('my_planners.py:nearest_first')"
python scripts/evaluate.py --planners net_fly my_planners.py:nearest_first \
    --task zone --size 12 24 --rows 5 --load 0.55 --shots 100
```

Add `--arch four` for the four-AOD device. The full guide is
[docs/adding-a-planner.md](docs/adding-a-planner.md), and Tutorial 16 works through an
example.

## Getting the RF waveforms

You can also use the package just to turn a move into the signals that drive the AODs:

```python
import aodplan as ap
from aodplan.physics import FOUR_AOD_CONFIG, make_path
from aodplan.rf import compile_move

move = ap.RectMove(r0=4, c0=5, M=2, N=3, dr=6, dc=8)       # 2 x 3 atoms, down 6, right 8
path = make_path(move.dr, move.dc, "L", duration=200e-6)   # columns first, then rows
program = compile_move(move, path, FOUR_AOD_CONFIG)

t, waves = program.sample(625e6)     # samples for each AOD: "Ax", "Bx", "Ay", "By"
```

`program.tweezers(t, FOUR_AOD_CONFIG)` works backwards from the RF to the tweezer positions and
focal shifts, which is a useful check. Leave out `FOUR_AOD_CONFIG` to get the two waveforms
of a crossed pair. Tools for tone phases, amplitude equalization and phase continuity are in
`aodplan.rf.correction`. Tutorials 9, 22 and 23 cover all of this.

## Replacing atoms lost during an experiment

Filling the array is not the end of the problem. Atoms are also lost while an experiment runs, and
a long experiment has to keep replacing them. `aodplan.ops` asks how little AOD time per
round is enough to keep up.

It simulates a 10,000-site array holding 12 surface-code patches, with spare atoms in lanes
between them. In every round atoms are lost at random, some patches move for randomly
scheduled gates, and the planner gets a fixed time window to refill the gaps. It does not
simulate a quantum algorithm or a decoder. The planners here are separate from the ones above.

| Average number of empty qubit sites | 1 ms window | 0.75 ms | 0.55 ms |
|---|---:|---:|---:|
| `relay` (plans the whole window at once) | 0.17 | 0.66 | 3.9 |
| `staged` (fills holes one by one) | 0.21 | 0.97 | 36 |
| `refill_nearest` (simplest) | 3.0 | 197 | 320 |

About five atoms are lost per round, which assumes loss rates several times better than
today's. See [docs/operation.md](docs/operation.md).

## Assumptions and limits

* Atoms are classical, tweezers are Gaussian, images make no mistakes, and each handoff loses a
  fixed fraction of the atoms.
* A cooling cycle removes 84% of the excess energy in 2 ms and loses no atoms.
* Moves are rigid rectangles. If your AODs can move tones independently, algorithms that move
  scattered rows will do better than they do here.
* The hardware numbers come from one paper and typical values. Set your own in
  `PhysicsConfig`.
* The full-size results average 10 shots.
* The neural networks were trained on small arrays and do worse on large ones.

## Tutorials

The notebooks in [tutorials/](tutorials/README.md) build everything up from the beginning. If
you are new to this, start with 1 to 5. After that, pick the topic you need:

| Topic | Notebooks |
|---|---|
| Basics | [1 Atoms, tweezers and AODs](tutorials/01_atoms_tweezers_and_aods.ipynb) · [2 Rules of a move](tutorials/02_the_rules_of_a_move.ipynb) · [3 Time and cost](tutorials/03_time_and_cost.ipynb) · [4 Writing a planner](tutorials/04_writing_a_planner.ipynb) · [5 Benchmarking](tutorials/05_benchmarking.ipynb) · [6 A large array](tutorials/06_net_fly_on_a_large_array.ipynb) |
| AODs and RF | [7 Ghost tweezers](tutorials/07_ghost_tweezers.ipynb) · [9 RF waveforms](tutorials/09_rf_waveforms.ipynb) · [10 The chirp lens](tutorials/10_acoustic_lensing.ipynb) · [22 Driving the AODs](tutorials/22_driving_the_aods.ipynb) · [23 Four AODs](tutorials/23_four_aods.ipynb) |
| Simulating the atoms | [11 Survival and heating](tutorials/11_transport_survival.ipynb) · [12 Paths through the lattice](tutorials/12_paths_through_the_lattice.ipynb) · [13 The full simulation](tutorials/13_the_physics_referee.ipynb) · [15 A turned array](tutorials/15_a_diagonal_array.ipynb) |
| Algorithms | [16 Your own algorithm](tutorials/16_adding_a_planner.ipynb) · [21 Published algorithms](tutorials/21_published_algorithms.ipynb) · [8 A CNN for the FPGA](tutorials/08_a_cnn_for_the_fpga.ipynb) · [14 A CNN that picks moves](tutorials/14_cnn_policy.ipynb) |
| Replacing lost atoms | [17 The machine](tutorials/17_a_running_machine.ipynb) · [18 Round after round](tutorials/18_refilling_lost_atoms.ipynb) · [19 The benchmark](tutorials/19_the_operational_benchmark.ipynb) · [20 A better planner](tutorials/20_a_planner_near_the_bound.ipynb) |

## Citing

See [CITATION.cff](CITATION.cff). If you use the chirp-lens or four-AOD model, please also cite
Lu, Song *et al.* (2026). The code is under the MIT license.

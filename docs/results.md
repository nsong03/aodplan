# Benchmark results

Two benchmarks: **Preparation** (fill an array; the physics referee and the fast
model below) and **Operational** (keep a running machine supplied; at the end).

## Under the physics referee (v2)

Each planner played the same random loadings per task, as full episodes: 200 shots
on the aligned tasks, 100 on the rotated one. Default physics
([physics.md](physics.md)): each move gets the duration with the lowest expected
cost on its measured survival curve, up to three feedback rounds, 10 ms images.
Cost is rearrangement time plus 10 ms per empty target site at the end
(`GradeWeights()`). Images draw from their own random stream, so on a given shot
every planner's k-th image loses the same sites. "vs `net_fly`" is the mean paired
difference per shot and its standard error (`benchmark.compare`).

Reproduce with:

```bash
export AODPLAN_KERNEL_DIR=kernels
P="net_fly flow_fly cnn_flow cnn_policy li2025_ppm assignment rect_fly_hybrid net_fly(c_kill=10)"
python scripts/evaluate.py --planners $P --task square --size 14 --side 8 --shots 200 --workers 2
python scripts/evaluate.py --planners $P --task zone --size 12 24 --rows 5 --load 0.55 \
    --shots 200 --workers 2
python scripts/evaluate.py --planners $P --task zone --size 12 24 --rows 5 --load 0.55 \
    --shots 100 --workers 2 --angle 45
```

Raw tables: `benchmarks/results/physics_*_raw.csv`. A shot's result depends only
on its number, so runs can be split across machines (`PhysicsBenchmark(first_shot=...)`)
and concatenated.

**Centred square:** 14 x 14 array at 60% loading, centred 8 x 8 target (64 sites).

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `flow_fly` | **28.8** | −1.3 ± 0.3 | 97% | 1.51 | 15.4 | 3.4 | 1.8 | 41 |
| `net_fly(c_kill=10)` | 28.9 | −1.2 ± 0.3 | 97% | 1.52 | 15.3 | 3.4 | 1.8 | 41 |
| `net_fly` | 30.1 | | 96% | 1.62 | 15.5 | 3.5 | 2.1 | 42 |
| `li2025_ppm` | 30.6 | +0.5 ± 0.4 | 96% | 1.53 | 23.8 | 4.9 | 1.7 | 44 |
| `cnn_flow` | 30.6 | +0.5 ± 0.4 | 95% | 1.56 | 20.4 | 4.5 | 1.9 | 42 |
| `cnn_policy` | 30.8 | +0.7 ± 0.4 | 94% | 1.57 | 20.1 | 4.5 | 1.9 | 42 |
| `rect_fly_hybrid` | 33.4 | +3.3 ± 0.5 | 96% | 1.61 | 15.3 | 6.8 | 2.0 | 43 |
| `assignment` | 33.6 | +3.5 ± 0.6 | 94% | 1.68 | 30.2 | 6.2 | 2.1 | 46 |

**Storage zone:** 12 x 24 array at 55% loading, bottom 5 rows as the target (120 sites).

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | **39.8** | −3.4 ± 0.6 | 84% | 1.84 | 30.5 | 9.1 | 3.0 | 46 |
| `flow_fly` | 40.5 | −2.7 ± 0.8 | 84% | 1.88 | 30.5 | 9.2 | 3.0 | 46 |
| `net_fly` | 43.3 | | 80% | 2.10 | 30.9 | 9.3 | 4.3 | 48 |
| `cnn_policy` | 43.6 | +0.3 ± 0.9 | 83% | 1.88 | 44.7 | 12.4 | 3.0 | 48 |
| `cnn_flow` | 44.0 | +0.7 ± 0.9 | 83% | 1.90 | 44.9 | 12.5 | 3.0 | 49 |
| `li2025_ppm` | 47.1 | +3.8 ± 0.9 | 83% | 1.95 | 56.1 | 15.1 | 3.2 | 50 |
| `assignment` | 49.7 | +6.5 ± 0.9 | 82% | 2.08 | 62.3 | 16.2 | 3.5 | 50 |
| `rect_fly_hybrid` | 52.5 | +9.3 ± 0.8 | 80% | 2.02 | 29.8 | 19.4 | 3.3 | 43 |

**Storage zone, array turned 45 degrees** (`Lattice(angle=45)`): the same loadings,
100 shots. Lattice rows run along the AOD diagonal that ramps both AODs the same
way, and every planned move is carried out one atom at a time (rectangles are not
tone grids in a rotated array, [physics.md](physics.md#array-orientation)). Moves
counts these single-atom moves.

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn_policy` | **43.8** | −4.8 ± 0.9 | 82% | 1.95 | 56.8 | 11.7 | 3.2 | 45 |
| `cnn_flow` | 44.1 | −4.6 ± 1.0 | 82% | 1.96 | 56.6 | 11.9 | 3.1 | 45 |
| `net_fly(c_kill=10)` | 45.1 | −3.6 ± 0.8 | 81% | 1.94 | 56.4 | 12.8 | 3.1 | 45 |
| `flow_fly` | 45.7 | −3.0 ± 0.9 | 81% | 1.94 | 58.3 | 13.5 | 3.3 | 45 |
| `li2025_ppm` | 45.8 | −2.8 ± 1.2 | 81% | 2.04 | 61.7 | 12.3 | 3.4 | 44 |
| `assignment` | 48.4 | −0.2 ± 1.2 | 78% | 2.13 | 67.5 | 13.6 | 3.6 | 44 |
| `net_fly` | 48.7 | | 77% | 2.20 | 57.8 | 13.3 | 4.5 | 46 |
| `rect_fly_hybrid` | 69.0 | +20.3 ± 1.1 | 75% | 2.29 | 57.1 | 31.8 | 4.2 | 48 |

**Reading these numbers.**

* **Images dominate on small arrays.** Each costs 10 ms, while a whole round of
  motion takes 3 to 20 ms. An image loses each atom with probability 0.53%, so on
  the 120-site zone even a perfect plan needs a second round on about half the
  shots: no planner can average fewer than about 1.7 rounds there.
* **`flow_fly` beats `net_fly` on all three tasks**, by 1.3 to 3.0 ms per shot.
  `net_fly` plans with `c_kill = 3` and loses about one atom per shot to planned
  collisions on the zones (0.3 on the square); `flow_fly`, planning with
  `c_kill = 10`, loses none, and needs fewer rounds (1.88 against 2.10 on the zone).
* **That part needs no new planner:** `net_fly(c_kill=10)` does as well as
  `flow_fly` under the physics (`net_fly(c_kill=10)` minus `flow_fly`, per shot:
  +0.1 ± 0.2 ms on the square, −0.7 ± 0.7 on the zone, −0.6 ± 0.3 on the rotated
  zone). `flow_fly`'s conveyor moves pay under the fast model on large arrays, not
  on these small ones, where motion is a quarter of the clock or less.
* **Earlier tables with 10 shots were noise.** In 2.1, `li2025_ppm` was 7 ms
  ahead of `net_fly` on the square; with 200 shots it is 0.5 ± 0.4 behind. A 1 ms
  difference needs a few hundred shots: the paired standard error is about 5 ms
  divided by the square root of the number of shots on the square, 11 ms on the
  zone.
* **The CNN students** are within noise of each other and of `net_fly` on the
  aligned tasks. On the rotated array, where every move is made one atom at a
  time, they are the cheapest: they never collide, and their moves take the least
  motion time (11.7 ms per shot, against 12.8 for `net_fly(c_kill=10)`).
* **Turning the array helps planners that move few atoms at a time** and hurts
  those that rely on wide parallel moves: `rect_fly_hybrid` spends 12 ms more
  motion per shot, `li2025_ppm` and `assignment` 2.5 to 3 ms less. A planner
  written for a rotated array (moving lines along the lattice diagonals, the only
  clean tone grids there) has not been tried.

## Under the fast model (v1 rules)

`net_fly`'s rows were rerun with v2, which breaks its ties deterministically; the
other planners are unchanged from v1. `flow_fly` and `cnn_flow` were added in 2.2.

Every planner was run on the same random loadings (paired shots) and scored with the
default weights: 10 per move, 1 per site of distance, 10 per lost atom
(`CostWeights()`). Time is the summed physical time of the moves on the default
hardware (3 µm pitch, 2750 m/s², 15 µs transfer); it does not include planning.

Reproduce with:

```bash
python benchmarks/run_benchmark.py storage --shots 20
python benchmarks/run_benchmark.py square --shots 10
# or only some planners, with a paired comparison:
python scripts/evaluate.py --referee fast --planners net_fly flow_fly --task zone \
    --size 50 200 --rows 20 --load 0.55 --shots 20 --workers 2
```

The raw tables are in [benchmarks/results/](../benchmarks/results/).

### Storage zone

A 50 x 200 array loaded at 55%; the target is the bottom 20 rows (4,000 sites).
20 shots. Mean ± standard deviation.

| Planner | Cost | Moves | Time (ms) | Atoms lost | Cheapest on |
|---|---:|---:|---:|---:|---:|
| `flow_fly` | **27,686 ± 940** | 960 | **167** | 28 | 18 / 20 |
| `net_fly(c_kill=10)` | 29,121 ± 630 | 916 | 171 | 14 | 2 |
| `net_fly` | 29,736 ± 765 | 906 | 171 | 73 | 0 |
| `li2025_ppm` | 52,577 ± 1,576 | 1,726 | 272 | 0 | 0 |
| `cnn_flow` | 53,213 ± 1,552 | 1,759 | 300 | 0 | 0 |
| `assignment` | 62,805 ± 2,569 | 2,001 | 309 | 0 | 0 |
| `cnn` | 68,602 ± 2,954 | 2,182 | 332 | 0 | 0 |
| `rect_fly_hybrid` | 94,566 ± 3,345 | 875 | 394 | 0 | 0 |
| `rect_fly_fast` | 116,011 ± 3,940 | 1,090 | 480 | 0 | 0 |
| `compression` | 183,583 ± 5,631 | 6,913 | 953 | 0 | 0 |
| `parallel_sweep` | 2.04 M | 155 k | 10,238 | 0 | 0 |
| `wang2023_tetris` | 2.98 M | 233 k | 15,078 | 0 | 0 |
| `psca` | 3.02 M | 237 k | 15,280 | 0 | 0 |
| `zhang2025_pcfa` | fails | | | | |

`zhang2025_pcfa` assumes a square target and raises an error on this layout.

### Centred square

A 100 x 100 array loaded at 60%; the target is a 60 x 60 square in the middle
(3,600 sites). 10 shots.

| Planner | Cost | Moves | Time (ms) | Atoms lost | Cheapest on |
|---|---:|---:|---:|---:|---:|
| `flow_fly` | **19,708 ± 287** | 854 | **120** | 29 | 10 / 10 |
| `net_fly(c_kill=10)` | 24,216 ± 466 | 772 | 143 | 53 | 0 |
| `net_fly` | 25,049 ± 553 | 764 | 144 | 134 | 0 |
| `li2025_ppm` | 39,424 ± 787 | 1,395 | 209 | 0 | 0 |
| `cnn_flow` | 44,741 ± 1,095 | 1,429 | 280 | 0 | 0 |
| `assignment` | 47,525 ± 1,065 | 1,679 | 245 | 0 | 0 |
| `cnn` | 59,162 ± 1,129 | 2,029 | 296 | 0 | 0 |
| `rect_fly_hybrid` | 59,827 ± 1,362 | 761 | 296 | 0 | 0 |
| `rect_fly_fast` | 67,320 ± 1,686 | 903 | 333 | 0 | 0 |
| `wang2023_tetris` | 266,360 ± 10,434 | 9,013 | 1,352 | 0 | 0 |
| `psca` | 266,642 ± 10,577 | 9,036 | 1,354 | 0 | 0 |
| `compression` | 271,133 ± 3,014 | 8,481 | 1,372 | 0 | 0 |
| `zhang2025_pcfa` | 278,052 ± 2,645 | 8,928 | 1,405 | 0 | 0 |
| `parallel_sweep` | 1.06 M | 84 k | 5,448 | 0 | 0 |

### Reading these numbers

**`flow_fly` is the cheapest planner in this package**, on 18 of the 20 storage
shots and every square shot. Paired with `net_fly` it costs 6.9% less on the
storage zone (2,050 ± 230 per shot) and 21% less on the centred square
(5,340 ± 170), with fewer atoms lost.
Its moves that slide holes toward the reservoir pay most on the square, whose
holes can be up to 30 sites from the nearest spare atom. It plans in 23 to 28 s
per shot in Python, against 17 to 22 s for `net_fly`. On arrays this large its
carry price (`carry_price`) is zero; see the physics results for small arrays.

**`net_fly` is next**, about 35-45% cheaper and a third faster than the best
published planner we implemented (`li2025_ppm`). Both are greedy planners, so
neither is a claim of optimality.

**They trade a few atoms for speed.** `net_fly` makes a lossy move when it saves
more than the atoms are worth at its planning weight `c_kill = 3`; it loses about
73 atoms on the storage zone, 2% of the target. `flow_fly` plans with
`c_kill = 10`, the scoring weight, and loses 28. Part of `flow_fly`'s gain is that
weight, so the table includes `net_fly(c_kill=10)`: it is 2.1% and 3.3% cheaper
than `net_fly`, and `flow_fly` is 4.9% (1,435 ± 203) and 18.6% (4,508 ± 135)
cheaper again. The rest is the potential and the moves it allows.

**The CNN students are far from their teachers at this size.** `cnn_flow` was
trained on arrays of 10 to 18 sites; at 50 x 200 it costs 1.9 times as much as
`flow_fly` and plans slowest of all in Python (one network pass per move), though
an FPGA would run each pass in microseconds (Tutorial 14). Train on larger arrays
for large targets (`scripts/distill.py --size 16 48`).

**The line planners pay for their hardware model.** They were designed for a model
in which any set of rows or columns can move independently. Under our rules a
move is a solid rectangle, so each of their moves is split into several:

| Planner | Ideal cost (their model) | Real cost (our rules) | Moves per ideal move |
|---|---:|---:|---:|
| `li2025_ppm`, storage zone | 11,696 | 52,577 | 5.1 |
| `assignment`, storage zone | 28,902 | 62,805 | 2.6 |
| `li2025_ppm`, centred square | 26,443 | 39,424 | 1.6 |
| `assignment`, centred square | 40,991 | 47,525 | 1.2 |

In its own model `li2025_ppm` would beat `net_fly` on the storage zone. The gap is
the price of the AOD's tone grid, which is why a planner should be designed for the
real move rules from the start.

**The CNN is a fast matching step, not a better planner.** `cnn` predicts the
matching with a small network and routes it like `assignment`. Its plans cost 9%
more than `assignment`'s on the storage zone and 24% more on the centred square
(it was trained on arrays up to 64 x 64). What it buys is time: the matching is
one fixed-size pass, about 0.74 G multiply-accumulates for 10,000 sites, instead of
a Hungarian solve. See [hardware.md](hardware.md) and Tutorial 8.

**Planning is still slow.** `net_fly` takes about 20 s per shot in Python on these
arrays, against about 1 s for the line planners. Making the planner fast enough to
run between shots is the next step.


## Operational

Shor's algorithm for 15 (12 patches of distance 11, 202,752 rounds) on the projected
machine (docs/operation.md), 8 paired shots of 2,000 rounds each (200 of warmup),
seeds 0-7: every planner sees the same losses on a shot.

```
python scripts/operate.py --planners refill_nearest refill_lines staged \
    examples/my_ops.py:nearest_then_gravity relay --task shor15 --shots 8 --workers 2 --baseline staged
python scripts/operate.py ... --task shor15_fast
python scripts/operate.py ... --task shor15_tight
```

The floor is what a planner would reach if every hole were refilled before the
next round started (docs/operation.md, Bounds); it leaves out data atoms lost in
gates, which every planner pays, so no planner can reach it.

`shor15`, 1 ms refill window per band (rounds of 2.06 ms; 7.0 min of wall-clock time
for the algorithm):

| Planner | failures per run | paired diff vs `staged` | success | time to a correct answer (min) | holes open (data + ancilla) | moves per round | fewest spares |
|---|---:|---:|---:|---:|---:|---:|---:|
| `relay` | **0.404** | -0.0005 ± 0.0002 | **0.667** | **10.43** | 0.027 + 0.14 | 32.1 | 3,498 |
| `staged` | 0.405 | | 0.667 | 10.44 | 0.007 + 0.21 | 39.0 | 3,395 |
| `nearest_then_gravity` | 0.453 | +0.049 ± 0.003 | 0.635 | 11.0 | 0.065 + 1.38 | 40.0 | 2,604 |
| `refill_lines` | 0.524 | +0.119 ± 0.007 | 0.592 | 11.8 | 0.163 + 2.56 | 4.9 | 1,054 |
| `refill_nearest` | 0.630 | +0.225 ± 0.085 | 0.533 | 13.5 | 0.139 + 2.86 | 5.0 | 1,030 |
| floor | 0.396 | | 0.673 | 10.35 | 0 | | |

`shor15_fast`, 0.75 ms window (rounds of 1.81 ms; 6.1 min for the algorithm):

| Planner | failures per run | paired diff vs `staged` | success | time to a correct answer (min) | holes open |
|---|---:|---:|---:|---:|---:|
| `relay` | **0.376** | -0.0081 ± 0.0004 (8 of 8 shots lower) | **0.687** | **8.91** | 0.66 |
| `staged` | 0.384 | | 0.681 | 8.98 | 0.97 |
| `refill_lines` | 10.9 | | 2 x 10^-5 | 3 x 10^5 | 26.6 |
| `nearest_then_gravity` | 1,263 | | 0 | never | 28.0 |
| `refill_nearest` | 21,432 | | 0 | never | 196.5 |
| floor | 0.355 | | 0.701 | 8.73 | 0 |

`shor15_tight`, 0.55 ms window (rounds of 1.61 ms; 5.4 min for the algorithm):

| Planner | failures per run | success | time to a correct answer (min) | holes open |
|---|---:|---:|---:|---:|
| `relay` | **0.439** | **0.644** | **8.45** | 3.91 |
| `staged` | 851 | 0 | never | 35.6 |
| `refill_lines` | 23,711 | 0 | never | 268 |
| `nearest_then_gravity` | 24,473 | 0 | never | 264 |
| `refill_nearest` | 26,031 | 0 | never | 320 |
| floor | 0.324 | 0.723 | 7.53 | 0 |

What the tables say:

* At 1 ms the window is generous: `relay` and `staged` are within 2% of the floor
  and of each other (`relay` is lower on 6 of 8 shots, by 0.1%). The planners that
  only refill empty the lanes in a few hundred rounds and then fetch every atom from
  the reservoir, 20-70 rows away; 2-3 holes stay open per round.
  `nearest_then_gravity` keeps the bottom of the reservoir full, which helps the
  first row of patches only.
* The prize is a shorter window, which shortens the algorithm if the planner keeps
  up. `staged` falls behind at about 0.6 ms with a quarter to a third of each band's
  window unused: it fills holes one by one, nearest spare first, and leaves gaps no
  refill fits in. `relay` packs the window as a knapsack, fills lines of holes with
  one move when a backlog lines up, and restocks a lane with one collision-free
  column shift at any depth. At 0.55 ms it keeps 0.44 failures per run and reaches a
  correct answer in 8.45 min on average, 19% faster than at 1 ms.
* Each band faces about 0.33 ms of refill work per round even with every lane full
  (Tutorial 20). `relay` is busy about 80% of a 0.55 ms window, and the holes that
  wait are queueing: arrivals are random. At 0.5 ms it keeps up on two seeds of four,
  at 0.45 ms on none.
* Today's machine (`shor15_today`) cannot run the algorithm: about 26 atoms are lost
  per round, the refills settle with about 270 holes open, and at 0.5% physical
  error d = 11 is far too small (d = 41 would be needed). In that overloaded regime
  `staged`'s greedy lines leave fewer holes open than `relay`.

Window sweep: 4 seeds of 2,000 rounds per window (`benchmarks/results/ops_window_sweep.csv`).
"Kept up" counts the seeds with fewer than one expected failure; times are medians.

| window (ms) | floor: failures, time (min) | `relay`: failures, time | kept up | `staged`: failures, time | kept up |
|---:|---|---|---:|---|---:|
| 1.00 | 0.396, 10.35 | 0.404, 10.44 | 4 of 4 | 0.405, 10.44 | 4 of 4 |
| 0.85 | 0.371, 9.36 | 0.386, 9.50 | 4 of 4 | 0.388, 9.51 | 4 of 4 |
| 0.75 | 0.355, 8.73 | 0.376, 8.91 | 4 of 4 | 0.384, 8.98 | 4 of 4 |
| 0.65 | 0.339, 8.12 | 0.389, 8.53 | 4 of 4 | 0.453, 9.10 | 4 of 4 |
| 0.60 | 0.332, 7.82 | 0.411, 8.46 | 4 of 4 | 1.21, 18.9 | 1 of 4 |
| 0.55 | 0.324, 7.53 | 0.439, **8.44** | 4 of 4 | 575, never | 0 of 4 |
| 0.50 | 0.317, 7.24 | 1.06, 16.7 | 2 of 4 | 10,141, never | 0 of 4 |
| 0.45 | 0.310, 6.96 | 7,149, never | 0 of 4 | 22,040, never | 0 of 4 |

The shortest time to a correct answer is `relay`'s at 0.55-0.6 ms (8.4-8.5 min), 6%
below the best `staged` reaches (8.98 min at 0.75 ms) and 19% below either at 1 ms.

The 2,000-round runs are a hundredth of the algorithm; the extrapolation assumes the
steady state after the warmup holds. Logical errors come from a fit with a
conservative rule for missing atoms, not from a decoder (docs/operation.md).

## Published algorithms on their papers' scenarios (2.5)

Each of the 19 algorithms added in 2.5, and the published ones before them, runs
on the scenario its paper designed it for (`aodplan.scenarios`), under both
referees; results, the check against the papers' own numbers, and how a paper's
"move" maps onto this package's hardware are in
[literature.md](literature.md).

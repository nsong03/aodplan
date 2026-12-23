# Benchmark results

The full simulation (`aodplan.env`) is the reference. The fast formula (`ap.simulate`) is a
quick estimate. The refill benchmark (`aodplan.ops`) is at the end.


## Full-size arrays, crossed pair and four AODs

Full simulation, 3 shots each. These are the reference results; the fast-model tables
further down are quick estimates and rank some planners differently. Details in
[architectures.md](architectures.md).

**50 × 200 array, bottom 20 rows as the target (4,000 sites)**

| | Score: crossed → four | Motion (ms) | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 758 → 490 | 491 → 264 | 23 → 19 | 245 → 202 | 1,961 |
| `li2025_ppm` | 1,091 → 642 | 821 → 408 | 23 → 19 | 284 → 196 | 1,994 |
| `flow_fly` | 1,359 → 689 | 632 → 299 | 69 → 35 | 486 → 302 | 7,245 |
| `assignment` | 1,257 → 709 | 970 → 463 | 25 → 21 | 344 → 214 | 2,392 |
| `cimring2023_redrec` | 1,535 → 807 | 945 → 460 | 55 → 31 | 384 → 233 | 5,529 |
| `sturm2026` | 1,567 → 840 | 950 → 473 | 58 → 33 | 396 → 253 | 5,687 |

**100 × 100 array, central 60 × 60 as the target (3,600 sites)**

| | Score: crossed → four | Motion (ms) | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 671 → 435 | 438 → 218 | 19 → 18 | 317 → 272 | 1,724 |
| `li2025_ppm` | 849 → 530 | 612 → 304 | 20 → 19 | 258 → 191 | 1,576 |
| `assignment` | 1,102 → 583 | 768 → 357 | 29 → 19 | 346 → 212 | 2,005 |
| `sturm2026` | 1,008 → 637 | 771 → 403 | 20 → 19 | 317 → 238 | 3,863 |
| `cimring2023_redrec` | 2,959 → 1,184 | 979 → 444 | 194 → 70 | 618 → 326 | 8,404 |
| `flow_fly` | 3,328 → 1,892 | 684 → 286 | 260 → 157 | 984 → 608 | 20,855 |

## Small arrays, full simulation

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

## Fast formula (quick estimates)

No atoms are simulated here: a formula prices each move (docs/rules.md). Useful for quick
comparisons, but it has no temperature, and it ranks `flow_fly` too high on large arrays.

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

12 surface-code patches of distance 11 on the projected machine
(docs/operation.md), with random logical gates; 8 paired shots of 2,000 rounds each (200 of warmup),
seeds 0-7: every planner sees the same losses on a shot. "Predicted errors" is the logical error from the
scaling formula over a fixed reference length of 202,752 rounds; no quantum algorithm
or decoder is simulated.

```
python scripts/operate.py --planners refill_nearest refill_lines staged \
    examples/my_ops.py:nearest_then_gravity relay --task refill_1000us --shots 8 --workers 2 --baseline staged
python scripts/operate.py ... --task refill_750us
python scripts/operate.py ... --task refill_550us
```

The floor is what a planner would reach if every hole were refilled before the
next round started (docs/operation.md, Bounds); it leaves out data atoms lost in
gates, which every planner pays, so no planner can reach it.

`refill_1000us`, 1 ms refill window per band (rounds of 2.06 ms):

| Planner | predicted errors | paired diff vs `staged` | holes open (data + ancilla) | moves per round | fewest spares |
|---|---:|---:|---:|---:|---:|
| `relay` | **0.404** | -0.0005 ± 0.0002 | 0.027 + 0.14 | 32.1 | 3,498 |
| `staged` | 0.405 | | 0.007 + 0.21 | 39.0 | 3,395 |
| `nearest_then_gravity` | 0.453 | +0.049 ± 0.003 | 0.065 + 1.38 | 40.0 | 2,604 |
| `refill_lines` | 0.524 | +0.119 ± 0.007 | 0.163 + 2.56 | 4.9 | 1,054 |
| `refill_nearest` | 0.630 | +0.225 ± 0.085 | 0.139 + 2.86 | 5.0 | 1,030 |
| floor | 0.396 | | 0 | | |

`refill_750us`, 0.75 ms window (rounds of 1.81 ms):

| Planner | predicted errors | paired diff vs `staged` | holes open |
|---|---:|---:|---:|
| `relay` | **0.376** | -0.0081 ± 0.0004 (8 of 8 shots lower) | 0.66 |
| `staged` | 0.384 | | 0.97 |
| `refill_lines` | 10.9 | | 26.6 |
| `nearest_then_gravity` | 1,263 | | 28.0 |
| `refill_nearest` | 21,432 | | 196.5 |
| floor | 0.355 | | 0 |

`refill_550us`, 0.55 ms window (rounds of 1.61 ms):

| Planner | predicted errors | holes open |
|---|---:|---:|
| `relay` | **0.439** | 3.91 |
| `staged` | 851 | 35.6 |
| `refill_lines` | 23,711 | 268 |
| `nearest_then_gravity` | 24,473 | 264 |
| `refill_nearest` | 26,031 | 320 |
| floor | 0.324 | 0 |

What the tables say:

* At 1 ms the window is generous: `relay` and `staged` are within 2% of the floor
  and of each other (`relay` is lower on 6 of 8 shots, by 0.1%). The planners that
  only refill empty the lanes in a few hundred rounds and then fetch every atom from
  the reservoir, 20-70 rows away; 2-3 holes stay open per round.
  `nearest_then_gravity` keeps the bottom of the reservoir full, which helps the
  first row of patches only.
* A shorter window shortens every round, if the planner keeps up. `staged` falls behind
  at about 0.6 ms with a quarter to a third of each band's window unused: it fills
  holes one by one, nearest spare first, and leaves gaps no refill fits in. `relay`
  packs the window as a knapsack, fills lines of holes with one move when a backlog
  lines up, and restocks a lane with one collision-free column shift at any depth. It
  keeps up at 0.55 ms, where a round is 22% shorter than at 1 ms.
* Each band faces about 0.33 ms of refill work per round even with every lane full
  (Tutorial 20). `relay` is busy about 80% of a 0.55 ms window, and the holes that
  wait are queueing: arrivals are random. At 0.5 ms it keeps up on two seeds of four,
  at 0.45 ms on none.
* Today's machine (`refill_today`) cannot be kept supplied: about 26 atoms are lost
  per round, the refills settle with about 270 holes open, and at 0.5% physical
  error d = 11 is far too small (d = 41 would be needed). In that overloaded regime
  `staged`'s greedy lines leave fewer holes open than `relay`.

Window sweep: 4 seeds of 2,000 rounds per window
(`benchmarks/results/ops_window_sweep.csv`), medians. "Kept up" counts the seeds with a
predicted error below 1.

| window (ms) | floor: errors | `relay`: holes open | errors | kept up | `staged`: holes open | errors | kept up |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.396 | 0.16 | 0.404 | 4 of 4 | 0.21 | 0.405 | 4 of 4 |
| 0.85 | 0.371 | 0.41 | 0.386 | 4 of 4 | 0.52 | 0.388 | 4 of 4 |
| 0.75 | 0.355 | 0.66 | 0.376 | 4 of 4 | 0.96 | 0.384 | 4 of 4 |
| 0.65 | 0.339 | 1.68 | 0.389 | 4 of 4 | 3.53 | 0.453 | 4 of 4 |
| 0.60 | 0.332 | 2.81 | 0.411 | 4 of 4 | 11.80 | 1.21 | 1 of 4 |
| 0.55 | 0.324 | 3.88 | 0.439 | 4 of 4 | 35.10 | 575 | 0 of 4 |
| 0.50 | 0.317 | 8.14 | 1.06 | 2 of 4 | 68.07 | 1.01e+04 | 0 of 4 |
| 0.45 | 0.310 | 53.10 | 7.15e+03 | 0 of 4 | 142.41 | 2.2e+04 | 0 of 4 |

Logical errors come from a scaling formula with a conservative rule for missing atoms,
not from a decoder (docs/operation.md).

## Published algorithms on their papers' scenarios (2.5)

Each of the 19 algorithms added in 2.5, and the published ones before them, runs
on the scenario its paper designed it for (`aodplan.scenarios`), under both
referees; results, the check against the papers' own numbers, and how a paper's
"move" maps onto this package's hardware are in
[literature.md](literature.md).

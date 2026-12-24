# Benchmark results

The full simulation (`aodplan.env`) is the reference. The fast formula (`ap.simulate`) is a
quick estimate. The refill benchmark (`aodplan.ops`) is at the end.


## Full-size arrays, crossed pair and four AODs

Full simulation, 10 shots each. These are the reference results; the fast-model tables
further down are quick estimates and rank some planners differently. Details in
[architectures.md](architectures.md).

Score is total time in ms (motion, images, cooling) plus 10 ms per empty target site. The
planner's own computing time is not included. A cooling cycle takes 2 ms
([physics.md](physics.md#cooling-between-moves)).

**50 × 200 array, bottom 20 rows as the target (4,000 sites)**

| | Score: crossed → four | Motion (ms) | Cooling cycles | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 647 → 474 | 396 → 223 | 0 → 0 | 21 → 21 | 218 → 189 | 1,954 |
| `flow_fly` | 686 → 494 | 410 → 230 | 6 → 1 | 22 → 22 | 256 → 224 | 6,005 |
| `li2025_ppm` | 906 → 596 | 640 → 353 | 2 → 0 | 22 → 20 | 246 → 188 | 1,966 |
| `sturm2026` | 949 → 575 | 684 → 327 | 1 → 0 | 22 → 21 | 258 → 183 | 5,077 |
| `cimring2023_redrec` | 954 → 576 | 692 → 325 | 0 → 0 | 22 → 21 | 259 → 183 | 5,090 |
| `assignment` | 1,067 → 650 | 707 → 404 | 44 → 0 | 23 → 21 | 281 → 194 | 2,318 |

**100 × 100 array, central 60 × 60 as the target (3,600 sites)**

| | Score: crossed → four | Motion (ms) | Cooling cycles | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 603 → 406 | 357 → 187 | 1 → 0 | 20 → 18 | 307 → 262 | 1,702 |
| `flow_fly` | 649 → 432 | 332 → 186 | 28 → 0 | 22 → 21 | 279 → 237 | 11,881 |
| `li2025_ppm` | 737 → 494 | 507 → 270 | 0 → 0 | 19 → 18 | 234 → 181 | 1,560 |
| `sturm2026` | 797 → 489 | 566 → 273 | 1 → 0 | 19 → 18 | 250 → 183 | 3,822 |
| `cimring2023_redrec` | 906 → 538 | 569 → 284 | 24 → 0 | 25 → 21 | 261 → 195 | 6,550 |
| `assignment` | 940 → 525 | 594 → 324 | 50 → 0 | 20 → 16 | 282 → 192 | 1,941 |

`net_fly(c_kill=10)` has the best score on both arrays. `flow_fly` is behind it by
39 ± 10 ms and 46 ± 20 ms per shot with the crossed pair (6% and 8%), and by 20 ± 10 and
26 ± 15 ms with four AODs. The other planners are at least 80 ms behind on every array and
architecture.

## Small arrays, full simulation

Each planner played the same random loadings per task, as full episodes: 200 shots
on the aligned tasks, 100 on the rotated one. Default physics
([physics.md](physics.md)): each move gets the duration with the lowest expected
cost on its measured survival curve, up to three feedback rounds, 10 ms images, and a 2 ms
cooling cycle when an atom to be moved is expected at 80 µK or more.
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

Raw tables: `benchmarks/results/physics_*_raw.csv`. A shot's random
numbers depend only on its number, so runs can be split across machines
(`PhysicsBenchmark(first_shot=...)`) and concatenated.

**Centred square:** 14 x 14 array at 60% loading, centred 8 x 8 target (64 sites).

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Cooling (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flow_fly` | **28.3** | −1.3 ± 0.4 | 96% | 1.48 | 15.3 | 2.8 | 0.2 | 1.8 | 20 |
| `net_fly(c_kill=10)` | 28.8 | −0.8 ± 0.3 | 96% | 1.52 | 15.3 | 2.9 | 0.1 | 1.9 | 20 |
| `li2025_ppm` | 29.3 | −0.3 ± 0.7 | 96% | 1.47 | 23.8 | 4.1 | 0.0 | 1.8 | 20 |
| `net_fly` | 29.6 |  | 95% | 1.60 | 15.5 | 2.9 | 0.1 | 2.2 | 20 |
| `cnn_policy` | 29.9 | +0.3 ± 0.6 | 97% | 1.52 | 20.1 | 3.9 | 0.3 | 1.9 | 20 |
| `cnn_flow` | 30.2 | +0.6 ± 0.7 | 98% | 1.57 | 20.4 | 3.9 | 0.3 | 2.0 | 20 |
| `assignment` | 31.1 | +1.5 ± 0.7 | 96% | 1.46 | 29.7 | 5.3 | 0.7 | 1.8 | 20 |
| `rect_fly_hybrid` | 31.5 | +1.9 ± 0.6 | 96% | 1.50 | 15.2 | 5.8 | 0.1 | 1.9 | 20 |

**Storage zone:** 12 x 24 array at 55% loading, bottom 5 rows as the target (120 sites).

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Cooling (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flow_fly` | **40.2** | −3.0 ± 0.8 | 85% | 2.00 | 30.7 | 8.2 | 0.4 | 3.1 | 20 |
| `net_fly(c_kill=10)` | 40.8 | −2.4 ± 0.6 | 82% | 2.04 | 30.7 | 8.1 | 0.2 | 3.3 | 20 |
| `cnn_policy` | 42.7 | −0.5 ± 0.8 | 86% | 1.95 | 45.1 | 11.0 | 0.3 | 3.0 | 20 |
| `net_fly` | 43.2 |  | 82% | 2.23 | 31.1 | 8.2 | 0.2 | 4.4 | 20 |
| `cnn_flow` | 44.1 | +0.9 ± 1.0 | 84% | 2.08 | 45.2 | 11.1 | 0.2 | 3.3 | 20 |
| `li2025_ppm` | 46.1 | +2.9 ± 0.8 | 84% | 1.98 | 56.0 | 13.7 | 0.6 | 3.1 | 20 |
| `rect_fly_hybrid` | 47.2 | +4.0 ± 0.8 | 86% | 1.98 | 29.8 | 15.8 | 0.0 | 3.1 | 20 |
| `assignment` | 48.5 | +5.3 ± 0.8 | 84% | 2.08 | 62.2 | 15.0 | 0.5 | 3.3 | 20 |

**Storage zone, array turned 45 degrees** (`Lattice(angle=45)`): the same loadings,
100 shots. Lattice rows run along the AOD diagonal that ramps both AODs the same
way, and every planned move is carried out one atom at a time (rectangles are not
tone grids in a rotated array, [physics.md](physics.md#array-orientation)). Moves
counts these single-atom moves.

| Planner | Cost (ms) | vs `net_fly` | Success | Rounds | Moves | Motion (ms) | Cooling (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn_policy` | **41.1** | −6.0 ± 1.2 | 86% | 1.90 | 56.7 | 10.2 | 0.0 | 3.0 | 20 |
| `li2025_ppm` | 42.4 | −4.7 ± 1.3 | 85% | 1.93 | 61.0 | 9.9 | 1.5 | 3.0 | 20 |
| `cnn_flow` | 42.8 | −4.3 ± 1.1 | 82% | 1.99 | 56.6 | 10.3 | 0.0 | 3.2 | 20 |
| `net_fly(c_kill=10)` | 43.3 | −3.9 ± 1.1 | 83% | 2.02 | 56.5 | 11.1 | 0.0 | 3.2 | 20 |
| `flow_fly` | 44.4 | −2.7 ± 1.1 | 84% | 2.08 | 58.3 | 11.5 | 0.1 | 3.3 | 20 |
| `assignment` | 45.9 | −1.3 ± 1.0 | 82% | 2.05 | 67.2 | 10.7 | 2.1 | 3.3 | 20 |
| `net_fly` | 47.1 |  | 79% | 2.28 | 57.9 | 11.4 | 0.0 | 4.6 | 20 |
| `rect_fly_hybrid` | 59.7 | +12.6 ± 1.4 | 81% | 2.13 | 56.8 | 25.8 | 0.0 | 3.7 | 20 |

**Reading these numbers.**

* **Images dominate on small arrays.** Each costs 10 ms, while a whole round of
  motion takes 2 to 14 ms. An image loses each atom with probability 0.53%, so on
  the 120-site zone even a perfect plan needs a second round on about half the
  shots; the best planners here average 1.9 to 2.0 rounds.
* **Cooling hardly matters here.** Few atoms move often enough to get hot, and the cycles
  take about 2 ms per shot at most.
* **`flow_fly` beats `net_fly` on all three tasks**, by 1.3 to 3.0 ms per shot.
  `net_fly` plans with `c_kill = 3` and loses about one atom per shot to planned
  collisions on the zones; `flow_fly`, planning with `c_kill = 10`, loses none, and needs
  fewer rounds (2.00 against 2.23 on the zone).
* **That part needs no new planner:** `net_fly(c_kill=10)` does as well as
  `flow_fly` under the physics (`flow_fly` minus `net_fly(c_kill=10)`, per shot:
  −0.4 ± 0.4 ms on the square, −0.5 ± 0.6 on the zone, +1.1 ± 1.0 on the rotated
  zone).
* **Small differences need many shots.** The paired standard error is about 6 ms
  divided by the square root of the number of shots on the square, 11 ms on the
  zone, so a 1 ms difference needs a few hundred shots.
* **The CNN students** are within noise of each other and of `net_fly` on the
  aligned tasks. On the rotated array, where every move is made one atom at a
  time, `cnn_policy` has the lowest mean cost: it never plans a collision, and it needs the
  fewest rounds. Its lead over `net_fly(c_kill=10)` there is 2.2 ± 1.1 ms.
* **Turning the array helps planners that move few atoms at a time** and hurts
  those that rely on wide parallel moves: `rect_fly_hybrid` spends 10 ms more
  motion per shot, `li2025_ppm` and `assignment` about 4 ms less. A planner
  written for a rotated array (moving lines along the lattice diagonals, the only
  clean tone grids there) has not been tried.

## Fast formula (quick estimates)

No atoms are simulated here: a formula prices each move (docs/rules.md). Useful for quick
comparisons, but it has no temperature and no images, and on large arrays it ranks
`flow_fly` first where the full simulation does not.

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
carry price (`carry_price`) is zero. The full simulation does not confirm this lead: there
`net_fly(c_kill=10)` is ahead (top of this page).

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

Each of the 19 algorithms added in 2.5 (two of them in their authors' own code), and the
published ones before them, runs
on the scenario its paper designed it for (`aodplan.scenarios`), under both
referees; results, the check against the papers' own numbers, and how a paper's
"move" maps onto this package's hardware are in
[literature.md](literature.md).

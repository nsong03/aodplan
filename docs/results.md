# Benchmark results

## Under the physics referee (v2)

Each planner played the same 10 random loadings per task, as full episodes. Default
physics ([physics.md](physics.md)): each move gets the duration with the lowest
expected cost on its measured survival curve, up to three feedback rounds, 10 ms
images. Cost is rearrangement time plus 10 ms per empty target site at the end
(`GradeWeights()`). Means over 10 shots.

Reproduce with:

```bash
export AODPLAN_KERNEL_DIR=kernels
P="net_fly cnn_policy li2025_ppm rect_fly_hybrid assignment"
python scripts/evaluate.py --planners $P --task square --size 14 --side 8 --shots 10 --workers 2
python scripts/evaluate.py --planners $P --task zone --size 12 24 --rows 5 --load 0.55 \
    --shots 10 --workers 2
python scripts/evaluate.py --planners $P --task zone --size 12 24 --rows 5 --load 0.55 \
    --shots 10 --workers 2 --angle 45
```

Raw tables: `benchmarks/results/physics_*_raw.csv`.

**Centred square:** 14 x 14 array at 60% loading, centred 8 x 8 target.

| Planner | Cost (ms) | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `li2025_ppm` | **25.7** | 10 / 10 | 1.1 | 23.6 | 4.7 | 0.5 | 41 |
| `net_fly` | 32.7 | 9 / 10 | 1.8 | 16.7 | 3.7 | 1.8 | 43 |
| `assignment` | 33.2 | 9 / 10 | 1.5 | 30.2 | 6.2 | 1.4 | 44 |
| `cnn_policy` | 34.4 | 9 / 10 | 1.9 | 20.5 | 4.4 | 1.6 | 43 |
| `rect_fly_hybrid` | 38.5 | 8 / 10 | 1.9 | 16.3 | 7.5 | 2.1 | 45 |


**Storage zone:** 12 x 24 array at 55% loading, bottom 5 rows as the target.

| Planner | Cost (ms) | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn_policy` | **39.5** | 9 / 10 | 1.6 | 45.4 | 12.5 | 1.5 | 48 |
| `net_fly` | 40.2 | 9 / 10 | 2.0 | 31.4 | 9.2 | 2.0 | 48 |
| `assignment` | 42.5 | 9 / 10 | 1.5 | 60.0 | 15.5 | 1.6 | 47 |
| `li2025_ppm` | 44.1 | 9 / 10 | 1.7 | 55.4 | 15.1 | 1.4 | 48 |
| `rect_fly_hybrid` | 47.9 | 9 / 10 | 1.7 | 30.1 | 19.9 | 2.2 | 42 |


**Storage zone, array turned 45 degrees** (`Lattice(angle=45)`): the same loadings.
Lattice rows run along the AOD diagonal that ramps both AODs the same way, and every
planned move is carried out one atom at a time (rectangles are not tone grids in a
rotated array, [physics.md](physics.md#array-orientation)). Moves counts these
single-atom moves.

| Planner | Cost (ms) | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn_policy` | **41.1** | 8 / 10 | 1.7 | 56.4 | 11.1 | 2.1 | 44 |
| `assignment` | 44.1 | 9 / 10 | 1.9 | 65.9 | 13.1 | 2.5 | 44 |
| `li2025_ppm` | 45.3 | 7 / 10 | 1.9 | 60.8 | 12.3 | 2.3 | 44 |
| `net_fly` | 46.9 | 8 / 10 | 2.1 | 55.9 | 11.9 | 2.5 | 47 |
| `rect_fly_hybrid` | 69.0 | 7 / 10 | 2.2 | 56.4 | 33.0 | 3.1 | 47 |


Paired by shot, rotated minus aligned (mean ± standard error):

| Planner | Motion time (ms) | Cost (ms) |
|---|---:|---:|
| `li2025_ppm` | −2.8 ± 0.3 | +1.2 ± 6.2 |
| `assignment` | −2.5 ± 0.4 | +1.5 ± 6.9 |
| `cnn_policy` | −1.4 ± 0.3 | +1.6 ± 5.4 |
| `net_fly` | +2.8 ± 0.6 | +6.8 ± 5.7 |
| `rect_fly_hybrid` | +13.1 ± 1.6 | +21.1 ± 6.6 |


**Reading these numbers.**

* **Images dominate on small arrays.** Each costs 10 ms, while a whole round of
  motion is a few milliseconds. A plan that loses an atom in the target pays for at
  least one more round. The 0.5% loss per image alone gives a defect now and then.
* **The best planner depends on the geometry.** `li2025_ppm` wins the centred square,
  where it needs almost no second rounds. On the storage zone `cnn_policy` and
  `net_fly` lead, within noise of each other: wide moves save the most motion time
  there.
* **The CNN policy tracks its teacher.** It costs 5% more than `net_fly` on the
  square and 2% less on the zone, where it lost fewer atoms. It plans with one
  fixed-size forward pass per move (Tutorial 14). The zone's 24-site width is larger
  than anything in its training data (10-18 sites).
* **Turning the array helps planners that move few atoms at a time** and hurts those
  that rely on wide parallel moves. Single-atom moves along a rotated row are
  faster, so `li2025_ppm`, `assignment` and `cnn_policy` save 1.4 to 2.8 ms of
  motion per shot. `net_fly` and `rect_fly_hybrid` lose their parallelism and spend
  3 and 13 ms more. Only `rect_fly_hybrid`'s change in total cost is larger than the
  noise of 10 shots. A planner written for a rotated array (moving lines along the
  lattice diagonals, the only clean tone grids there) has not been tried.
* **Ten shots per task are few.** Differences of a few ms are within the noise;
  `scripts/evaluate.py` runs hundreds of shots in parallel.

## Under the fast model (v1 rules)

`net_fly`'s rows were rerun with v2, which breaks its ties deterministically; the
other planners are unchanged from v1.

Every planner was run on the same random loadings (paired shots) and scored with the
default weights: 10 per move, 1 per site of distance, 10 per lost atom
(`CostWeights()`). Time is the summed physical time of the moves on the default
hardware (3 µm pitch, 2750 m/s², 15 µs transfer); it does not include planning.

Reproduce with:

```bash
python benchmarks/run_benchmark.py storage --shots 20
python benchmarks/run_benchmark.py square --shots 10
```

The raw tables are in [benchmarks/results/](../benchmarks/results/).

### Storage zone

A 50 x 200 array loaded at 55%; the target is the bottom 20 rows (4,000 sites).
20 shots. Mean ± standard deviation.

| Planner | Cost | Moves | Time (ms) | Atoms lost | Cheapest on |
|---|---:|---:|---:|---:|---:|
| `net_fly` | **29,736 ± 765** | 906 | **171** | 73 | 20 / 20 |
| `li2025_ppm` | 52,577 ± 1,576 | 1,726 | 272 | 0 | 0 |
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
| `net_fly` | **25,049 ± 553** | 764 | **144** | 134 | 10 / 10 |
| `li2025_ppm` | 39,424 ± 787 | 1,395 | 209 | 0 | 0 |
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

**`net_fly` is the cheapest planner in this package on every shot of both tasks**,
about 35-45% cheaper and a third faster than the best published planner we
implemented (`li2025_ppm`). It is a greedy planner, so this is not a claim that it is optimal.

**It trades a few atoms for speed.** `net_fly` makes a lossy move when it saves more
than the atoms are worth at `c_kill = 10`. It loses about 73 atoms on the storage
zone, 2% of the target. Raise `c_kill` in `CostWeights` to make it more careful (Tutorial 5).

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

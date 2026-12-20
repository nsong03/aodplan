# Benchmark results

## Under the physics referee (v2)

Each planner played the same 10 random loadings per task, as full episodes. Default
physics ([physics.md](physics.md)): survival-based scheduling at 0.999, up to three
feedback rounds, 10 ms images. Cost is rearrangement time plus 10 ms per empty
target site at the end (`GradeWeights()`). Means over 10 shots.

Reproduce with:

```bash
export AODPLAN_KERNEL_DIR=kernels
python scripts/evaluate.py --planners net_fly cnn_policy li2025_ppm rect_fly_hybrid \
    assignment --task square --size 14 --side 8 --shots 10 --workers 2
python scripts/evaluate.py --planners net_fly cnn_policy li2025_ppm rect_fly_hybrid \
    assignment --task zone --size 12 24 --rows 5 --load 0.55 --shots 10 --workers 2
```

Raw tables: `benchmarks/results/physics_*_raw.csv`.

**Centred square:** 14 x 14 array at 60% loading, centred 8 x 8 target.

| Planner | Cost (ms) | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `li2025_ppm` | **25.0** | 10 / 10 | 1.1 | 23.6 | 4.0 | 0.5 | 47 |
| `net_fly` | 34.6 | 8 / 10 | 1.9 | 16.9 | 3.6 | 2.3 | 51 |
| `cnn_policy` | 37.1 | 9 / 10 | 2.2 | 21.1 | 4.1 | 2.5 | 49 |
| `assignment` | 41.4 | 9 / 10 | 1.7 | 30.2 | 12.4 | 1.5 | 49 |
| `rect_fly_hybrid` | 44.1 | 6 / 10 | 2.1 | 17.0 | 8.1 | 3.6 | 47 |

**Storage zone:** 12 x 24 array at 55% loading, bottom 5 rows as the target.

| Planner | Cost (ms) | Success | Rounds | Moves | Motion (ms) | Atoms lost | Final temp (µK) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `net_fly` | **39.6** | 9 / 10 | 2.0 | 31.7 | 8.6 | 2.2 | 48 |
| `cnn_policy` | 42.9 | 9 / 10 | 2.0 | 46.2 | 11.9 | 2.5 | 49 |
| `li2025_ppm` | 56.1 | 7 / 10 | 1.9 | 56.6 | 24.1 | 2.4 | 49 |
| `rect_fly_hybrid` | 58.1 | 8 / 10 | 1.9 | 30.6 | 27.1 | 3.1 | 42 |
| `assignment` | 61.4 | 9 / 10 | 1.9 | 61.4 | 31.4 | 2.8 | 50 |

**Reading these numbers.**

* **Images dominate on small arrays.** Each costs 10 ms, while a whole round of
  motion is a few milliseconds. A plan that loses an atom in the target pays for at
  least one more round. The 0.5% loss per image alone gives a defect now and then.
* **The best planner depends on the geometry.** `li2025_ppm` wins the centred square,
  where it needs almost no second rounds. `net_fly` wins the storage zone, where its
  wide moves save the most motion time.
* **The CNN policy tracks its teacher.** It costs 7-8% more than `net_fly` on both
  tasks, and beats every other planner on the storage zone. It plans with one
  fixed-size forward pass per move (Tutorial 14). The zone's 24-site width is larger
  than anything in its training data (10-18 sites).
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

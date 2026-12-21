# Published algorithms on their own scenarios

aodplan 2.5 reimplements 19 more published rearrangement algorithms (33 planners
in all) and benchmarks each on the scenario its paper designed it for: the
paper's array, target and loading probability (`aodplan.scenarios`). This page
explains how the reimplementations relate to the papers, checks them against the
numbers the papers report, and gives the results.

Reproduce:

```bash
python benchmarks/run_literature.py --shots 30 --workers 2   # fast model, paper scale
python benchmarks/run_literature.py --physics --shots 6      # physics referee, small versions
python benchmarks/paper_check.py --shots 100                 # against the papers' numbers
```

The atommovr planners (`vala2005_bc`, `harle2026_genbalance`) run the authors'
own code and need atommovr, installed from its repository
(`pip install "atommovr @ git+https://github.com/bernienlab/atommovr"`); without it
they are skipped.

## How a paper's algorithm becomes a planner here

**Single-tweezer algorithms** move one atom per operation. In the papers the
tweezer travels along lattice links and must not pass over a filled trap, so a
blocked move is split into obstacle-free moves (the obstacle goes into the target
and the source atom takes its place; Barredo et al. 2016). The planners keep that
rule when they plan, so their move counts are the papers' own. This package's
referee lets a moving tweezer pass between sites, so the extra moves the rule
causes are a real cost of the algorithm, not of the referee.

**Multi-tweezer algorithms** emit one `ParallelMove` per AOD operation as the
paper counts it: one pick-up, every atom carried to its own destination, one
put-down. The benchmark records that count as **paper ops**. The hardware here
moves only rigid, gap-free rectangles, so `legalize` splits each operation into
rectangles of atoms that share a displacement and sit next to each other, ordered
so that nothing lands on an atom that has not left yet. The referee scores those
**hardware moves**. Papers whose tones move by different amounts, or whose rows
and columns are not adjacent, lose most in that split.

Four multi-tweezer planners from earlier versions (`psca`, `wang2023_tetris`,
`zhang2025_pcfa`, `li2025_ppm`) were ported before 2.5 and plan in line moves (one
shift per move); their paper ops count line moves, not the papers' operations,
and they are not reworked here.

## Do the reimplementations reproduce their papers?

Where a paper states a number this package can compute on the same scenario
(100 feasible shots; 20 for PCA at N = 900, Sturm et al. and the three line-move
ports):

| Paper | Quantity | Paper | Here |
|---|---|---|---|
| Schymik 2020 | compression moves, 14x14 target (bound N = 196) | <= 196; 195 in their example | 188 (max 196) |
| Schymik 2020 | shortest-moves-first moves, same target | 444 in their example | 307 |
| Schymik 2020 | LSAP2 moves | about the same as compression | 203 |
| Sheng 2021 | HCA moves per defect, 14x14 at 50% | about 1 | 1.15 |
| Sheng 2021 | HCA moves per defect, 5x6 in 8x8 | about 1 | 1.07 |
| Zhu 2024 | PCA captures, N = 196 | 70.6 (their fits) | 70.2 |
| Zhu 2024 | PCA captures, N = 900 | 225.2 (their fits) | 236.5 |
| Sturm 2026 | median atoms per parallel move, 32x32 | 13 | 8 |
| Tian 2023 | PSCA moves at 15 tweezers, 15x15 at 75% | 29.61 | 229 (line moves; see above) |
| Zhang 2025 | PCFA steps, 20x20 target | typically < 30 | 440 (line moves) |
| Li 2025 | PPM steps, 1,024 atoms | 35 | 360 (line moves; array our choice) |
| Endres 2016 | frequency sweeps | 1 | 1 |

The single-tweezer counts and PCA agree with their papers. The shortest-moves-first
count is lower than Schymik's single example because the reservoir here is the
full 20x20 square around the target; the ordering (it needs about 1.6 times
compression's moves) is the paper's. `sturm2026` moves fewer atoms per
operation than the experiment, which also redistributes atoms into bands for
later rounds; its paper-op count is therefore an upper bound on theirs.
The three line-move ports count every shift of every line; the papers count a
step that moves many rows or columns at once, so those rows only show how far
the ports are from the papers' parallelism.

## Results: fast model at the paper's scale

30 paired shots per scenario (60 for targets of 60 sites or fewer, where many shots
load too few atoms: the shots column counts the feasible ones). Success is the
fraction of feasible shots whose target ends full. Time is the AOD execution time
of the hardware moves. `flow_fly` and `assignment` ran on every scenario as
baselines (`net_fly` too where it is fast enough); all rows are in
`benchmarks/results/literature_fast.csv`.

| Scenario | Array, target, loading | Planner | Success | Paper ops | Hardware moves | Time (ms) | `flow_fly` time (ms) |
|---|---|---|---|---|---|---|---|
| `endres2016_1d` | 1x100, 50 sites, 60% | `endres2016` | 100% (60) | 1 | 24 | 4.0 | 105.8 |
| `barredo2016_5x5` | 7x7, 25 sites, 50% | `barredo2016` | 100% (27) | 20 | 20 | 1.4 | 0.7 |
| `barredo2016_checker50` | 10x10, 50 sites, 50% | `barredo2016` | 100% (26) | 29 | 29 | 1.9 | 1.4 |
|  |  | `schymik2020_lsap1` | 100% (26) | 26 | 26 | 1.7 |  |
|  |  | `schymik2020_lsap2` | 100% (26) | 27 | 27 | 1.7 |  |
| `lee2017_3x3` | 7x7, 9 sites, 50% | `assignment` | 100% (60) | 4 | 5 | 0.3 | 0.2 |
| `ohl_de_mello2019_10x10` | 19x19, 100 sites, 53% | `ohl_de_mello2019` | 100% (30) | 105 | 105 | 7.5 | 2.4 |
|  |  | `barredo2016` | 100% (30) | 114 | 114 | 7.7 |  |
| `schymik2020_14x14` | 20x20, 196 sites, 55% | `schymik2020_compression` | 100% (28) | 188 | 188 | 17.1 | 5.6 |
|  |  | `schymik2020_lsap1` | 100% (28) | 255 | 255 | 18.6 |  |
|  |  | `schymik2020_lsap2` | 100% (28) | 205 | 205 | 16.4 |  |
|  |  | `barredo2016` | 100% (28) | 310 | 310 | 21.3 |  |
| `sheng2021_5x6` | 8x8, 30 sites, 53% | `sheng2021_hca` | 100% (52) | 15 | 15 | 1.5 | 0.8 |
|  |  | `sheng2021_asa` | 100% (52) | 15 | 15 | 1.5 |  |
|  |  | `ohl_de_mello2019` | 100% (52) | 23 | 23 | 1.7 |  |
| `sheng2021_14x14` | 21x21, 196 sites, 50% | `sheng2021_hca` | 100% (28) | 112 | 112 | 15.3 | 6.2 |
|  |  | `sheng2021_asa` | 100% (28) | 167 | 167 | 16.4 |  |
|  |  | `ohl_de_mello2019` | 100% (28) | 296 | 296 | 22.2 |  |
| `ebadi2021_256` | 30x34, 256 sites, 55% | `ebadi2021` | 100% (30) | 50 | 275 | 22.8 | 6.4 |
| `tian2023_15x15` | 20x20, 225 sites, 75% | `psca` | 100% (30) | 233 | 340 | 26.8 | 3.6 |
| `tetris_pca_30x30` | 44x44, 900 sites, 50% | `wang2023_tetris` | 100% (30) | 1661 | 5021 | 407.3 | 36.2 |
|  |  | `zhu2024_pca` | 100% (30) | 237 | 725 | 83.2 |  |
| `zhu2024_14x14` | 21x21, 196 sites, 50% | `zhu2024_pca` | 100% (28) | 71 | 136 | 13.0 | 6.2 |
|  |  | `wang2023_tetris` | 100% (28) | 309 | 564 | 45.3 |  |
| `cooper_32x64` | 64x32, 1024 sites, 60% | `cimring2023_redrec` | 100% (30) | 33 | 410 | 41.6 | 33.8 |
|  |  | `afiouni2025_bird` | 100% (30) | 71 | 414 | 42.5 |  |
| `elsabeh2023_16x32` | 32x16, 256 sites, 60% | `elsabeh2023_aro` | 100% (30) | 417 | 417 | 29.3 | 7.0 |
|  |  | `cimring2023_redrec` | 100% (30) | 18 | 105 | 8.8 |  |
|  |  | `afiouni2025_bird` | 100% (30) | 37 | 106 | 9.3 |  |
| `guo2024_30x30` | 50x50, 900 sites, 50% | `compression` | 100% (30) | 1550 | 2040 | 271.3 | 31.6 |
| `savola2025_40x40` | 50x50, 1600 sites, 70% | `savola2025_atlas` | 100% (30) | 111 | 671 | 63.1 | 38.1 |
| `sturm2026_32x32` | 43x43, 1024 sites, 70% | `sturm2026` | 100% (30) | 98 | 312 | 27.9 | 20.3 |
| `harle2026_12x12` | 16x16, 144 sites, 60% | `harle2026_parhungarian` | 100% (26) | 19 | 155 | 11.0 | 3.7 |
|  |  | `harle2026_parlbap` | 100% (26) | 16 | 155 | 11.0 |  |
|  |  | `vala2005_bc` | 100% (26) | 43 | 118 | 8.5 |  |
|  |  | `harle2026_genbalance` | 100% (26) | 122 | 139 | 10.8 |  |
|  |  | `assignment` | 100% (26) | 71 | 81 | 6.7 |  |
| `zhang2025_20x20` | 20x42, 400 sites, 50% | `zhang2025_pcfa` | 100% (26) | 438 | 470 | 54.3 | 19.4 |
| `li2025_32x32` | 47x47, 1024 sites, 50% | `li2025_ppm` | 100% (30) | 367 | 535 | 69.8 | 41.8 |

What the table says:

* **Every published planner fills its target on every feasible shot, with no
  atom lost.** `flow_fly`, which allows lossy moves when they pay, loses about one
  atom per shot on the largest scenarios and fills every feasible shot except on
  the 1D chain (98%).
* **On its own scenario, no published planner is faster than `flow_fly` under this
  package's rules.** The closest are the column-based ones: red-rec (1.23 times
  `flow_fly`'s time on its 32x64 scenario, 1.25 on 16x32), bird (1.25, 1.33),
  Sturm et al. 2026 (1.37), ATLAS (1.65) and PPM (1.67). The single-tweezer
  algorithms need 1.2 to 4.2 times its time (LSAP1 on the checkerboard the least,
  aro the most); PCFA 2.8, Ebadi et al. 3.5, PSCA 7.5, QRM 8.6 and the Tetris port
  7.3 to 11.3 times. The exception is the 1D chain, where
  `endres2016`'s one sweep (24 rigid blocks, 4.0 ms) beats `flow_fly` (106 ms;
  `flow_fly` was never tuned for a 1D array).
* **Paper ops and hardware moves disagree most for the parallel papers.** red-rec
  needs 33 operations on its scenario and 410 rigid moves; ATLAS 111 and 671;
  Ebadi et al. 50 and 275. These algorithms count an operation whose tweezers move
  by different amounts, or along rows and columns that are not adjacent, as one;
  this package's AODs make one rigid rectangle per move. Whether real hardware can
  do the papers' operations at the papers' speed is the open question the
  contiguous-rectangle rule takes a side on.
* **Within a paper, the rankings agree with the paper.** Compression beats
  shortest-moves-first on compact targets (17.1 ms against 21.3 ms) and
  LSAP1 and LSAP2 beat it on the checkerboard. HCA uses the fewest moves of
  Sheng et al.'s three. Bird and red-rec end within 2% of each other in time
  (bird needs twice the operations); Afiouni et al. find bird slightly better under
  loss, which this lossless model leaves out.

## Results: physics referee on the small versions

Each scenario's shrunken version (`Scenario.small`: same shape of problem, about
the same surplus of atoms) under the physics referee: every move scheduled,
losses sampled, up to three image-and-replan rounds. Six shots per scenario
(twelve for targets of 40 sites or fewer); shots that load too few atoms are left
out, so the shots column counts the ones played. Time is the whole episode,
images included. All rows: `benchmarks/results/literature_physics.csv`.

| Scenario (small version) | Planner | Shots | Success | Fill | Rounds | Moves | Time (ms) | Lost | `flow_fly` success, time (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `endres2016_1d` (1x30, 15 sites) | `endres2016` | 10 | 100% | 1.000 | 1.00 | 8 | 22.2 | 0.1 | 100%, 21.6 |
| `barredo2016_checker50` (8x8, 32 sites) | `barredo2016` | 4 | 100% | 1.000 | 1.25 | 17 | 24.8 | 0.8 | 100%, 24.4 |
|  | `schymik2020_lsap1` | 4 | 100% | 1.000 | 1.25 | 16 | 24.6 | 0.8 |  |
|  | `schymik2020_lsap2` | 4 | 100% | 1.000 | 1.25 | 16 | 24.6 | 0.8 |  |
| `ohl_de_mello2019_10x10` (10x10, 25 sites) | `ohl_de_mello2019` | 6 | 100% | 1.000 | 1.17 | 18 | 24.3 | 0.8 | 100%, 24.8 |
|  | `barredo2016` | 6 | 100% | 1.000 | 1.17 | 20 | 24.6 | 0.8 |  |
| `schymik2020_14x14` (11x11, 49 sites) | `schymik2020_compression` | 6 | 100% | 1.000 | 1.17 | 43 | 27.9 | 0.7 | 100%, 24.6 |
|  | `schymik2020_lsap1` | 6 | 100% | 1.000 | 1.17 | 43 | 28.2 | 0.7 |  |
|  | `schymik2020_lsap2` | 6 | 100% | 1.000 | 1.17 | 45 | 28.0 | 0.7 |  |
|  | `barredo2016` | 6 | 100% | 1.000 | 1.17 | 49 | 28.9 | 0.8 |  |
| `sheng2021_14x14` (11x11, 49 sites) | `sheng2021_hca` | 6 | 100% | 1.000 | 1.17 | 30 | 28.1 | 0.7 | 100%, 30.6 |
|  | `sheng2021_asa` | 6 | 100% | 1.000 | 1.17 | 33 | 28.2 | 0.8 |  |
|  | `ohl_de_mello2019` | 6 | 100% | 1.000 | 1.17 | 47 | 29.3 | 0.8 |  |
| `ebadi2021_256` (12x14, 49 sites) | `ebadi2021` | 6 | 67% | 0.993 | 2.33 | 68 | 45.6 | 3.7 | 100%, 26.0 |
| `tian2023_15x15` (10x10, 49 sites) | `psca` | 6 | 17% | 0.946 | 2.67 | 110 | 59.4 | 7.5 | 100%, 25.4 |
| `tetris_pca_30x30` (16x16, 100 sites) | `wang2023_tetris` | 6 | 0% | 0.780 | 2.17 | 490 | 182.1 | 38.2 | 100%, 34.5 |
|  | `zhu2024_pca` | 6 | 83% | 0.998 | 1.83 | 71 | 42.8 | 2.8 |  |
| `cooper_32x64` (24x12, 144 sites) | `cimring2023_redrec` | 6 | 83% | 0.998 | 1.83 | 66 | 43.2 | 3.3 | 83%, 41.0 |
|  | `afiouni2025_bird` | 6 | 83% | 0.998 | 2.33 | 67 | 48.8 | 4.0 |  |
| `elsabeh2023_16x32` (20x10, 100 sites) | `elsabeh2023_aro` | 6 | 100% | 1.000 | 2.17 | 120 | 53.2 | 4.8 | 100%, 32.1 |
|  | `cimring2023_redrec` | 6 | 100% | 1.000 | 2.00 | 48 | 40.3 | 2.7 |  |
|  | `afiouni2025_bird` | 6 | 100% | 1.000 | 1.33 | 45 | 33.3 | 1.5 |  |
| `guo2024_30x30` (16x16, 100 sites) | `compression` | 6 | 0% | 0.815 | 2.50 | 454 | 193.9 | 35.3 | 100%, 34.5 |
| `savola2025_40x40` (14x14, 121 sites) | `savola2025_atlas` | 6 | 67% | 0.997 | 2.33 | 72 | 49.9 | 4.0 | 100%, 31.0 |
| `sturm2026_32x32` (14x14, 100 sites) | `sturm2026` | 6 | 100% | 1.000 | 1.67 | 36 | 33.2 | 2.2 | 100%, 29.6 |
| `harle2026_12x12` (10x10, 49 sites) | `harle2026_parhungarian` | 6 | 100% | 1.000 | 1.83 | 42 | 35.0 | 1.5 | 100%, 26.6 |
|  | `harle2026_parlbap` | 6 | 100% | 1.000 | 1.50 | 43 | 31.8 | 1.3 |  |
|  | `vala2005_bc` | 6 | 67% | 0.990 | 2.17 | 50 | 40.8 | 2.8 |  |
|  | `harle2026_genbalance` | 6 | 100% | 1.000 | 1.83 | 44 | 35.7 | 1.5 |  |
|  | `assignment` | 6 | 100% | 1.000 | 1.83 | 32 | 35.0 | 1.3 |  |
| `zhang2025_20x20` (8x18, 64 sites) | `zhang2025_pcfa` | 5 | 80% | 0.994 | 2.00 | 76 | 49.8 | 2.4 | 100%, 28.9 |
| `li2025_32x32` (16x16, 100 sites) | `li2025_ppm` | 6 | 100% | 1.000 | 1.67 | 52 | 39.5 | 2.3 | 100%, 34.5 |

What the table says:

* **Imaging dominates the clock on arrays this small**, so planners that finish in
  one round end within a few milliseconds of each other. Some single-tweezer
  planners finish slightly ahead of `flow_fly` here (HCA 28.1 ms against 30.6 on
  the Sheng scenario, where `flow_fly` needed a second round more often); with six
  shots these differences are within the noise.
* **What separates planners is loss.** The three earlier ports whose line moves
  legalize into hundreds of rigid moves fail: QRM-style `compression` (454 moves,
  35 atoms lost per shot, no shot filled), `wang2023_tetris` (490 moves, none
  filled) and `psca` (110 moves, one shot in six filled). The other two earlier
  ports do better: `li2025_ppm` fills every shot, and `zhang2025_pcfa`, on the
  paper's own 8x18 example, four of five.
* **Of the 2.5 reimplementations, most fill every played shot**; those that miss
  some are the ones with the most moves or carried atoms: ATLAS and `ebadi2021`
  (four of six), Balance & Compact (four of six), red-rec, bird and PCA (five of
  six; `flow_fly` also fills five of six on the red-rec scenario).

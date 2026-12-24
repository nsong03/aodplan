# Published algorithms on their own scenarios

aodplan 2.5 added 19 published rearrangement algorithms, 17 reimplemented from their papers
and two in their authors' own code. With six simplified ports from earlier versions, 25
published algorithms are benchmarked on the scenario each paper designed its algorithm for:
the paper's array, target and loading probability (`aodplan.scenarios`). This page explains
how the implementations relate to the papers, checks them against the numbers the papers
report, and gives the results.

Reproduce:

```bash
python benchmarks/run_literature.py --shots 30 --workers 2   # fast model, paper scale
python benchmarks/run_literature.py --physics --shots 30     # physics referee, small versions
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
losses sampled, atoms cooled when needed, up to three image-and-replan rounds. 30 shots per
scenario (60 for targets of 40 sites or fewer); shots that load too few atoms are left
out, so the shots column counts the ones played. Time is the whole episode,
images included. The last column is the paired difference in cost (time plus 10 ms per empty
target site) and its standard error. All rows: `benchmarks/results/literature_physics.csv`.

| Scenario (small version) | Planner | Shots | Success | Rounds | Moves | Time (ms) | Atoms lost | Cost vs `flow_fly` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `endres2016_1d` (1x30, 15 sites) | `endres2016` | 53 | 98% | 1.19 | 7 | 23.7 | 0.4 | +1.0 ± 0.7 |
|  | `flow_fly` | 53 | 98% | 1.13 | 4 | 22.7 | 0.3 |  |
| `barredo2016_checker50` (8x8, 32 sites) | `barredo2016` | 27 | 81% | 1.26 | 19 | 25.0 | 0.8 | +3.2 ± 1.3 |
|  | `schymik2020_lsap1` | 27 | 81% | 1.22 | 18 | 24.3 | 0.8 | +2.6 ± 1.3 |
|  | `schymik2020_lsap2` | 27 | 89% | 1.15 | 18 | 23.5 | 0.6 | +0.7 ± 0.7 |
|  | `flow_fly` | 27 | 93% | 1.15 | 12 | 23.2 | 0.6 |  |
| `ohl_de_mello2019_10x10` (10x10, 25 sites) | `ohl_de_mello2019` | 60 | 100% | 1.27 | 18 | 25.1 | 0.8 | +1.7 ± 0.5 |
|  | `barredo2016` | 60 | 100% | 1.30 | 20 | 25.6 | 0.9 | +2.3 ± 0.6 |
|  | `flow_fly` | 60 | 100% | 1.22 | 7 | 23.4 | 0.8 |  |
| `schymik2020_14x14` (11x11, 49 sites) | `schymik2020_compression` | 30 | 100% | 1.47 | 43 | 30.2 | 1.1 | +3.0 ± 1.0 |
|  | `schymik2020_lsap1` | 30 | 97% | 1.47 | 41 | 30.0 | 1.2 | +3.2 ± 1.2 |
|  | `schymik2020_lsap2` | 30 | 100% | 1.40 | 44 | 29.4 | 1.0 | +2.2 ± 1.0 |
|  | `barredo2016` | 30 | 97% | 1.60 | 46 | 32.4 | 1.3 | +5.5 ± 1.7 |
|  | `flow_fly` | 30 | 100% | 1.47 | 14 | 27.2 | 1.1 |  |
| `sheng2021_14x14` (11x11, 49 sites) | `sheng2021_hca` | 28 | 100% | 1.39 | 28 | 29.2 | 0.9 | +1.1 ± 0.8 |
|  | `sheng2021_asa` | 28 | 100% | 1.36 | 30 | 28.7 | 0.9 | +0.6 ± 0.7 |
|  | `ohl_de_mello2019` | 28 | 100% | 1.54 | 44 | 32.6 | 1.2 | +4.5 ± 1.0 |
|  | `flow_fly` | 28 | 100% | 1.50 | 15 | 28.1 | 1.2 |  |
| `ebadi2021_256` (12x14, 49 sites) | `ebadi2021` | 30 | 100% | 1.53 | 58 | 35.8 | 1.9 | +8.0 ± 1.0 |
|  | `flow_fly` | 30 | 100% | 1.53 | 13 | 27.8 | 1.8 |  |
| `tian2023_15x15` (10x10, 49 sites) | `psca` | 30 | 97% | 1.53 | 70 | 39.6 | 1.5 | +16.5 ± 2.5 |
|  | `flow_fly` | 30 | 100% | 1.20 | 9 | 23.4 | 1.0 |  |
| `tetris_pca_30x30` (16x16, 100 sites) | `wang2023_tetris` | 30 | 43% | 2.60 | 496 | 167.4 | 6.7 | +148.1 ± 10.1 |
|  | `zhu2024_pca` | 30 | 97% | 2.00 | 68 | 41.7 | 2.7 | +6.1 ± 1.5 |
|  | `flow_fly` | 30 | 97% | 1.87 | 27 | 35.6 | 2.3 |  |
| `cooper_32x64` (24x12, 144 sites) | `cimring2023_redrec` | 30 | 77% | 2.27 | 64 | 46.1 | 4.2 | +6.6 ± 2.9 |
|  | `afiouni2025_bird` | 30 | 83% | 2.13 | 63 | 44.2 | 4.0 | +3.7 ± 2.2 |
|  | `flow_fly` | 30 | 83% | 2.00 | 35 | 39.8 | 3.8 |  |
| `elsabeh2023_16x32` (20x10, 100 sites) | `elsabeh2023_aro` | 30 | 90% | 1.87 | 115 | 49.7 | 2.6 | +16.6 ± 2.4 |
|  | `cimring2023_redrec` | 30 | 87% | 1.83 | 45 | 37.4 | 2.5 | +4.3 ± 2.2 |
|  | `afiouni2025_bird` | 30 | 90% | 1.70 | 44 | 35.4 | 2.3 | +2.3 ± 2.1 |
|  | `flow_fly` | 30 | 90% | 1.67 | 25 | 33.5 | 2.3 |  |
| `guo2024_30x30` (16x16, 100 sites) | `compression` | 30 | 20% | 2.70 | 441 | 165.6 | 7.9 | +153.0 ± 8.7 |
|  | `flow_fly` | 30 | 97% | 1.87 | 27 | 35.6 | 2.3 |  |
| `savola2025_40x40` (14x14, 121 sites) | `savola2025_atlas` | 29 | 76% | 1.83 | 64 | 43.9 | 2.8 | +12.1 ± 1.8 |
|  | `flow_fly` | 29 | 79% | 1.72 | 25 | 32.6 | 2.7 |  |
| `sturm2026_32x32` (14x14, 100 sites) | `sturm2026` | 30 | 90% | 1.73 | 35 | 33.1 | 2.5 | +3.9 ± 2.1 |
|  | `flow_fly` | 30 | 93% | 1.57 | 20 | 29.6 | 2.2 |  |
| `harle2026_12x12` (10x10, 49 sites) | `harle2026_parhungarian` | 29 | 97% | 1.48 | 41 | 31.1 | 1.2 | +5.1 ± 1.4 |
|  | `harle2026_parlbap` | 29 | 100% | 1.41 | 41 | 30.5 | 1.1 | +3.5 ± 0.9 |
|  | `vala2005_bc` | 29 | 97% | 1.62 | 41 | 33.4 | 1.3 | +6.7 ± 1.3 |
|  | `harle2026_genbalance` | 29 | 100% | 1.38 | 41 | 30.5 | 0.9 | +3.4 ± 0.8 |
|  | `assignment` | 29 | 97% | 1.48 | 29 | 32.0 | 1.1 | +5.7 ± 1.1 |
|  | `flow_fly` | 29 | 97% | 1.38 | 13 | 26.3 | 1.1 |  |
| `zhang2025_20x20` (8x18, 64 sites) | `zhang2025_pcfa` | 26 | 92% | 1.77 | 78 | 46.4 | 1.7 | +14.8 ± 1.6 |
|  | `flow_fly` | 26 | 96% | 1.65 | 18 | 32.3 | 1.4 |  |
| `li2025_32x32` (16x16, 100 sites) | `li2025_ppm` | 30 | 100% | 1.97 | 50 | 40.8 | 2.4 | +4.8 ± 1.4 |
|  | `flow_fly` | 30 | 97% | 1.87 | 27 | 35.6 | 2.3 |  |

What the table says:

* **`flow_fly` has the lowest mean cost on every scenario**, but on arrays this small the lead
  is modest: images take most of the time. For 8 of the 32 rows it is less than two standard
  errors: `endres2016`, `sheng2021_hca`, `sheng2021_asa`, `schymik2020_lsap2`, `sturm2026`,
  bird on both of its scenarios and red-rec on the 20x10 one. For most of the others it is 7%
  to 34% of `flow_fly`'s cost.
* **The planners far behind are those that make many moves.** QRM-style `compression` (441 moves)
  and `wang2023_tetris` (496) cost five times as much as `flow_fly` and fill 20% and 43% of the
  shots; `psca`, `elsabeh2023_aro` and `zhang2025_pcfa` cost 45% to 70% more. All five make 70
  moves or more per shot.
* **Red-rec against bird:** bird has the lower mean on both shared scenarios, as Afiouni et al.
  find, by less than the noise.

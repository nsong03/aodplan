# Planners

`aodplan.available_planners()` lists them and `aodplan.get_planner(name)` builds
one. Every planner returns a plan that fills the target; the simulator decides how
good it is.

## Rectangle planners

These plan directly in hardware moves (`RectMove`).

| Name | Idea |
|---|---|
| `net_fly` | At every step, the move with the most target sites gained per unit cost. Apertures may contain holes, and moves that lose atoms are allowed when they pay. Candidates are found by cross-correlating the occupancy with each destination window's hole pattern. Plans with its own weights (`c_load=10, c_move=1, c_kill=3` by default) and a search budget (`n_shapes`, `n_dst`, `top_k`). |
| `flow_fly` | `net_fly`'s search, but each move is valued by how much it lowers an estimate of the work left (the *potential*: each hole's price of being filled on its own, from its distance to the nearest atom outside the target), per unit cost. It therefore also makes moves that gain no target site but slide holes toward the reservoir: *conveyors* (a line of atoms slid into the gap in front of it) and *gravity windows* (a wide window shifted one site toward a run of holes). Each carried target atom is priced (`c_carry`, by default from the target size, `carry_price`), because on the hardware every handoff can drop it. See [adding-a-planner.md](adding-a-planner.md) for how it was built. |
| `rect_fly_hybrid` | Fly the largest solid block of atoms that fits the largest hole in the target, searching shapes from large to small. Never loses an atom except in its last single-atom moves. |
| `rect_fly_fast` | Like `rect_fly_hybrid`, but each move comes from two quick largest-rectangle scans. |

## Line planners

These plan in idealized line moves, which are legalized into rectangles
(`Planner.solve`). The three literature planners reimplement the published
algorithms on this package's move model. They are not bit-exact reproductions of
each paper's hardware, so cite them as "-style".

| Name | Source |
|---|---|
| `assignment` | Optimal atom-to-site assignment (Hungarian algorithm, Manhattan distance), routed as L-paths and batched. W. Lee, H. Kim and J. Ahn, *Phys. Rev. A* **95**, 053424 (2017). |
| `compression` | Compress columns, then rows, then gather leftovers (QRM-style). X. Guo, J. Winklmann, D. Stober, A. Elsharkawy and M. Schulz, arXiv:2411.12401 (2024); DATE 2025, [doi:10.23919/DATE64628.2025.10992700](https://doi.org/10.23919/DATE64628.2025.10992700). |
| `psca` | Parallel sort-and-compression. W. Tian *et al.*, *Phys. Rev. Applied* **19**, 034048 (2023). |
| `parallel_sweep` | Synchronised single-step sweeps of many lines (this package). |
| `wang2023_tetris` | Tetris-style. S. Wang *et al.*, *Phys. Rev. Applied* **19**, 054032 (2023). On the tasks here it gives the same plans as `psca`, an independently proposed version of the same idea. |
| `zhang2025_pcfa` | PCFA-style. Y. Zhang *et al.*, *Photonics* **12**, 117 (2025). Assumes a square target; fails on the storage zone. |
| `li2025_ppm` | PPM-style. Z. Li *et al.*, *Opt. Express* **33**, 50034 (2025). |

## Published algorithms (2.5)

Nineteen more published rearrangement algorithms, 17 reimplemented from their papers and
two run in their authors' own code, each benchmarked on the scenario its paper designed it for
(`aodplan.scenarios`, results in [literature.md](literature.md));
`aodplan.planners.PUBLISHED` names them. Single-tweezer
planners emit 1x1 moves; multi-tweezer planners emit one `ParallelMove` per AOD
operation as the paper counts it, which `legalize` splits into this package's
rigid rectangles. Where a paper leaves a rule open, the docstring says which
choice was made here.

### One moving tweezer

| Name | Source |
|---|---|
| `barredo2016` | Shortest-moves-first, blocked paths split into obstacle-free moves. D. Barredo, S. de Léséleuc, V. Lienhard, T. Lahaye and A. Browaeys, *Science* **354**, 1021 (2016), [doi:10.1126/science.aah3778](https://doi.org/10.1126/science.aah3778). |
| `ohl_de_mello2019` | Shortest-move heuristic with a growing search distance and fewest-obstacle paths. D. Ohl de Mello *et al.*, *Phys. Rev. Lett.* **122**, 203601 (2019), [doi:10.1103/PhysRevLett.122.203601](https://doi.org/10.1103/PhysRevLett.122.203601). |
| `schymik2020_compression` | Centre-out compression for compact targets; each atom moves at most once. K.-N. Schymik *et al.*, *Phys. Rev. A* **102**, 063107 (2020), [doi:10.1103/PhysRevA.102.063107](https://doi.org/10.1103/PhysRevA.102.063107). |
| `schymik2020_lsap1` | Distance-minimizing assignment, moves shortest first, split, then merged (same paper). |
| `schymik2020_lsap2` | Squared-distance assignment, reordered by the paper's three postponement rules (same paper). |
| `sheng2021_asa` | Centre-out layers, nearest reservoir atom routed around obstacles. C. Sheng *et al.*, *Phys. Rev. Research* **3**, 023008 (2021), [doi:10.1103/PhysRevResearch.3.023008](https://doi.org/10.1103/PhysRevResearch.3.023008). |
| `sheng2021_hca` | Heuristic cluster algorithm: open closed regions, then fill farthest first (same paper). |
| `elsabeh2023_aro` | Assignment, rerouting, ordering. R. El Sabeh *et al.*, *Phys. Rev. A* **108**, 023108 (2023), [doi:10.1103/PhysRevA.108.023108](https://doi.org/10.1103/PhysRevA.108.023108). The paper's cycle-breaking step is replaced by keeping the listed order and splitting blocked moves. |

### Several tweezers (crossed AODs)

| Name | Source |
|---|---|
| `endres2016` | 1D: empty tweezers off, all loaded ones slide together. M. Endres *et al.*, *Science* **354**, 1024 (2016), [doi:10.1126/science.aah3752](https://doi.org/10.1126/science.aah3752). |
| `ebadi2021` | Pre-sorting between columns, then parallel up and down column scans (one atom per column per scan). S. Ebadi *et al.*, *Nature* **595**, 227 (2021), [doi:10.1038/s41586-021-03582-4](https://doi.org/10.1038/s41586-021-03582-4). |
| `cimring2023_redrec` | Redistribution-reconfiguration. B. Cimring *et al.*, *Phys. Rev. A* **108**, 023107 (2023), [doi:10.1103/PhysRevA.108.023107](https://doi.org/10.1103/PhysRevA.108.023107). |
| `afiouni2025_bird` | Bird: short columns filled many-to-one with diagonal-equivalent atoms. F. Afiouni *et al.*, *Phys. Rev. A* **112**, 023109 (2025), [doi:10.1103/2rds-k4n9](https://doi.org/10.1103/2rds-k4n9). |
| `zhu2024_pca` | Parallel compression by layers and triangular quarters, then single-atom post-processing. S. Zhu, Y. Long, M. Pu and X. Luo, arXiv:2212.03047 v3 (2024). |
| `savola2025_atlas` | ATLAS planning phase: row and column centering, spread and squeeze, corner blocks, repair. O. Savola and A. Paler, arXiv:2511.16303 (2025). |
| `sturm2026` | Alternating 1D row and column passes, parallel along one line per direction. L. Sturm, M. Mittenbühler, T. Gollerthan, M. Schlosser and G. Birkl, arXiv:2608.12021 (2026). |
| `harle2026_parhungarian` | Hungarian matching, domino legs, scheduled in parallel rounds. N. K. Harle, B.-Y. Chen, B. Bao and H. Bernien, *Quantum* **10**, 2177 (2026), [doi:10.22331/q-2026-07-29-2177](https://doi.org/10.22331/q-2026-07-29-2177). |
| `harle2026_parlbap` | The same with a bottleneck assignment (atommovr's ParallelLBAP). |
| `vala2005_bc` | Balance & Compact (J. Vala *et al.*, *Phys. Rev. A* **71**, 032324 (2005), [doi:10.1103/PhysRevA.71.032324](https://doi.org/10.1103/PhysRevA.71.032324); D. S. Weiss *et al.*, *Phys. Rev. A* **70**, 040302 (2004), [doi:10.1103/PhysRevA.70.040302](https://doi.org/10.1103/PhysRevA.70.040302)), run through atommovr's own AOD implementation (install from [github.com/bernienlab/atommovr](https://github.com/bernienlab/atommovr)). |
| `harle2026_genbalance` | atommovr's Generalized Balance, run through its own code (install from [github.com/bernienlab/atommovr](https://github.com/bernienlab/atommovr)). |

### Looked at, not implemented

- **SLM-based assembly**, where a hologram moves every atom at once: W. Lee, H. Kim and J. Ahn's experiment (the matching itself is `assignment`), H. Kim *et al.* 2016 and 2019, R. Lin *et al.* 2025 (*Phys. Rev. Lett.* **135**, 060602), I. H. A. Knottnerus *et al.* 2025, and the GNN planner of T. Zhang *et al.* (arXiv:2604.08669). The move model here is crossed AODs.
- **Learned planners**: PPO reinforcement learning (arXiv:2401.04893) and the lightweight CNN of arXiv:2612.13563. Their results depend on training runs.
- **Dual species**: C. Sheng *et al.* 2022, Z. Tao *et al.* 2022 (HCOA), atommovr's InsideOut. The `Grid` holds one species.
- **HiPARS** (J. Winklmann and M. Schulz, IEEE QCE 2025, [doi:10.1109/QCE65121.2025.00065](https://doi.org/10.1109/QCE65121.2025.00065)): greedy composite moves on arbitrary sets of rows and columns. Its idea, the best target gain per unit time each step, is what `net_fly` does under this package's rules.
- **Supercharging** (L. Pause *et al.*, *Optica* **11**, 222 (2024), [doi:10.1364/OPTICA.513551](https://doi.org/10.1364/OPTICA.513551)): needs a second, interleaved trap array.

## Learned planner

| Name | Idea |
|---|---|
| `cnn` | A small convolutional network (`aodplan.cnn`) predicts which atom goes to which target site; a greedy decoder makes that a valid matching, and the `assignment` router turns it into moves. Trained to imitate `cnn.straight_matching`: minimum total distance, with ties broken toward straight moves. `get_planner("cnn", int8=True)` runs the integer datapath. See [hardware.md](hardware.md) and Tutorial 8. |
| `cnn_policy` | A move-by-move policy: the same network with a 5-channel head proposes the next move's source corner, size and shift; the top 16 proposals are trimmed, those that would lose an atom are dropped, the rest are scored like `net_fly` (gain per cost) and the best is executed, with a one-atom fallback. One forward pass per move. Pretrained on 15,801 `net_fly` moves from 1,600 random arrays (10 to 18 sites). See Tutorial 14. `cnn_policy(policy="path/to/policy.npz")` runs any trained policy (`scripts/distill.py`). |
| `cnn_flow` | The same policy network trained by `scripts/distill.py` on `flow_fly`'s moves (15,881 moves from 1,600 random arrays, 25 epochs, 15 minutes on two CPU cores). It ranks its candidates by target sites gained per unit cost, which `distill.py` found gives cheaper plans than ranking them like `flow_fly`. Equivalent to `cnn_policy(policy="flow_fly")`. |

## Writing your own

Write a function `fn(grid, target, **params) -> moves` in a file of your own and
refer to it by spec, `"my_planners.py:fn"`, anywhere a planner name goes:

```python
import aodplan as ap
ap.check_planner("my_planners.py:fn")                        # does it work?
Benchmark(["net_fly", "my_planners.py:fn(k=3)"], task).run()  # how good is it?
```

[adding-a-planner.md](adding-a-planner.md) walks through the whole path, from the
first version to a trained CNN; Tutorial 4 builds a planner step by step and
Tutorial 16 runs that path. Inside one Python session, `@ap.register_planner("name")`
also gives a function a short name.

## Provenance

`net_fly`, `rect_fly_*` and the line planners were ported from the original
`compact` package. `tests/test_planners.py` checks that each emits the moves the original
code emitted, and `tests/test_golden.py` reproduces that code's shot-0 numbers. The one
exception is `net_fly`, which now breaks ties the same way on every machine (906 moves
instead of 927 on the storage zone).

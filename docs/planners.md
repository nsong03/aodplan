# Planners

`aodplan.available_planners()` lists them and `aodplan.get_planner(name)` builds
one. Every planner returns a plan that fills the target; the simulator decides how
good it is.

## Rectangle planners

These plan directly in hardware moves (`RectMove`).

| Name | Idea |
|---|---|
| `net_fly` | At every step, the move with the most target sites gained per unit cost. Apertures may contain holes, and moves that lose atoms are allowed when they pay. Candidates are found by cross-correlating the occupancy with each destination window's hole pattern. Plans with its own weights (`c_load=10, c_move=1, c_kill=3` by default) and a search budget (`n_shapes`, `n_dst`, `top_k`). |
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
| `compression` | Compress columns, then rows, then gather leftovers (QRM-style). X. Guo, J. Winklmann, D. Stober, A. Elsharkawy and M. Schulz, arXiv:2411.12401 (2024). |
| `psca` | Parallel sort-and-compression. W. Tian *et al.*, *Phys. Rev. Applied* **19**, 034048 (2023). |
| `parallel_sweep` | Synchronised single-step sweeps of many lines (this package). |
| `wang2023_tetris` | Tetris-style. S. Wang *et al.*, *Phys. Rev. Applied* **19**, 054032 (2023). On the tasks here it gives the same plans as `psca`, an independently proposed version of the same idea. |
| `zhang2025_pcfa` | PCFA-style. Y. Zhang *et al.*, *Photonics* **12**, 117 (2025). Assumes a square target; fails on the storage zone. |
| `li2025_ppm` | PPM-style. Z. Li *et al.*, *Opt. Express* **33**, 50034 (2025). |

## Learned planner

| Name | Idea |
|---|---|
| `cnn` | A small convolutional network (`aodplan.cnn`) predicts which atom goes to which target site; a greedy decoder makes that a valid matching, and the `assignment` router turns it into moves. Trained to imitate `cnn.straight_matching`: minimum total distance, with ties broken toward straight moves. `get_planner("cnn", int8=True)` runs the integer datapath. See [hardware.md](hardware.md) and Tutorial 8. |
| `cnn_policy` | A move-by-move policy: the same network with a 5-channel head proposes the next move's source corner, size and shift; the top 16 proposals are trimmed, those that would lose an atom are dropped, the rest are scored like `net_fly` (gain per cost) and the best is executed, with a one-atom fallback. One forward pass per move. Pretrained on 15,801 `net_fly` moves from 1,600 random arrays (10 to 18 sites). See Tutorial 14. |

## Writing your own

```python
import aodplan as ap

@ap.register_planner("my_planner")
def my_planner(grid, target):
    work, moves = grid.copy(), []
    ...                                  # choose moves, ap.apply_move(work, move)
    return moves
```

Then `ap.get_planner("my_planner")` and `Benchmark(["my_planner", ...], task)` work.
Tutorial 4 builds a planner step by step.

## Provenance

`net_fly`, `rect_fly_*` and the line planners were ported from the original
`compact` package with their algorithms unchanged. `tests/test_planners.py` checks
that each emits exactly the moves the original code emitted, and
`tests/test_golden.py` reproduces the blog-post benchmark's shot-0 numbers.

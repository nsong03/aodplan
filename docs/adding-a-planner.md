# Adding a planner, from idea to a trained CNN

This is the path a new planner takes, written while adding `flow_fly`. Each step is
one command or one function call, and nothing needs to go into the package until
the planner has earned it. Tutorial 16 runs the same steps on small arrays.

## 1. Write it in a file of your own

A planner is a function `fn(grid, target, **params) -> list[RectMove]`. It must
fill the target and must not change `grid` (plan on `grid.copy()`, keeping it up
to date with `apply_move`). Start from
[`examples/my_planner.py`](../examples/my_planner.py):

```python
import numpy as np
from aodplan import RectMove, apply_move

def nearest_first(grid, target):
    work, mask, moves = grid.copy(), target.mask, []
    while (mask & ~work.occ).any():
        hr, hc = np.argwhere(mask & ~work.occ)[0]
        donors = np.argwhere(work.occ & ~mask)
        r, c = donors[np.abs(donors - [hr, hc]).sum(axis=1).argmin()]
        move = RectMove(int(r), int(c), 1, 1, int(hr - r), int(hc - c))
        apply_move(work, move)
        moves.append(move)
    return moves
```

Anywhere a planner name is accepted, a **spec** is too:

| Spec | Means |
|---|---|
| `net_fly` | a registered planner |
| `net_fly(c_kill=10, top_k=8)` | with parameters (Python literals) |
| `my_planners.py:nearest_first` | a function, `Planner` subclass or instance in a file |
| `my_pkg.planners:nearest_first(k=3)` | the same from an importable module, with parameters |

Specs are imported on demand, so they work in benchmark worker processes and in
every script's `--planners`. A planner built from a spec is named by it, so two
settings of one planner can sit side by side in a table.

## 2. Check it

```python
import aodplan as ap
ap.check_planner("my_planners.py:nearest_first")
# planner: ..., tasks: 12, checks: passed, cost: 417, plan_ms: 3.4, cost / net_fly: 1.82
```

`check_planner` runs it on random arrays (bottom zones, centred blocks and squares,
10 to 24 sites a side) and asserts that it returns, leaves its input alone, makes
only legal moves, fills the target and plans the same moves twice. It also prices
the plans under the fast model against `net_fly`.

## 3. Compare it, under both referees

```bash
# the fast model: quick, deterministic
python scripts/evaluate.py --referee fast --task zone --size 20 60 --rows 8 --load 0.55 \
    --planners net_fly my_planners.py:nearest_first --shots 20 --workers 2
# the physics referee: what the hardware would do
python scripts/evaluate.py --task zone --size 12 24 --rows 5 --load 0.55 \
    --planners net_fly my_planners.py:nearest_first --shots 400 --workers 2
```

Both print a summary and a **paired comparison** with the first planner
(`aodplan.benchmark.compare`): the mean difference per shot and its standard
error. Trust a difference larger than two standard errors.

Two things to know:

* **Under the physics, shots are noisy.** Most of a shot's cost is images (10 ms
  each), and an image loses atoms at random, which decides how many rounds a shot
  needs. Images draw from their own random stream, so on the same seed every
  planner's k-th image loses the same sites, but the moves' own losses still
  differ. On the 12 x 24 zone the standard error of a paired difference is about
  11 ms divided by the square root of the number of shots: 0.6 ms at 400 shots.
  Ten shots cannot tell planners 2 ms apart.
* **The referees disagree about carrying atoms.** The fast model's rules never
  drop a carried atom; the hardware drops one in a thousand at every handoff, and
  on a small array a dropped target atom usually costs a whole extra round. A
  planner tuned for one referee can lose under the other: without a price on
  carrying (`c_carry=0`, its default on large arrays), `flow_fly` is 21% cheaper
  than `net_fly` on the fast model's 100 x 100 square, but no cheaper under the
  physics on a 14 x 14 square (0.7 ± 0.6 ms per shot dearer). With the price it is
  1.3 ± 0.4 ms cheaper there. Test under both.

Try variants without editing anything: `--planners flow_fly 'flow_fly(c_carry=0)'`.
And compare against the simplest explanation of your gain. `flow_fly` plans with a
heavier price on lost atoms than `net_fly` does, so its tables include
`net_fly(c_kill=10)`: under the fast model `flow_fly` still wins by 5 to 19%, but
under the physics on small arrays the two are within the noise of each other.

## 4. Train a CNN on it

```bash
python scripts/distill.py --teacher my_planners.py:nearest_first --out runs/mine
```

does, resumably:

1. **traces**: the teacher's moves on 1,600 random arrays (`--instances`,
   `--size`, `--load`), in parallel shards;
2. **train**: the policy network (`--channels`, `--epochs`), saved as
   `runs/mine/policy.npz` and `policy_int8.npz`, with the teacher in its metadata;
3. **score**: whether the student should rank its candidate moves like `net_fly`
   (target sites per unit cost) or like `flow_fly` (work saved per unit cost),
   whichever gives cheaper plans; saved in the metadata;
4. **compare**: student against teacher on fresh arrays under the fast model, and
   with `--physics 200` under the physics referee. The report is
   `runs/mine/report.json`.

It ends by printing the student's spec, `cnn_policy(policy="runs/mine/policy.npz")`,
which goes into `evaluate.py --planners` like any other. With the default sizes
the whole run takes about 10 minutes on two CPU cores; on AWS raise
`--instances`, `--size` and `--workers`, and training uses a GPU if there is one.

## 5. Put it in the package

When the planner is worth keeping:

1. move it to `src/aodplan/planners/<name>.py`;
2. add one line to `_BUILTIN` in `src/aodplan/planners/__init__.py` (name,
   function, `"rect"` or `"line"`, a one-line description);
3. add a row to `docs/planners.md`, and its numbers to `docs/results.md`.

Every registered planner is then tested automatically
(`tests/test_planners.py::test_every_planner_fills_a_storage_zone`). Add tests of
what makes it different, as `tests/test_flow_fly.py` does. To ship a trained
student, copy its `policy.npz` to `src/aodplan/cnn/weights/policy_<teacher>_c32.npz`;
`cnn_policy(policy="<teacher>")` then finds it, and a one-line registration gives
it a name (`cnn_flow` is registered this way in `aodplan/__init__.py`).

## What was in the way, and what changed

Adding `flow_fly` as a newcomer met these, all fixed in 2.2.0:

| Friction | Now |
|---|---|
| The contributor guide said new planners are tested automatically; the test listed the built-in planners by hand. | Every registered planner is tested. |
| A planner registered in a script or notebook does not exist in worker processes started fresh (macOS, Windows) or in the command-line scripts. | Specs `file.py:fn` and `module:fn` are imported on demand, in any process. |
| Two settings of one planner could not be benchmarked side by side: both were called `net_fly`. | Specs with parameters, `net_fly(c_kill=10)`, named by the spec. |
| No quick way to check a new planner fills targets, leaves its input alone and is deterministic. | `aodplan.check_planner`. |
| The fast-model benchmark and the physics benchmark were separate scripts with different options; neither said whether one planner beat another. | `scripts/evaluate.py --referee fast\|physics`, with a paired comparison (`benchmark.compare`). |
| Physics results with 10 shots had standard errors of about 5 ms, larger than most differences between planners. The noise comes mostly from random image losses. | Images draw from their own random stream (common random numbers), which cut the paired noise by about a third; the docs say how many shots resolve what. |
| Training a CNN took three scripts, `--teacher` took only registered names, trained weights could only be used from Python, and the student always ranked its candidates like `net_fly` whatever its teacher. | `scripts/distill.py` does it all; `cnn_policy(policy=...)` is a spec; weights carry their teacher and scoring rule. |
| A planner tuned under the fast model lost under the physics, because the fast model's rules never lose a carried atom. | Documented above; `flow_fly` prices carried target atoms (`c_carry`). |

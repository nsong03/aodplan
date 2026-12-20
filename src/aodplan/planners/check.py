"""One call to see whether a new planner works: `check_planner`."""

from __future__ import annotations

import time

import numpy as np

__all__ = ["check_planner"]


def check_planner(planner, n: int = 12, size=(10, 24), seed: int = 0, baseline="net_fly",
                  verbose: bool = True) -> dict:
    """Run a planner on random arrays and check what every planner must do.

    planner  : a name, a spec (``"my_planners.py:my_planner"``), a `Planner` or a
               function ``fn(grid, target) -> moves``.
    n, size  : how many random tasks (bottom zones, centred blocks and squares) and
               their side lengths, as in the CNN training data.
    baseline : planner to compare costs with under the fast model (None: skip).

    Checks, on every task: the planner returns, leaves its input grid unchanged,
    makes only moves the rules accept, fills the target, and plans the same moves
    when run twice. Returns a dict with the checks, the mean cost relative to the
    baseline and the planning time; raises `AssertionError` (with the first task
    that failed) if a check fails.
    """
    from ..cnn.data import random_task
    from ..core.moves import legalize
    from ..simulator import simulate
    from .base import FunctionPlanner, Planner, get_planner

    if isinstance(planner, str):
        p = get_planner(planner)
    elif isinstance(planner, Planner):
        p = planner
    else:
        p = FunctionPlanner(getattr(planner, "__name__", "planner"), planner)
    base = get_planner(baseline) if isinstance(baseline, str) else baseline
    rng = np.random.default_rng(seed)
    report = {"planner": getattr(p, "name", str(planner)), "tasks": n}
    costs, base_costs, plan_s = [], [], 0.0
    for k in range(n):
        grid, target = random_task(rng, size=size)
        before = grid.occ.copy()
        where = f"task {k} ({grid.shape[0]}x{grid.shape[1]}, {target.n_required} sites)"
        t0 = time.perf_counter()
        moves = p.solve(grid, target)
        plan_s += time.perf_counter() - t0
        assert np.array_equal(grid.occ, before), f"{where}: the planner changed its input grid"
        hardware = legalize(moves)
        result = simulate(grid, target, hardware)        # raises on an illegal move
        assert result.success, f"{where}: target not filled ({result.fill_fraction:.1%})"
        again = legalize(p.solve(grid, target))
        assert again == hardware, f"{where}: a second run planned different moves"
        costs.append(result.cost)
        if base is not None:
            base_costs.append(simulate(grid, target, base.solve(grid, target)).cost)
    report.update({"checks": "passed", "cost": float(np.mean(costs)),
                   "plan_ms": 1e3 * plan_s / n})
    if base_costs:
        report[f"cost / {getattr(base, 'name', baseline)}"] = float(np.mean(costs) /
                                                                    np.mean(base_costs))
    if verbose:
        print(", ".join(f"{k}: {v:.3g}" if isinstance(v, float) else f"{k}: {v}"
                        for k, v in report.items()))
    return report

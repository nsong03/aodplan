"""Compare planners on the same random instances.

A :class:`Task` describes a family of instances (array size, target, loading
probability). A :class:`Benchmark` runs every planner on the same shots of a task,
scores each plan with :func:`~aodplan.simulator.simulate`, and returns a table.

Examples
--------
>>> from aodplan.benchmark import Benchmark, Task
>>> task = Task.storage_zone(rows=12, cols=30, block_rows=5)
>>> bench = Benchmark(["net_fly", "assignment"], task, n_shots=2)
>>> table = bench.run(progress=False)          # one row per planner and shot
>>> summary = Benchmark.summarize(table)       # one row per planner

Every planner sees exactly the same shots, so results for one shot form a paired
comparison. ``summarize`` reports, for each planner, the fraction of shots on which
it had the lowest cost of all planners (``win_rate``). :func:`compare` says whether
one planner beats another: the mean paired difference and its standard error.

>>> from aodplan.benchmark import compare
>>> compare(table, baseline="net_fly")         # doctest: +SKIP
"""

from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .core.cost import DEFAULT_WEIGHTS, CostWeights, move_distance
from .core.grid import Grid
from .core.moves import LineMove, ParallelMove
from .core.target import Target
from .core.timing import DEFAULT_HARDWARE, Hardware
from .planners.base import Planner, get_planner
from .simulator import simulate

__all__ = ["Task", "Benchmark", "STORAGE_ZONE", "compare"]


@dataclass(frozen=True)
class Task:
    """A family of random instances that share an array size and a target.

    Shot ``k`` loads each site with probability ``load_p`` using
    ``numpy.random.default_rng(seed0 + k)``.
    """

    name: str
    target: Target
    load_p: float = 0.55
    description: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return self.target.shape

    def instance(self, shot: int, seed0: int = 0) -> tuple[Grid, Target]:
        """The ``(grid, target)`` of one shot."""
        return Grid.random(*self.shape, p=self.load_p, seed=seed0 + shot), self.target

    @classmethod
    def storage_zone(cls, rows: int = 50, cols: int = 200, block_rows: int = 20,
                     block_cols: int | None = None, load_p: float = 0.55) -> Task:
        """Fill the bottom ``block_rows`` rows of a ``rows x cols`` zone.

        The defaults are the blog-post task: a 50x200 zone, 55% loading, compacted
        into its bottom 20x200 layer.
        """
        block_cols = cols if block_cols is None else block_cols
        target = Target.block((rows, cols), block_rows, block_cols, anchor="bottom")
        return cls(f"storage_zone_{rows}x{cols}", target, load_p,
                   f"{rows}x{cols} zone, bottom {block_rows}x{block_cols} block, "
                   f"{load_p:.0%} loading")

    @classmethod
    def square(cls, n: int, side: int | None = None, load_p: float = 0.6,
               anchor: str | tuple[int, int] = "center") -> Task:
        """Fill a ``side x side`` block of an ``n x n`` array (centred by default).

        ``side`` defaults to ``round(0.6 * n)``, which leaves a comfortable margin of
        spare atoms at 60% loading.
        """
        side = round(0.6 * n) if side is None else side
        target = Target.square((n, n), side, anchor)
        return cls(f"square_{n}x{n}", target, load_p,
                   f"{n}x{n} array, {side}x{side} block ({anchor}), {load_p:.0%} loading")


#: The blog-post benchmark task.
STORAGE_ZONE = Task.storage_zone()


def _idealized_cost(moves, weights: CostWeights) -> float:
    """Cost a line planner believes its plan has, before legalization."""
    return (weights.c_load * len(moves)
            + weights.c_move * sum(move_distance(m, weights.half_hop) for m in moves))


def _run_one(planner: Planner, grid: Grid, target: Target, weights: CostWeights,
             hardware: Hardware, legalize_mode: str) -> dict:
    """Plan, legalize, simulate. Returns one row (without the identifying columns)."""
    t0 = time.perf_counter()
    raw = planner.plan(grid, target)
    plan_s = time.perf_counter() - t0
    row = {"plan_s": plan_s}
    if any(isinstance(m, (LineMove, ParallelMove)) for m in raw):
        row["ideal_moves"] = len(raw)
        row["ideal_cost"] = _idealized_cost(raw, weights)
    result = simulate(grid, target, raw, weights, hardware, line_moves=legalize_mode)
    row.update(result.summary())
    if "ideal_moves" in row:
        row["split_factor"] = row["n_moves"] / row["ideal_moves"] if row["ideal_moves"] else 1.0
    row["status"] = "ok" if result.success else "incomplete"
    return row


def _resolve(planner) -> Planner:
    return get_planner(planner) if isinstance(planner, str) else planner


def _worker(planner, occ, mask, weights, hardware, legalize_mode, conn):
    try:
        p = _resolve(planner)
        row = _run_one(p, Grid(occ), Target(mask), weights, hardware, legalize_mode)
    except Exception as exc:  # recorded, never raised
        row = {"status": f"error: {type(exc).__name__}: {exc}"[:200],
               "traceback": traceback.format_exc()[-1000:]}
    conn.send(row)
    conn.close()


@dataclass
class Benchmark:
    """Run planners on the shots of a task and tabulate the results.

    Parameters
    ----------
    planners : sequence of str or Planner
        Registered names (see :func:`~aodplan.planners.available_planners`) or
        planner objects.
    task : Task
    n_shots : int
    seed0 : int
        Shot ``k`` uses seed ``seed0 + k``.
    weights, hardware : optional
        Used to score every plan.
    timeout_s : float or None
        Wall-clock limit per plan. Needs ``n_workers >= 1`` worker processes; with
        ``None`` (default) everything runs in this process.
    n_workers : int or None
        ``None`` runs in this process. A number runs that many worker processes.
        Planners defined in a notebook only work in this process.
    legalize_mode : {"split", "expand"}
        How line planners' moves are turned into hardware moves.
    """

    planners: Sequence[str | Planner]
    task: Task
    n_shots: int = 10
    seed0: int = 0
    weights: CostWeights = DEFAULT_WEIGHTS
    hardware: Hardware = DEFAULT_HARDWARE
    timeout_s: float | None = None
    n_workers: int | None = None
    legalize_mode: str = "split"
    results: object = field(default=None, init=False, repr=False)

    def _names(self) -> list[str]:
        return [p if isinstance(p, str) else p.name for p in self.planners]

    def _base(self, name: str, shot: int, grid: Grid, kind: str) -> dict:
        return {"planner": name, "kind": kind, "task": self.task.name, "shot": shot,
                "n_atoms": grid.n_atoms, "n_target": self.task.target.n_required}

    def run(self, progress: bool = True):
        """Run everything. Returns a :class:`pandas.DataFrame` (also kept as ``.results``)."""
        import pandas as pd

        jobs = []
        for shot in range(self.n_shots):
            grid, target = self.task.instance(shot, self.seed0)
            for spec, name in zip(self.planners, self._names(), strict=True):
                jobs.append((spec, name, shot, grid, target))

        if self.n_workers is None:
            rows = self._run_inline(jobs, progress)
        else:
            rows = self._run_pool(jobs, progress)
        self.results = pd.DataFrame(rows)
        return self.results

    def _run_inline(self, jobs, progress):
        rows = []
        t_start = time.time()
        for k, (spec, name, shot, grid, target) in enumerate(jobs):
            planner = _resolve(spec)
            row = self._base(name, shot, grid, planner.kind)
            if not target.is_feasible(grid):
                row["status"] = "infeasible"
            else:
                try:
                    row.update(_run_one(planner, grid, target, self.weights, self.hardware,
                                        self.legalize_mode))
                except Exception as exc:
                    row["status"] = f"error: {type(exc).__name__}: {exc}"[:200]
            rows.append(row)
            if progress:
                _report(k + 1, len(jobs), name, shot, row, t_start)
        return rows

    def _run_pool(self, jobs, progress):
        ctx = mp.get_context()
        queue = list(enumerate(jobs))
        running, rows = [], [None] * len(jobs)
        t_start = time.time()
        n_done = 0
        while queue or running:
            while queue and len(running) < max(1, self.n_workers):
                k, (spec, name, shot, grid, target) = queue.pop(0)
                kind = _resolve(spec).kind if isinstance(spec, str) else spec.kind
                base = self._base(name, shot, grid, kind)
                if not target.is_feasible(grid):
                    rows[k] = {**base, "status": "infeasible"}
                    n_done += 1
                    continue
                parent, child = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_worker, args=(
                    spec, grid.occ, target.mask, self.weights, self.hardware,
                    self.legalize_mode, child), daemon=True)
                proc.start()
                child.close()
                running.append((k, base, proc, parent, time.time()))
            time.sleep(0.02)
            for job in list(running):
                k, base, proc, conn, t0 = job
                row = None
                if conn.poll():
                    try:
                        row = {**base, **conn.recv()}
                    except EOFError:
                        row = {**base, "status": "crashed"}
                elif not proc.is_alive():
                    row = {**base, "status": "crashed"}
                elif self.timeout_s is not None and time.time() - t0 > self.timeout_s:
                    row = {**base, "status": f"timeout (>{self.timeout_s:g} s)"}
                if row is None:
                    continue
                if proc.is_alive():
                    proc.kill()
                proc.join()
                conn.close()
                running.remove(job)
                rows[k] = row
                n_done += 1
                if progress:
                    _report(n_done, len(jobs), base["planner"], base["shot"], row, t_start)
        return rows

    @staticmethod
    def summarize(results) -> "object":
        """One row per planner: success rate, mean (and std) cost, moves, time, losses.

        ``win_rate`` is the fraction of shots on which the planner had the lowest
        cost among all planners in the table (ties count for each).
        """
        import pandas as pd

        d = results.copy()
        if "success" not in d:
            d["success"] = False
        d["success"] = d["success"].astype("boolean").fillna(False).astype(bool)
        ok = d[d["status"].isin(["ok", "incomplete"])]
        best = ok.groupby("shot")["cost"].transform("min")
        d["win"] = False
        d.loc[ok.index, "win"] = np.isclose(ok["cost"], best)
        rows = []
        for name in dict.fromkeys(d["planner"]):
            g = d[d["planner"] == name]
            s = g[g["status"].isin(["ok", "incomplete"])]
            row = {"planner": name, "kind": g["kind"].iloc[0], "shots": len(g),
                   "success_rate": g["success"].mean(),
                   "cost_mean": s["cost"].mean(), "cost_std": s["cost"].std(),
                   "moves": s["n_moves"].mean(), "time_ms": s["time_ms"].mean(),
                   "atoms_lost": s["atoms_lost"].mean(), "plan_s": s["plan_s"].mean(),
                   "win_rate": g["win"].mean()}
            if "ideal_cost" in s and s["ideal_cost"].notna().any():
                row["ideal_cost"] = s["ideal_cost"].mean()
                row["split_factor"] = s["split_factor"].mean()
            row["failed"] = int((~g["status"].isin(["ok", "incomplete"])).sum())
            rows.append(row)
        return pd.DataFrame(rows).sort_values("cost_mean", na_position="last",
                                              ignore_index=True)


def compare(results, baseline: str = "net_fly", metric: str = "cost"):
    """Is each planner better than `baseline`? Paired over the shots both completed.

    Works on the tables of :class:`Benchmark` (fast model) and
    :class:`~aodplan.env.PhysicsBenchmark` (physics referee). Lower `metric` is
    better. Returns one row per planner:

    * ``mean``, ``baseline``: the means of `metric` over the paired shots;
    * ``diff`` and ``se``: the mean of (planner - baseline) shot by shot, and its
      standard error. ``|diff| > 2 se`` is the usual sign of a real difference;
      more shots shrink ``se`` as one over their square root;
    * ``ratio``: mean over baseline mean;
    * ``better``: the fraction of shots on which the planner was strictly lower.
    """
    import pandas as pd

    d = results
    if "status" in d:
        d = d[d["status"].isin(["ok", "incomplete"])]
    keys = [k for k in ("task", "shot") if k in d]
    wide = d.pivot_table(index=keys, columns="planner", values=metric, aggfunc="first")
    if baseline not in wide:
        raise KeyError(f"baseline {baseline!r} is not in the table")
    rows = []
    for name in dict.fromkeys(d["planner"]):
        pair = wide[[name, baseline]].dropna() if name != baseline else wide[[name]].dropna()
        a = pair[name].to_numpy(float)
        b = pair[baseline].to_numpy(float) if name != baseline else a
        diff = a - b
        n = len(diff)
        rows.append({"planner": name, "shots": n, "mean": a.mean() if n else np.nan,
                     "baseline": b.mean() if n else np.nan,
                     "diff": diff.mean() if n else np.nan,
                     "se": diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     "ratio": a.mean() / b.mean() if n and b.mean() else np.nan,
                     "better": float((diff < 0).mean()) if n else np.nan})
    return pd.DataFrame(rows).sort_values("diff", ignore_index=True)


def _report(done, total, name, shot, row, t_start):
    status = row.get("status", "?")
    extra = f"cost {row['cost']:,.0f}" if "cost" in row else status
    print(f"[{done}/{total}] {name:>16s} shot {shot:<3d} {extra:<22s} "
          f"({time.time() - t_start:6.1f} s)", flush=True)

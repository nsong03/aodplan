"""Benchmark planners under the physics referee.

Like the fast-model `Benchmark`, every planner plays the same random loadings
(paired shots), but each shot is a full `Environment` episode: scheduling, sampled
losses, feedback rounds. Results are one row per planner and shot.

For large runs set the environment variable AODPLAN_KERNEL_DIR to a shared
directory: transport kernels and the scheduler's survival curves are then computed
once and reused by every worker and every later run.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

from ..benchmark import Task
from ..physics.params import DEFAULT_CONFIG, PhysicsConfig
from .episode import DEFAULT_WEIGHTS, Environment, GradeWeights

__all__ = ["PhysicsBenchmark"]

_ENV = None


def _init(config, rounds, scheduler_kwargs):
    global _ENV
    from .scheduler import SurvivalScheduler

    _ENV = Environment(config, SurvivalScheduler(config, **scheduler_kwargs), rounds)


def _resolve(planner):
    from ..planners.base import Planner, get_planner

    return planner if isinstance(planner, Planner) or callable(planner) and not isinstance(
        planner, str) else get_planner(planner)


def _play(args):
    planner, task, shot, seed0, weights = args
    grid, target = task.instance(shot, seed0)
    p = _resolve(planner)
    res = _ENV.run(grid, target, p, seed=10_000 * seed0 + shot)
    row = {"planner": planner if isinstance(planner, str) else getattr(p, "name", str(p)),
           "task": task.name, "shot": shot}
    row.update(res.summary(weights))
    return row


class PhysicsBenchmark:
    """Run planners on paired random shots under the physics model.

    planners         : names or Planner objects.
    task             : a `Task` (array, target, loading).
    n_shots          : shots per planner.
    config           : physics parameters.
    rounds           : feedback rounds per shot.
    scheduler_kwargs : passed to `SurvivalScheduler` (for example loss_cost=20e-3).
    n_workers        : processes (None: run inline).
    first_shot       : number of the first shot. A shot's random numbers depend only on
                       its number, so runs over different shots (on different machines)
                       can be concatenated, and a run can be extended later.
    """

    def __init__(self, planners, task: Task, n_shots: int = 10, seed0: int = 0,
                 config: PhysicsConfig = DEFAULT_CONFIG, rounds: int = 3,
                 scheduler_kwargs: dict | None = None, weights: GradeWeights = DEFAULT_WEIGHTS,
                 n_workers: int | None = None, first_shot: int = 0):
        self.planners = list(planners)
        self.task, self.n_shots, self.seed0 = task, n_shots, seed0
        self.first_shot = first_shot
        self.config, self.rounds = config, rounds
        self.scheduler_kwargs = scheduler_kwargs or {}
        self.weights, self.n_workers = weights, n_workers

    def run(self, progress: bool = False):
        import pandas as pd

        shots = range(self.first_shot, self.first_shot + self.n_shots)
        jobs = [(p, self.task, s, self.seed0, self.weights) for s in shots for p in self.planners]
        init = (self.config, self.rounds, self.scheduler_kwargs)
        rows = []
        if self.n_workers:
            with ProcessPoolExecutor(self.n_workers, initializer=_init, initargs=init) as ex:
                for i, row in enumerate(ex.map(_play, jobs)):
                    rows.append(row)
                    if progress:
                        print(f"[{i + 1}/{len(jobs)}] {row['planner']} shot {row['shot']} "
                              f"cost {row['cost']:.1f}", flush=True)
        else:
            _init(*init)
            for i, job in enumerate(jobs):
                rows.append(_play(job))
                if progress:
                    print(f"[{i + 1}/{len(jobs)}] {rows[-1]['planner']} shot {rows[-1]['shot']} "
                          f"cost {rows[-1]['cost']:.1f}", flush=True)
        return pd.DataFrame(rows)

    @staticmethod
    def summarize(table):
        """One row per planner, best mean cost first."""
        g = table.groupby("planner")
        out = g.agg(shots=("shot", "count"), success_rate=("success", "mean"),
                    fill=("fill", "mean"), defects=("defects", "mean"),
                    cost_mean=("cost", "mean"), cost_std=("cost", "std"),
                    time_ms=("time_ms", "mean"), motion_ms=("motion_ms", "mean"),
                    moves=("moves", "mean"), rounds=("rounds", "mean"),
                    atoms_lost=("atoms_lost", "mean"), lost_transport=("lost_transport", "mean"),
                    temp_uK=("temp_uK", "mean"), planning_s=("planning_s", "mean"))
        best = table.loc[table.groupby("shot")["cost"].idxmin(), "planner"].value_counts()
        out["win_rate"] = (best.reindex(out.index).fillna(0) / out["shots"]).values
        return out.sort_values("cost_mean").reset_index()

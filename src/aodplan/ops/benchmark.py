"""The Operational benchmark: planners keeping a running machine supplied.

The Preparation benchmark (`aodplan.benchmark.Benchmark`, `aodplan.env.PhysicsBenchmark`)
grades how fast and how completely a planner fills an array. The Operational
benchmark grades what a planner does while an error-corrected computation runs: each
shot is a run of a few thousand surface-code rounds of a Shor-sized workload on the
10,000-site machine, with losses drawn the same way for every planner. Its cost is
the expected time to a correct answer of the whole algorithm, extrapolated from the
run:

    failures = (mean logical error per round) x (rounds of the algorithm)
    cost     = wall-clock time of the algorithm x exp(failures)

(repeat the algorithm until one run succeeds). Lower is better; the table works with
`aodplan.benchmark.compare`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .engine import Machine
from .params import PROJECTED, TODAY, CodeModel, MachineParams
from .workload import ShorWorkload

__all__ = ["OperationalTask", "OperationalBenchmark", "OPERATIONAL_TASKS"]


@dataclass(frozen=True)
class OperationalTask:
    """A machine, a workload and a run length.

    rounds : surface-code rounds simulated per shot (the algorithm is longer: the
             result is extrapolated from the rounds after `warmup`).
    """

    name: str
    params: MachineParams = PROJECTED
    distance: int = 11
    workload: ShorWorkload = field(default_factory=ShorWorkload)
    rounds: int = 2000
    warmup: int = 200

    def machine(self) -> Machine:
        return Machine(params=self.params, code=CodeModel(self.distance), workload=self.workload)


OPERATIONAL_TASKS = {
    # the projected machine, 1 ms of AOD time after each 1 ms round
    "shor15": OperationalTask("shor15"),
    # the same with 0.75 ms: faster rounds, if the planner keeps up
    "shor15_fast": OperationalTask("shor15_fast",
                                   PROJECTED.replace(name="projected_fast", refill_window=0.75e-3)),
    # 0.55 ms: only a planner that packs refills and restocks cheaply keeps up
    "shor15_tight": OperationalTask("shor15_tight",
                                    PROJECTED.replace(name="projected_tight",
                                                      refill_window=0.55e-3)),
    # today's machine (losses outpace any refill; for reference)
    "shor15_today": OperationalTask("shor15_today", TODAY, rounds=400, warmup=100),
}


def _play(job):
    planner, task, shot = job
    m = task.machine()
    r = m.run(planner, rounds=task.rounds, seed=shot, warmup=task.warmup)
    s = r.summary()
    name = planner if isinstance(planner, str) else getattr(planner, "name", str(planner))
    return {"task": task.name, "planner": name, "shot": shot, "status": "ok",
            "cost": s["tts_s"], "failures": s["logical_error_per_round"] * s["algorithm_rounds"],
            **s}


class OperationalBenchmark:
    """Run operational planners on paired shots of a task.

    planners  : specs or `OperationalPlanner` objects.
    task      : an `OperationalTask` or the name of one in `OPERATIONAL_TASKS`.
    n_shots   : shots per planner; shot s uses seed s, so every planner sees the
                same losses and the same reloads.
    n_workers : processes (None: run inline).
    """

    def __init__(self, planners, task="shor15", n_shots: int = 4, first_shot: int = 0,
                 n_workers: int | None = None):
        self.planners = list(planners)
        self.task = OPERATIONAL_TASKS[task] if isinstance(task, str) else task
        self.n_shots, self.first_shot, self.n_workers = n_shots, first_shot, n_workers

    def run(self, progress: bool = False):
        import pandas as pd

        shots = range(self.first_shot, self.first_shot + self.n_shots)
        jobs = [(p, self.task, s) for s in shots for p in self.planners]
        rows = []
        if self.n_workers:
            with ProcessPoolExecutor(self.n_workers) as ex:
                it = ex.map(_play, jobs)
                for i, row in enumerate(it):
                    rows.append(row)
                    if progress:
                        _report(i, len(jobs), row)
        else:
            for i, job in enumerate(jobs):
                rows.append(_play(job))
                if progress:
                    _report(i, len(jobs), rows[-1])
        return pd.DataFrame(rows)


def _report(i, n, row):
    print(f"[{i + 1}/{n}] {row['planner']:>16s} shot {row['shot']:<3d} "
          f"failures {row['failures']:8.3f}  open holes "
          f"{row['unfilled_data'] + row['unfilled_ancilla']:6.2f}", flush=True)


def summarize(table) -> "pandas.DataFrame":  # noqa: F821
    """Mean of the main columns per planner (and task)."""
    cols = ["failures", "cost", "round_ms", "losses_per_round", "unfilled_data",
            "unfilled_ancilla", "moves_per_round", "atoms_per_move", "spares_min"]
    keys = [k for k in ("task", "planner") if k in table]
    out = table.groupby(keys, sort=False)[cols].mean()
    out["success"] = np.exp(-out["failures"])
    return out

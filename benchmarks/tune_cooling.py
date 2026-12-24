"""Find a sensible cooling policy: when to pause for a cooling cycle, and for how long.

    python benchmarks/tune_cooling.py --task square --planner flow_fly --shots 3

A cycle costs its duration and leaves exp(-duration / 1.1 ms) of the atoms' excess energy
(`physics.Cooling`). Run too often, it costs more time than it saves; too rarely, hot atoms
need slow moves and get lost. This script plays full-size shots over a grid of thresholds
and durations and writes one row per run. The shots (100, 101, ...) are not the ones the
benchmarks report.

Results: benchmarks/results/cooling_policy_*.csv, discussed in docs/physics.md.
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd

from aodplan.benchmark import Task
from aodplan.env import Environment, SurvivalScheduler
from aodplan.physics import DEFAULT_CONFIG, FOUR_AOD_CONFIG, Cooling, KernelCache
from aodplan.planners import get_planner

OUT = Path(__file__).parent / "results"
THRESHOLDS = (None, 100, 80, 60, 50, 40, 30)      # uK
DURATIONS = (1, 2, 3)                         # ms


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=["storage", "square"], default="square")
    p.add_argument("--planner", default="flow_fly")
    p.add_argument("--arch", choices=["crossed", "four"], default="crossed")
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--first-shot", type=int, default=100)
    a = p.parse_args()
    task = Task.storage_zone() if a.task == "storage" else Task.square(100)
    config = {"crossed": DEFAULT_CONFIG, "four": FOUR_AOD_CONFIG}[a.arch]
    planner, memo = get_planner(a.planner), {}

    def plan(grid, target):
        key = grid.occ.tobytes()
        if key not in memo:
            memo[key] = planner.solve(grid, target)
        return memo[key]

    kernels = KernelCache(config)
    scheduler = SurvivalScheduler(config, kernels=kernels)
    rows = []
    for shot in range(a.first_shot, a.first_shot + a.shots):
        grid, target = task.instance(shot)
        for threshold, duration in itertools.product(THRESHOLDS, DURATIONS):
            if threshold is None and duration != DURATIONS[0]:
                continue
            cooling = Cooling(threshold=threshold and threshold * 1e-6, duration=duration * 1e-3)
            env = Environment(config.replace(cooling=cooling), scheduler, kernels=kernels)
            r = env.run(grid, target, plan, seed=shot)
            rows.append({"task": a.task, "planner": a.planner, "arch": a.arch, "shot": shot,
                         "threshold_uK": threshold, "duration_ms": duration, **r.summary()})
            print({k: rows[-1][k] for k in ("shot", "threshold_uK", "duration_ms", "cost",
                                            "motion_ms", "coolings", "defects", "atoms_lost")},
                  flush=True)
            name = f"cooling_policy_{a.task}_{a.planner.split('(')[0]}_{a.arch}.csv"
            pd.DataFrame(rows).to_csv(OUT / name, index=False)


if __name__ == "__main__":
    main()

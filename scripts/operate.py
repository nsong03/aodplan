"""Run the Operational benchmark: planners keeping a running machine supplied.

    python scripts/operate.py                                   # default planners, refill_1000us
    python scripts/operate.py --planners refill_lines staged "my_ops.py:my_plan" \\
        --task refill_750us --shots 8 --workers 2 --baseline staged --out runs/ops.csv

Each shot is a run of the task's surface-code rounds with the losses of that shot's
seed; the cost is the number of qubit sites still empty after the refills.
"""

from __future__ import annotations

import argparse


def main():
    from aodplan.benchmark import compare
    from aodplan.ops import OPERATIONAL_TASKS, OperationalBenchmark
    from aodplan.ops.benchmark import summarize

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--planners", nargs="+",
                   default=["refill_nearest", "refill_lines", "staged"])
    p.add_argument("--task", default="refill_1000us", choices=sorted(OPERATIONAL_TASKS))
    p.add_argument("--shots", type=int, default=4)
    p.add_argument("--first-shot", type=int, default=0)
    p.add_argument("--rounds", type=int, default=None, help="override the task's rounds")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--baseline", default=None)
    p.add_argument("--out", default=None, help="CSV of every shot")
    a = p.parse_args()

    task = OPERATIONAL_TASKS[a.task]
    if a.rounds:
        from dataclasses import replace
        task = replace(task, rounds=a.rounds, warmup=min(task.warmup, a.rounds // 5))
    table = OperationalBenchmark(a.planners, task, n_shots=a.shots, first_shot=a.first_shot,
                                 n_workers=a.workers).run(progress=True)
    if a.out:
        table.to_csv(a.out, index=False)
    import pandas as pd

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summarize(table).round(3))
        base = a.baseline or a.planners[0]
        print(f"\npaired against {base} (predicted logical errors over the reference length):")
        print(compare(table, baseline=base, metric="failures").round(3))


if __name__ == "__main__":
    main()

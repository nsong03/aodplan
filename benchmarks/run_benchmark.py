"""Run the standard benchmarks and save the results.

    python benchmarks/run_benchmark.py storage --shots 20     # 50x200 storage zone
    python benchmarks/run_benchmark.py square --shots 10      # 60x60 target in 100x100

Writes ``results/<task>_raw.csv`` (one row per planner and shot) and
``results/<task>_summary.csv`` (one row per planner). Every plan is scored with
the default weights (c_load=10, c_move=1, c_kill=10).
"""

import argparse
from pathlib import Path

import pandas as pd

import aodplan as ap
from aodplan.benchmark import STORAGE_ZONE, Benchmark, Task

OUT = Path(__file__).parent / "results"
TASKS = {
    "storage": STORAGE_ZONE,
    "square": Task.square(100, side=60, load_p=0.6),
}

if __name__ == "__main__":
    ap_ = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap_.add_argument("task", choices=sorted(TASKS))
    ap_.add_argument("--shots", type=int, default=10)
    ap_.add_argument("--workers", type=int, default=2)
    ap_.add_argument("--timeout", type=float, default=300.0)
    ap_.add_argument("--planners", nargs="*", default=None)
    args = ap_.parse_args()

    # every planner runs; one that fails on a task is reported as failed
    planners = args.planners or ap.available_planners()
    bench = Benchmark(planners, TASKS[args.task], n_shots=args.shots,
                      n_workers=args.workers, timeout_s=args.timeout)
    table = bench.run()
    OUT.mkdir(exist_ok=True)
    table.drop(columns=[c for c in ("traceback",) if c in table]).to_csv(
        OUT / f"{args.task}_raw.csv", index=False)
    summary = Benchmark.summarize(table)
    summary.to_csv(OUT / f"{args.task}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(2).to_string())

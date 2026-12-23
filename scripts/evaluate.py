"""Benchmark planners under the physics referee (or the fast model) and say which wins.

    AODPLAN_KERNEL_DIR=/shared/kernels python scripts/evaluate.py \
        --planners net_fly flow_fly 'cnn_policy(policy="runs/flow_fly/policy.npz")' \
        --task zone --size 12 24 --rows 5 --load 0.55 --shots 400 --workers 32

    python scripts/evaluate.py --referee fast --planners net_fly my_planners.py:mine \
        --task zone --size 20 60 --rows 8 --load 0.55 --shots 20

Planners are names or specs (`aodplan.get_planner`): ``net_fly(c_kill=10)``,
``my_planners.py:my_planner``. The first planner is the baseline of the paired
comparison printed at the end (``--baseline`` to choose another): the mean
difference per shot and its standard error.

The kernel directory is shared by all workers and runs, so transport kernels and
survival curves are computed once.
"""

from __future__ import annotations

import argparse


def main():
    import aodplan as ap
    from aodplan.benchmark import Benchmark, Task, compare
    from aodplan.env import PhysicsBenchmark

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--planners", nargs="+", default=["net_fly", "flow_fly"])
    p.add_argument("--baseline", default=None, help="planner to compare against (first)")
    p.add_argument("--referee", choices=["physics", "fast"], default="physics")
    p.add_argument("--policy", help="weights for cnn_policy (shorthand for a spec)")
    p.add_argument("--task", choices=["square", "zone"], default="square")
    p.add_argument("--size", type=int, nargs="+", default=[16])
    p.add_argument("--side", type=int, default=10)
    p.add_argument("--rows", type=int, default=5, help="target rows for the zone task")
    p.add_argument("--load", type=float, default=0.6)
    p.add_argument("--shots", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--angle", type=float, default=0.0,
                   help="lattice orientation relative to the AODs (degrees)")
    p.add_argument("--arch", choices=["crossed", "four"], default="crossed",
                   help="a crossed AOD pair, or four AODs (in-plane moves)")
    p.add_argument("--rule", choices=["cost", "target"], default="cost",
                   help="scheduler rule: minimise expected cost, or reach --target")
    p.add_argument("--target", type=float, default=0.999, help="survival target for --rule target")
    p.add_argument("--loss-cost", type=float, default=10e-3, help="seconds a lost atom is worth")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    planners = [f'cnn_policy(policy="{a.policy}")' if (s == "cnn_policy" and a.policy) else s
                for s in a.planners]
    for spec in planners:
        ap.get_planner(spec)                          # fail early on a bad spec
    if a.task == "square":
        task = Task.square(a.size[0], side=a.side, load_p=a.load)
    else:
        rows, cols = (a.size + a.size)[:2]
        task = Task.storage_zone(rows=rows, cols=cols, block_rows=a.rows, load_p=a.load)

    if a.referee == "fast":
        table = Benchmark(planners, task, n_shots=a.shots, n_workers=a.workers).run()
        summary = Benchmark.summarize(table)
    else:
        from aodplan.physics import DEFAULT_CONFIG, FOUR_AOD_CONFIG, Lattice

        base = FOUR_AOD_CONFIG if a.arch == "four" else DEFAULT_CONFIG
        config = base.replace(lattice=Lattice(angle=a.angle))
        bench = PhysicsBenchmark(planners, task, n_shots=a.shots, rounds=a.rounds,
                                 config=config,
                                 scheduler_kwargs={"rule": a.rule, "target": a.target,
                                                   "loss_cost": a.loss_cost},
                                 n_workers=a.workers)
        table = bench.run(progress=True)
        summary = PhysicsBenchmark.summarize(table)
    if a.out:
        table.to_csv(a.out, index=False)
    print(summary.round(3).to_string())
    if len(planners) > 1:
        baseline = a.baseline or planners[0]
        print(f"\npaired comparison with {baseline} (cost; negative diff = cheaper):")
        print(compare(table, baseline=baseline).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

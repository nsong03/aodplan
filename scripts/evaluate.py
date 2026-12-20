"""Benchmark planners (including a trained CNN policy) under the physics referee.

    AODPLAN_KERNEL_DIR=/shared/kernels python scripts/evaluate.py \
        --planners net_fly li2025_ppm cnn_policy --policy runs/policy_c32/policy.npz \
        --task square --size 16 --side 10 --shots 200 --workers 32 --out results/eval.csv

The kernel directory is shared by all workers and runs, so transport kernels and
survival curves are computed once.
"""

from __future__ import annotations

import argparse


def main():
    import aodplan as ap
    from aodplan.benchmark import Task
    from aodplan.cnn import CNN
    from aodplan.cnn.policy import CNNPolicyPlanner
    from aodplan.env import PhysicsBenchmark

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--planners", nargs="+", default=["net_fly", "li2025_ppm"])
    p.add_argument("--policy", help="weights for cnn_policy (default: pretrained)")
    p.add_argument("--task", choices=["square", "zone"], default="square")
    p.add_argument("--size", type=int, nargs="+", default=[16])
    p.add_argument("--side", type=int, default=10)
    p.add_argument("--rows", type=int, default=5, help="target rows for the zone task")
    p.add_argument("--load", type=float, default=0.6)
    p.add_argument("--shots", type=int, default=20)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--angle", type=float, default=0.0,
                   help="lattice orientation relative to the AODs (degrees)")
    p.add_argument("--rule", choices=["cost", "target"], default="cost",
                   help="scheduler rule: minimise expected cost, or reach --target")
    p.add_argument("--target", type=float, default=0.999, help="survival target for --rule target")
    p.add_argument("--loss-cost", type=float, default=10e-3, help="seconds a lost atom is worth")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    planners = []
    for name in a.planners:
        if name == "cnn_policy":
            planners.append(CNNPolicyPlanner(CNN.load(a.policy) if a.policy else None))
        else:
            planners.append(ap.get_planner(name))
    if a.task == "square":
        task = Task.square(a.size[0], side=a.side, load_p=a.load)
    else:
        rows, cols = (a.size + a.size)[:2]
        task = Task.storage_zone(rows=rows, cols=cols, block_rows=a.rows, load_p=a.load)
    from aodplan.physics import DEFAULT_CONFIG, Lattice

    config = DEFAULT_CONFIG.replace(lattice=Lattice(angle=a.angle))
    bench = PhysicsBenchmark(planners, task, n_shots=a.shots, rounds=a.rounds, config=config,
                             scheduler_kwargs={"rule": a.rule, "target": a.target,
                                               "loss_cost": a.loss_cost},
                             n_workers=a.workers)
    table = bench.run(progress=True)
    if a.out:
        table.to_csv(a.out, index=False)
    print(PhysicsBenchmark.summarize(table).round(3).to_string())


if __name__ == "__main__":
    main()

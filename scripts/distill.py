"""Train a CNN move policy on any planner and compare it with its teacher, in one go.

    python scripts/distill.py --teacher flow_fly --instances 1600 --out runs/flow_fly
    python scripts/distill.py --teacher my_planners.py:my_planner --out runs/mine \
        --instances 20000 --size 12 32 --workers 32 --epochs 40     # on AWS

Steps (each is skipped when its output already exists, so a run can be resumed or
extended):

1. traces   `out/traces/`: (state, move) pairs from the teacher's plans on random
            arrays, in shards (`scripts/make_traces.py`);
2. train    `out/policy.npz` and `out/policy_int8.npz` (`scripts/train_policy.py`);
3. score    which way of ranking the network's candidate moves makes the student
            cheapest ("ratio" like net_fly, "potential" like flow_fly), saved in the
            weights' metadata so the planner uses it by default;
4. compare  student against teacher on fresh random arrays under the fast model,
            and with `--physics N` on N shots of a small storage zone under the
            physics referee; the table goes to `out/report.json`.

The student is then a planner spec like any other:

    cnn_policy(policy="runs/flow_fly/policy.npz")

which works in `Benchmark`, `PhysicsBenchmark` and every script's `--planners`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def fast_compare(planners: dict, n, size, load, seed):
    """Fast-model cost, fill and plan time of each planner ({label: spec or Planner})
    on the same n random tasks."""
    import aodplan as ap
    from aodplan.cnn.data import random_task

    rng = np.random.default_rng(seed)
    tasks = [random_task(rng, size=size, load=load) for _ in range(n)]
    out = {}
    for label, spec in planners.items():
        p = spec if isinstance(spec, ap.Planner) else ap.get_planner(spec)
        costs, fills, t = [], [], 0.0
        for grid, target in tasks:
            t0 = time.perf_counter()
            moves = p.solve(grid, target)
            t += time.perf_counter() - t0
            r = ap.simulate(grid, target, moves)
            costs.append(r.cost)
            fills.append(r.fill_fraction)
        out[label] = {"cost": float(np.mean(costs)), "fill": float(np.mean(fills)),
                      "plan_s": t / n, "costs": [float(c) for c in costs]}
    return out


def main():
    from make_traces import _shard, load_traces

    ap_ = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap_.add_argument("--teacher", required=True, help="planner name or spec")
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--instances", type=int, default=1600)
    ap_.add_argument("--per-shard", type=int, default=100)
    ap_.add_argument("--size", type=int, nargs=2, default=[10, 18])
    ap_.add_argument("--load", type=float, nargs=2, default=[0.5, 0.7])
    ap_.add_argument("--workers", type=int, default=2)
    ap_.add_argument("--channels", type=int, default=32)
    ap_.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8])
    ap_.add_argument("--epochs", type=int, default=25)
    ap_.add_argument("--batch", type=int, default=32)
    ap_.add_argument("--lr", type=float, default=2e-3)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--validate", type=int, default=40, help="random tasks for steps 3-4")
    ap_.add_argument("--physics", type=int, default=0, help="physics shots in step 4")
    a = ap_.parse_args()

    import aodplan as ap
    from aodplan.cnn import CNN
    from aodplan.cnn.policy import CNNPolicyPlanner

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ap.get_planner(a.teacher)                         # fail early on a bad spec
    t_all = time.time()

    # 1. traces
    traces = out / "traces"
    if not (traces / "meta.json").exists():
        traces.mkdir(exist_ok=True)
        n_shards = int(np.ceil(a.instances / a.per_shard))
        jobs = [(a.teacher, min(a.per_shard, a.instances - k * a.per_shard),
                 a.seed * 100_003 + k, a.size, a.load, traces / f"shard_{k:05d}.npz")
                for k in range(n_shards)]
        t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            total = sum(ex.map(_shard, jobs))
        (traces / "meta.json").write_text(json.dumps(
            {"teacher": a.teacher, "instances": a.instances, "size": a.size,
             "load": a.load, "examples": total}))
        print(f"[1/4] traces: {total} moves from {a.instances} arrays, {time.time() - t0:.0f} s",
              flush=True)
    else:
        print("[1/4] traces: found", flush=True)

    # 2. train
    weights = out / "policy.npz"
    if not weights.exists():
        from aodplan.cnn.net import build_model, export_weights
        from aodplan.cnn.policy import train_policy

        data = load_traces(traces)
        t0 = time.time()
        model = build_model(a.channels, tuple(a.dilations), out_channels=5)
        history = train_policy(model, data, epochs=a.epochs, batch_size=a.batch, lr=a.lr,
                               seed=a.seed, verbose=False)
        net = CNN(export_weights(model), meta={"teacher": a.teacher, "examples": len(data),
                                                "size": a.size, "load": a.load,
                                                "epochs": a.epochs, "channels": a.channels})
        rng = np.random.default_rng(a.seed)
        net.calibrate([data[i].x for i in rng.choice(len(data), min(32, len(data)),
                                                       replace=False)])
        net.save(weights)
        (out / "train.json").write_text(json.dumps(vars(a) | {"loss": history}))
        print(f"[2/4] train: {len(data)} examples, {a.epochs} epochs, final loss "
              f"{history[-1]:.3f}, {time.time() - t0:.0f} s", flush=True)
    else:
        print("[2/4] train: found", flush=True)
    net = CNN.load(weights)

    # 3. choose the candidate scoring
    if "score" not in net.meta:
        trial = fast_compare({s: CNNPolicyPlanner(net, score=s) for s in ("ratio", "potential")},
                             max(10, a.validate // 2), a.size, a.load, a.seed + 1)
        costs = {s: v["cost"] for s, v in trial.items()}
        net.meta["score"] = min(costs, key=costs.get)
        net.save(weights)
        net.export_int8(out / "policy_int8.npz")
        print(f"[3/4] score: {net.meta['score']} "
              f"(mean cost ratio {costs['ratio']:.0f}, potential {costs['potential']:.0f})",
              flush=True)
    else:
        print(f"[3/4] score: {net.meta['score']} (from the weights)", flush=True)

    # 4. compare with the teacher
    student = f'cnn_policy(policy="{weights}")'
    report = {"teacher": a.teacher, "student": student, "score": net.meta["score"]}
    fast = fast_compare({a.teacher: a.teacher, student: student}, a.validate, a.size, a.load,
                        a.seed + 2)
    tc, sc = (np.array(fast[k]["costs"]) for k in (a.teacher, student))
    report["fast"] = {k: {kk: vv for kk, vv in v.items() if kk != "costs"} for k, v in fast.items()}
    report["fast"]["student_over_teacher"] = float(sc.mean() / tc.mean())
    print(f"[4/4] fast model, {a.validate} random arrays:")
    for k, v in report["fast"].items():
        if isinstance(v, dict):
            print(f"      {k:50s} cost {v['cost']:8.1f}  fill {v['fill']:.3f}  "
                  f"plan {v['plan_s'] * 1e3:7.1f} ms")
    print(f"      student / teacher cost: {report['fast']['student_over_teacher']:.3f}")
    if a.physics:
        from aodplan.benchmark import Task, compare
        from aodplan.env import PhysicsBenchmark

        task = Task.storage_zone(rows=12, cols=24, block_rows=5, load_p=0.55)
        df = PhysicsBenchmark([a.teacher, student], task, n_shots=a.physics,
                              n_workers=a.workers).run(progress=False)
        df.to_csv(out / "physics.csv", index=False)
        cmp = compare(df, baseline=a.teacher)
        report["physics"] = cmp.to_dict(orient="records")
        print(f"      physics referee, {a.physics} shots of {task.name}:")
        print(cmp.to_string(index=False))
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"done in {time.time() - t_all:.0f} s. Use the student as:  {student}")


if __name__ == "__main__":
    main()

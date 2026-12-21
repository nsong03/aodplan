"""Benchmark every published planner on the scenario its paper designed it for.

Fast model at the paper's scale (paired shots, every planner of a scenario sees the
same loadings), and optionally the physics referee on each scenario's shrunken
version.

    python benchmarks/run_literature.py --shots 20 --workers 2
    python benchmarks/run_literature.py --physics --shots 4

Writes benchmarks/results/literature_fast_raw.csv and literature_fast.csv (and the
physics equivalents).
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from aodplan.benchmark import Benchmark
from aodplan.planners import available_planners
from aodplan.scenarios import SCENARIOS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def _has_atommovr() -> bool:
    try:
        import atommovr  # noqa: F401
    except ImportError:
        return False
    return True


def planners_for(sc, skip_slow=()):
    have = set(available_planners())
    names = [p for p in sc.planners + sc.baselines if p in have and p not in skip_slow]
    if not _has_atommovr():
        names = [p for p in names if p not in ("vala2005_bc", "harle2026_genbalance")]
    return list(dict.fromkeys(names))


def run_fast(shots, workers, only=None, timeout=600):
    rows = []
    for name, sc in SCENARIOS.items():
        if only and name not in only:
            continue
        t0 = time.time()
        names = planners_for(sc)
        # small targets: many shots load too few atoms, so run twice as many
        n = 2 * shots if sc.task.target.n_required <= 60 else shots
        b = Benchmark(names, sc.task, n_shots=n, n_workers=workers,
                      timeout_s=timeout if workers else None)
        tab = b.run(progress=False)
        tab["scenario"] = name
        tab["designed_for"] = tab["planner"].isin(sc.planners)
        rows.append(tab)
        print(f"{name:28s} {len(names)} planners  {time.time() - t0:6.1f} s", flush=True)
    raw = pd.concat(rows, ignore_index=True)
    return raw


def summarize(raw):
    out = []
    for (sc, pl), g in raw.groupby(["scenario", "planner"], sort=False):
        ok = g[g["status"].isin(["ok", "incomplete"])]
        feas = g[g["status"] != "infeasible"]
        out.append({
            "scenario": sc, "planner": pl, "designed_for": bool(g["designed_for"].iloc[0]),
            "shots": len(feas),
            "success": float(ok["success"].fillna(False).astype(bool).sum()) / max(1, len(feas)),
            # a rectangle planner's own moves are its operations
            "paper_ops": (ok["ideal_moves"].mean()
                          if "ideal_moves" in ok and ok["ideal_moves"].notna().any()
                          else ok["n_moves"].mean()),
            "hw_moves": ok["n_moves"].mean(), "time_ms": ok["time_ms"].mean(),
            "atoms_lost": ok["atoms_lost"].mean(), "cost": ok["cost"].mean(),
            "plan_s": ok["plan_s"].mean(),
            "failed": int((~feas["status"].isin(["ok", "incomplete"])).sum()),
        })
    return pd.DataFrame(out)


def feasible_shots(raw):
    """Mark the shots the environment played. PhysicsBenchmark runs every shot,
    but the environment starts no round when the loading (after the first image)
    holds fewer atoms than target sites; the fast benchmark skips those shots."""
    return raw.assign(feasible=(raw["rounds"] > 0) | raw["success"].astype(bool))


def summarize_physics(raw):
    raw = feasible_shots(raw)
    out = []
    for (sc, pl), g in raw.groupby(["scenario", "planner"], sort=False):
        g = g[g["feasible"]]
        out.append({"scenario": sc, "planner": pl, "designed_for": bool(g["designed_for"].iloc[0]),
                    "shots": len(g), "success": g["success"].astype(bool).mean(),
                    "fill": g["fill"].mean(), "rounds": g["rounds"].mean(),
                    "moves": g["moves"].mean(), "time_ms": g["time_ms"].mean(),
                    "atoms_lost": g["atoms_lost"].mean()})
    return pd.DataFrame(out)


def run_physics(shots, workers, only=None):
    from aodplan.env import PhysicsBenchmark

    rows = []
    for name, sc in SCENARIOS.items():
        if sc.small is None or (only and name not in only):
            continue
        t0 = time.time()
        names = planners_for(sc, skip_slow=("net_fly",))
        n = 2 * shots if sc.small.target.n_required <= 40 else shots
        tab = PhysicsBenchmark(names, sc.small, n_shots=n, n_workers=workers).run()
        tab["scenario"] = name
        tab["designed_for"] = tab["planner"].isin(sc.planners)
        rows.append(tab)
        print(f"{name:28s} physics {len(names)} planners  {time.time() - t0:6.1f} s", flush=True)
    return pd.concat(rows, ignore_index=True)


def _merge(path, raw, only):
    """With --only, replace just those scenarios' rows in the existing results."""
    if not only or not os.path.exists(path):
        return raw
    old = pd.read_csv(path)
    order = list(dict.fromkeys(list(old["scenario"]) + list(raw["scenario"])))
    raw = pd.concat([old[~old["scenario"].isin(only)], raw], ignore_index=True)
    return raw.sort_values("scenario", key=lambda s: s.map(order.index), kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--physics", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.physics:
        path = os.path.join(OUT, "literature_physics_raw.csv")
        raw = _merge(path, run_physics(a.shots, a.workers, a.only), a.only)
        raw.to_csv(path, index=False)
        summarize_physics(raw).to_csv(os.path.join(OUT, "literature_physics.csv"), index=False)
    else:
        path = os.path.join(OUT, "literature_fast_raw.csv")
        raw = _merge(path, run_fast(a.shots, a.workers, a.only), a.only)
        raw.to_csv(path, index=False)
        s = summarize(raw)
        s.to_csv(os.path.join(OUT, "literature_fast.csv"), index=False)
        pd.set_option("display.width", 200)
        print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

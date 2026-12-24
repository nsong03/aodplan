"""Crossed AOD pair against four AODs: transport limits and rearrangement.

    python benchmarks/run_architectures.py transport
    python benchmarks/run_architectures.py rearrange --workers 2
    python benchmarks/run_architectures.py large --task storage

* transport : shortest move that keeps >= 99% of the atoms, against distance, in free
              space (minimum-jerk ramp, 87Rb at 15 uK).
* rearrange : full episodes (images, moves, sampled losses, up to three rounds) for
              several planners on the same random loadings with both architectures.
* large     : ten full-size shots (50 x 200 zone or 100 x 100 square), six planners.

Results: benchmarks/results/arch_*.csv, discussed in docs/architectures.md.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aodplan.benchmark import Task
from aodplan.env import Environment, PhysicsBenchmark, SurvivalScheduler
from aodplan.physics import (
    DEFAULT_CONFIG,
    FOUR_AOD_CONFIG,
    FourAOD,
    Lattice,
    Tweezer,
    simulate_transport,
)
from aodplan.physics.trajectory import Path as Track
from aodplan.planners import get_planner

OUT = Path(__file__).parent / "results"
ARCHS = {
    "crossed": DEFAULT_CONFIG,
    "four": FOUR_AOD_CONFIG,
    # non-ideal devices: an imperfect relay, and less light through four AODs
    "four, 10% lens mismatch": FOUR_AOD_CONFIG.replace(aod=FourAOD(mismatch=0.10)),
    "four, 0.6x tweezer depth": FOUR_AOD_CONFIG.replace(tweezer=Tweezer(depth_hz=12e6)),
    "four, 0.6x tweezer and static depth": FOUR_AOD_CONFIG.replace(
        tweezer=Tweezer(depth_hz=12e6), lattice=Lattice(trap=Tweezer(depth_hz=6e6))),
}
PLANNERS = ["flow_fly", "net_fly(c_kill=10)", "li2025_ppm", "assignment", "rect_fly_hybrid",
            "cimring2023_redrec", "sturm2026", "barredo2016"]
TASKS = {"square_14x14": (Task.square(14, side=8), 100),
         "zone_12x24": (Task.storage_zone(12, 24, 5), 100),
         "square_30x30": (Task.square(30, side=18), 30)}


def transport():
    rows = []
    for arch, config in ARCHS.items():
        for direction, unit in (("one axis", (0, 1)), ("diagonal", (1, 1))):
            for d in (6, 15, 30, 45, 60, 90, 120):
                def survival(us, d=d, unit=unit, config=config):
                    p = Track(np.array([[0.0, 0.0], np.array(unit) * d / 3]), np.array([us * 1e-6]))
                    return simulate_transport(p, 400, config, rng=1, static_traps=False).survival
                us = 10
                while min(survival(us + k) for k in (0, 5, 10)) < 0.99:   # and stays there
                    us += 5
                rows.append({"arch": arch, "direction": direction, "um_per_axis": d,
                             "time_us": us})
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "arch_transport.csv", index=False)


def rearrange(workers, shots, only=None):
    path = OUT / "arch_rearrange_raw.csv"
    tables = []
    if only and path.exists():
        old = pd.read_csv(path)
        tables.append(old[~old.arch.isin(only)])
    for name, (task, n) in TASKS.items():
        for arch, config in ARCHS.items():
            if only and arch not in only:
                continue
            planners = PLANNERS if arch in ("crossed", "four") else ["flow_fly"]
            t0 = time.time()
            t = PhysicsBenchmark(planners, task, n_shots=shots or n, config=config,
                                 n_workers=workers).run()
            t.insert(0, "arch", arch)
            tables.append(t)
            print(name, arch, f"{time.time() - t0:.0f} s", flush=True)
            print(t.groupby("planner")[["cost", "motion_ms", "moves", "rounds", "atoms_lost"]]
                  .mean().round(2).sort_values("cost").to_string(), flush=True)
            pd.concat(tables).to_csv(path, index=False)


def large(which, shots, resume=False):
    task = Task.storage_zone() if which == "storage" else Task.square(100)
    path = OUT / f"arch_large_{which}.csv"
    rows = pd.read_csv(path).to_dict("records") if resume and path.exists() else []
    done = {(r["shot"], r["planner"]) for r in rows if r["arch"] == "four"}
    for shot in range(shots or 10):
        grid, target = task.instance(shot)
        for spec in ("li2025_ppm", "assignment", "cimring2023_redrec", "sturm2026",
                     "net_fly(c_kill=10)", "flow_fly"):
            if (shot, spec) in done:
                continue
            planner, memo = get_planner(spec), {}

            def plan(g, t, planner=planner, memo=memo):
                key = g.occ.tobytes()
                if key not in memo:
                    memo[key] = planner.solve(g, t)
                return memo[key]

            for arch in ("crossed", "four"):
                env = Environment(ARCHS[arch], SurvivalScheduler(ARCHS[arch]))
                t0 = time.perf_counter()
                r = env.run(grid, target, plan, seed=shot, keep_logs=True)
                rows.append({"task": which, "planner": spec, "arch": arch, "shot": shot,
                             "simulation_s": time.perf_counter() - t0 - r.planning_time,
                             "atom_moves": sum(m.carried for m in r.logs), **r.summary()})
                print({k: rows[-1][k] for k in ("planner", "arch", "shot", "simulation_s",
                                                "motion_ms", "defects", "moves", "atom_moves",
                                                "atoms_lost", "cost")}, flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("what", choices=["transport", "rearrange", "large"])
    p.add_argument("--task", choices=["storage", "square"], default="storage")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--shots", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="keep the shots already played (large)")
    p.add_argument("--archs", nargs="+", choices=list(ARCHS), help="rerun only these (rearrange)")
    a = p.parse_args()
    {"transport": transport, "rearrange": lambda: rearrange(a.workers, a.shots, a.archs),
     "large": lambda: large(a.task, a.shots, a.resume)}[a.what]()

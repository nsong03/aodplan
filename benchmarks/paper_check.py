"""Do the reimplementations reproduce what their papers report?

For each paper that states a number this package can compute on the same
scenario, compute it over paired shots and set it beside the paper's value.
Writes benchmarks/results/literature_paper_check.csv.

    python benchmarks/paper_check.py --shots 100
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from aodplan import ParallelMove, get_planner
from aodplan.scenarios import SCENARIOS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def shots(task, n):
    k = 0
    while n:
        g, t = task.instance(k)
        k += 1
        if t.is_feasible(g):
            n -= 1
            yield g, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100)
    n = ap.parse_args().shots
    rows = []

    def add(paper, scenario, planner, quantity, paper_value, ours, note=""):
        rows.append({"paper": paper, "scenario": scenario, "planner": planner,
                     "quantity": quantity, "paper_value": paper_value,
                     "ours_mean": float(np.mean(ours)), "ours_sd": float(np.std(ours)),
                     "ours_max": float(np.max(ours)), "shots": len(ours), "note": note})

    sc = SCENARIOS["schymik2020_14x14"]
    comp = [len(get_planner("schymik2020_compression").plan(g, t)) for g, t in shots(sc.task, n)]
    smf = [len(get_planner("barredo2016").plan(g, t)) for g, t in shots(sc.task, n)]
    lsap2 = [len(get_planner("schymik2020_lsap2").plan(g, t)) for g, t in shots(sc.task, n)]
    add("Schymik 2020", sc.name, "schymik2020_compression", "moves (bound N = 196)",
        "<= 196; 195 in their example", comp)
    add("Schymik 2020", sc.name, "barredo2016", "moves, shortest-moves-first",
        "444 in their example", smf)
    add("Schymik 2020", sc.name, "schymik2020_lsap2", "moves",
        "about the same as compression", lsap2)

    for name in ("sheng2021_14x14", "sheng2021_5x6"):
        sc = SCENARIOS[name]
        r = [len(get_planner("sheng2021_hca").plan(g, t)) / int((t.mask & ~g.occ).sum())
             for g, t in shots(sc.task, n)]
        add("Sheng 2021", name, "sheng2021_hca", "moves per defect", "about 1 (N_m ~ N)", r)

    sc = SCENARIOS["zhu2024_14x14"]
    N = sc.task.target.n_required
    caps = [len(get_planner("zhu2024_pca").plan(g, t)) for g, t in shots(sc.task, n)]
    add("Zhu 2024", sc.name, "zhu2024_pca", "captures C (one per operation)",
        f"{2.887 * N ** 0.5 + 0.154 * N:.1f} from their fits (C_para + C_post)", caps)
    sc = SCENARIOS["tetris_pca_30x30"]
    N = sc.task.target.n_required
    caps = [len(get_planner("zhu2024_pca").plan(g, t)) for g, t in shots(sc.task, max(10, n // 5))]
    add("Zhu 2024", sc.name, "zhu2024_pca", "captures C (one per operation)",
        f"{2.887 * N ** 0.5 + 0.154 * N:.1f} from their fits (C_para + C_post)", caps)

    sc = SCENARIOS["sturm2026_32x32"]
    per = []
    for g, t in shots(sc.task, max(10, n // 5)):
        raw = get_planner("sturm2026").plan(g, t)
        sizes = [len(m) for m in raw if isinstance(m, ParallelMove)]
        per.append(float(np.median(sizes)))
    add("Sturm 2026", sc.name, "sturm2026", "median atoms per parallel move", "13 (+14/-11)", per)

    sc = SCENARIOS["tian2023_15x15"]
    ops = [len(get_planner("psca").plan(g, t)) for g, t in shots(sc.task, max(10, n // 5))]
    add("Tian 2023", sc.name, "psca", "moves at 15 tweezers", "29.61",
        ops, "this package's port counts line moves (one shift each), not the paper's operations")

    line_note = "this package's port counts line moves (one shift each), not the paper's steps"
    sc = SCENARIOS["zhang2025_20x20"]
    ops = [len(get_planner("zhang2025_pcfa").plan(g, t))
           for g, t in shots(sc.task, max(10, n // 5))]
    add("Zhang 2025", sc.name, "zhang2025_pcfa", "steps, 20x20 target", "typically < 30",
        ops, line_note)
    sc = SCENARIOS["li2025_32x32"]
    ops = [len(get_planner("li2025_ppm").plan(g, t)) for g, t in shots(sc.task, max(10, n // 5))]
    add("Li 2025", sc.name, "li2025_ppm", "steps, 1,024 atoms", "35 (abstract)", ops,
        line_note + "; array size is our choice")

    sc = SCENARIOS["endres2016_1d"]
    ops = [len(get_planner("endres2016").plan(g, t)) for g, t in shots(sc.task, n)]
    add("Endres 2016", sc.name, "endres2016", "frequency sweeps", "1", ops)

    out = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    out.to_csv(os.path.join(OUT, "literature_paper_check.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

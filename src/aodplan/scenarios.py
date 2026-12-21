"""The scenarios the published algorithms were designed for.

Each :class:`Scenario` is a :class:`~aodplan.benchmark.Task` (array, target,
loading probability) taken from a paper, the planners that paper proposed, and a
note on where every number comes from. ``Scenario.small`` is a shrunken version
with the same shape of problem and about the same surplus of atoms, for the
physics referee, whose shots take seconds rather than milliseconds.

>>> from aodplan.scenarios import SCENARIOS
>>> s = SCENARIOS["schymik2020_14x14"]
>>> s.task.shape, s.task.target.n_required, s.task.load_p
((20, 20), 196, 0.55)

All targets sit on the square grid of this package. Where a paper used another
lattice (triangular, honeycomb) or a trap pattern this package cannot make, the
note says so and the scenario keeps the paper's numbers on a square grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .benchmark import Task
from .core.target import Target

__all__ = ["Scenario", "SCENARIOS", "scenario_table"]


@dataclass(frozen=True)
class Scenario:
    name: str
    task: Task
    planners: tuple[str, ...]
    paper: str
    note: str
    small: Task | None = None
    baselines: tuple[str, ...] = field(default=("assignment", "net_fly", "flow_fly"))


def _block(shape, rows, cols, p, name, desc, anchor="center"):
    return Task(name, Target.block(shape, rows, cols, anchor=anchor), p, desc)


def _checker(n, p, name):
    m = np.zeros((n, n), bool)
    m[(np.add.outer(np.arange(n), np.arange(n)) % 2) == 0] = True
    return Task(name, Target(m), p, f"{n}x{n} array, checkerboard of {m.sum()} sites, "
                f"{p:.0%} loading")


def _sc(name, task, planners, paper, note, small=None, baselines=None):
    kw = {} if baselines is None else {"baselines": tuple(baselines)}
    return Scenario(name, task, tuple(planners), paper, note, small, **kw)


_LIST = [
    _sc("endres2016_1d",
        _block((1, 100), 1, 50, 0.6, "endres2016_1d", "1x100 chain, leftmost 50, 60% loading",
               anchor="topleft"),
        ["endres2016"], "Endres et al. 2016",
        "100 tweezers from one AOD, loading p ~ 0.6, defect-free chains of 50 "
        "(p_50 = 0.53 measured). Target: the 50 leftmost sites.",
        _block((1, 30), 1, 15, 0.6, "endres2016_1d_small", "1x30 chain, leftmost 15",
               anchor="topleft"),
        baselines=("assignment", "net_fly", "flow_fly")),
    _sc("barredo2016_5x5",
        _block((7, 7), 5, 5, 0.5, "barredo2016_5x5", "7x7 traps, central 5x5, 50% loading"),
        ["barredo2016"], "Barredo et al. 2016",
        "About 2N traps loaded at p ~ 0.5, 5x5 target run 100 times (filling 96%). "
        "7x7 = 49 traps is our choice of '2N'; the paper's SLM pattern was not a "
        "full square.", None),
    _sc("barredo2016_checker50",
        _checker(10, 0.5, "barredo2016_checker50"),
        ["barredo2016", "schymik2020_lsap1", "schymik2020_lsap2"],
        "Barredo et al. 2016; Schymik et al. 2020",
        "N ~ 50 targets in ~2N traps at p ~ 0.5; Barredo's assembly time is linear in "
        "N for a checkerboard, and Schymik et al. (Fig. 1, 5d) use staggered targets "
        "as a test case. 10x10 with a 50-site checkerboard.",
        _checker(8, 0.5, "barredo2016_checker_small")),
    _sc("lee2017_3x3",
        _block((7, 7), 3, 3, 0.5, "lee2017_3x3", "7x7 traps, central 3x3, 50% loading"),
        ["assignment"], "Lee, Kim and Ahn 2017",
        "Hungarian matching; experiment relocates atoms from a partially filled 7x7 "
        "array into a 3x3 target (24% success after the first stage). The paper "
        "moves atoms with holographic (SLM) tweezers; here they move on the AOD "
        "model, routed as L-paths.", None),
    _sc("ohl_de_mello2019_10x10",
        _block((19, 19), 10, 10, 0.53, "ohl_de_mello2019_10x10",
               "19x19 traps, central 10x10, 53% loading"),
        ["ohl_de_mello2019", "barredo2016"], "Ohl de Mello et al. 2019",
        "19x19 = 361-site workspace from a microlens array, 191(17) atoms loaded "
        "(53%), 10x10 target (N = 100) in the sorting sequence.",
        _block((10, 10), 5, 5, 0.53, "ohl_de_mello2019_small", "10x10, central 5x5")),
    _sc("schymik2020_14x14",
        _block((20, 20), 14, 14, 0.55, "schymik2020_14x14",
               "20x20 traps, central 14x14, 55% loading"),
        ["schymik2020_compression", "schymik2020_lsap1", "schymik2020_lsap2", "barredo2016"],
        "Schymik et al. 2020",
        "Compact 14x14 target (N = 196) from ~2N traps at 50-60% filling: "
        "compression 195 moves vs 444 for shortest-moves-first in the paper's "
        "example. 20x20 = 400 traps is our square '2N'.",
        _block((11, 11), 7, 7, 0.55, "schymik2020_small", "11x11, central 7x7")),
    _sc("sheng2021_5x6",
        _block((8, 8), 5, 6, 0.53, "sheng2021_5x6", "8x8 traps, central 5x6, 53% loading"),
        ["sheng2021_hca", "sheng2021_asa", "ohl_de_mello2019"], "Sheng et al. 2021",
        "Experiment: 8x8 AOD tweezer array, 53% loading, 5x6 target (98.4% filling "
        "with HCA). ohl_de_mello2019 stands in for their HPFA.", None),
    _sc("sheng2021_14x14",
        _block((21, 21), 14, 14, 0.5, "sheng2021_14x14", "21x21 traps, central 14x14, 50% loading"),
        ["sheng2021_hca", "sheng2021_asa", "ohl_de_mello2019"], "Sheng et al. 2021",
        "Simulations: 14x14 target at 50% loading over 10,000 instances; the array "
        "size is not stated, 21x21 is our choice (~2.25N traps).",
        _block((11, 11), 7, 7, 0.5, "sheng2021_small", "11x11, central 7x7")),
    _sc("ebadi2021_256",
        _block((30, 34), 16, 16, 0.55, "ebadi2021_256", "30x34 traps, central 16x16, 55% loading"),
        ["ebadi2021"], "Ebadi et al. 2021",
        "SLM array of 34x30 = 1020 traps (Extended Data Fig. 1), 50-60% loading, "
        "16x16 = 256-atom target. Rearrangement 50-100 ms, filling ~98.5% per round.",
        _block((12, 14), 7, 7, 0.55, "ebadi2021_small", "12x14, central 7x7")),
    _sc("tian2023_15x15",
        _block((20, 20), 15, 15, 0.75, "tian2023_15x15", "20x20 traps, central 15x15, 75% loading"),
        ["psca"], "Tian et al. 2023",
        "20x20 static tweezers, 75-78% loading with gray molasses, 15x15 = 225-atom "
        "target; with up to 15 tweezers the mean is 29.61 moves. The experiment's "
        "lattice is triangular (AODs at 60 degrees); here it is square.",
        _block((10, 10), 7, 7, 0.75, "tian2023_small", "10x10, central 7x7")),
    _sc("tetris_pca_30x30",
        _block((44, 44), 30, 30, 0.5, "tetris_pca_30x30",
               "44x44 traps, central 30x30, 50% loading"),
        ["wang2023_tetris", "zhu2024_pca"], "Wang et al. 2023; Zhu et al. 2024",
        "Both size the array as ceil(sqrt(2) L + 1) for an L x L target at 50% "
        "loading (Wang: Video 1 shows 30x30 from 44x44; Zhu: L' = ceil(p^-1/2 L + 1)).",
        _block((16, 16), 10, 10, 0.5, "tetris_pca_small", "16x16, central 10x10"),
        baselines=("assignment", "flow_fly")),
    _sc("zhu2024_14x14",
        _block((21, 21), 14, 14, 0.5, "zhu2024_14x14", "21x21 traps, central 14x14, 50% loading"),
        ["zhu2024_pca", "wang2023_tetris"], "Zhu et al. 2024",
        "N = 196 is one of the target sizes in the paper's Fig. 3; L' = ceil(p^-1/2 L + 1) = 21.",
        None),
    _sc("cooper_32x64",
        _block((64, 32), 32, 32, 0.6, "cooper_32x64",
               "64 rows x 32 columns, rows 16-47 full width, 60% loading"),
        ["cimring2023_redrec", "afiouni2025_bird"], "Cimring et al. 2023; Afiouni et al. 2025",
        "Centre-compact 32x32 = 1024 atoms in a 32 x 64 grid at loading 0.6 "
        "(Cimring Fig. 10; Afiouni Figs. 3 and 5): the target spans the full width, "
        "the columns are the long direction.",
        _block((24, 12), 12, 12, 0.6, "cooper_small", "24 rows x 12 columns, full width"),
        baselines=("assignment", "flow_fly")),
    _sc("elsabeh2023_16x32",
        _block((32, 16), 16, 16, 0.6, "elsabeh2023_16x32",
               "32 rows x 16 columns, rows 8-23 full width, 60% loading"),
        ["elsabeh2023_aro", "cimring2023_redrec", "afiouni2025_bird"], "El Sabeh et al. 2023",
        "16x16 target in a 16-wide grid (the paper uses 16 x 36 and 16 x 38 with loss; "
        "the lossless referee here needs only N_t = N_T / 0.6, so 16 x 32).",
        _block((20, 10), 10, 10, 0.6, "elsabeh2023_small", "20 rows x 10 columns, full width")),
    _sc("guo2024_30x30",
        _block((50, 50), 30, 30, 0.5, "guo2024_30x30", "50x50 traps, central 30x30, 50% loading"),
        ["compression"], "Guo et al. 2024",
        "QRM: 30x30 compact target from a 50x50 initial array at ~50% loading.",
        _block((16, 16), 10, 10, 0.5, "guo2024_small", "16x16, central 10x10"),
        baselines=("assignment", "flow_fly")),
    _sc("savola2025_40x40",
        _block((50, 50), 40, 40, 0.7, "savola2025_40x40",
               "50x50 traps, central 40x40, 70% loading"),
        ["savola2025_atlas"], "Savola and Paler 2025",
        "W = 50, p_occ = 0.7 (their Fig. 3b); L from their sizing rule with no loss: "
        "m = 2 sqrt(50/30), I_eff = 0.95 I, L = floor(sqrt(I_eff)) = 40.",
        _block((14, 14), 11, 11, 0.7, "savola2025_small", "14x14, central 11x11"),
        baselines=("assignment", "flow_fly")),
    _sc("sturm2026_32x32",
        _block((43, 43), 32, 32, 0.7, "sturm2026_32x32", "43x43 traps, central 32x32, 70% loading"),
        ["sturm2026"], "Sturm et al. 2026",
        "43x43 processor array; after supercharging it holds 1292(30) atoms on "
        "average (70%); 32x32 = 1024-site target.",
        _block((14, 14), 10, 10, 0.7, "sturm2026_small", "14x14, central 10x10"),
        baselines=("assignment", "flow_fly")),
    _sc("harle2026_12x12",
        _block((16, 16), 12, 12, 0.6, "harle2026_12x12", "16x16 traps, central 12x12, 60% loading"),
        ["harle2026_parhungarian", "harle2026_parlbap", "vala2005_bc", "harle2026_genbalance",
         "assignment"], "Harle et al. 2026",
        "atommovr's noise study: a 12x12 fully filled target in a 16x16 array at 60% "
        "loading (Fig. 4).",
        _block((10, 10), 7, 7, 0.6, "harle2026_small", "10x10, central 7x7")),
    _sc("zhang2025_20x20",
        _block((20, 42), 20, 20, 0.5, "zhang2025_20x20",
               "20x42 traps, left 20x20, 50% loading", anchor="topleft"),
        ["zhang2025_pcfa"], "Zhang et al. 2025",
        "PCFA: a 20x20 target typically in fewer than 30 steps (Sec. 4), 50% loading. "
        "The paper's worked examples use an array as tall as the target and 2L + 2 "
        "wide (6x14 for 6x6, 8x18 for 8x8), its rows compressed toward the target; "
        "it does not give the array for the 20x20 runs, so 20x42 follows that rule. "
        "Which end the target sits at is not stated; the left end here.",
        _block((8, 18), 8, 8, 0.5, "zhang2025_small", "8x18, left 8x8 (the paper's example)",
               anchor="topleft"),
        baselines=("assignment", "flow_fly")),
    _sc("li2025_32x32",
        _block((47, 47), 32, 32, 0.5, "li2025_32x32", "47x47 traps, central 32x32, 50% loading"),
        ["li2025_ppm"], "Li et al. 2025",
        "PPM: 1,024 atoms in 35 steps (abstract). The array is not in the abstract; "
        "47x47 at 50% is our choice (ceil(sqrt(2) L + 1)).",
        _block((16, 16), 10, 10, 0.5, "li2025_small", "16x16, central 10x10"),
        baselines=("assignment", "flow_fly")),
]

#: Scenario name -> Scenario.
SCENARIOS: dict[str, Scenario] = {s.name: s for s in _LIST}


def scenario_table():
    """One row per scenario: array, target, loading, planners, paper."""
    import pandas as pd

    rows = []
    for s in _LIST:
        rows.append({"scenario": s.name, "array": "x".join(map(str, s.task.shape)),
                     "targets": s.task.target.n_required, "load_p": s.task.load_p,
                     "planners": ", ".join(s.planners), "paper": s.paper})
    return pd.DataFrame(rows)

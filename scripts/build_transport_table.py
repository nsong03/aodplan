"""Measure the transport table the operational referee uses.

    AODPLAN_KERNEL_DIR=kernels python scripts/build_transport_table.py --workers 2

For each pair of leg lengths (|dr|, |dc|) on a grid of 0 to 96 sites, the physics
referee's `SurvivalScheduler` measures the survival curve of an L-path move through
the lattice; every duration where survival may be high is refined to 384 atoms. A
running machine moves next to live qubits, so a measured survival of at least the
target (0.997: at most one atom lost of 384) counts as loss-free: the loss left there
is below what the Monte Carlo resolves and is a hardware parameter
(`MachineParams.transport_survival`). Below the target the measured loss counts.

The table keeps, for each pair, the duration with the lowest expected cost

    duration + loss_price x (measured loss, or 0 if loss-free)

with an operational loss price of 50 ms per atom (five times the Preparation
grading's): the machine takes the shortest loss-free duration unless it is much
slower than a nearly loss-free one. Long moves, which cross many lattice sites at
speeds that heat the atom, often have no loss-free duration short enough.

The table is written to `src/aodplan/ops/transport_default.json` and read by
`aodplan.ops.TransportTable`, which interpolates between grid points. Rebuild it after
changing the physics.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

GRID = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)


def _one(args):
    a, b, t_max, n_grid, target, price = args
    from aodplan.env import SurvivalScheduler
    from aodplan.physics import DEFAULT_CONFIG

    # a refill moves an atom of unknown history: use a thermal cloud at 30 uK
    s = SurvivalScheduler(DEFAULT_CONFIG, t_max=t_max, n_grid=n_grid,
                          reference_temperature=30e-6)
    g = s.grid()
    for j in range(len(g)):                     # refine every point that could be used
        if s.curve("L", a, b)[j] >= 0.9:
            s._refine("L", a, b, None, j)
    S = s.curve("L", a, b)
    loss = np.where(S >= target, 0.0, 1.0 - S)
    j = int(np.argmin(g + price * loss))
    return a, b, float(g[j]), float(S[j]), bool(S[j] >= target)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--t-max", type=float, default=3e-3)
    p.add_argument("--n-grid", type=int, default=18)
    p.add_argument("--target", type=float, default=0.997)
    p.add_argument("--loss-price", type=float, default=50e-3, help="seconds per lost atom")
    p.add_argument("--out", default=str(Path(__file__).parents[1] / "src" / "aodplan" / "ops"
                                        / "transport_default.json"))
    a = p.parse_args()
    from aodplan.physics import DEFAULT_CONFIG
    from aodplan.physics.kernel import MODEL_VERSION

    jobs = [(x, y, a.t_max, a.n_grid, a.target, a.loss_price)
            for i, x in enumerate(GRID) for y in GRID[i:] if x or y]
    jobs.sort(key=lambda j: -(j[0] + j[1]))              # long moves first
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_one, jobs))
    table = {"model_version": MODEL_VERSION, "config": DEFAULT_CONFIG.key(), "grid": list(GRID),
             "t_max": a.t_max, "n_grid": a.n_grid, "target": a.target,
             "loss_price": a.loss_price,
             "entries": [{"a": x, "b": y, "duration": d, "survival": s, "plateau": f}
                         for x, y, d, s, f in rows]}
    Path(a.out).write_text(json.dumps(table, indent=1))
    print(f"{len(rows)} shifts in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()

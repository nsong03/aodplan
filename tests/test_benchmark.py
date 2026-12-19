"""Tasks and the benchmark runner."""

import numpy as np
import pytest

from aodplan import Planner
from aodplan.benchmark import STORAGE_ZONE, Benchmark, Task

pd = pytest.importorskip("pandas")


def test_tasks():
    assert STORAGE_ZONE.shape == (50, 200) and STORAGE_ZONE.target.n_required == 4000
    grid, target = STORAGE_ZONE.instance(0)
    assert np.array_equal(grid.occ, np.random.default_rng(0).random((50, 200)) < 0.55)
    sq = Task.square(20)
    assert sq.target.n_required == 144 and sq.target.bbox == (4, 4, 12, 12)


def test_run_inline_and_summarize():
    task = Task.storage_zone(rows=10, cols=24, block_rows=4)
    table = Benchmark(["rect_fly_hybrid", "assignment"], task, n_shots=2).run(progress=False)
    assert len(table) == 4 and (table["status"] == "ok").all()
    line = table[table["planner"] == "assignment"]
    assert (line["split_factor"] >= 1).all() and line["ideal_cost"].notna().all()
    s = Benchmark.summarize(table)
    assert list(s.columns[:4]) == ["planner", "kind", "shots", "success_rate"]
    assert s["win_rate"].sum() >= 1.0 - 1e-9


def test_run_in_worker_processes_with_timeout():
    task = Task.storage_zone(rows=10, cols=24, block_rows=4)
    bench = Benchmark(["net_fly", "li2025_ppm"], task, n_shots=2, n_workers=2, timeout_s=60)
    table = bench.run(progress=False)
    assert (table["status"] == "ok").all() and table["success"].all()


def test_errors_are_recorded():
    class Broken(Planner):
        name = "broken"

        def plan(self, grid, target):
            raise RuntimeError("nope")

    task = Task.storage_zone(rows=6, cols=10, block_rows=2)
    table = Benchmark([Broken()], task, n_shots=1).run(progress=False)
    assert table["status"].iloc[0].startswith("error: RuntimeError")

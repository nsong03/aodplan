"""Full-size regression: the blog-post benchmark, shot 0 (50x200 storage zone).

These numbers come from the original code with weights (10, 1, 10), except
net_fly's: since v2 it breaks ties by index (927 moves and cost 30,870 before), so
its plan is the same on every machine. They take about a minute in total, so they
are marked slow: ``pytest -m "not slow"`` skips them.
"""

import pytest

from aodplan import CostWeights, get_planner, simulate
from aodplan.benchmark import STORAGE_ZONE

GOLDEN = {   # planner: (moves, cost, time in microseconds)
    "net_fly": (906, 30063.0, 172226.9),
    "li2025_ppm": (1752, 53730.0, 277535.1),
    "assignment": (2019, 63631.0, 313299.9),
    "rect_fly_hybrid": (888, 93174.0, 391302.4),
    "rect_fly_fast": (1099, 122194.0, 495956.3),
    "compression": (6904, 187386.0, 964560.6),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(GOLDEN))
def test_shot0_matches_the_original_benchmark(name):
    grid, target = STORAGE_ZONE.instance(0)
    r = simulate(grid, target, get_planner(name).solve(grid, target),
                 weights=CostWeights(c_load=10, c_move=1, c_kill=10))
    moves, cost, t_us = GOLDEN[name]
    assert r.success
    assert r.n_moves == moves
    assert r.cost == pytest.approx(cost)
    assert r.time_s * 1e6 == pytest.approx(t_us, abs=0.1)

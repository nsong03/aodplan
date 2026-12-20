"""flow_fly: the potential, conveyors, the carry price, and the gain over net_fly."""

import numpy as np
import pytest

from aodplan import Grid, RectMove, Target, get_planner, simulate
from aodplan.benchmark import Task
from aodplan.planners.flow_fly import carry_price, fill_values, potential, score_move


def test_fill_values_and_potential():
    occ = np.zeros((4, 3), bool)
    occ[0, 1] = True                          # one atom outside the target
    block = np.zeros((4, 3), bool)
    block[2:] = True
    V = fill_values(occ, block, c_load=10, c_move=1)
    assert V[2, 1] == 10 + 2 + 2 and V[3, 0] == 10 + 4 + 2
    assert potential(occ, block) == pytest.approx(V[block].sum())


def test_a_deep_hole_is_filled_by_one_conveyor_move():
    """A column of atoms above a deep hole slides down one site: one cheap move."""
    occ = np.zeros((8, 5), bool)
    occ[:7, 2] = True                         # a full column ...
    occ[3:, :] = True
    occ[7, 2] = False                         # ... above a hole at the bottom
    grid, target = Grid(occ), Target.block((8, 5), 5, 5, anchor="bottom")
    moves = get_planner("flow_fly", c_carry=0).solve(grid, target)
    assert simulate(grid, target, moves).success
    assert len(moves) == 1 and (moves[0].dr, moves[0].dc) == (1, 0) and moves[0].N == 1
    assert get_planner("net_fly").solve(grid, target)[0].M == 1          # net_fly flies one atom


def test_score_move_counts_the_work_saved():
    occ = np.zeros((6, 3), bool)
    occ[0, :] = True
    block = np.zeros((6, 3), bool)
    block[3:] = True
    grid = Grid(occ)
    near = score_move(grid, RectMove(0, 0, 1, 1, 3, 0), block)[0]       # fill row 3
    far = score_move(grid, RectMove(0, 0, 1, 1, 5, 0), block)[0]        # fill row 5
    assert far > 0 and near > 0


def test_carry_price_falls_with_target_size():
    prices = [carry_price(n) for n in (16, 120, 480, 4000)]
    assert prices == sorted(prices, reverse=True)
    assert prices[0] > 3 and prices[-1] < 1e-6


def test_flow_fly_beats_net_fly_under_the_fast_model():
    """On average; on a small array a single shot can go either way."""
    task = Task.storage_zone(rows=16, cols=40, block_rows=6, load_p=0.55)
    a, b = [], []
    for seed in range(6):
        grid, target = task.instance(seed)
        a.append(simulate(grid, target, get_planner("net_fly").solve(grid, target)).cost)
        r = simulate(grid, target, get_planner("flow_fly", c_carry=0).solve(grid, target))
        assert r.success
        b.append(r.cost)
    assert np.mean(b) < 0.97 * np.mean(a)


def test_flow_fly_is_deterministic():
    grid, target = Task.square(20, side=12, load_p=0.6).instance(3)
    p = get_planner("flow_fly")
    assert p.solve(grid, target) == p.solve(grid, target)

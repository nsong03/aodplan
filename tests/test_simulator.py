"""The simulator: running and scoring plans."""

import pytest

from aodplan import Axis, CostWeights, Grid, LineMove, RectMove, Simulator, Target, simulate


@pytest.fixture
def small():
    grid = Grid.from_text("""
        ##.#
        ....
    """)
    target = Target.block(grid.shape, 1, 3, anchor=(1, 0))
    return grid, target


def test_successful_plan_is_scored(small):
    grid, target = small
    plan = [RectMove(0, 0, 1, 2, 1, 0), RectMove(0, 3, 1, 1, 1, -1)]
    r = simulate(grid, target, plan)
    assert r.success and r.n_moves == 2 and r.atoms_lost == 0
    # distances: (1 + 1) and (1 + 1 + 2 hops) -> 2 + 4
    assert r.total_distance == 6
    assert r.cost == pytest.approx(10 * 2 + 6)
    assert r.time_s > 0 and r.summary()["success"]


def test_unfinished_plan_pays_the_penalty(small):
    grid, target = small
    r = simulate(grid, target, [RectMove(0, 0, 1, 2, 1, 0)])
    assert not r.success and r.fill_fraction == pytest.approx(2 / 3)
    assert r.penalty == CostWeights().w_invalid
    assert "66.7%" in repr(r)


def test_losses_are_priced(small):
    grid, target = small
    r = simulate(grid, target, [RectMove(0, 0, 1, 1, 0, 1)])     # collision
    assert r.atoms_lost == 2 and r.collisions == 1
    assert r.kill_cost == 2 * CostWeights().c_kill


def test_simulate_never_changes_the_input(small):
    grid, target = small
    before = grid.occ.copy()
    simulate(grid, target, [RectMove(0, 0, 1, 2, 1, 0)])
    assert (grid.occ == before).all()


def test_line_moves_are_legalized_or_refused(small):
    grid, target = small
    plan = [LineMove(Axis.ROW, (0, 1, 3), src=0, offset=1), RectMove(1, 3, 1, 1, 0, -1)]
    r = simulate(grid, target, plan)
    assert r.success and r.n_moves == 3          # the gappy line move became two
    r2 = simulate(grid, target, plan, line_moves="expand")
    assert r2.n_moves == 2 and r2.success        # the gap at column 2 was empty
    with pytest.raises(TypeError):
        simulate(grid, target, plan, line_moves="error")


def test_simulator_steps(small):
    grid, target = small
    sim = Simulator(grid, target)
    rec = sim.step(RectMove(0, 0, 1, 2, 1, 0))
    assert rec.index == 0 and rec.outcome.placed == 2 and rec.n_filled_after == 2
    assert sim.grid.n_atoms == 3 and grid.occ[0, 0]      # original untouched
    with pytest.raises(TypeError):
        sim.step(LineMove(Axis.COL, (0,), 3, -1))
    assert sim.result().n_moves == 1


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        Simulator(Grid.empty(2, 2), Target.block((3, 3), 1, 1))

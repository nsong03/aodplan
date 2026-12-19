"""Plotting runs, and the optional atommovr export."""

import pytest

from aodplan import Grid, RectMove, Target, simulate

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")


def test_drawing_functions_run():
    from aodplan import viz

    grid = Grid.from_text("#..#\n....\n.##.")
    target = Target.block(grid.shape, 1, 4)
    viz.draw_grid(grid, target)
    viz.draw_move(grid, RectMove(0, 0, 1, 2, 0, 2), target)   # one placement, one eviction
    plan = [RectMove(2, 1, 1, 2, 0, 0 + 1)]
    viz.plot_progress(simulate(grid, target, plan), x="moves")
    anim = viz.animate_plan(grid, target, plan)
    assert "<script" in anim.to_jshtml()


def test_atommovr_export():
    pytest.importorskip("atommovr")
    from aodplan.interop.atommovr import to_atommovr_rounds

    rounds = to_atommovr_rounds([RectMove(0, 0, 2, 2, 1, 2)], (4, 5))
    assert len(rounds) == 3 and all(len(r) == 4 for r in rounds)

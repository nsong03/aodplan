"""Planners: the interface, the registry, and equivalence with the original code."""

import json
from pathlib import Path

import numpy as np
import pytest

from aodplan import (
    Axis,
    Grid,
    LineMove,
    Planner,
    RectMove,
    Target,
    available_planners,
    get_planner,
    planner_info,
    register_planner,
    simulate,
)
from aodplan.planners.net_fly import _Correlator

DATA = Path(__file__).parent / "data" / "legacy_plans.json"
CASES = json.loads(DATA.read_text())
BUILTIN = ["net_fly", "rect_fly_hybrid", "rect_fly_fast", "assignment", "compression",
           "psca", "parallel_sweep", "wang2023_tetris", "zhang2025_pcfa", "li2025_ppm"]


def _decode(m):
    if m[0] == "R":
        return RectMove(*m[1:])
    return LineMove(Axis(m[1]), tuple(m[2]), m[3], m[4])


def test_all_builtins_are_registered():
    assert set(BUILTIN) <= set(available_planners())
    assert all(planner_info()[n] for n in BUILTIN)
    with pytest.raises(KeyError):
        get_planner("no_such_planner")


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
@pytest.mark.parametrize("name", [n for n in BUILTIN if n != "net_fly"])
def test_same_moves_as_the_original_code(case, name):
    """Each ported planner emits exactly the moves the original package emitted.

    net_fly is the exception: since v2 it breaks ties between equally good candidates
    by index, so its plans no longer depend on the CPU (see the next test)."""
    expected = case["plans"][name]
    grid, target = Grid(np.array(case["occ"], bool)), Target(np.array(case["mask"], bool))
    planner = get_planner(name)
    if isinstance(expected, dict):                 # the original raised this error too
        with pytest.raises({"IndexError": IndexError, "ValueError": ValueError}[expected["error"]]):
            planner.plan(grid, target)
        return
    assert planner.plan(grid, target) == [_decode(m) for m in expected]


NET_FLY_V2 = {c["name"]: c["moves"] for c in
              json.loads((Path(__file__).parent / "data" / "net_fly_v2_plans.json").read_text())}


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_net_fly_is_deterministic(case):
    """net_fly's plans are pinned: ties are broken by index, the same on every machine."""
    grid, target = Grid(np.array(case["occ"], bool)), Target(np.array(case["mask"], bool))
    plan = get_planner("net_fly").plan(grid, target)
    assert [[m.r0, m.c0, m.M, m.N, m.dr, m.dc] for m in plan] == NET_FLY_V2[case["name"]]


# Every registered planner, including ones added later, except those that only
# handle other targets: square targets (PCFA, PCA) and 1D chains (Endres et al.).
SQUARE_ONLY = {"zhang2025_pcfa", "zhu2024_pca", "endres2016"}
# These run atommovr's own code, an optional dependency.
NEEDS_ATOMMOVR = {"vala2005_bc", "harle2026_genbalance"}


@pytest.mark.parametrize("name", [n for n in available_planners() if n not in SQUARE_ONLY])
def test_every_planner_fills_a_storage_zone(name):
    if name in NEEDS_ATOMMOVR:
        pytest.importorskip("atommovr")
    grid = Grid.random(14, 36, p=0.55, seed=11)
    target = Target.block(grid.shape, 6, 36, anchor="bottom")
    moves = get_planner(name).solve(grid, target)
    assert all(isinstance(m, RectMove) for m in moves)
    assert simulate(grid, target, moves).success


def test_planners_do_not_change_their_input():
    grid = Grid.random(10, 20, p=0.6, seed=2)
    target = Target.block(grid.shape, 4, 20)
    before = grid.occ.copy()
    for name in BUILTIN[:4]:
        get_planner(name).solve(grid, target)
    assert np.array_equal(grid.occ, before)


def test_custom_planner_subclass_and_decorator():
    class Empty(Planner):
        name = "empty_test"

        def plan(self, grid, target):
            return []

    assert Empty().solve(Grid.empty(2, 2), Target.block((2, 2), 1, 1)) == []

    @register_planner("one_step_test", kind="line")
    def one_step(grid, target, offset=1):
        return [LineMove(Axis.ROW, (0, 2), src=0, offset=offset)]

    p = get_planner("one_step_test", offset=1)
    assert p.kind == "line"
    assert p.solve(Grid.empty(2, 3), Target.block((2, 3), 1, 3)) == [
        RectMove(0, 0, 1, 1, 1, 0), RectMove(0, 2, 1, 1, 1, 0)]


def test_net_fly_planning_weights_are_parameters():
    grid = Grid.random(12, 30, p=0.55, seed=5)
    target = Target.block(grid.shape, 5, 30)
    a = get_planner("net_fly").plan(grid, target)
    b = get_planner("net_fly", c_kill=1e6).plan(grid, target)      # never lose atoms
    assert simulate(grid, target, b).atoms_lost <= simulate(grid, target, a).atoms_lost


def test_correlator_matches_brute_force():
    rng = np.random.default_rng(0)
    occ = (rng.random((9, 13)) < 0.5).astype(float)
    corr = _Correlator(occ)
    for kernel in ((rng.random((3, 4)) < 0.6).astype(float),       # dense: FFT path
                   np.eye(3)):                                      # sparse path
        M, N = kernel.shape
        brute = np.array([[np.sum(occ[a:a + M, b:b + N] * kernel)
                           for b in range(13 - N + 1)] for a in range(9 - M + 1)])
        assert np.allclose(corr(kernel), brute)


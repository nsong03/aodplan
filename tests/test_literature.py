"""The published planners of 2.5 and their scenarios."""

import numpy as np
import pytest

from aodplan import Grid, ParallelMove, RectMove, Target, get_planner, legalize, simulate
from aodplan.planners import _lit
from aodplan.scenarios import SCENARIOS

SINGLE = ["barredo2016", "ohl_de_mello2019", "schymik2020_compression", "schymik2020_lsap1",
          "schymik2020_lsap2", "sheng2021_asa", "sheng2021_hca", "elsabeh2023_aro"]
MULTI = ["ebadi2021", "cimring2023_redrec", "afiouni2025_bird", "zhu2024_pca",
         "savola2025_atlas", "sturm2026", "harle2026_parhungarian", "harle2026_parlbap"]


def _feasible(task, k=0):
    for shot in range(k, k + 50):
        g, t = task.instance(shot)
        if t.is_feasible(g):
            return g, t
    raise AssertionError("no feasible shot")


# -- ParallelMove ---------------------------------------------------------------

def test_parallel_move_splits_into_rigid_runs():
    pm = ParallelMove((((0, 1), (0, 0)), ((0, 2), (0, 1)), ((0, 3), (0, 2)), ((2, 3), (4, 3))))
    blocks = legalize([pm])
    assert RectMove(0, 1, 1, 3, 0, -1) in blocks
    assert RectMove(2, 3, 1, 1, 2, 0) in blocks
    assert pm.span == 2


def test_parallel_move_orders_blocks_so_nothing_lands_on_a_waiting_atom():
    # two blocks with different shifts: the second lands where the first starts
    g = Grid.from_text("##.\n...")
    t = Target.block(g.shape, 1, 2, anchor=(1, 0))
    pm = ParallelMove((((0, 1), (1, 1)), ((0, 0), (1, 0))))
    r = simulate(g, t, [pm])
    assert r.success and r.atoms_lost == 0
    pm2 = ParallelMove((((0, 0), (0, 1)), ((0, 1), (0, 2))))   # same shift: one block
    assert legalize([pm2]) == [RectMove(0, 0, 1, 2, 0, 1)]


def test_parallel_move_drops_still_atoms_and_counts_as_one_ideal_move():
    pm = ParallelMove((((0, 0), (0, 0)), ((0, 1), (0, 2))))
    assert len(pm) == 1


# -- helpers --------------------------------------------------------------------

def test_exact_1d_is_order_preserving_and_optimal():
    rng = np.random.default_rng(0)
    from itertools import combinations
    for _ in range(30):
        n, m = rng.integers(3, 8), rng.integers(1, 4)
        S = sorted(rng.choice(20, n, replace=False).tolist())
        T = sorted(rng.choice(20, m, replace=False).tolist())
        if n < m:
            continue
        got = _lit.exact_1d(S, T)
        cost = sum(abs(a - b) for a, b in got)
        best = min(sum(abs(a - b) for a, b in zip(c, T, strict=True)) for c in combinations(S, m))
        assert cost == best
        assert [b for _, b in got] == T


def test_domino_splits_a_blocked_path():
    occ = np.zeros((1, 5), bool)
    occ[0, [0, 2]] = True
    legs = _lit.domino(occ, _lit.l_path((0, 0), (0, 4)))
    assert legs == [((0, 2), (0, 4)), ((0, 0), (0, 2))]


# -- planners -------------------------------------------------------------------

@pytest.mark.parametrize("name", SINGLE)
def test_single_tweezer_planners_fill_their_scenario(name):
    sc = next(s for s in SCENARIOS.values() if name in s.planners)
    g, t = _feasible(sc.small or sc.task)
    moves = get_planner(name).solve(g, t)
    assert all(m.M == 1 and m.N == 1 for m in moves)
    r = simulate(g, t, moves)
    assert r.success and r.atoms_lost == 0


@pytest.mark.parametrize("name", MULTI)
def test_multi_tweezer_planners_fill_their_scenario(name):
    sc = next(s for s in SCENARIOS.values() if name in s.planners)
    g, t = _feasible(sc.small or sc.task)
    p = get_planner(name)
    raw = p.plan(g, t)
    r = simulate(g, t, raw)
    assert r.success and r.atoms_lost == 0
    assert r.n_moves >= len(raw)                 # legalizing never merges operations


def test_endres_stacks_in_one_sweep():
    g = Grid.from_text(".#.##..#")
    t = Target.block(g.shape, 1, 3, anchor="topleft")
    raw = get_planner("endres2016").plan(g, t)
    assert len(raw) == 1 and isinstance(raw[0], ParallelMove)
    r = simulate(g, t, raw)
    assert r.success and r.final.to_text().strip() == "####...."


def test_schymik_compression_moves_each_atom_at_most_once():
    g, t = _feasible(SCENARIOS["schymik2020_14x14"].task)
    moves = get_planner("schymik2020_compression").solve(g, t)
    assert len(moves) <= t.n_required
    arrived = set()
    for m in moves:                              # no atom is picked up after it moved
        assert (m.r0, m.c0) not in arrived
        arrived.add((m.r0 + m.dr, m.c0 + m.dc))


def test_redrec_and_bird_need_few_operations_on_their_scenario():
    g, t = _feasible(SCENARIOS["elsabeh2023_16x32"].task)
    for name in ("cimring2023_redrec", "afiouni2025_bird"):
        raw = get_planner(name).plan(g, t)
        # about one operation per column plus a few redistributions
        assert len(raw) < 4 * g.shape[1]


def test_scenarios_name_registered_planners():
    from aodplan import available_planners
    have = set(available_planners())
    for s in SCENARIOS.values():
        assert set(s.planners) <= have, s.name
        if s.small is not None:
            assert s.small.target.n_required < s.task.target.n_required


def test_published_planners_each_have_a_scenario():
    from aodplan import available_planners
    from aodplan.planners import PUBLISHED
    assert len(PUBLISHED) == 19 and set(PUBLISHED) <= set(available_planners())
    designed = {p for sc in SCENARIOS.values() for p in sc.planners}
    assert set(PUBLISHED) <= designed


def test_atommovr_adapter_drops_empty_tweezers():
    from aodplan.planners.atommovr_adapter import rounds_to_parallel

    class M:
        def __init__(self, a, b, c, d):
            self.from_row, self.from_col, self.to_row, self.to_col = a, b, c, d

    occ = np.zeros((2, 3), bool)
    occ[0, 0] = True
    rounds = [[M(0, 0, 0, 1), M(1, 0, 1, 1)], [M(0, 1, 0, 2)]]   # second tweezer empty
    out = rounds_to_parallel(rounds, occ)
    assert out == [ParallelMove((((0, 0), (0, 2)),))]          # one pick-up, merged


def test_atommovr_planners_when_installed():
    pytest.importorskip("atommovr")
    g, t = _feasible(SCENARIOS["harle2026_12x12"].task)
    for name in ("vala2005_bc", "harle2026_genbalance"):
        r = simulate(g, t, get_planner(name).plan(g, t))
        assert r.success and r.atoms_lost == 0

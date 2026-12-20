import numpy as np
import pytest

import aodplan as ap
from aodplan.core.moves import RectMove
from aodplan.env import (
    ArrayState,
    Environment,
    PhysicsBenchmark,
    ScheduledMove,
    SurvivalScheduler,
    TimeLawScheduler,
    execute_move,
)
from aodplan.physics import DEFAULT_CONFIG, KernelCache, Losses

LOSSLESS = DEFAULT_CONFIG.replace(losses=Losses(transfer_survival=1.0, image_survival=1.0,
                                                vacuum_lifetime=1e9, transfer_heating=0.0,
                                                image_heating=0.0))


@pytest.fixture(scope="module")
def kernels():
    return KernelCache(LOSSLESS, n_atoms=24)


def _state(text):
    g = ap.Grid.from_text(text)
    return ArrayState.load(g, 15e-6)


def test_time_law_scheduler_matches_the_fast_model():
    sm = TimeLawScheduler().schedule(RectMove(0, 0, 1, 1, 0, 10))
    assert sm.kind == "L" and sm.duration == pytest.approx(110e-6, abs=5e-6)


def test_slow_move_delivers_the_atom(kernels):
    st = _state("""
        #.....
        ......
        """)
    log = execute_move(st, ScheduledMove(RectMove(0, 0, 1, 1, 1, 4), "L", 1e-3), kernels,
                       LOSSLESS, np.random.default_rng(0))
    assert st.occ[1, 4] and not st.occ[0, 0] and log.delivered == 1 and sum(log.lost.values()) == 0


def test_landing_on_an_atom_loses_both(kernels):
    st = _state("""
        #...#
        """)
    log = execute_move(st, ScheduledMove(RectMove(0, 0, 1, 1, 0, 4), "L", 1e-3), kernels,
                       LOSSLESS, np.random.default_rng(0))
    assert st.n_atoms == 0 and log.lost["collision"] == 2


def test_too_fast_move_loses_the_atom(kernels):
    st = _state("""
        #.........
        """)
    log = execute_move(st, ScheduledMove(RectMove(0, 0, 1, 1, 0, 9), "L", 20e-6), kernels,
                       LOSSLESS, np.random.default_rng(0))
    assert st.n_atoms == 0 and log.lost["transport"] == 1


def test_scheduler_picks_the_cheapest_duration():
    s = SurvivalScheduler(LOSSLESS, probe_atoms=16, n_grid=6)
    g = s.grid()
    curve = np.array([0.0, 0.5, 0.98, 1.0, 1.0, 1.0])
    s._curves[("L", 0, 3, round(s._ref() * 1e6, 3))] = np.array([curve, [10**6] * 6], float)
    expected = g + 1 * s.loss_cost * (1 - curve)
    assert s.fastest("L", 0, 3) == pytest.approx(g[int(np.argmin(expected))])
    t = SurvivalScheduler(LOSSLESS, probe_atoms=16, n_grid=6, rule="target", target=0.99)
    t._curves = s._curves
    assert t.fastest("L", 0, 3) == pytest.approx(g[3])     # first of two passing points


def test_longer_moves_take_longer():
    s = SurvivalScheduler(LOSSLESS, probe_atoms=24, n_grid=10)
    assert s.fastest("L", 0, 2) <= s.fastest("L", 0, 10)


def test_rotated_lattice_moves_atoms_one_at_a_time():
    from aodplan.env import realizable_moves
    from aodplan.physics import Lattice

    rot = LOSSLESS.replace(lattice=Lattice(angle=45.0))
    occ = np.zeros((4, 6), bool)
    occ[1, 1:4] = True
    mv = RectMove(1, 1, 1, 3, 0, 2)
    assert realizable_moves(mv, occ, LOSSLESS) == [mv]
    singles = realizable_moves(mv, occ, rot)
    assert [(m.r0, m.c0, m.M, m.N) for m in singles] == [(1, 3, 1, 1), (1, 2, 1, 1), (1, 1, 1, 1)]


def test_episode_fills_a_small_target(kernels):
    env = Environment(LOSSLESS, SurvivalScheduler(LOSSLESS, probe_atoms=24, kernels=kernels),
                      kernels=kernels)
    g = ap.Grid.random(8, 10, p=0.7, seed=3)
    t = ap.Target.block(g.shape, rows=3, cols=4, anchor="center")
    r = env.run(g, t, ap.get_planner("li2025_ppm"), seed=0)
    assert r.success and r.rounds >= 1 and r.time > 0
    assert r.summary()["fill"] == 1.0 and r.cost() == pytest.approx(r.time * 1e3)


def test_physics_benchmark_runs():
    pytest.importorskip("pandas")
    from aodplan.benchmark import Task

    b = PhysicsBenchmark(["li2025_ppm", "rect_fly_hybrid"], Task.square(8, side=4, load_p=0.7),
                         n_shots=2, config=LOSSLESS, scheduler_kwargs={"probe_atoms": 16})
    table = b.run()
    summary = PhysicsBenchmark.summarize(table)
    assert len(table) == 4 and set(summary["planner"]) == {"li2025_ppm", "rect_fly_hybrid"}
    assert summary["win_rate"].sum() == pytest.approx(1.0)


def test_physics_runs_can_be_split_by_shot():
    """A shot's result depends only on its number: runs can be split and merged."""
    pytest.importorskip("pandas")
    from aodplan.benchmark import Task

    task = Task.square(8, side=4, load_p=0.7)
    kw = dict(config=DEFAULT_CONFIG, scheduler_kwargs={"probe_atoms": 16, "refine_atoms": 16})
    whole = PhysicsBenchmark(["net_fly"], task, n_shots=3, **kw).run()
    part = PhysicsBenchmark(["net_fly"], task, n_shots=1, first_shot=2, **kw).run()
    assert part["shot"].tolist() == [2]
    assert part["cost"].iloc[0] == pytest.approx(whole.loc[whole["shot"] == 2, "cost"].iloc[0])


def test_images_draw_from_their_own_stream():
    """With no planning to do, the first image loses the same atoms whatever the planner."""
    g = ap.Grid.random(10, 10, p=0.6, seed=4)
    t = ap.Target.block(g.shape, 3, 3, anchor="center")
    env = Environment(DEFAULT_CONFIG, rounds=0)
    a = env.run(g, t, ap.get_planner("net_fly"), seed=7)
    b = env.run(g, t, ap.get_planner("li2025_ppm"), seed=7)
    assert np.array_equal(a.final.occ, b.final.occ)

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
    cooling_cycle,
    execute_move,
    needs_cooling,
)
from aodplan.physics import DEFAULT_CONFIG, Cooling, KernelCache, Losses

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


def test_curves_are_cached_on_disk(tmp_path):
    """Written one curve per line, read back, and the better-sampled entry counts."""
    kw = dict(probe_atoms=8, refine_atoms=16, n_grid=6, cache_file=str(tmp_path / "c.jsonl"))
    a = SurvivalScheduler(LOSSLESS, **kw)
    t = a.choose("L", np.int64(0), np.int64(3), np.array([10e-6, 70e-6]))
    b = SurvivalScheduler(LOSSLESS, **kw)
    assert b._curves.keys() == a._curves.keys() and len(b._curves) == 3
    assert all(np.array_equal(b._curves[k], a._curves[k]) for k in a._curves)
    assert b.choose("L", 0, 3, np.array([10e-6, 70e-6])) == t


def test_hot_atoms_get_slower_moves():
    s = SurvivalScheduler(LOSSLESS, probe_atoms=48, refine_atoms=48, n_grid=10)
    cold, hot = s.fastest("L", 0, 5, 20e-6), s.fastest("L", 0, 5, 110e-6)
    assert cold < hot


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


def test_a_cooling_cycle_costs_time_and_cools():
    """Excess energy decays as exp(-t / 1.1 ms); atoms keep their energy otherwise."""
    cfg = LOSSLESS.replace(cooling=Cooling(duration=2.2e-3))
    st = ArrayState.load(ap.Grid(np.ones((20, 20), bool)), 115e-6)
    cooling_cycle(st, cfg, np.random.default_rng(0))
    assert st.expected[0, 0] == pytest.approx(15e-6 + 100e-6 * np.exp(-2))
    assert np.nanmean(st.temp) == pytest.approx(st.expected[0, 0], rel=0.05)


def test_cooling_runs_when_a_lifted_atom_is_expected_to_be_hot():
    cfg = LOSSLESS.replace(cooling=Cooling(threshold=60e-6))
    st = _state("#.#...")
    st.expected[0, 2] = 70e-6
    assert needs_cooling(st, RectMove(0, 0, 1, 3, 0, 3), cfg)
    assert not needs_cooling(st, RectMove(0, 0, 1, 2, 0, 3), cfg)      # the hot one stays
    never = LOSSLESS.replace(cooling=Cooling(threshold=None))
    assert not needs_cooling(st, RectMove(0, 0, 1, 3, 0, 3), never)


def test_cooling_time_is_charged(kernels):
    """A threshold below the loading temperature cools before every move."""
    g = ap.Grid.random(8, 10, p=0.7, seed=3)
    t = ap.Target.block(g.shape, rows=3, cols=4, anchor="center")
    for threshold in (1e-6, None):
        cfg = LOSSLESS.replace(cooling=Cooling(threshold=threshold))
        r = Environment(cfg, SurvivalScheduler(cfg, probe_atoms=24), kernels=kernels).run(
            g, t, ap.get_planner("li2025_ppm"), seed=0)
        assert r.coolings == (r.n_moves if threshold else 0)
        assert r.time == pytest.approx(r.motion_time + r.image_time
                                       + r.coolings * cfg.cooling.duration)


def test_the_controller_predicts_the_mean_temperature():
    """`expected` follows the simulated mean energy through repeated moves."""
    cfg, rng = LOSSLESS, np.random.default_rng(0)
    kc = KernelCache(cfg, n_atoms=192)
    st = ArrayState.load(ap.Grid(np.pad(np.ones((30, 1), bool), ((0, 0), (0, 9)))), 15e-6, rng)
    for step in (4, -4, 4, -4):
        c = int(np.nonzero(st.occ.any(0))[0][0])
        execute_move(st, ScheduledMove(RectMove(0, c, 30, 1, 0, step), "L", 180e-6), kc, cfg, rng)
    assert np.nanmean(st.expected) > 18e-6
    assert np.nanmean(st.temp) == pytest.approx(np.nanmean(st.expected), rel=0.35)


def test_scheduler_interpolates_between_temperatures():
    s = SurvivalScheduler(LOSSLESS, probe_atoms=48, refine_atoms=48, n_grid=8)
    ref = s._ref()
    assert s._weights(ref) == pytest.approx({ref: 1.0})
    w = s._weights(np.array([1.1 * ref, 3.5 * ref, 50 * ref]))
    assert sum(w.values()) == pytest.approx(3.0)
    assert w[1.25 * ref] == pytest.approx(0.4) and w[6.0 * ref] == pytest.approx(1.0)
    cost = [s.choose("L", 0, 5, t * ref)[1] for t in (1.0, 1.5, 3.0)]
    assert cost[0] <= cost[1] <= cost[2]

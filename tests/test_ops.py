"""The operational model: layout, sparse moves, transport, referee and planners."""

import numpy as np
import pytest

from aodplan import ops
from aodplan.ops import (
    ANCILLA,
    DATA,
    LANE,
    LOADING,
    RESERVOIR,
    GridMove,
    Machine,
    MachineLayout,
    apply_grid_move,
)


@pytest.fixture(scope="module")
def machine():
    return Machine()


def test_layout_counts():
    L = MachineLayout.standard(d=11, n_patches=12)
    assert L.shape == (100, 100) and len(L.patches) == 12
    c = L.counts()
    assert c["data"] == 12 * 121 and c["ancilla"] == 12 * 120
    assert c["loading"] == 1000 and c["reservoir"] == 1800
    for p in L.patches:                         # a rotated patch: d^2 data, d^2 - 1 ancillas
        win = L.slot[p.r0:p.r0 + p.size, p.c0:p.c0 + p.size]
        assert (win == DATA).sum() == p.d ** 2 and (win == ANCILLA).sum() == p.d ** 2 - 1
    assert len(L.bands) == 4 and L.bands[0][0] == 0 and L.bands[-1][1] == 100


def test_interleave_sites_are_empty():
    L = MachineLayout.standard(d=5, rows=60, cols=60, loading_rows=4, reservoir_rows=6, bands=1)
    for a, b in L.neighbor_pairs():
        dr, dc = L.interleave_shift(a, b)
        assert (dr == 0) != (dc == 0)           # neighbors: a one-leg move
        pa = L.patches[a]
        for r in pa.data_rows:
            for c in pa.data_cols:
                assert L.slot[r + dr, c + dc] == 0
                assert L.patch[r + dr, c + dc] == b


def test_grid_move_rules():
    occ = np.zeros((6, 6), bool)
    occ[0, 0] = occ[0, 2] = True                # two carried atoms
    occ[2, 2] = True                            # a resident under a loaded tweezer
    occ[2, 1] = True                            # a resident under an empty tweezer
    res = apply_grid_move(occ, GridMove((0,), (0, 1, 2), 2, 0))
    assert res.lost_collision == [(2, 2)]       # both atoms there are lost
    assert occ[2, 0] and occ[2, 1] and not occ[2, 2]
    assert not occ[0].any()
    res = apply_grid_move(occ, GridMove((2,), (0,), 0, -1))
    assert res.lost_offgrid == 1 and not occ[2, 0]


def test_transport_table():
    T = ops.default_table()
    assert T.duration(0, 1) < T.duration(0, 24) < 3e-3
    assert np.isclose(T.duration(3, 5), T.duration(-5, 3))      # symmetric
    assert T.excess_loss(0, 6) == 0.0                            # on the plateau
    assert T.excess_loss(96, 96) > 0.0                           # never reaches it
    assert T.matrix(100, 100).shape == (100, 100)


def test_transversal_gate_returns_atoms(machine):
    occ = machine.layout.live.copy()
    before = occ.copy()
    m = Machine(params=ops.PROJECTED.replace(transfer_survival=1.0, transport_survival=1.0))
    for a, b in machine.layout.neighbor_pairs()[:4]:
        t, erased, lost = m._transversal(occ, a, b, np.random.default_rng(0))
        assert lost == 0 and erased.sum() == 0 and t > 0
    assert (occ == before).all()


def test_circuit_size_and_distance():
    r = ops.circuit_size(4)
    assert r["logical_qubits"] == 11 and r["measurement_depth"] == 144 * 64 * 2
    w = ops.GateWorkload(4)
    assert w.n_patches == 12 and w.rounds(11) == 18432 * 11
    code = ops.CodeModel()
    assert code.distance_for(1.08e-3, lambda d: 12 * w.rounds(d)) == 11
    today = code.distance_for(5e-3, lambda d: 12 * w.rounds(d))
    assert today is None or today > 25
    assert code.logical_error(1e-3, 1, 0) > code.logical_error(1e-3)


def test_common_random_numbers(machine):
    a = machine.run("idle", rounds=3, seed=5)
    b = machine.run("refill_nearest", rounds=3, seed=5)
    assert a.rounds["lost"][0] == b.rounds["lost"][0]
    assert a.rounds["holes_data"][0] == b.rounds["holes_data"][0]


@pytest.mark.parametrize("name", ["refill_nearest", "refill_lines", "staged"])
def test_planners_are_valid(machine, name):
    r = machine.run(name, rounds=60, seed=2)
    s = r.summary()
    assert s["invalid_moves"] == 0 and s["live_destroyed"] == 0
    assert s["unfilled_data"] + s["unfilled_ancilla"] < 8
    assert s["moves_per_round"] > 1


def test_staged_keeps_lanes_stocked():
    m = Machine()
    lines = m.run("refill_lines", rounds=300, seed=3)
    staged = m.run("staged", rounds=300, seed=3)
    assert staged.rounds["spares_near"][-1] > 4 * lines.rounds["spares_near"][-1]
    err_staged = np.mean(staged.rounds["logical_error"][150:])
    err_lines = np.mean(lines.rounds["logical_error"][150:])
    assert err_staged < err_lines


def test_planner_specs(tmp_path):
    f = tmp_path / "my_ops.py"
    f.write_text("from aodplan.ops import GridMove\n"
                 "def first_hole(view, reach=30):\n"
                 "    return []\n")
    p = ops.get_op_planner(f"{f}:first_hole(reach=5)")
    assert p.plan is not None and p.params == {"reach": 5}
    assert ops.get_op_planner("refill_lines(max_tones=4)").max_tones == 4
    with pytest.raises(KeyError):
        ops.get_op_planner("no_such_planner")


def test_benchmark_table_and_compare():
    from dataclasses import replace

    from aodplan.benchmark import compare
    task = replace(ops.OPERATIONAL_TASKS["refill_1000us"], rounds=40, warmup=10)
    t = ops.OperationalBenchmark(["refill_nearest", "staged"], task, n_shots=2).run()
    assert len(t) == 4 and {"cost", "failures", "shot", "planner", "task"} <= set(t.columns)
    c = compare(t, baseline="refill_nearest", metric="failures")
    assert set(c["planner"]) == {"refill_nearest", "staged"}


def test_slots_of_spares(machine):
    L = machine.layout
    assert (L.slot[:10] == LOADING).all() and (L.slot[10:28] == RESERVOIR).all()
    assert (L.slot[28:, 23] == LANE).all()


def test_parking_in_a_patch_is_refused(machine):
    class Park(ops.OperationalPlanner):
        name = "park"

        def plan(self, view):                   # (29, 22): an empty gate site of patch 0
            return [GridMove.single(29, 23, 0, -1)] if view.round == 0 else []

    assert machine.layout.patch[29, 22] == 0 and machine.layout.slot[29, 22] == 0
    r = machine.run(Park(), rounds=2, seed=0)
    assert r.summary()["invalid_moves"] == 1


def test_column_shift_is_collision_free():
    from aodplan.ops.relay import RelayPlanner

    T = ops.default_table().matrix(40, 1)
    col = np.array([True] * 12 + [False] * 5 + [True] * 3 + [False] * 4 + [True] * 16)
    w = np.zeros(40)
    w[12:24] = 1.0
    gain, rows, k = RelayPlanner._column_shift(col, w, 10, T, 15e-6, 1e-3)
    occ = col.copy()[:, None]
    res = apply_grid_move(occ, GridMove(rows, (0,), k, 0))
    assert res.lost_collision == [] and res.lost_offgrid == 0
    assert occ[:, 0].sum() == col.sum()
    assert (occ[12:24, 0] & (w[12:24] > 0)).sum() > (col[12:24] & (w[12:24] > 0)).sum()


def test_spare_values_point_at_lanes(machine):
    from aodplan.ops.engine import OpView

    L = machine.layout
    view = OpView(L.live | L.spare_slots, np.zeros((0, 2), int), L, machine.params,
                  machine.table, machine.durations, 1e-3, 1e-3, [], 0)
    w = ops.spare_values(view)
    assert (w[L.slot == LANE] > 0).mean() > 0.5
    assert w[L.live].sum() == 0


def test_relay_is_valid_and_keeps_up_where_staged_falls_behind():
    m = Machine(params=ops.PROJECTED.replace(refill_window=0.55e-3))
    relay = m.run("relay", rounds=400, seed=2, warmup=100).summary()
    staged = m.run("staged", rounds=400, seed=2, warmup=100).summary()
    assert relay["invalid_moves"] == 0 and relay["live_destroyed"] == 0
    open_relay = relay["unfilled_data"] + relay["unfilled_ancilla"]
    open_staged = staged["unfilled_data"] + staged["unfilled_ancilla"]
    assert open_relay < 0.5 * open_staged

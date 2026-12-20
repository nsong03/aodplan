"""Adding a planner: specs, check_planner, paired comparison, distillation plumbing."""

import textwrap

import numpy as np
import pandas as pd
import pytest

import aodplan as ap
from aodplan.benchmark import Benchmark, Task, compare
from aodplan.planners.base import parse_spec


def test_parse_spec():
    assert parse_spec("net_fly") == ("net_fly", {})
    assert parse_spec("net_fly(c_kill=10, top_k=8)") == ("net_fly", {"c_kill": 10, "top_k": 8})
    assert parse_spec('x.py:f(path="a/b.npz")') == ("x.py:f", {"path": "a/b.npz"})
    with pytest.raises(ValueError):
        parse_spec("net_fly(10)")
    with pytest.raises(ValueError):
        parse_spec("net_fly(c=open('x'))")


def test_specs_name_their_variants():
    p = ap.get_planner("flow_fly(c_carry=0)")
    assert p.name == "flow_fly(c_carry=0)" and p.params == {"c_carry": 0}
    assert ap.get_planner("net_fly").name == "net_fly"
    q = ap.get_planner("aodplan.planners.net_fly:net_fly(c_kill=10)")
    assert q.params == {"c_kill": 10}


PLANNER_FILE = textwrap.dedent('''
    """A user's planner in a file of its own."""
    import numpy as np
    from aodplan import RectMove, apply_move

    def nearest_first(grid, target):
        """Fill holes in order, each from the nearest atom outside the target."""
        work, moves, mask = grid.copy(), [], target.mask
        while (mask & ~work.occ).any():
            hr, hc = np.argwhere(mask & ~work.occ)[0]
            donors = np.argwhere(work.occ & ~mask)
            r, c = donors[np.abs(donors - [hr, hc]).sum(1).argmin()]
            mv = RectMove(int(r), int(c), 1, 1, int(hr - r), int(hc - c))
            apply_move(work, mv)
            moves.append(mv)
        return moves
''')


def test_a_planner_in_a_file_runs_everywhere(tmp_path):
    path = tmp_path / "my_planners.py"
    path.write_text(PLANNER_FILE)
    spec = f"{path}:nearest_first"
    report = ap.check_planner(spec, n=4, verbose=False)
    assert report["checks"] == "passed"
    task = Task.storage_zone(rows=8, cols=12, block_rows=3)
    table = Benchmark(["net_fly", spec], task, n_shots=2, n_workers=1).run(progress=False)
    assert (table["status"] == "ok").all() and set(table["planner"]) == {"net_fly", spec}
    cmp = compare(table)
    assert list(cmp["planner"]) == ["net_fly", spec] and cmp["diff"].iloc[1] > 0


def test_check_planner_catches_mistakes():
    def mutates(grid, target):
        grid.occ[:] = False
        return []

    with pytest.raises(AssertionError, match="changed its input"):
        ap.check_planner(mutates, n=2, baseline=None, verbose=False)

    def gives_up(grid, target):
        return []

    with pytest.raises(AssertionError, match="not filled"):
        ap.check_planner(gives_up, n=2, baseline=None, verbose=False)


def test_compare_is_paired():
    df = pd.DataFrame({"planner": ["a", "b"] * 4, "shot": np.repeat(range(4), 2),
                       "cost": [10, 9, 20, 19, 30, 29, 40, 41]})
    c = compare(df, baseline="a").set_index("planner")
    assert c.loc["b", "diff"] == pytest.approx(-0.5)
    assert c.loc["b", "better"] == pytest.approx(0.75)
    assert c.loc["a", "diff"] == 0


def test_policy_weights_carry_their_metadata(tmp_path):
    from aodplan.cnn import CNN
    from aodplan.cnn.policy import CNNPolicyPlanner, pretrained_policy

    net = pretrained_policy()
    net.meta = {"teacher": "flow_fly", "score": "potential"}
    net.save(tmp_path / "p.npz")
    assert CNN.load(tmp_path / "p.npz").meta == net.meta
    p = ap.get_planner(f'cnn_policy(policy="{tmp_path / "p.npz"}")')
    assert p.score == "potential"
    grid, target = Task.storage_zone(rows=10, cols=14, block_rows=4).instance(0)
    assert ap.simulate(grid, target, p.solve(grid, target)).success
    assert CNNPolicyPlanner().score == "ratio"

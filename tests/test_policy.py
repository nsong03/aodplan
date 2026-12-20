import numpy as np
import pytest

import aodplan as ap
from aodplan.cnn import random_task
from aodplan.cnn.policy import CNNPolicyPlanner, make_policy_dataset, planner_traces


def test_traces_replay_the_plan():
    grid = ap.Grid.random(10, 12, p=0.6, seed=1)
    target = ap.Target.square(grid.shape, 5)
    traces = planner_traces(grid, target, "net_fly")
    work = grid.copy()
    for occ, mv in traces:
        assert np.array_equal(occ, work.occ)
        ap.apply_move(work, mv)
    assert target.is_filled(work)


def test_dataset_examples():
    data = make_policy_dataset(3, teacher="rect_fly_hybrid", seed=0, size=(8, 10))
    assert data and all(e.x.shape[0] == 2 for e in data)
    for e in data:
        r, c = e.anchor
        M, N = int(e.params[0]), int(e.params[1])
        assert e.x[0, r:r + M, c:c + N].any()       # the source window holds atoms


@pytest.mark.parametrize("seed", range(3))
def test_pretrained_policy_fills_the_target(seed):
    grid, target = random_task(np.random.default_rng(seed), size=(10, 14))
    planner = ap.get_planner("cnn_policy")
    result = ap.simulate(grid, target, planner.solve(grid, target))
    assert result.success
    assert planner.passes == result.n_moves


def test_int8_policy_runs():
    grid, target = random_task(np.random.default_rng(7), size=(10, 12))
    assert ap.simulate(grid, target, CNNPolicyPlanner(int8=True).solve(grid, target)).success


def test_policy_training_step():
    pytest.importorskip("torch")
    from aodplan.cnn.net import build_model
    from aodplan.cnn.policy import train_policy

    data = make_policy_dataset(4, teacher="net_fly", seed=1, size=(8, 10))
    model = build_model(channels=4, dilations=(1, 2), out_channels=5)
    losses = train_policy(model, data, epochs=2, batch_size=8, verbose=False)
    assert len(losses) == 2 and np.isfinite(losses).all()


def test_lossless_policy_loses_nothing():
    from aodplan.benchmark import Task

    planner = CNNPolicyPlanner()
    for shot in range(3):
        grid, target = Task.storage_zone(rows=10, cols=16, block_rows=4).instance(shot)
        result = ap.simulate(grid, target, planner.solve(grid, target))
        assert result.success and result.atoms_lost == 0

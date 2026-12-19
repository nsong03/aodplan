import numpy as np
import pytest

import aodplan as ap
from aodplan.cnn import CNN, CNNPlanner, conv2d, decode, encode, straight_matching
from aodplan.cnn.data import labels_from_pairs, make_example, random_task
from aodplan.planners.assignment import optimal_assignment


def _random_weights(channels=4, dilations=(1, 2), seed=0):
    rng = np.random.default_rng(seed)
    w = {"dilations": np.array(dilations, np.int32),
         "stem_w": rng.normal(0, 0.5, (channels, 2, 3, 3)).astype(np.float32),
         "stem_b": rng.normal(0, 0.1, channels).astype(np.float32),
         "head_w": rng.normal(0, 0.5, (3, channels, 1, 1)).astype(np.float32),
         "head_b": np.zeros(3, np.float32)}
    for i in range(len(dilations)):
        for j in range(2):
            w[f"block{i}_{j}_w"] = rng.normal(0, 0.2, (channels, channels, 3, 3)).astype(np.float32)
            w[f"block{i}_{j}_b"] = rng.normal(0, 0.05, channels).astype(np.float32)
    return w


def _small_task(seed=0):
    grid = ap.Grid.random(12, 14, p=0.6, seed=seed)
    return grid, ap.Target.square(grid.shape, 6)


def test_encode():
    grid, target = _small_task()
    x = encode(grid, target)
    assert x.shape == (2, 12, 14) and x.dtype == np.float32
    assert np.array_equal(x[0] > 0, grid.occ) and np.array_equal(x[1] > 0, target.mask)


@pytest.mark.parametrize("seed", range(5))
def test_straight_matching_is_minimal_and_straightest(seed):
    grid, target = random_task(np.random.default_rng(seed), size=(10, 16))
    ours = straight_matching(grid, target)
    ref, _ = optimal_assignment(grid, target)

    def dist(pairs):
        return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in pairs)

    def sq(pairs):
        return sum((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 for a, b in pairs)

    assert dist(ours) == dist(ref)       # still minimum total distance
    assert sq(ours) >= sq(ref)           # and at least as straight
    holes = {tuple(s) for s in np.argwhere(target.mask & ~grid.occ)}
    assert {b for _, b in ours} == holes  # every empty site exactly once


def test_labels_from_pairs():
    grid, target = _small_task()
    pairs = straight_matching(grid, target)
    disp, used, donor = labels_from_pairs(grid, target, pairs)
    (r, c), (sr, sc) = pairs[0]
    assert (disp[0, r, c], disp[1, r, c], used[r, c]) == (sr - r, sc - c, 1.0)
    assert used.sum() == len(pairs) and np.all(donor[used > 0] == 1)


def test_conv2d_matches_direct_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 7, 9)).astype(np.float32)
    w = rng.normal(size=(2, 3, 3, 3)).astype(np.float32)
    d = 2
    out = conv2d(x, w, d)
    xp = np.pad(x, ((0, 0), (d, d), (d, d)))
    i, j = 3, 4
    direct = sum(w[:, :, a, b] @ xp[:, i + a * d, j + b * d] for a in range(3) for b in range(3))
    assert np.allclose(out[:, i, j], direct, atol=1e-5)


def test_network_bookkeeping():
    cnn = CNN(_random_weights(channels=4, dilations=(1, 2)))
    assert cnn.receptive_field == 1 + 2 * (1 + 2 * (1 + 2))
    assert cnn.macs_per_site == 4 * 2 * 9 + 4 * 4 * 4 * 9 + 3 * 4
    out = cnn.forward(encode(*_small_task()))
    assert out.shape == (3, 12, 14)


def test_int8_tracks_float():
    cnn = CNN(_random_weights(channels=8, dilations=(1, 2)))
    xs = [encode(*_small_task(s)) for s in range(4)]
    cnn.calibrate(xs)
    f = cnn.forward(xs[0])
    q = cnn.forward(xs[0], int8=True)
    assert np.corrcoef(f.ravel(), q.ravel())[0, 1] > 0.99


def test_int8_needs_calibration():
    with pytest.raises(RuntimeError):
        CNN(_random_weights()).forward(encode(*_small_task()), int8=True)


def test_matches_torch_if_available():
    torch = pytest.importorskip("torch")
    from aodplan.cnn.net import build_model, export_weights

    torch.manual_seed(0)
    model = build_model(channels=6, dilations=(1, 2))
    x = encode(*_small_task())
    with torch.no_grad():
        ref = model(torch.from_numpy(x[None]))[0].numpy()
    out = CNN(export_weights(model))._forward(x)
    assert np.allclose(out, ref, atol=1e-4)


def test_decode_reproduces_a_perfect_prediction():
    grid, target = _small_task(3)
    ex = make_example(grid, target)
    out = np.concatenate([ex.disp, np.where(ex.used > 0, 5.0, -5.0)[None]])
    pairs, stats = decode(grid, target, out)
    assert sorted(pairs) == sorted(straight_matching(grid, target))
    assert stats.exact == stats.n_pairs and stats.mean_snap == 0


def test_decode_always_gives_a_valid_matching():
    grid, target = _small_task(5)
    out = np.random.default_rng(0).normal(0, 3, (3, *grid.shape))
    pairs, _ = decode(grid, target, out)
    holes = {tuple(s) for s in np.argwhere(target.mask & ~grid.occ)}
    assert {b for _, b in pairs} == holes
    assert len({a for a, _ in pairs}) == len(pairs)
    assert all(grid.occ[a] and not target.mask[a] for a, _ in pairs)


def test_pretrained_planner_fills_the_target():
    grid, target = _small_task(7)
    planner = CNNPlanner()
    result = ap.simulate(grid, target, planner.solve(grid, target))
    assert result.success
    planner8 = CNNPlanner(int8=True)
    assert ap.simulate(grid, target, planner8.solve(grid, target)).success

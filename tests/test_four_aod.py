"""The four-AOD architecture: waveforms, optics, transport and the physics referee."""

from dataclasses import replace

import numpy as np
import pytest

import aodplan as ap
from aodplan.env import Environment
from aodplan.physics import (
    DEFAULT_CONFIG,
    FOUR_AOD_CONFIG,
    FourAOD,
    dynamics,
    focal_shifts,
    make_path,
    simulate_transport,
)
from aodplan.physics.trajectory import Path
from aodplan.rf import compile_move, hz_per_site
from aodplan.rf.wavefront import axis_profile

MOVE = ap.RectMove(4, 5, 2, 3, -3, 7)


@pytest.mark.parametrize("config", [DEFAULT_CONFIG, FOUR_AOD_CONFIG], ids=["crossed", "four"])
@pytest.mark.parametrize("kind", ["L", "straight"])
def test_waveforms_put_the_tweezers_on_the_path(config, kind):
    path = make_path(MOVE.dr, MOVE.dc, kind, 1e-4)
    prog = compile_move(MOVE, path, config)
    t = np.linspace(0, path.duration, 301)
    got = prog.tweezers(t, config)
    pos, vel, _ = path.state(t, 3e-6)
    assert np.allclose(got["x"], pos[:, :1] + np.arange(5, 8) * 3e-6, atol=1e-12)
    assert np.allclose(got["y"], pos[:, 1:] + np.arange(4, 6) * 3e-6, atol=1e-12)
    zx, zy = focal_shifts(vel[:, 0], vel[:, 1], config.aod)
    assert np.allclose(got["zx"], zx, atol=1e-12) and np.allclose(got["zy"], zy, atol=1e-12)


def test_counter_chirp_keeps_the_frequency_sum():
    prog = compile_move(MOVE, make_path(-3, 7, "L", 1e-4), FOUR_AOD_CONFIG)
    assert set(prog.channels) == {"Ax", "Bx", "Ay", "By"}
    assert [prog.channels[c].n_tones for c in ("Ax", "Bx", "Ay", "By")] == [1, 3, 1, 2]
    t = np.linspace(0, 1e-4, 200)
    total = prog.ax.frequencies(t) + prog.cols.frequencies(t)
    assert np.ptp(total, axis=0).max() < 1e-3                      # Hz, out of 150 MHz
    lo, hi = prog.frequency_range()["Ax"]
    assert (lo + hi) / 2 == pytest.approx(75e6)                    # centred in its band
    assert hi - lo == pytest.approx(7.5 * hz_per_site() / 2)       # half the excursion
    _, waves = prog.sample(400e6)
    assert set(waves) == set(prog.channels) and waves["Ax"].shape == waves["By"].shape


def test_lens_cancels_and_mismatch_brings_it_back():
    zx, zy = focal_shifts(1.0, 0.5, FourAOD())
    assert zx == zy == 0
    full = focal_shifts(1.0, 0.5, DEFAULT_CONFIG.aod)
    part = focal_shifts(1.0, 0.5, FourAOD(mismatch=0.1))
    assert np.allclose(np.array(part) / np.array(full), 0.05)
    config = FOUR_AOD_CONFIG.replace(aod=FourAOD(mismatch=0.1))
    prog = compile_move(MOVE, make_path(-3, 7, "L", 1e-4), config)
    assert np.abs(prog.tweezers(np.linspace(0, 1e-4, 50), config)["zx"]).max() > 1e-7


def test_first_band_limits_the_move_not_the_array():
    aod = FourAOD(first_band=2e6)
    config = FOUR_AOD_CONFIG.replace(aod=aod)
    assert aod.max_shift(808e-9) == pytest.approx(32.3e-6, rel=0.01)
    with pytest.raises(ValueError, match="first AOD"):
        compile_move(ap.RectMove(0, 0, 1, 1, 0, 20), make_path(0, 20, "direct", 1e-4), config)
    compile_move(ap.RectMove(0, 0, 1, 60, 0, 5), make_path(0, 5, "direct", 1e-4), config)


def test_wave_optics_agrees_with_the_gaussian_model():
    path = Path(np.array([[0.0, 0.0], [0.0, 20.0]]), np.array([70e-6]))      # 60 um
    move = ap.RectMove(0, 0, 1, 1, 0, 20)
    x, z = np.linspace(-1e-6, 1e-6, 41), np.linspace(-30e-6, 30e-6, 121)
    for config in (DEFAULT_CONFIG, FOUR_AOD_CONFIG):
        prog = compile_move(move, path, config)
        for t in (0.25 * 70e-6, 0.5 * 70e-6):
            inten = axis_profile(prog, x, z, t, config=config)
            i, j = np.unravel_index(inten.argmax(), inten.shape)
            assert z[i] == pytest.approx(prog.tweezers(t, config)["zx"][0], abs=0.6e-6)
            assert inten.max() > 0.98 and abs(x[j]) <= 0.15e-6       # little coma


def test_transport_matches_lu_et_al():
    """65 um on each axis with a minimum-jerk ramp: four AODs halve the time a crossed
    pair needs (Lu, Song et al.: 50% on the diagonal, 75% along x)."""
    def survival(config, shift, duration):
        path = Path(np.array([[0.0, 0.0], np.array(shift) * 65 / 3]), np.array([duration]))
        return simulate_transport(path, 200, config, rng=1, static_traps=False).survival

    assert survival(FOUR_AOD_CONFIG, (1, 1), 85e-6) > 0.97
    assert survival(DEFAULT_CONFIG, (1, 1), 140e-6) < 0.3
    assert survival(FOUR_AOD_CONFIG, (0, 1), 72e-6) > 0.97
    assert survival(DEFAULT_CONFIG, (0, 1), 150e-6) < 0.1


def test_environment_runs_and_is_faster():
    grid = ap.Grid.random(10, 10, p=0.65, seed=3)
    target = ap.Target.square((10, 10), 5)
    times = []
    for config in (DEFAULT_CONFIG, FOUR_AOD_CONFIG):
        from aodplan.env import SurvivalScheduler
        env = Environment(config, scheduler=SurvivalScheduler(config, probe_atoms=24,
                                                              refine_atoms=24, n_grid=8))
        res = env.run(grid, target, ap.get_planner("net_fly"), seed=0)
        assert res.filled >= 23
        times.append(res.motion_time / res.n_moves)
    assert times[1] < 0.75 * times[0]


@pytest.mark.skipif(dynamics._integrate_numba is None, reason="numba not installed")
def test_compiled_and_numpy_integrators_agree(monkeypatch):
    path = make_path(5, 2, "L", 2e-4)
    fast = simulate_transport(path, 50, rng=0)
    monkeypatch.setattr(dynamics, "_integrate_numba", None)
    slow = simulate_transport(path, 50, rng=0)
    assert np.array_equal(fast.survived, slow.survived)
    assert np.allclose(fast.energy_out, slow.energy_out, rtol=1e-9, equal_nan=True)


def test_config_keys_differ():
    assert DEFAULT_CONFIG.key() != FOUR_AOD_CONFIG.key()
    assert DEFAULT_CONFIG.key() == "86cdc8c41593"        # shipped kernels stay valid
    assert replace(FOUR_AOD_CONFIG.aod, mismatch=0.1) != FOUR_AOD_CONFIG.aod

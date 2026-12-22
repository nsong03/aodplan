"""RF phase and amplitude control, ramp profiles and sampled waveforms."""

import numpy as np
import pytest

import aodplan as ap
from aodplan.physics import PROFILES, make_path, simulate_depth_change, simulate_transport
from aodplan.rf import compile_move, hz_per_site
from aodplan.rf import correction as C
from aodplan.waveform import axis_spectrum, tone_phases


def test_crest_factor_limits():
    assert C.crest_factor([0.0]) == pytest.approx(np.sqrt(2))
    for n in (2, 5, 16):
        assert C.crest_factor(np.zeros(n)) == pytest.approx(np.sqrt(2 * n))
    # a common phase offset or a time shift (phases linear in k) changes nothing
    ph = tone_phases(12, "schroeder")
    k = np.arange(12)
    assert C.crest_factor(ph + 1.3 + 0.7 * k) == pytest.approx(C.crest_factor(ph), rel=1e-3)


def test_optimized_phases_beat_schroeder():
    for n in (6, 12, 24):
        opt = C.optimize_phases(n)
        assert C.papr_db(opt) < C.papr_db(tone_phases(n, "schroeder")) - 0.5
    assert np.allclose(C.optimize_phases(2), tone_phases(2, "schroeder"))


def test_minimize_ghosts_lowers_the_strongest_ghost():
    n = 8
    start = C.optimize_phases(n)
    best = C.minimize_ghosts(n, maxfev=600)

    def worst(p):
        return axis_spectrum(np.arange(n), phases=p).ghosts(0)[1].max()

    assert worst(best) < worst(start)


def test_efficiency_model_and_equalize():
    eff = C.DiffractionEfficiency(peak=0.8, center=75e6, bandwidth=30e6)
    assert eff(75e6) == pytest.approx(0.8)
    assert eff(75e6 + 15e6) == pytest.approx(0.4, rel=2e-3)     # -3 dB at the band edge
    f = 70e6 + np.arange(20) * hz_per_site()
    a = C.equalize(f, eff)
    assert np.mean(a**2) == pytest.approx(1.0)
    diffracted = a**2 * eff(f)
    assert diffracted.max() / diffracted.min() == pytest.approx(1.0)
    pos = np.arange(5)
    by_site = eff.at_sites(70e6, hz_per_site())(pos)
    assert np.allclose(by_site, eff(70e6 + pos * hz_per_site()))


def test_amps_and_efficiency_in_the_ghost_model():
    pos = np.arange(10)
    plain = axis_spectrum(pos)
    same = axis_spectrum(pos, amps=np.full(10, 3.0))           # rescaled to the same power
    assert np.allclose(plain.amplitude, same.amplitude)
    tilt = axis_spectrum(pos, efficiency=lambda x: 1 - 0.03 * np.asarray(x))
    lines = tilt.intensity[tilt.commanded]
    assert lines[0] > lines[-1]
    with pytest.raises(ValueError):
        axis_spectrum(pos, amps=np.ones(3))


def test_separable_floor_and_feedback():
    r = np.array([1.0, 1.3, 0.8])
    c = np.array([0.7, 1.0, 1.2, 0.9])
    product = np.outer(r, c)
    assert C.separable_floor(product) == pytest.approx(1.0)
    bump = product.copy()
    bump[1, 2] *= 1.1                                           # not a product
    assert C.separable_floor(bump) < 0.97

    def measure(ra, ca):                                        # weak drive: I ~ a^2 b^2
        return np.outer((ra * r) ** 2, (ca * c) ** 2)

    res = C.feedback_equalize(measure, np.ones(3), np.ones(4), iters=3)
    assert res.history[0] < 0.4 and res.history[-1] == pytest.approx(1.0)
    assert np.mean(res.row_amps**2) == pytest.approx(1.0)


def test_feedback_reaches_the_floor_with_saturation():
    M, N = 4, 12
    eff = C.DiffractionEfficiency(center=75e6, bandwidth=12e6, tilt=-0.3)
    hs = hz_per_site()
    yy, xx = np.mgrid[0:M, 0:N]
    cross = 1 + 0.03 * (xx - N / 2) / N * (yy - M / 2) / M

    def measure(ra, ca):
        sr = axis_spectrum(np.arange(M), amps=ra, efficiency=eff.at_sites(74e6, hs))
        sc = axis_spectrum(np.arange(N), amps=ca, efficiency=eff.at_sites(72e6, hs))
        return np.outer(sr.intensity[sr.commanded], sc.intensity[sc.commanded]) * cross

    res = C.feedback_equalize(measure, np.ones(M), np.ones(N), iters=6)
    assert res.history[0] < 0.9 < res.floor
    assert res.history[-1] == pytest.approx(res.floor, abs=2e-3)


def test_phase_jump_field():
    w0 = ap.physics.DEFAULT_CONFIG.tweezer.waist
    tau = C.aperture_time()
    assert tau == pytest.approx(4.68e-6, rel=0.01)
    x = np.linspace(-3 * w0, 3 * w0, 601)
    before = np.abs(C.phase_jump_field(x, -5 * tau, np.pi)) ** 2
    assert np.allclose(before, np.exp(-2 * (x / w0) ** 2), atol=1e-6)
    mid = np.abs(C.phase_jump_field(x, 0.0, np.pi)) ** 2
    assert mid[300] == pytest.approx(0.0, abs=1e-12)            # two lobes, dark centre
    assert mid.max() == pytest.approx(0.373, abs=0.002)
    assert abs(x[np.argmax(mid)]) / w0 == pytest.approx(0.92, abs=0.02)
    t = np.linspace(-2 * tau, 2 * tau, 9)
    assert np.allclose(np.abs(C.phase_jump_field(0.0, t, 1.1)) ** 2, C.phase_jump_depth(t, 1.1))
    assert C.phase_jump_depth(0.0, np.pi / 2) == pytest.approx(0.5)


def test_phase_jumps_heat_and_no_jump_does_not():
    none = C.simulate_phase_jump(0.0, 300, rng=0)
    jump = C.simulate_phase_jump(np.pi / 2, 300, rng=0)
    assert none.survival == 1.0 and none.mean_temperature() == pytest.approx(15e-6, rel=0.1)
    assert jump.mean_temperature() > 5 * none.mean_temperature()
    depth = ap.physics.DEFAULT_CONFIG.lattice.trap.depth
    assert none.fraction_held(depth) == 1.0 > jump.fraction_held(depth)


def test_depth_change_static_and_dip():
    flat = simulate_depth_change(lambda t: 1.0, 40e-6, 300, rng=0)
    assert flat.survival == 1.0
    assert flat.mean_temperature_out() == pytest.approx(flat.temperature_in.mean(), rel=0.01)
    # release and recapture: the longer the trap is off, the fewer atoms it catches
    caught = [simulate_depth_change(lambda t, d=d: 0.0 if 5e-6 < t < 5e-6 + d else 1.0,
                                    100e-6, 300, rng=0).survival for d in (10e-6, 30e-6, 80e-6)]
    assert caught[0] > caught[1] > caught[2]
    assert caught[0] > 0.9 and caught[2] < 0.3


def test_sites_in_band():
    assert C.sites_in_band(30e6) == 81                          # 371 kHz per site


@pytest.mark.parametrize("profile", list(PROFILES))
def test_profiles_and_rf_phase_agree(profile):
    path = make_path(2, 3, "L", 200e-6, profile)
    assert path.profile == profile
    t = np.linspace(0, path.duration, 4001)
    pos, _, _ = path.state(t, 3e-6)
    assert np.allclose(pos[0], 0) and np.allclose(pos[-1], [9e-6, 6e-6])
    prog = compile_move(ap.RectMove(4, 5, 2, 3, 2, 3), path)
    assert prog.cols.profile == profile
    tt = np.linspace(0, path.duration, 40001)
    ph = prog.cols.phases(tt)[:, 0]
    f = prog.cols.frequencies(tt)[:, 0]
    rate = np.diff(ph) / np.diff(tt) / (2 * np.pi)
    assert np.abs(rate - 0.5 * (f[1:] + f[:-1])).max() < 20.0   # Hz, out of 77 MHz
    v = np.linalg.norm(path.state(tt, 3e-6)[1], axis=1).max()
    assert v == pytest.approx(path.peak_speed(3e-6), rel=0.02)


def test_unknown_profile():
    with pytest.raises(ValueError):
        make_path(1, 1, "L", 1e-4, "bogus")
    with pytest.raises(ValueError):
        ap.physics.KernelCache(profile="bogus")


def test_lower_peak_speed_survives_sooner():
    """The chirp lens grows with speed, so on a fast one-axis move a ramp with a lower
    peak speed (cubic) keeps atoms where minimum jerk loses some."""
    T = 160e-6
    mj = simulate_transport(make_path(0, 20, "direct", T, "min_jerk"), 200, rng=1,
                            static_traps=False).survival
    cu = simulate_transport(make_path(0, 20, "direct", T, "cubic"), 200, rng=1,
                            static_traps=False).survival
    assert cu > mj + 0.05


def test_samples_and_band():
    path = make_path(0, 4, "L", 100e-6)
    prog = compile_move(ap.RectMove(0, 0, 1, 3, 0, 4), path)
    t = np.linspace(0, 1e-6, 50)
    s = prog.cols.samples(t)
    ph = prog.cols.phases(t)
    assert np.allclose(s, np.cos(ph).sum(1))
    prog.cols.amplitude = np.array([1.0, 0.5, 2.0])
    assert np.allclose(prog.cols.samples(t), (np.array([1.0, 0.5, 2.0]) * np.cos(ph)).sum(1))
    eff = C.DiffractionEfficiency(center=76e6, bandwidth=10e6)
    held = prog.cols.samples(t, efficiency=eff)
    assert np.allclose(held, prog.cols.samples(t), rtol=1e-2, atol=1e-2)  # barely swept yet
    lo, hi = prog.frequency_range()["cols"]
    hs = hz_per_site()
    assert lo == pytest.approx(75e6) and hi == pytest.approx(75e6 + (2 + 4.5) * hs)
    assert prog.n_numbers == 3 * 3 + 2 * 1 + len(prog.cols.offsets) + len(prog.cols.durations) \
        + len(prog.rows.offsets) + len(prog.rows.durations)

import numpy as np
import pytest

from aodplan.core.moves import RectMove
from aodplan.physics import (
    DEFAULT_CONFIG,
    KB,
    KernelCache,
    Path,
    beam,
    build_kernel,
    closest_approach,
    make_path,
    pass_heating,
    peak_depth_fraction,
    sample_energy,
    sample_thermal,
    simulate_transport,
)
from aodplan.physics.kernel import canonical_shift, quantize_duration
from aodplan.rf import compile_move, hz_per_site

C = DEFAULT_CONFIG


def test_lens_scale_matches_lu_et_al():
    # 808 nm, F = 6.5 mm, v = 650 m/s: 8.1 um per MHz and 10 um of focal shift per m/s
    assert C.aod.meters_per_hz(C.tweezer.wavelength) * 1e6 * 1e6 == pytest.approx(8.08, abs=0.01)
    zx, zy = beam.focal_shifts(1.0, 0.0, C.aod)
    assert zx == pytest.approx(10e-6) and zy == 0


def test_force_is_minus_gradient():
    rng = np.random.default_rng(0)
    r = rng.normal(size=(6, 3)) * [0.6e-6, 0.6e-6, 3e-6]
    f, _ = beam.force(r, 2e-6, -1e-6, C.tweezer)
    h = 1e-10
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        fd = -(beam.potential(r + e, 2e-6, -1e-6, C.tweezer)
               - beam.potential(r - e, 2e-6, -1e-6, C.tweezer)) / (2 * h)
        assert np.allclose(f[:, i], fd, rtol=1e-6, atol=1e-30)


def test_astigmatism_lowers_depth_defocus_does_not():
    zr = C.tweezer.z_r
    assert peak_depth_fraction(3e-6, 3e-6) == pytest.approx(1.0)
    assert peak_depth_fraction(zr, -zr) == pytest.approx(0.5, rel=1e-3)  # sigma = 2


def test_min_jerk_path_ends_at_rest():
    p = make_path(3, -2, "L", 120e-6)
    pos, vel, acc = p.state(np.array([0.0, p.duration]), C.lattice.pitch)
    assert np.allclose(vel, 0) and np.allclose(acc, 0, atol=1e-6)
    assert np.allclose(pos[-1], [-2 * C.lattice.pitch, 3 * C.lattice.pitch])
    assert p.duration == pytest.approx(120e-6)


def test_l_path_runs_between_sites():
    p = make_path(2, 3, "L", 100e-6)
    assert np.allclose(p.waypoints, [[0, 0], [0.5, 0.5], [0.5, 3.5], [2.5, 3.5], [2, 3]])


def test_thermal_sampling_temperature():
    _, _, e = sample_thermal(np.full(4000, 20e-6), C, rng=0)
    assert e.mean() / (3 * KB) == pytest.approx(20e-6, rel=0.1)


def test_slow_move_neither_heats_nor_loses():
    p = Path(np.array([[0, 0], [0, 1]], float), np.array([2e-3]))
    res = simulate_transport(p, 100, C, rng=1, static_traps=False)
    assert res.survival == 1.0
    assert abs((res.temperature_out - res.temperature_in).mean()) < 1e-6


def test_reaching_a_diagonal_target_diagonally_beats_the_l_path():
    """The crossed-AOD check: moving both axes at once beats one axis at a time."""
    T, d = 150e-6, 10
    diag = simulate_transport(Path(np.array([[0, 0], [d, d]], float), np.array([T])), 200, C,
                              rng=1, static_traps=False)
    ell = simulate_transport(Path(np.array([[0, 0], [0, d], [d, d]], float),
                                  np.array([T / 2, T / 2])), 200, C, rng=1, static_traps=False)
    assert diag.survival > 0.95 > ell.survival


def test_defocus_drags_the_atom_astigmatism_alone_does_not():
    """Same path length and time: the in-plane (astigmatic) diagonal heats least."""
    T, d = 100e-6, 10 / np.sqrt(2)
    out = {}
    for name, (dr, dc) in {"defocus": (d, d), "astig": (-d, d)}.items():
        res = simulate_transport(Path(np.array([[0, 0], [dr, dc]], float), np.array([T])), 200,
                                 C, rng=1, static_traps=False)
        out[name] = res
    assert out["astig"].max_defocus < 1e-9 and out["defocus"].max_astig < 1e-9
    assert out["astig"].mean_temperature_out() < out["defocus"].mean_temperature_out()


def test_straight_paths_need_shallow_static_traps():
    # the straight line to (3, 4) passes 0.3 um from a site: fine past half-depth
    # static traps (the default), fatal past traps as deep as the moving tweezer
    from aodplan.physics import Lattice, Tweezer

    deep = C.replace(lattice=Lattice(trap=Tweezer(depth_hz=C.tweezer.depth_hz)))
    surv = {name: build_kernel("straight", 3, 4, 400e-6, cfg, n_atoms=32, temps=[15e-6]).survival[0]
            for name, cfg in (("half", C), ("deep", deep))}
    assert surv["half"] > 0.9 > 0.2 > surv["deep"]
    assert build_kernel("L", 3, 4, 400e-6, deep, n_atoms=32, temps=[15e-6]).survival[0] > 0.9


def test_kernel_cache_and_symmetry(tmp_path):
    assert canonical_shift(-2, 3) == (2, -3) and canonical_shift(0, -1) == (0, 1)
    assert quantize_duration(101e-6) == pytest.approx(105e-6)
    kc = KernelCache(C, directory=tmp_path, n_atoms=16)
    k1 = kc.get("L", 1, 2, 200e-6)
    k2 = kc.get("L", -1, -2, 200e-6)
    assert k1 is k2 and kc.built == 1
    again = KernelCache(C, directory=tmp_path, n_atoms=16).get("L", 1, 2, 200e-6)
    assert np.allclose(again.survival, k1.survival)
    alive, temps = k1.apply(np.full(50, 20e-6), np.random.default_rng(0))
    assert alive.dtype == bool and np.all(np.isnan(temps) == ~alive)


def test_near_pass_heating():
    # half a site from a fast tweezer: a few uK; far away or slow: nothing
    assert 0.1e-6 < pass_heating(1.5e-6, 0.3) / (3 * KB) < 10e-6
    assert pass_heating(3e-6, 0.3) / (3 * KB) < 1e-9
    assert pass_heating(1.5e-6, 0.01) < pass_heating(1.5e-6, 0.3)
    d, u = closest_approach(make_path(0, 4, "L", 100e-6), np.array([[1, 2], [0, 2]]),
                            C.lattice.pitch)
    assert d == pytest.approx([1.5e-6, 1.5e-6]) and np.all(u > 0)


def test_rf_program_is_consistent():
    mv = RectMove(2, 3, 2, 4, 3, -2)
    path = make_path(3, -2, "L", 150e-6)
    prog = compile_move(mv, path)
    t = np.linspace(0, path.duration, 5001)
    ph, f = prog.cols.phases(t), prog.cols.frequencies(t)
    dphi = np.diff(ph[:, 1]) / np.diff(t) / (2 * np.pi)
    assert np.allclose(dphi, 0.5 * (f[1:, 1] + f[:-1, 1]), atol=1.0)
    assert prog.cols.offset(path.duration) == pytest.approx(-2 * hz_per_site())
    assert prog.rows.offset(path.duration) == pytest.approx(3 * hz_per_site())
    assert prog.n_numbers == 2 * (4 + 2) + 2 * (len(path.waypoints) + len(path.durations))


def test_lattice_orientation():
    from aodplan.physics import Lattice

    assert np.allclose(Lattice().to_xy([[2, 3]]), [[3 * 3e-6, 2 * 3e-6]])   # x: cols, y: rows
    rot = C.replace(lattice=Lattice(angle=45.0))
    assert Lattice().axis_aligned and Lattice(angle=90).axis_aligned
    assert not rot.lattice.axis_aligned
    # a row move in a 45-degree array ramps both AODs equally: no astigmatism
    res = simulate_transport(make_path(0, 10, "direct", 300e-6), 20, rot, rng=0,
                             static_traps=False)
    assert res.max_astig < 1e-12 and res.max_defocus > 1e-6
    # a lattice rectangle is a tone grid only when aligned
    aligned = compile_move(RectMove(0, 0, 2, 3, 0, 1), make_path(0, 1, "L", 1e-4), C)
    assert aligned.extra_tweezers == 0
    prog = compile_move(RectMove(0, 0, 1, 4, 0, 1), make_path(0, 1, "L", 1e-4), rot)
    assert (prog.cols.n_tones, prog.rows.n_tones, prog.extra_tweezers) == (4, 4, 12)


def test_two_aod_lens_from_the_rf_program():
    """Z_x = (lambda F^2 / v^2) df_x/dt per AOD for a crossed pair of two AODs."""
    lam, F, v = C.tweezer.wavelength, C.aod.focal_length, C.aod.acoustic_velocity
    path = make_path(6, 6, "direct", 100e-6)
    prog = compile_move(RectMove(0, 0, 1, 1, 6, 6), path)
    t = np.linspace(5e-6, 95e-6, 19)
    h = 1e-9
    for axis, k in ((prog.cols, 0), (prog.rows, 1)):
        fdot = (axis.offset(t + h) - axis.offset(t - h)) / (2 * h)
        _, vel, _ = path.state(t, C.lattice.pitch)
        z = beam.focal_shifts(vel[:, 0], vel[:, 1], C.aod)[k]
        assert np.allclose(z, lam * F**2 / v**2 * fdot, rtol=1e-6, atol=1e-15)


def test_definite_energy_sampling():
    t = np.array([5e-6, 30e-6, 100e-6, 150e-6]).repeat(50)
    _, _, e = sample_energy(t, C, rng=0)
    assert np.allclose(e / (3 * KB), t, rtol=1e-6)


def test_atoms_keep_their_energy_between_moves():
    """Many gentle moves neither shuffle energies nor lose atoms (a thermal redraw at
    every move would lose about a third of these atoms)."""
    rng = np.random.default_rng(0)
    k = build_kernel("L", 0, 1, 1e-3, C, n_atoms=64)
    start = 15e-6 * rng.gamma(3.0, 1 / 3, size=2000)
    temps, alive = start.copy(), np.ones(2000, bool)
    for _ in range(30):
        ok, new = k.apply(temps, rng)
        alive &= ok
        temps = np.where(ok, new, 1e-6)
    assert alive.mean() > 0.99
    assert np.corrcoef(start[alive], temps[alive])[0, 1] > 0.9


def test_kernel_chain_matches_a_continuous_simulation():
    """Applying a kernel k times gives the same losses as following each atom."""
    path, n = make_path(0, 1, "L", 150e-6), 1500
    k = build_kernel("L", 0, 1, 150e-6, C, n_atoms=384)
    rng = np.random.default_rng(1)
    start = 15e-6 * rng.gamma(3.0, 1 / 3, size=n)
    chain, direct = start.copy(), start.copy()
    for step in range(4):
        ok, new = k.apply(chain, rng)
        chain = new[ok]
        r = simulate_transport(path, direct, C, rng=step, ensemble="energy")
        direct = r.temperature_out[r.survived]
    assert len(chain) / n == pytest.approx(len(direct) / n, abs=0.05)

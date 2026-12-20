import numpy as np
import pytest

import aodplan as ap
from aodplan import waveform as wf


def test_two_tone_calibration():
    s = wf.axis_spectrum([0, 1], wf.AODDrive(im3_dbc=-30, phases="equal"))
    level = dict(zip(s.positions.tolist(), s.intensity.tolist(), strict=True))
    assert level[0.0] == pytest.approx(1.0, rel=1e-6)
    assert 10 * np.log10(level[-1.0]) == pytest.approx(-30.0, abs=1e-6)
    assert 10 * np.log10(level[2.0]) == pytest.approx(-30.0, abs=1e-6)


def test_single_tone_has_no_ghosts():
    s = wf.axis_spectrum([3])
    assert len(s.ghosts(1e-12)[0]) == 0
    assert wf.tweezer_pattern(0, 0, 1, 1).ghosts(1e-12) == []


@pytest.mark.parametrize("n", [2, 4, 7])
def test_third_order_ghosts_reach_n_minus_one_sites(n):
    # third-order products of a comb at 0..n-1 sit at -(n-1) .. 2(n-1)
    s = wf.axis_spectrum(np.arange(n), wf.AODDrive(phases="schroeder"))
    pos, _ = s.ghosts(1e-6)
    assert pos.min() == -(n - 1)
    assert pos.max() == 2 * (n - 1)
    assert np.all(pos == np.round(pos))  # ghosts land on lattice sites


def test_phases_matter():
    n = 20
    equal = wf.axis_spectrum(np.arange(n), wf.AODDrive(phases="equal"))
    spread = wf.axis_spectrum(np.arange(n), wf.AODDrive(phases="schroeder"))
    assert spread.ghosts(0)[1].max() < 0.01 * equal.ghosts(0)[1].max()
    assert spread.uniformity() > equal.uniformity()


def test_row_aperture_ghosts_stay_on_its_row():
    p = wf.tweezer_pattern(5, 10, 1, 4)
    ghosts = p.ghosts(1e-6)
    assert ghosts and all(r == 5 for r, _, _ in ghosts)


def test_pattern_moves_with_the_aperture():
    a = np.array(wf.tweezer_pattern(0, 0, 3, 4).ghosts(1e-6))
    b = np.array(wf.tweezer_pattern(7, 11, 3, 4).ghosts(1e-6))
    np.testing.assert_allclose(a + [7, 11, 0], b)


def test_half_site_tones_put_ghosts_between_sites():
    s = wf.axis_spectrum([0.5, 1.5, 2.5])
    pos, _ = s.ghosts(1e-6)
    assert np.all(pos % 1 == 0.5)


def test_exposure_counts_static_neighbours():
    # a 2x2 block lands next to a static atom that sits on a ghost site
    grid = ap.Grid.from_text(
        """
        ##....
        ##....
        ......
        """
    )
    mv = ap.RectMove(0, 0, 2, 2, 0, 2)  # 2x2 block to columns 2-3
    static = grid.copy()
    static.occ[0, 4] = True  # two tones at 2, 3 make ghost columns at 1 and 4
    rep = wf.ghost_exposure(static, [mv], threshold=1e-5)
    assert rep.total_hits == 1
    assert rep.final_dose[0, 4] == pytest.approx(1e-3, rel=0.05)  # -30 dBc
    assert rep.final_dose[0:2, 2:4].sum() == 0  # carried atoms are not "static"
    # without the static atom nothing is hit
    assert wf.ghost_exposure(grid, [mv], threshold=1e-5).total_hits == 0


def test_dose_travels_with_the_atom():
    grid = ap.Grid.from_text(
        """
        ##.#....
        ##......
        """
    )
    # the first move's drop-off (columns 4-5) lights column 3; the second move
    # then carries that atom down a row
    moves = [ap.RectMove(0, 0, 2, 2, 0, 4), ap.RectMove(0, 3, 1, 1, 1, 0)]
    rep = wf.ghost_exposure(grid, moves, threshold=1e-6)
    assert rep.final_dose[1, 3] > 0
    assert rep.final_dose[0, 3] == 0


def test_bad_inputs():
    with pytest.raises(ValueError):
        wf.axis_spectrum([0, 0.3])
    with pytest.raises(ValueError):
        wf.axis_spectrum([1, 1])
    with pytest.raises(ValueError):
        wf.AODDrive(phases="sorted")
    with pytest.raises(ValueError):
        wf.AODDrive(im3_dbc=3)

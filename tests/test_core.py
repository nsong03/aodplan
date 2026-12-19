"""The rules: grids, targets, moves, losses, time and cost."""

import numpy as np
import pytest

from aodplan import (
    Axis,
    CostWeights,
    Grid,
    Hardware,
    LineMove,
    RectMove,
    Target,
    apply_move,
    expand_to_block,
    is_contiguous,
    legalize,
    line_to_rect,
    move_distance,
    move_outcome,
    move_time,
    split_to_blocks,
    target_gain,
    track_identity,
    trim_to_carried,
)

# -- Grid and Target ------------------------------------------------------------

def test_grid_text_round_trip():
    g = Grid.from_text("""
        #.#.
        .##o
    """)
    assert g.shape == (2, 4) and g.n_atoms == 5
    assert Grid.from_text(g.to_text()).occ.tolist() == g.occ.tolist()


def test_grid_random_is_reproducible():
    assert np.array_equal(Grid.random(5, 7, 0.5, seed=3).occ, Grid.random(5, 7, 0.5, seed=3).occ)
    assert np.array_equal(Grid.random(4, 4, 0.5, seed=1).occ,
                          np.random.default_rng(1).random((4, 4)) < 0.5)


@pytest.mark.parametrize("anchor, corner", [("bottom", (3, 1)), ("top", (0, 1)),
                                            ("center", (1, 1)), ("topleft", (0, 0)),
                                            ((2, 3), (2, 3))])
def test_target_block_anchors(anchor, corner):
    t = Target.block((5, 6), 2, 3, anchor=anchor)
    assert t.n_required == 6
    assert t.bbox == (*corner, 2, 3)


def test_target_checks():
    t = Target.block((2, 3), 1, 3, anchor="bottom")
    g = Grid.from_text("##.\n###")
    assert t.is_feasible(g) and t.is_filled(g) and t.n_filled(g) == 3
    with pytest.raises(ValueError):
        Target(np.zeros((2, 2), bool))
    with pytest.raises(ValueError):
        Target.block((3, 3), 4, 1)


# -- moves and legalization -----------------------------------------------------

def test_rect_move_legs_and_waypoints():
    mv = RectMove(1, 2, 2, 3, dr=-1, dc=4)
    assert mv.n_legs == 2 and mv.legs() == [(0, 4), (-1, 0)]
    assert mv.waypoints(1, 2) == [(1, 2), (1, 6), (0, 6)]
    assert RectMove(0, 0, 1, 1, 0, 3).waypoints(0, 0) == [(0, 0), (0, 3)]
    with pytest.raises(ValueError):
        RectMove(0, 0, 0, 1, 0, 1)


def test_legalize_split_and_expand():
    gappy = LineMove(Axis.COL, (0, 1, 3), src=2, offset=-1)
    assert not is_contiguous(gappy)
    assert split_to_blocks(gappy) == [RectMove(0, 2, 2, 1, 0, -1), RectMove(3, 2, 1, 1, 0, -1)]
    assert expand_to_block(gappy) == RectMove(0, 2, 4, 1, 0, -1)
    solid = LineMove(Axis.ROW, (4, 5), src=0, offset=2)
    assert line_to_rect(solid) == RectMove(0, 4, 1, 2, 2, 0)
    with pytest.raises(ValueError):
        line_to_rect(gappy)
    assert len(legalize([gappy, solid, RectMove(0, 0, 1, 1, 1, 0)])) == 4
    with pytest.raises(TypeError):
        legalize([object()])


# -- landing rules --------------------------------------------------------------

def test_clean_move_places_atoms():
    g = Grid.from_text("##..\n....")
    out = apply_move(g, RectMove(0, 0, 1, 2, dr=1, dc=2))
    assert (out.placed, out.lost) == (2, 0)
    assert g.to_text() == "....\n..##"


def test_collision_loses_both_atoms():
    g = Grid.from_text("#.#")
    out = apply_move(g, RectMove(0, 0, 1, 1, 0, 2))
    assert (out.collisions, out.lost) == (1, 2) and g.n_atoms == 0


def test_empty_tweezer_evicts_resident():
    # aperture 1x2 carries one atom; its empty tweezer lands on the atom at column 3
    g = Grid.from_text("#..#")
    out = apply_move(g, RectMove(0, 0, 1, 2, 0, 2))
    assert (out.placed, out.evictions, out.lost) == (1, 1, 1)
    assert g.to_text() == "..#."


def test_offgrid_atom_is_lost():
    g = Grid.from_text("#.\n..")
    out = apply_move(g, RectMove(0, 0, 1, 1, -1, 0))
    assert (out.offgrid, out.lost, g.n_atoms) == (1, 1, 0)


def test_hitchhikers_are_lifted_and_fly_through_is_free():
    # the 1x3 aperture lifts all three atoms and passes over the static atom at col 4
    g = Grid.from_text("###.#.....")
    out = apply_move(g, RectMove(0, 0, 1, 3, 0, 5))
    assert (out.placed, out.lost) == (3, 0)
    assert g.to_text() == "....####.."


def test_shift_within_own_window_is_not_a_collision():
    g = Grid.from_text("###.")
    out = apply_move(g, RectMove(0, 0, 1, 3, 0, 1))
    assert out.lost == 0 and g.to_text() == ".###"


def test_aperture_must_start_on_the_array():
    with pytest.raises(ValueError):
        move_outcome(Grid.empty(2, 2), RectMove(1, 1, 2, 2, 0, 0))


def test_move_outcome_does_not_change_grid():
    g = Grid.from_text("#.#")
    before = g.occ.copy()
    move_outcome(g, RectMove(0, 0, 1, 1, 0, 2))
    assert np.array_equal(g.occ, before)


def test_target_gain_counts_progress_not_placements():
    g = Grid.from_text("#..\n...")
    mask = np.array([[0, 0, 0], [1, 1, 1]], bool)
    assert target_gain(g, RectMove(0, 0, 1, 1, 1, 0), mask) == 1
    g2 = Grid.from_text("...\n#..")             # shuffling inside the target: no gain
    assert target_gain(g2, RectMove(1, 0, 1, 1, 0, 1), mask) == 0


def test_trim_to_carried():
    g = Grid.from_text("....\n.#..\n..#.")
    assert trim_to_carried(g, RectMove(0, 0, 3, 4, 0, 0)) == RectMove(1, 1, 2, 2, 0, 0)


def test_track_identity_follows_atoms():
    g = Grid.from_text("#.#.")
    ident = track_identity(g, [RectMove(0, 0, 1, 1, 0, 1)])
    assert ident.tolist() == [[-1, 0, 1, -1]]


# -- time and cost --------------------------------------------------------------

def test_move_time_matches_the_reference_numbers():
    assert move_time(RectMove(0, 0, 1, 1, 0, 10)) == pytest.approx(124.5e-6, rel=1e-3)
    assert move_time(RectMove(0, 0, 1, 1, 0, 1)) == pytest.approx(61.7e-6, rel=1e-3)
    two_legs = move_time(RectMove(0, 0, 1, 1, 3, 4))
    one_leg = move_time(RectMove(0, 0, 1, 1, 0, 7))
    assert two_legs > one_leg                       # an extra leg costs an extra ramp
    fast = Hardware(max_accel=4 * 2750.0)
    assert move_time(RectMove(0, 0, 1, 1, 0, 10), fast) < 124.5e-6


def test_move_distance_counts_half_hops_per_leg():
    assert move_distance(RectMove(0, 0, 1, 1, 3, 4)) == 9.0
    assert move_distance(RectMove(0, 0, 1, 1, 0, 4)) == 5.0
    assert move_distance(LineMove(Axis.COL, (0,), 0, -3)) == 4.0
    assert CostWeights().c_kill == 10.0

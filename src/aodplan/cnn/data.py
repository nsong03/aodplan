"""Inputs, labels and random training instances for the assignment CNN.

The network sees two images of the array: where the atoms are, and where the target
is. For every atom outside the target it predicts a displacement (where the atom
should go) and whether it is used at all.

The labels come from a teacher matching. The default, `straight_matching`, is a
minimum-total-distance matching like the `assignment` planner's, with one change:
many matchings share the minimum distance, and among them it picks the one whose
moves are straightest. That makes the answer unique (a network cannot learn an
arbitrary choice) and, as a bonus, gives plans that batch into fewer moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.grid import Grid
from ..core.target import Target

__all__ = ["DISP_SCALE", "Example", "encode", "straight_matching", "labels_from_pairs",
           "make_example", "random_task", "make_dataset"]

# displacements are divided by this before training so the outputs stay order 1
DISP_SCALE = 16.0


def encode(grid: Grid, target: Target) -> np.ndarray:
    """The network input: a (2, H, W) image of [atoms, target] as 0/1 floats."""
    return np.stack([grid.occ, target.mask]).astype(np.float32)


def straight_matching(grid: Grid, target: Target):
    """Minimum-distance matching of outside atoms to empty target sites, with ties
    broken toward straight moves.

    Cost of sending an atom by (dr, dc): |dr| + |dc|, minus a tie-break term
    (dr^2 + dc^2) / K with K larger than any squared distance. The tie-break never
    trades away total distance; among equal-distance matchings it prefers moves
    along one axis. Returns a list of ((r, c), (site_r, site_c)) pairs.
    """
    from scipy.optimize import linear_sum_assignment

    holes = np.argwhere(target.mask & ~grid.occ)
    donors = np.argwhere(grid.occ & ~target.mask)
    if len(holes) == 0 or len(donors) == 0:
        return []
    dr = donors[:, 0][:, None] - holes[:, 0][None, :]
    dc = donors[:, 1][:, None] - holes[:, 1][None, :]
    sq = dr * dr + dc * dc
    K = float(sq.max() + 1)
    ri, ci = linear_sum_assignment((np.abs(dr) + np.abs(dc)) * K - sq)
    return [((int(donors[a, 0]), int(donors[a, 1])), (int(holes[b, 0]), int(holes[b, 1])))
            for a, b in zip(ri, ci, strict=True)]


@dataclass
class Example:
    """One training example: input image and per-site labels."""

    x: np.ndarray        # (2, H, W) input
    disp: np.ndarray     # (2, H, W) row and column displacement, in sites
    used: np.ndarray     # (H, W) 1 where a donor atom is matched to a target site
    donor: np.ndarray    # (H, W) 1 at atoms outside the target (where labels apply)


def labels_from_pairs(grid: Grid, target: Target, pairs) -> tuple:
    """Turn (atom, site) pairs into displacement and "used" images."""
    H, W = grid.shape
    disp = np.zeros((2, H, W), np.float32)
    used = np.zeros((H, W), np.float32)
    for (r, c), (sr, sc) in pairs:
        disp[0, r, c] = sr - r
        disp[1, r, c] = sc - c
        used[r, c] = 1.0
    donor = (grid.occ & ~target.mask).astype(np.float32)
    return disp, used, donor


def make_example(grid: Grid, target: Target, teacher=None) -> Example:
    """Label one instance with a teacher matching (default: `straight_matching`)."""
    pairs = (teacher or straight_matching)(grid, target)
    disp, used, donor = labels_from_pairs(grid, target, pairs)
    return Example(encode(grid, target), disp, used, donor)


def random_task(rng: np.random.Generator, size=(24, 48), load=(0.5, 0.7)):
    """A random array and target: a bottom block, a centred block, or a square.

    Returns (grid, target), always feasible.
    """
    while True:
        H = int(rng.integers(size[0], size[1] + 1))
        W = int(rng.integers(size[0], size[1] + 1))
        p = float(rng.uniform(*load))
        grid = Grid.random(H, W, p=p, seed=int(rng.integers(2**31)))
        kind = rng.choice(["bottom", "center", "square"])
        if kind == "bottom":
            rows = max(2, int(round(H * rng.uniform(0.25, 0.45))))
            cols = W if rng.random() < 0.5 else max(2, int(round(W * rng.uniform(0.5, 0.9))))
            target = Target.block(grid.shape, rows=rows, cols=cols, anchor="bottom")
        elif kind == "center":
            target = Target.block(grid.shape, rows=max(2, int(H * rng.uniform(0.3, 0.6))),
                                  cols=max(2, int(W * rng.uniform(0.3, 0.6))),
                                  anchor="center")
        else:
            side = max(2, int(min(H, W) * rng.uniform(0.4, 0.65)))
            target = Target.square(grid.shape, side)
        if target.is_feasible(grid):
            return grid, target


def make_dataset(n: int, seed: int = 0, teacher=None, **task_kw) -> list[Example]:
    """n labelled random examples."""
    rng = np.random.default_rng(seed)
    return [make_example(*random_task(rng, **task_kw), teacher=teacher) for _ in range(n)]

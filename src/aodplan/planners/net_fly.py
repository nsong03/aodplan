"""net_fly: choose each move by net benefit per unit cost.

The rectangle planners (:mod:`.rect_fly`) look for *solid* blocks of atoms and
refuse moves that lose atoms. net_fly drops both restrictions:

1. **The aperture does not need to be full.** Empty sites in it simply carry
   nothing, so any patch of the array can be a source.
2. **A lost atom is a price, not a ban.** A wide aperture that fills three more
   target sites at the cost of one collision can still be the best move.

At every step it takes the move with the best ratio

    score = (target sites gained) / (c_load + c_move * distance + c_kill * atoms lost)

**How it searches.** For one destination window, every possible source position
is scored at once by cross-correlating the occupancy with the window's holes
(atoms that would land on holes) and with its filled sites (atoms that would
collide). Destination windows come from a ladder of shapes built around the
largest empty rectangle in the target: halvings of it, doublings of it
(oversized apertures that sweep across filled sites are sometimes cheaper than
several small moves) and a few small fixed shapes. The best candidates are then
checked exactly with the real rules. A nearest-atom 1x1 move guarantees progress,
so the planner always finishes.

**Search budget.** ``n_shapes`` shapes x ``n_dst`` destinations per shape, with the
best ``top_k`` sources of each checked exactly, trades planning time for plan
cost. Measured on a 20x60 array with a bottom 8x60 target at 55% loading:

    (2, 1, 3)   0.29 s   70 moves   cost 1535     about 3x faster, 8% worse
    (5, 3, 6)   0.96 s   63 moves   cost 1416     the default
    (7, 4, 8)   1.42 s   63 moves   cost 1438     no better
"""

from __future__ import annotations

import numpy as np

from ..core.grid import Grid
from ..core.moves import RectMove
from ..core.physics import apply_move, move_outcome, target_gain, trim_to_carried
from ..core.target import Target
from ._geometry import largest_true_rectangle

# Kernels with at most this many occupied cells are correlated by direct shifted sums,
# which beats an FFT for the small apertures that dominate the endgame.
_SPARSE_MAX = 12

# Small apertures always worth pricing: they keep the endgame cheap and give the ratio
# rule a local alternative to a big expensive sweep.
_SMALL_SHAPES = ((1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (4, 1), (1, 8), (8, 1))


class _Correlator:
    """Cross-correlate one occupancy field against many small kernels.

        out[a, b] = sum_ij occ[a+i, b+j] * kernel[i, j]

    indexed by the window's top-left corner, i.e. scipy's ``mode="valid"``. Every
    source placement of the kernel is evaluated in one pass, which is what lets the
    solver consider *all* apertures of a shape rather than only the solid ones.

    Two implementation notes, both about not paying for work twice:

      * the forward transform of `occ` is computed once and reused for every kernel;
      * the transform is deliberately **circular** (H x W, no zero padding). Wraparound
        can only contaminate positions with ``a > H-M`` or ``b > W-N`` -- exactly the
        ones ``valid`` mode discards -- so the cheaper transform is also the correct
        one (checked against brute force in tests/test_planners.py).
    """

    __slots__ = ("occ", "shape", "_F")

    def __init__(self, occ_f: np.ndarray):
        self.occ = occ_f
        self.shape = occ_f.shape
        self._F = None                       # built lazily; sparse kernels never need it

    def __call__(self, kernel: np.ndarray) -> np.ndarray:
        H, W = self.shape
        M, N = kernel.shape
        if M > H or N > W or kernel.size == 0:
            return np.zeros((0, 0))
        oh, ow = H - M + 1, W - N + 1
        nz = np.argwhere(kernel)
        if len(nz) <= _SPARSE_MAX:
            out = np.zeros((oh, ow))
            for (i, j) in nz:
                out += kernel[i, j] * self.occ[i:i + oh, j:j + ow]
            return out
        if self._F is None:
            self._F = np.fft.rfft2(self.occ)
        pad = np.zeros((H, W))
        pad[:M, :N] = kernel
        out = np.fft.irfft2(self._F * np.conj(np.fft.rfft2(pad)), (H, W))
        return np.rint(out[:oh, :ow])


def _box_sum(a: np.ndarray, M: int, N: int) -> np.ndarray:
    """Sum of every M x N window of `a`, indexed by the window's top-left corner.

    Summed-area table, O(H*W) regardless of window size -- used to score all
    destination placements at once, and (via the identity below) to get two of the
    three correlations for free.
    """
    H, W = a.shape
    if M > H or N > W:
        return np.zeros((0, 0))
    S = np.zeros((H + 1, W + 1), dtype=float)
    S[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
    return (S[M:, N:] - S[:H - M + 1, N:] - S[M:, :W - N + 1]
            + S[:H - M + 1, :W - N + 1])


def _shape_ladder(eM: int, eN: int, bM: int, bN: int, n_shapes: int,
                  H: int, W: int) -> list[tuple[int, int]]:
    """Aperture shapes to price this step.

    Three families, because the useful aperture is not always the size of the hole:

      * the largest all-empty rectangle in the block and repeated **halvings** of it
        -- the classic collision-free fill;
      * repeated **doublings** of it, capped at the block's bounding box -- a
        deliberately oversized aperture that straddles already-filled sites and
        non-target gaps. It sweeps up hitchhikers and may collide, and that is the
        point: one wide sweep beats several narrow ones as soon as the collisions cost
        less than the move cost they save;
      * a fixed set of small apertures, so the ratio rule always has a cheap local
        alternative and the endgame stays cheap.
    """
    out: list[tuple[int, int]] = []

    def add(M: int, N: int) -> None:
        M, N = int(min(M, H)), int(min(N, W))
        if M >= 1 and N >= 1 and (M, N) not in out:
            out.append((M, N))

    M, N = max(1, eM), max(1, eN)
    for _ in range(max(1, n_shapes)):
        add(M, N)
        if M == 1 and N == 1:
            break
        if M >= N:
            M = max(1, M // 2)
        else:
            N = max(1, N // 2)

    M, N = max(1, eM), max(1, eN)
    for _ in range(max(1, n_shapes)):
        if M >= bM and N >= bN:
            break
        if N < bN:
            N = min(bN, N * 2)
        else:
            M = min(bM, M * 2)
        add(M, N)
    add(bM, bN)

    for (m, n) in _SMALL_SHAPES:
        add(m, n)
    return out


def net_fly(grid: Grid, target: Target, c_load: float = 10.0, c_move: float = 1.0,
            c_kill: float = 3.0, top_k: int = 6, n_shapes: int = 5, n_dst: int = 3,
            max_moves: int = 100_000) -> list[RectMove]:
    """Greedy planner: at each step, the move with the most target gain per unit cost.

    Parameters
    ----------
    grid, target : Grid, Target
    c_load, c_move, c_kill : float
        The cost weights net_fly plans with (see :mod:`aodplan.core.cost`).
    top_k, n_shapes, n_dst : int
        Search budget (see the module docstring).
    max_moves : int
        Safety limit on the number of moves.

    Returns
    -------
    list of RectMove
        A plan that fills the target. ``grid`` is not changed.
    """
    if not target.is_feasible(grid):
        raise ValueError(f"infeasible: {grid.n_atoms} < {target.n_required}")

    work = grid.copy()
    block = np.asarray(target.mask, dtype=bool)
    H, W = work.occ.shape
    brs, bcs = np.where(block)
    bM = int(brs.max() - brs.min() + 1)      # block bounding box: the largest
    bN = int(bcs.max() - bcs.min() + 1)      # aperture worth ever opening
    moves: list[RectMove] = []

    # Cheapest possible move: one axis, one site. Used to bound a candidate's score
    # before doing any work on it.
    min_cost = c_load + 2.0 * c_move

    def move_cost(mv: RectMove, lost: int) -> float:
        return (c_load + c_move * (abs(mv.dr) + abs(mv.dc) + mv.n_legs)
                + c_kill * lost)

    def nearest_single(empty_block):
        """Guaranteed-progress 1x1 fly: nearest donor outside the block."""
        er, ec = (int(v) for v in np.argwhere(empty_block)[0])
        donors = np.argwhere(work.occ & ~block)
        if len(donors) == 0:
            donors = np.argwhere(work.occ & ~empty_block)   # last resort: any atom
            if len(donors) == 0:
                return None
        d = np.abs(donors[:, 0] - er) + np.abs(donors[:, 1] - ec)
        sr, sc = donors[int(d.argmin())]
        return RectMove(int(sr), int(sc), 1, 1, er - int(sr), ec - int(sc))

    guard = 0
    while (block & ~work.occ).any() and guard < max_moves:
        guard += 1
        empty_block = block & ~work.occ
        occ_f = work.occ.astype(float)
        occ_block_f = (work.occ & block).astype(float)
        empty_block_f = empty_block.astype(float)
        corr = _Correlator(occ_f)

        _, _, _, eM, eN = largest_true_rectangle(empty_block)
        shapes = _shape_ladder(eM, eN, bM, bN, n_shapes, H, W)

        # --- enumerate (shape, destination) pairs with an admissible score bound ---
        # A move into a window can gain at most as many block sites as the window has
        # holes, and can cost no less than `min_cost`, so holes/min_cost bounds its
        # score. Sorting by that bound lets the loop stop as soon as the bound falls
        # below the best verified score -- which is most of the endgame.
        #
        # Destinations are RANKED by holes minus the block atoms already sitting in the
        # window, because the landing comb sweeps those away: a window that is half
        # full is worth much less than its hole count suggests.
        per_shape: dict[tuple[int, int], dict] = {}
        pairs: list[tuple[float, int, int, int, int]] = []
        for (M, N) in shapes:
            holes = _box_sum(empty_block_f, M, N)
            if holes.size == 0:
                continue
            occ_blk_box = _box_sum(occ_block_f, M, N)
            per_shape[(M, N)] = {
                "holes": holes,
                # doubles as (a) block atoms lifted OUT of a source window and
                # (b) block atoms swept clean under a landing window
                "occ_blk_box": occ_blk_box,
                "occ_box": _box_sum(occ_f, M, N),         # atoms the aperture lifts
                "blk_box": _box_sum(block.astype(float), M, N),
            }
            potential = holes - occ_blk_box
            n_take = int(min(n_dst, potential.size))
            # stable sort: ties go to the lowest index on every machine
            for didx in np.argsort(-potential.ravel(), kind="stable")[:n_take]:
                er, ec = (int(v) for v in np.unravel_index(didx, potential.shape))
                if potential[er, ec] > 0:
                    pairs.append((float(holes[er, ec]) / min_cost, M, N, er, ec))
        pairs.sort(key=lambda p: -p[0])

        best = None                                   # (score, gain, mv)
        for (bound, M, N, er, ec) in pairs:
            if best is not None and bound <= best[0]:
                break                                 # sorted: nothing left can win
            cache = per_shape[(M, N)]
            win = (slice(er, er + M), slice(ec, ec + N))
            k_hole = empty_block_f[win]
            delivered = corr(k_hole)
            if delivered.size == 0:
                continue
            if cache["blk_box"][er, ec] == M * N:
                # The window lies wholly inside the block, so every destination cell is
                # a block cell: hole + occupied == the whole window. Then
                # delivered + collided == (atoms the aperture lifts), which the
                # summed-area table already knows -- one correlation for free.
                collided = cache["occ_box"] - delivered
            else:
                collided = corr(occ_f[win])

            # Residents under the landing window are destroyed whatever arrives, so
            # both terms are CONSTANT across source positions: `swept_blk` block sites
            # lost, `swept_any` atoms killed. `collided` counts the carriers that die
            # alongside them. (Exact when source and destination windows do not
            # overlap; the exact verification below fixes the overlapping case.)
            swept_any = float(cache["occ_box"][er, ec])
            swept_blk = float(cache["occ_blk_box"][er, ec])

            rows, cols = np.indices(delivered.shape)
            dr = er - rows
            dc = ec - cols
            dist = (np.abs(dr) + np.abs(dc)
                    + (dr != 0).astype(int) + (dc != 0).astype(int))
            approx_gain = delivered - swept_blk - cache["occ_blk_box"]
            cost = c_load + c_move * dist + c_kill * (collided + swept_any)
            score = np.where(approx_gain > 0, approx_gain / cost, -np.inf)
            score[(dr == 0) & (dc == 0)] = -np.inf     # the identity move

            k = int(min(top_k, score.size))
            for idx in np.argsort(-score.ravel(), kind="stable")[:k]:
                a, b = (int(v) for v in np.unravel_index(idx, score.shape))
                if not np.isfinite(score[a, b]):
                    continue
                # Shrink-wrap to the atoms actually being carried. Empty border
                # tweezers deliver nothing and destroy whatever they land on, so
                # trimming is free and stops one-atom full-row apertures.
                mv = trim_to_carried(work, RectMove(a, b, M, N, er - a, ec - b))
                gain = target_gain(work, mv, block)
                if gain <= 0:
                    continue
                s = gain / move_cost(mv, move_outcome(work, mv).lost)
                if best is None or s > best[0]:
                    best = (s, gain, mv)

        if best is not None:
            apply_move(work, best[2])
            moves.append(best[2])
            continue

        mv = nearest_single(empty_block)               # fallback: always progresses
        if mv is None or target_gain(work, mv, block) <= 0:
            break
        apply_move(work, mv)
        moves.append(mv)

    return moves

"""A move-by-move CNN policy: imitate any planner one move at a time.

Greedy planners such as `net_fly` decide each move from the current array alone, so
the natural thing to learn is that decision: state in, next move out. The network
is the same FPGA-style fully convolutional net as the matching CNN, with a 5-channel
head read per site:

    channel 0      anchor score: is this site the top-left corner of the next move's
                   source window?
    channels 1-2   the window's size (M, N), divided by SIZE_SCALE
    channels 3-4   the shift (dr, dc), divided by SHIFT_SCALE

Planning runs the network once per move: take the highest-scoring anchors, read the
move at each, trim it to the atoms it would carry, and execute the first one that
gains target sites (a one-atom fallback move guarantees progress). One forward pass
per move gives a fixed latency per move on an FPGA.

Training data comes from any planner: `planner_traces` replays its plan and records
(state, move) pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np

from ..core.cost import move_distance
from ..core.grid import Grid
from ..core.moves import RectMove, legalize
from ..core.physics import apply_move, move_outcome, target_gain, trim_to_carried
from ..core.target import Target
from ..planners.base import Planner, get_planner
from ..planners.rect_fly import _nearest_single
from .data import encode, random_task
from .infer import CNN

__all__ = ["SIZE_SCALE", "SHIFT_SCALE", "MoveExample", "planner_traces", "make_policy_dataset",
           "train_policy", "CNNPolicyPlanner", "pretrained_policy", "PRETRAINED_POLICY"]

SIZE_SCALE = 8.0
SHIFT_SCALE = 16.0
PRETRAINED_POLICY = "policy_c32.npz"


@dataclass
class MoveExample:
    """One state and the move the teacher made from it."""

    x: np.ndarray          # (2, H, W) [atoms, target]
    anchor: tuple          # (r0, c0)
    params: np.ndarray     # (4,) M, N, dr, dc


def planner_traces(grid: Grid, target: Target, planner) -> list[tuple[np.ndarray, RectMove]]:
    """(occupancy before the move, move) for every move of the planner's plan."""
    p = get_planner(planner) if isinstance(planner, str) else planner
    work = grid.copy()
    out = []
    for mv in legalize(p.solve(grid, target)):
        out.append((work.occ.copy(), mv))
        apply_move(work, mv)
    return out


def make_policy_dataset(n_instances: int, teacher="net_fly", seed: int = 0,
                        **task_kw) -> list[MoveExample]:
    """Move examples from `n_instances` random tasks solved by `teacher`."""
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(n_instances):
        grid, target = random_task(rng, **task_kw)
        for occ, mv in planner_traces(grid, target, teacher):
            x = np.stack([occ, target.mask]).astype(np.float32)
            data.append(MoveExample(x, (mv.r0, mv.c0),
                                    np.array([mv.M, mv.N, mv.dr, mv.dc], np.float32)))
    return data


def train_policy(model, examples: list[MoveExample], epochs: int = 20, batch_size: int = 32,
                 lr: float = 2e-3, seed: int = 0, w_params: float = 1.0, device=None,
                 verbose: bool = True):
    """Fit a policy network (from `net.build_model(out_channels=5)`).

    Loss: cross entropy of the anchor over all sites of each array, plus smooth-L1
    on the scaled move parameters at the true anchor. Returns per-epoch losses.
    """
    import time

    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(examples) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scale = torch.tensor([SIZE_SCALE, SIZE_SCALE, SHIFT_SCALE, SHIFT_SCALE], device=device)
    area = np.array([e.x.shape[1] * e.x.shape[2] for e in examples], float)
    history = []
    model.train()
    for ep in range(epochs):
        t0, total = time.time(), 0.0
        order = np.argsort(area * rng.uniform(0.9, 1.1, len(area)))
        batches = [order[k:k + batch_size] for k in range(0, len(order), batch_size)]
        for bi in rng.permutation(len(batches)):
            batch = [examples[i] for i in batches[bi]]
            H = max(e.x.shape[1] for e in batch)
            W = max(e.x.shape[2] for e in batch)
            x = np.zeros((len(batch), 2, H, W), np.float32)
            valid = np.zeros((len(batch), H, W), bool)
            for i, e in enumerate(batch):
                h, w = e.x.shape[1:]
                x[i, :, :h, :w] = e.x
                valid[i, :h, :w] = True
            x = torch.from_numpy(x).to(device)
            valid = torch.from_numpy(valid).to(device)
            ar = torch.tensor([int(e.anchor[0]) for e in batch], dtype=torch.long, device=device)
            ac = torch.tensor([int(e.anchor[1]) for e in batch], dtype=torch.long, device=device)
            target = torch.from_numpy(np.stack([e.params for e in batch])).to(device)
            out = model(x)
            logits = out[:, 0].masked_fill(~valid, -1e9).flatten(1)
            l_anchor = torch.nn.functional.cross_entropy(logits, ar * W + ac)
            pred = out[torch.arange(len(batch), device=device), 1:, ar, ac]
            l_params = torch.nn.functional.smooth_l1_loss(pred, target / scale, beta=0.05)
            loss = l_anchor + w_params * l_params
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(batch)
        history.append(total / len(examples))
        if verbose:
            print(f"epoch {ep + 1:3d}  loss {history[-1]:.4f}  ({time.time() - t0:.1f} s)",
                  flush=True)
    model.eval()
    model.to("cpu")
    return history


def pretrained_policy(name: str = PRETRAINED_POLICY) -> CNN:
    """The policy weights shipped with the package."""
    path = resources.files("aodplan.cnn") / "weights" / name
    with resources.as_file(path) as p:
        return CNN.load(p)


def _read_move(out, r, c, shape):
    H, W = shape
    M = int(np.clip(np.rint(out[1, r, c] * SIZE_SCALE), 1, H - r))
    N = int(np.clip(np.rint(out[2, r, c] * SIZE_SCALE), 1, W - c))
    dr = int(np.rint(out[3, r, c] * SHIFT_SCALE))
    dc = int(np.rint(out[4, r, c] * SHIFT_SCALE))
    return RectMove(r, c, M, N, dr, dc) if (dr or dc) else None


class CNNPolicyPlanner(Planner):
    """Plan with the move-policy CNN, one forward pass per move.

    model     : a policy `CNN` (default: the pretrained weights).
    int8      : run the integer datapath.
    top_k     : anchors read per step.
    select    : "best" scores each candidate like net_fly (target sites gained per
                unit of move cost, with `weights`) and takes the best; "first" takes
                the highest-scoring anchor that gains anything.
    lossless  : skip candidates that would lose atoms (collisions, evictions,
                atoms carried off the array). The network's proposals are noisier
                than its teacher's, and under the physics a lost atom usually costs
                an extra round.
    max_moves : safety limit (default: 4 x the number of target sites).
    """

    name = "cnn_policy"
    kind = "rect"
    description = "Move-by-move CNN policy imitating a planner (one forward pass per move)"

    def __init__(self, model: CNN | None = None, int8: bool = False, top_k: int = 16,
                 select: str = "best", max_moves: int | None = None, weights=None,
                 lossless: bool = True):
        from ..core.cost import CostWeights

        self.model = model if model is not None else pretrained_policy()
        self.int8, self.top_k, self.max_moves = int8, top_k, max_moves
        self.select = select
        self.lossless = lossless
        self.weights = weights or CostWeights(c_kill=3.0)
        self.fallbacks = 0
        self.passes = 0

    def plan(self, grid: Grid, target: Target) -> list[RectMove]:
        work = grid.copy()
        mask = target.mask
        limit = self.max_moves or 4 * int(mask.sum()) + 10
        moves: list[RectMove] = []
        self.fallbacks = self.passes = 0
        while len(moves) < limit:
            empty = mask & ~work.occ
            donors = work.occ & ~mask
            if not empty.any() or not donors.any():
                break
            out = self.model.raw(encode(work, target), int8=self.int8)
            self.passes += 1
            order = np.argsort(-out[0].ravel(), kind="stable")[: self.top_k]
            chosen, best = None, 0.0
            for idx in order:
                r, c = divmod(int(idx), work.occ.shape[1])
                mv = _read_move(out, r, c, work.occ.shape)
                if mv is None or not work.occ[r:r + mv.M, c:c + mv.N].any():
                    continue
                mv = trim_to_carried(work, mv)
                gain = target_gain(work, mv, mask)
                if gain <= 0:
                    continue
                lost = move_outcome(work, mv).lost
                if self.lossless and lost:
                    continue
                if self.select == "first":
                    chosen = mv
                    break
                w = self.weights
                score = gain / (w.c_load + w.c_move * move_distance(mv) + w.c_kill * lost)
                if score > best:
                    chosen, best = mv, score
            if chosen is None:
                chosen = _nearest_single(work.occ, empty, donors)
                self.fallbacks += 1
                if chosen is None:
                    break
            apply_move(work, chosen)
            moves.append(chosen)
        return moves

"""The assignment CNN in PyTorch, for training only.

Architecture (everything an FPGA likes, nothing it doesn't):

    stem   3x3 conv, 2 -> C channels, ReLU
    blocks for each dilation d: x = ReLU(x + conv3x3_d(ReLU(conv3x3_d(x))))
    head   1x1 conv, C -> 3 channels: [row shift, column shift, used logit]

All layers are stride 1 with "same" padding, so the output has the size of the
input and the same weights run on any array size. There is no pooling, no batch
normalisation and no fully connected layer. Dilated convolutions (gaps of d sites
between the kernel taps) let a few layers see far: with dilations 1, 2, 4, 8 each
output site sees a 63 x 63 window.

Training needs `pip install torch`. Inference does not: `export_weights` writes
plain numpy arrays that `aodplan.cnn.infer` runs.
"""

from __future__ import annotations

import time

import numpy as np

from .data import DISP_SCALE, Example

__all__ = ["build_model", "train", "export_weights"]


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("training the CNN needs PyTorch: pip install torch") from e
    return torch


def build_model(channels: int = 32, dilations=(1, 2, 4, 8), out_channels: int = 3):
    """A fresh CNN (a torch.nn.Module): the assignment network by default, or any
    other per-site head with `out_channels` outputs (the move policy uses 5)."""
    torch = _torch()
    nn = torch.nn

    class AssignNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.dilations = tuple(int(d) for d in dilations)
            self.stem = nn.Conv2d(2, channels, 3, padding=1)
            self.blocks = nn.ModuleList()
            for d in self.dilations:
                self.blocks.append(nn.ModuleList([
                    nn.Conv2d(channels, channels, 3, padding=d, dilation=d),
                    nn.Conv2d(channels, channels, 3, padding=d, dilation=d),
                ]))
            self.head = nn.Conv2d(channels, out_channels, 1)

        def forward(self, x):
            x = torch.relu(self.stem(x))
            for a, b in self.blocks:
                x = torch.relu(x + b(torch.relu(a(x))))
            return self.head(x)

    return AssignNet()


def _batch(examples: list[Example], torch):
    """Pad a list of examples to one tensor batch (padding carries no labels)."""
    H = max(e.x.shape[1] for e in examples)
    W = max(e.x.shape[2] for e in examples)
    n = len(examples)
    x = np.zeros((n, 2, H, W), np.float32)
    disp = np.zeros((n, 2, H, W), np.float32)
    used = np.zeros((n, H, W), np.float32)
    donor = np.zeros((n, H, W), np.float32)
    for i, e in enumerate(examples):
        h, w = e.x.shape[1:]
        x[i, :, :h, :w] = e.x
        disp[i, :, :h, :w] = e.disp / DISP_SCALE
        used[i, :h, :w] = e.used
        donor[i, :h, :w] = e.donor
    return [torch.from_numpy(a) for a in (x, disp, used, donor)]


def _size_batches(examples, batch_size, rng):
    """Batches of similar-sized examples (less padding), in random order."""
    area = np.array([e.x.shape[1] * e.x.shape[2] for e in examples], float)
    order = np.argsort(area * rng.uniform(0.9, 1.1, len(area)))
    batches = [order[k:k + batch_size] for k in range(0, len(order), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def train(model, examples: list[Example], epochs: int = 20, batch_size: int = 16,
          lr: float = 2e-3, seed: int = 0, w_used: float = 1.0, verbose: bool = True):
    """Fit the model to labelled examples. Returns the loss of each epoch.

    Loss: smooth-L1 on the displacement of used donor atoms, plus binary cross
    entropy on "used" for all donor atoms.
    """
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(examples) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    history = []
    model.train()
    for ep in range(epochs):
        t0, total, count = time.time(), 0.0, 0
        for idx in _size_batches(examples, batch_size, rng):
            x, disp, used, donor = _batch([examples[i] for i in idx], torch)
            out = model(x)
            m = used.unsqueeze(1)
            l_disp = (torch.nn.functional.smooth_l1_loss(out[:, :2], disp, reduction="none",
                                                         beta=0.1) * m).sum() / m.sum().clamp(min=1)
            l_used = (bce(out[:, 2], used) * donor).sum() / donor.sum().clamp(min=1)
            loss = l_disp + w_used * l_used
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(x)
            count += len(x)
        history.append(total / count)
        if verbose:
            print(f"epoch {ep + 1:3d}  loss {history[-1]:.4f}  ({time.time() - t0:.1f} s)",
                  flush=True)
    model.eval()
    return history


def export_weights(model) -> dict:
    """Plain numpy weights for `aodplan.cnn.infer.CNN`."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    out = {"dilations": np.array(model.dilations, dtype=np.int32),
           "stem_w": sd["stem.weight"], "stem_b": sd["stem.bias"],
           "head_w": sd["head.weight"], "head_b": sd["head.bias"]}
    for i in range(len(model.dilations)):
        for j in range(2):
            out[f"block{i}_{j}_w"] = sd[f"blocks.{i}.{j}.weight"]
            out[f"block{i}_{j}_b"] = sd[f"blocks.{i}.{j}.bias"]
    return out

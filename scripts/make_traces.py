"""Generate move-policy training data from any planner, in parallel shards.

    python scripts/make_traces.py --teacher net_fly --instances 50000 \
        --size 16 48 --load 0.5 0.7 --workers 32 --out data/net_fly

Each shard is an .npz with the states (packed bits), the move labels and the array
shapes; `load_traces` reads a directory of shards back into `MoveExample`s.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _shard(args):
    teacher, n, seed, size, load, out = args
    from aodplan.cnn.policy import make_policy_dataset

    data = make_policy_dataset(n, teacher=teacher, seed=seed, size=tuple(size), load=tuple(load))
    shapes = np.array([e.x.shape[1:] for e in data], np.int32)
    bits = [np.packbits(e.x.astype(bool).ravel()) for e in data]
    np.savez_compressed(out, shapes=shapes, anchors=np.array([e.anchor for e in data], np.int32),
                        params=np.stack([e.params for e in data]),
                        offsets=np.cumsum([0] + [len(b) for b in bits]),
                        bits=np.concatenate(bits))
    return len(data)


def load_traces(directory):
    """All shards of a directory as a list of MoveExample."""
    from aodplan.cnn.policy import MoveExample

    out = []
    for f in sorted(Path(directory).glob("shard_*.npz")):
        d = np.load(f)
        for i, (h, w) in enumerate(d["shapes"]):
            raw = d["bits"][d["offsets"][i]:d["offsets"][i + 1]]
            x = np.unpackbits(raw)[: 2 * h * w].reshape(2, h, w).astype(np.float32)
            out.append(MoveExample(x, tuple(d["anchors"][i]), d["params"][i]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", default="net_fly")
    ap.add_argument("--instances", type=int, default=1000)
    ap.add_argument("--per-shard", type=int, default=200)
    ap.add_argument("--size", type=int, nargs=2, default=[10, 20])
    ap.add_argument("--load", type=float, nargs=2, default=[0.5, 0.7])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_shards = int(np.ceil(a.instances / a.per_shard))
    jobs = [(a.teacher, min(a.per_shard, a.instances - k * a.per_shard), a.seed * 100_003 + k,
             a.size, a.load, out / f"shard_{k:05d}.npz") for k in range(n_shards)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        total = sum(ex.map(_shard, jobs))
    (out / "meta.json").write_text(json.dumps(vars(a) | {"examples": total}, default=str))
    print(f"{total} examples in {n_shards} shards, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

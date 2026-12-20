"""Train the move-policy CNN on trace shards (uses a GPU when one is available).

    python scripts/train_policy.py --data data/net_fly --channels 32 --epochs 30 \
        --out runs/policy_c32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def main():
    from make_traces import load_traces

    from aodplan.cnn import CNN
    from aodplan.cnn.net import build_model, export_weights
    from aodplan.cnn.policy import train_policy

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load_traces(a.data)
    print(f"{len(data)} examples")
    model = build_model(a.channels, tuple(a.dilations), out_channels=5)
    history = train_policy(model, data, epochs=a.epochs, batch_size=a.batch, lr=a.lr, seed=a.seed)
    net = CNN(export_weights(model))
    rng = np.random.default_rng(a.seed)
    net.calibrate([data[i].x for i in rng.choice(len(data), min(32, len(data)), replace=False)])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    net.save(out / "policy.npz")
    net.export_int8(out / "policy_int8.npz")
    (out / "train.json").write_text(json.dumps(vars(a) | {"loss": history}))
    print(f"saved {out / 'policy.npz'}")


if __name__ == "__main__":
    main()

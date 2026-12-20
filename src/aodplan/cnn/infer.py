"""Run the assignment CNN with numpy, in floating point or in int8.

The int8 path does what an FPGA does: weights are 8-bit integers (one scale per
output channel), activations are 8-bit unsigned integers (one scale per layer, set
from calibration data), and every convolution is an integer multiply-accumulate
into a 32-bit sum. The only non-integer step is rescaling the sum to the next
layer's scale, a multiplication by a constant that hardware does in fixed point.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import DISP_SCALE

__all__ = ["CNN", "conv2d"]


def conv2d(x: np.ndarray, w: np.ndarray, dilation: int = 1, acc_dtype=np.float32):
    """'Same' 2D convolution of x (C, H, W) with w (O, C, k, k), stride 1."""
    n_out, _, k, _ = w.shape
    pad = dilation * (k // 2)
    _, H, W = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    out = np.zeros((n_out, H, W), dtype=acc_dtype)
    wa = w.astype(acc_dtype)
    xa = xp.astype(acc_dtype)
    for i in range(k):
        for j in range(k):
            tap = xa[:, i * dilation:i * dilation + H, j * dilation:j * dilation + W]
            out += np.tensordot(wa[:, :, i, j], tap, axes=(1, 0))
    return out


def _quant_weight(w):
    """Per-output-channel symmetric int8."""
    scale = np.abs(w).reshape(len(w), -1).max(1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale[:, None, None, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


@dataclass
class CNN:
    """The trained network as plain arrays.

    weights : dict from `net.export_weights` (or `CNN.load`).
    meta    : free-form facts saved with the weights (for a move policy: the teacher
              and how candidate moves are scored; see `cnn.policy`).
    """

    weights: dict
    act_scale: dict = field(default_factory=dict)   # filled by `calibrate`
    meta: dict = field(default_factory=dict)

    # ---- construction -----------------------------------------------------

    @classmethod
    def load(cls, path) -> CNN:
        import json

        data = np.load(path)
        w = {k: data[k] for k in data.files if not k.startswith(("act_", "meta_json"))}
        a = {k[4:]: float(data[k]) for k in data.files if k.startswith("act_")}
        meta = json.loads(str(data["meta_json"])) if "meta_json" in data.files else {}
        return cls(w, a, meta)

    def save(self, path) -> None:
        import json

        extra = {f"act_{k}": np.float32(v) for k, v in self.act_scale.items()}
        if self.meta:
            extra["meta_json"] = np.array(json.dumps(self.meta))
        np.savez_compressed(path, **self.weights, **extra)

    @property
    def dilations(self) -> list[int]:
        return [int(d) for d in self.weights["dilations"]]

    def layers(self):
        """(name, weight, bias, dilation) of every convolution, in order."""
        w = self.weights
        yield "stem", w["stem_w"], w["stem_b"], 1
        for i, d in enumerate(self.dilations):
            for j in range(2):
                yield f"block{i}_{j}", w[f"block{i}_{j}_w"], w[f"block{i}_{j}_b"], d
        yield "head", w["head_w"], w["head_b"], 1

    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for _, w, b, _ in self.layers()))

    @property
    def macs_per_site(self) -> int:
        """Multiply-accumulates per array site for one forward pass."""
        return int(sum(w.size for _, w, _, _ in self.layers()))

    @property
    def receptive_field(self) -> int:
        """Width (in sites) of the window each output site sees."""
        return 1 + sum(d * (w.shape[-1] - 1) for _, w, _, d in self.layers())

    # ---- float forward ------------------------------------------------------

    def _forward(self, x, record=None):
        w = self.weights
        h = np.maximum(conv2d(x, w["stem_w"], 1) + w["stem_b"][:, None, None], 0)
        if record is not None:
            record["stem"] = h.max()
        for i, d in enumerate(self.dilations):
            a = np.maximum(conv2d(h, w[f"block{i}_0_w"], d) + w[f"block{i}_0_b"][:, None, None], 0)
            b = conv2d(a, w[f"block{i}_1_w"], d) + w[f"block{i}_1_b"][:, None, None]
            h = np.maximum(h + b, 0)
            if record is not None:
                record[f"block{i}_0"] = a.max()
                record[f"block{i}_1"] = h.max()
        return conv2d(h, w["head_w"], 1) + w["head_b"][:, None, None]

    def raw(self, x: np.ndarray, int8: bool = False) -> np.ndarray:
        """Unscaled network output (C, H, W)."""
        return self._forward_int8(x) if int8 else self._forward(x.astype(np.float32))

    def forward(self, x: np.ndarray, int8: bool = False) -> np.ndarray:
        """Raw output (3, H, W): [row shift, column shift, used logit].

        Shifts are in sites. With int8=True the integer datapath is used (call
        `calibrate` first).
        """
        out = self._forward_int8(x) if int8 else self._forward(x.astype(np.float32))
        out = out.copy()
        out[:2] *= DISP_SCALE
        return out

    # ---- int8 ---------------------------------------------------------------

    def calibrate(self, inputs) -> None:
        """Set the activation scales from the largest values seen on `inputs`."""
        peak: dict = {}
        for x in inputs:
            rec: dict = {}
            self._forward(x.astype(np.float32), rec)
            for k, v in rec.items():
                peak[k] = max(peak.get(k, 0.0), float(v))
        self.act_scale = {k: max(v, 1e-6) / 255.0 for k, v in peak.items()}

    def _qconv(self, xq, x_scale, w, b, d):
        """Integer conv: int8 weights x uint8 activations -> int32, then rescale."""
        wq, ws = _quant_weight(w)
        acc = conv2d(xq.astype(np.int32), wq.astype(np.int32), d, acc_dtype=np.int32)
        return acc * (ws * x_scale)[:, None, None] + b[:, None, None]

    @staticmethod
    def _requant(h, scale):
        return np.clip(np.round(h / scale), 0, 255).astype(np.uint8)

    def _forward_int8(self, x):
        if not self.act_scale:
            raise RuntimeError("call calibrate() before running in int8")
        s, w = self.act_scale, self.weights
        xq = x.astype(np.uint8)  # the input is 0/1: exact, scale 1
        h = np.maximum(self._qconv(xq, 1.0, w["stem_w"], w["stem_b"], 1), 0)
        hq, hs = self._requant(h, s["stem"]), s["stem"]
        for i, d in enumerate(self.dilations):
            a = np.maximum(self._qconv(hq, hs, w[f"block{i}_0_w"], w[f"block{i}_0_b"], d), 0)
            aq, as_ = self._requant(a, s[f"block{i}_0"]), s[f"block{i}_0"]
            b = self._qconv(aq, as_, w[f"block{i}_1_w"], w[f"block{i}_1_b"], d)
            h = np.maximum(hq * hs + b, 0)
            hq, hs = self._requant(h, s[f"block{i}_1"]), s[f"block{i}_1"]
        return self._qconv(hq, hs, w["head_w"], w["head_b"], 1)

    def export_int8(self, path) -> None:
        """Write the integer weights, weight scales and activation scales (.npz).

        This is the layout an HLS or HDL implementation reads: for each layer the
        int8 kernel (O, C, k, k), the per-channel weight scale, the float bias and
        the dilation, plus the activation scale after each layer.
        """
        if not self.act_scale:
            raise RuntimeError("call calibrate() first")
        out = {}
        for name, w, b, d in self.layers():
            q, ws = _quant_weight(w)
            out[f"{name}_w_int8"] = q
            out[f"{name}_w_scale"] = ws
            out[f"{name}_bias"] = b.astype(np.float32)
            out[f"{name}_dilation"] = np.int32(d)
        for k, v in self.act_scale.items():
            out[f"{k}_act_scale"] = np.float32(v)
        np.savez_compressed(path, **out)

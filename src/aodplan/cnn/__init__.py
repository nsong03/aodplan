"""A small convolutional network that predicts the atom-to-site matching.

Built for an FPGA: 3x3 convolutions, ReLU and a 1x1 head, all stride 1, so the same
weights slide over an array of any size and the latency is fixed. Inference runs in
numpy, in floating point or with the int8 integer datapath; training needs PyTorch
(`pip install aodplan[cnn]`).

    from aodplan.cnn import CNNPlanner
    moves = CNNPlanner().solve(grid, target)

See Tutorial 8.
"""

from .data import (
    DISP_SCALE,
    Example,
    encode,
    make_dataset,
    make_example,
    random_task,
    straight_matching,
)
from .decode import DecodeStats, decode
from .infer import CNN, conv2d
from .planner import CNNPlanner, pretrained, teacher_plan

__all__ = [
    "DISP_SCALE", "Example", "encode", "make_dataset", "make_example", "random_task",
    "straight_matching", "DecodeStats", "decode", "CNN", "conv2d", "CNNPlanner",
    "pretrained", "teacher_plan",
]

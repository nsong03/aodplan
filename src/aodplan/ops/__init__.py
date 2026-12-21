"""Operation: a running error-corrected machine that replaces lost atoms in real time.

The Preparation benchmark (`aodplan.benchmark`, `aodplan.env`) asks how fast an
array can be filled. Operation asks what happens next: an error-corrected
computation runs round after round, atoms are lost as it goes, and the planner has a
fraction of a millisecond after each round to move spares into the holes and keep the
supply near the qubits.

    from aodplan import ops
    m = ops.Machine()                                  # 10,000 sites, 12 patches at d = 11
    r = m.run("refill_lines", rounds=2000, warmup=200)
    r.summary()["tts_s"]                               # expected time to a correct answer

See docs/operation.md for the model and the parameters, and tutorials 17-19.
"""

from .benchmark import OPERATIONAL_TASKS, OperationalBenchmark, OperationalTask
from .engine import Machine, OperationalPlanner, OpView, RunResult
from .layout import ANCILLA, DATA, EMPTY, LANE, LOADING, RESERVOIR, SLOT_NAMES, MachineLayout, Patch
from .moves import GridMove, MoveResult, apply_grid_move
from .params import PROJECTED, TODAY, CodeModel, MachineParams
from .planners import (
                     Budget,
                     IdlePlanner,
                     LineRefill,
                     NearestRefill,
                     StagedPlanner,
                     available_op_planners,
                     get_op_planner,
                     register_op_planner,
)
from .relay import RelayPlanner, spare_values
from .transport import TransportTable, default_table
from .workload import ShorWorkload, shor_resources

__all__ = ["Machine", "OperationalPlanner", "OpView", "RunResult", "MachineLayout", "Patch",
           "EMPTY", "DATA", "ANCILLA", "LANE", "RESERVOIR", "LOADING", "SLOT_NAMES",
           "GridMove", "MoveResult", "apply_grid_move", "MachineParams", "TODAY", "PROJECTED",
           "CodeModel", "TransportTable", "default_table", "ShorWorkload", "shor_resources",
           "Budget", "IdlePlanner", "NearestRefill", "LineRefill", "StagedPlanner",
           "RelayPlanner", "spare_values",
           "register_op_planner", "get_op_planner", "available_op_planners",
           "OperationalTask", "OperationalBenchmark", "OPERATIONAL_TASKS"]

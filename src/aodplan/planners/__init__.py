"""Built-in planners and the planner interface.

=====================  ======  ===================================================
name                   emits   idea
=====================  ======  ===================================================
``net_fly``            rect    best target gain per unit cost; lossy moves allowed
``flow_fly``           rect    best drop in the estimated work left per unit cost
``rect_fly_hybrid``    rect    largest solid block into the largest hole
``rect_fly_fast``      rect    the same, from two quick rectangle scans
``assignment``         line    Hungarian assignment, routed as L-paths, batched
``compression``        line    compress columns, then rows, then gather
``psca``               line    parallel sort-and-compression
``parallel_sweep``     line    synchronised single-step sweeps
``wang2023_tetris``    line    Tetris-style row sorting
``zhang2025_pcfa``     line    PCFA-style column fill (square targets only)
``li2025_ppm``         line    PPM-style matching with parallel moves
=====================  ======  ===================================================

"line" planners think in idealized line moves; :meth:`Planner.solve` turns their
output into hardware moves. Sources are listed in ``docs/planners.md``.
"""

from .assignment import solve_batched as _assignment
from .base import (
    FunctionPlanner,
    Planner,
    available_planners,
    get_planner,
    parse_spec,
    planner_info,
    register_planner,
)
from .check import check_planner
from .compression import compress_solve_batched as _compression
from .flow_fly import flow_fly
from .literature import li2025_ppm_batched as _li2025_ppm
from .literature import wang2023_tetris_batched as _wang2023_tetris
from .literature import zhang2025_pcfa_batched as _zhang2025_pcfa
from .net_fly import net_fly
from .parallel_sweep import parallel_sweep_solve_batched as _parallel_sweep
from .psca import psca_solve_batched as _psca
from .rect_fly import rect_fly_fast, rect_fly_hybrid

__all__ = ["Planner", "FunctionPlanner", "register_planner", "get_planner",
           "available_planners", "planner_info", "parse_spec", "check_planner", "net_fly",
           "flow_fly",
           "rect_fly_hybrid", "rect_fly_fast"]

_BUILTIN = [
    ("net_fly", net_fly, "rect",
     "Best target gain per unit cost each step; allows lossy moves."),
    ("flow_fly", flow_fly, "rect",
     "Best drop in the estimated work left per unit cost; slides holes toward the atoms."),
    ("rect_fly_hybrid", rect_fly_hybrid, "rect",
     "Largest solid block of atoms into the largest hole; never loses atoms."),
    ("rect_fly_fast", rect_fly_fast, "rect",
     "Like rect_fly_hybrid, but each move from two quick rectangle scans."),
    ("assignment", _assignment, "line",
     "Optimal atom-to-site assignment, routed as L-paths and batched."),
    ("compression", _compression, "line",
     "Compress columns, then rows, then gather leftovers (QRM-style)."),
    ("psca", _psca, "line",
     "Parallel sort-and-compression (Tian et al. 2023)."),
    ("parallel_sweep", _parallel_sweep, "line",
     "Synchronised single-step sweeps of many lines at once."),
    ("wang2023_tetris", _wang2023_tetris, "line",
     "Tetris-style row sorting (Wang et al. 2023)."),
    ("zhang2025_pcfa", _zhang2025_pcfa, "line",
     "PCFA-style column fill (Zhang et al. 2025); square top-left targets only."),
    ("li2025_ppm", _li2025_ppm, "line",
     "PPM-style matching with parallel moves (Li et al. 2025)."),
]

for _name, _fn, _kind, _desc in _BUILTIN:
    register_planner(_name, kind=_kind, description=_desc)(_fn)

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

Published algorithms added in 2.5 (one tweezer: :mod:`.single_tweezer`; several:
:mod:`.multi_tweezer`; the authors' own atommovr code: :mod:`.atommovr_adapter`):
``barredo2016``, ``ohl_de_mello2019``, ``schymik2020_compression``,
``schymik2020_lsap1``, ``schymik2020_lsap2``, ``sheng2021_asa``, ``sheng2021_hca``,
``elsabeh2023_aro``, ``endres2016``, ``ebadi2021``, ``cimring2023_redrec``,
``afiouni2025_bird``, ``zhu2024_pca``, ``savola2025_atlas``, ``sturm2026``,
``harle2026_parhungarian``, ``harle2026_parlbap``, ``vala2005_bc``,
``harle2026_genbalance``. :mod:`aodplan.scenarios` holds the scenario each was
designed for.

"line" planners think in idealized moves (line moves or parallel moves);
:meth:`Planner.solve` turns their output into hardware moves. Sources are listed
in ``docs/planners.md``.
"""

from . import atommovr_adapter as _am
from . import multi_tweezer as _mt
from . import single_tweezer as _st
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

__all__ = ["PUBLISHED", "Planner", "FunctionPlanner", "register_planner", "get_planner",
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
    # one tweezer
    ("barredo2016", _st.barredo2016, "rect",
     "Shortest-moves-first, blocked paths split (Barredo et al. 2016)."),
    ("ohl_de_mello2019", _st.ohl_de_mello2019, "rect",
     "Shortest-move heuristic with growing search distance (Ohl de Mello et al. 2019)."),
    ("schymik2020_compression", _st.schymik2020_compression, "rect",
     "Centre-out compression for compact targets (Schymik et al. 2020)."),
    ("schymik2020_lsap1", _st.schymik2020_lsap1, "rect",
     "Distance LSAP, split and merged (Schymik et al. 2020)."),
    ("schymik2020_lsap2", _st.schymik2020_lsap2, "rect",
     "Squared-distance LSAP, reordered (Schymik et al. 2020)."),
    ("sheng2021_asa", _st.sheng2021_asa, "rect",
     "Centre-out layers routed around obstacles (Sheng et al. 2021)."),
    ("sheng2021_hca", _st.sheng2021_hca, "rect",
     "Heuristic cluster algorithm (Sheng et al. 2021)."),
    ("elsabeh2023_aro", _st.elsabeh2023_aro, "rect",
     "Assignment, rerouting, ordering (El Sabeh et al. 2023)."),
    # several tweezers
    ("endres2016", _mt.endres2016, "line",
     "1D: all loaded tweezers slide together (Endres et al. 2016)."),
    ("ebadi2021", _mt.ebadi2021, "line",
     "Pre-sort columns, then parallel column scans (Ebadi et al. 2021)."),
    ("cimring2023_redrec", _mt.cimring2023_redrec, "line",
     "Redistribution-reconfiguration (Cimring et al. 2023)."),
    ("afiouni2025_bird", _mt.afiouni2025_bird, "line",
     "Bird: many-to-one column filling (Afiouni et al. 2025); centred block targets."),
    ("zhu2024_pca", _mt.zhu2024_pca, "line",
     "Parallel compression by layers (Zhu et al. 2024); rectangular targets."),
    ("savola2025_atlas", _mt.savola2025_atlas, "line",
     "ATLAS planning phase (Savola and Paler 2025); rectangular targets."),
    ("sturm2026", _mt.sturm2026, "line",
     "Alternating 1D row and column passes (Sturm et al. 2026)."),
    ("harle2026_parhungarian", _mt.harle2026_parhungarian, "line",
     "Hungarian matching, moves parallelized in rounds (Harle et al. 2026)."),
    ("harle2026_parlbap", _mt.harle2026_parlbap, "line",
     "Bottleneck assignment, moves parallelized in rounds (Harle et al. 2026)."),
    ("vala2005_bc", _am.vala2005_bc, "line",
     "Balance & Compact, atommovr's code (Vala et al. 2005); needs atommovr."),
    ("harle2026_genbalance", _am.harle2026_genbalance, "line",
     "Generalized Balance, atommovr's code (Harle et al. 2026); needs atommovr."),
]

for _name, _fn, _kind, _desc in _BUILTIN:
    register_planner(_name, kind=_kind, description=_desc)(_fn)

#: The published algorithms reimplemented in 2.5. Each is designed for its own
#: paper's scenario (``aodplan.scenarios``, Tutorial 21), and some handle only
#: that kind of target.
PUBLISHED = tuple(n for n, fn, _, _ in _BUILTIN
                  if fn.__module__.rsplit(".", 1)[-1]
                  in ("single_tweezer", "multi_tweezer", "atommovr_adapter"))

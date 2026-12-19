"""How long a move takes.

A move costs a fixed transfer time (pick-up plus put-down) and then, for each
straight leg of its L-path, the time to accelerate and decelerate over that leg at
a safe acceleration ``a``. Covering a distance ``d`` that way takes about
``sqrt(d / a)``. Each leg also travels an extra lattice spacing for the two
half-spacing hops out of and back into the lattice:

    t = t_transfer + sum over legs of sqrt((|leg| + half_hop) * pitch / a)

With the defaults (3 um pitch, 2750 m/s^2, 15 us transfer) a 10-site move takes
about 125 us, and a 1-site move about 62 us. Short moves are dominated by the
fixed part, which is why a few long moves beat many short ones.

Default values follow the zoned-architecture compiler numbers (ZAC, HPCA 2025),
with the acceleration bound from Bluvstein et al., Nature 604, 451 (2022).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .moves import RectMove

__all__ = ["Hardware", "leg_time", "move_time"]


@dataclass(frozen=True)
class Hardware:
    """Physical constants that set the time of a move.

    Attributes
    ----------
    lattice_pitch : float
        Distance between neighbouring sites [m].
    max_accel : float
        Largest acceleration that keeps atoms in their traps [m/s^2].
    t_transfer : float
        Pick-up plus put-down time per move [s].
    half_hop : float
        Extra distance per leg for the half-spacing hops out and back [sites].
    """

    lattice_pitch: float = 3.0e-6
    max_accel: float = 2750.0
    t_transfer: float = 15e-6
    half_hop: float = 1.0


DEFAULT_HARDWARE = Hardware()


def leg_time(sites: int, hw: Hardware = DEFAULT_HARDWARE) -> float:
    """Seconds to travel one straight leg of ``sites`` lattice spacings."""
    return math.sqrt((abs(sites) + hw.half_hop) * hw.lattice_pitch / hw.max_accel)


def move_time(mv: RectMove, hw: Hardware = DEFAULT_HARDWARE) -> float:
    """Seconds for one :class:`RectMove`: transfer time plus each leg."""
    return hw.t_transfer + sum(leg_time(d, hw) for d in (mv.dc, mv.dr) if d != 0)

"""RF waveforms for four AODs: 2D moves that stay in the focal plane.

Two counter-propagating pairs, (Ax, Bx) for x and (Ay, By) for y (`physics.FourAOD`;
Lu, Song et al., Optica Quantum 4, 241 (2026)). Only two rules are needed.

1. **Position is a frequency difference**: x = (wavelength F / v) (f_Bx - f_Ax).
2. **Keep every frequency sum constant.** The leftover lens is proportional to
   d(f_Ax + f_Bx)/dt, so sweep the two AODs of a pair in opposite directions, each by
   half of what a single AOD would need.

An array takes one tone on Ax and Ay, and one tone per column on Bx and per row on By.
With k = v / (wavelength F) (Hz per m), for an aperture whose column n starts at x_n
and moves by X(t), 0 -> D:

    f_Ax(t)   = f0       - (k / 2) (X(t) - D/2)
    f_Bx,n(t) = f0 + k x_n + (k / 2) (X(t) + D/2)

The difference is k (x_n + X(t)); the sum, 2 f0 + k (x_n + D/2), does not depend on t.
The D/2 centres the sweep of Ax on f0, because the first AODs have the narrow band.
The y pair is the same with rows. Phases follow in closed form (`AxisProgram`).

    prog = compile_move(move, path, FOUR_AOD_CONFIG)
    t, waves = prog.sample(625e6)        # {"Ax": ..., "Bx": ..., "Ay": ..., "By": ...}
    prog.tweezers(t[::1000])             # check: x, y, and focal shifts zx = zy = 0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..physics.params import FOUR_AOD_CONFIG, PhysicsConfig
from ..physics.trajectory import Path
from ..waveform import tone_phases
from .program import AxisProgram, MoveProgram, tone_grid

__all__ = ["FourAODProgram", "compile_four_aod"]


@dataclass
class FourAODProgram(MoveProgram):
    """One move on four AODs. `cols` and `rows` are the multi-tone AODs Bx and By (they
    set the shape of the aperture and its ghost tweezers); `ax` and `ay` are the
    single-tone AODs Ax and Ay."""

    ax: AxisProgram | None = None
    ay: AxisProgram | None = None

    @property
    def channels(self) -> dict[str, AxisProgram]:
        return {"Ax": self.ax, "Bx": self.cols, "Ay": self.ay, "By": self.rows}

    def tweezers(self, t, config: PhysicsConfig = FOUR_AOD_CONFIG) -> dict[str, np.ndarray]:
        """Tweezer positions and focal shifts from the four waveforms (Table I of Lu,
        Song et al.). See `MoveProgram.tweezers`."""
        aod = config.aod
        k = aod.meters_per_hz(config.tweezer.wavelength)
        lens = k * aod.focus_per_velocity
        t = np.atleast_1d(np.asarray(t, float))
        gain = 1.0 + aod.mismatch               # lens of the second pair over the first
        return {"x": k * (self.cols.frequencies(t) - self.ax.frequencies(t)),
                "y": k * (self.rows.frequencies(t) - self.ay.frequencies(t)),
                "zx": aod.lens_sign[0] * lens * (self.ax.chirp(t) + gain * self.cols.chirp(t)),
                "zy": aod.lens_sign[1] * lens * (self.ay.chirp(t) + gain * self.rows.chirp(t))}


def compile_four_aod(move, path: Path, config: PhysicsConfig = FOUR_AOD_CONFIG,
                     phase_rule: str = "schroeder") -> FourAODProgram:
    """The four waveforms of one rectangle move along `path`. Raises ValueError if the
    move is longer than the first AODs' band allows (`FourAOD.max_shift`)."""
    k = 1.0 / config.aod.meters_per_hz(config.tweezer.wavelength)
    xs, ys, way = tone_grid(move, path, config)
    first, second = [], []
    for pos, f0, w in ((xs, config.aod.center_frequency[0], way[:, 0]),
                       (ys, config.aod.center_frequency[1], way[:, 1])):
        span = w.max() - w.min()
        if 0.5 * k * span > config.aod.first_band * (1 + 1e-9):
            raise ValueError(
                f"a {span * 1e6:.0f} um move needs {0.5e-6 * k * span:.1f} MHz on the first AOD; "
                f"its band is {config.aod.first_band / 1e6:.1f} MHz")
        mid = 0.5 * (w.max() + w.min())
        common = dict(durations=path.durations.copy(), profile=path.profile)
        first.append(AxisProgram(base=np.array([f0 + 0.5 * k * mid]), phase=np.zeros(1),
                                 offsets=-0.5 * k * w, **common))
        second.append(AxisProgram(base=f0 + k * pos + 0.5 * k * mid,
                                  phase=tone_phases(len(pos), phase_rule),
                                  offsets=0.5 * k * w, **common))
    return FourAODProgram(cols=second[0], rows=second[1], duration=path.duration,
                          extra_tweezers=len(xs) * len(ys) - move.M * move.N,
                          ax=first[0], ay=first[1])

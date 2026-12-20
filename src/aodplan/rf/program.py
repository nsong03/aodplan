"""Compile a scheduled plan into RF tone programs: frequencies and phases only.

During a move every tone on an axis is swept by the same offset, so one axis of one
move is fully described by

    base frequencies f_k (one per tone: the aperture's columns or rows),
    start phases phi_k,
    the common offset trajectory: waypoints (in Hz) and segment durations,
      each segment a minimum-jerk sweep.

The instantaneous frequency and the phase of tone k follow in closed form:

    f_k(t)   = f_k + D(t),
    phi_k(t) = phi_k + 2 pi (f_k t + integral_0^t D),

with the integral of a minimum-jerk segment T (2.5 tau^4 - 3 tau^5 + tau^6). Storing
a few numbers per tone instead of sampled waveforms keeps a whole plan to kilobytes;
an AWG or FPGA synthesizes the samples from these numbers.

Positions map to frequencies as f = f_center + x / (wavelength F / v) per axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..physics.params import DEFAULT_CONFIG, PhysicsConfig
from ..physics.trajectory import Path, min_jerk
from ..waveform import tone_phases

__all__ = ["AxisProgram", "MoveProgram", "WaveformProgram", "compile_move", "compile_plan",
           "hz_per_site"]


def hz_per_site(config: PhysicsConfig = DEFAULT_CONFIG) -> float:
    """RF frequency step between neighbouring lattice sites."""
    return config.lattice.pitch / config.aod.meters_per_hz(config.tweezer.wavelength)


def _integral_s(tau):
    tau = np.clip(np.asarray(tau, float), 0.0, 1.0)
    return 2.5 * tau**4 - 3 * tau**5 + tau**6


@dataclass
class AxisProgram:
    """One axis of one move."""

    base: np.ndarray          # (n_tones,) start frequencies (Hz)
    phase: np.ndarray         # (n_tones,) start phases (rad)
    offsets: np.ndarray       # (K + 1,) common frequency offset at each waypoint (Hz)
    durations: np.ndarray     # (K,) segment durations (s)

    @property
    def n_tones(self) -> int:
        return len(self.base)

    def offset(self, t):
        """Common frequency offset D(t) (Hz)."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        tau = (t - edges[k]) / self.durations[k]
        d0, d1 = self.offsets[k], self.offsets[k + 1]
        return d0 + (d1 - d0) * min_jerk(tau)[0]

    def offset_integral(self, t):
        """Integral of D from 0 to t (Hz s)."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        d0, d1, T = self.offsets[:-1], self.offsets[1:], self.durations
        full = d0 * T + (d1 - d0) * T * 0.5  # integral of a whole segment
        before = np.concatenate([[0.0], np.cumsum(full)])[k]
        tau = (t - edges[k]) / T[k]
        return before + d0[k] * tau * T[k] + (d1[k] - d0[k]) * T[k] * _integral_s(tau)

    def frequencies(self, t) -> np.ndarray:
        """(len(t), n_tones) instantaneous frequencies."""
        return self.base[None, :] + np.atleast_1d(self.offset(t))[:, None]

    def phases(self, t) -> np.ndarray:
        """(len(t), n_tones) instantaneous phases (rad), continuous in t."""
        t = np.atleast_1d(np.asarray(t, float))
        return (self.phase[None, :]
                + 2 * np.pi * (self.base[None, :] * t[:, None]
                               + np.atleast_1d(self.offset_integral(t))[:, None]))


@dataclass
class MoveProgram:
    """Both axes of one move. `cols` drives the column (x) AOD, `rows` the row (y).

    extra_tweezers : tweezers the tone grid makes beyond the ones the move asked for.
                     Zero when the lattice is aligned with the AODs. In a rotated
                     lattice a row of N sites needs N tones on each axis, and their
                     product is N x N tweezers.
    """

    cols: AxisProgram
    rows: AxisProgram
    duration: float
    extra_tweezers: int = 0

    @property
    def n_numbers(self) -> int:
        """How many numbers this move's program stores."""
        return sum(2 * a.n_tones + len(a.offsets) + len(a.durations)
                   for a in (self.cols, self.rows))


@dataclass
class WaveformProgram:
    """A whole plan's RF program."""

    moves: list[MoveProgram] = field(default_factory=list)

    @property
    def n_numbers(self) -> int:
        return sum(m.n_numbers for m in self.moves)

    @property
    def nbytes(self) -> int:
        """Storage as float64."""
        return 8 * self.n_numbers

    def to_npz(self, path) -> None:
        """Flat arrays for an AWG or FPGA: one record per move and axis."""
        out = {}
        for i, m in enumerate(self.moves):
            for name, a in (("cols", m.cols), ("rows", m.rows)):
                out[f"m{i}_{name}_base"] = a.base
                out[f"m{i}_{name}_phase"] = a.phase
                out[f"m{i}_{name}_offsets"] = a.offsets
                out[f"m{i}_{name}_durations"] = a.durations
        np.savez_compressed(path, n_moves=len(self.moves), **out)


def compile_move(move, path: Path, config: PhysicsConfig = DEFAULT_CONFIG,
                 phase_rule: str = "schroeder") -> MoveProgram:
    """RF program of one rectangle move executed along `path`.

    Each tweezer of the aperture needs a tone at its x frequency on the column AOD
    and one at its y frequency on the row AOD; the AODs make every combination.
    """
    hz_per_m = 1.0 / config.aod.meters_per_hz(config.tweezer.wavelength)
    fc0, fr0 = config.aod.center_frequency
    ii, jj = np.mgrid[0:move.M, 0:move.N]
    sites = np.stack([move.r0 + ii.ravel(), move.c0 + jj.ravel()], 1)
    xy = config.lattice.to_xy(sites)
    xs = np.unique(np.round(xy[:, 0], 12))
    ys = np.unique(np.round(xy[:, 1], 12))
    way = config.lattice.to_xy(path.waypoints)
    way = way - way[0]
    axes = []
    for pos, base0, wp in ((xs, fc0, way[:, 0]), (ys, fr0, way[:, 1])):
        axes.append(AxisProgram(base=base0 + pos * hz_per_m,
                                phase=tone_phases(len(pos), phase_rule),
                                offsets=wp * hz_per_m,
                                durations=path.durations.copy()))
    extra = len(xs) * len(ys) - len(sites)
    return MoveProgram(axes[0], axes[1], path.duration, extra)


def compile_plan(scheduled, config: PhysicsConfig = DEFAULT_CONFIG,
                 phase_rule: str = "schroeder") -> WaveformProgram:
    """RF program of a list of `ScheduledMove` (see `aodplan.env.scheduler`)."""
    return WaveformProgram([compile_move(s.move, s.path, config, phase_rule) for s in scheduled])

"""Compile a scheduled plan into RF tone programs: frequencies and phases only.

During a move every tone on an axis is swept by the same offset, so one axis of one
move is fully described by

    base frequencies f_k (one per tone: the aperture's columns or rows),
    start phases phi_k,
    optional amplitudes a_k (equal when not set),
    the common offset trajectory: waypoints (in Hz) and segment durations,
      each segment a sweep along the path's ramp profile (minimum jerk by default).

The instantaneous frequency and the phase of tone k follow in closed form:

    f_k(t)   = f_k + D(t),
    phi_k(t) = phi_k + 2 pi (f_k t + integral_0^t D),

with the integral of a minimum-jerk segment T (2.5 tau^4 - 3 tau^5 + tau^6) (each
profile has its own, `physics.trajectory.PROFILES`). Storing a few numbers per tone
instead of sampled waveforms keeps a whole plan to kilobytes; an AWG or FPGA
synthesizes the samples from these numbers (`AxisProgram.samples` does the same
here, for checks and pictures).

Positions map to frequencies as f = f_center + x / (wavelength F / v) per axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..physics.params import DEFAULT_CONFIG, FourAOD, PhysicsConfig
from ..physics.trajectory import PROFILES, Path
from ..waveform import tone_phases

__all__ = ["AxisProgram", "MoveProgram", "WaveformProgram", "compile_move", "compile_plan",
           "hz_per_site"]


def hz_per_site(config: PhysicsConfig = DEFAULT_CONFIG) -> float:
    """RF frequency step between neighbouring lattice sites."""
    return config.lattice.pitch / config.aod.meters_per_hz(config.tweezer.wavelength)


def _integral_s(tau, profile: str = "min_jerk"):
    tau = np.clip(np.asarray(tau, float), 0.0, 1.0)
    return PROFILES[profile].integral(tau)


@dataclass
class AxisProgram:
    """One axis of one move.

    amplitude : relative drive amplitude of each tone (None: all equal to 1). Set it
                to equalize the tweezers (`aodplan.rf.correction`).
    profile   : the ramp of every sweep segment (`physics.trajectory.PROFILES`).
    """

    base: np.ndarray          # (n_tones,) start frequencies (Hz)
    phase: np.ndarray         # (n_tones,) start phases (rad)
    offsets: np.ndarray       # (K + 1,) common frequency offset at each waypoint (Hz)
    durations: np.ndarray     # (K,) segment durations (s)
    amplitude: np.ndarray | None = None
    profile: str = "min_jerk"

    @property
    def n_tones(self) -> int:
        return len(self.base)

    @property
    def amplitudes(self) -> np.ndarray:
        """(n_tones,) drive amplitudes (ones when `amplitude` is not set)."""
        if self.amplitude is None:
            return np.ones(self.n_tones)
        return np.asarray(self.amplitude, float)

    @property
    def duration(self) -> float:
        return float(np.sum(self.durations))

    def frequency_range(self) -> tuple[float, float]:
        """(lowest, highest) frequency any tone reaches during the move (Hz)."""
        return (float(self.base.min() + self.offsets.min()),
                float(self.base.max() + self.offsets.max()))

    def samples(self, t, efficiency=None) -> np.ndarray:
        """The RF waveform sum_k a_k(t) cos(phi_k(t)) at times t (s).

        efficiency : optional function f (Hz) -> diffraction efficiency. When given,
                     each tone's amplitude follows its frequency as
                     a_k(t) = a_k sqrt(eta(f_k) / eta(f_k(t))), which holds the
                     diffracted power of every tone, and so the trap depth, constant
                     through the sweep (in the weak-drive limit).
        """
        t = np.atleast_1d(np.asarray(t, float))
        ph = self.phases(t)
        a = np.broadcast_to(self.amplitudes, ph.shape)
        if efficiency is not None:
            f = self.frequencies(t)
            a = a * np.sqrt(np.asarray(efficiency(self.base), float)[None, :]
                            / np.asarray(efficiency(f), float))
        return (a * np.cos(ph)).sum(1)

    def offset(self, t):
        """Common frequency offset D(t) (Hz)."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        tau = (t - edges[k]) / self.durations[k]
        d0, d1 = self.offsets[k], self.offsets[k + 1]
        return d0 + (d1 - d0) * PROFILES[self.profile](tau)[0]

    def offset_integral(self, t):
        """Integral of D from 0 to t (Hz s)."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        d0, d1, T = self.offsets[:-1], self.offsets[1:], self.durations
        full = d0 * T + (d1 - d0) * T * 0.5  # integral of a whole segment
        before = np.concatenate([[0.0], np.cumsum(full)])[k]
        tau = (t - edges[k]) / T[k]
        after = np.maximum(tau - 1.0, 0.0)      # past the end the tones hold their frequency
        return (before + d0[k] * tau * T[k]
                + (d1[k] - d0[k]) * T[k] * (_integral_s(tau, self.profile) + after))

    def chirp(self, t):
        """Common chirp rate dD/dt (Hz/s); zero before and after the move."""
        t = np.asarray(t, float)
        edges = np.concatenate([[0.0], np.cumsum(self.durations)])
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(self.durations) - 1)
        tau = (t - edges[k]) / self.durations[k]
        rate = (self.offsets[k + 1] - self.offsets[k]) / self.durations[k]
        return np.where((tau >= 0) & (tau <= 1), rate * PROFILES[self.profile](tau)[1], 0.0)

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
    def channels(self) -> dict[str, AxisProgram]:
        """The AODs and what each one plays."""
        return {"cols": self.cols, "rows": self.rows}

    @property
    def n_numbers(self) -> int:
        """How many numbers this move's program stores."""
        return sum((2 if a.amplitude is None else 3) * a.n_tones + len(a.offsets)
                   + len(a.durations) for a in self.channels.values())

    def frequency_range(self) -> dict[str, tuple[float, float]]:
        """{channel: (low, high)}: the band each AOD needs (Hz)."""
        return {name: a.frequency_range() for name, a in self.channels.items()}

    def sample(self, rate: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """(times, {channel: waveform}) at `rate` samples per second: what the AWG
        plays on each AOD during the move."""
        t = np.arange(int(np.ceil(self.duration * rate))) / rate
        return t, {name: a.samples(t) for name, a in self.channels.items()}

    def tweezers(self, t, config: PhysicsConfig = DEFAULT_CONFIG) -> dict[str, np.ndarray]:
        """Where the tweezers are, worked out from the RF alone.

        Returns x (times, columns) and y (times, rows) in m, from site (0, 0), and the
        chirp-lens focal shifts zx and zy (times,) in m."""
        aod, lam = config.aod, config.tweezer.wavelength
        k = aod.meters_per_hz(lam)
        fx, fy = aod.center_frequency
        lens = k * aod.focus_per_velocity
        t = np.atleast_1d(np.asarray(t, float))
        return {"x": k * (self.cols.frequencies(t) - fx), "y": k * (self.rows.frequencies(t) - fy),
                "zx": aod.lens_sign[0] * lens * self.cols.chirp(t),
                "zy": aod.lens_sign[1] * lens * self.rows.chirp(t)}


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

    def frequency_range(self) -> dict[str, tuple[float, float]]:
        """{"cols": (low, high), "rows": (low, high)} over the whole plan (Hz).
        Compare it with the AODs' bandwidth: tones outside it diffract weakly."""
        ranges = [m.frequency_range() for m in self.moves]
        return {name: (min(r[name][0] for r in ranges), max(r[name][1] for r in ranges))
                for name in (ranges[0] if ranges else ())}

    def to_npz(self, path) -> None:
        """Flat arrays for an AWG or FPGA: one record per move and axis."""
        out = {}
        for i, m in enumerate(self.moves):
            for name, a in m.channels.items():
                out[f"m{i}_{name}_base"] = a.base
                out[f"m{i}_{name}_phase"] = a.phase
                out[f"m{i}_{name}_offsets"] = a.offsets
                out[f"m{i}_{name}_durations"] = a.durations
                if a.amplitude is not None:
                    out[f"m{i}_{name}_amplitude"] = a.amplitudes
        np.savez_compressed(path, n_moves=len(self.moves), **out)


def tone_grid(move, path: Path, config: PhysicsConfig = DEFAULT_CONFIG):
    """(x of each column tone, y of each row tone, waypoint offsets (K + 1, 2)), in m."""
    ii, jj = np.mgrid[0:move.M, 0:move.N]
    sites = np.stack([move.r0 + ii.ravel(), move.c0 + jj.ravel()], 1)
    xy = config.lattice.to_xy(sites)
    way = config.lattice.to_xy(path.waypoints)
    return (np.unique(np.round(xy[:, 0], 12)), np.unique(np.round(xy[:, 1], 12)), way - way[0])


def compile_move(move, path: Path, config: PhysicsConfig = DEFAULT_CONFIG,
                 phase_rule: str = "schroeder") -> MoveProgram:
    """RF program of one rectangle move executed along `path`: a `MoveProgram` for a
    crossed pair, a `rf.four_aod.FourAODProgram` when `config.aod` is a `FourAOD`.

    Each tweezer of the aperture needs a tone at its x frequency on the column AOD
    and one at its y frequency on the row AOD; the AODs make every combination.
    """
    if isinstance(config.aod, FourAOD):
        from .four_aod import compile_four_aod

        return compile_four_aod(move, path, config, phase_rule)
    hz_per_m = 1.0 / config.aod.meters_per_hz(config.tweezer.wavelength)
    fc0, fr0 = config.aod.center_frequency
    xs, ys, way = tone_grid(move, path, config)
    axes = []
    for pos, base0, wp in ((xs, fc0, way[:, 0]), (ys, fr0, way[:, 1])):
        axes.append(AxisProgram(base=base0 + pos * hz_per_m,
                                phase=tone_phases(len(pos), phase_rule),
                                offsets=wp * hz_per_m,
                                durations=path.durations.copy(),
                                profile=path.profile))
    extra = len(xs) * len(ys) - move.M * move.N
    return MoveProgram(axes[0], axes[1], path.duration, extra)


def compile_plan(scheduled, config: PhysicsConfig = DEFAULT_CONFIG,
                 phase_rule: str = "schroeder") -> WaveformProgram:
    """RF program of a list of `ScheduledMove` (see `aodplan.env.scheduler`)."""
    return WaveformProgram([compile_move(s.move, s.path, config, phase_rule) for s in scheduled])

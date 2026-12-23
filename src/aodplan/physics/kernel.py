"""Transport kernels: survival and heating of one kind of move, tabulated.

Every tweezer of an aperture is chirped by the same amount, so every carried atom
sees the same moving potential, and the static lattice looks the same from every
site. What happens to an atom therefore depends only on the move's *motion class*
(path kind, shift (dr, dc), duration) and on the atom's temperature. A kernel stores,
for a grid of input temperatures, the survival probability and the mean and spread
of the output temperature, from a Monte Carlo run. Applying it to an atom is then a
table lookup and two random numbers.

`KernelCache` builds kernels on demand, keeps them in memory, and can store them on
disk (one small .npz per kernel) so that later runs, or other worker processes,
reuse them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path as FsPath

import numpy as np

from .dynamics import simulate_transport
from .params import DEFAULT_CONFIG, PhysicsConfig
from .trajectory import PROFILES, make_path

__all__ = ["TransportKernel", "KernelCache", "canonical_shift", "quantize_duration"]

DURATION_STEP = 5e-6   # kernels are tabulated on a 5 us duration grid
MODEL_VERSION = 3      # bump when the transport model or path shapes change


def default_cache_dir() -> str | None:
    """Where kernels and survival curves are kept between runs: AODPLAN_KERNEL_DIR, or
    ~/.cache/aodplan. None (memory only) if the variable is empty or the folder cannot
    be written."""
    directory = os.environ.get("AODPLAN_KERNEL_DIR")
    if directory is None:
        directory = os.path.join(os.path.expanduser("~"), ".cache", "aodplan")
        try:
            os.makedirs(directory, exist_ok=True)
        except OSError:
            return None
        return directory if os.access(directory, os.W_OK) else None
    return directory or None


def canonical_shift(dr: int, dc: int) -> tuple[int, int]:
    """(dr, dc) and (-dr, -dc) are the same motion mirrored through the focal plane
    (both focal shifts flip sign), so they share a kernel."""
    if dr < 0 or (dr == 0 and dc < 0):
        return -dr, -dc
    return dr, dc


def quantize_duration(duration: float) -> float:
    """Round a duration up to the kernel grid."""
    return float(np.ceil(duration / DURATION_STEP - 1e-9) * DURATION_STEP)


@dataclass
class TransportKernel:
    """Survival and heating of one motion class, versus input temperature."""

    kind: str
    dr: int
    dc: int
    duration: float
    temps: np.ndarray         # input temperatures (K)
    survival: np.ndarray      # survival probability at each input temperature
    t_mean: np.ndarray        # mean output temperature of survivors (K)
    t_std: np.ndarray         # spread of output temperature (K)

    def survival_at(self, temps) -> np.ndarray:
        """Survival probability at the given input temperatures (interpolated)."""
        x = np.log(np.clip(np.asarray(temps, float), self.temps[0], self.temps[-1]))
        p = np.interp(x, np.log(self.temps), self.survival)
        # above the hottest tabulated temperature, extrapolate pessimistically
        hot = np.asarray(temps, float) > self.temps[-1]
        return np.where(hot, p * self.temps[-1] / np.maximum(temps, 1e-30), p)

    def apply(self, temps, rng) -> tuple[np.ndarray, np.ndarray]:
        """Sample the fate of atoms at `temps` (K): (survived, new temperatures)."""
        temps = np.asarray(temps, float)
        x = np.log(np.clip(temps, self.temps[0], self.temps[-1]))
        lx = np.log(self.temps)
        mean = np.interp(x, lx, self.t_mean)
        std = np.interp(x, lx, self.t_std)
        # an atom hotter than the table keeps its excess temperature
        mean = mean + np.maximum(temps - self.temps[-1], 0.0)
        alive = rng.random(temps.shape) < self.survival_at(temps)
        new = np.maximum(mean + std * rng.standard_normal(temps.shape), 0.1 * temps)
        return alive, np.where(alive, new, np.nan)

    def to_npz(self, path) -> None:
        np.savez(path, kind=self.kind, dr=self.dr, dc=self.dc, duration=self.duration,
                 temps=self.temps, survival=self.survival, t_mean=self.t_mean, t_std=self.t_std)

    @classmethod
    def from_npz(cls, path) -> TransportKernel:
        d = np.load(path)
        return cls(str(d["kind"]), int(d["dr"]), int(d["dc"]), float(d["duration"]),
                   d["temps"], d["survival"], d["t_mean"], d["t_std"])


def build_kernel(kind: str, dr: int, dc: int, duration: float,
                 config: PhysicsConfig = DEFAULT_CONFIG, n_atoms: int | None = None,
                 temps=None, seed: int = 0, profile: str = "min_jerk") -> TransportKernel:
    """Run the Monte Carlo for one motion class (ramp `profile`, minimum jerk by
    default)."""
    temps = np.asarray(temps if temps is not None else config.numerics.kernel_temps, float)
    n = n_atoms or config.numerics.kernel_atoms
    path = make_path(dr, dc, kind, duration, profile)
    res = simulate_transport(path, np.repeat(temps, n), config, rng=seed)
    alive = res.survived.reshape(len(temps), n)
    t_out = res.temperature_out.reshape(len(temps), n)
    surv = alive.mean(1)
    mean = np.array([t[a].mean() if a.any() else np.nan for t, a in zip(t_out, alive, strict=True)])
    std = np.array([t[a].std() if a.sum() > 1 else 0.0 for t, a in zip(t_out, alive, strict=True)])
    # rows where nothing survived: carry the temperature through (it no longer matters)
    mean = np.where(np.isnan(mean), temps, mean)
    return TransportKernel(kind, dr, dc, duration, temps, surv, mean, std)


class KernelCache:
    """Transport kernels on demand, cached in memory and optionally on disk.

    config    : the physics configuration (part of the disk key).
    directory : where to keep kernels between runs (None: memory only). The
                AODPLAN_KERNEL_DIR environment variable sets it; the default is
                ~/.cache/aodplan. Set the variable to an empty string for memory only.
    profile   : the ramp profile of every path (part of the disk key unless it is
                the default, minimum jerk).
    """

    def __init__(self, config: PhysicsConfig = DEFAULT_CONFIG, directory=None,
                 n_atoms: int | None = None, profile: str = "min_jerk"):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {tuple(PROFILES)}, got {profile!r}")
        self.config = config
        self.n_atoms = n_atoms
        self.profile = profile
        directory = directory or default_cache_dir()
        tag = "" if profile == "min_jerk" else f"_{profile}"
        self.directory = (FsPath(directory) / f"v{MODEL_VERSION}_{config.key()}{tag}"
                          if directory else None)
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
        self._mem: dict = {}
        self.built = 0

    def _file(self, key):
        kind, dr, dc, us = key
        return self.directory / f"{kind}_{dr}_{dc}_{us}.npz"

    def get(self, kind: str, dr: int, dc: int, duration: float) -> TransportKernel:
        """The kernel of a motion class (duration rounded up to the 5 us grid)."""
        dr, dc = canonical_shift(int(dr), int(dc))
        duration = quantize_duration(duration)
        key = (kind, dr, dc, int(round(duration * 1e6)))
        if key in self._mem:
            return self._mem[key]
        if self.directory and self._file(key).exists():
            k = TransportKernel.from_npz(self._file(key))
        else:
            k = build_kernel(kind, dr, dc, duration, self.config, self.n_atoms,
                             profile=self.profile)
            self.built += 1
            if self.directory:
                tmp = self._file(key).with_suffix(".tmp.npz")
                k.to_npz(tmp)
                os.replace(tmp, self._file(key))
        self._mem[key] = k
        return k

    def __len__(self) -> int:
        return len(self._mem)

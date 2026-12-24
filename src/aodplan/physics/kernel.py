"""Transport kernels: survival and heating of one kind of move, tabulated.

Every tweezer of an aperture is chirped by the same amount, so every carried atom
sees the same moving potential, and the static lattice looks the same from every
site. What happens to an atom therefore depends only on the move's *motion class*
(path kind, shift (dr, dc), duration) and on the atom's energy. A kernel stores, for a
grid of input energies, the energies a Monte Carlo sample of atoms came out with.
Applying it to an atom is then a table lookup and two random numbers.

**Energies, not temperatures.** One atom in a trap keeps its energy between moves; it
does not thermalise. So a kernel starts its atoms at definite energies
(`dynamics.sample_energy`), and an atom carries its own energy from one move to the
next, written as the temperature E / (3 k_B). Up to version 2.7.0 kernels started from
a thermal distribution at that temperature instead, which gave every atom a new random
energy at every move and lost far too many atoms that were moved several times.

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
MODEL_VERSION = 4      # bump when the transport model or path shapes change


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
    dr, dc = int(dr), int(dc)
    if dr < 0 or (dr == 0 and dc < 0):
        return -dr, -dc
    return dr, dc


def quantize_duration(duration: float) -> float:
    """Round a duration up to the kernel grid."""
    return float(np.ceil(duration / DURATION_STEP - 1e-9) * DURATION_STEP)


@dataclass
class TransportKernel:
    """Survival and heating of one motion class, versus input energy.

    temps : (B,) input energies as E / (3 k_B) (K).
    out   : (B, n) output energies of the simulated atoms, same unit; nan if lost.
    """
    kind: str
    dr: int
    dc: int
    duration: float
    temps: np.ndarray
    out: np.ndarray

    @property
    def survival(self) -> np.ndarray:
        """Survival probability at each input energy."""
        return np.isfinite(self.out).mean(1)

    @property
    def t_mean(self) -> np.ndarray:
        """Mean output energy of the survivors (K); the input where none survived."""
        n = np.isfinite(self.out).sum(1)
        total = np.nansum(self.out, axis=1)
        return np.where(n > 0, total / np.maximum(n, 1), self.temps)

    def survival_at(self, temps) -> np.ndarray:
        """Survival probability at the given input energies (interpolated)."""
        return np.interp(np.asarray(temps, float), self.temps, self.survival)

    def expected(self, temps) -> np.ndarray:
        """Mean output energy of surviving atoms that start with `temps` (interpolated)."""
        temps = np.asarray(temps, float)
        return temps + np.interp(temps, self.temps, self.t_mean - self.temps)

    def apply(self, temps, rng) -> tuple[np.ndarray, np.ndarray]:
        """Sample the fate of atoms with energies `temps` (K): (survived, new energies).

        Each atom takes the outcome of a random simulated atom from one of the two
        neighboring energy bins (the nearer one more often): lost, or its energy
        changed by the same amount."""
        temps = np.asarray(temps, float)
        g = self.temps
        x = np.clip(temps, g[0], g[-1])
        i = np.clip(np.searchsorted(g, x, side="right") - 1, 0, len(g) - 2)
        upper = rng.random(temps.shape) < (x - g[i]) / (g[i + 1] - g[i])
        b = i + upper
        out = self.out[b, rng.integers(self.out.shape[1], size=temps.shape)]
        alive = np.isfinite(out)
        return alive, np.where(alive, np.maximum(temps + out - g[b], 0.1 * temps), np.nan)

    def to_npz(self, path) -> None:
        np.savez(path, kind=self.kind, dr=self.dr, dc=self.dc, duration=self.duration,
                 temps=self.temps, out=self.out)

    @classmethod
    def from_npz(cls, path) -> TransportKernel:
        d = np.load(path)
        return cls(str(d["kind"]), int(d["dr"]), int(d["dc"]), float(d["duration"]),
                   d["temps"], d["out"])


def build_kernel(kind: str, dr: int, dc: int, duration: float,
                 config: PhysicsConfig = DEFAULT_CONFIG, n_atoms: int | None = None,
                 temps=None, seed: int = 0, profile: str = "min_jerk",
                 ensemble: str = "energy") -> TransportKernel:
    """Run the Monte Carlo for one motion class (ramp `profile`, minimum jerk by
    default). `ensemble="thermal"` starts from thermal atoms at `temps` instead of
    atoms of definite energy (see `dynamics.simulate_transport`)."""
    temps = np.asarray(temps if temps is not None else config.numerics.kernel_temps, float)
    n = n_atoms or config.numerics.kernel_atoms
    path = make_path(dr, dc, kind, duration, profile)
    res = simulate_transport(path, np.repeat(temps, n), config, rng=seed, ensemble=ensemble)
    return TransportKernel(kind, dr, dc, duration, temps,
                           res.temperature_out.reshape(len(temps), n))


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

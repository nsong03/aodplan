"""RF waveforms and ghost tweezers.

A pair of crossed AODs makes the moving tweezers. Each AOD is driven by a sum of RF
tones, and the deflection angle is linear in frequency, so each tone puts a line of
light at one position along its axis. The light field after both AODs is a product,

    E(x, y) = X(x) * Y(y),

so there is a tweezer at every (column tone, row tone) pair. That product is why a
move is a rectangle.

The AOD and its RF amplifier do not respond linearly: their output saturates at
high drive. A saturating response mixes the tones. The strongest in-band mixing
products are the third-order ones,

    f_a + f_b - f_c        (including 2 f_a - f_c),

and since frequency maps linearly to position, each product is an extra tweezer at
position x_a + x_b - x_c: a **ghost tweezer**. Ghosts of a lattice comb of tones
land back on lattice sites, up to N - 1 sites past each edge of a block of N tones.

This module computes the exact output spectrum of one AOD axis (`axis_spectrum`),
the 2D tweezer pattern of a move (`tweezer_pattern`), and how much ghost light a
plan puts on the atoms it is not moving (`ghost_exposure`). It is an analysis tool:
it does not change the move rules or the cost.

Model, in one paragraph. The drive of one axis is s(t) = sum_k a_k cos(2 pi f_k t +
phi_k). We lump the amplifier and the AOD's diffraction efficiency into one
saturating response, sin(s). Near the carrier this keeps the tone phases and maps
the envelope amplitude |z| to 2 J1(|z|) (the standard band-pass form of a memoryless
nonlinearity), which we evaluate on a periodic time grid and Fourier transform.
The drive level is set so that a two-tone test gives the IM3 level a driver
datasheet quotes (`im3_dbc`). Adding tones shares the same RF power among them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .core.grid import Grid
from .core.moves import RectMove
from .core.physics import _masks, apply_move

__all__ = [
    "AODDrive",
    "AxisSpectrum",
    "TweezerPattern",
    "ExposureReport",
    "tone_phases",
    "axis_spectrum",
    "tweezer_pattern",
    "ghost_exposure",
]

PHASE_RULES = ("schroeder", "equal", "random")


@dataclass(frozen=True)
class AODDrive:
    """How the RF drive is set up.

    im3_dbc     : two-tone third-order intermodulation level in dBc (the ratio of a
                  2 f1 - f2 product to a main tone when two equal tones are driven).
                  -30 dBc is a typical driver specification; more negative is
                  cleaner.
    phases      : how the tone phases are chosen: "schroeder" (spread out, low
                  peak voltage), "equal" (all in phase, the worst case) or
                  "random".
    seed        : seed for "random" phases.
    waist_sites : 1/e^2 intensity radius of one tweezer, in lattice spacings
                  (1.1 um / 3 um by default, the physics referee's waist). Used for
                  pictures only.
    """

    im3_dbc: float = -30.0
    phases: str = "schroeder"
    seed: int = 0
    waist_sites: float = 1.1 / 3.0

    def __post_init__(self):
        if self.phases not in PHASE_RULES:
            raise ValueError(f"phases must be one of {PHASE_RULES}, got {self.phases!r}")
        if self.im3_dbc >= 0:
            raise ValueError("im3_dbc must be negative (products weaker than tones)")


DEFAULT_DRIVE = AODDrive()


def tone_phases(n: int, rule: str = "schroeder", seed: int = 0) -> np.ndarray:
    """Phases for `n` tones under a phase rule (radians)."""
    k = np.arange(n)
    if rule == "schroeder":
        return -np.pi * k * k / max(n, 1)
    if rule == "equal":
        return np.zeros(n)
    if rule == "random":
        return np.random.default_rng(seed).uniform(0, 2 * np.pi, n)
    raise ValueError(f"unknown phase rule {rule!r}")


# ---------------------------------------------------------------------------
# One axis: tones in, spectral lines out
# ---------------------------------------------------------------------------


def _j1(x: np.ndarray) -> np.ndarray:
    from scipy.special import j1

    return j1(x)


def _saturate(z: np.ndarray) -> np.ndarray:
    """Band-pass output of the sin() response: |z| -> 2 J1(|z|), phase kept."""
    mag = np.abs(z)
    gain = np.ones_like(mag)
    nz = mag > 1e-12
    gain[nz] = 2.0 * _j1(mag[nz]) / mag[nz]
    return z * gain


def _spectrum(offsets: np.ndarray, amps: np.ndarray, phases: np.ndarray):
    """Output line amplitudes for tones at integer `offsets` (in grid units).

    Returns (positions, complex amplitudes) over the full window that the mixing
    products can reach.
    """
    offsets = np.asarray(offsets, dtype=int)
    lo, hi = int(offsets.min()), int(offsets.max())
    span = hi - lo
    n_fft = 64
    while n_fft < 16 * (span + 1):  # room for 3rd and 5th order without wrapping
        n_fft *= 2
    t = np.arange(n_fft) / n_fft
    z = np.zeros(n_fft, dtype=complex)
    for k, a, ph in zip(offsets - lo, amps, phases, strict=True):
        z += a * np.exp(1j * (2 * np.pi * k * t + ph))
    lines = np.fft.fft(_saturate(z)) / n_fft
    pos = np.fft.fftfreq(n_fft, d=1.0 / n_fft).astype(int) + lo
    keep = (pos >= lo - 2 * span) & (pos <= hi + 2 * span)
    order = np.argsort(pos[keep])
    return pos[keep][order], lines[keep][order]


@lru_cache(maxsize=64)
def _two_tone_level(im3_dbc: float) -> float:
    """Per-tone drive amplitude at which two tones give `im3_dbc`."""
    from scipy.optimize import brentq

    target = 10 ** (im3_dbc / 20)

    def ratio(a):
        pos, amp = _spectrum(np.array([0, 1]), np.array([a, a]), np.zeros(2))
        main = abs(amp[pos == 0][0])
        im3 = abs(amp[pos == -1][0])
        return im3 / main - target

    return brentq(ratio, 1e-4, 1.8)


@dataclass(frozen=True)
class AxisSpectrum:
    """The lines one AOD axis produces.

    positions : line positions in lattice sites (ghosts included).
    amplitude : complex field amplitude of each line, normalised so the mean
                commanded tone has amplitude 1.
    commanded : True where the line is one of the commanded tones.
    """

    positions: np.ndarray
    amplitude: np.ndarray
    commanded: np.ndarray

    @property
    def intensity(self) -> np.ndarray:
        """Relative intensity |amplitude|^2 of each line."""
        return np.abs(self.amplitude) ** 2

    def ghosts(self, threshold: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
        """(positions, relative intensity) of the ghost lines above `threshold`."""
        g = ~self.commanded & (self.intensity >= threshold)
        return self.positions[g], self.intensity[g]

    def uniformity(self) -> float:
        """Weakest commanded line divided by the strongest (1 = perfectly even)."""
        i = self.intensity[self.commanded]
        return float(i.min() / i.max())


def axis_spectrum(positions, drive: AODDrive = DEFAULT_DRIVE, phases=None, amps=None,
                  efficiency=None) -> AxisSpectrum:
    """Output spectrum of one AOD axis driven with tones at `positions`.

    positions  : tone positions in lattice sites. Half-integers are allowed (a
                 tweezer between sites, as in transit).
    phases     : optional explicit tone phases; by default `drive.phases` decides.
    amps       : optional relative tone amplitudes (rescaled to the same total RF
                 power as equal tones); by default all equal.
    efficiency : optional function position (sites) -> diffraction efficiency,
                 applied to every output line's intensity after the mixing
                 (`aodplan.rf.correction.DiffractionEfficiency.at_sites`).
    """
    pos = np.asarray(positions, dtype=float).ravel()
    if pos.size == 0:
        raise ValueError("need at least one tone")
    grid_pos = np.round(2 * pos).astype(int)  # half-site grid
    if np.any(np.abs(grid_pos - 2 * pos) > 1e-9):
        raise ValueError("tone positions must be whole or half sites")
    if len(set(grid_pos.tolist())) != len(grid_pos):
        raise ValueError("tone positions must be distinct")
    n = pos.size
    if phases is None:
        phases = tone_phases(n, drive.phases, drive.seed)
    rel = np.ones(n) if amps is None else np.abs(np.asarray(amps, float).ravel())
    if rel.shape != (n,) or not np.all(rel > 0):
        raise ValueError("amps must be one positive number per tone")
    rel = rel / np.sqrt(np.mean(rel**2))
    a = _two_tone_level(drive.im3_dbc) * np.sqrt(2.0 / n)  # same RF power as 2 tones
    out_pos, amp = _spectrum(grid_pos, a * rel, np.asarray(phases, float))
    if efficiency is not None:
        amp = amp * np.sqrt(np.asarray(efficiency(out_pos / 2.0), float))
    commanded = np.isin(out_pos, grid_pos)
    amp = amp / np.abs(amp[commanded]).mean()
    return AxisSpectrum(out_pos / 2.0, amp, commanded)


@lru_cache(maxsize=512)
def _block_spectrum(n: int, drive: AODDrive) -> AxisSpectrum:
    """Spectrum of a solid comb of n tones at 0, 1, ..., n-1 (cached)."""
    return axis_spectrum(np.arange(n), drive)


# ---------------------------------------------------------------------------
# Two axes: the tweezer pattern of a move
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TweezerPattern:
    """The light pattern of an M x N aperture with its top-left tweezer at (r0, c0).

    rows, cols : the AxisSpectrum of the row and column AODs, shifted to the
                 aperture's position.
    """

    rows: AxisSpectrum
    cols: AxisSpectrum
    r0: float = 0.0
    c0: float = 0.0

    def site_intensity(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row positions, column positions, relative intensity grid)."""
        return self.rows.positions, self.cols.positions, np.outer(
            self.rows.intensity, self.cols.intensity
        )

    def ghosts(self, threshold: float = 1e-6) -> list[tuple[float, float, float]]:
        """(row, col, relative intensity) of every ghost tweezer above `threshold`.

        A ghost is any spot that is not a commanded tweezer: a ghost row crossing
        a real column, a real row crossing a ghost column, or two ghosts crossing.
        """
        rpos, cpos, inten = self.site_intensity()
        real = np.outer(self.rows.commanded, self.cols.commanded)
        ii, jj = np.nonzero(~real & (inten >= threshold))
        return [
            (float(rpos[i]), float(cpos[j]), float(inten[i, j]))
            for i, j in zip(ii, jj, strict=True)
        ]

    def strongest_ghost(self) -> float:
        """Relative intensity of the brightest ghost (0 if there are none)."""
        _, _, inten = self.site_intensity()
        real = np.outer(self.rows.commanded, self.cols.commanded)
        return float(inten[~real].max()) if (~real).any() else 0.0

    def uniformity(self) -> float:
        """Weakest real tweezer divided by the strongest."""
        return self.rows.uniformity() * self.cols.uniformity()

    def image(self, extent, pixels_per_site: int = 12, waist_sites: float | None = None):
        """Intensity picture on a fine grid.

        extent : (row_min, row_max, col_min, col_max) in sites.
        Returns (image, (col_min, col_max, row_max, row_min)) ready for
        ``imshow(img, extent=...)``.
        """
        w = DEFAULT_DRIVE.waist_sites if waist_sites is None else waist_sites
        rmin, rmax, cmin, cmax = extent
        ys = np.linspace(rmin, rmax, int((rmax - rmin) * pixels_per_site) + 1)
        xs = np.linspace(cmin, cmax, int((cmax - cmin) * pixels_per_site) + 1)
        # intensity exp(-2 r^2 / w^2), i.e. amplitude exp(-r^2 / w^2)
        ey = (
            self.rows.amplitude[None, :]
            * np.exp(-((ys[:, None] - self.rows.positions[None, :]) ** 2) / w**2)
        ).sum(1)
        ex = (
            self.cols.amplitude[None, :]
            * np.exp(-((xs[:, None] - self.cols.positions[None, :]) ** 2) / w**2)
        ).sum(1)
        img = np.outer(np.abs(ey) ** 2, np.abs(ex) ** 2)
        return img, (cmin, cmax, rmax, rmin)


def tweezer_pattern(
    r0: float, c0: float, M: int, N: int, drive: AODDrive = DEFAULT_DRIVE
) -> TweezerPattern:
    """The tweezer pattern of a solid M x N aperture with its corner at (r0, c0)."""
    ry = _block_spectrum(M, drive)
    cx = _block_spectrum(N, drive)
    rows = AxisSpectrum(ry.positions + r0, ry.amplitude, ry.commanded)
    cols = AxisSpectrum(cx.positions + c0, cx.amplitude, cx.commanded)
    return TweezerPattern(rows, cols, r0, c0)


def move_pattern(mv: RectMove, stage: str = "pickup", drive: AODDrive = DEFAULT_DRIVE):
    """Pattern of a move at "pickup" (on the source) or "dropoff" (on the destination)."""
    if stage == "pickup":
        return tweezer_pattern(mv.r0, mv.c0, mv.M, mv.N, drive)
    if stage == "dropoff":
        return tweezer_pattern(mv.r0 + mv.dr, mv.c0 + mv.dc, mv.M, mv.N, drive)
    raise ValueError("stage must be 'pickup' or 'dropoff'")


# ---------------------------------------------------------------------------
# A whole plan: how much ghost light the static atoms receive
# ---------------------------------------------------------------------------


@dataclass
class ExposureReport:
    """Ghost light received by atoms that were not being moved.

    Dose is counted in units of "one full tweezer for one pickup or drop-off": a
    ghost of relative intensity 1e-3 seen once adds 1e-3.

    hits_per_move : number of static atoms hit (above threshold) at each move,
                    pickup and drop-off together.
    dose_per_move : total ghost dose delivered at each move.
    final_dose    : per-site dose map of the atoms present at the end (the dose
                    travels with each atom).
    target        : optional target mask, for `target_summary`.
    """

    hits_per_move: np.ndarray
    dose_per_move: np.ndarray
    final_dose: np.ndarray
    threshold: float
    drive: AODDrive
    target: np.ndarray | None = field(default=None, repr=False)

    @property
    def total_hits(self) -> int:
        return int(self.hits_per_move.sum())

    @property
    def total_dose(self) -> float:
        return float(self.dose_per_move.sum())

    def target_summary(self) -> dict:
        """Dose statistics of the atoms that end inside the target."""
        mask = self.target if self.target is not None else self.final_dose > -1
        d = self.final_dose[mask]
        return {
            "atoms": int(d.size),
            "never_hit": int((d == 0).sum()),
            "mean_dose": float(d.mean()) if d.size else 0.0,
            "max_dose": float(d.max()) if d.size else 0.0,
        }


def _exposed(pattern: TweezerPattern, occ_ids: np.ndarray, threshold: float):
    """Static atoms on lattice sites lit by ghosts: (ids, intensities)."""
    H, W = occ_ids.shape
    ids, dose = [], []
    for r, c, inten in pattern.ghosts(threshold):
        if r != int(r) or c != int(c):
            continue  # between sites
        r, c = int(r), int(c)
        if 0 <= r < H and 0 <= c < W and occ_ids[r, c] >= 0:
            ids.append(occ_ids[r, c])
            dose.append(inten)
    return ids, dose


def ghost_exposure(
    grid: Grid,
    moves,
    drive: AODDrive = DEFAULT_DRIVE,
    threshold: float = 1e-4,
    target=None,
) -> ExposureReport:
    """Replay a plan and add up the ghost light on atoms that are not moving.

    Ghosts move with the aperture (every tone is swept by the same amount, so every
    mixing product is too). In transit the aperture rides half a site off the
    lattice, and so do its ghosts, which then fall between atoms. Exposure is
    therefore counted at pickup (aperture on its source) and drop-off (aperture on
    its destination), for atoms outside the aperture.
    """
    from .core.moves import legalize

    moves = legalize(moves)
    work = grid.copy()
    ident = -np.ones(work.occ.shape, dtype=int)
    atoms = np.argwhere(work.occ)
    for k, (r, c) in enumerate(atoms):
        ident[r, c] = k
    dose = np.zeros(len(atoms))
    hits = np.zeros(len(moves), dtype=int)
    dpm = np.zeros(len(moves))

    for i, mv in enumerate(moves):
        for stage in ("pickup", "dropoff"):
            if stage == "dropoff":
                carried, _, resident, on_grid = _masks(work, mv)
                r0, c0, M, N, dr, dc = mv.r0, mv.c0, mv.M, mv.N, mv.dr, mv.dc
                land = carried & on_grid & ~resident
                lifted = ident[r0 : r0 + M, c0 : c0 + N].copy()
                ident[r0 : r0 + M, c0 : c0 + N] = -1
                ii, jj = np.nonzero(resident)
                ident[r0 + ii + dr, c0 + jj + dc] = -1
                ii, jj = np.nonzero(land)
                ident[r0 + ii + dr, c0 + jj + dc] = lifted[ii, jj]
                apply_move(work, mv)
            ids, d = _exposed(move_pattern(mv, stage, drive), ident, threshold)
            for a, x in zip(ids, d, strict=True):
                dose[a] += x
            hits[i] += len(ids)
            dpm[i] += float(np.sum(d))

    final = np.zeros(work.occ.shape)
    on = ident >= 0
    final[on] = dose[ident[on]]
    tmask = None
    if target is not None:
        tmask = np.asarray(getattr(target, "mask", target), dtype=bool)
    return ExposureReport(hits, dpm, final, threshold, drive, tmask)

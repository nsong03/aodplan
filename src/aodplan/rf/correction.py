"""Phase and amplitude control of the RF drive of a crossed AOD pair.

The tone program (`rf.program`) says which frequencies each AOD plays. This module
is about how to play them well:

* **Tone phases and the crest factor.** N tones in phase pile up into a voltage
  spike sqrt(N) times the RMS, and that spike saturates the amplifier and the AOD,
  which makes ghost tweezers (`aodplan.waveform`). `crest_factor` measures a set of
  phases; `optimize_phases` lowers it below Schroeder's rule by iterative clipping
  (Van der Ouderaa, Schoukens and Renneboog 1988).
* **Diffraction efficiency.** An AOD diffracts some frequencies better than others
  (Bragg matching, transducer response). `DiffractionEfficiency` is a simple model
  of that curve and `equalize` the open-loop correction a_k ~ 1 / sqrt(eta(f_k)).
* **Camera feedback.** `feedback_equalize` measures the tweezer grid, fits it with a
  product of a row factor and a column factor, and corrects each AOD's amplitudes.
  A crossed pair can only make such product (rank-one) patterns, so any part of
  the non-uniformity that is not a product stays: `separable_floor` gives that limit.
* **Phase continuity.** A jump of the RF phase is not felt at once: the acoustic
  wave carries it across the optical beam in the aperture time (`aperture_time`),
  and while the jump is inside the beam the two halves of the beam focus with
  different phases. `phase_jump_depth` is the trap depth during that crossing;
  `physics.simulate_depth_change` says what it does to the atoms.

Everything here is a model with illustrative defaults: measure your own AOD's
efficiency curve and your RF chain's phase response.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..physics.params import DEFAULT_CONFIG, PhysicsConfig
from ..waveform import tone_phases

__all__ = [
    "crest_factor",
    "papr_db",
    "optimize_phases",
    "minimize_ghosts",
    "DiffractionEfficiency",
    "equalize",
    "separable_fit",
    "separable_floor",
    "uniformity",
    "FeedbackResult",
    "feedback_equalize",
    "aperture_time",
    "phase_jump_depth",
    "phase_jump_field",
    "simulate_phase_jump",
    "PhaseJumpResult",
    "sites_in_band",
]


# ---------------------------------------------------------------------------
# Crest factor and phases
# ---------------------------------------------------------------------------


def _envelope(offsets, amps, phases, oversample: int = 32) -> np.ndarray:
    """Complex envelope sum_k a_k exp(i (2 pi k t + phi_k)) over one beat period,
    for tones at integer comb `offsets` (in units of the tone spacing)."""
    offsets = np.asarray(offsets, int)
    k = offsets - offsets.min()
    n_t = 1
    while n_t < oversample * (k.max() + 1):
        n_t *= 2
    spec = np.zeros(n_t, complex)
    spec[k] = np.asarray(amps, float) * np.exp(1j * np.asarray(phases, float))
    return np.fft.ifft(spec) * n_t


def crest_factor(phases, amps=None, offsets=None) -> float:
    """Peak voltage over RMS voltage of the real RF signal of a comb of tones.

    phases  : tone phases (rad).
    amps    : tone amplitudes (equal by default).
    offsets : tone positions on the comb, in units of the spacing (0, 1, ... by
              default; a move's tones sit on the lattice comb).

    With the carrier far above the comb's width, the real signal peaks at the peak
    of its envelope and its RMS is the envelope's RMS over sqrt(2), so one tone has
    sqrt(2) (3 dB) and N tones in phase sqrt(2 N).
    """
    phases = np.asarray(phases, float).ravel()
    n = phases.size
    amps = np.ones(n) if amps is None else np.asarray(amps, float).ravel()
    offsets = np.arange(n) if offsets is None else np.asarray(offsets, int).ravel()
    z = _envelope(offsets, amps, phases)
    return float(np.sqrt(2.0) * np.abs(z).max() / np.sqrt(np.sum(amps**2)))


def papr_db(phases, amps=None, offsets=None) -> float:
    """Peak-to-average power ratio of the real RF signal, in dB (20 log10 of the
    crest factor)."""
    return float(20 * np.log10(crest_factor(phases, amps, offsets)))


def optimize_phases(n: int | None = None, amps=None, offsets=None, iters: int = 400,
                    start: str = "schroeder", clip: float = 0.92, restarts: int = 4,
                    seed: int = 0) -> np.ndarray:
    """Tone phases with a low crest factor, by iterative clipping.

    Each iteration clips the envelope's peaks at `clip` times its current maximum
    and keeps only the phases of the clipped signal's tone lines, restoring the
    amplitudes (the time-frequency swapping of Van der Ouderaa, Schoukens and
    Renneboog, IEEE Trans. Instrum. Meas. 37, 145 (1988)). The first run starts
    from `start` phases ("schroeder", "random" or "equal"), later restarts from
    random ones; the lowest crest factor found is returned.

    Give either `n` (tones at 0, 1, ..., n - 1) or `offsets`.
    """
    if offsets is None:
        if n is None:
            raise ValueError("give n or offsets")
        offsets = np.arange(n)
    offsets = np.asarray(offsets, int).ravel()
    n = offsets.size
    amps = np.ones(n) if amps is None else np.asarray(amps, float).ravel()
    if n <= 2:
        return tone_phases(n, "schroeder")
    k = offsets - offsets.min()
    rng = np.random.default_rng(seed)
    best, best_cf = None, np.inf
    for run in range(max(1, restarts)):
        phi = (tone_phases(n, start, seed) if run == 0
               else rng.uniform(0, 2 * np.pi, n))
        for _ in range(iters):
            z = _envelope(offsets, amps, phi)
            mag = np.abs(z)
            peak = mag.max()
            cf = np.sqrt(2.0) * peak / np.sqrt(np.sum(amps**2))
            if cf < best_cf:
                best, best_cf = phi.copy(), cf
            lim = clip * peak
            zc = np.where(mag > lim, z * lim / np.maximum(mag, 1e-30), z)
            phi = np.angle(np.fft.fft(zc)[k])
    return np.mod(best - best[0], 2 * np.pi)


def minimize_ghosts(n: int, drive=None, start=None, amps=None, efficiency=None,
                    maxfev: int = 3000) -> np.ndarray:
    """Tone phases that minimize the strongest ghost of a solid comb of `n` tones in
    the saturation model of `aodplan.waveform` (Powell search from `start`, by
    default `optimize_phases(n)`).

    This optimizes the quantity that matters, but only as well as the model
    describes your RF chain; the crest factor is a model-free proxy.
    """
    from scipy.optimize import minimize

    from ..waveform import DEFAULT_DRIVE, axis_spectrum

    drive = drive or DEFAULT_DRIVE
    if n <= 2:
        return tone_phases(n, "schroeder")
    p0 = optimize_phases(n) if start is None else np.asarray(start, float)
    pos = np.arange(n)

    def worst(phi):
        spec = axis_spectrum(pos, drive, np.concatenate([[0.0], phi]), amps, efficiency)
        return float(np.log10(spec.ghosts(0)[1].max()))

    res = minimize(worst, p0[1:] - p0[0], method="Powell",
                   options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-5})
    return np.mod(np.concatenate([[0.0], res.x]), 2 * np.pi)


# ---------------------------------------------------------------------------
# Diffraction efficiency and open-loop equalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiffractionEfficiency:
    """A model AOD efficiency curve eta(f): Bragg roll-off, tilt and ripple.

        eta(f) = peak * sinc^2(0.886 (f - center) / bandwidth)
                      * (1 + tilt (f - center) / bandwidth)
                      * (1 + ripple sin(2 pi (f - center) / ripple_period))

    `bandwidth` is the full width at half efficiency (the datasheet's -3 dB
    bandwidth). Illustrative defaults for a 75 MHz TeO2 deflector with a 30 MHz
    band; replace them with a measured curve (any function of f works wherever
    this class is used).
    """

    peak: float = 0.85
    center: float = 75e6
    bandwidth: float = 30e6
    tilt: float = 0.0
    ripple: float = 0.0
    ripple_period: float = 4e6

    def __call__(self, f):
        x = (np.asarray(f, float) - self.center) / self.bandwidth
        eta = self.peak * np.sinc(0.8859 * x) ** 2 * (1 + self.tilt * x)
        if self.ripple:
            eta = eta * (1 + self.ripple * np.sin(2 * np.pi * x * self.bandwidth
                                                  / self.ripple_period))
        return np.clip(eta, 0.0, 1.0)

    def at_sites(self, f0: float, hz_per_site: float):
        """The same curve as a function of position in sites, for a comb whose site
        0 sits at frequency `f0` (for `waveform.axis_spectrum(..., efficiency=)`)."""
        return lambda pos: self(f0 + np.asarray(pos, float) * hz_per_site)


def equalize(freqs, efficiency) -> np.ndarray:
    """Open-loop tone amplitudes a_k ~ 1 / sqrt(eta(f_k)), RMS 1 (same RF power).

    In the weak-drive limit every tone then diffracts the same power. Saturation and
    mixing leave a residual that `feedback_equalize` removes.
    """
    eta = np.asarray(efficiency(np.asarray(freqs, float)), float)
    if np.any(eta <= 0):
        raise ValueError("a tone sits where the AOD does not diffract")
    a = 1.0 / np.sqrt(eta)
    return a / np.sqrt(np.mean(a**2))


# ---------------------------------------------------------------------------
# Camera feedback for a crossed pair
# ---------------------------------------------------------------------------


def uniformity(intensity) -> float:
    """Weakest tweezer over the strongest (1 = perfectly even)."""
    i = np.asarray(intensity, float)
    return float(i.min() / i.max())


def separable_fit(intensity) -> tuple[np.ndarray, np.ndarray]:
    """Best product fit I_ij ~ r_i c_j (least squares in log intensity).

    Returns (r, c), each with geometric mean 1, so I / outer(r, c) is what no choice
    of row and column amplitudes can remove.
    """
    L = np.log(np.asarray(intensity, float))
    r = L.mean(1) - L.mean()
    c = L.mean(0) - L.mean()
    return np.exp(r), np.exp(c)


def separable_floor(intensity) -> float:
    """The best uniformity per-axis amplitudes can reach for this pattern.

    A crossed pair makes I_ij = X_i Y_j times whatever the optics add. Per-axis
    amplitudes change X and Y only, so the part of log I that is not a sum of a row
    term and a column term stays. That residual's spread is the floor.
    """
    r, c = separable_fit(intensity)
    resid = np.asarray(intensity, float) / np.outer(r, c)
    return uniformity(resid)


@dataclass
class FeedbackResult:
    """Outcome of `feedback_equalize`.

    row_amps, col_amps : the final tone amplitudes (RMS 1 per axis).
    intensity          : the last measured tweezer grid.
    history            : uniformity of the grid measured at each iteration (the
                         first entry is before any correction).
    floor              : `separable_floor` of the first measurement.
    """

    row_amps: np.ndarray
    col_amps: np.ndarray
    intensity: np.ndarray
    history: list = field(default_factory=list)
    floor: float = 1.0


def feedback_equalize(measure, row_amps, col_amps, iters: int = 8,
                      gain: float = 1.0) -> FeedbackResult:
    """Equalize a crossed-AOD tweezer grid from measured intensities.

    measure            : function (row_amps, col_amps) -> (M, N) intensities of the
                         M x N real tweezers (a camera image, or a model).
    row_amps, col_amps : starting tone amplitudes of the row and column AODs.
    iters              : correction steps.
    gain               : fraction of each step's correction applied (below 1 when the
                         measurement is noisy).

    Each step fits the measured grid with a product r_i c_j (`separable_fit`) and
    multiplies the tone amplitudes by r^(-gain/2) and c^(-gain/2), since intensity
    goes as amplitude squared on each axis.
    """
    ra = np.asarray(row_amps, float).copy()
    ca = np.asarray(col_amps, float).copy()
    ra /= np.sqrt(np.mean(ra**2))
    ca /= np.sqrt(np.mean(ca**2))
    img = np.asarray(measure(ra, ca), float)
    out = FeedbackResult(ra, ca, img, [uniformity(img)], separable_floor(img))
    for _ in range(iters):
        r, c = separable_fit(img)
        ra = ra * r ** (-gain / 2)
        ca = ca * c ** (-gain / 2)
        ra /= np.sqrt(np.mean(ra**2))
        ca /= np.sqrt(np.mean(ca**2))
        img = np.asarray(measure(ra, ca), float)
        out.history.append(uniformity(img))
    out.row_amps, out.col_amps, out.intensity = ra, ca, img
    return out


# ---------------------------------------------------------------------------
# Phase continuity: the acoustic aperture
# ---------------------------------------------------------------------------


def aperture_time(config: PhysicsConfig = DEFAULT_CONFIG) -> float:
    """Time (s) the sound takes to cross the optical beam in the AOD (1/e^2 diameter).

    The beam that focuses to the waist w0 through the effective focal length F has a
    1/e^2 radius R = wavelength F / (pi w0) at the AOD, so the aperture time is
    2 R / v. About 4.7 us with the defaults (R = 1.5 mm).
    """
    tw, aod = config.tweezer, config.aod
    radius = tw.wavelength * aod.focal_length / (np.pi * tw.waist)
    return float(2 * radius / aod.acoustic_velocity)


def phase_jump_depth(t, dphi: float, t_cross: float = 0.0,
                     config: PhysicsConfig = DEFAULT_CONFIG,
                     t_aperture: float | None = None) -> np.ndarray:
    """Trap depth (relative) while a jump of the RF phase by `dphi` crosses the beam.

    The acoustic wave in the beam carries the old phase ahead of the jump and the
    new phase behind it. A fraction F of the Gaussian beam's field already has the
    new phase, so the field at the focus is (1 - F) + F exp(i dphi) and the depth
    is 1 - 2 F (1 - F) (1 - cos dphi): cos^2(dphi / 2) when the jump is at the
    centre (time `t_cross`). F = (1 + erf(2 (t - t_cross) / t_aperture)) / 2. The
    missing light goes into a broad halo, not the trap.
    """
    tau = aperture_time(config) if t_aperture is None else float(t_aperture)
    from scipy.special import erf

    F = 0.5 * (1 + erf(2 * (np.asarray(t, float) - t_cross) / tau))
    return 1 - 2 * F * (1 - F) * (1 - np.cos(dphi))


def phase_jump_field(x, t, dphi: float, t_cross: float = 0.0,
                     config: PhysicsConfig = DEFAULT_CONFIG,
                     t_aperture: float | None = None) -> np.ndarray:
    """Focal-plane field along the deflection axis while a phase jump crosses the beam.

    x : position (m) from the tweezer centre along that AOD's axis. Returns the
    complex field relative to the static peak,

        E(x, t) = exp(-u^2) [1 + (exp(i dphi) - 1) (1 + erf(2 (t - t_cross) / tau + i u)) / 2],

    with u = x / w0 and tau the aperture time: the Fourier transform of a Gaussian
    beam whose part behind the jump carries the extra phase. At x = 0 this is
    `phase_jump_depth`. When dphi = pi and the jump is at the centre the focus
    splits into two lobes at about +-0.92 w0, each 37% as bright as the tweezer.
    """
    from scipy.special import erf

    tau = aperture_time(config) if t_aperture is None else float(t_aperture)
    u = np.asarray(x, float) / config.tweezer.waist
    xd = 2 * (np.asarray(t, float) - t_cross) / tau
    behind = 0.5 * (1 + erf(xd + 1j * u))
    return np.exp(-u * u) * (1 + (np.exp(1j * dphi) - 1) * behind)


@dataclass
class PhaseJumpResult:
    """Atoms after a phase jump (`simulate_phase_jump`).

    survived : (N,) still bound to the tweezer.
    energy   : (N,) energy above the trap bottom in the focal plane (J); nan if lost.
    """

    survived: np.ndarray
    energy: np.ndarray

    @property
    def survival(self) -> float:
        return float(self.survived.mean())

    @property
    def temperature(self) -> np.ndarray:
        """E / (2 k_B), the temperature of a thermal atom in this 2D model (K)."""
        from ..physics.params import KB

        return self.energy / (2 * KB)

    def mean_temperature(self) -> float:
        t = self.temperature[self.survived]
        return float(t.mean()) if t.size else float("nan")

    def fraction_held(self, depth: float) -> float:
        """Fraction of all atoms still bound with less energy than `depth` (J): for
        example the depth of the static trap they are handed to next
        (`config.lattice.trap.depth`)."""
        e = np.nan_to_num(self.energy, nan=np.inf)
        return float(np.mean(self.survived & (e < depth)))


def simulate_phase_jump(dphi: float, temperatures=1000, config: PhysicsConfig = DEFAULT_CONFIG,
                        duration: float | None = None, rng=None,
                        t_aperture: float | None = None):
    """Atoms in a static tweezer while one tone's RF phase jumps by `dphi`.

    A classical Monte Carlo in the focal plane (x along the jumping AOD's axis, y
    along the other), in the potential -U0 |E(x, t)|^2 exp(-2 y^2 / w0^2) of
    `phase_jump_field`. The jump crosses the beam centre half way through
    `duration` (default 8 aperture times). Axial motion is left out: the axial
    period (69 us by default) is long compared with the crossing.

    temperatures : initial temperatures (K), or an int n for n atoms at the
                   configured initial temperature.
    Returns a `PhaseJumpResult`; temperatures are E / (2 k_B) above the trap bottom
    in this 2D model.
    """
    from ..physics.params import KB

    rng = np.random.default_rng(rng)
    if np.isscalar(temperatures) and float(temperatures).is_integer() and temperatures >= 1:
        temperatures = np.full(int(temperatures), config.losses.initial_temperature)
    T = np.asarray(temperatures, float)
    tw, m = config.tweezer, config.mass
    U0, w0 = tw.depth, tw.waist
    tau = aperture_time(config) if t_aperture is None else float(t_aperture)
    duration = 8 * tau if duration is None else float(duration)
    t_cross = duration / 2
    wr = tw.radial_frequency(m)

    def potential(x, y, t):
        e = phase_jump_field(x, t, dphi, t_cross, config, tau)
        return -U0 * np.abs(e) ** 2 * np.exp(-2 * y * y / w0**2)

    # thermal start in the static trap (harmonic sampling, unbound draws redrawn)
    x = np.empty(T.size)
    y = np.empty(T.size)
    vx = np.empty(T.size)
    vy = np.empty(T.size)
    todo = np.arange(T.size)
    for _ in range(100):
        if todo.size == 0:
            break
        kt = KB * T[todo]
        sx, sv = np.sqrt(kt / (m * wr**2)), np.sqrt(kt / m)
        px, py = rng.normal(size=(2, todo.size)) * sx
        qx, qy = rng.normal(size=(2, todo.size)) * sv
        e = 0.5 * m * (qx**2 + qy**2) - U0 * np.exp(-2 * (px**2 + py**2) / w0**2)
        ok = e < -0.02 * U0
        x[todo[ok]], y[todo[ok]], vx[todo[ok]], vy[todo[ok]] = px[ok], py[ok], qx[ok], qy[ok]
        todo = todo[~ok]
    if todo.size:
        raise RuntimeError("temperature too high to sample bound atoms")

    h = 1e-3 * w0

    def accel(x, y, t):
        ax = -(potential(x + h, y, t) - potential(x - h, y, t)) / (2 * h * m)
        ay = -(potential(x, y + h, t) - potential(x, y - h, t)) / (2 * h * m)
        return ax, ay

    dt0 = 2 * np.pi / wr / config.numerics.steps_per_period
    n_steps = max(8, int(np.ceil(duration / dt0)))
    dt = duration / n_steps
    ax, ay = accel(x, y, 0.0)
    for k in range(1, n_steps + 1):
        x += vx * dt + 0.5 * ax * dt * dt
        y += vy * dt + 0.5 * ay * dt * dt
        bx, by = accel(x, y, k * dt)
        vx += 0.5 * (ax + bx) * dt
        vy += 0.5 * (ay + by) * dt
        ax, ay = bx, by
    e = 0.5 * m * (vx**2 + vy**2) - U0 * np.exp(-2 * (x**2 + y**2) / w0**2)
    alive = e < 0
    return PhaseJumpResult(alive, np.where(alive, e + U0, np.nan))


def sites_in_band(bandwidth: float, config: PhysicsConfig = DEFAULT_CONFIG) -> int:
    """How many lattice sites one AOD can address within `bandwidth` (Hz)."""
    from .program import hz_per_site

    return int(np.floor(bandwidth / hz_per_site(config))) + 1

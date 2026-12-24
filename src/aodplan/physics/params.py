"""Physical parameters of the rearrangement hardware, in SI units.

Defaults follow Lu, Song et al., "Astigmatism-free 3D optical tweezer control for
rapid atom rearrangement", Optica Quantum 4, 241 (2026), doi:10.1364/opticaq.583554
(arXiv:2510.11451): 87Rb in 808 nm tweezers of depth
h x 20 MHz, waist 1.1 um, objective focal length 6.5 mm and an AOD acoustic velocity
of 650 m/s (which gives the paper's 8.1 um per MHz). The lattice pitch (3 um), the
loss channels and the initial temperature are typical values; change them to match
your apparatus.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

__all__ = ["H", "KB", "AMU", "Species", "Tweezer", "AOD", "Lattice", "Losses",
           "Numerics", "PhysicsConfig", "RB87", "DEFAULT_CONFIG", "FourAOD", "FOUR_AOD_CONFIG"]

H = 6.62607015e-34      # Planck constant (J s)
KB = 1.380649e-23       # Boltzmann constant (J/K)
AMU = 1.66053906660e-27  # atomic mass unit (kg)


@dataclass(frozen=True)
class Species:
    """The trapped atom."""

    name: str = "Rb87"
    mass_amu: float = 86.909180

    @property
    def mass(self) -> float:
        return self.mass_amu * AMU


RB87 = Species()


@dataclass(frozen=True)
class Tweezer:
    """A focused Gaussian tweezer (moving AOD tweezers and static traps alike).

    wavelength : trap light (m).
    waist      : 1/e^2 intensity radius at focus (m).
    depth_hz   : trap depth U0 / h (Hz).
    rayleigh   : Rayleigh range (m); by default pi w0^2 / wavelength.
    """

    wavelength: float = 808e-9
    waist: float = 1.1e-6
    depth_hz: float = 20e6
    rayleigh: float | None = None

    @property
    def depth(self) -> float:
        """Trap depth U0 in joules."""
        return H * self.depth_hz

    @property
    def z_r(self) -> float:
        if self.rayleigh is not None:
            return self.rayleigh
        return np.pi * self.waist**2 / self.wavelength

    def radial_frequency(self, mass: float) -> float:
        """Harmonic radial trap frequency omega_r (rad/s)."""
        return float(np.sqrt(4 * self.depth / (mass * self.waist**2)))

    def axial_frequency(self, mass: float) -> float:
        """Harmonic axial trap frequency omega_z (rad/s)."""
        return float(np.sqrt(2 * self.depth / (mass * self.z_r**2)))


@dataclass(frozen=True)
class AOD:
    """The crossed AOD pair and the optics after it.

    acoustic_velocity : sound speed in the AOD crystal (m/s).
    focal_length      : effective focal length F of the objective, referred to the
                        AOD (m). Position is X = (wavelength F / v) f.
    lens_sign         : (column axis, row axis) sign of the chirp lens for motion
                        toward +column / +row. Equal signs make motion along the
                        (+, +) diagonal astigmatism-free; flipping one sign (a
                        mirrored AOD or the other diffraction order) moves the clean
                        diagonal to (+, -).
    center_frequency  : RF frequency of lattice site (0, 0) on each axis (Hz).
    """

    acoustic_velocity: float = 650.0
    focal_length: float = 6.5e-3
    lens_sign: tuple[int, int] = (1, 1)
    center_frequency: tuple[float, float] = (75e6, 75e6)

    def meters_per_hz(self, wavelength: float) -> float:
        """Tweezer displacement per unit RF frequency (m/Hz)."""
        return wavelength * self.focal_length / self.acoustic_velocity

    @property
    def focus_per_velocity(self) -> float:
        """Focal shift per unit tweezer velocity, F / v (s): Z = (F/v) dX/dt."""
        return self.focal_length / self.acoustic_velocity

    @property
    def lens_fraction(self) -> float:
        """Share of the chirp lens Z = (F/v) dX/dt that reaches the atoms: 1 for a
        crossed pair, near 0 for four AODs (`FourAOD`)."""
        return 1.0


@dataclass(frozen=True)
class FourAOD(AOD):
    """Four AODs for in-plane moves: two counter-propagating pairs, 4f-relayed.

    The first crossed pair (Ax, Ay) is imaged, inverted, onto a second one (Bx, By),
    so the sound waves of Ax and Bx (Ay and By) run in opposite directions. From
    Lu, Song et al., Optica Quantum 4, 241 (2026), Table I:

        X   = (wavelength F / v) (f_Bx - f_Ax)
        Z_x = (wavelength F^2 / v^2) (df_Bx/dt + df_Ax/dt)     (and the same for y)

    Chirping the two AODs of a pair in opposite directions at the same rate moves the
    tweezer and cancels both lenses. The tweezer stays in the plane, unaberrated, in
    every direction. Only this in-plane mode is modelled: no axial motion.

    mismatch   : fractional difference between the two lenses of a pair (from
                 imperfect magnification of the 4f relay or unequal chirps). The lens
                 left over is mismatch / 2 of a crossed pair's. 0 is an ideal device.
    first_band : usable RF bandwidth of Ax and Ay (Hz). The first AODs have the
                 narrower band, because their deflection changes the angle of
                 incidence on the second ones. They play a single tone, so this
                 limits how far one move can go, not the size of the array.

    The atom-optics parameters are those of `AOD`, so the two architectures are
    compared at equal trap depth. Four AODs in series diffract less light than two;
    lower `Tweezer.depth_hz` to compare at equal laser power.
    """

    mismatch: float = 0.0
    first_band: float = 20e6

    @property
    def lens_fraction(self) -> float:
        return self.mismatch / 2.0

    def max_shift(self, wavelength: float) -> float:
        """Longest in-plane move along one axis (m): each AOD of a pair sweeps half
        the frequency difference, so 2 x first_band x (wavelength F / v)."""
        return 2.0 * self.first_band * self.meters_per_hz(wavelength)


@dataclass(frozen=True)
class Lattice:
    """The static trap array (for example made by an SLM).

    pitch     : site spacing (m).
    angle     : orientation of the lattice rows relative to the column AOD's axis,
                in degrees. 0: rows run along x, so moving along a row drives one
                AOD. 45: rows run along the AOD diagonal, so moving along a row
                ramps both AODs together (defocus without astigmatism), and moving
                along a column ramps them in opposite directions.
    trap      : the static traps. By default half as deep as the moving tweezers
                (h x 10 MHz): the moving tweezer is usually made deeper so that the
                atom follows it. Static traps as deep as the tweezer pull carried
                atoms out of even the clearest diagonal lanes (Tutorial 12).
    """

    pitch: float = 3e-6
    trap: Tweezer = field(default_factory=lambda: Tweezer(depth_hz=10e6))
    angle: float = 0.0

    def to_xy(self, rc) -> np.ndarray:
        """Lattice (row, col) offsets, in sites, to physical (x, y) in meters in the
        AOD frame (x along the column AOD, y along the row AOD)."""
        rc = np.asarray(rc, dtype=float)
        th = np.deg2rad(self.angle)
        r, c = rc[..., 0], rc[..., 1]
        x = c * np.cos(th) - r * np.sin(th)
        y = c * np.sin(th) + r * np.cos(th)
        return np.stack([x, y], axis=-1) * self.pitch

    @property
    def axis_aligned(self) -> bool:
        """True when the lattice rows and columns run along the AOD axes."""
        return abs((self.angle + 45.0) % 90.0 - 45.0) < 1e-9


@dataclass(frozen=True)
class Losses:
    """Loss and heating channels outside transport.

    initial_temperature : atom temperature after loading (K).
    transfer_time       : time for the two handoffs of a move together (s).
    transfer_survival   : survival of one handoff between static and moving traps
                          (each move has two: pickup and drop-off).
    transfer_heating    : temperature added per handoff (K).
    vacuum_lifetime     : background-gas lifetime (s).
    image_time          : duration of one image (s).
    image_survival      : survival of one image.
    image_heating       : an image leaves every atom this much above
                          `initial_temperature` (K). Fluorescence imaging with
                          polarization-gradient light cools the atoms while it lasts.
    collision_distance  : a moving tweezer passing closer than this (m) to an
                          occupied static site captures or kicks out its atom.
    empty_landing       : what an empty moving tweezer does to an atom it lands on:
                          "heat" (a handoff-like disturbance) or "evict" (loss, as
                          in the fast model).
    """

    initial_temperature: float = 15e-6
    transfer_time: float = 15e-6
    transfer_survival: float = 0.999
    transfer_heating: float = 1e-6
    vacuum_lifetime: float = 30.0
    image_time: float = 10e-3
    image_survival: float = 0.995
    image_heating: float = 5e-6
    collision_distance: float = 0.5e-6
    empty_landing: str = "heat"


@dataclass(frozen=True)
class Cooling:
    """A cooling cycle between moves: the AODs pause and laser light cools all atoms.

    An atom's excess energy decays as exp(-t / time_constant) toward `temperature`.
    The environment runs a cycle before a move when the controller expects one of the
    atoms it would lift to be at `threshold` or hotter. The controller predicts
    temperatures from the moves made so far; it never sees the simulated energies.

    threshold     : predicted temperature that triggers a cycle (K); None: never cool.
                    The default, 80 uK, is a mean energy of half a static trap's depth.
    duration      : length of one cycle (s). The cost of cooling is this time. Both
                    defaults come from a sweep (benchmarks/tune_cooling.py,
                    docs/physics.md).
    time_constant : 1/e time of the cooling (s). 1.1 ms was measured for polarization
                    gradient cooling of single 87Rb atoms in a tweezer (Chin, Steiner
                    and Kurtsiefer, Phys. Rev. A 96, 033406 (2017)).
    temperature   : where the cooling settles (K). Measured: 10 uK in that work, 12 uK
                    with EIT cooling (Chiu et al., Nature 646, 1075 (2025)). The
                    default is the loading temperature assumed here, a little warmer.

    Cooling light itself is taken to lose no atoms: with continuous polarization
    gradient cooling, Manetsch et al. (Nature 647, 60 (2025)) still measure an 18 minute
    lifetime. Vacuum loss goes on during a cycle.
    """

    threshold: float | None = 80e-6
    duration: float = 2e-3
    time_constant: float = 1.1e-3
    temperature: float = 15e-6

    @property
    def remaining(self) -> float:
        """Fraction of the excess energy left after one cycle."""
        import math

        return math.exp(-self.duration / self.time_constant)


@dataclass(frozen=True)
class Numerics:
    """Integration and sampling settings for the transport simulation.

    steps_per_period : time steps per radial trap period.
    kernel_atoms     : Monte Carlo trajectories per energy bin of a kernel.
    kernel_temps     : initial energies, as E / (3 k_B) in K, at which kernels are
                       tabulated. The hottest should be just below what a static trap
                       holds (160 uK by default); hotter atoms have already left it.
    """

    steps_per_period: int = 40
    kernel_atoms: int = 96
    kernel_temps: tuple[float, ...] = (5e-6, 15e-6, 30e-6, 50e-6, 75e-6, 100e-6, 125e-6, 150e-6)


@dataclass(frozen=True)
class PhysicsConfig:
    """Everything the physics simulation needs."""

    species: Species = field(default_factory=Species)
    tweezer: Tweezer = field(default_factory=Tweezer)
    aod: AOD = field(default_factory=AOD)
    lattice: Lattice = field(default_factory=Lattice)
    losses: Losses = field(default_factory=Losses)
    cooling: Cooling = field(default_factory=Cooling)
    numerics: Numerics = field(default_factory=Numerics)

    def replace(self, **changes) -> PhysicsConfig:
        """A copy with some top-level parts replaced."""
        return replace(self, **changes)

    @property
    def mass(self) -> float:
        return self.species.mass

    def site_to_meters(self, rc) -> np.ndarray:
        """Lattice (row, col) to physical (x, y) in the AOD frame (meters)."""
        return self.lattice.to_xy(rc)

    def key(self) -> str:
        """A short stable hash of the configuration (for caches)."""
        import hashlib

        same = replace(self, cooling=None)          # cooling does not change a move
        return hashlib.sha1(repr(same).encode()).hexdigest()[:12]


DEFAULT_CONFIG = PhysicsConfig()

#: The same optics and atoms with four AODs instead of a crossed pair.
FOUR_AOD_CONFIG = DEFAULT_CONFIG.replace(aod=FourAOD())

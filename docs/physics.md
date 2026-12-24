# The physics referee (v2)

Version 2 grades a planner by simulating what its plan does to the atoms. The fast
model of v1 (`aodplan.simulate`, [rules.md](rules.md)) stays available for quick
tests. Tutorials 9 to 15 walk through everything here, and Tutorial 22 the RF drive.

## Units and conventions

* **Physics in SI.** Lengths in m, times in s, frequencies in Hz, energies in J,
  temperatures in K. A trap depth is given in frequency units (`Tweezer.depth_hz`,
  depth = h × depth_hz). Result tables quote ms, µs and µK.
* **Planners in lattice sites.** Sites are (row, col). `RectMove(r0, c0, M, N, dr, dc)`
  lifts the M rows × N columns whose top-left site is (r0, c0) and shifts them by dr
  rows and dc columns.
* **AOD frame.** The column AOD moves tweezers along x, the row AOD along y. With
  `Lattice(angle=0)`, site (r, c) sits at x = c × pitch, y = r × pitch; see
  [Array orientation](#array-orientation) for turned arrays.
* **RF.** Site (0, 0) sits at `AOD.center_frequency` on both axes, and frequency
  rises with x and y at `rf.hz_per_site()` per site (371 kHz by default:
  f = f_center + x / (λF/v)). A real array should be centred in the AOD's band
  (Tutorial 22).
* **Temperatures** of single atoms are energies: E / (3 k_B) above the trap bottom in
  the 3D transport model, E / (2 k_B) in the 2D focal-plane model of phase jumps
  (`rf.correction`).

## Workflow of one shot

1. **Load and image.** Random loading; an image (time, loss, heating).
2. **Plan.** Any `Planner`, on the imaged occupancy.
3. **Schedule.** Each move gets a path kind and a duration (`env.scheduler`).
4. **Compile.** Per move and axis: tone start frequencies, start phases and one
   shared minimum-jerk offset trajectory (`rf.program`). Nothing is sampled.
5. **Execute.** Pickup handoff, kicks and captures of static atoms by the passing
   tweezers, transport (per-atom sampling from a cached Monte Carlo kernel),
   landing, drop-off handoff, vacuum loss for every atom (`env.episode`). A cooling
   cycle comes first if an atom to be lifted is expected to be hot.
6. **Feedback.** Image again; if the target is not full and rounds remain, plan
   again on the new image.
7. **Grade.** Fill, defects, losses by cause, time, temperatures and a cost
   (`GradeWeights`).

Images and moves draw from separate random streams seeded by the shot. On a given
shot, every planner's k-th image therefore loses the same sites (common random
numbers), so the difference between two planners on the same shots reflects what
they did, not which atoms the camera happened to lose. Moves' losses still differ
between planners. A shot's random numbers depend only on its seed, so benchmark runs can be
split by shot and merged. One small exception to exact reproducibility: the scheduler adds
atoms to its survival curves as it uses them, so with a different cache a move can get the
neighbouring duration. In a check of 40 shots with an empty and a well-used cache, 38 were
identical and the others differed by less than 0.2 ms.

## Optics of the moving tweezer

* **Position.** X = (λF/v) f per axis. Defaults (Lu, Song *et al.*,
  Optica Quantum 4, 241 (2026)): λ = 808 nm, F = 6.5 mm, v = 650 m/s, so 8.08 µm per MHz, and
  371 kHz per 3 µm site.
* **Chirp lens.** A chirping AOD is a cylindrical lens. In the tweezer plane the
  focus of that axis shifts along the beam by Z = s (F/v) dX/dt, with s = ±1 set by
  the AOD orientation (`AOD.lens_sign`); here 10 µm per m/s. The model uses the
  instantaneous velocity. That is valid when moves are long compared with the
  acoustic transit time across the beam, a few µs.
* **Astigmatic Gaussian trap.** U = −U0 (w0/w_x)(w0/w_y) exp(−2x²/w_x² − 2y²/w_y²),
  with w_x(z) = w0 √(1 + ((z − Z_x)/z_R)²) and the same for y. Defaults: 87Rb,
  U0 = h·20 MHz (0.96 mK), w0 = 1.1 µm, z_R = πw0²/λ = 4.7 µm. Radial trap frequency
  88 kHz, axial 14.5 kHz.
* **Crossed pair of two AODs.** One AOD per axis, so each axis's focus follows its
  own chirp: Z_x = s_x (λF²/v²) df_x/dt and Z_y = s_y (λF²/v²) df_y/dt, the
  single-AOD case of Lu *et al.*'s Table I. Ramping one AOD gives astigmatism plus
  half as much mean defocus. Ramping both at the same rate (a diagonal move) shifts
  both foci together: the tweezer rises out of the plane with no astigmatism.
  Ramping them in opposite directions gives pure astigmatism in the plane. Which
  diagonal is the clean one depends on `AOD.lens_sign`. On long fast moves it is the
  combination of defocus and astigmatism, as one ramped AOD makes, that loses atoms:
  either part alone is survivable (Tutorial 11, using `simulate_transport(...,
  lens=...)` to keep one part). `tests/test_physics.py`
  checks the formula against the chirps of the compiled RF program.

* **Four AODs** (`FourAOD`) cancel both lenses; see [architectures.md](architectures.md).

## Array orientation

`Lattice(angle=θ)` turns the array by θ relative to the AODs: site (r, c) sits at
x = (c cos θ − r sin θ)·pitch, y = (c sin θ + r cos θ)·pitch. At 45° a move along a
lattice row ramps both AODs the same way (the clean diagonal) and a move along a
column ramps them in opposite directions.

A crossed pair makes a tweezer at every combination of an x tone and a y tone. Only
when the array is aligned with the AODs (θ a multiple of 90°) is a lattice rectangle
such a tone grid. In a rotated array the sites of a row of 4 have 4 different x and
4 different y coordinates, so the tones make 16 tweezers, 12 of them unwanted
(`MoveProgram.extra_tweezers`). The environment therefore splits every planned move
into single-atom moves in a rotated array (`env.realizable_moves`), the atom
furthest along the move first. Planners still plan in lattice coordinates.

## Transport simulation

Classical point atoms, integrated by velocity Verlet at 40 steps per radial period.
The potential is the moving astigmatic tweezer plus the static traps of nearby
lattice sites, which exist whether or not they hold an atom. `simulate_transport` starts
from a thermal cloud by default (harmonic sampling, unbound draws rejected), or from
atoms of definite energy (`ensemble="energy"`). An atom survives if it is
bound to the tweezer at the end and its energy is below the depth of the static trap
it is set down in (half the tweezer's, by default). The static traps at the move's own start and end sites are left
out; the handoffs there are their own loss channel.

**Paths** (`physics.trajectory`) are piecewise minimum-jerk with rest at every
waypoint. Segment durations scale as √length. Other ramp profiles (`PROFILES`:
cycloidal, cosine, cubic, constant acceleration, linear) are available for
single-move studies through `make_path(..., profile=...)`, `simulate_transport`,
`build_kernel` and `KernelCache(profile=...)`, and RF programs follow the path's
profile. Under the chirp lens the peak speed sets the loss on fast moves, so ramps
with a lower peak speed than minimum jerk (cubic 1.5, cosine 1.57, minimum jerk
1.875 times the mean) keep every atom 5 to 15% sooner (Tutorial 22). The scheduler
and the episode use minimum jerk.

* `"L"`: lift half a site diagonally, column leg, row leg, set down. The legs run
  between rows and columns, 1.5 µm from the sites.
* `"straight"`: lift by the half-site offset that keeps the straight segment clearest
  of sites, travel, set down. Diagonal lanes pass 1.06 µm from sites.

**Kernels** (`physics.kernel`). All tweezers of an aperture share the same chirp, and
the lattice is the same from every site. So an atom's fate depends only on the
motion class (path kind, shift, duration on a 5 µs grid) and its energy. A kernel holds
the outcomes of 96 simulated atoms at each of eight input energies, E/3k_B from 5 to
150 µK (a static trap holds up to 160 µK). An atom in the environment takes the outcome of
a random one of them from a neighboring energy: lost, or its energy changed by as much.
Shifts (dr, dc) and (−dr, −dc) share one kernel. `KernelCache` keeps kernels in memory and,
on disk (`~/.cache/aodplan`, or the folder in `AODPLAN_KERNEL_DIR`).

**Each atom keeps its own energy.** Energies are drawn from a thermal distribution at
loading and then only change by what happens to the atom: a single trapped atom does not
thermalise between moves. Versions up to 2.7.0 redrew every atom from a thermal
distribution at each move, which lost far too many of the atoms that were moved several
times (see the changelog for 2.8.0). `tests/test_physics.py` checks that repeated kernels
reproduce a simulation that follows each atom.

## Cooling between moves

Atoms that are moved again and again heat up. They then need slower moves, and some are
lost. The environment can pause the AODs for a **cooling cycle**: laser light cools all
atoms at once in their static traps (`Cooling`, part of `PhysicsConfig`).

**Cost.** A cycle takes 2 ms. Excess energy decays as exp(−t / 1.1 ms), so 16% of it is
left. The numbers come from experiments:

| What | Value | Source |
|---|---|---|
| 1/e time of polarization-gradient cooling, single 87Rb atom in a tweezer | 1.1(1) ms | [Chin, Steiner and Kurtsiefer 2017](https://doi.org/10.1103/PhysRevA.96.033406) |
| Temperature it reaches | 10.4(6) µK | same; linearly polarised trap |
| Temperature with EIT cooling during rearrangement, 87Rb array | 12 µK | [Chiu *et al.* 2025](https://doi.org/10.1038/s41586-025-09596-6) |
| Lifetime under continuous cooling light, Cs array | 17.7(2) min | [Manetsch *et al.* 2025](https://doi.org/10.1038/s41586-025-09641-4) |

The model cools toward 15 µK, the loading temperature, which is a little warmer than
measured. It takes the light itself to lose no atoms (the last row). Vacuum loss goes on
during a cycle. Time to switch fields or beams is not included. Chiu *et al.* cool *during*
the moves, which would cost no time at all; we do not assume that.

**When to cool.** A cycle runs before a move if an atom the move would lift is expected to be
at 80 µK or hotter. A controller cannot see energies, so it predicts them: the state keeps an
expected temperature for each atom, updated with the average heating of every move
(`ArrayState.expected`). The scheduler uses the same prediction.

The threshold balances two costs. A one-site move of an atom at 20 µK takes 0.1 ms. The extra
time (and expected loss) at higher temperatures, and the number of such moves after which a
2 ms cycle has paid for itself:

| Temperature | Extra cost per move | Moves to earn back a cycle |
|---:|---:|---:|
| 40 µK | 0.06 ms | 36 |
| 60 µK | 0.11 ms | 18 |
| 80 µK | 0.32 ms | 6 |
| 100 µK | 0.39 ms | 5 |

The cost jumps between 60 and 80 µK, where the mean energy reaches half the depth of a static
trap. Full simulations agree. `benchmarks/tune_cooling.py` played `flow_fly`, the planner
that moves atoms most often, on three shots of each full-size task that the benchmarks do not
use. Motion plus cooling time (ms):

| Threshold | 50 × 200, 1 ms cycle | 2 ms | 3 ms | 100 × 100, 1 ms cycle | 2 ms | 3 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 40 µK | 447 | 474 | 520 | 438 | 523 | 652 |
| 60 µK | 430 | 449 | 464 | 403 | 459 | 487 |
| **80 µK** | 427 | **430** | 438 | 369 | **392** | 412 |
| 100 µK | 452 | 449 | 449 | 384 | 388 | 385 |
| never | 472 | | | 436 | | |

With a 2 ms cycle, 80 µK is best on one array and within 1% of the best on the other. (If a
cycle took 3 ms, 100 µK would be the better threshold on the square.) A 1 ms cycle would save
1% to 6% more; we keep 2 ms as a margin for a cycle that cools less well than the best
published one.

**Images also cool.** Fluorescence imaging uses the same light, and an image lasts nine time
constants. After an image every atom is at 20 µK.

## Static atoms and collisions

* **Kicks.** A tweezer passing a static atom at distance b and speed u transfers
  Δp = U (4b/w²) e^(−2b²/w²) (w/u) √(π/2). The atom keeps Δp²/2m · e^(−ω²τ²/2), with
  τ = w/(√2 u) and ω the static trap frequency.
* **Captures.** A pass closer than 0.5 µm (`Losses.collision_distance`) loses the
  static atom. If that tweezer carried an atom, it is lost too.
* **Landing.** A carried atom landing on an atom loses both. An empty tweezer landing
  on an atom heats it (`empty_landing="heat"`), or evicts it as in the fast model
  (`"evict"`). Atoms carried off the array are lost.
* **Boiling.** An atom with more energy than its static trap is deep is lost.

## Other losses (defaults, `Losses`)

| Channel | Default |
|---|---|
| Loading temperature | 15 µK |
| Handoff | survival 0.999 each (two per move), +1 µK each, 15 µs for both |
| Image | 10 ms, survival 0.995, leaves the atoms at 20 µK |
| Cooling cycle | 2 ms, when an atom to be lifted is expected at 80 µK or more |
| Vacuum | lifetime 30 s, applied during moves and images |
| Static traps | half the moving tweezer's depth (h·10 MHz) |

## Scheduling

`SurvivalScheduler` measures, once per motion class (path kind, shift), the transport
survival S(T) of thermal clouds at 20, 25, 30, 40, 60, 80, 100 and 120 µK on a geometric
grid of durations (40 µs to 1.2 ms in 14 steps, 96 Monte Carlo atoms per point, 384 at the
points that decide a choice). With the default rule, `"cost"`, a move gets the duration that
minimises T + 10 ms × (sum over the carried atoms of 1 − S(T), interpolated to each atom's
expected temperature): the time plus the expected price of the lost atoms at the grading's
cost of a defect. This is robust to survival curves that
level off just below 1, as long moves through the lattice do, where a fixed target
would pick a point by Monte Carlo noise. Rule `"target"` instead takes the shortest
duration with S ≥ `target` for the hottest carried atoms, there and at the next grid point. The scheduler considers
the L and straight paths and takes the cheaper, skipping a straight path that would
capture a static atom. Curves are cached in memory and, in the same folder,
on disk (one file per configuration, which processes can share).
`TimeLawScheduler` reproduces the fast model's timing for comparison.

## Grading

`EpisodeResult.cost(GradeWeights())` is in milliseconds:

* rearrangement time (motion, images and cooling cycles);
* plus 10 ms per empty target site;
* optionally plus a cost per µK of mean target temperature and the planner's own
  run time.

`summary()` gives every metric, including losses by cause.

## Known simplifications

* The lens follows the instantaneous chirp. There is no acoustic transit delay or
  aperture averaging.
* The tweezer power is constant. There is no diffraction-efficiency variation
  across the band and no RF passband edge in the referee; `rf.correction` models
  both for analysis (Tutorial 22).
* Crossed-pair tones are not checked against the AODs' bandwidth. At 371 kHz per site, a 30 MHz
  band holds about 80 sites per axis (`rf.correction.sites_in_band`);
  `WaveformProgram.frequency_range()` reports the band a plan needs.
* The RF drive is ideal: phases continuous, no chain phase response. What a phase
  jump does to the atoms is analysed in `rf.correction` (Tutorial 22), not fed into
  the referee.
* Handoffs are a fixed survival and heating, not simulated.
* A cooling cycle has no overhead beyond its 2 ms, and all atoms cool at the same rate
  whatever their trap.
* Four-AOD moves longer than one first-band sweep allows (323 µm, 107 sites) are not
  refused by the environment; `rf.compile_move` refuses them.
* Static atoms feel passing tweezers through the impulse approximation, not a full
  simulation.
* Ghost tweezers (`aodplan.waveform`) are analysed but not yet fed into the atom
  temperatures.
* Imaging is perfect: no false positives or negatives.
* Gravity is ignored.

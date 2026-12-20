# The physics referee (v2)

Version 2 grades a planner by simulating what its plan does to the atoms. The fast
model of v1 (`aodplan.simulate`, [rules.md](rules.md)) stays available for quick
tests. Tutorials 9 to 14 walk through everything here.

## Workflow of one shot

1. **Load and image.** Random loading; an image (time, loss, heating).
2. **Plan.** Any `Planner`, on the imaged occupancy.
3. **Schedule.** Each move gets a path kind and a duration (`env.scheduler`).
4. **Compile.** Per move and axis: tone start frequencies, start phases and one
   shared minimum-jerk offset trajectory (`rf.program`). Nothing is sampled.
5. **Execute.** Pickup handoff, kicks and captures of static atoms by the passing
   tweezers, transport (per-atom sampling from a cached Monte Carlo kernel),
   landing, drop-off handoff, vacuum loss for every atom (`env.episode`).
6. **Feedback.** Image again; if the target is not full and rounds remain, plan
   again on the new image.
7. **Grade.** Fill, defects, losses by cause, time, temperatures and a cost
   (`GradeWeights`).

## Optics of the moving tweezer

* **Position.** X = (λF/v) f per axis. Defaults (Lu, Song *et al.*,
  arXiv:2510.11451): λ = 808 nm, F = 6.5 mm, v = 650 m/s, so 8.08 µm per MHz, and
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
* **Crossed pair.** Moving one axis gives astigmatism plus defocus. Moving both
  equally gives pure defocus along one diagonal and pure astigmatism along the other.

## Transport simulation

Classical point atoms, integrated by velocity Verlet at 40 steps per radial period.
The potential is the moving astigmatic tweezer plus the static traps of nearby
lattice sites, which exist whether or not they hold an atom. Initial conditions are
thermal (harmonic sampling, unbound draws rejected). An atom survives if it is
bound to the tweezer at the end. Its temperature is E/(3k_B), with E measured from
the trap bottom. The static traps at the move's own start and end sites are left
out; the handoffs there are their own loss channel.

**Paths** (`physics.trajectory`) are piecewise minimum-jerk with rest at every
waypoint. Segment durations scale as √length.

* `"L"`: lift half a site diagonally, column leg, row leg, set down. The legs run
  between rows and columns, 1.5 µm from the sites.
* `"straight"`: lift by the half-site offset that keeps the straight segment clearest
  of sites, travel, set down. Diagonal lanes pass 1.06 µm from sites.

**Kernels** (`physics.kernel`). All tweezers of an aperture share the same chirp, and
the lattice is the same from every site. So an atom's fate depends only on the
motion class (path kind, shift, duration on a 5 µs grid) and its temperature. A
kernel tabulates survival and output temperature against input temperature. Shifts
(dr, dc) and (−dr, −dc) share one kernel. `KernelCache` keeps kernels in memory and,
under `AODPLAN_KERNEL_DIR`, on disk.

## Static atoms and collisions

* **Kicks.** A tweezer passing a static atom at distance b and speed u transfers
  Δp = U (4b/w²) e^(−2b²/w²) (w/u) √(π/2). The atom keeps Δp²/2m · e^(−ω²τ²/2), with
  τ = w/(√2 u) and ω the static trap frequency.
* **Captures.** A pass closer than 0.5 µm (`Losses.collision_distance`) loses the
  static atom. If that tweezer carried an atom, it is lost too.
* **Landing.** A carried atom landing on an atom loses both. An empty tweezer landing
  on an atom heats it (`empty_landing="heat"`), or evicts it as in the fast model
  (`"evict"`). Atoms carried off the array are lost.
* **Boiling.** An atom hotter than the static trap depth (in E/3k_B) is lost.

## Other losses (defaults, `Losses`)

| Channel | Default |
|---|---|
| Loading temperature | 15 µK |
| Handoff | survival 0.999 each (two per move), +1 µK each, 15 µs for both |
| Image | 10 ms, survival 0.995, +5 µK |
| Vacuum | lifetime 30 s, applied during moves and images |
| Static traps | half the moving tweezer's depth (h·10 MHz) |

## Scheduling

`SurvivalScheduler` gives each move the shortest duration on a geometric grid
(20 µs to 3 ms) at which the transport survival reaches `target` (0.999). Survival
is judged at the temperature of the hottest atom in the aperture, rounded up to a
bin (30 µK × 1, 2, 4, …). It considers the L and straight paths and takes the faster,
skipping a straight path that would capture a static atom.
Results are cached per motion class, and on disk under `AODPLAN_KERNEL_DIR`.
`TimeLawScheduler` reproduces the fast model's timing for comparison.

## Grading

`EpisodeResult.cost(GradeWeights())` is in milliseconds:

* rearrangement time (motion plus images);
* plus 10 ms per empty target site;
* optionally plus a cost per µK of mean target temperature and the planner's own
  run time.

`summary()` gives every metric, including losses by cause.

## Known simplifications

* The lens follows the instantaneous chirp. There is no acoustic transit delay or
  aperture averaging.
* The tweezer power is constant. There is no diffraction-efficiency variation
  across the band and no RF passband edge.
* Handoffs are a fixed survival and heating, not simulated.
* Static atoms feel passing tweezers through the impulse approximation, not a full
  simulation.
* Ghost tweezers (`aodplan.waveform`) are analysed but not yet fed into the atom
  temperatures.
* Imaging is perfect: no false positives or negatives.
* Gravity is ignored.

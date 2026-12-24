# Changelog

## 2.8.0 (2026-12-23)

A bug fix in the full simulation that changes its results, and a model of laser cooling.

- **Fixed: atoms got a new random energy at every move.** The state keeps one number per
  atom, its energy written as a temperature. Up to 2.7.0 the transport kernels read that
  number as the temperature of a thermal cloud and drew the atom's energy again at every
  move, so an atom that was moved several times had several chances to land in the hot tail
  and be lost. Kernels now start atoms at a definite energy (`sample_energy`,
  `simulate_transport(ensemble="energy")`), and an atom keeps its energy between moves.
  All full-simulation results changed. The largest change: `flow_fly`, which moves the same
  atoms many times, went from last to second on the 100 x 100 array (score 3,328 to 649,
  with the cooling described next). Single-move results, the fast formula and the refill
  benchmark are not affected.
- **Cooling cycles** (`physics.Cooling`). The AODs pause for 2 ms when a move would lift an
  atom expected at 80 µK or more, and laser light cools all atoms. The time constant comes
  from published experiments, the threshold from a sweep (`benchmarks/tune_cooling.py`,
  docs/physics.md). `EpisodeResult.coolings` and `cooling_time` report them, and the score
  includes the time. Images leave the atoms at 20 µK instead of adding 5 µK.
- **The scheduler no longer sees simulated energies.** It uses a temperature predicted from
  the moves made so far (`ArrayState.expected`), interpolates survival between eight
  temperatures, and adds up the expected loss over the atoms a move carries.
- Full-size results now average 10 shots instead of 3, and the published algorithms' physics
  results 30 instead of 6.
- Survival curves are cached in an append-only file. Rewriting the old one took a third of
  the run time on large arrays.
- Fixed: `relay` could reuse the geometry of a layout that no longer exists when several
  layouts are created in one process.
- The docs say more plainly which published algorithms do not match their papers' numbers,
  and that the six earlier ports are simplified.

## 2.7.0 (2026-12-22)

Four AODs, a faster physics simulation, and plainer docs.

- **Four-AOD architecture** for in-plane 2D moves (`physics.FourAOD`,
  `FOUR_AOD_CONFIG`; Lu, Song et al. 2026): counter-chirped pairs that cancel the
  chirp lens. RF programs for the four AODs (`rf.four_aod`), `program.sample` and
  `program.tweezers` for both architectures, and a wave-optics check
  (`rf.wavefront`). Every planner, the scheduler and the benchmarks run on it
  (`Environment(FOUR_AOD_CONFIG)`, `evaluate.py --arch four`).
- `benchmarks/run_architectures.py`, docs/architectures.md and Tutorial 23 compare the
  two architectures.
- **The physics simulation is about 10 times faster**: the atom integrator is compiled
  with numba (new dependency; numpy fallback; same trajectories to rounding). Survival
  curves and kernels are now kept in `~/.cache/aodplan` by default. A 10,000-site shot
  went from hours to minutes the first time, and seconds after that.
- **The refill benchmark no longer refers to Shor's algorithm.** It never simulated
  one: it simulates atom losses, random logical gates and refills. Tasks are now
  `refill_1000us`, `refill_750us`, `refill_550us` and `refill_today`; `ShorWorkload` is
  `GateWorkload` and `shor_resources` is `circuit_size`. The cost is the number of
  empty qubit sites per round. The extrapolated "time to a correct answer" and success
  probability are gone. Tutorial 18 is renamed.
- README rewritten.
- Fixed: RF phases after the end of a move (`AxisProgram.phases` for t past the end).

## 2.6.0 (2026-12-21)

The RF drive, ramp shapes, and a review from the point of view of an experimentalist
testing movement protocols on two crossed AODs.

- `aodplan.rf.correction`: crest factor and PAPR of a tone comb; phases by iterative
  clipping (`optimize_phases`, Van der Ouderaa, Schoukens and Renneboog 1988) and
  by search against the ghost model (`minimize_ghosts`); a model AOD efficiency
  curve (`DiffractionEfficiency`); open-loop equalization (`equalize`); camera
  feedback for a crossed pair (`feedback_equalize`) and the limit per-axis
  amplitudes can reach (`separable_fit`, `separable_floor`); the AOD aperture time,
  the focal field while an RF phase jump crosses the beam (`phase_jump_depth`,
  `phase_jump_field`) and a Monte Carlo of the atoms through it
  (`simulate_phase_jump`); `sites_in_band`.
- Tone programs: per-tone amplitudes (`AxisProgram.amplitude`), synthesized samples
  (`AxisProgram.samples`, optionally with amplitudes that follow frequency to hold
  the trap depth across an efficiency curve), and the band a move or plan uses
  (`frequency_range`).
- Ramp profiles (`physics.PROFILES`: minimum jerk, cycloidal, cosine, cubic,
  constant acceleration, linear) for paths, transport simulations, kernels
  (`KernelCache(profile=...)`) and RF programs. The referee keeps minimum jerk.
  Under the chirp lens the cubic and cosine ramps keep every atom 5 to 15% sooner,
  because their peak speed is lower.
- `physics.simulate_depth_change`: atoms in a static tweezer whose depth changes
  (dips, flicker, release and recapture).
- `waveform.axis_spectrum` takes tone amplitudes and an efficiency curve. The ghost
  pictures use the physics referee's 1.1 µm waist (they used 0.8 µm).
- Tutorial 22: driving the AODs (samples, crest factor, a rigid sweep keeps it,
  chain phase response, the AOD band, equalization and its separable floor, depth
  through a sweep, phase jumps and the aperture time, ramp shapes).
- Docs: units and conventions (docs/physics.md); the RF drive (docs/hardware.md);
  the AOD band limit and the ideal RF drive listed as simplifications; Lu, Song et
  al. cited as Optica Quantum 4, 241 (2026). `CITATION.cff` uses a valid schema
  version (1.2.0) and cites that paper.

## 2.5.0 (2026-12-21)

Nineteen more published rearrangement algorithms, each benchmarked on the scenario
its paper designed it for.

- One moving tweezer (`planners.single_tweezer`): `barredo2016`,
  `ohl_de_mello2019`, `schymik2020_compression`, `schymik2020_lsap1`,
  `schymik2020_lsap2`, `sheng2021_asa`, `sheng2021_hca`, `elsabeh2023_aro`. They
  keep their papers' rule that a tweezer must not pass a filled trap (blocked moves
  are split), so their move counts are the papers'.
- Several tweezers (`planners.multi_tweezer`): `endres2016`, `ebadi2021`,
  `cimring2023_redrec`, `afiouni2025_bird`, `zhu2024_pca`, `savola2025_atlas`,
  `sturm2026`, `harle2026_parhungarian`, `harle2026_parlbap`; and, through the
  authors' own atommovr code (optional; install it from
  github.com/bernienlab/atommovr), `vala2005_bc`
  (Balance & Compact) and `harle2026_genbalance`. `aodplan.planners.PUBLISHED`
  names all nineteen.
- `ParallelMove`: one AOD operation as a paper counts it (every atom to its own
  destination at once). `legalize` splits it into rigid rectangles in a safe order
  (`split_parallel`); the benchmark records the paper's operation count as
  `ideal_moves`.
- `aodplan.scenarios`: 20 scenarios (array, target, loading) taken from the papers,
  with the planners each paper proposed, a note on every number's source and a
  shrunken version for the physics referee. `benchmarks/run_literature.py` runs
  them under both referees; `benchmarks/paper_check.py` checks the
  reimplementations against the numbers their papers report. Results in
  docs/literature.md and `benchmarks/results/literature_*.csv`.
- Every published planner fills its target on every feasible shot of its own
  scenario without losing an atom. Under this package's rules (rigid rectangles,
  fly-through transit) none is faster than `flow_fly` on its own 2D scenario: from
  1.2 times its time (LSAP1, red-rec) to 11 times (the Tetris port); `endres2016`
  beats it on the 1D chain.
- Citations with DOIs for every planner in docs/planners.md, and the algorithms
  looked at but not implemented (SLM-based, learned, dual-species, HiPARS,
  supercharging), with the reason.
- Tutorial 21: the scenarios, one paper close up, what a parallel paper's move is,
  and the results.

## 2.4.0 (2026-12-20)

`relay`, an operational planner designed against the bounds of the machine.

- `relay` (`aodplan.ops.relay`): refills as a multiple-choice knapsack over each
  band's window (each hole valued by the drop in its patch's logical error, a few
  candidate spares each, lines of holes as one tone-grid move); restocks the most
  valuable spare sites (`ops.spare_values`) with collision-free column shifts that
  close a lane gap at any depth in one short move, and lane-row fills; moves atoms
  down the reservoir during the round. Keeps the projected machine supplied down to
  a 0.55 ms window on every seed tried (0.5 ms on two of four), against 0.65 ms for
  `staged`; the time to a correct answer of Shor for 15 drops to 8.4 minutes, 6%
  below the best `staged` reaches and 19% below either at 1 ms.
- New task `shor15_tight` (0.55 ms window). Benchmark tables and the window sweep in
  `benchmarks/results/ops_*.csv`.
- The operational referee refuses moves that set an atom down on an empty site
  inside a patch (gate sites, inside the Rydberg blockade range of the qubits
  around). No shipped planner did this; it closes a loophole an optimizer could use.
- Bounds in docs/operation.md: refill work per band per round with every lane full,
  and the no-hole error floor per window.
- Tutorial 20: diagnosing a planner, bounding the problem, and building `relay`.
- `MachineLayout.live` and `spare_slots` are cached (planners that read them in loops
  run several times faster).

## 2.3.0 (2026-12-20)

Operation: a running error-corrected machine that loses atoms every round, planners
that replace them in real time, and a second benchmark. The benchmarks are now
**Preparation** (fill an array: `Benchmark`, `PhysicsBenchmark`) and
**Operational** (keep a running machine supplied: `ops.OperationalBenchmark`).

- `aodplan.ops`: a 10,000-site machine (`MachineLayout.standard`): a loading zone,
  a reservoir, 12 rotated surface-code patches of distance 11 with interleaved
  ancillas, spare lanes between them, and four AOD bands.
- `ops.Machine.run(planner, rounds)`: losses each round (common random numbers
  across planners), transversal CNOTs between neighboring patches every logical
  step, loss detection, the planner's refill moves within a window per band (moves
  in the reservoir may run during the round), reloads, and a logical-error estimate
  per round extrapolated to the whole algorithm (failures, success, wall-clock,
  expected time to a correct answer).
- `ops.GridMove`: sparse tone-grid moves (any rows x any columns), the moves an AOD
  pair makes next to live qubits; an empty tweezer set down on an atom leaves it.
- `ops.TransportTable` and `scripts/build_transport_table.py`: move durations and
  losses measured by the physics referee's survival curves, at loss-free durations
  where they are not much slower.
- `ops.TODAY` and `ops.PROJECTED`: hardware parameters from Bluvstein et al. 2025,
  Chiu et al. 2025, Manetsch et al. 2025 and others (docs/operation.md);
  `ops.CodeModel` (logical error and code distance); `ops.ShorWorkload` and
  `ops.shor_resources` (Shor's algorithm for an n-bit modulus, from Gidney and
  Ekera 2021).
- Operational planners `idle`, `refill_nearest`, `refill_lines`, `staged`; specs
  and files as for Preparation planners (`ops.get_op_planner`); `ops.Budget`.
- `ops.OperationalBenchmark`, tasks `shor15`, `shor15_fast`, `shor15_today`;
  `scripts/operate.py`; tables work with `aodplan.benchmark.compare`.
- `examples/my_ops.py`; docs/operation.md; tutorials 17-19.
- `aodplan.planners.base.load_object` (the file and module import behind specs).

## 2.2.0 (2026-12-20)

A new planner that beats `net_fly`, and a short path from a planner idea to a
trained CNN.

- `flow_fly`: `net_fly`'s search, but each move is valued by how much it lowers an
  estimate of the work left (each hole's price of being filled on its own), per
  unit cost. That lets it make moves `net_fly` never makes, which slide holes
  toward the reservoir (conveyors and gravity windows), and fill the expensive
  holes first. Each carried target atom is priced (`c_carry`, by default
  `carry_price(n_target)`), because the hardware can drop it at every handoff.
- `cnn_flow`: the policy CNN trained on `flow_fly`, shipped as
  `cnn/weights/policy_flow_fly_c32.npz`.
- Planner specs everywhere a name goes: `net_fly(c_kill=10)`,
  `my_planners.py:fn`, `my_pkg.module:fn(k=3)`. Imported on demand, so they work
  in worker processes and scripts; named by the spec in benchmark tables.
- `aodplan.check_planner`: one call checks that a planner fills targets, leaves its
  input alone, makes legal moves and is deterministic, and prices it against
  `net_fly`.
- `aodplan.benchmark.compare`: paired differences and standard errors against a
  baseline, for fast-model and physics tables.
- `scripts/distill.py`: traces, training, choice of candidate scoring and
  student-versus-teacher comparison in one resumable command, for any planner spec.
- `scripts/evaluate.py`: `--referee fast|physics`, planner specs, and a paired
  comparison at the end.
- CNN weights carry metadata (teacher, scoring rule). `CNNPolicyPlanner` takes
  `policy=` (a path or shipped name) and `score="ratio"|"potential"`.
- Physics referee: images draw from their own random stream, so the k-th image of
  a shot loses the same sites whatever the planner did (common random numbers).
  Paired comparisons are about a third less noisy. Physics numbers changed
  within their noise; the physics benchmark was rerun with more shots.
- Every registered planner is tested (the list in `tests/test_planners.py` was
  hard-coded). New tests for `flow_fly`, specs, `check_planner`, `compare` and
  policy metadata.
- `docs/adding-a-planner.md`, `examples/my_planner.py`, Tutorial 16.

## 2.1.0 (2026-12-20)

Rotated arrays and a sturdier scheduler.

- `Lattice(angle=...)`: the array can be turned relative to the AODs. Physics, RF
  compilation and the environment work in the AOD frame. In a rotated array a
  lattice rectangle is not a tone grid (`MoveProgram.extra_tweezers` counts the
  unwanted tweezers), so `env.realizable_moves` splits planned moves into
  single-atom moves. `scripts/evaluate.py --angle 45` benchmarks a rotated array.
- `SurvivalScheduler` measures each motion class's survival curve on a duration grid
  and picks the duration with the lowest expected cost (time plus 10 ms per expected
  lost atom; `rule="target"` keeps a fixed survival target). The points that decide
  a choice get 384 Monte Carlo atoms. The old search judged a fixed 0.999 target
  with 48 to 64 atoms, so it was noisy and not monotonic.
- `simulate_transport(..., lens=f)` maps the chirp focal shifts before they act,
  for experiments such as keeping only the defocus or only the astigmatism.
- Tests of the two-AOD lens formula against the compiled RF chirps, of rotated row
  moves (no astigmatism), of tone grids and of move splitting.
- Corrected the crossed-AOD conclusions (README, Tutorials 11 and 15): ramping both
  AODs wins for long moves, because a single ramped AOD combines defocus and
  astigmatism and the combination is what loses atoms; dragging the atom along the
  beam only dominates for short moves lasting about one axial trap period.
- Tutorial 15: a diagonal array.

## 2.0.0 (2026-12-19)

The physics referee: algorithms are graded by simulating what happens to the atoms.
The fast model of 0.x stays available for quick tests.

- `aodplan.physics`: parameters (defaults from Lu, Song et al., arXiv:2510.11451),
  the astigmatic moving tweezer with chirp-induced focal shifts Z = (F/v) dX/dt per
  axis, minimum-jerk paths through the lattice (L-shaped and straight, with the
  clearest lift), classical Monte Carlo transport including the static traps
  passed, cached transport kernels, and impulse-approximation heating of static
  atoms.
- `aodplan.rf`: compiles scheduled moves into per-axis tone programs (start
  frequencies, phases, one shared minimum-jerk offset); phases in closed form.
- `aodplan.env`: survival-based and fast-model schedulers; episodes with sampled
  losses by cause, feedback rounds and grading; `PhysicsBenchmark`.
- `aodplan.cnn.policy`: a move-by-move CNN policy imitating any planner (pretrained
  on `net_fly`), registered as `cnn_policy`.
- `scripts/`: trace generation, training and evaluation for large runs.
- `net_fly` breaks ties by index, so its plans are the same on every machine (shot 0
  of the storage zone: 906 moves, cost 30,063; before: 927 and 30,870).
- Tutorials 9 to 14.

## 0.3.0 (2026-12-19)

The hardware layer: RF waveforms and a CNN for an FPGA.

- `aodplan.waveform`: the output spectrum of a multi-tone AOD drive with a saturating
  response, calibrated by the two-tone IM3 level; 2D tweezer patterns of a move with
  their ghost tweezers; `ghost_exposure` adds up the ghost light a plan puts on atoms
  that are not moving. Analysis only: the move rules and cost are unchanged.
- `aodplan.cnn`: an FPGA-friendly convolutional network that predicts the matching of
  atoms to target sites, with pretrained weights; numpy inference in floating point
  or int8 (integer multiply-accumulate); int8 weight export; a greedy decoder; and
  `CNNPlanner`, which routes the prediction like the `assignment` planner. Training
  needs PyTorch (`pip install aodplan[cnn]`).
- `cnn.straight_matching`: minimum-distance matching with ties broken toward straight
  moves (the CNN's teacher).
- Tutorials 7 (ghost tweezers) and 8 (a CNN for the FPGA).
- Benchmark script: every planner now runs on every task (one that fails is reported
  as failed).

## 0.2.0 (2026-12-18)

A rewrite around our own rules as the referee.

- `aodplan.core`: grid, target, moves (`RectMove`, `LineMove`, legalization),
  landing rules, time law, cost weights.
- `Simulator` / `simulate`: run a plan move by move and score it.
- `Planner` base class and a registry; the ten planners from the original code,
  ported with identical behaviour (checked move for move).
- `Benchmark` and `Task`: compare planners on shared random shots, with optional
  worker processes and timeouts.
- `viz`: arrays, moves, progress curves, animations.
- Six tutorials, from AOD basics to `net_fly` on a 50 x 200 array.
- `interop.atommovr`: optional export to atommovr's format.

## 0.1.0 (2026-12-13)

Benchmarked our planners inside atommovr. Superseded: atommovr models different
hardware (see `docs/atommovr.md`).

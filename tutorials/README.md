# Tutorials

Notebooks 1 to 6 build up from the basics to a full planner on a 50 x 200 array,
under the fast model. Notebooks 7 and 8 add ghost tweezers and a matching CNN.
Notebooks 9 to 14 build the physics referee piece by piece, covering the pitfalls
of crossed AODs along the way, and end with a CNN policy trained on `net_fly`.
Most run in under a minute; 13 and 14 take a few minutes the first time, while
they compute transport kernels (cached in `tutorials/kernels/` afterwards).
Notebooks 1 to 16 are about **preparation**: filling an array. Notebooks 17 to 20
are about **operation**: keeping a running error-corrected machine supplied while
it loses atoms, and the Operational benchmark. Notebook 21 runs published algorithms
on their own scenarios, and notebook 22 is about the RF drive itself.

| # | Notebook | You will learn |
|---|---|---|
| 1 | [Atoms, tweezers and AODs](01_atoms_tweezers_and_aods.ipynb) | the array and the target; why an AOD moves a rigid rectangle of tweezers; your first moves |
| 2 | [The rules of a move](02_the_rules_of_a_move.ipynb) | fly-through; collisions, evictions and off-grid losses; hitchhikers; turning line moves into legal ones |
| 3 | [Time and cost](03_time_and_cost.ipynb) | how long a move takes; the cost function; why few, short, wide moves win; when losing an atom is worth it |
| 4 | [Writing a planner](04_writing_a_planner.ipynb) | the planner interface; building, testing and improving a simple planner of your own |
| 5 | [Benchmarking](05_benchmarking.ipynb) | tasks and benchmarks; reading the results; what the no-gaps rule costs; scaling with size |
| 6 | [net_fly on a large array](06_net_fly_on_a_large_array.ipynb) | how net_fly chooses moves; the full storage zone; a large centred target; where it could improve |
| 7 | [Ghost tweezers](07_ghost_tweezers.ipynb) | how RF tones become tweezers; why tone mixing makes ghosts; why tone phases matter; how much ghost light a plan puts on atoms |
| 8 | [A CNN for the FPGA](08_a_cnn_for_the_fpga.ipynb) | what makes a network FPGA-friendly; learning the matching from a teacher; decoding and routing; int8; the speed budget |
| 9 | [From moves to RF waveforms](09_rf_waveforms.ipynb) | frequency is position; a move as tones; phases in closed form; why only frequencies and phases are stored |
| 10 | [Chirps are lenses](10_acoustic_lensing.ipynb) | the chirp-induced cylindrical lens; astigmatism and defocus of a crossed pair; horizontal versus diagonal; which diagonal is clean |
| 11 | [Carrying atoms: survival and heating](11_transport_survival.ipynb) | the Monte Carlo; the diagonal-versus-L check; when ramping both AODs wins and when it does not; the physical speed limit; kernels |
| 12 | [Paths through the lattice](12_paths_through_the_lattice.ipynb) | fly-through lanes; straight paths and static-trap depth; shaking by passing traps; kicks to static atoms |
| 13 | [The physics referee](13_the_physics_referee.ipynb) | episodes, loss channels, timing, cooling between moves, feedback rounds, grading, benchmarking under the physics |
| 14 | [A CNN policy trained on net_fly](14_cnn_policy.ipynb) | imitating moves; training data from any planner; the policy against net_fly under both referees; FPGA speed |
| 15 | [A diagonal array](15_a_diagonal_array.ipynb) | turning the array 45 degrees; row moves that ramp both AODs; speed limits along each lattice axis; why rectangles stop being tone grids; whole rearrangements |
| 16 | [Your own planner, from idea to a trained CNN](16_adding_a_planner.ipynb) | a planner in a file; specs; `check_planner`; paired comparisons under both referees and how many shots they need; training a CNN on any planner; how `flow_fly` was built |
| 17 | [A running machine](17_a_running_machine.ipynb) | today's and projected hardware and where the numbers come from; how many patches and what code distance; a 10,000-site layout; sparse tone grids; how long a move takes; one round of losses and refills |
| 18 | [Replacing lost atoms round after round](18_refilling_lost_atoms.ipynb) | three refill strategies over 1,500 rounds; what runs out first; from open holes to a predicted logical error; how little AOD time the machine needs; today's loss rates |
| 19 | [The Operational benchmark](19_the_operational_benchmark.ipynb) | running the benchmark and reading it; what an operational planner sees; writing one in a file; open questions |
| 20 | [An operational planner near the bound](20_a_planner_near_the_bound.ipynb) | where a refill planner loses time; bounds no planner can beat; refills as a knapsack; lines of holes; valuing spare sites; collision-free column shifts; how close `relay` gets |
| 21 | [Published algorithms on their own scenarios](21_published_algorithms.ipynb) | the scenario registry; one paper close up (compact targets); what a parallel paper's move is and how it is legalized; all scenarios against `flow_fly`; the physics referee; a scenario of your own |
| 22 | [Driving the AODs: phases, amplitudes and continuity](22_driving_the_aods.ipynb) | tone programs as samples; the crest factor, Schroeder phases and iterative clipping; why a rigid sweep keeps it; correcting the RF chain's phase; the AOD band; equalizing a crossed-AOD grid with camera feedback and its separable floor; holding depth through a sweep; phase jumps, the aperture time and heating; ramp shapes under the chirp lens |
| 23 | [Four AODs: in-plane moves without the chirp lens](23_four_aods.ipynb) | the two rules for the waveforms; compiling, sampling and checking a move; the tweezer in wave optics; how much faster atoms can move; the band of the first AODs; any planner on four AODs |

To run them:

```bash
pip install -e ".[tutorials]"
jupyter lab tutorials/
```

Tutorial 6 saves its animation to `figures/`, Tutorial 8 its int8 weights,
Tutorial 16 writes `my_planners.py` and a tiny trained policy under `runs/`, and
Tutorial 19 writes `my_ops.py`. The
training demos in Tutorials 8, 14 and 16 need PyTorch (`pip install -e ".[cnn]"`);
the rest of those notebooks does not.

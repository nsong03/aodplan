# Tutorials

Notebooks 1 to 6 build up from the basics to a full planner on a 50 x 200 array.
Notebooks 7 and 8 add the hardware: ghost tweezers from the RF drive, and a CNN
for an FPGA. Each one runs in about a minute on a laptop.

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

To run them:

```bash
pip install -e ".[tutorials]"
jupyter lab tutorials/
```

Tutorial 6 saves its animation to `figures/`, and Tutorial 8 its int8 weights.
Tutorial 8's training demo needs PyTorch (`pip install -e ".[cnn]"`); the rest of it
does not.

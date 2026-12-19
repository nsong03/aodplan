# Tutorials

Six notebooks that build up from the basics to a full planner on a 50 x 200 array.
Each one runs in under a minute on a laptop.

| # | Notebook | You will learn |
|---|---|---|
| 1 | [Atoms, tweezers and AODs](01_atoms_tweezers_and_aods.ipynb) | the array and the target; why an AOD moves a rigid rectangle of tweezers; your first moves |
| 2 | [The rules of a move](02_the_rules_of_a_move.ipynb) | fly-through; collisions, evictions and off-grid losses; hitchhikers; turning line moves into legal ones |
| 3 | [Time and cost](03_time_and_cost.ipynb) | how long a move takes; the cost function; why few, short, wide moves win; when losing an atom is worth it |
| 4 | [Writing a planner](04_writing_a_planner.ipynb) | the planner interface; building, testing and improving a simple planner of your own |
| 5 | [Benchmarking](05_benchmarking.ipynb) | tasks and benchmarks; reading the results; what the no-gaps rule costs; scaling with size |
| 6 | [net_fly on a large array](06_net_fly_on_a_large_array.ipynb) | how net_fly chooses moves; the full storage zone; a large centred target; why the best planner depends on the target |

To run them:

```bash
pip install -e ".[tutorials]"
jupyter lab tutorials/
```

Tutorial 6 saves its animation to `figures/`.

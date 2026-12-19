"""Load an array, plan with two planners, and compare.

    python examples/quickstart.py
"""

import aodplan as ap

grid = ap.Grid.random(30, 80, p=0.55, seed=0)
target = ap.Target.block(grid.shape, rows=12, cols=80, anchor="bottom")
print(grid, "|", target)

for name in ("net_fly", "li2025_ppm", "assignment"):
    moves = ap.get_planner(name).solve(grid, target)
    print(f"{name:12s}", ap.simulate(grid, target, moves))

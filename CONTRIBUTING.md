# Contributing

## Setup

```bash
pip install -e ".[dev]"
pytest -m "not slow"        # fast tests, a few seconds
pytest -m slow              # full-size regression and the tutorials, a few minutes
ruff check src tests benchmarks scripts
```

## Adding a planner

[docs/adding-a-planner.md](docs/adding-a-planner.md) is the full path. In short:

1. Write `fn(grid, target, **params) -> moves` in a file of your own and check it:
   `aodplan.check_planner("my_planners.py:fn")`.
2. Compare it with `net_fly` under both referees, with enough shots:
   `python scripts/evaluate.py --referee fast ...` and `python scripts/evaluate.py ...`
   (physics). Report the paired differences and their standard errors.
3. Optionally train a CNN on it: `python scripts/distill.py --teacher my_planners.py:fn`.
4. To add it to the package: move it to `src/aodplan/planners/<name>.py`, add a line
   to `_BUILTIN` in `src/aodplan/planners/__init__.py`, and a row to
   `docs/planners.md` with the source it implements. Every registered planner is
   tested automatically; add tests of what makes yours different. Reimplementations
   of published algorithms are named "-style".

## Changing the rules

The rules in `src/aodplan/core/` decide every result in the repository. A change
there needs a clear physical reason, a test for the new behaviour, and updated
golden numbers in `tests/test_golden.py` (explain why they moved).

## Style

- Plain, short docstrings in numpy style. Say what a function does in physical
  terms first.
- Units: positions in lattice sites, times in seconds inside the code.
- Planner algorithms ported from the original code keep their structure; tidy
  around them rather than inside them.

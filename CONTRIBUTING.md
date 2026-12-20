# Contributing

## Setup

```bash
pip install -e ".[dev]"
pytest -m "not slow"        # fast tests, a few seconds
pytest -m slow              # full-size regression and the tutorials, a few minutes
ruff check src tests benchmarks scripts
```

## Adding a planner

1. Put it in `src/aodplan/planners/<name>.py`. It takes a `Grid` and a `Target`
   and returns `RectMove`s (or `LineMove`s, registered with `kind="line"`). Work on
   `grid.copy()`; never change the input.
2. Register it in `src/aodplan/planners/__init__.py`. The parametrized tests in
   `tests/test_planners.py` then check it fills a storage zone.
3. Add a row to `docs/planners.md` with the source it implements. Reimplementations
   of published algorithms are named "-style".
4. Run the benchmark (`python benchmarks/run_benchmark.py storage --shots 20`) and
   say in the pull request how it compares.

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

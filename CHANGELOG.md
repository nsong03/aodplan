# Changelog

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

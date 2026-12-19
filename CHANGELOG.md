# Changelog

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

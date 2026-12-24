# Two AOD architectures

| | Crossed pair (`AOD`) | Four AODs (`FourAOD`) |
|---|---|---|
| AODs per axis | 1 | 2, counter-propagating, 4f-relayed |
| Position | X = (λF/v) f | X = (λF/v) (f_B − f_A) |
| Chirp lens | Z_x = (λF²/v²) df/dt | Z_x = (λF²/v²) d(f_A + f_B)/dt = 0 |
| Tones | one per column, one per row | Ax, Ay: one tone. Bx: one per column. By: one per row |
| Tweezers | a rigid rectangle | a rigid rectangle |
| Configuration | `DEFAULT_CONFIG` | `FOUR_AOD_CONFIG` |

The four-AOD device is the 3D-AODL of Lu, Song *et al.*,
[Optica Quantum 4, 241 (2026)](https://doi.org/10.1364/opticaq.583554) (Table I),
restricted to moves in the focal plane. Axial motion and fading-Shepard waveforms are not
implemented.

## Waveforms

For an aperture whose column n starts at x_n and moves by X(t) from 0 to D, with
k = v/(λF):

    f_Ax(t)   = f0       − (k/2) (X(t) − D/2)
    f_Bx,n(t) = f0 + k x_n + (k/2) (X(t) + D/2)

The difference gives the position, x_n + X(t). The sum is constant, so the two lenses
cancel. Each AOD sweeps half of what a single one would. The D/2 terms centre the sweep of
Ax in its band. The y pair is the same with rows.

`rf.compile_move(move, path, FOUR_AOD_CONFIG)` returns the four programs.
`program.sample(rate)` gives the waveforms, `program.tweezers(t)` the positions and focal
shifts they produce, and `rf.wavefront.axis_profile` the focal intensity from wave optics.

## Assumptions

* **In-plane only**, ideal 4f relay. `FourAOD(mismatch=m)` leaves m/2 of a crossed pair's
  lens, for example from a magnification error in the relay.
* **Equal trap depth.** Four AODs in series diffract less light than two. To compare at
  equal laser power, lower `Tweezer(depth_hz=...)` by the efficiency of the second pair.
* **Narrow first band.** The first AODs change the angle of incidence on the second ones,
  so their usable band is a few times narrower (paper, supplement). `first_band` (20 MHz,
  the 90-110 MHz range the paper drives) limits one move to 323 µm. It does not limit the
  array.
* **Coma is neglected.** It scales with acceleration and does not cancel. Wave optics puts
  it at 1% of the peak intensity and a 0.1 µm shift for 60 µm in 70 µs.
* Handoffs, images, static traps and the other losses are the same for both.

## Transport

Shortest minimum-jerk move that keeps at least 99% of 400 atoms at 15 µK, in free space
(`benchmarks/results/arch_transport.csv`):

| Move (µm per axis) | Crossed (µs) | Four AODs | Four, 10% lens mismatch | Four, 60% tweezer depth |
|---|---:|---:|---:|---:|
| 6, one axis | 35 | 30 | 30 | 35 |
| 15, one axis | 80 | 40 | 40 | 55 |
| 30, one axis | 125 | 50 | 55 | 70 |
| 60, one axis | 165 | 70 | 70 | 95 |
| 120, one axis | 240 | 100 | 100 | 135 |
| 6, both axes | 65 | 30 | 30 | 40 |
| 15, both axes | 110 | 45 | 45 | 60 |
| 30, both axes | 135 | 60 | 60 | 80 |
| 60, both axes | 160 | 80 | 85 | 110 |
| 120, both axes | 210 | 115 | 115 | 155 |

Lu, Song *et al.* simulate 65 µm per axis and report 50% shorter transport on the diagonal
and 75% shorter along one axis. This model gives 50% and 61%. It uses a Gaussian tweezer
instead of the full wavefront, an untruncated beam, and a stricter survival test: the atom
must also fit in the static trap, which is half as deep.

## Rearrangement

Full simulations on the same random loadings (100 shots; 30 for the 30 × 30 array). Motion
is the total time the AODs move per shot, over all rounds.

| Motion per shot (ms), crossed → four | 14 × 14, 8 × 8 target | 12 × 24, 5-row target | 30 × 30, 18 × 18 target |
|---|---:|---:|---:|
| `flow_fly` | 2.8 → 1.7 | 8.2 → 4.4 | 18.5 → 10.4 |
| `net_fly(c_kill=10)` | 2.9 → 1.7 | 8.1 → 4.4 | 20.0 → 10.9 |
| `li2025_ppm` | 4.1 → 2.5 | 13.8 → 7.2 | 29.5 → 16.2 |
| `sturm2026` | 4.5 → 3.0 | 12.3 → 7.0 | 31.7 → 17.5 |
| `cimring2023_redrec` | 5.1 → 3.0 | 12.3 → 6.9 | 35.2 → 18.7 |
| `assignment` | 5.2 → 3.1 | 15.1 → 7.7 | 38.9 → 20.3 |
| `rect_fly_hybrid` | 5.8 → 3.0 | 15.9 → 7.0 | 46.3 → 20.1 |
| `barredo2016` | 7.1 → 5.2 | 25.8 → 18.6 | 71.2 → 54.2 |
| `flow_fly`, 10% lens mismatch | → 1.7 | → 4.4 | → 10.5 |
| `flow_fly`, 60% tweezer depth | → 2.5 | → 6.4 | → 15.5 |
| `flow_fly`, 60% tweezer and static depth | → 2.5 | → 6.6 | → 15.5 |

Full-size arrays, 10 shots each:

**50 × 200 array, bottom 20 rows as the target (4,000 sites)**

| | Score: crossed → four | Motion (ms) | Cooling cycles | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 647 → 474 | 396 → 223 | 0 → 0 | 21 → 21 | 218 → 189 | 1,954 |
| `flow_fly` | 686 → 494 | 410 → 230 | 6 → 1 | 22 → 22 | 256 → 224 | 6,005 |
| `li2025_ppm` | 906 → 596 | 640 → 353 | 2 → 0 | 22 → 20 | 246 → 188 | 1,966 |
| `sturm2026` | 949 → 575 | 684 → 327 | 1 → 0 | 22 → 21 | 258 → 183 | 5,077 |
| `cimring2023_redrec` | 954 → 576 | 692 → 325 | 0 → 0 | 22 → 21 | 259 → 183 | 5,090 |
| `assignment` | 1,067 → 650 | 707 → 404 | 44 → 0 | 23 → 21 | 281 → 194 | 2,318 |

**100 × 100 array, central 60 × 60 as the target (3,600 sites)**

| | Score: crossed → four | Motion (ms) | Cooling cycles | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 603 → 406 | 357 → 187 | 1 → 0 | 20 → 18 | 307 → 262 | 1,702 |
| `flow_fly` | 649 → 432 | 332 → 186 | 28 → 0 | 22 → 21 | 279 → 237 | 11,881 |
| `li2025_ppm` | 737 → 494 | 507 → 270 | 0 → 0 | 19 → 18 | 234 → 181 | 1,560 |
| `sturm2026` | 797 → 489 | 566 → 273 | 1 → 0 | 19 → 18 | 250 → 183 | 3,822 |
| `cimring2023_redrec` | 906 → 538 | 569 → 284 | 24 → 0 | 25 → 21 | 261 → 195 | 6,550 |
| `assignment` | 940 → 525 | 594 → 324 | 50 → 0 | 20 → 16 | 282 → 192 | 1,941 |

Score is total time in ms (motion, images, cooling) plus 10 ms per empty target site. The
planner's own computing time is not included. A cooling cycle takes 2 ms
([physics.md](physics.md#cooling-between-moves)). Lower is better.

* **Motion.** Four AODs cut it by 43% to 53% on the full-size arrays, and by 33% to 57% on the
  small ones (about 25% for `barredo2016`, whose single-atom moves are short). Moves are shorter in time, so fewer atoms are lost to the vacuum, and atoms are
  heated less.
* **Cooling.** With four AODs almost no cooling cycles are needed. With the crossed pair,
  `assignment` needs 44 to 50 per shot, about 0.1 s.
* **Images.** On small arrays the 10 ms images take most of the time, so the score changes less.
* **Ranking.** `net_fly(c_kill=10)` and `flow_fly` lead with both devices. The order of the
  others changes: `sturm2026` and `cimring2023_redrec` gain most, and pass `li2025_ppm` on the
  50 × 200 array.
* **Lens mismatch.** 10% costs nothing measurable.
* **Trap depth.** At 60% of the tweezer depth atoms pass static traps less safely, so the
  scheduler slows the moves. `flow_fly` then moves for 13% to 22% less time than with a
  crossed pair at full depth, instead of 39% to 47% less.
* **Range.** `first_band` limits one move to 107 sites. Two planners exceed that on the
  50 × 200 array: `assignment` in 1% to 2% of its moves, and `li2025_ppm` in 4 moves on one
  shot (first three shots checked). The simulation runs those moves anyway; a real device would split
  each into two.

```bash
python benchmarks/run_architectures.py transport
python benchmarks/run_architectures.py rearrange --workers 2
python benchmarks/run_architectures.py large --task storage
```

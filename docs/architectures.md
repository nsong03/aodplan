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
| `net_fly(c_kill=10)` | 3.4 → 1.9 | 9.1 → 5.1 | 23.0 → 12.3 |
| `flow_fly` | 3.4 → 2.0 | 9.3 → 5.3 | 22.0 → 12.5 |
| `li2025_ppm` | 4.8 → 2.8 | 15.3 → 8.1 | 33.3 → 17.4 |
| `sturm2026` | 5.3 → 3.4 | 13.8 → 8.0 | 37.3 → 21.9 |
| `assignment` | 6.1 → 3.7 | 16.2 → 8.8 | 44.7 → 22.9 |
| `cimring2023_redrec` | 6.1 → 3.7 | 13.9 → 8.0 | 42.5 → 23.9 |
| `rect_fly_hybrid` | 6.7 → 3.6 | 19.5 → 9.6 | 57.0 → 27.3 |
| `barredo2016` | 8.2 → 6.3 | 31.3 → 22.1 | 103.7 → 68.4 |
| `flow_fly`, 10% lens mismatch | → 2.0 | → 5.3 | → 12.5 |
| `flow_fly`, 60% tweezer depth | → 3.2 | → 9.0 | → 22.1 |
| `flow_fly`, 60% tweezer and static depth | → 3.1 | → 8.1 | → 19.4 |

Full-size arrays, 3 shots each:

**50 × 200 array, bottom 20 rows as the target (4,000 sites)**

| | Score: crossed → four | Motion (ms) | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 758 → 490 | 491 → 264 | 23 → 19 | 245 → 202 | 1,961 |
| `li2025_ppm` | 1,091 → 642 | 821 → 408 | 23 → 19 | 284 → 196 | 1,994 |
| `flow_fly` | 1,359 → 689 | 632 → 299 | 69 → 35 | 486 → 302 | 7,245 |
| `assignment` | 1,257 → 709 | 970 → 463 | 25 → 21 | 344 → 214 | 2,392 |
| `cimring2023_redrec` | 1,535 → 807 | 945 → 460 | 55 → 31 | 384 → 233 | 5,529 |
| `sturm2026` | 1,567 → 840 | 950 → 473 | 58 → 33 | 396 → 253 | 5,687 |

**100 × 100 array, central 60 × 60 as the target (3,600 sites)**

| | Score: crossed → four | Motion (ms) | Empty target sites | Atoms lost | Atom moves (crossed) |
|---|---:|---:|---:|---:|---:|
| `net_fly(c_kill=10)` | 671 → 435 | 438 → 218 | 19 → 18 | 317 → 272 | 1,724 |
| `li2025_ppm` | 849 → 530 | 612 → 304 | 20 → 19 | 258 → 191 | 1,576 |
| `assignment` | 1,102 → 583 | 768 → 357 | 29 → 19 | 346 → 212 | 2,005 |
| `sturm2026` | 1,008 → 637 | 771 → 403 | 20 → 19 | 317 → 238 | 3,863 |
| `cimring2023_redrec` | 2,959 → 1,184 | 979 → 444 | 194 → 70 | 618 → 326 | 8,404 |
| `flow_fly` | 3,328 → 1,892 | 684 → 286 | 260 → 157 | 984 → 608 | 20,855 |

Score is total time in ms plus 10 ms per empty target site; lower is better.

* Four AODs cut the motion by about 40% on the small arrays (about 30% for the
  single-tweezer algorithm) and by about half on the large ones. Fewer atoms are lost, because moves are shorter in time.
* On small arrays the 10 ms images take most of the time, so the score changes less.
* The ranking of the algorithms hardly changes.
* A 10% lens mismatch costs nothing measurable.
* Trap depth matters. At 60% of the tweezer depth, atoms pass static traps less safely: a
  few in a thousand to 2% are lost per move at any speed. The scheduler then slows those
  moves, and the advantage is gone on small arrays. In free space it remains.
* `flow_fly` has the best score in the fast formula but not here. It slides wide groups of
  atoms again and again; they heat up and fall out in later rounds. The formula has no
  temperature. As a check, we ran one 100 × 100 shot (crossed pair) with every atom reset to
  its starting temperature before each move: `flow_fly`'s score fell from 3,358 to 565.

```bash
python benchmarks/run_architectures.py transport
python benchmarks/run_architectures.py rearrange --workers 2
python benchmarks/run_architectures.py large --task storage
```

# The rules

This page describes the model every plan is judged by. The code lives in
`src/aodplan/core/`; the tutorials walk through it with pictures.

## The array and the target

A `Grid` records which tweezer sites hold an atom. Rows run top to bottom and
columns left to right. A `Target` is the set of sites that must all hold an atom at
the end. Atoms outside the target may stay where they are.

## The move

Two crossed AODs make a tweezer wherever an active column tone meets an active row
tone. Moving the tones moves every tweezer together. We assume the active tones on
each axis form a gap-free comb, so the moving tweezers always form a **solid
rectangle**:

```
RectMove(r0, c0, M, N, dr, dc)
```

means: put a tweezer on every site of the `M x N` block at `(r0, c0)` and shift the
block by `(dr, dc)`. The move has three stages.

1. **Pick-up.** Every atom in the block is lifted, wanted or not ("hitchhikers").
2. **Transit.** The block follows an L-path: the column shift `dc` first, then the
   row shift `dr`. On each leg the tweezers ride half a lattice spacing off the
   static sites, so they pass between other atoms without touching them
   ("fly-through").
3. **Landing.** Each tweezer lands on its destination:

| Tweezer | Destination | Outcome | Atoms lost |
|---|---|---|---|
| carries an atom | empty | placed | 0 |
| carries an atom | occupied | collision | 2 |
| empty | occupied | eviction | 1 |
| carries an atom | off the array | off-grid | 1 |

A destination inside the block's own source window is never a collision: that atom
was lifted by the same move.

## Line moves

Many published planners assume an AOD that can move one site on each of *any* set
of rows or columns at once. `LineMove(axis, lines, src, offset)` describes such a
move. If the lines have gaps, it is not one hardware move. `legalize` turns it into
hardware moves in one of two ways:

* `split` (default): one rectangle per gap-free run of lines. Same atoms, same
  destinations, more moves.
* `expand`: one rectangle spanning the gaps, which also carries any atoms in them.

## Time

A move takes a fixed transfer time plus, for each leg, the time to accelerate and
decelerate over that leg at a safe acceleration `a`:

    t = t_transfer + sum over legs of sqrt((|leg| + 1) * pitch / a)

The `+ 1` is the extra spacing travelled by the two half-spacing hops. Defaults
(`Hardware`): pitch 3 µm, `a` = 2750 m/s², `t_transfer` = 15 µs. These are the
numbers of the zoned-architecture compiler ZAC (HPCA 2025), with the acceleration
bound from Bluvstein et al., *Nature* **604**, 451 (2022). A 10-site move takes
124.5 µs, a 1-site move 61.7 µs. Moves run one after another, so the time of a plan
is the sum over its moves.

## Cost

    cost = c_load * moves + c_move * distance + c_kill * atoms lost
           + w_invalid * empty target sites

A move's distance is `|dr| + |dc|` plus one spacing per leg, paid once per move
however many atoms it carries. Defaults (`CostWeights`): `c_load = 10`,
`c_move = 1`, `c_kill = 10`, `w_invalid = 10^6`. These are the weights of the
aodplan blog-post benchmark.

## What is not modelled

* Stochastic errors (failed pick-ups or put-downs, vacuum loss). Every move does
  exactly what the rules say.
* Moves running at the same time. Plans are sequences.
* The waveforms themselves, including the 'ghost' tweezers that mixing tones
  creates. The no-gaps rule stands in for them.

# aodplan and atommovr

[atommovr](https://github.com/bernienlab/atommovr) (Harle, Chen, Bao & Bernien,
*Quantum* **10**, 2177 (2026)) is an open-source rearrangement simulator from the
Bernien lab. Like aodplan, it simulates moves made with crossed AODs and lets you
benchmark planners. Its rules are different, so results from one do not carry over
to the other.

| | atommovr | aodplan |
|---|---|---|
| Moving tweezers | any set of rows x any set of columns (gaps allowed) | a solid rectangle (no gaps) |
| Step size | one lattice site per round | a whole displacement per move |
| Transit | on the lattice: a carried atom that passes an atom collides with it, and an empty moving tweezer picks up atoms it reaches | half a spacing off the lattice: nothing happens in transit |
| Empty tweezer landing on an atom | harmless | evicts the atom |
| Time | constant speed plus pick-up/put-down/acceleration times | fixed transfer time plus `sqrt(distance)` per leg |
| Errors | stochastic pick-up, put-down and vacuum loss | none (deterministic) |

In December 2026 we ran our planners inside atommovr. Under its rules none of them
could fill a target, because they all rely on fly-through. With an added
fly-through rule they worked, and atommovr's BCv2 was faster because it moves many
non-contiguous rows at once, which our no-gaps rule forbids. We concluded the two
packages model different hardware and kept our own rules.

`aodplan.interop.atommovr.to_atommovr_rounds(moves, shape)` converts an aodplan plan
to atommovr's format, for anyone who wants to compare. It needs atommovr installed.

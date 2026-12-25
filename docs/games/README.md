# Game Design Archive

These are the rulesets and design notes for the custom abstract strategy games
(and reference Chess implementation) built into the research repository.

## Gyre & its variants

Featured in Robert Hogan's essay [Creative invention with AI](https://substack.com/@roberthogan2/note/p-198251727?r=w7vj),
**Gyre** is a hexagonal connection game played with hinged domino tiles that
anchor and swing in sweeping arcs. These files trace how self-play and the
Bushnell index guided iterative rule fixes from a solved opening rush to a
contested game:

| File | Ruleset & what changed |
| --- | --- |
| [gyre.md](gyre.md) | **Base Gyre** — Original hinged-domino rules; connect three outer edges to win. Self-play exposed a solved opening rush (98.8% first-player wins in ~7 plies). |
| [gyre_rob.md](gyre_rob.md) | **Gyre Rob** — Removes the six acute corner hexes to cut off corner-rush shortcuts. |
| [gyre_variant1.md](gyre_variant1.md) | **Gyre Variant 1** — Requires connecting three *non-adjacent* outer edges. Fixed the opening rush, but overcorrected into ~250-ply low-tension pivot cycles. |
| [gyre_variant2.md](gyre_variant2.md) | **Gyre Variant 2** — Standard three-edge win, but the winning move must be a pivot. |
| [gyre_variant3.md](gyre_variant3.md) | **Gyre Variant 3** — Compares the first three runs and introduces balanced tactical constraints (~18 plies, rising tension). |
| [gyre_variant4.md](gyre_variant4.md) | **Gyre Variant 4** — Further refinement building on Variants 1–3. |

## Other original abstract games

| File | Concept |
| --- | --- |
| [brace.md](brace.md) | **Brace** — Frictionless orthogonal sliding on a 9×9 grid with shared Neutral Pillars and custodian capture. |
| [ecliptic.md](ecliptic.md) | **Ecliptic** — 8×8 territorial denial: opaque Obelisks project 8-way line-of-sight beams, and you may only place on squares lit by your own Obelisks. |
| [moraine.md](moraine.md) | **Moraine** — 8×8 momentum sliding where colliding friendly discs fuse into permanent, immovable heavy walls. |
| [shadow_point.md](shadow_point.md) | **Shadow-Point** — 12×12 territorial growth where every stone casts a permanent point-symmetric shadow blocking the opposite square. |
| [vector5.md](vector5.md) | **Vector 5** — Perimeter-entry sliding on a triangular grid inside a hexagon; align exactly five stones along any axis. |

## Reference game

- **[chess.md](chess.md)** — Standard 8×8 Western chess adapter used as a high-branching tactical benchmark.

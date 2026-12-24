# GyreVariant3

## Analysis of the First Three Gyre Runs

The three sampled Gyre rulesets show a clear tradeoff between immediate tactical stakes and enough
time for those stakes to accumulate.

| Ruleset | Mean length | Effective length | Decision volume | Stakes | P0 result shape |
| --- | ---: | ---: | ---: | ---: | --- |
| Gyre | 6.772 | 0.300 | 0.775 | 0.00385 | 98.8% P0 wins |
| GyreVariant1 | 251.273 | 250.682 | 567.661 | 0.00087 | 22.7% P0 wins, 50.0% draws |
| GyreVariant2 | 11.726 | 6.242 | 16.761 | 0.02068 | 95.8% P0 wins |

Base Gyre has a large legal action surface, but the useful game is mostly gone before it starts.
Every sampled opening chose `Deploy E1-E2`, 494 of 500 games were Onyx wins, and the permanent
decisive threshold was usually crossed immediately. The rules are tactically lethal, but the
effective decision volume is tiny because the opening race is already solved.

GyreVariant1 fixes the corner rush by requiring three mutually non-adjacent edges. That makes the
game long and broad, but the run mostly becomes low-stakes pivoting. The effective length rises to
about 251 plies and entropy is excellent, yet mean stakes collapse to 0.00087 and half the sample
draws. In the raw games, repeated pivot cycles appear after the board develops.

GyreVariant2 restores local three-edge goals and requires a pivot to score. That brings stakes back
to a healthy 0.02068, close to Connect 4 and Othello scale, but it does not solve the short forced
race. In the sampled run, 456 of 500 wins were not created by the final pivot; the player already
had a Tri-Link and then cashed it with a later pivot. The result is still short and first-player
dominated.

## Single Tweak

GyreVariant3 keeps GyreVariant2's Kinetic Tri-Link idea, but tightens the scoring trigger:

> A pivot scores only if that exact pivot creates the player's first three-edge connected group.

This keeps the original Gyre geography and preserves pivot lethality, while removing the cheap
"deploy a Tri-Link, then pivot anything" conversion that dominated Variant2. It should increase
effective game length and decision volume without widening the win target so far that value becomes
flat.

## Overview

*GyreVariant3* is a deterministic, perfect-information abstract strategy game where players command
a fixed set of hinged polyhex dominos.

Players deploy and pivot hinged two-hex tiles on a side-length-5 hex board. The goal is still to
form a connected friendly group touching three different outer edges, but the winning structure must
be created by the scoring pivot itself.

## Components

- **Board:** A regular hexagonal grid with side length 5, containing 61 playable hexes.
- **Edges:** The six outer boundaries of the hexagonal board.
- **Pieces:** 20 identical hinged tiles:
  - 10 Onyx tiles.
  - 10 Alabaster tiles.

Each hinged tile is a domino made of two fused regular hexagons and always covers exactly two
adjacent board hexes.

## Setup

- The board begins empty.
- Onyx takes the 10 Onyx hinged tiles.
- Alabaster takes the 10 Alabaster hinged tiles.
- Onyx moves first.

## Turn Sequence

On a player's turn, they must choose exactly one action. Passing is not allowed.

### Option 1: Deploy

Place one tile from your supply onto any two adjacent, empty hexes on the board.

You may deploy only while you still have at least one tile in supply.

### Option 2: Pivot

Choose one of your tiles already on the board and move it by executing a pivot.

1. **Anchor:** Declare one of the two hexes occupied by the chosen tile as the stationary anchor.
2. **Swing:** Lift the other half of the tile and rotate it to a new, empty hex adjacent to the
   anchor.
3. **Arc Constraint:** The swinging half travels along the ring of six hexes immediately
   surrounding the anchor. Choose either clockwise or counter-clockwise motion. Every traversed hex
   on that path, including the destination, must be empty after the swinging half has been lifted.

The path may not pass through occupied hexes and may not pass outside the board.

By alternating which half acts as the anchor on later turns, a player can walk a tile across the
board.

## Win Condition

The game is won immediately when a player forms a **Created Kinetic Tri-Link**.

A Created Kinetic Tri-Link is a single connected group of that player's occupied hexes that touches
at least three different outer edges, and all of the following must be true:

- The just-played move was a pivot by that player.
- After the pivot, that player has a connected group touching at least three different outer edges.
- Before the pivot, with the moved half restored to its previous hex, that player did not have any
  connected group touching three different outer edges.

Deploying a three-edge group creates pressure but does not score. Pivoting elsewhere while already
holding a three-edge group also does not score. The winning pivot must be spatially responsible for
creating the Tri-Link.

Tiles are connected when any of their hexes share a flat border with another friendly occupied hex.
The connected group may contain any number of tiles, but all edge contacts must belong to the same
continuous friendly group.

## Engine Notes

- The implementation uses the same radius-4 axial board, action encoding, pivot rules, and
  observation tensor as Gyre.
- Deploy actions are encoded as unique adjacent hex pairs.
- Pivot actions are encoded by anchor hex, starting neighbor direction, and target neighbor
  direction.
- If both clockwise and counter-clockwise arcs are clear for the same pivot destination, the engine
  treats them as one resulting move because the final position is identical.
- A pivot path is blocked by any friendly or opposing occupied hex and by the board boundary.
- A non-winning position with no legal deploy or pivot is losing for the side to move because
  passing is not allowed.

## Expected Metric Impact

GyreVariant3 targets Variant2's specific scoring loophole.

- **Decision volume:** Most Variant2 cash-out wins should continue past the first loose scoring
  pivot, adding effective plies without switching to Variant1's cross-board target.
- **Tension:** The scoring move now has to create the third-edge connection, so blocking hinge
  routes and preserving movable connection points should carry higher stakes.
- **Balance:** Onyx should no longer be able to convert as many early deployment scripts with a
  cosmetic pivot, though first-player advantage still needs to be measured after training.

For full curriculum training, start with:

```bash
selfplay maintain-auto gyre_variant3
```

# GyreVariant1

## Overview

*GyreVariant1* is a conservative rules variant of *Gyre* designed to preserve the hinged-domino movement system while reducing early corner-rush wins.

The published Gyre Bushnell run shows the base game has a wide action space and healthy policy entropy, but extremely low tension and decision volume. In the sampled run, games averaged 6.772 plies, 239 of 500 games ended on ply 5, and Onyx won 494 of 500 games. The first move was always `Deploy E1-E2`, which indicates a solved opening race rather than a sustained spatial contest.

The single tweak is the win condition: a connected group must now touch three non-adjacent outer edges. This keeps the Tri-Link identity, but forces players to span the board instead of grazing three neighboring sides near a corner.

## Components

- **Board:** A regular hexagonal grid with side length 5, containing 61 playable hexes.
- **Edges:** The six outer boundaries of the hexagonal board.
- **Pieces:** 20 identical hinged tiles:
  - 10 Onyx tiles.
  - 10 Alabaster tiles.

Each hinged tile is a domino made of two fused regular hexagons and always covers exactly two adjacent board hexes.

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
2. **Swing:** Lift the other half of the tile and rotate it to a new, empty hex adjacent to the anchor.
3. **Arc Constraint:** The swinging half travels along the ring of six hexes immediately surrounding the anchor. Choose either clockwise or counter-clockwise motion. Every traversed hex on that path, including the destination, must be empty after the swinging half has been lifted.

The path may not pass through occupied hexes and may not pass outside the board.

By alternating which half acts as the anchor on later turns, a player can walk a tile across the board.

## Win Condition

The game is won immediately when a player forms a **Wide Tri-Link**.

A Wide Tri-Link is a single connected group of that player's occupied hexes that touches at least three mutually non-adjacent outer edges of the board.

On the six-edge hex board, the two valid edge triples are:

- `q+`, `r+`, and `s+`
- `q-`, `r-`, and `s-`

Tiles are connected when any of their hexes share a flat border with another friendly occupied hex. The connected group may contain any number of tiles, but all required edge contacts must belong to the same continuous friendly group.

## Engine Notes

- The implementation uses the same radius-4 axial board, action encoding, pivot rules, and observation tensor as Gyre.
- Deploy actions are encoded as unique adjacent hex pairs.
- Pivot actions are encoded by anchor hex, starting neighbor direction, and target neighbor direction.
- If both clockwise and counter-clockwise arcs are clear for the same pivot destination, the engine treats them as one resulting move because the final position is identical.
- A pivot path is blocked by any friendly or opposing occupied hex and by the board boundary.
- A non-winning position with no legal deploy or pivot is losing for the side to move because passing is not allowed.

## Expected Metric Impact

The variant targets Gyre's weakest Bushnell dimensions directly:

- **Tension:** Early forced wins are delayed, giving both sides more turns where value can move.
- **Decision volume:** The same broad action set persists across a longer effective game.
- **Stakes:** Winning threats should require larger connected structures, making individual blocking and pivot decisions matter for more plies.

The tradeoff is that the game becomes more positional and may need a higher move cap during training and evaluation.

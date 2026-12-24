# GyreVariant2

## Overview

*GyreVariant2* is a focused rules variant of *Gyre* designed to preserve the original three-edge race while forcing the hinged-domino movement system to matter.

The published Gyre Bushnell run showed a solved deploy race: games averaged 6.772 plies, 239 of 500 games ended on ply 5, Onyx won 494 of 500 games, and every sampled opening began `Deploy E1-E2`. GyreVariant1 fixed the early corner rush by requiring three mutually non-adjacent edges, but the Large samples suggest that change can overcorrect: one game truncated at 445 plies, pivoting dominated, and value stayed almost completely flat.

The single tweak in GyreVariant2 is the win trigger. A normal three-edge Tri-Link is still the target, but it scores only if the last move was a pivot by the winning player.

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

The game is won immediately when a player forms a **Kinetic Tri-Link**.

A Kinetic Tri-Link is a single connected group of that player's occupied hexes that touches at least three different outer edges, and the just-played move must be a pivot by that player.

Deploying a three-edge group creates a live threat but does not score immediately. The player must preserve or rebuild that group and finish a later turn with a pivot. This keeps the original Gyre geography while making blockers, hinge anchors, and swing paths tactically relevant.

Tiles are connected when any of their hexes share a flat border with another friendly occupied hex. The connected group may contain any number of tiles, but all edge contacts must belong to the same continuous friendly group.

## Engine Notes

- The implementation uses the same radius-4 axial board, action encoding, pivot rules, and observation tensor as Gyre.
- Deploy actions are encoded as unique adjacent hex pairs.
- Pivot actions are encoded by anchor hex, starting neighbor direction, and target neighbor direction.
- If both clockwise and counter-clockwise arcs are clear for the same pivot destination, the engine treats them as one resulting move because the final position is identical.
- A pivot path is blocked by any friendly or opposing occupied hex and by the board boundary.
- A non-winning position with no legal deploy or pivot is losing for the side to move because passing is not allowed.

## Expected Metric Impact

GyreVariant2 targets the two observed failure modes:

- **Against base Gyre:** pure deployment cannot end the game, so the first-player corner script must survive at least one pivot turn and can be blocked.
- **Against GyreVariant1:** the edge target is not widened to opposite-side triples, so games should remain decisive before long pivot cycles dominate.
- **Bushnell target:** higher effective game length and decision volume than base Gyre, with more value movement than Variant1 because ordinary three-edge threats remain close enough to convert.

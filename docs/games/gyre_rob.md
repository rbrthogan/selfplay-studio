# Gyre Rob

## Overview

*Gyre Rob* is a focused variant of *Gyre* that keeps the original hinged-domino movement and
ordinary three-edge Tri-Link win condition, but removes the six acute corner hexes from play.

The base game often collapses into a short rush for corner-adjacent edge contacts. Gyre Rob attacks
that failure directly: each hex that lies at the meeting point of two outer edges is a permanent
obstacle. Pieces may not deploy onto those hexes, pivot into them, or swing through them.

The result should preserve Gyre's compact tactical goal while forcing players to build through the
edge lanes and inner board instead of ending the game by claiming corner geometry immediately.

## Components

- **Board:** A regular hexagonal grid with side length 5, using the same 61-hex coordinate system as
  Gyre.
- **Obstacles:** The six corner hexes are blocked for the entire game: `A5`, `A9`, `E1`, `E9`,
  `I1`, and `I5`.
- **Playable Hexes:** The remaining 55 hexes are playable.
- **Edges:** The six outer boundaries of the original hexagonal board.
- **Pieces:** 20 identical hinged tiles:
  - 10 Onyx tiles.
  - 10 Alabaster tiles.

Each hinged tile is a domino made of two fused regular hexagons and always covers exactly two
adjacent playable hexes.

## Setup

- The board begins empty except for the six permanent corner obstacles.
- Onyx takes the 10 Onyx hinged tiles.
- Alabaster takes the 10 Alabaster hinged tiles.
- Onyx moves first.

## Turn Sequence

On a player's turn, they must choose exactly one action. Passing is not allowed.

### Option 1: Deploy

Place one tile from your supply onto any two adjacent, empty, playable hexes on the board.

You may deploy only while you still have at least one tile in supply. A deploy may not use a blocked
corner hex.

### Option 2: Pivot

Choose one of your tiles already on the board and move it by executing a pivot.

1. **Anchor:** Declare one of the two hexes occupied by the chosen tile as the stationary anchor.
2. **Swing:** Lift the other half of the tile and rotate it to a new, empty, playable hex adjacent
   to the anchor.
3. **Arc Constraint:** The swinging half travels along the ring of six hexes immediately
   surrounding the anchor. Choose either clockwise or counter-clockwise motion. Every traversed hex
   on that path, including the destination, must be empty and playable after the swinging half has
   been lifted.

The path may not pass through occupied hexes, blocked corner hexes, or the board boundary.

By alternating which half acts as the anchor on later turns, a player can walk a tile across the
board.

## Win Condition

The game is won immediately when a player forms a **Tri-Link**.

A Tri-Link is a single connected group of that player's occupied hexes that touches at least three
different outer edges of the original board. The blocked corner hexes still define edge geography,
but they cannot themselves be occupied or counted as part of a group.

Tiles are connected when any of their hexes share a flat border with another friendly occupied hex.
The connected group may contain any number of tiles, but all edge contacts must belong to the same
continuous friendly group.

## Engine Notes

- The implementation uses the same radius-4 axial board, action encoding, and observation tensor as
  Gyre, so existing Gyre models and UI tooling can share the same policy shape.
- The playable board excludes the six corner squares. The serialized state includes
  `blocked_squares` and `blocked_square_names` for dashboard and play-app rendering.
- Deploy actions are encoded as unique adjacent hex pairs, but actions touching blocked corners are
  illegal.
- Pivot actions are encoded by anchor hex, starting neighbor direction, and target neighbor
  direction. Blocked corners are treated like permanent occupied blockers for route checking.
- If both clockwise and counter-clockwise arcs are clear for the same pivot destination, the engine
  treats them as one resulting move because the final position is identical.
- A non-winning position with no legal deploy or pivot is losing for the side to move because
  passing is not allowed.

## Expected Metric Impact

Gyre Rob is designed to be a smaller correction than the earlier scoring-rule variants.

- **Against base Gyre:** corner deployment scripts should disappear because the immediate two-edge
  corner contacts are unoccupiable.
- **Against wide-target variants:** the win condition remains an ordinary three-edge Tri-Link, so
  the game should stay tactically sharp instead of drifting into long low-stakes pivot cycles.
- **Decision volume:** the opening should shift from corner racing to lane building around the six
  blockers, increasing effective length without changing the piece set or policy size.

For full auto-curriculum training, start with:

```bash
selfplay maintain-auto gyre_rob
```

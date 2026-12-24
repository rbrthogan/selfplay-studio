# Gyre

## Overview

*Gyre* is a deterministic, perfect-information abstract strategy game where players command a fixed set of hinged polyhex dominos.

Rather than simply occupying space, pieces in *Gyre* act as kinetic physical barriers and mobile walkers. Players vie for territorial control by anchoring one half of a piece and swinging the other half in a sweeping arc. Because swings cannot pass through other pieces, positioning becomes a geometrical contest of blocking opposing arcs while keeping friendly pieces unpinned.

The goal is to walk and connect pieces across the board until one player forms a unifying shape that touches three different outer edges.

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

The game is won immediately when a player forms a **Tri-Link**.

A Tri-Link is a single connected group of that player's occupied hexes that touches at least three different outer edges of the board.

Tiles are connected when any of their hexes share a flat border with another friendly occupied hex. The connected group may contain any number of tiles, but all edge contacts must belong to the same continuous friendly group.

## Engine Notes

- The implementation uses a radius-4 axial hex board, matching the 61-hex side-length-5 board.
- Deploy actions are encoded as unique adjacent hex pairs.
- Pivot actions are encoded by anchor hex, starting neighbor direction, and target neighbor direction.
- If both clockwise and counter-clockwise arcs are clear for the same pivot destination, the engine treats them as one resulting move because the final position is identical.
- A pivot path is blocked by any friendly or opposing occupied hex and by the board boundary.
- If a non-winning position ever has no legal deploy or pivot, the engine adjudicates the side to move as losing because passing is not allowed.

## Emergent Complexity

Despite its compact ruleset, *Gyre* creates substantial strategic depth through spatial geometry and physical obstruction.

### Pinning and Trapping

Because swings require an empty arc, placing a piece near an opponent's hinge can freeze a tile in place. A single blocker can deny a short swing, while a well placed second blocker can close the long route around the anchor too.

### Action Economy vs. Board Presence

Early play rewards deploying to claim flexible board presence. Later, once supplies run low or the board becomes crowded, players must pivot existing tiles to convert static walls into mobile walkers.

### Overlapping Arcs

Every tile creates potential future arcs for both sides. Moving a piece to build a Tri-Link can also unblock an opponent's pivot, so players must evaluate the board as a network of visible occupied hexes and invisible swing paths.

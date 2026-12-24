# Shadow-Point

## Overview

*Shadow-Point* is a deterministic spatial blockade game where every stone casts a
point-symmetric shadow across a 12x12 board. Players grow connected territories
from their first perimeter stone, while every placement permanently makes the
reflected square illegal for both players.

The central tension is that each local expansion also attacks the opposite side
of the board. A move can extend your own chain while dropping a shadow into an
opponent's future route, but those same shadows can wall off your own expansion
if placed carelessly.

## Components

- **Board:** A 12x12 square grid with the geometric center marked at the
  intersection of the four middle squares.
- **Stones:** 72 White stones and 72 Black stones.

## Setup

The board begins empty.

White moves first.

## Coordinates

Files run from **A** through **L**. Ranks run from **1** through **12**.

The point-symmetric opposite of a square is found by reflecting it through the
center dot. For example:

- **A1** reflects to **L12**.
- **A12** reflects to **L1**.
- **F6** reflects to **G7**.

## Rules

On your turn, place exactly one stone of your color on a legal square.

### Adjacency Rule

For your first stone, you must place on any legal perimeter square.

For every later stone, you must place orthogonally adjacent to at least one of
your own stones. Diagonal contact does not count.

### Reflection Constraint

You may not place on an occupied square.

You may not place on a square whose opposite square is occupied by any stone.
Those opposite squares are shadowed and are permanent walls for both players.

## Win Condition

If the player to move has no legal placement, they lose immediately. The other
player wins.

## Implementation Notes

The engine uses one action per board square, so the action space has 144 actions.
The current player's legal actions are recomputed from:

- occupied stones,
- point-symmetric shadows,
- perimeter access for a player's first stone,
- orthogonal own-stone adjacency after that first stone.

For training, the canonical frame reflects Black-to-move positions through the
same point symmetry used by the rules.

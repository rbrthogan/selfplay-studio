# Moraine

## Overview

*Moraine* is an abstract strategy game of momentum, spatial control, and claustrophobia.

Players slide light discs across an 8x8 board. A light disc cannot stop voluntarily; it keeps moving in a straight orthogonal line until the board edge or another piece blocks its path. When a light disc collides with a friendly light disc, the two pieces combine into a permanent heavy stack.

Heavy stacks are immovable. They become the walls and backboards that make later movement precise, but every stack also costs the owner mobile material. The winner is the player who leaves their opponent with no legal slide.

## Components

- **Board:** A standard 8x8 square grid.
- **Light Pieces:** Single discs that can slide.
- **Heavy Pieces:** Two friendly discs stacked together. Heavy pieces are immovable and permanent.
- **Colors:** White and Black.

The listed setup uses eight light discs per side on the board. Physical sets with additional discs can treat the extras as spare material; no new discs enter play.

## Setup

White begins with light pieces on:

- A1
- C1
- E1
- G1
- B2
- D2
- F2
- H2

Black mirrors this setup with light pieces on:

- A8
- C8
- E8
- G8
- B7
- D7
- F7
- H7

No heavy pieces are present at setup. White moves first.

## Turn Sequence

On a player's turn, they must make exactly one legal movement. Passing is not allowed.

### 1. Choose a Light Piece

The active player chooses one of their own light pieces.

Heavy pieces are permanently immovable and may never be chosen to move.

### 2. Slide Orthogonally

The chosen light piece slides north, east, south, or west.

- The piece must move at least one square.
- The piece cannot stop voluntarily.
- The piece continues in the chosen direction until it reaches an obstacle.

An obstacle is:

- The edge of the board.
- Any enemy light piece.
- Any enemy heavy piece.
- Any friendly heavy piece.
- Any friendly light piece.

If the adjacent square in the chosen direction is off-board or occupied, that slide is illegal because the piece cannot move at least one square.

### 3. Stop or Combine

If the obstacle is the board edge, an enemy piece, or a friendly heavy piece, the moving light piece stops on the final empty square immediately before the obstacle.

If the obstacle is a friendly light piece, the moving light piece collides with it and stacks on top of it. Both light pieces are removed and replaced by one friendly heavy piece on the collided-with square.

Colliding with a friendly heavy piece does not create a larger stack. The moving light piece simply stops adjacent to that heavy piece.

## Win Condition

A player wins immediately when their opponent starts a turn with no legal moves.

A player has no legal moves if:

- They have no light pieces remaining.
- Every remaining light piece is blocked in all four orthogonal directions by board edges or occupied squares.

## Engine Notes

- The engine follows the explicit eight-piece setup listed above.
- Actions are encoded as a source square plus one of four slide directions.
- Legal move generation considers only the active player's light pieces.
- A slide into an adjacent obstacle is illegal because the piece would not move.
- Friendly-light collisions merge on the collided-with square, while the empty square immediately before the collision remains empty.
- Heavy pieces are stored by color for ownership and rendering, but all heavy pieces are physical obstacles for both players.
- Terminal positions are normal-play: the side to move with no legal action loses.
- The default training cap is 160 plies, matching the small local configuration.

## Emergent Complexity

*Moraine* turns mobility into a finite resource.

Early in the game, open lanes make pieces hard to control. A disc can overshoot the middle of the board unless another piece or the edge creates a stopping point. Heavy pieces solve that problem by creating permanent backboards, but forming one consumes two light pieces and reduces the owner's future move supply.

This creates a sharp strategic tension. A central heavy stack may unlock precise movement for the player who built it, while also becoming a wall the opponent can use. A poorly timed merge can strand friendly discs or leave the player with too few light pieces to keep moving.

Strong play requires reading entire orthogonal lanes, building walls without sealing off escape routes, and forcing the opponent into moves that collapse their own mobility.

# Brace

## Overview

*Brace* is a perfect-information abstract strategy game about frictionless movement, shared
structure, and custodian capture.

Players control White and Black Stones on a 9x9 grid. Neutral Pillars belong to neither player but
may be moved by either player. Every move is a slide: the chosen piece travels orthogonally until it
is stopped by the board edge or by the square immediately before another physical piece.

Captures happen only when the active player creates a custodian bracket. The moved piece, whether it
is a player Stone or a Neutral Pillar, must end adjacent to an opponent Stone, with one of the
active player's Stones or any Neutral Pillar on the opposite side.

The first player to eliminate the opponent's Stones, or leave the opponent with no legal slide, wins.

## Components

- Board: a 9x9 square grid.
- Player Stones: six White Stones and six Black Stones.
- Neutral Pillars: nine shared neutral blocks.
- Coordinates: files `A` through `I`; ranks `1` through `9`.

## Setup

The initial position is fixed:

- Neutral Pillars: `C3`, `E3`, `G3`, `C5`, `E5`, `G5`, `C7`, `E7`, `G7`.
- White Stones: `B1`, `C1`, `D1`, `F1`, `G1`, `H1`.
- Black Stones: `B9`, `C9`, `D9`, `F9`, `G9`, `H9`.
- White moves first.

The open `A`, `E`, and `I` files create long sliding lanes from the first turn, while the central
Pillar lattice gives both players immediate backstops to manipulate.

## Rules

### Turn Sequence

On a turn, the current player must choose exactly one movable piece:

- one of their own Stones, or
- any Neutral Pillar.

The player may not move an opponent Stone.

The chosen piece slides in one orthogonal direction:

- north
- east
- south
- west

The piece must move at least one square. If the adjacent square in the chosen direction is outside
the board or occupied, that slide is not legal.

### Frictionless Sliding

A sliding piece cannot stop voluntarily.

It continues in a straight line until the next step would leave the board or enter an occupied
square. It then stops on the last empty square before that obstacle.

The board edge is a wall for movement, but it is not a capture piece.

### Custodian Capture

After the moved piece stops, check the four orthogonal directions from its final square.

An opponent Stone is captured if:

1. the adjacent square in that direction contains an opponent Stone, and
2. the next square beyond that opponent Stone contains a valid Anvil.

A valid Anvil is:

- one of the active player's Stones, or
- any Neutral Pillar.

The board edge is not an Anvil. A Stone cannot be captured by being pressed against the wall.

Neutral Pillars can initiate captures when moved, and they can also serve as stationary Anvils.
Neutral Pillars are never captured or removed.

Captures are active only. A player who slides their own Stone into a square flanked by enemy Stones
does not lose that Stone.

Multiple opponent Stones can be captured by one move if the moved piece creates more than one valid
orthogonal bracket.

## Win Condition

Brace uses decisive win conditions:

- Elimination: if a player removes all opponent Stones, that player wins immediately.
- Stalemate: if the player to move has no legal slide with any of their remaining Stones or any
  Neutral Pillar, that player loses.

Passing is not allowed.

## Implementation Design

The engine represents each action as a source square plus an orthogonal direction:

- `action = source_square * 4 + direction`
- directions are ordered `N`, `E`, `S`, `W`
- the slide destination is derived from the current board state

The immutable state stores:

- White Stone squares.
- Black Stone squares.
- Neutral Pillar squares.
- Current player.
- Last action.
- Last source square.
- Last destination square.
- Captured Stone squares from the previous move.
- Ply count.

Legal action generation scans the current player's Stones and all Neutral Pillars. A slide is legal
only when the adjacent square in the chosen direction is empty and in bounds.

Capture generation checks only the four squares adjacent to the moved piece's final square. This
keeps custodian capture adjacent and active, and prevents wall captures.

The neural observation uses eight planes:

1. Current player's Stones.
2. Opponent Stones.
3. Neutral Pillars.
4. Legal slide source squares.
5. Legal slide destination squares.
6. Last source square.
7. Last destination square.
8. Normalized ply progress.

For Black-to-move positions, the board is reflected across the horizontal axis before encoding and
action canonicalization. This aligns Black's starting perspective with White's starting perspective.

## Visual Design

The dashboard and arcade renderer uses:

- A warm engraved 9x9 board with restrained coordinate labels.
- White and Black wooden discs with physical highlights and shadows.
- Square amber Neutral Pillars to make shared backstops visually distinct from Stones.
- Dashed teal slide lanes that show legal movement direction and final stopping square.
- A burnt last-slide trace and capture markers for reviewing custodian tactics.
- Clickable live slide lanes during arcade and dashboard play.

The board is designed to make the two important questions easy to answer at a glance:

- Which pieces can slide?
- Where will each slide actually stop?

## Training Recipe

Brace has no reference bot, so it should use the same no-bot auto-curriculum recipe as other new
custom games:

- Start with `selfplay maintain-auto brace`.
- Let the probe choose the starting tier.
- Promote by tier-normalized checkpoint-lag plateau checks.
- Use outcome-weighted replay.
- Keep root-visit recording enabled for convergence diagnostics.
- Use a longer move cap than placement games because neutral Pillar maneuvering can create cycles
  before decisive captures emerge.

The starter TOML preset at `configs/brace_small.toml` is for local smoke and early experiments.
Longer runs should prefer the auto-curriculum entrypoint above.

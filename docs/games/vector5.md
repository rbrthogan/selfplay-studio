# Vector 5

## Overview

*Vector 5* is a tactical pattern-building game played on the intersections of a triangular grid
inside a hexagon.

Players do not place Stones freely. Each Stone enters from an empty perimeter vertex and slides
inward along a straight grid line. It stops only when the next vertex would be occupied or outside
the opposite side of the board.

The goal is to create exactly five contiguous Stones of your color in a straight line along one of
the triangular grid's three axes.

## Components

- Board: a hexagonal triangular-grid board with five vertices per side.
- Playable intersections: 61.
- Stones: 30 Black Stones and 30 White Stones.
- Coordinates: the implementation labels the skewed axial board as `A1` through `I9`; coordinates
  outside the hexagon are rejected.

## Setup

The board starts empty.

Black moves first.

## Board Geometry

The implementation uses axial hex coordinates with radius `4`. This gives:

- 61 valid vertices.
- 24 perimeter vertices.
- 6 corner vertices.
- 18 non-corner perimeter vertices.

The triangular grid has three straight axes. Each directed slide uses one of the six axial
directions:

- `E`
- `NE`
- `NW`
- `W`
- `SW`
- `SE`

These six directions form three opposing axis pairs.

## Rules

### Entry Point

On a turn, the current player chooses an empty perimeter vertex.

Interior vertices cannot be selected as entry points. Occupied perimeter vertices cannot be selected.

### Trajectory

The player chooses an inward grid direction from that entry point.

Corner vertices have one inward direction. Non-corner perimeter vertices have two inward directions.
Directions that travel along the perimeter or out of the board are not legal.

### Slide

The Stone slides along the chosen direction.

If the adjacent vertex is occupied, the Stone stops immediately on the entry vertex.

Otherwise, the Stone continues through empty vertices until the next step would:

- leave the board, or
- enter a vertex occupied by either player's Stone.

The Stone stops on the last empty vertex before that obstacle.

### Placement

The Stone remains on its stopping vertex permanently.

Stones never move after placement and are never captured.

Passing is not allowed.

## Win Condition

A player wins immediately by forming exactly five contiguous Stones of their color in a straight line
along any of the three axes.

Runs longer than five are not exact-five wins. A six-Stone contiguous run does not count as a win
unless it also creates a separate maximal run of exactly five elsewhere.

If all 60 Stones are placed without an exact-five win, the game is a draw. If the board becomes full
or no perimeter entry vector remains before a win, the game is also scored as a draw.

## Implementation Design

Actions encode an entry vertex plus one directed grid direction:

- `action = entry_square * 6 + direction`
- directions are ordered `E`, `NE`, `NW`, `W`, `SW`, `SE`

The immutable state stores:

- Black Stone squares.
- White Stone squares.
- Current player.
- Last action.
- Last entry vertex.
- Last stopping vertex.
- Ply count.

Legal action generation scans every empty perimeter vertex and includes only inward directions.

Slide resolution is deterministic:

1. reject non-perimeter entries, occupied entries, and non-inward directions;
2. if the adjacent vertex is occupied, stop on the entry vertex;
3. otherwise continue until the next step would leave the board or hit a Stone.

The neural observation uses eight planes on a 9x9 axial bounding box:

1. Current player's Stones.
2. Opponent Stones.
3. Valid board vertices.
4. Legal entry vertices.
5. Legal stopping vertices.
6. Last entry vertex.
7. Last stopping vertex.
8. Normalized ply progress.

Coordinates outside the hexagon remain zero except in no planes.

## Visual Design

The dashboard and arcade renderer uses:

- A point-based hex board rather than square cells.
- Subtle triangular grid lines between adjacent valid vertices.
- Go-like Black and White Stones.
- Amber entry-to-stop vectors for legal moves.
- Hollow diamond markers for stopping vertices so legal destinations do not read as Stones.
- Perimeter coordinate labels only, keeping the center clear for pattern recognition.
- Teal last-vector highlighting for reviewing the previous slide.

The board is designed around two questions:

- Which perimeter vertices are usable now?
- Where will each vector actually stop?

## Training Recipe

Vector 5 has no reference bot, so it should use the same no-bot auto-curriculum recipe as other
custom games:

- Start with `selfplay maintain-auto vector5`.
- Let the probe choose the starting tier.
- Promote by tier-normalized checkpoint-lag plateau checks.
- Use outcome-weighted replay.
- Keep root-visit recording enabled for convergence diagnostics.
- Use a 60-ply cap to match the physical component limit.

The starter TOML preset at `configs/vector5_small.toml` is for local smoke and early experiments.
Longer runs should prefer the auto-curriculum entrypoint above.

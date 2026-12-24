# Ecliptic

## Overview

*Ecliptic* is a pure abstract strategy game about territorial projection and spatial denial.

Players place stationary Obelisks on an 8x8 grid. Every Obelisk projects line-of-sight in all
eight orthogonal and diagonal directions. A player may place only on an empty square illuminated by
one of their own Obelisks.

Every Obelisk is opaque. White and Black pieces both block all projected lines, so each placement
expands future reach while also cutting off existing beams.

The first player who has no legal placement on their turn loses.

## Components

- Board: an 8x8 square grid.
- Pieces: White Obelisks and Black Obelisks.
- Coordinates: files `A` through `H`; ranks `1` through `8`.

## Setup

The initial position is fixed and symmetrical:

- White Obelisks: `B2`, `G7`.
- Black Obelisks: `B7`, `G2`.
- White moves first.

White's starting Obelisks share one long diagonal, and Black's starting Obelisks share the reflected
diagonal. This creates immediate tension around the central lines.

## Rules

### Line-of-Sight

Line-of-sight radiates from each Obelisk in these eight directions:

- north
- north-east
- east
- south-east
- south
- south-west
- west
- north-west

An empty square is illuminated by a player if at least one of that player's Obelisks can see it
along an uninterrupted straight line.

### Eclipse Rule

Every Obelisk blocks line-of-sight, regardless of color.

A beam stops before the first occupied square it reaches. It does not illuminate the occupied square
and it does not continue beyond that square.

### Turn Sequence

On a turn, the current player places exactly one Obelisk of their color on an empty illuminated
square.

Pieces never move and are never removed.

## Win Condition

The game uses normal play:

- If the current player has at least one legal placement, they must place an Obelisk.
- If the current player has no legal placement, they lose.
- The other player wins.

## Implementation Design

The engine represents actions as the 64 board squares. A legal action is any empty square in the
current player's illumination set.

The immutable state stores:

- White Obelisk squares.
- Black Obelisk squares.
- Current player.
- Last placement.
- Ply count.

Illumination is recomputed by scanning outward from each Obelisk in all eight directions until the
scan leaves the board or reaches any occupied square.

The neural observation uses seven planes:

1. Current player's Obelisks.
2. Opponent Obelisks.
3. Current player's illuminated empty squares.
4. Opponent illuminated empty squares.
5. Current legal placements.
6. Last placement.
7. Normalized ply progress.

For Black-to-move positions, the board is reflected across the horizontal axis before encoding and
action canonicalization. This makes Black's starting perspective align with White's starting
perspective.

## Visual Design

The dashboard and arcade renderer uses:

- A dark mineral board with subtle alternating cells.
- Warm gold beams for White projection.
- Cool cyan beams for Black projection.
- Tall faceted Obelisks instead of flat stones.
- Dashed halos on legal placement squares.
- A live transparent hit target over each legal square during arcade play.

The board is intended to make shadow and projection readable without replacing the game state with
decorative effects.

## Training Recipe

Ecliptic has no reference bot, so it should use the same no-bot auto-curriculum recipe as other new
games:

- Start with `selfplay maintain-auto ecliptic`.
- Let the probe choose the starting tier.
- Promote by tier-normalized checkpoint-lag plateau checks.
- Use outcome-weighted replay.
- Keep root-visit recording enabled for convergence diagnostics.

The starter TOML preset at `configs/ecliptic_small.toml` is for local smoke and early experiments.
Longer runs should prefer the auto-curriculum entrypoint above.

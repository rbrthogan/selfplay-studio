# GyreVariant4

## Analysis of the First Four Gyre Runs

The four sampled Gyre rulesets show a clear trajectory from a solved opening race to a tense, strategic spatial contest.

| Ruleset | Mean length | Effective length | Decision volume | Stakes (Mean) | Tension | P0 result shape |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gyre | 6.772 | 0.300 | 0.775 | 0.00385 | 0.012 | 98.8% P0 wins |
| GyreVariant1 | 274.387 | 273.906 | 580.549 | 0.00086 | 0.068 | 23.6% P0 wins, 56.6% draws |
| GyreVariant2 | 11.726 | 6.242 | 16.761 | 0.02068 | 0.184 | 95.8% P0 wins |
| GyreVariant3 | 18.074 | 16.384 | 48.176 | 0.05218 | 0.806 | 68.6% P0 wins, 0.8% draws |

### Review of Variants 1-3
*   **Base Gyre:** Solved opening race. Onyx (P0) wins 98.8% of the time, typically in under 10 plies, by racing tiles straight to the edges.
*   **Variant 1 (Non-adjacent edges):** High entropy but low stakes. The game is extremely long (~274 plies) but drifts into repetitive pivot cycles and draws (56.6%), resulting in low tension.
*   **Variant 2 (Blocked cells):** Restored tension, but failed to stop the corner rush. Onyx still wins 95.8% of the time by setting up early Tri-Links and cashing them out with later pivots.
*   **Variant 3 (Kinetic Tri-Link):** Win must be achieved via a pivot. This solved the "cheap" direct-deploy wins and dramatically improved tension to **0.806** and decision volume to **48.176**. However, Onyx still holds a **68.6%** win-rate because they can deploy tiles directly onto the perimeter to establish the structure, requiring only a single final pivot to win.

---

## The Tweak: Inland-Only Deployments

To balance the first-player advantage and further expand the decision volume, **GyreVariant4** introduces a spatial restriction on placement:

> **Inland Deployments Only:** Tiles may only be deployed such that both hexagons of the placed tile lie in the interior/inland hexes of the board (radius $\le 3$). Deploying a tile with either end on the perimeter (radius $= 4$) is illegal.

*   **Pivoting** remains unrestricted: tiles may swing onto or along the perimeter.
*   **Created Kinetic Tri-Link** (from Variant 3) is retained: a win must be achieved by a pivot action that completes the Tri-Link.

### Expected Metric Impact
1.  **Balance:** By preventing P0 from deploying pieces directly onto the perimeter, the first-player race to the edge is dismantled. P0 must deploy inland and then use pivot actions to walk tiles toward the perimeter, giving P1 (Alabaster) ample time to intercept and block.
2.  **Decision Volume:** The requirement to pivot pieces from the interior to the exterior increases the minimum number of plies to win, expanding the mid-game and increasing the effective decision volume.
3.  **Tension:** Corridors between the interior and the perimeter become highly contested tactical choke points. The battle shifts from a race to a spatial blockade.

---

## Overview

*GyreVariant4* is a deterministic, perfect-information abstract strategy game played on a regular hexagonal grid of side length 5 (61 hexes). Players deploy and pivot hinged polyhex dominoes. The goal is to form a connected friendly group touching three different outer edges, achieved via a final kinetic pivot.

## Components

- **Board:** A regular hexagonal grid containing 61 playable hexes.
- **Edges:** The six outer boundaries of the board (radius = 4).
- **Pieces:** 20 identical hinged tiles (10 Onyx, 10 Alabaster). Each tile is a domino covering exactly two adjacent hexes.

## Turn Sequence

On a player's turn, they must choose exactly one action:

### Option 1: Deploy
Place one tile from supply onto any two adjacent, empty hexes on the board, provided both hexes are **inland** (radius $\le 3$).
*   You may deploy only if you have at least one tile in your supply.
*   Both hexes of the deployed tile must have a radius $\le 3$. Deployments on the perimeter (radius = 4) are prohibited.

### Option 2: Pivot
Choose one of your tiles on the board, declare one of its occupied hexes as the stationary anchor, and rotate the other half of the tile to an empty adjacent hex.
*   **Arc Constraint:** The swinging half moves along the ring of hexes immediately surrounding the anchor. Every traversed hex on the path must be empty and lie within the board boundary.
*   Pivoting onto perimeter hexes (radius = 4) is **fully legal**.

## Win Condition

The game is won immediately when a player forms a **Created Kinetic Tri-Link**:
*   The just-played move was a pivot by that player.
*   After the pivot, that player has a connected group touching at least three different outer edges.
*   Before the pivot, with the moved half restored to its previous hex, that player did not have any connected group touching three different outer edges.

## Run Auto-Curriculum Training

To train the auto-curriculum for `gyre_variant4`, run:

```bash
selfplay maintain-auto gyre_variant4
```

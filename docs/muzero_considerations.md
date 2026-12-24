# AlphaZero vs MuZero

MuZero is worth considering for later phases, but it is not the best first implementation for this
repository.

## Why AlphaZero Fits the Current Goal

- the target use case is testing newly designed board-game rules, so the game dynamics are known
- when debugging a new game design, rule transparency matters more than learned latent dynamics
- instrumentation is simpler and more trustworthy when the search tree expands real game states
- the implementation surface is much smaller, which makes it easier to verify locally

## When MuZero Would Become Better

- if you want to experiment with environments where the rules are hidden or incomplete
- if game state transitions become expensive enough that learning a compact dynamics model is worth
  the added complexity
- if you want a single stack that can move from board games into domains without a clean simulator

## Practical Recommendation

Start with AlphaZero, but preserve the separation between:

- game state encoding
- search node expansion
- policy/value inference
- training targets and replay storage

That separation keeps the door open for a later MuZero branch without committing the whole project
to model-based latent dynamics before the simpler baseline is validated.

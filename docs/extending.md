# Adding a game

For a game that fits the [Markdown format](studio.md#design-formats-and-account-use),
start with [Lanterns](../examples/lanterns-offline.md). Its `selfplay-js` block defines
the initial position, legal actions and state transition. The
[rules contract](../src/selfplay/studio/rules.py) documents the fields and bounds.

Use the Python interface below for a reusable built-in game. This is also the route
for custom encodings or rules that fall outside the Markdown adapter's limits.

## Game Interface Contract

Implement a [`Game` subclass](../src/selfplay/core/game.py) with these properties and methods.

- `action_size`: fixed policy vector size for the game
- `observation_shape`: tensor shape consumed by the shared policy/value model
- `initial_state()`
- `current_player(state)`
- `legal_actions(state)`
- `next_state(state, action)`
- `is_terminal(state)`
- `terminal_value(state, player)`
- `encode_state(state)`
- `render(state)`
- `action_to_string(state, action)`
- `parse_action(state, action_text)`
- `serialize_state(state)` and `deserialize_state(payload)`

Use an immutable state so each search branch can advance without changing its parent.
Override `seeded_initial_state` when the starting layout depends on a seed. If a
turn takes several decisions, implement `bushnell_turn_index` to group them correctly.
For a board that rotates or reflects for the acting player, apply the same mapping
to policy actions and test that the forward and inverse mappings agree.

For a sparse policy, you can optionally override `max_legal_actions` with
a proven upper bound on the number of moves legal at any one time. Studio
uses this only to estimate the size of search trees. Every policy target and
action mask still has `action_size` entries. The default is `action_size`.
Keep the default if the bound is uncertain. A vectorised
`canonicalize_actions` must produce the same labels, in the same order,
as applying `canonicalize_action` to each action.

For games with groups of adjacent pieces, call
[`selfplay.games.grid.groups(board, rows, cols)`](../src/selfplay/games/grid.py).
Supply a flat tuple of integers. Zero represents an empty square. The
function returns the empty cells next to other empty cells and the groups
of matching pieces connected horizontally or vertically. Each group lists
its members, distinct empty neighbours and number of edges touching an
empty neighbour. The optional native extension covers rectangular boards
up to 19 × 19. The Python implementation also accepts larger boards.

[Compare search widths](studio-performance.md#try-it-with-your-own-game) with
your game and check the visit counts before interpreting the timings.

## Registration And UI Conventions

The [registry](../src/selfplay/games/registry.py) discovers packages in
`src/selfplay/games/` automatically. Follow these conventions.

- add a package at `src/selfplay/games/<name>/`
- export exactly one `Game` subclass from that package's `__init__.py`
- give the class a stable `name`
- override `player_names` if the game does not use the default `"player 1" / "player 2"` labels

To load the built-in game in Studio, create a Markdown file with one title and a
single marker. Replace `connect4` with the game's `name`.

```markdown
# Four in a Row
<!-- selfplay: connect4 -->
```

Studio displays `game.render(state)` for new Python games by default. To show the
tabletop, add a board mapping to [`frame`](../src/selfplay/studio/replay.py).
Verify alignment on both a live sample and a completed evaluation replay.

The [classic dashboard](research.md#inspect-and-play) gets side labels from
`game.metadata()`. To customize its replay view, export
`renderGameReplay(container, context)` from
`src/selfplay/dashboard/static/replay/<name>.js`.

## Design Constraints for New Games

- ensure `encode_state` is canonical from the current player's perspective
- make `action_to_string` and `parse_action` stable enough for logs and human play
- keep `serialize_state` JSON-friendly so replay files stay portable
- treat non-alternating turns as first-class if the game has them

## Instrumentation Expectations

Check these properties in a recorded game.

- self-play records should render correctly in replay JSON
- legal action strings should be readable in the terminal UI
- the observation tensor should be easy to inspect when debugging
- terminal outcomes should match `terminal_value`
- side labels should flow through `game.metadata()` so the CLI and dashboard stay game-accurate

## Recommended Validation Checklist

1. Write tests for opening legal moves, terminal detection, and at least one tricky rule.
2. Run a tiny smoke config on CPU and inspect a saved game record.
3. Play at least one human-vs-model game to verify parsing and rendering.
4. Inspect TensorBoard or `metrics.jsonl` to confirm loss and game-length trends are sensible.

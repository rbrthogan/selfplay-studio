# Adding a Built-in Game

**Most custom games don't need Python at all.** If your game fits Studio's
[Markdown / `selfplay-js` format](studio.md#design-formats-and-account-use)
(up to 19 × 19 board, 4,096 actions, 20 extra planes), start from
[examples/lanterns-offline.md](../examples/lanterns-offline.md) and the
[rules contract](../src/selfplay/studio/rules.py).

Use the Python `Game` interface below when you want a reusable built-in engine,
native speed, custom tensor encodings, or rules outside the Markdown adapter's
bounds.

## Game interface contract

Subclass [`Game`](../src/selfplay/core/game.py) and implement:

- **Spaces:** `action_size` (fixed policy vector size) and `observation_shape`
  (tensor shape fed to the network)
- **Rules:** `initial_state()`, `current_player(state)`, `legal_actions(state)`,
  `next_state(state, action)`, `is_terminal(state)`, `terminal_value(state, player)`
- **Encoding & I/O:** `encode_state(state)`, `render(state)`,
  `action_to_string(state, action)`, `parse_action(state, action_text)`,
  `serialize_state(state)`, `deserialize_state(payload)`

**Implementation tips:**

- Keep states **immutable** so MCTS branches never mutate parent nodes.
- Override `seeded_initial_state` if setup depends on a random seed, and
  implement `bushnell_turn_index` if one real turn spans multiple decisions.
- If `encode_state` rotates or reflects the board for the active player, apply
  the exact same symmetry to policy actions and unit-test that forward and
  inverse mappings match.
- **Sparse action spaces:** Optionally override `max_legal_actions` with a
  *proven* upper bound on legal moves per position so search allocates smaller
  trees (policy targets and masks still have `action_size` entries; keep the
  default if uncertain). A vectorized `canonicalize_actions` must match
  per-action `canonicalize_action` in order and value.
- **Connected groups helper:** For games with orthogonally connected groups
  (like Go), call [`selfplay.games.grid.groups(board, rows, cols)`](../src/selfplay/games/grid.py)
  with a flat integer tuple (`0` = empty). It returns empty cells adjacent to
  empty cells plus each group's members, distinct liberties, and touching empty
  edges (uses an optional native extension up to 19 × 19 and Python for larger
  boards).

See [trying search widths with your own game](studio-performance.md#try-it-with-your-own-game)
to benchmark your new adapter.

## Registration & UI conventions

The [game registry](../src/selfplay/games/registry.py) auto-discovers packages
under `src/selfplay/games/`:

1. Create `src/selfplay/games/<name>/` and export exactly one `Game` subclass
   from `__init__.py` with a stable `name`.
2. Override `player_names` if your game uses labels other than `"player 1"` /
   `"player 2"`.
3. Open it in Studio with a two-line Markdown marker file (replacing `connect4`
   with your game's `name`):

```markdown
# Four in a Row
<!-- selfplay: connect4 -->
```

By default, Studio renders new Python games using `game.render(state)`. To add a
tabletop board layout, map your game in [`frame`](../src/selfplay/studio/replay.py)
and check both live samples and completed evaluation replays. For the
[classic dashboard](research.md#inspect-and-play), side labels come from
`game.metadata()`, and custom replay renderers can export
`renderGameReplay(container, context)` from
`src/selfplay/dashboard/static/replay/<name>.js`.

## Design constraints & checklist

- Keep `encode_state` canonical from the active player's perspective.
- Make `action_to_string` / `parse_action` readable and stable for logs and human play.
- Keep `serialize_state` plain JSON for portable replays, and treat
  non-alternating turns as first-class when rules call for them.
- Verify that replay JSON renders cleanly, terminal outcomes match
  `terminal_value`, and side labels flow through `game.metadata()`.

**Before opening a PR:**

1. Write unit tests for opening moves, terminal detection, and at least one
   tricky edge case.
2. Run a short CPU smoke config and inspect a saved replay JSON.
3. Play at least one human-vs-model game to verify move parsing and rendering.
4. Check `metrics.jsonl` or TensorBoard to confirm sensible loss and game-length
   trends.

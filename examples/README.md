# Example Games

Drop any of these Markdown files onto [Selfplay Studio](../docs/studio.md) (or open **New design → Browse all** inside the app).

Not sure where to start? Drag **`orrery-offline.md`** onto Studio with **Preview** selected, then compare it with **`orrery-ii-offline.md`**.

## Ready to play offline (embedded rules)

These files include both the English rules and a verified `selfplay-js` engine, so they work completely offline with no account or coding agent needed.

| File | What it is | Great for testing… |
| --- | --- | --- |
| [orrery-offline.md](orrery-offline.md) | Three concentric clock-face rings; every placement rotates its ring one hour clockwise. First to align three stones on a spoke wins. | Spotting a strong first-player advantage and ring-board animations. |
| [orrery-ii-offline.md](orrery-ii-offline.md) | Same rotating clock face, one rule changed: you must own **two** complete spokes at the same time to win. | Comparing two rule versions side by side against Orrery. |
| [lanterns-offline.md](lanterns-offline.md) | 5×5 board with a blocked centre lantern. Claim two opposite corners of any 2×2 square where your opponent holds the other two. | Clean, compact custom `selfplay-js` starter template. |
| [cinder-run-offline.md](cinder-run-offline.md) | Two tanks on a 5×5 arena with bunkers. Every move leaves a permanent crater and fires sideways perpendicular to your path. | Custom piece silhouettes, blocked cells, and tactical movement. |
| [cairns-offline.md](cairns-offline.md) | 4×4 stacking game: slide larger pieces onto smaller ones to form a strictly increasing line of three—without uncovering a win for your opponent. | Multi-step turns and stacked pieces (`stackLevels`). |
| [relay-offline.md](relay-offline.md) | Cornerless 5×5 arena with four distinct piece roles (square, triangle, star, and jumping kite). Capture the opposing star or leave no legal move. | The custom [Piece API](../docs/studio.md#define-a-piece-once) with multiple movement types. |

## Built-in games

These one-line marker files launch Studio's fast built-in Python/native engines—no account needed.

| File | Game |
| --- | --- |
| [four-in-a-row.md](four-in-a-row.md) | Four in a Row (6×7 Connect 4) |
| [go9x9.md](go9x9.md) | Go 9×9 (the Bushnell index 1.000 reference game) |
| [chess.md](chess.md) | Standard Chess (8×8) |
| [gobblet.md](gobblet.md) | Gobblet (4×4 stacking line-up) |
| [canopy.md](canopy.md) | Canopy (3×3 stacking game) |

## Plain-English drafts (for AI build & rules review)

These contain written rules only—no embedded JavaScript. Use them to try Studio's rules checker, **Connect to ChatGPT**, or **Copy prompt** with your own coding agent.

| File | What it demonstrates |
| --- | --- |
| [lanterns.md](lanterns.md) | Shortest complete plain-English rulebook (six lines). |
| [orrery.md](orrery.md) | Plain-English version of Orrery. |
| [orrery-ii.md](orrery-ii.md) | Plain-English version of Orrery II. |
| [rules-review.md](rules-review.md) | **Crosscurrent**—a deliberately contradictory draft (two board sizes, two first players) for trying Studio's local rules review. |

## Scripting example

- **[studio-file.py](studio-file.py)** — Minimal Python script (standard library only) that submits any playable Markdown file to a running Studio server on port 8873, prints a live replay link, and outputs final JSON metrics:

```sh
uv run --no-project --python 3.12 examples/studio-file.py examples/orrery-offline.md > metrics.json
```

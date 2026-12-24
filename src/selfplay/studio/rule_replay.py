"""Replay a recorded line through two local rulesets. Neither model participates."""

from __future__ import annotations

import hashlib
from pathlib import Path

from selfplay.studio.replay import frame, matches_frame
from selfplay.studio.rules import DesignedGame


def _saved(log: Path):
    from selfplay.studio.jobs import load, read_status
    from selfplay.studio.runtime import MAX_SOURCE

    folder = log.parent
    status = read_status(folder)
    summary = folder / "summary.json"
    rules = folder / "rules.js"
    if (
        not status
        or status["status"] != "completed"
        or status.get("game") != "designed"
        or summary.is_symlink()
        or not summary.is_file()
        or summary.stat().st_size > 8 << 20
        or rules.is_symlink()
        or not rules.is_file()
        or rules.stat().st_size > MAX_SOURCE
    ):
        raise ValueError("Choose two completed custom games with saved rules.")
    metrics = load(summary)
    source = rules.read_bytes()
    if not (
        status["id"] == folder.name == metrics["id"]
        and metrics["game"] == "designed"
        and metrics["design_sha256"] == status["digest"]
        and metrics["rules_sha256"] == status["rules_sha256"] == hashlib.sha256(source).hexdigest()
        and metrics["max_moves"] == status["max_moves"]
        and metrics["seed"] == status.get("seed", metrics["seed"])
    ):
        raise ValueError("The saved rules or settings have changed.")
    return source.decode("utf-8"), metrics


def try_saved_rules(log: Path, moves: list[int], scan: bool):
    """Continue with the verified source, even if the Markdown has been edited."""
    from selfplay.studio.design import Design
    from selfplay.studio.tryout import try_position

    source, summary = _saved(log)
    design = Design(summary["title"], summary["design_sha256"], "embedded", source=source)
    return try_position(design, moves, scan=scan)


def compare_rules(log: Path, number: int, target: Path):
    """The client picks only the two runs and the one-based original game number."""
    from selfplay.studio.evaluations import evaluation_row
    from selfplay.studio.tryout import _child

    left, first = _saved(log)
    right, second = _saved(target)
    if left == right:
        raise ValueError("These runs have the same rules.")
    row = evaluation_row(log, number)
    turns = row["turns"]
    seed = first["seed"] + (number - 1) * 193
    if not (
        row["game"] == "designed"
        and type(row.get("game_index")) is int
        and row["game_index"] == number - 1
        and type(row.get("game_seed")) is int
        and row["game_seed"] == seed
        and 0 < number <= first["games"]
        and type(row["move_count"]) is int
        and 1 <= row["move_count"] == len(turns) <= first["max_moves"] <= 512
        and isinstance(row.get("positions"), list)
        and len(row["positions"]) == len(turns) + 1
        and type(row.get("truncated")) is bool
        and type(row.get("value_for_player_zero")) in (int, float)
        and row["value_for_player_zero"] in (-1, 0, 1)
        and (row["winner"] is None or type(row["winner"]) is int)
        and row["winner"] == {1: 0, -1: 1, 0: None}.get(row["value_for_player_zero"])
        and all(
            type(t["action"]) is int
            and type(t["player"]) is int
            and isinstance(t["legal_actions"], list)
            and len(t["legal_actions"]) <= 4096
            and all(type(x) is int for x in t["legal_actions"])
            for t in turns
        )
    ):
        raise ValueError("The original game needs a complete record of its positions and moves.")
    payload = dict(
        sources=[left, right],
        caps=[first["max_moves"], second["max_moves"]],
        seed=seed,
        moves=[[t["player"], t["action"], t["legal_actions"]] for t in turns],
        positions=row["positions"],
        value=row["value_for_player_zero"],
        truncated=row["truncated"],
    )
    return dict(number=number, **_child({"rule_replay": payload}))


def _position(game, state, index):
    visible = frame(game, state)
    over = game.is_terminal(state)
    limit = not over and index == game.cap
    return dict(
        **visible,
        legal=0 if over or limit else len(state.legal),
        player=state.player,
        outcome=int(game.terminal_value(state, 0)) if over else None,
        limit=limit,
    )


def _layout(game, position):
    return (
        game.rows,
        game.cols,
        game.actions,
        position.get("action_layout"),
        position.get("board_layout"),
        position.get("stack_levels"),
    )


def replay(*, sources, caps, seed, moves, positions, value, truncated):
    """Child process only. Stop the shared sequence when the next action no longer fits."""
    left, right = map(DesignedGame, sources)
    a, b = (game.seeded_initial_state(seed) for game in (left, right))
    if _layout(left, frame(left, a)) != _layout(right, frame(right, b)):
        raise ValueError("These games use different boards or move layouts.")
    if [left.cap, right.cap] != caps:
        raise ValueError("The move limit has changed.")
    pairs = []
    stop = None
    for i in range(len(moves) + 1):
        orig = _position(left, a, i)
        # The frozen board uses tuples. JSON records use arrays. Compare
        # exact cell types and metadata independent of object key order.
        if not matches_frame(left, a, positions[i]):
            raise ValueError("The rules no longer reproduce the saved board.")
        if stop is None:
            alt = _position(right, b, i)
            if orig["legal"] and alt["legal"] and set(a.legal) != set(b.legal):
                orig["different_choices"] = alt["different_choices"] = True
            if i:
                orig["action_id"] = alt["action_id"] = moves[i - 1][1]
            pairs.append([orig, alt])
        if i == len(moves):
            if truncated is not orig["limit"] or (0 if truncated else orig["outcome"]) != value:
                raise ValueError("The outcome no longer matches the original.")
            break
        player, action, legal = moves[i]
        if (
            orig["legal"] == 0
            or type(player) is not int
            or type(action) is not int
            or a.player != player
            or list(a.legal) != legal
            or action not in a.legal
        ):
            raise ValueError("The moves no longer match the original.")
        a = left.next_state(a, action)
        if stop is None:
            if alt["legal"] == 0:
                stop = "ended"
            elif b.player != player:
                stop = "player"
            elif action not in b.legal:
                stop = "illegal"
            else:
                b = right.next_state(b, action)
    return dict(
        mapping="cells" if pairs[0][0].get("action_layout") == "cells" else "numbers",
        pairs=pairs,
        actions=[m[1] for m in moves[: len(pairs) - 1]],
        recorded=len(moves),
        stop=stop,
    )

"""Play a designer's moves from the original position, without training or saving.

Only the action IDs come from the client. Private state, legality and the result
are always reconstructed by the same game adapter that the training worker uses.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

from selfplay.studio.replay import frame
from selfplay.studio.rules import DesignedGame

if TYPE_CHECKING:
    from selfplay.studio.design import Design

# A stalled script cannot keep spawning workers as a user clicks.
_SLOTS = threading.BoundedSemaphore(2)
_MAX_CHOICES = 64
_MAX_REPLIES = 4096


def advance(game, state, moves, cap, *, offset=0):
    for i, action in enumerate(moves, start=offset + 1):
        if game.is_terminal(state) or i > cap:
            raise ValueError(f"The game ended before move {i}.")
        if type(action) is not int or action not in game.legal_actions(state):
            raise ValueError(f"Action {action} is not legal at move {i}.")
        state = game.next_state(state, action)

    return state


def _play(game, moves, cap, *, scan=False):
    state = advance(game, game.initial_state(), moves, cap)
    return public_position(game, state, moves, cap, scan=scan)


def _scan(game, state, player, legal, *, last):
    """Check one action each, keeping the rules' own action order and win priority."""
    if not legal:
        raise ValueError("This game has ended. Go back a move to check replies.")
    if len(legal) > _MAX_CHOICES:
        raise ValueError(f"Choose a position with at most {_MAX_CHOICES} legal moves.")
    rows = []
    replies = 0
    for action in legal:
        after = game.next_state(state, action)
        wins = []
        if game.is_terminal(after):
            result = {1: "win", -1: "loss", 0: "draw"}[game.terminal_value(after, player)]
        elif last:
            result = "limit"
        elif game.current_player(after) == player:
            result = "again"
        else:
            choices = game.legal_actions(after)
            replies += len(choices)
            if replies > _MAX_REPLIES:
                raise ValueError(f"This position has more than {_MAX_REPLIES:,} replies to check.")
            for reply in choices:
                end = game.next_state(after, reply)
                if game.is_terminal(end) and game.terminal_value(end, 1 - player) == 1:
                    wins.append(int(reply))
            result = "exposed" if wins else "open"
        rows.append({"action": action, "result": result, "wins": wins})
    return {"player": player, "replies": replies, "rows": rows}


def _play_controls(game, result):
    if game.action_labels:
        result["labels"] = [game.action_labels.get(a, "") for a in result["legal"]]
    hint = game.spec.get("playHint")
    if isinstance(hint, str) and 0 < len(hint.strip()) <= 160:
        result["play_hint"] = hint.strip()
    if "black_player" in result["frame"]:
        result["black_player"] = result["frame"]["black_player"]


def public_position(game, state, moves, cap, *, scan=False):
    outcome = None
    if game.is_terminal(state):
        outcome = {1: "p1", -1: "p2", 0: "draw"}[game.terminal_value(state, 0)]
    elif len(moves) == cap:
        outcome = "limit"
    legal = [] if outcome else [int(a) for a in game.legal_actions(state)]
    custom = isinstance(game, DesignedGame)
    result = {
        "game": game.name,
        "frame": frame(game, state),
        "player": int(game.current_player(state)),
        "turn": int(game.bushnell_turn_index(state, len(moves))) + 1,
        "legal": legal,
        "labels": [] if custom else [game.action_to_string(state, a) for a in legal],
        "outcome": outcome,
        "max_moves": cap,
        "notes": str(game.spec.get("notes", ""))[:1000] if custom else "",
        "moves": moves,
    }
    if custom:
        _play_controls(game, result)
    if scan:
        result["scan"] = _scan(game, state, result["player"], legal, last=len(moves) + 1 >= cap)
    return result


def _child(payload, *, timeout=8):
    if not _SLOTS.acquire(blocking=False):
        raise ValueError("A rules test is still running. Try again in a moment.")
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "selfplay.studio.tryout"],
            input=json.dumps(payload).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        if proc.returncode:
            raise ValueError("The rules worker stopped. Check the game code.")
        result = json.loads(proc.stdout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("The rules took too long to play. Check for slow moves.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Could not read the position from the rules worker.") from exc
    finally:
        _SLOTS.release()
    if "error" in result:
        raise ValueError(result["error"])
    return result


def _builtin(name, moves, *, scan=False):
    from selfplay.studio.design import CAPS, builtin_game

    game = builtin_game(name)
    return _play(game, moves, CAPS.get(game.name, 512), scan=scan)


def probe_piece(data):
    return _child(data)


def check_design(design: Design) -> dict:
    """Explicit local test. Never execute submitted code in the API process."""
    if not design.source:
        raise ValueError("This check needs an embedded or previously implemented custom game.")
    return _child({"validate": True, "source": design.source}, timeout=15)


def try_position(design: Design, moves: list[int], *, scan=False) -> dict:
    if design.builtin and not scan:
        result = _builtin(design.builtin, moves)
    elif design.builtin or design.source:
        # Never evaluate user JavaScript in the browser or the API process.
        # Also bound the time spent checking replies on built-in boards.
        result = _child(
            {"builtin": design.builtin, "source": design.source, "moves": moves, "scan": scan}
        )
    else:
        raise ValueError("Add playable code to the draft before trying moves.")
    return {"title": design.title, **result}


def main():
    data = json.load(sys.stdin.buffer)
    try:
        if "piece" in data:
            # The probe uses a fixed program. The design travels only as JSON.
            from selfplay.studio.runtime import RulesRuntime

            runtime = RulesRuntime("""
                const spec = {};
                function initial() {return {};}
                function step(s,a) {return {targets:studio.targets(s.spec,s,a)};}
            """)
            board = data["board"]
            cells = [cell for row in board for cell in row]
            payload = dict(
                board=cells,
                pieceTypes=[1] * len(cells),
                spec=dict(rows=len(board), cols=len(board[0]), pieces=[data["piece"]]),
            )
            result = runtime.parse(runtime.step(json.dumps(payload), data["source"]))
        elif data.get("validate"):
            from selfplay.studio.design import validate_game, validation_report
            from selfplay.studio.engine import calibrate
            from selfplay.studio.jobs import PROFILES

            game = DesignedGame(data["source"])
            validate_game(game, game.cap)
            result = validation_report(game, PROFILES["preview"].simulations)
            result["engine"] = calibrate(game, game.cap, PROFILES["preview"].simulations)
        elif "rule_replay" in data:
            from selfplay.studio.rule_replay import replay

            result = replay(**data["rule_replay"])
        elif "variation" in data:
            from selfplay.studio.variations import variation

            result = variation(**data["variation"])
        elif data.get("builtin"):
            result = _builtin(data["builtin"], data["moves"], scan=data["scan"])
        else:
            game = DesignedGame(data["source"])
            result = _play(game, data["moves"], game.cap, scan=data.get("scan", False))
    except Exception as exc:
        # A syntax error or illegal move is part of the design feedback.
        problem = str(exc).strip().splitlines()
        reason = problem[0][:320] if problem else "Check the rules and try again."
        result = {"error": "Could not play these rules. " + reason}
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False).encode("ascii"))


if __name__ == "__main__":
    main()

"""Serializable replay samples from the learner or one continuous actor."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from selfplay.studio.rules import DesignedGame, legacy_labels


def valid_stone_moves(moves, size):
    return (
        isinstance(moves, list)
        and len(moves) <= size
        and all(
            isinstance(pair, list)
            and len(pair) == 2
            and type(pair[0]) is int
            and 0 <= pair[0] < size
            and (pair[1] is None or (type(pair[1]) is int and 0 <= pair[1] < size))
            for pair in moves
        )
    )


def matches_frame(game, state, saved):
    """Preserve exact historical checks, allowing only absent new display fields."""
    current = frame(game, state)
    for key in ("black_player", "stone_moves", "action_labels"):
        if key not in saved:
            current.pop(key, None)
    if (
        isinstance(game, DesignedGame)
        and "actionLayout" not in game.spec
        and "action_layout" not in saved
    ):
        current.pop("action_layout", None)
    return json.dumps(current, sort_keys=True) == json.dumps(saved, sort_keys=True)


def present_replay(tape, run):
    """Read old public logs without re-executing designs or changing saved results."""
    frames = tape.get("frames")
    if not frames or not run or run.get("game") != "designed":
        return tape
    if "black_player" in frames[0] or "action_labels" in frames[0]:
        return tape
    info = run.get("validation") or {}
    rows, cols = info.get("rows"), info.get("columns")
    if not all(type(n) is int and 1 <= n <= 19 for n in (rows, cols)):
        return tape
    size = rows * cols
    labels = legacy_labels(run.get("notes"), size, info.get("action_ids"))
    if not labels:
        return tape
    # Require the declared mapping to agree with every recorded placement
    # and every change of ownership before applying it anywhere in the game.
    black = 0
    before = None
    result = []
    for item in frames:
        board = item.get("board")
        if not board or len(board) != rows or any(len(row) != cols for row in board):
            return tape
        cells = [n for row in board for n in row]
        if before is not None:
            action = item.get("action_id")
            if type(action) is not int or not 0 <= action <= size:
                return tape
            if action == size:
                if labels[size] == "Swap colors":
                    if cells != [-n if abs(n) == 1 else n for n in before]:
                        return tape
                    black = 1 - black
                elif cells != before:
                    return tape
            elif before[action] or cells[action] != (1 if item.get("player") == 0 else -1):
                return tape
        visible = dict(item, action_layout="cells", action_labels={str(size): labels[size]})
        if labels[size] == "Swap colors":
            visible["black_player"] = black
        result.append(visible)
        before = cells
    return dict(tape, frames=result)


def frame(game, state):
    if isinstance(game, DesignedGame):
        result = {
            "board": [state.board[i : i + game.cols] for i in range(0, len(state.board), game.cols)]
        }
        if game.cell_actions:
            result["action_layout"] = "cells"
        elif game.column_actions:
            result["action_layout"] = "columns"
        if game.action_labels:
            # Bound repeated frame metadata even for very large action spaces.
            result["action_labels"] = {
                str(i): game.action_labels[i]
                for i in [a for a in state.legal if a in game.action_labels][:64]
            }
        rings = (
            game.spec.get("boardLayout") == "rings" and 1 <= game.rows <= 5 and 4 <= game.cols <= 16
        )
        if rings:
            result["board_layout"] = "rings"
        # Parse optional display hints once, only while recording the replay.
        rotating = rings and '"rotation"' in state.raw
        won = state.outcome in (0, 1) and '"winningCells"' in state.raw
        selected = '"selectedCell"' in state.raw
        stones = (game.cell_actions or game.column_actions) and '"blackPlayer"' in state.raw
        moving = not rings and '"stoneMoves"' in state.raw
        if not (
            rotating
            or won
            or stones
            or moving
            or game.stack_levels
            or game.piece_shapes
            or selected
        ):
            return result
        data = game.serialize_state(state)
        if stones and type(black := data.get("blackPlayer")) is int and black in (0, 1):
            result["black_player"] = black
        if moving and valid_stone_moves(data.get("stoneMoves"), len(state.board)):
            result["stone_moves"] = data["stoneMoves"]
        cell = data.get("selectedCell")
        if type(cell) is int and 0 <= cell < len(state.board) and state.board[cell] != 3:
            result["selected_cell"] = cell
        if game.piece_shapes:
            result["piece_shapes"] = game.piece_shapes
            result["piece_types"] = data["pieceTypes"]
        if game.stack_levels:
            # Only the explicitly public, validated layer data belongs in a replay.
            result["stacks"] = data["stacks"]
            result["stack_levels"] = game.stack_levels
        if rotating and isinstance(data.get("rotation"), dict):
            ring = data["rotation"].get("ring")
            steps = data["rotation"].get("steps")
            if (
                type(ring) is int
                and 0 <= ring < game.rows
                and type(steps) is int
                and 0 < abs(steps) < game.cols
            ):
                result["rotation"] = {"ring": ring, "steps": steps}
        if won:
            cells = data.get("winningCells")
            if (
                isinstance(cells, list)
                and 0 < len(cells) <= len(state.board)
                and all(
                    type(i) is int and 0 <= i < len(state.board) and state.board[i] != 3
                    for i in cells
                )
                and len(set(cells)) == len(cells)
            ):
                result["winning"] = cells
        return result
    data = game.serialize_state(state)
    board = data.get("board")
    if game.name in {"canopy", "gobblet"}:
        return {"board": board, "stacks": data["stacks"], "winning": data["winning_cells"]}
    if game.name == "checkers":
        from selfplay.games.checkers.game import SQUARE_TO_COORD

        cells = [[0] * 8 for _ in range(8)]
        kings = []
        for (row, col), piece in zip(SQUARE_TO_COORD, board, strict=True):
            cells[row][col] = (piece > 0) - (piece < 0)
            if abs(piece) == 2:
                kings.append(row * 8 + col)
        return {"board": cells, "kings": kings}
    if game.name == "chess":
        return {"fen": data["board_fen"], "text": game.render(state)}
    if game.name == "twin_flames":
        cells = [0] * sum(game.row_lengths)
        for key, code in (("black_stones", 1), ("white_stones", -1), ("blockers", 2)):
            for position in data[key]:
                cells[position] = code
        board = []
        for width in game.row_lengths:
            board.append(cells[:width])
            cells = cells[width:]
        return {"board": board, "hex": True}
    elif game.name not in {"connect4", "tictactoe", "go9x9", "othello"}:
        return {"text": game.render(state)}
    return {"board": board, "winning": data.get("winning_cells", [])}


def record_frame(frames, game, move, result, cap):
    if not frames:
        frames.append(frame(game, move.state))
    state = game.next_state_unchecked(move.state, result.action)
    terminal = game.is_terminal(state)
    counts = result.visit_counts
    best = sorted(result.legal_actions, key=counts.__getitem__, reverse=True)[:5]
    entry = {
        **frame(game, state),
        "action": game.action_to_string(move.state, result.action),
        "player": game.current_player(move.state),
        "value": result.root_value,
        "turn": game.bushnell_turn_index(move.state, len(frames) - 1) + 1,
        "action_id": int(result.action),
        "visits": int(counts[result.action]),
        "total_visits": int(counts.sum()),
        "candidates": [
            {"id": int(i), "visits": int(counts[i]), "value": float(result.action_values[i])}
            for i in best
            if counts[i]
        ],
    }
    done = terminal or len(frames) >= cap
    if done:
        entry["outcome"] = game.terminal_value(state, 0) if terminal else None
    frames.append(entry)
    return done


@dataclass
class ActorReplay:
    path: Path
    samples: list[dict]
    chunk: int
    cap: int
    tier: str
    frames: list[dict] = field(default_factory=list)
    current: int | None = None
    recording: bool = False
    last_frame: float = 0.0
    last_game: float = 0.0
    source: dict = field(default_factory=dict)

    def begin_game(self, iteration, version, seed):
        # A newer publication can arrive before this slot plays its first move.
        self.source = dict(source_iteration=iteration, policy_version=version, game_seed=seed)

    def __call__(self, number, move, result):
        now = time.monotonic()
        if self.current != number:
            self.current = number
            # Keep live viewing close to the 720 ms/move playback rate.
            # Sample only one slot and bound the rate even on very fast games.
            interval = max(10.0, min(30.0, (len(self.frames) - 1) * 0.72))
            self.recording = not self.last_game or now - self.last_game >= interval
            if self.recording:
                self.last_game = now
                self.frames.clear()
                self.samples.append(
                    # Only the learner assigns a global game ID, after acceptance.
                    # The immutable recording ID is its 1-based position in this list.
                    dict(
                        stage="Training",
                        sample=len(self.samples) + 1,
                        game=None,
                        tier=self.tier,
                        chunk=self.chunk,
                        game_index=number,
                        **self.source,
                    )
                )
        if not self.recording:
            return
        done = record_frame(self.frames, move.tree.game, move, result, self.cap)
        if done or now - self.last_frame >= 0.3 or len(self.frames) == 2:
            index = len(self.samples)
            sample = self.samples[-1]
            sample["done"] = done
            # Rendering an untrained position needs no learner or device imports.
            from selfplay.studio.jobs import save

            save(self.path / f"replay-{index}.json", dict(sample, frames=self.frames))
            self.last_frame = now
            if done or len(self.frames) == 2:
                live = dict(sample=index, sample_game=sample["game"], samples=self.samples)
                if "board" in self.frames[-1]:
                    live["thumbnail"] = self.frames[-1]["board"]
                    if "board_layout" in self.frames[-1]:
                        live["board_layout"] = self.frames[-1]["board_layout"]
                save(self.path / "live.json", live)

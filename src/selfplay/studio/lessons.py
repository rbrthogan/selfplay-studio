"""Short, authored examples. Serve only public positions that match the actual rules.

These snapshots are checked against every legal reply in test_studio_lessons.
This keeps loading a report free of game execution, even for an embedded design.
"""

from __future__ import annotations

# The same code may come from a Markdown fence or the manual code editor.
# Those encodings can differ by one final newline. Never infer a lesson from
# the title, dimensions or ring layout of someone else's design.
_DESIGNS = {
    "cf94ca24cfc6c6cc58f35afa6f57c40d36597bbb53cef8c766db85e62d260acb": "orrery",
    "2650022bc7181006142c9da744c06bd0a1f4dcf02a68832919932092f1c13f75": "orrery",
    "ca2275a1039dcd3f53461f77a543d2566fe82131e0821ae5364560809c319fdc": "orrery-ii",
    "eaf6cd7c8a58cc732ae620627f8bd0c25d70e1f518548a7e18675177c63903e9": "orrery-ii",
    "1de06601c5ea880c2397abe035792e8f27383c17dabdb7992a9ae2b14a6771ea": "lanterns",
    "8e4380b4fcf5d6a56b468d0d7b8fa70ffcb34b923de2e3a224aab92a9d0df896": "lanterns",
}

_CARDS = {
    "connect4": {
        "name": "Four in a Row",
        "player": 0,
        "rule": (
            "Take turns dropping a stone into a column. Make a line of four in any direction, "
            "including diagonals."
        ),
        "question": "Which drop makes four?",
        "note": "A full board without a line is a draw.",
        "setup": [2, 1, 3, 0, 4, 6],
        "frame": {
            "board": [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [-1, -1, 1, 1, 1, 0, -1],
            ]
        },
        "choices": [
            {
                "action": 1,
                "label": "B",
                "headline": "One row too high.",
                "feedback": "B1 is taken. Your stone lands at B2, above the line.",
                "frame": {
                    "board": [
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0],
                        [-1, -1, 1, 1, 1, 0, -1],
                    ]
                },
            },
            {
                "action": 5,
                "label": "F",
                "headline": "Four across.",
                "feedback": "F lands at F1, completing the line from C1 to F1.",
                "frame": {
                    "board": [
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0],
                        [-1, -1, 1, 1, 1, 1, -1],
                    ],
                    "winning": [37, 38, 39, 40],
                    "outcome": 1,
                },
            },
        ],
    },
    "orrery": {
        "name": "Orrery",
        "player": 0,
        "rule": (
            "Place a stone in any empty socket. That whole ring turns one hour clockwise, "
            "carrying both players' stones. Line up three at the same hour after the turn to "
            "win."
        ),
        "question": "Which move finishes the spoke at 12?",
        "note": (
            "You can win on your opponent's turn. If both players line up, the player who "
            "just moved wins. A full board with no winner is a draw."
        ),
        "setup": [11, 25, 23, 30],
        "frame": {
            "board": [
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0],
            ],
            "board_layout": "rings",
            "action_layout": "cells",
        },
        "choices": [
            {
                "action": 24,
                "label": "Inner 12",
                "headline": "One hour too far.",
                "feedback": (
                    "The stones line up for an instant. The ring carries yours to 1 before "
                    "the score is checked."
                ),
                "frame": {
                    "board": [
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0],
                    ],
                    "board_layout": "rings",
                    "rotation": {"ring": 2, "steps": 1},
                    "action_layout": "cells",
                    "action_id": 24,
                },
            },
            {
                "action": 35,
                "label": "Inner 11",
                "headline": "Three at twelve.",
                "feedback": (
                    "The ring carries your stone from 11 to 12. All three stones line up when "
                    "it stops."
                ),
                "frame": {
                    "board": [
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0],
                    ],
                    "board_layout": "rings",
                    "rotation": {"ring": 2, "steps": 1},
                    "winning": [0, 12, 24],
                    "outcome": 1,
                    "action_layout": "cells",
                    "action_id": 35,
                },
            },
        ],
    },
    "orrery-ii": {
        "name": "Orrery II",
        "player": 0,
        "rule": (
            "Place a stone in any empty socket. Its ring turns one hour clockwise. "
            "Win with two complete spokes at once, each with all three stones of your colour."
        ),
        "question": "You hold 12. Which move gives you both 12 and 1?",
        "note": (
            "You can win on your opponent's turn. If both players have at least two spokes, "
            "the mover wins. A full board with no winner is a draw."
        ),
        "setup": [8, 2, 11, 8, 20, 12, 23, 19, 34, 29],
        "frame": {
            "board": [
                [1, 1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0],
                [1, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            ],
            "board_layout": "rings",
            "action_layout": "cells",
        },
        "choices": [
            {
                "action": 25,
                "label": "Inner 1",
                "headline": "You lose 12.",
                "feedback": (
                    "For an instant you have both. The turn moves your inner stones to 1 and 2, "
                    "leaving only the spoke at 1."
                ),
                "frame": {
                    "board": [
                        [1, 1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0],
                        [1, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0],
                        [0, 1, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0],
                    ],
                    "board_layout": "rings",
                    "rotation": {"ring": 2, "steps": 1},
                    "action_layout": "cells",
                    "action_id": 25,
                },
            },
            {
                "action": 35,
                "label": "Inner 11",
                "headline": "Two spokes at once.",
                "feedback": (
                    "Your stone at 12 slides to 1. The new stone takes its place at 12, "
                    "completing both spokes."
                ),
                "frame": {
                    "board": [
                        [1, 1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0],
                        [1, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0],
                        [1, 1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0],
                    ],
                    "board_layout": "rings",
                    "rotation": {"ring": 2, "steps": 1},
                    "winning": [0, 12, 24, 1, 13, 25],
                    "outcome": 1,
                    "action_layout": "cells",
                    "action_id": 35,
                },
            },
        ],
    },
    "lanterns": {
        "name": "Lanterns",
        "player": 1,
        "rule": (
            "Take turns filling empty squares around the blocked centre. Finish a 2-by-2 square "
            "with your stones on one diagonal and your opponent's on the other."
        ),
        "question": "Which square completes the pattern?",
        "note": "The player who finishes the pattern wins. A full board without one is a draw.",
        "setup": [5, 10, 11],
        "frame": {
            "board": [
                [0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0],
                [-1, 1, 2, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            "action_layout": "cells",
        },
        "choices": [
            {
                "action": 6,
                "label": "B4",
                "headline": "Both diagonals, one square.",
                "feedback": (
                    "A3 and B4 face each other across the square. Player 1 holds the other "
                    "corners. Player 2 placed last and wins."
                ),
                "frame": {
                    "board": [
                        [0, 0, 0, 0, 0],
                        [1, -1, 0, 0, 0],
                        [-1, 1, 2, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                    "winning": [6, 5, 11, 10],
                    "outcome": -1,
                    "action_layout": "cells",
                    "action_id": 6,
                },
            },
            {
                "action": 7,
                "label": "C4",
                "headline": "Too far apart.",
                "feedback": "C4 is two columns from A3. Those stones can't share a 2-by-2 square.",
                "frame": {
                    "board": [
                        [0, 0, 0, 0, 0],
                        [1, 0, -1, 0, 0],
                        [-1, 1, 2, 0, 0],
                        [0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0],
                    ],
                    "action_layout": "cells",
                    "action_id": 7,
                },
            },
        ],
    },
    "tictactoe": {
        "name": "Tic Tac Toe",
        "player": 0,
        "rule": (
            "Take turns placing a stone on an empty square. Three in a row wins, including "
            "diagonals."
        ),
        "question": "Which move wins this turn?",
        "note": "If all nine squares fill up without a line, the game is a draw.",
        "setup": [0, 2, 8, 6],
        "frame": {"board": [[1, 0, -1], [0, 0, 0], [-1, 0, 1]]},
        "choices": [
            {
                "action": 1,
                "label": "B1",
                "headline": "The centre is still open.",
                "feedback": (
                    "B1 leaves the centre open. Player 2 can play B2 next to connect C1 and A3."
                ),
                "frame": {"board": [[1, 1, -1], [0, 0, 0], [-1, 0, 1]]},
            },
            {
                "action": 4,
                "label": "B2",
                "headline": "Three on the diagonal.",
                "feedback": "B2 joins A1 and C3. Player 1 takes the diagonal.",
                "frame": {
                    "board": [[1, 0, -1], [0, 1, 0], [-1, 0, 1]],
                    "winning": [0, 4, 8],
                    "outcome": 1,
                },
            },
        ],
    },
}


def example_design(run: dict) -> str | None:
    """Recognize a shipped design only from its exact validated rules."""
    digest = run.get("rules_sha256")
    if run.get("game") == "designed" and isinstance(digest, str):
        return _DESIGNS.get(digest)
    return None


def lesson_for(run: dict) -> dict | None:
    game = run.get("game")
    if game not in ("tictactoe", "connect4"):
        game = example_design(run)
    return _CARDS.get(game)

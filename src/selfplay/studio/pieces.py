"""Public piece geometry, movement definitions and adapter input planes."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Symbol = Literal[
    "pawn",
    "knight",
    "bishop",
    "rook",
    "queen",
    "king",
    "circle",
    "triangle",
    "square",
    "diamond",
    "star",
    "cross",
]
Coordinate = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
Point = Annotated[list[Coordinate], Field(min_length=2, max_length=2)]
Offset = Annotated[list[Annotated[int, Field(ge=-18, le=18)]], Field(min_length=2, max_length=2)]


class PublicPiece(BaseModel):
    """The replay surface only needs the public appearance of a piece."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=32, pattern=r"^[\p{L}\p{N} .'-]+$")
    shape: Symbol | Annotated[list[Point], Field(min_length=3, max_length=24)]
    mark: str = Field(default="", max_length=2, pattern=r"^[\p{L}\p{N}]*$")

    @model_validator(mode="after")
    def visible(self):
        points = self.shape
        if isinstance(points, list):
            twice_area = sum(
                x * y2 - y * x2
                for (x, y), (x2, y2) in zip(points, points[1:] + points[:1], strict=True)
            )
            if abs(twice_area) < 0.01:
                raise ValueError("A piece outline must enclose a visible area.")
        return self


class Movement(BaseModel):
    """Offsets are [column, row]. A range above one repeats until blocked."""

    model_config = ConfigDict(extra="forbid", strict=True)
    offsets: list[Offset] = Field(min_length=1, max_length=32)
    range: int = Field(default=1, ge=1, le=18)
    mode: Literal["both", "move", "capture"] = "both"
    relative: bool = False

    @model_validator(mode="after")
    def nonzero(self):
        if [0, 0] in self.offsets:
            raise ValueError("A movement offset cannot stay on the same square.")
        return self


class Piece(PublicPiece):
    """A public piece type. Special powers can also be implemented by the game."""

    moves: list[Movement] = Field(default_factory=list, max_length=8)


class PieceTrial(BaseModel):
    """Probe a movement definition on a row-major board without creating a game."""

    model_config = ConfigDict(extra="forbid", strict=True)
    piece: Piece
    board: list[list[Annotated[int, Field(ge=-1, le=3)]]] = Field(min_length=1, max_length=19)
    source: int = Field(ge=0, le=360)

    @model_validator(mode="after")
    def position(self):
        cols = len(self.board[0])
        if not 1 <= cols <= 19 or any(len(row) != cols for row in self.board):
            raise ValueError("Use a rectangular board up to 19 by 19.")
        row, col = divmod(self.source, cols)
        if row >= len(self.board) or self.board[row][col] not in (-1, 1):
            raise ValueError("Choose a source square containing a player piece.")
        return self


def piece_shapes(items, *, public=False):
    if not isinstance(items, list) or len(items) > 20:
        raise ValueError("Provide up to 20 piece definitions in spec.pieces.")
    model = PublicPiece if public else Piece
    shapes = []
    for item in items:
        try:
            piece = model.model_validate(item)
        except ValueError as exc:
            error = exc.errors(include_url=False, include_input=False)[0]
            key = ".".join(map(str, error["loc"]))
            field = f" {key}" if key else ""
            raise ValueError(f"Invalid piece {len(shapes) + 1}{field}. {error['msg']}") from exc
        shapes.append(piece.model_dump(exclude={"moves"}, exclude_defaults=True))
    if len({item["name"].casefold() for item in shapes}) != len(shapes):
        raise ValueError("Give each piece type a distinct name.")
    return shapes


def type_planes(shapes, types, board, player):
    if not isinstance(types, list) or len(types) != len(board):
        raise ValueError("Supply one pieceTypes ID per board cell.")
    planes = [[0] * len(board) for _ in shapes]
    for cell, kind in enumerate(types):
        occupied = board[cell] in (-1, 1)
        if type(kind) is not int or not 0 <= kind <= len(shapes) or bool(kind) != occupied:
            raise ValueError(
                f"pieceTypes mismatch at cell {cell}. Use 1..{len(shapes)} on pieces, 0 elsewhere."
            )
        if kind:
            planes[kind - 1][cell] = board[cell] if player == 0 else -board[cell]
    return tuple(map(tuple, planes))


def stack_planes(levels, stacks, board, player):
    """One relative owner per rank. Strict nesting makes the encoding lossless."""
    if not isinstance(stacks, list) or len(stacks) != len(board):
        raise ValueError("Supply one public stack per board cell, including empty cells.")
    planes = [[0] * len(board) for _ in range(levels)]
    for cell, stack in enumerate(stacks):
        if not isinstance(stack, list) or len(stack) > levels:
            raise ValueError(f"Cell {cell} needs an array of at most {levels} pieces.")
        previous = 0
        owner = 0
        for piece in stack:
            if type(piece) is not int or not previous < abs(piece) <= levels:
                raise ValueError(
                    f"Stack {cell} needs signed ranks of increasing size from 1 to "
                    f"{levels}, bottom first."
                )
            previous = abs(piece)
            owner = 1 if piece > 0 else -1
            planes[previous - 1][cell] = owner if player == 0 else -owner
        visible = board[cell] if board[cell] in (-1, 1) else 0
        if owner != visible:
            raise ValueError(f"Stack {cell} does not match the visible board owner.")
    return tuple(map(tuple, planes))

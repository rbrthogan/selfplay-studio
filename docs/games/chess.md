# Chess

## Overview

*Chess* is the standard Western chess ruleset on an 8x8 board.

The implementation is intended as a reference game for the library: a widely understood, high-branching, tactically sharp baseline that can be compared against the custom abstract games in training runs, probes, and Bushnell-style plots.

## Components

- **Board:** A standard 8x8 chessboard with files A-H and ranks 1-8.
- **Pieces:** The usual chess armies for White and Black:
  - 1 king
  - 1 queen
  - 2 rooks
  - 2 bishops
  - 2 knights
  - 8 pawns

## Setup

The game begins from the standard chess initial position:

- White pieces on ranks 1 and 2.
- Black pieces on ranks 7 and 8.
- White moves first.

The initial FEN is:

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

## Rules

The engine follows standard legal chess move generation.

Legal movement includes:

- Normal piece movement for kings, queens, rooks, bishops, knights, and pawns.
- Check restrictions: a player may not make a move that leaves their own king in check.
- Castling, including the requirements that the path is clear, the king is not currently in check, and the king does not pass through or land on an attacked square.
- En passant captures.
- Pawn promotion to queen, rook, bishop, or knight.

## Draws

The self-play API does not include a separate draw-claim action, so claimable standard draw conditions are resolved automatically when they become available.

Drawn terminal states include:

- Stalemate.
- Insufficient material.
- Fifty-move rule availability.
- Threefold repetition availability.
- Seventy-five-move and fivefold-repetition automatic draws.

## Win Condition

A player wins by checkmating the opponent's king.

If the side to move is checkmated:

- White checkmating Black scores `1-0`.
- Black checkmating White scores `0-1`.

Drawn positions score `1/2-1/2`.

## Engine Notes

- The rules engine delegates legal move generation to the `chess` Python package.
- Actions use the common AlphaZero-style `64 x 73` chess action space:
  - 56 queen-like ray moves.
  - 8 knight moves.
  - 9 underpromotion moves.
- Queen promotions are encoded as normal one-step queen-like pawn moves.
- Underpromotions are encoded in dedicated planes for knight, bishop, and rook promotion.
- Positions are serialized with FEN, piece lists, castling rights, en passant square, halfmove clock, repetition counts, and last move.
- Observations are canonicalized from the side-to-move perspective so Black-to-move positions are vertically reflected into the same pawn-forward frame used by White.
- The default local smoke-test cap is 300 plies.

## Dashboard Design

The dashboard renderer uses a classic tournament-board treatment:

- Warm light and dark wood squares.
- Ivory and charcoal pieces with high-contrast glyphs.
- Last-move source and destination highlighting.
- Legal move vectors for live interactive play.
- Side panels for material, position status, castling rights, en passant, and draw reason.

The design intentionally keeps chess visually familiar so it can function as a baseline against the more unusual custom games.

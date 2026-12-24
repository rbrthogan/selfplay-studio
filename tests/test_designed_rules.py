"""Validation and observation parity for the embedded JavaScript rules adapter."""

import numpy as np
import pytest

from selfplay.studio.rules import DesignedGame

RULES = """
const spec = {rows: 2, cols: 3, actions: 7, maxMoves: 5, opening: 1, features: 1};
function initial() {
  return {board: [1, 0, -1, 2, 3, 0], legal: [6, 2, 4], player: 0, turn: 0,
          outcome: null, extra: [[1, -0.5, 0.125, -1, 0, 0.9]]};
}
function step(s, a) {
  s.turn++;
  s.player = 1 - s.player;
  return s;
}
"""


def test_designed_game_encodes_both_players_and_special_cells():
    game = DesignedGame(RULES)
    state = game.initial_state()
    for own in (1, -1):
        assert game.legal_actions(state) == (6, 2, 4)
        board = np.asarray(state.board, dtype=np.int8).reshape(2, 3)
        expected = np.stack(
            [
                *(board == code for code in (own, -own, 2, 3)),
                np.full((2, 3), own),
                np.full((2, 3), state.turn / game.cap),
                np.asarray(state.extra[0]).reshape(2, 3),
            ]
        ).astype(np.float32)
        observed = game.encode_state(state)
        assert observed.flags.c_contiguous and observed.dtype == np.float32
        assert observed.tobytes() == expected.tobytes()
        observed.fill(0)
        assert game.encode_state(state).tobytes() == expected.tobytes()
        state = game.next_state(state, 6)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("board", [[1], 0, 1, 1, 1, 1]),
        ("board", [True, 1, 1, 1, 1, 1]),
        ("board", [1.0, 1, 1, 1, 1, 1]),
        ("board", [1, 1, 1, 1, 1, -2]),
        ("board", [4, 1, 1, 1, 1, 1]),
        ("board", [1, 1]),
        ("legal", [False]),
        ("legal", [1.0]),
        ("legal", [1, 1]),
        ("legal", [7]),
        ("legal", [-1]),
        ("legal", [{"x": 1}]),
        ("legal", []),
        ("extra", []),
        ("extra", [[1, 1, 1, 1, 1, True]]),
        ("extra", [[1, 1, 1, 1, 1, 1.01]]),
    ],
)
def test_designed_game_rejects_malformed_cells_actions_or_features(field, bad):
    game = DesignedGame(RULES)
    payload = game.serialize_state(game.initial_state())
    payload[field] = bad
    with pytest.raises(ValueError):
        game.deserialize_state(payload)


def test_adapters_match_with_and_without_compiled_validation_and_planes(monkeypatch):
    from selfplay.studio import rules

    rng = np.random.default_rng(42)
    native = rules.grid_planes
    for rows, cols, features, actions in [(1, 2, 0, 3), (2, 3, 2, 7), (19, 19, 3, 4096)]:
        script = f"""
        const spec = {{rows:{rows}, cols:{cols}, features:{features}, actions:{actions},
                       maxMoves:512, opening:1}};
        function initial() {{}}
        function step(s,a) {{}}
        """
        game = DesignedGame(script)
        fallback = DesignedGame(script)
        fallback._decode = None
        cells = rows * cols
        for player in (0, 1):
            payload = dict(
                board=rng.integers(-1, 4, size=cells).tolist(),
                player=player,
                turn=317,
                legal=[actions - 1, 0],
                outcome=None,
                extra=rng.uniform(-1, 1, size=(features, cells)).tolist(),
                detail=["private rules 顔", {"ok": True}],
            )
            state = game.deserialize_state(payload)
            other = fallback.deserialize_state(payload)
            assert state == other
            assert game.serialize_state(state) == payload
            monkeypatch.setattr(rules, "grid_planes", None)
            expected = fallback.encode_state(other)
            monkeypatch.setattr(rules, "grid_planes", native)
            actual = game.encode_state(state)
            assert actual.tobytes() == expected.tobytes()
            assert game._search_input_bytes(state) == expected.tobytes()
            actual.fill(0)
            assert game.encode_state(state).tobytes() == expected.tobytes()


def test_position_decoder_keeps_the_json_size_limit_and_diagnostics():
    game = DesignedGame(RULES)
    payload = game.serialize_state(game.initial_state())
    with pytest.raises(ValueError, match="64 KiB"):
        game.deserialize_state(dict(payload, notes="x" * (64 * 1024)))
    with pytest.raises(ValueError, match="Invalid board"):
        game.deserialize_state(dict(payload, board=[True] * 6))
    with pytest.raises(ValueError, match="Duplicate actions"):
        game.deserialize_state(dict(payload, legal=[0, 0]))
    with pytest.raises(ValueError, match="mismatch"):
        game.deserialize_state(dict(payload, outcome=1))
    with pytest.raises(ValueError, match="integer"):
        game.deserialize_state(dict(payload, turn=1.0))


def test_native_plane_packer_checks_its_own_inputs():
    from selfplay.studio.rules import grid_planes

    if grid_planes is None:
        pytest.skip("Optional native extension is absent.")
    for args in (
        ((1,) * 362, 0, 0, ()),
        ((1,), 2, 0, ()),
        ((1,), 1, np.nan, ()),
        ((False,), 0, 0, ()),
        ((4,), 0, 0, ()),
        ((1,), 0, 0, ((1,),) * 21),
        ((1,), 0, 0, ((1, 0),)),
        ((1,), 0, 0, ((True,),)),
        ((1,), 0, 0, ((np.nan,),)),
        ((1,), 0, 0, ((2,),)),
    ):
        with pytest.raises(ValueError):
            grid_planes(*args)


def test_winning_pattern_is_optional_and_only_decoded_for_replay_wins(monkeypatch):
    from selfplay.studio.replay import frame

    game = DesignedGame(RULES)
    initial = game.serialize_state(game.initial_state())
    payload = dict(initial, winningCells=[0, 2, 5])
    serialize = game.serialize_state
    calls = []

    def tracked(state):
        calls.append(state.outcome)
        return serialize(state)

    monkeypatch.setattr(game, "serialize_state", tracked)
    for state in (
        game.deserialize_state(payload),
        game.deserialize_state(dict(payload, outcome=2, legal=[])),
        game.deserialize_state(dict(initial, outcome=0, legal=[])),
    ):
        assert "winning" not in frame(game, state)
    assert not calls

    for winner in (0, 1):
        won = game.deserialize_state(dict(payload, outcome=winner, legal=[]))
        game.encode_state(won)
        assert game.terminal_value(won, winner) == 1
        assert len(calls) == winner
        assert frame(game, won)["winning"] == [0, 2, 5]
    assert calls == [0, 1]


def test_invalid_winning_cells_never_change_a_valid_game_or_its_observations():
    from selfplay.studio.replay import frame

    game = DesignedGame(RULES)
    payload = dict(game.serialize_state(game.initial_state()), outcome=0, legal=[])
    plain = game.deserialize_state(payload)
    for invalid in (None, [], "0", 0, {}, [False], [0.0], [1, 1], [-1], [6], [0, 4], [[2]]):
        state = game.deserialize_state(dict(payload, winningCells=invalid))
        assert frame(game, state) == frame(game, plain)
        assert game.encode_state(state).tobytes() == game.encode_state(plain).tobytes()
        assert game.terminal_value(state, 0) == 1


def test_lanterns_win_pattern_for_current_and_legacy_bundles(tmp_path):
    from pathlib import Path

    from selfplay.studio.design import FENCED
    from selfplay.studio.evaluations import _positions

    root = Path(__file__).parents[1]
    example = (root / "examples/lanterns-offline.md").read_bytes()
    assert example == (root / "src/selfplay/studio/examples/lanterns-offline.md").read_bytes()
    source = FENCED.findall(example.decode())[0]
    previous = source.replace(
        "===-color) {\n      s.outcome=s.player;\n"
        "      s.winningCells=[a, a+dc, a+dr*5, 5*r+c];\n    }",
        "===-color)\n      s.outcome=s.player;",
    )
    assert previous != source
    log = tmp_path / "games.jsonl"
    rules = tmp_path / "rules.js"
    row = dict(game="designed", turns=[{"action": a} for a in (0, 1, 24, 5, 6)])
    for script in (source, previous, previous.removesuffix('spec.actionLayout = "cells";\n')):
        rules.write_bytes(script.encode())
        frames = _positions(row, log)
        assert all("winning" not in frame for frame in frames[:-1])
        assert all(frame["action_layout"] == "cells" for frame in frames)
        assert sorted(frames[-1]["winning"]) == [0, 1, 5, 6]
        rules.write_bytes(script.encode() + b" ")
        with pytest.raises(ValueError, match="predates"):
            _positions(row, log)


@pytest.mark.parametrize("large_initial", [True, False])
@pytest.mark.parametrize(("letter", "limit"), [("雪", 256), ("a", 1024)])
def test_transition_cache_rebalances_for_custom_metadata(large_initial, letter, limit):
    full = f"'{letter}'.repeat(15500)"
    if large_initial:
        rules = RULES.replace("board: [", f"log: {full}, board: [").replace(
            "s.turn++;", "delete s.log; s.turn++;"
        )
    else:
        rules = RULES.replace("s.turn++;", f"s.log = {full}; s.turn++;")
    game = DesignedGame(rules)
    first = game.initial_state()
    assert game.transition.cache_info().maxsize > 2048
    child = game.next_state(first, 6)
    # Large private state in either the key or the result limits every entry.
    assert limit // 2 < game.transition.cache_info().maxsize <= limit
    assert game.next_state(first, 6) == child
    assert game.next_state(first, 6) == child
    assert game.transition.cache_info().hits == 1
    assert game.next_state(child, 6).player == 0


def test_native_grid_ids_strict_ranges_and_duplicate_detection():
    from selfplay.studio.rules import grid_ids

    if grid_ids is None:
        pytest.skip("Optional vector validation is absent.")
    codes = (-1, 0, 1, 2, 3)
    assert grid_ids(codes, tuple(range(4096)), 4096)
    assert grid_ids(codes, (), 2)
    assert grid_ids(codes, (0, 7, 8, 15, 16, 4095), 4096)
    assert not grid_ids(codes, (7, 8, 7), 24)
    assert not grid_ids(codes, (2,), 2)
    assert not grid_ids(codes, (1,), 4097)
    for bad in (False, 1.0, 10**80, -(10**80), 4096, -2, [], {}):
        assert not grid_ids((0, bad), (0,), 4096)
        assert not grid_ids(codes, (bad,), 4096)


def test_native_grid_validation_matches_both_fallback_decoders(monkeypatch):
    from selfplay.studio import rules

    native = DesignedGame(RULES)
    monkeypatch.setattr(rules, "grid_ids", None)
    plain = DesignedGame(RULES)
    fallback = DesignedGame(RULES)
    fallback._decode = None
    if native._decode is None:
        pytest.skip("Optional Pydantic decoder is absent.")
    payload = native.serialize_state(native.initial_state())
    for game in (plain, fallback):
        assert game.deserialize_state(payload) == native.deserialize_state(payload)
    for invalid in (False, 1.0, 10**100, -3, [], {"k": 1}, "3"):
        for bad in ({"board": [invalid, 0, 0, 0, 0, 0]}, {"legal": [invalid]}):
            messages = set()
            for game in (native, plain, fallback):
                with pytest.raises(ValueError) as error:
                    game.deserialize_state({**payload, **bad})
                messages.add(str(error.value))
            assert len(messages) == 1

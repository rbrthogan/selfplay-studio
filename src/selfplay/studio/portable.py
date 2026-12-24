"""Build a read-only report from public measurements and final replay frames."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from selfplay.bushnell.metrics import DECISIVE_THRESHOLD, aggregate_metrics
from selfplay.config.tiers import TIER_SPECS
from selfplay.games import registered_games
from selfplay.studio.cutoffs import Cutoffs
from selfplay.studio.evaluations import (
    MAX_DISTRIBUTION_ROWS,
    MAX_REPLAY_FRAMES,
    MAX_STORED_FRAMES,
    index_for,
    replay_record,
    valid_distribution,
)
from selfplay.studio.growth import growth_for
from selfplay.studio.lessons import lesson_for
from selfplay.studio.loss import SEARCH_BACKENDS, search_backend_counts
from selfplay.studio.openings import training_openings
from selfplay.studio.pieces import piece_shapes, stack_planes, type_planes
from selfplay.studio.predictions import public_check
from selfplay.studio.replay import present_replay, valid_stone_moves
from selfplay.studio.reporting import display_run, public_scale
from selfplay.studio.selection import explain_selections
from selfplay.studio.strength import baseline

# Bound the uncompressed source and the expansion into a single browser document.
_MAX_LOG = 64 * 1024**2
_TOO_BIG = "This evaluation is too large for one offline report. Export the game records instead."
_INVALID = "The saved evaluation is incomplete or inconsistent."
_METRICS = """
    Average_Decisiveness_Percentage Average_Effective_Branching_Factor Average_Value_Volatility
    Mean_Accumulated_Stakes Mean_Effective_Decision_Volume Mean_Effective_Game_Length
    Mean_Shannon_Entropy Mean_Stakes Mean_Tension P0_Draw_Percentage P0_Loss_Percentage
    P0_Truncated_Percentage
    P0_Win_Percentage average_game_length bushnell_index decisive_from_start decisive_threshold
    distinct_lines most_common_count games max_moves mcts_simulations normalized_decision_volume
    normalized_tension opening_moves standard_opening_moves opening_limit opening_median_moves
    seed training_games training_seed training_simulations
    training_steps truncated
"""
_RUN = """
    elapsed_training evaluation_games evaluation_simulations games max_minutes max_moves
    opening seed simulations steps training_games training_seed training_steps
    replay_examples replay_games min_games_per_batch mean_games_per_batch
"""


class _ReportError(ValueError):
    """A message safe to display. Never forward raw replay or parser errors."""


def _require(condition):
    if not condition:
        raise _ReportError(_INVALID)


def _number(value):
    _require(type(value) in (float, int) and math.isfinite(value))
    return value


def _numbers(row, names):
    return {k: _number(row[k]) for k in names.split() if row.get(k) is not None}


def _label(value, limit):
    _require(isinstance(value, str) and len(value) <= limit and "\x00" not in value)
    value.encode("utf-8")
    return value


def _public_optimality(raw, policy):
    """Keep only public proof counts and guarantees, never raw moves or errors."""
    if not isinstance(raw, dict) or raw.get("policy") != policy:
        return None
    status = raw.get("status")
    if status not in ("perfect", "imperfect", "inconclusive"):
        return None
    fields = ("checked", "decisions", "mistakes", "simulations")
    if not all(type(raw.get(k)) is int and raw[k] >= 0 for k in fields):
        return None
    result = dict(_numbers(raw, " ".join(fields)), policy=policy, status=status)
    guarantees = raw.get("guarantees")
    reason = raw.get("reason")
    if status == "inconclusive":
        if guarantees is not None:
            return None
        if reason not in ("time_limit", "depth_limit", "state_limit", "edge_limit"):
            reason = "unavailable"
    elif (
        reason is not None
        or not isinstance(guarantees, (list, tuple))
        or len(guarantees) != 2
        or not all(type(v) is bool for v in guarantees)
    ):
        return None
    return dict(result, guarantees=guarantees, reason=reason)


def _summary(raw, games):
    result = _numbers(raw, _METRICS)
    for key, policy in (("optimality", "greedy"), ("search_optimality", "search")):
        if proof := _public_optimality(raw.get(key), policy):
            result[key] = proof
    if check := public_check(raw.get("prediction_check")):
        result["prediction_check"] = check
    ref = raw.get("reference")
    if ref is not None:
        axes = _numbers(ref, "decision_volume tension")
        _require(len(axes) == 2 and min(axes.values()) > 0)
        for key in ("reference_game", "x_reference_game", "y_reference_game"):
            if ref.get(key) in games:
                axes[key] = ref[key]
        # The bundled scale has a public name. Never include a user-supplied run ID.
        axes.update(public_scale(ref))
        result["reference"] = axes
    if raw.get("evaluation_backend") in SEARCH_BACKENDS:
        result["evaluation_backend"] = raw["evaluation_backend"]
    if raw.get("inference"):
        result["inference"] = _numbers(raw["inference"], "calls positions reused searches unique")
        if raw.get("inference_scope") == "evaluation":
            result["inference_scope"] = "evaluation"
    return result


def _strength(report):
    """Only numeric, completed comparisons with the packaged historic opponent."""
    if (
        not isinstance(report, dict)
        or report.get("bot") != "connect4_depth5"
        or report.get("normalized_auc") is None
        or report.get("outside_horizon")
        or report.get("baseline", {}).get("source") != baseline()["source"]
    ):
        return None
    data = _numbers(report, "normalized_auc final_expected_score minutes")
    _require(len(data) == 3)
    reference = baseline()
    reference.pop("source", None)
    data.update(bot="connect4_depth5", baseline=reference)
    if report.get("final_match"):
        data["final_match"] = _numbers(
            report["final_match"], "wins draws losses games standard_error"
        )
    curve = []
    for p in report["points"]:
        entry = _numbers(p, "wall_elapsed_minutes iteration games reference_score")
        _require(0 <= entry["wall_elapsed_minutes"] <= data["minutes"] + 1e-9)
        _require(0 <= entry["reference_score"] <= 1)
        if p.get("stage_tier") in TIER_SPECS:
            entry["stage_tier"] = p["stage_tier"]
        curve.append(entry)
    _require(curve)
    data["points"] = curve
    # Retain known differences without forwarding arbitrary notes from a file.
    known = (
        "This run sampled by wall time. March sampled by training time.",
        "The training seed differs from the March settings.",
        "Some promotion checks used older snapshots than the March schedule.",
    )
    notes = report.get("comparison_notes", [])
    data["comparison_notes"] = [s for s in known if s in notes]
    if len(notes) > len(data["comparison_notes"]):
        data["comparison_notes"].append("The test settings differ from the March benchmark.")
    return data


def _training(run):
    result = _numbers(run, _RUN)
    if run.get("retest_of"):
        result["retest"] = True
        if run.get("tier") in TIER_SPECS:
            result["tier"] = run["tier"]
    for k in ("device", "search_device"):
        if re.fullmatch(r"cpu|mps|cuda(?::[0-9]{1,3})?", run.get(k) or ""):
            result[k] = run[k]
    result["timing"] = _numbers(run.get("timing", {}), "evaluation")
    result["losses"] = [_number(v) for v in run.get("losses", [])]
    if run.get("loss_steps"):
        _require(len(run["loss_steps"]) == len(result["losses"]))
        result["loss_steps"] = [_number(v) for v in run["loss_steps"]]
    if run.get("loss_curve"):
        _require(all(len(row) == 5 for row in run["loss_curve"]))
        result["loss_curve"] = [[_number(v) for v in row] for row in run["loss_curve"]]
        if run.get("loss_elapsed"):
            _require(len(run["loss_elapsed"]) == len(result["loss_curve"]))
            result["loss_elapsed"] = [_number(v) for v in run["loss_elapsed"]]
    scales = []
    for scale in run.get("scales", []):
        _require(scale["tier"] in TIER_SPECS)
        scales.append(dict(_numbers(scale, "after_step channels blocks"), tier=scale["tier"]))
    result["scales"] = scales
    if run.get("value_guard") in (1, 2, 3):
        result["value_guard"] = run["value_guard"]
        result["value_repairs"] = []
        for repair in run.get("value_repairs", []):
            _require(repair["tier"] in TIER_SPECS)
            result["value_repairs"].append(
                dict(_numbers(repair, "iteration before after guard_loss"), tier=repair["tier"])
            )
    if run.get("learner_times"):
        result["learner_times"] = []
        for row in run["learner_times"]:
            _require(row["tier"] in TIER_SPECS)
            keys = "updates iterations games examples seconds waiting training checkpoint"
            public = dict(_numbers(row, keys), tier=row["tier"])
            counts = search_backend_counts(row.get("search_backends"), public.get("games"))
            if counts:
                public["search_backends"] = counts
            result["learner_times"].append(public)
    if run.get("curriculum") and run.get("tier") in TIER_SPECS:
        result.update(curriculum=True, tier=run["tier"])
        if run.get("stop_reason") == "final_plateau_confirmed":
            result["stop_reason"] = "final_plateau_confirmed"
        result["stages"] = [
            {"tier": s["tier"], "status": s["status"]}
            for s in run.get("stages", [])
            if s.get("tier") in TIER_SPECS
            and s.get("status") in ("running", "pending", "completed")
        ]
        checks = []
        for check in run.get("checks") or []:
            if check.get("tier") not in TIER_SPECS or any(
                check.get(k) is None for k in ("short", "long", "iteration")
            ):
                continue
            row = _numbers(
                check,
                "short long iteration short_iteration long_iteration short_positions "
                "long_positions short_games long_games short_decisions long_decisions "
                "step short_step long_step elapsed short_elapsed long_elapsed "
                "consecutive_plateau_checks stage_elapsed_minutes",
            )
            _require(0 <= row["short"] <= 1 and 0 <= row["long"] <= 1)
            for name in ("short_record", "long_record"):
                if check.get(name) is not None:
                    record = check[name]
                    _require(isinstance(record, list) and len(record) == 3)
                    _require(all(type(v) is int and v >= 0 for v in record))
                    row[name] = record
            reason = check.get("reason")
            row["reason"] = (
                reason
                if reason
                in (
                    "transfer_warmup",
                    "lag_improving",
                    "lag_plateau",
                    "flat_values",
                    "plateau_confirmed",
                    "final_plateau_confirmed",
                )
                else "checked"
            )
            checks.append(dict(row, tier=check["tier"]))
        if checks:
            result["checks"] = checks
            result["position_checks"] = run.get("position_checks") is True
            if run.get("check_schedule") in ("games_and_decisions", "rolling_buffers"):
                result["check_schedule"] = run["check_schedule"]
            result["comparison_settings"] = _numbers(
                run.get("recipe") or {},
                "lag_games plateau_confirmations_required plateau_expected_score_threshold "
                "post_transfer_warmup_checks",
            )
    return result


def _frame(raw, game):
    """Keep only the visible position, last move and verified public choices."""
    result = _numbers(raw, "action_id player turn turn_stakes value visits total_visits")
    if "board" in raw:
        board = raw["board"]
        _require(isinstance(board, list) and 1 <= len(board) <= 19)  # custom layout cap
        _require(all(isinstance(row, list) and 1 <= len(row) <= 19 for row in board))
        _require(all(type(cell) is int and -1 <= cell <= 3 for row in board for cell in row))
        result["board"] = board
        if game in {"canopy", "gobblet"}:
            size = 4 if game == "gobblet" else 3
            stacks = raw.get("stacks")
            _require(len(board) == size and all(len(row) == size for row in board))
            _require(isinstance(stacks, list) and len(stacks) == size * size)
            for i, stack in enumerate(stacks):
                _require(isinstance(stack, list) and len(stack) <= size)
                previous = 0
                for piece in stack:
                    _require(
                        type(piece) is int
                        and previous < abs(piece) <= (2 if size == 3 and i == 4 else size)
                    )
                    previous = abs(piece)
                top = (1 if stack[-1] > 0 else -1) if stack else 0
                _require(board[i // size][i % size] == top)
            result["stacks"] = stacks
        elif "stacks" in raw or "piece_types" in raw or "selected_cell" in raw:
            _require(game == "designed" and all(len(row) == len(board[0]) for row in board))
            cells = [cell for row in board for cell in row]
            if "selected_cell" in raw:
                cell = raw["selected_cell"]
                _require(type(cell) is int and 0 <= cell < len(cells) and cells[cell] != 3)
                result["selected_cell"] = cell
            elif "stacks" in raw:
                levels = raw.get("stack_levels")
                _require(type(levels) is int and 1 <= levels <= 8)
                stack_planes(levels, raw["stacks"], cells, 0)
                result.update(stack_levels=levels, stacks=raw["stacks"])
            if "piece_types" in raw:
                shapes = piece_shapes(raw.get("piece_shapes"), public=True)
                type_planes(shapes, raw["piece_types"], cells, 0)
                result.update(piece_shapes=shapes, piece_types=raw["piece_types"])
        for key in ("winning", "kings"):
            if key in raw:
                cells = raw[key]
                _require(isinstance(cells, list) and len(cells) <= 361)
                _require(all(type(i) is int and 0 <= i < 361 for i in cells))
                result[key] = cells
        if raw.get("hex") is True:
            result["hex"] = True
        if raw.get("action_layout") in ("cells", "columns"):
            result["action_layout"] = raw["action_layout"]
        if game == "designed":
            if "black_player" in raw:
                black = raw["black_player"]
                _require(type(black) is int and black in (0, 1))
                result["black_player"] = black
            if "stone_moves" in raw:
                _require(valid_stone_moves(raw["stone_moves"], sum(map(len, board))))
                result["stone_moves"] = raw["stone_moves"]
            if "action_labels" in raw:
                labels = raw["action_labels"]
                _require(isinstance(labels, dict) and len(labels) <= 64)
                _require(all(re.fullmatch(r"[0-9]{1,4}", k) for k in labels))
                result["action_labels"] = {k: _label(v, 48) for k, v in labels.items()}
        if raw.get("board_layout") == "rings":
            result["board_layout"] = "rings"
            if raw.get("rotation"):
                result["rotation"] = _numbers(raw["rotation"], "ring steps")
    elif game == "chess":
        _require(re.fullmatch(r"[prnbqkPRNBQK1-8/]{15,71}", raw["fen"]))
        result["fen"] = raw["fen"]
    else:
        _require(
            game
            not in {
                "canopy",
                "gobblet",
                "designed",
                "connect4",
                "go9x9",
                "checkers",
                "othello",
                "tictactoe",
                "twin_flames",
            }
        )
        result["text"] = _label(raw["text"], 4096)
    if "action_id" in result:
        result["action"] = _label(raw["action"], 256)
        _require(len(raw.get("candidates", [])) <= 5)
        result["candidates"] = [_numbers(c, "id value visits") for c in raw.get("candidates", [])]
        if valid_distribution(raw.get("distribution"), result):
            result["distribution"] = raw["distribution"]
    if "outcome" in raw:
        result["outcome"] = None if raw["outcome"] is None else _number(raw["outcome"])
    return result


def _point(raw, game):
    result = _numbers(raw, "game volume tension moves turns effective_turns")
    _require(type(result["game"]) is int and result["game"] == game)
    _require(type(result["moves"]) is int and result["moves"] >= 0)
    _require(type(raw["available"]) is bool and type(raw["truncated"]) is bool)
    _require(raw["winner"] is None or (type(raw["winner"]) is int and raw["winner"] in (0, 1)))
    result.update(winner=raw["winner"], available=raw["available"], truncated=raw["truncated"])
    return result


def _replay(raw, point, game):
    number = point["game"]
    _require(raw["game"] == number and raw.get("done") is True)
    _require(len(raw["frames"]) == point["moves"] + 1)
    frames = [_frame(f, game) for f in raw["frames"]]
    outcome = frames[-1]["outcome"]
    _require((outcome is None) == point["truncated"])
    winner = None if not outcome else int(outcome < 0)
    _require(winner == point["winner"])
    return {"game": number, "stage": "Evaluation", "done": True, "frames": frames}


def _recorded_games(log, points, run, summary, *, frame_table=None):
    """Read each row once. A matching grand mean cannot detect swapped games."""
    game = run["game"]
    evaluations = []
    profile = Cutoffs()
    choice_budget = MAX_DISTRIBUTION_ROWS
    frame_ids = {}

    def frame_id(frame):
        # Use the entire sanitized frame. Identical boards can differ in search
        # values, sampling evidence, or outcomes, even along the same line.
        key = json.dumps(frame, separators=(",", ":"), allow_nan=False)
        if key not in frame_ids:
            if len(frame_ids) >= MAX_STORED_FRAMES:
                raise _ReportError(_TOO_BIG)
            frame_ids[key] = len(frame_table)
            frame_table.append(frame)
        return frame_ids[key]

    def add(row, volume, tension, effective):
        nonlocal choice_budget
        i = len(evaluations)
        p = points[i]
        _require(row["game"] == game and row["game_index"] == i)
        _require(row["turn_count"] == p["turns"] and row["move_count"] == p["moves"])
        _require(row["winner"] == p["winner"] and row["truncated"] == p["truncated"])
        _require(math.isclose(volume, p["volume"], abs_tol=1e-10))
        _require(math.isclose(tension, p["tension"], abs_tol=1e-10))
        _require(p.get("effective_turns", effective) == effective)
        p["effective_turns"] = effective
        tape = None
        if p["available"]:
            tape = replay_record(log, i + 1, row, choice_budget=choice_budget)
            choice_budget -= sum(len(f.get("distribution", ())) for f in tape["frames"])
            tape = _replay(tape, p, game)
            explain_selections(tape, row, summary)
            if game == "designed":
                tape = present_replay(tape, run)
            if frame_table is not None:
                tape["frames"] = [frame_id(frame) for frame in tape["frames"]]
        evaluations.append(tape)

    with log.open("rb") as file:
        totals = aggregate_metrics(
            (json.loads(row) for row in file),
            decisive_threshold=summary.get("decisive_threshold", DECISIVE_THRESHOLD),
            on_game=add,
            on_turns=profile.add,
        )
    _require(len(evaluations) == len(points))
    # Older summaries counted move limits as draws. Only split their rates
    # after checking the exact cap count and the combined rate against the log.
    # The summary is a presentation copy. Never rewrite a saved evaluation.
    capped = sum(p["truncated"] for p in points)
    if "truncated" in summary:
        _require(type(summary["truncated"]) is int and summary["truncated"] == capped)
        if capped and "P0_Truncated_Percentage" not in summary:
            draw_rate = totals["P0_Draw_Percentage"]
            cap_rate = totals["P0_Truncated_Percentage"]
            if "P0_Draw_Percentage" in summary and math.isclose(
                summary["P0_Draw_Percentage"], draw_rate + cap_rate, abs_tol=1e-10
            ):
                summary["P0_Draw_Percentage"] = draw_rate
            summary["P0_Truncated_Percentage"] = cap_rate
    for key in totals.keys() & summary.keys():
        _require(math.isclose(totals[key], summary[key], abs_tol=1e-10))
    return evaluations, profile.summary(summary)


def _curve(run):
    """Keep only public tier names and measured numbers, never checkpoint metadata."""
    curve = run.get("mastery")
    scales = run.get("scales", [])
    if (
        isinstance(curve, list)
        and 2 <= len(curve) <= 2 * len(scales) <= 2 * len(TIER_SPECS)
        and run.get("curriculum")
        and not run.get("retest")
        and not run.get("retest_of")
        and all(s.get("tier") in TIER_SPECS for s in scales)
        and all(
            isinstance(row, dict)
            and row.get("tier") in TIER_SPECS
            and row.get("games") == run["metrics"]["games"]
            for row in curve
        )
        and list(dict.fromkeys(row["tier"] for row in curve)) == [s["tier"] for s in scales]
    ):
        return [dict(_numbers(row, _METRICS), tier=row["tier"]) for row in curve]
    return []


def _snapshot(run, log, selected):
    if run.get("status") != "completed":
        raise _ReportError("Wait for evaluation to finish.")
    games = (*registered_games(), "designed")
    game = run["game"]
    _require(game in games and run["profile"] in ("preview", "extended", "curriculum"))
    result = _training(run)
    if growth := growth_for(run):
        result["growth"] = growth
    if card := lesson_for(run):
        result["lesson"] = card
    if game == "connect4" and (scores := _strength(run.get("strength"))):
        result["strength"] = scores
    summary = _summary(run["metrics"], games)
    if curve := _curve(run):
        result["mastery"] = curve
    check = run.get("opening_check")
    curve = result.get("mastery", [])
    expected = [
        row
        for i, row in enumerate(curve)
        if i + 1 == len(curve) or row["tier"] != curve[i + 1]["tier"]
    ] or [result]
    if (
        isinstance(check, dict)
        and check.get("version") == 1
        and result.get("curriculum")
        and not result.get("retest")
        and isinstance(check.get("points"), list)
        and len(check["points"]) == len(expected)
        and all(
            isinstance(row, dict)
            and row.get("tier") == original["tier"]
            and row.get("games") == summary["games"]
            and row.get("training_steps") == original.get("training_steps")
            for row, original in zip(check["points"], expected, strict=True)
        )
    ):
        result["opening_check"] = dict(
            _numbers(
                check,
                "version median_turns choices through_turn standard_first_count standard_top_count",
            ),
            points=[
                dict(_numbers(row, _METRICS + " first_count sampled"), tier=row["tier"])
                for row in check["points"]
            ],
        )
    summary.update(game=game, profile=run["profile"])
    if "tier" in result:
        summary["tier"] = result["tier"]
    for source, target in [("device", "training_device"), ("search_device", "search_device")]:
        if source in result:
            summary[target] = result[source]
    if run.get("accelerator_runtime") in ("ROCm", "CUDA", "MPS"):
        result["accelerator_runtime"] = summary["accelerator_runtime"] = run["accelerator_runtime"]
    count = summary["games"]
    _require(type(count) is int and 1 <= count <= 10_000)
    if type(selected) is not int or not 1 <= selected <= count:
        raise _ReportError("Choose a game in this evaluation.")
    if log is None:
        source = run["points"]
        _require(len(run["evaluations"]) == count)
    else:
        index = log.with_name("evaluations.json")
        _require(not log.is_symlink() and log.is_file())
        if log.stat().st_size > _MAX_LOG or (
            index.is_file() and not index.is_symlink() and index.stat().st_size > 4 * 1024**2
        ):
            raise _ReportError(_TOO_BIG)
        source = index_for(log)
    _require(len(source) == count)
    points = [_point(p, i) for i, p in enumerate(source, 1)]
    count_frames = sum(p["moves"] + 1 for p in points)
    if count_frames > (MAX_STORED_FRAMES if log is None else MAX_REPLAY_FRAMES):
        raise _ReportError(_TOO_BIG)
    # Reject a stale index even if its length still matches the completed run.
    for axis, key in [("volume", "Mean_Effective_Decision_Volume"), ("tension", "Mean_Tension")]:
        average = math.fsum(p[axis] for p in points) / count
        _require(math.isclose(average, summary[key], abs_tol=1e-10))
    if not points[selected - 1]["available"]:
        selected = next((p["game"] for p in points if p["available"]), None)
        if selected is None:
            raise _ReportError("This evaluation predates complete replays.")
    if log is None:
        evaluations = [
            _replay(tape, p, game) if p["available"] else None
            for tape, p in zip(run["evaluations"], points, strict=True)
        ]
        if game == "designed":
            evaluations = [present_replay(t, run) if t else None for t in evaluations]
    else:
        if count_frames > MAX_STORED_FRAMES:
            result["frame_table"] = []
        evaluations, result["cutoffs"] = _recorded_games(
            log, points, run, summary, frame_table=result.get("frame_table")
        )
        openings = training_openings(log.parent, run)
        if len(openings) >= 2:
            result["openings"] = openings
    result.update(
        id="offline",
        status="completed",
        title=_label(run["title"], 80),
        game=game,
        stage="Results",
        sample=0,
        selected=selected,
        evaluated=count,
        profile=run["profile"],
        custom_budget=run.get("custom_budget") is True,
        points=points,
        evaluations=evaluations,
        metrics=summary,
    )
    return result


def turn_histograms(points) -> dict | None:
    """Aggregate lengths without carrying winners, game order, moves or positions."""
    if not isinstance(points, list) or not 1 <= len(points) <= 10_000:
        return None
    played, effective = [0], [0]
    for point in points:
        if not isinstance(point, dict):
            return None
        total, length = point.get("turns"), point.get("effective_turns")
        if type(total) is not int or type(length) is not int or not 0 <= length <= total <= 4096:
            return None
        if total == 0:
            return None
        for counts, n in [(played, total), (effective, length)]:
            if len(counts) <= n:
                counts.extend([0] * (n + 1 - len(counts)))
            counts[n] += 1
    return dict(played=played, effective=effective)


def comparison_summary(run: dict) -> dict:
    """Only the public fields needed to compare a second completed run."""
    try:
        if run.get("status") != "completed":
            raise _ReportError("Choose a finished run to compare.")
        game = run["game"]
        _require(game in (*registered_games(), "designed"))
        _require(run["profile"] in ("preview", "extended", "curriculum"))
        metrics = _numbers(run["metrics"], _METRICS)
        if check := public_check(run["metrics"].get("prediction_check")):
            metrics["prediction_check"] = check
        _require(type(metrics["games"]) is int and 1 <= metrics["games"] <= 10_000)
        _require("Mean_Effective_Decision_Volume" in metrics and "Mean_Tension" in metrics)
        metrics["game"] = game
        tier = run["metrics"].get("tier") or run.get("tier")
        if tier in TIER_SPECS:
            metrics["tier"] = tier
        result = dict(
            id="offline",
            game=game,
            title=_label(run["title"], 80),
            status="completed",
            profile=run["profile"],
            custom_budget=run.get("custom_budget") is True,
            retest=bool(run.get("retest_of")),
            metrics=metrics,
            **_numbers(run, "max_minutes training_seed"),
        )
        if curve := _curve(run):
            result.update(
                curriculum=True,
                mastery=curve,
                scales=[
                    dict(_numbers(row, "after_step"), tier=row["tier"]) for row in run["scales"]
                ],
                learner_times=[
                    dict(_numbers(row, "updates games"), tier=row["tier"])
                    for row in run.get("learner_times", [])
                    if row.get("tier") in TIER_SPECS
                ],
            )
        return result
    except _ReportError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise _ReportError(_INVALID) from exc


def snapshot(run: dict, log: Path | None, selected: int = 1) -> dict:
    """Return a presentation-only run. Large replays can index a shared frame_table.

    Pass log=None for the packaged example.
    """
    try:
        return _snapshot(display_run(run), log, selected)
    except _ReportError:
        raise
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        raise _ReportError(_INVALID) from exc

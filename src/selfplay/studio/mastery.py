"""Evaluate self-play checkpoints and tier endpoints under the final Bushnell protocol."""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from filelock import FileLock

from selfplay.bushnell.metrics import DECISIVE_THRESHOLD, aggregate_metrics
from selfplay.bushnell.opening import AdaptiveOpening
from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import TIER_SPECS
from selfplay.core.types import TrainingExample
from selfplay.games.registry import configured_game
from selfplay.models import BoardGameNetwork
from selfplay.search.batch import play_stream
from selfplay.studio.jobs import load, save
from selfplay.studio.reporting import coordinates


def _checkpoint(folder, stage, tier):
    """Only use a completed stage's own last chunk, never a lag opponent."""
    directory = folder / "checkpoints" / tier.lower()
    chunk = stage["chunks"][-1]
    expected = directory / f"chunk_{chunk['chunk_index']:03d}" / "latest.pt"
    if (
        stage["status"] != "completed"
        or not stage.get("final_checkpoint")
        or Path(stage["final_checkpoint"]).resolve() != expected
        or expected.resolve() != expected
        or not expected.is_file()
    ):
        raise ValueError(f"No matching {tier} checkpoint.")
    # Curriculum snapshots can include replay examples with NumPy arrays.
    numpy_core = getattr(np, "_core", None) or np.core
    types = [TrainingExample, np.dtype, np.ndarray, numpy_core.multiarray._reconstruct]
    types.extend(type(np.dtype(name)) for name in ("float32", "int64", "bool"))
    with torch.serialization.safe_globals(types):
        return torch.load(expected, weights_only=True, map_location="cpu")


def _measure(run, game, pipeline, tier, notify, adaptive=None):
    total = run.data["evaluation_games"]
    _, jobs, inference, active, capacity = run.evaluation_batch(
        game, pipeline, record_frames=False, adaptive=adaptive
    )
    sampled = 0
    lines = Counter()
    turns = truncated = completed = 0
    last = 0.0

    def progress(index, row):
        nonlocal completed, last, turns, truncated, sampled
        sampled += row.get("sampled_turns", 0)
        completed += 1
        turns += row["turn_count"]
        truncated += int(row["truncated"])
        lines[tuple(t["action"] for t in row["turns"])] += 1
        now = time.monotonic()
        if now - last >= 1 or completed == total:
            last = now
            notify(tier, completed)

    checked = 0.0

    def check_stop(*_):
        nonlocal checked
        now = time.monotonic()
        if now - checked < 0.2:
            return
        checked = now
        if (run.path / "stop").exists():
            raise KeyboardInterrupt

    records = play_stream(
        jobs, inference, width=active, capacity=capacity, on_move=check_stop, on_finish=progress
    )
    result = aggregate_metrics(records)
    if completed != total:
        raise ValueError("Incomplete tier evaluation.")
    return dict(
        result,
        **coordinates(run.path, result),
        games=completed,
        average_game_length=turns / completed,
        truncated=truncated,
        distinct_lines=len(lines),
        most_common_count=max(lines.values()),
        **(dict(first_count=first_count(lines), sampled=sampled) if adaptive else {}),
    )


def first_count(lines):
    first = Counter()
    for moves, count in lines.items():
        if moves:
            first[moves[0]] += count
    return max(first.values(), default=0)


def _sample_marks(stages, scales, data):
    """Cover log game counts with at most one extra evaluation per trained tier."""
    anchors = [data["games"]]
    candidates = []
    for i, scale in enumerate(scales):
        stage = stages[scale["tier"]]
        end = scales[i + 1]["after_step"] if i + 1 < len(scales) else data["training_steps"]
        if stage.get("training_games"):
            anchors.append(stage["training_games"])
        for mark in stage.get("mastery_marks", []):
            if (
                scale["after_step"] < mark["training_steps"] < end
                and 0 < mark["training_games"] < data["games"]
            ):
                candidates.append((scale["tier"], mark))

    def gap(candidate):
        return min(abs(math.log(candidate[1]["training_games"] / n)) for n in anchors)

    selected = []
    while candidates and len(selected) < len(scales):
        point = max(candidates, key=gap)
        if not gap(point):
            break
        candidates.remove(point)
        selected.append(point)
        anchors.append(point[1]["training_games"])
    return sorted(selected, key=lambda p: p[1]["training_steps"])


def _sample_checkpoint(folder, tier, mark):
    iteration = mark["iteration"]
    if type(iteration) is not int or iteration <= 0 or tier not in TIER_SPECS:
        raise ValueError("Invalid mastery checkpoint.")
    path = folder / "mastery" / tier.lower() / f"{iteration}.pt"
    if path.resolve(strict=True) != path:
        raise ValueError("Invalid mastery path.")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload["iteration"] != iteration or payload["metadata"]["checkpoint_kind"] != "reference":
        raise ValueError("Mismatched mastery checkpoint.")
    return payload


def _evaluate_checkpoint(run, game, final_config, notify, tier, payload, adaptive=None):
    spec = TIER_SPECS[tier]
    cfg = load_experiment_config_from_mapping(payload["config"])
    if (
        cfg.game != final_config.game
        or cfg.rules_js != final_config.rules_js
        or cfg.model.channels != spec.channels
        or cfg.model.residual_blocks != spec.residual_blocks
    ):
        raise ValueError(f"Mismatched {tier} model or game.")
    # Only the weights and network size change. Search uses the final settings.
    model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
    model.load_state_dict(payload["model_state_dict"])
    del payload
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError(f"Invalid {tier} weights.")
    pipeline = SimpleNamespace(
        game=game,
        config=replace(final_config, model=cfg.model),
        model=model.to(run.data["device"]),
        self_play_device=torch.device(run.data["search_device"]),
    )
    return _measure(run, game, pipeline, tier, notify, adaptive)


def earlier_tiers(run, game, final_config, notify, *, adaptive=None):
    data = run.data
    scales = data.get("scales", [])
    if not scales or scales[-1]["tier"] != data["tier"]:
        return []
    parent = run.path.resolve() / "curriculum"
    folder = parent / data["curriculum_id"]
    if folder.resolve().parent != parent or folder.resolve() != folder:
        raise ValueError("Invalid curriculum directory.")
    stages = {s["tier"]: s for s in load(folder / "run.json")["stages"]}
    points = []
    for scale, following in pairwise(scales):
        tier = scale["tier"]
        notify(tier, 0)
        stage = stages[tier]
        result = _evaluate_checkpoint(
            run, game, final_config, notify, tier, _checkpoint(folder, stage, tier), adaptive
        )
        if "training_games" in stage:
            result["training_games"] = stage["training_games"]
        points.append(curve_point(result, tier, following["after_step"]))
    # The optional opening diagnostic still samples the tier endpoints only.
    if not adaptive and any(stage.get("mastery_marks") for stage in stages.values()):
        for tier, mark in _sample_marks(stages, scales, data):
            notify(tier, 0)
            try:
                result = _evaluate_checkpoint(
                    run, game, final_config, notify, tier, _sample_checkpoint(folder, tier, mark)
                )
                result["training_games"] = mark["training_games"]
                points.append(curve_point(result, tier, mark["training_steps"]))
            except Exception:
                # A missing optional snapshot must not discard measured tier endpoints.
                traceback.print_exc()
    return sorted(points, key=lambda p: p["training_steps"])


def curve_point(result, tier, steps):
    fields = (
        "games",
        "bushnell_index",
        "Mean_Effective_Decision_Volume",
        "Mean_Tension",
        "Mean_Effective_Game_Length",
        "average_game_length",
        "Average_Effective_Branching_Factor",
        "Mean_Shannon_Entropy",
        "Mean_Stakes",
        "Average_Value_Volatility",
        "Average_Decisiveness_Percentage",
        "P0_Win_Percentage",
        "P0_Draw_Percentage",
        "P0_Loss_Percentage",
        "truncated",
        "distinct_lines",
        "most_common_count",
    )
    if "P0_Truncated_Percentage" in result:
        fields += ("P0_Truncated_Percentage",)
    if "training_games" in result:
        fields += ("training_games",)
    if "sampled" in result:
        fields += ("sampled", "first_count")
    return dict(tier=tier, training_steps=steps, **{k: result[k] for k in fields})


def opening_check(run, game, pipeline, lengths, lines, notify):
    """Use one real-turn schedule across the run. Keep both sets of scores separate."""
    median = float(np.median(lengths))
    policy = AdaptiveOpening.from_length(median)
    data = run.data
    tier = data["tier"]
    points = []
    if data.get("mastery"):
        points = earlier_tiers(run, game, pipeline.config, notify, adaptive=policy)
    notify(tier, 0)
    final = _measure(run, game, pipeline, tier, notify, policy)
    points.append(curve_point(final, tier, data["training_steps"]))
    return dict(
        version=1,
        median_turns=median,
        choices=policy.choices,
        through_turn=policy.through_turn,
        standard_first_count=first_count(lines),
        standard_top_count=max(lines.values()),
        points=points,
    )


def backfill(path, *, openings=False):
    """Add a comparison to a completed local run without changing its published evaluation."""
    from selfplay.studio import retest
    from selfplay.studio.evaluations import index_for
    from selfplay.studio.worker import Run

    with FileLock(str(path / "worker.lock"), timeout=0):
        run = Run(path)
        data = run.data
        # Reuse the re-evaluation checks for the design, config, budget and
        # model provenance. Validate the original games against their digest.
        _, defaults, *_ = retest._source(path)
        summary = data["metrics"]
        log = path / "games.jsonl"
        if (
            not data["curriculum"]
            or data.get("retest_of")
            or summary["decisive_threshold"] != DECISIVE_THRESHOLD
            or coordinates(path, summary)["reference"] != summary["reference"]
            or any(data.get(k) != v for k, v in defaults.items())
            or log.is_symlink()
            or len(index_for(log)) != summary["games"]
        ):
            raise ValueError("Choose an intact, completed curriculum with its original settings.")
        with log.open() as records:
            lines = Counter(
                tuple(t["action"] for t in row["turns"]) for row in map(json.loads, records)
            )
        if sum(lines.values()) != summary["games"] or len(lines) != summary["distinct_lines"]:
            raise ValueError("Final game records disagree with the report.")
        config = load_experiment_config_from_mapping(load(path / "config.json"))

        def progress(tier, completed):
            print(
                f"Mastery curve · {tier} · {completed} of {data['evaluation_games']} games",
                flush=True,
            )

        game = configured_game(config)
        if openings:
            weights = torch.load(
                path / "checkpoints" / "final.pt", map_location="cpu", weights_only=True
            )
            if weights["config"] != load(path / "config.json"):
                raise ValueError("Final checkpoint does not match the saved configuration.")
            model = BoardGameNetwork(game.observation_shape, game.action_size, config.model)
            model.load_state_dict(weights["model_state_dict"])
            del weights
            pipeline = SimpleNamespace(
                game=game,
                config=config,
                model=model.to(data["device"]),
                self_play_device=torch.device(data["search_device"]),
            )
            lengths = [row["turns"] for row in index_for(log)]
            check = opening_check(run, game, pipeline, lengths, lines, progress)
            if load(path / "status.json") != data:
                raise ValueError("The run changed while evaluating openings.")
            data.pop("opening_check_unavailable", None)
            save(path / "status.json", dict(data, opening_check=check))
            return check
        points = earlier_tiers(run, game, config, progress)
        if not points:
            raise ValueError("No earlier checkpoints are available.")
        final = dict(summary, most_common_count=max(lines.values()))
        points.append(curve_point(final, data["tier"], data["training_steps"]))
        if load(path / "status.json") != data:
            raise ValueError("The run changed while evaluating tiers.")
        data.pop("mastery_unavailable", None)
        save(path / "status.json", dict(data, mastery=points))
        return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Local Studio run directory with its curriculum")
    parser.add_argument("--openings", action="store_true", help="Add an adaptive opening check")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(backfill(args.run.resolve(), openings=args.openings), indent=2))

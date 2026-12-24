"""Time alternative batch widths on identical positions and frozen weights.

    python tools/benchmark_search.py RUN/checkpoints/final.pt RUN/games.jsonl
    python tools/benchmark_search.py --fixture go9x9 --tier Medium --widths 32
    python tools/benchmark_search.py MODEL.pt --self-play-games 16 --widths 16

Only use trusted checkpoints and rules. Fixture mode uses untrained weights.
Each decision gets independent exploration noise like a training game.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from selfplay.bushnell.generation import load_bushnell_checkpoint
from selfplay.config.schema import MCTSConfig, ModelConfig
from selfplay.config.tiers import TIER_SPECS, parse_tier
from selfplay.games import create_game
from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator
from selfplay.search.batch import InferenceBatch, Move, play_stream
from selfplay.search.mcts import MCTS
from selfplay.training.pipeline import AlphaZeroPipeline, ReplayCaptureConfig
from selfplay.utils.device import resolve_torch_device, synchronize_torch_device


def fixture(name, tier, count, seed, device):
    """Make a controlled workload even for a game with no saved results."""
    path = Path(name)
    if path.suffix == ".md":
        from selfplay.studio.design import inspect_design
        from selfplay.studio.rules import DesignedGame

        design = inspect_design(path.read_text(encoding="utf-8"), path.parent)
        if design.method != "embedded":
            raise ValueError("Choose a Markdown game with embedded selfplay-js rules.")
        game = DesignedGame(design.source)
    else:
        game = create_game(name)

    spec = TIER_SPECS[tier]
    config = ModelConfig(
        channels=spec.channels,
        residual_blocks=spec.residual_blocks,
        value_hidden_size=spec.value_hidden_size,
    )
    with torch.random.fork_rng(devices=[]):
        # Initialise just the CPU weights. Leave any active GPU RNG alone.
        torch.random.default_generator.manual_seed(seed)
        model = BoardGameNetwork(game.observation_shape, game.action_size, config).eval()
    rng = np.random.default_rng(seed)
    states = []
    for i in range(count):
        state = game.seeded_initial_state(seed + i)
        # A short game can end before the sampled depth. Use its last decision.
        for _ in range(rng.integers(1, 27)):
            action = int(rng.choice(game.legal_actions(state)))
            child = game.next_state_unchecked(state, action)
            if game.is_terminal(child):
                break
            state = child
        states.append(state)
    return SimpleNamespace(
        game=game,
        model=model,
        device=resolve_torch_device(device),
        mcts_config=MCTSConfig(simulations=spec.simulations),
    ), states


def positions(game, path, count, seed):
    """Sample a decision from each successive game, preserving its actual starting board."""
    rng = np.random.default_rng(seed)
    states = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["game"] != game.name:
                raise ValueError(f"Expected {game.name} records.")
            turns = record["turns"]
            if not turns:
                continue
            # Archival games used the default starting state without a seed.
            state = (
                game.seeded_initial_state(record["game_seed"])
                if "game_seed" in record
                else game.initial_state()
            )
            for turn in turns[: rng.integers(len(turns))]:
                state = game.next_state(state, turn["action"])
            states.append(state)
            if len(states) == count:
                break
    if not states:
        raise ValueError("No recorded decisions.")
    return states


def search(bundle, states, width, seed):
    model = bundle.model.frozen_snapshot(bundle.device)
    evaluator = TorchPolicyValueEvaluator(bundle.game, model, bundle.device)

    def move(i, state):
        rng = np.random.default_rng(seed + i)
        tree = MCTS(bundle.game, evaluator, bundle.mcts_config, rng)
        return Move(tree, state, bundle.mcts_config.root_temperature, noise=True)

    # Exclude first-use graph compilation, but start the timing with empty search caches.
    batch = InferenceBatch(model, bundle.device, width=width)
    batch.search([move(0, states[0])])
    batch.cache.clear()
    initial_calls, initial_predictions = batch.calls, batch.unique
    moves = [move(i, state) for i, state in enumerate(states)]
    synchronize_torch_device(bundle.device)
    start = time.perf_counter()
    results = []
    for i in range(0, len(moves), width):
        results.extend(batch.search(moves[i : i + width]))
    synchronize_torch_device(bundle.device)
    seconds = time.perf_counter() - start
    trace = [(int(r.action), r.visit_counts.tolist()) for r in results]
    rng = [move.tree.rng.random() for move in moves]
    return {
        "seconds": seconds,
        "decisions_per_second": len(states) / seconds,
        "moves": hashlib.sha256(json.dumps([m for m, _ in trace]).encode()).hexdigest(),
        "visits": hashlib.sha256(json.dumps([v for _, v in trace]).encode()).hexdigest(),
        "backend": batch.backend,
        "model_calls": batch.calls - initial_calls,
        "distinct_predictions": batch.unique - initial_predictions,
        "moves_visits": hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
        "next_draws": hashlib.sha256(json.dumps(rng).encode()).hexdigest(),
        "root_values": [r.root_value for r in results],
    }


class _FrozenActor(AlphaZeroPipeline):
    """Use production self-play and seed assignment without a learner or output directory."""

    def __init__(self, bundle, seed):
        self.game = bundle.game
        self.config = replace(bundle.config, seed=seed, mcts=bundle.mcts_config)

    def inputs(self, count):
        # The first game in each continuous actor slot. Width affects scheduling only.
        return [(i * 1_000_000, self._self_play_seed(1, i * 1_000_000)) for i in range(count)]


def full_games(bundle, inputs, width, seed):
    """Generate training examples with frozen weights. Check games in seed order."""
    actor = _FrozenActor(bundle, seed)
    model = bundle.model.frozen_snapshot(bundle.device)
    evaluator = TorchPolicyValueEvaluator(bundle.game, model, bundle.device)
    batch = InferenceBatch(model, bundle.device, width=width)
    replay = ReplayCaptureConfig(enabled=False, record_root_visits=False, budget=0)

    def games():
        for index, game_seed in inputs:
            yield actor.self_play_steps(1, index, evaluator, replay, game_seed, bundle.game)

    # Warm the graph with an independent copy of the first game's first decision.
    warm = next(games())
    first = next(warm, None)
    if first is None:
        raise ValueError("The first game has no decisions.")
    batch.search([first])
    warm.close()
    batch.cache.clear()
    initial_calls, initial_predictions = batch.calls, batch.unique
    traces = [hashlib.sha256() for _ in inputs]
    actions = [[] for _ in inputs]
    visits = [hashlib.sha256() for _ in inputs]
    values = [[] for _ in inputs]
    rngs = [None] * len(inputs)

    def record(i, move, result):
        action = int(result.action)
        counts = np.asarray(result.visit_counts, dtype="<i8").tobytes()
        actions[i].append(action)
        visits[i].update(counts)
        # Keep the combined digest for comparisons with older reports.
        traces[i].update(action.to_bytes(8, "little"))
        traces[i].update(counts)
        values[i].append(float(result.root_value))
        rngs[i] = move.tree.rng

    synchronize_torch_device(bundle.device)
    start = time.perf_counter()
    outcomes = [
        (r.move_count, r.value_for_player_zero, r.truncated)
        for r in play_stream(games(), batch, width=width, capacity=width, on_move=record)
    ]
    synchronize_torch_device(bundle.device)
    seconds = time.perf_counter() - start
    if len(outcomes) != len(inputs) or any(
        not moves or moves != len(v) for (moves, _, _), v in zip(outcomes, values, strict=True)
    ):
        raise ValueError("Incomplete self-play trace.")
    count = sum(len(v) for v in values)
    trace = [(t.hexdigest(), r) for t, r in zip(traces, outcomes, strict=True)]
    draws = [rng.random() for rng in rngs]
    return {
        "seconds": seconds,
        "decisions_per_second": count / seconds,
        "backend": batch.backend,
        "model_calls": batch.calls - initial_calls,
        "distinct_predictions": batch.unique - initial_predictions,
        "games": len(outcomes),
        "truncated": sum(t for _, _, t in outcomes),
        "decisions": count,
        "game_lengths": [len(line) for line in actions],
        "moves": hashlib.sha256(json.dumps(actions).encode()).hexdigest(),
        "visits": hashlib.sha256(b"".join(v.digest() for v in visits)).hexdigest(),
        "moves_visits": hashlib.sha256(json.dumps(trace).encode()).hexdigest(),
        "next_draws": hashlib.sha256(json.dumps(draws).encode()).hexdigest(),
        "root_values": [v for game in values for v in game],
    }


def workload_digest(bundle, states, seed, *, games=None):
    """Identify the work independently of device, paths, width and backend."""
    game = bundle.game
    source = getattr(game, "source", None)
    info = dict(
        game=game.name,
        source=source if isinstance(source, str) else None,
        seed=seed,
        config=asdict(bundle.mcts_config),
        states=[game.serialize_state(s) for s in states],
    )
    if games is not None:
        info["self_play"] = dict(
            inputs=games,
            max_moves=bundle.config.self_play.max_moves_per_game,
            sample_move_cutoff=bundle.config.self_play.sample_move_cutoff,
        )
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode())
    for name, tensor in sorted(bundle.model.state_dict().items()):
        # Hash tensor contents, never the container or its machine-specific metadata.
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((name, array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def matched(first, result):
    if len(first["root_values"]) != len(result["root_values"]):
        return False, None
    error = np.abs(np.subtract(first["root_values"], result["root_values"]))
    if not error.size or not np.isfinite(error).all():
        return False, None
    return (
        first["moves_visits"] == result["moves_visits"]
        and all(first[k] == result[k] for k in ("moves", "visits") if k in first and k in result)
        and first["next_draws"] == result["next_draws"]
        and not first.get("truncated")
        and not result.get("truncated")
        and bool(error.max() <= 1e-5)
    ), float(error.max())


def _diagnose(rows):
    """Report separate move and visit checks even when the ratio is withheld."""
    first = rows[0]

    def equal(key):
        if not all(key in row for row in rows):
            return None  # Older reports contain only the combined digest.
        return all(row[key] == first[key] for row in rows)

    bad = None
    if equal("game_lengths") is not False:
        for row in rows[1:]:
            left, right = first["root_values"], row["root_values"]
            if len(left) != len(right):
                continue
            delta = np.abs(np.subtract(left, right))
            indices = np.flatnonzero(~np.isfinite(delta) | (delta > 1e-5))
            if indices.size:
                index = int(indices[0])
                bad = min(index, bad) if bad is not None else index
    location = None
    if bad is not None:
        location = {"decision": bad + 1}
        for game, length in enumerate(first.get("game_lengths", []), 1):
            if bad < length:
                location.update(game=game, move=bad + 1)
                break
            bad -= length
    return {
        "moves_match": equal("moves"),
        "visits_match": equal("visits"),
        "draws_match": equal("next_draws"),
        "combined_trace_matches": equal("moves_visits"),
        "first_value_mismatch": location,
    }


def comparison(summary, reference):
    """Report a ratio only for the same positions, model and verified search results."""
    if reference.get("workload_sha256") != summary["workload_sha256"]:
        raise ValueError("The reference used a different game, model, search or position sample.")
    previous = reference["runs"]
    report = {}
    for width, runs in summary["runs"].items():
        old = previous.get(str(width))
        if not old:
            raise ValueError(f"No reference timing for width {width}.")
        matches = [matched(old[0], row) for row in [*old, *runs]]
        ok = summary["comparable"] and reference["comparable"] and all(same for same, _ in matches)
        before = statistics.median(r["seconds"] for r in old)
        after = summary["median_seconds"][width]
        report[width] = {
            "reference_backend": old[0]["backend"],
            **_diagnose([*old, *runs]),
            "reference_seconds": before,
            "max_value_error": (
                max(delta for _, delta in matches)
                if all(delta is not None for _, delta in matches)
                else None
            ),
            "comparable": ok,
            "speedup": before / after if ok else None,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("games", type=Path, nargs="?")
    parser.add_argument("--fixture", help="Registered game name or Markdown with embedded rules")
    parser.add_argument("--tier", type=parse_tier, help="Model and search tier for --fixture")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--widths", type=int, nargs="+")
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--positions", type=int, default=128)
    sample.add_argument(
        "--self-play-games", type=int, help="Play complete games using the checkpoint's settings"
    )
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reference", type=Path, help="Compare with a previous JSON report")
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    count = args.self_play_games
    if args.repeat is None:
        args.repeat = 1 if count is not None else 2
    if args.seed is None and count is None:
        args.seed = 7
    if (
        min(*(args.widths or []), args.repeat, args.positions) <= 0
        or (args.seed is not None and args.seed < 0)
        or (count is not None and count <= 0)
    ):
        parser.error("Use positive limits and a nonnegative seed.")
    torch.set_num_threads(1)
    games = None
    if count is not None:
        if not args.checkpoint or args.games or args.fixture or args.tier:
            parser.error("Use --self-play-games with just a checkpoint.")
        bundle = load_bushnell_checkpoint(args.checkpoint, device=args.device)
        if args.seed is None:
            args.seed = bundle.config.seed
        if args.widths is None:
            args.widths = [max(1, bundle.config.self_play.inference_batch_size)]
        games = _FrozenActor(bundle, args.seed).inputs(count)
        states = [bundle.game.seeded_initial_state(s) for _, s in games]
    elif args.fixture:
        if args.checkpoint or args.games:
            parser.error("Use --fixture on its own or supply a checkpoint and recorded games.")
        args.tier = args.tier or "Medium"
        bundle, states = fixture(args.fixture, args.tier, args.positions, args.seed, args.device)
    else:
        if not args.checkpoint or not args.games or args.tier:
            parser.error("Provide a checkpoint and games file, or use --fixture with a tier.")
        bundle = load_bushnell_checkpoint(args.checkpoint, device=args.device)
        states = positions(bundle.game, args.games, args.positions, args.seed)
    digest = workload_digest(bundle, states, args.seed, games=games)
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_bytes())
        if reference.get("workload_sha256") != digest:
            parser.error("The reference used a different game, model, search or position sample.")
    widths = list(dict.fromkeys(args.widths or [16, 32, 64]))
    runs = {w: [] for w in widths}
    comparable = True
    for i in range(args.repeat):
        for width in widths[:: 1 if i % 2 == 0 else -1]:
            result = (
                full_games(bundle, games, width, args.seed)
                if games is not None
                else search(bundle, states, width, args.seed)
            )
            runs[width].append(result)
            first = runs[widths[0]][0]
            same, error = matched(first, result)
            result["max_value_error"] = error
            comparable = comparable and same
            deviation = f"{error:.3g}" if error is not None else "unavailable"
            print(
                f"Width {width} · {result['backend']} · "
                f"{result['decisions_per_second']:.2f} decisions/s · "
                f"max error {deviation} · {'matched' if same else 'parity failed'}",
                file=sys.stderr,
                flush=True,
            )
    summary = {
        "game": bundle.game.name,
        "fixture": args.fixture,
        "tier": args.tier,
        "seed": args.seed,
        "workload_sha256": digest,
        "observation_shape": bundle.game.observation_shape,
        "action_size": bundle.game.action_size,
        "device": str(bundle.device),
        "torch": str(torch.__version__),
        "simulations": bundle.mcts_config.simulations,
        "positions": len(states) if games is None else None,
        "self_play_games": count,
        "comparable": comparable,
        "median_seconds": {
            w: statistics.median(r["seconds"] for r in data) for w, data in runs.items()
        },
        "runs": runs,
    }
    if games is not None:
        summary["max_moves"] = bundle.config.self_play.max_moves_per_game
        summary["sample_move_cutoff"] = bundle.config.self_play.sample_move_cutoff
    if reference is not None:
        try:
            rows = comparison(summary, reference)
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
        summary["comparison"] = rows
        for width, row in rows.items():
            ratio = row["speedup"]
            message = f"{ratio:.3f}x" if ratio is not None else "parity failed"
            if ratio is None:
                for key in ("moves", "visits", "draws"):
                    if row[f"{key}_match"] is False:
                        message += f" · different {key}"
                if where := row["first_value_mismatch"]:
                    message += f" · value mismatch at decision {where['decision']}"
                    if "game" in where:
                        message += f" (game {where['game']}, move {where['move']})"
            print(f"Width {width} · vs reference · {message}", file=sys.stderr)
            comparable = comparable and row["comparable"]
        summary["comparable"] = comparable
    print(json.dumps(summary, indent=2))
    if args.require_parity and not comparable:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

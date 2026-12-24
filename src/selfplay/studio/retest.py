"""Re-evaluate an independent copy of a completed Studio model."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from filelock import FileLock

from selfplay.bushnell.opening import VALIDATION_GAMES
from selfplay.config import load_experiment_config_from_mapping
from selfplay.config.tiers import TIER_SPECS
from selfplay.games import registered_games
from selfplay.studio.design import MAX_BYTES, builtin_game, inspect_design, playable_markdown
from selfplay.studio.devices import accelerator_runtime, probe, select_device
from selfplay.studio.jobs import (
    PROFILES,
    RUN_ID,
    BusyError,
    describe,
    load,
    read_status,
    run_folders,
    save,
)
from selfplay.studio.loss import restore_scales
from selfplay.studio.reporting import _usable, current_reference, public_scale
from selfplay.studio.rules import DesignedGame, integer
from selfplay.studio.runtime import MAX_SOURCE


def _check(condition):
    if not condition:
        raise ValueError("The saved run is incomplete or its files do not match.")


def _file(path: Path, limit: int) -> Path:
    _check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit)
    return path


def _fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _rules(path, data):
    text = _file(path / "design.md", MAX_BYTES).read_bytes()
    design = inspect_design(text.decode(), path)
    _check(design.digest == data["digest"] and design.title == data["title"])
    rules = path / "rules.js"
    if design.builtin:
        _check(data["method"] == "builtin" and data["game"] == data["builtin"] == design.builtin)
        _check(not data.get("rules_sha256") and not rules.exists() and not rules.is_symlink())
        return text, None
    source = _file(rules, MAX_SOURCE).read_bytes().decode()
    _check(data["game"] == "designed" and not data.get("builtin"))
    _check(hashlib.sha256(source.encode()).hexdigest() == data["rules_sha256"])
    if design.source is not None:
        _check(data["method"] == "embedded" and source == design.source)
    else:
        _check(data["method"] in ("chatgpt", "cached"))
    return text, source


def _budget(games, simulations, seed):
    return dict(
        evaluation_games=integer(games, 1, 10_000, "Evaluation games"),
        evaluation_simulations=integer(simulations, 2, 4096, "Simulations"),
        seed=integer(seed, 0, 2**31 - 1, "Evaluation seed"),
    )


def _config(raw, owner, data, source):
    cfg = load_experiment_config_from_mapping(raw)
    folder = str(cfg.logging.root_dir).replace("\\", "/").rstrip("/").split("/")[-1]
    _check(folder == owner and cfg.game == data["game"] and cfg.rules_js == source)
    _check(cfg.seed == data["training_seed"] and cfg.mcts.simulations == data["simulations"])
    _check(cfg.self_play.max_moves_per_game == data["max_moves"])
    opening_limit = data.get("opening_limit", data["opening"])
    _check(source is not None or cfg.mcts.temperature_drop_move == opening_limit)
    limit = TIER_SPECS["XXLarge"]
    for key in ("channels", "residual_blocks", "value_hidden_size"):
        integer(getattr(cfg.model, key), 1, getattr(limit, key), key)
    if data["tier"]:
        spec = TIER_SPECS[data["tier"]]
        _check(
            cfg.model.channels == spec.channels
            and cfg.model.residual_blocks == spec.residual_blocks
        )
    return cfg


def _reference(ref):
    if ref is None:
        return None
    _check(_usable(ref))
    ref = current_reference(ref)
    labels = ("reference_game", "x_reference_game", "y_reference_game")
    public = (*registered_games(), "designed")
    return dict(
        decision_volume=ref["decision_volume"],
        tension=ref["tension"],
        **{k: ref[k] for k in labels if ref.get(k) in public},
        **public_scale(ref),
    )


def _source(path: Path):
    _file(path / "status.json", 8 << 20)
    data = read_status(path)
    if not data or data["status"] != "completed":
        raise ValueError("Choose a completed Studio run to re-evaluate.")
    result = load(_file(path / "summary.json", 8 << 20))
    _check(result == data["metrics"] and result["id"] == path.name)
    _check(data["profile"] in PROFILES and result.get("tier") == data.get("tier"))
    _check(data.get("tier") is None or data["tier"] in TIER_SPECS)
    _check(data.get("max_tier") is None or data["max_tier"] in TIER_SPECS)
    minutes = data.get("max_minutes")
    _check(minutes is None or (type(minutes) in (int, float) and minutes > 0))
    _check(type(data["custom_budget"]) is bool)
    _check(re.fullmatch(r"cpu|mps|cuda(:[0-9]+)?", data["device"]))
    for key in (
        "profile",
        "title",
        "game",
        "method",
        "training_steps",
        "max_moves",
        "custom_budget",
    ):
        _check(result[key] == data[key])
    for key in ("training_seed", "rules_sha256", "retest_of", "opening_limit"):
        _check(result.get(key) == data.get(key))
    _check(result["design_sha256"] == data["digest"] and result["opening_moves"] == data["opening"])
    _check(
        result["training_device"] == data["device"] and result["training_games"] == data["games"]
    )
    _check(
        result["training_simulations"] == data["simulations"]
        and result["games"] == data["evaluated"]
    )
    defaults = _budget(result["games"], result["mcts_simulations"], result["seed"])
    for key, value in defaults.items():
        _check(data.get(key, result["seed"] if key == "seed" else None) == value)
    text, source = _rules(path, data)
    _check(not (path / "checkpoints").is_symlink())
    weights = _file(path / "checkpoints" / "final.pt", 512 << 20)
    config = load(_file(path / "config.json", 2 << 20))
    restore_scales(path, data)
    scales = []
    for scale in data.get("scales", []):
        tier = scale["tier"]
        spec = TIER_SPECS[tier]
        step = integer(scale["after_step"], 0, data["training_steps"], "Scale step")
        scales.append(
            dict(tier=tier, after_step=step, channels=spec.channels, blocks=spec.residual_blocks)
        )
    # Keep only model provenance. A previous run's account, logs, paths,
    # implementation notes and timing have no place in a new measurement.
    lengths = data.get("validation_lengths", [])
    _check(isinstance(lengths, list) and len(lengths) <= VALIDATION_GAMES)
    provenance = dict(
        title=data["title"],
        profile=data["profile"],
        digest=data["digest"],
        builtin=data.get("builtin"),
        method="cached" if data["method"] == "chatgpt" else data["method"],
        rules_sha256=data.get("rules_sha256"),
        game=data["game"],
        opening=integer(data["opening"], 0, 10_000, "Opening"),
        opening_limit=integer(
            data.get("opening_limit", data["opening"]), 0, 10_000, "Opening limit"
        ),
        validation_lengths=[integer(n, 1, 10_000, "Validation length") for n in lengths],
        max_moves=integer(data["max_moves"], 1, 10_000, "Maximum moves"),
        device=data["device"],
        training_seed=integer(
            result.get("training_seed", result["seed"]), 0, 2**31 - 1, "Training seed"
        ),
        games=integer(data["games"], 1, 2**63 - 1, "Training games"),
        training_games=data["games"],
        training_steps=integer(data["training_steps"], 1, 2**63 - 1, "Training steps"),
        simulations=integer(data["simulations"], 2, 4096, "Training simulations"),
        tier=data.get("tier"),
        scales=scales,
        max_tier=data.get("max_tier"),
        max_minutes=minutes,
        custom_budget=data["custom_budget"],
        source_config_sha256=_fingerprint(config),
    )
    _config(config, path.name, provenance, source)
    return provenance, defaults, text, source, weights, _reference(result.get("reference"))


def create(
    root: Path,
    job: str,
    *,
    evaluation_games: int | None = None,
    simulations: int | None = None,
    opening_moves: int | None = None,
    seed: int | None = None,
    search_device: str = "auto",
) -> Path:
    """Reserve the local slot. Only the worker deserializes tensors or executes JS."""
    root = root.resolve()
    store = root / ".studio"
    if not isinstance(job, str) or not RUN_ID.fullmatch(job) or not isinstance(search_device, str):
        raise ValueError("Choose a saved Studio run and a local search device.")
    parent = store / job
    _check(not store.is_symlink() and not parent.is_symlink() and parent.is_dir())
    search = select_device(search_device)
    with FileLock(str(store / "launch.lock"), timeout=5):
        if any(describe(p)["status"] == "running" for p in run_folders(root)):
            raise BusyError("A local run is active. Stop it or wait for it to finish.")
        try:
            fields, defaults, text, source, weights, ref = _source(parent)
        except (OSError, KeyError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
            raise ValueError("This run has no usable final Studio checkpoint.") from exc
        if opening_moves is not None:
            fields["opening"] = integer(opening_moves, 0, fields["max_moves"], "Sampled moves")
        path = store / uuid.uuid4().hex
        data = dict(
            **fields,
            id=path.name,
            retest_of=job,
            created=time.time(),
            status="running",
            stage="Evaluation",
            detail="Starting evaluation",
            notes="Re-evaluated saved weights without training.",
            search_device=search,
            requested_search_device=search_device,
            losses=[],
            sample=0,
            evaluated=0,
            rounds=0,
            steps=0,
            curriculum=False,
            **_budget(
                defaults["evaluation_games"] if evaluation_games is None else evaluation_games,
                defaults["evaluation_simulations"] if simulations is None else simulations,
                defaults["seed"] if seed is None else seed,
            ),
        )
        path.mkdir(mode=0o700)
        try:
            (path / "design.md").write_bytes(text)
            if source is not None:
                (path / "rules.js").write_bytes(source.encode())
                if data["method"] == "cached" and (playable := playable_markdown(text, source)):
                    (path / "game.md").write_bytes(playable)
            if ref:
                save(path / "reference.json", ref)
            (path / "checkpoints").mkdir()
            shutil.copyfile(weights, path / "checkpoints" / "final.pt")
            save(path / "status.json", data)
        except BaseException:
            shutil.rmtree(path, ignore_errors=True)
            raise
        return path


def evaluate(run):
    """Validate the copied final model before publishing it under the new ID."""
    import torch

    from selfplay.models import BoardGameNetwork
    from selfplay.training.checkpoints import save_checkpoint

    data = run.data
    device = data["search_device"]
    run.update(
        pid=os.getpid(),
        detail="Loading saved model",
        timing=run.timing,
        inference=run.stats,
        accelerator_runtime=accelerator_runtime(device),
    )
    probe(device)
    try:
        _, source = _rules(run.path, data)
        _check(not (run.path / "checkpoints").is_symlink())
        checkpoint = _file(run.path / "checkpoints" / "final.pt", 512 << 20)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        _check(_fingerprint(payload["config"]) == data["source_config_sha256"])
        _budget(data["evaluation_games"], data["evaluation_simulations"], data["seed"])
        cfg = _config(payload["config"], data["retest_of"], data, source)
        metadata = {k: data.get(k) for k in ("rules_sha256", "tier")}
        metadata["design_sha256"] = data["digest"]
        _check(all(payload["metadata"].get(k) == v for k, v in metadata.items()))
        game = DesignedGame(source) if source is not None else builtin_game(data["game"])
        _check(source is None or game.opening == data.get("opening_limit", data["opening"]))
        integer(data["opening"], 0, data["max_moves"], "Sampled moves")
        model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
        model.load_state_dict(payload["model_state_dict"])
        _check(all(torch.isfinite(t).all() for t in model.state_dict().values()))
        iteration = integer(payload["iteration"], 1, 2**63 - 1, "Iteration")
    except Exception as exc:
        raise ValueError("The final checkpoint is damaged or does not match this run.") from exc
    # Keep training provenance while removing machine paths. The branch player
    # verifies this owner ID, the rules and both digests before taking a move.
    cfg.logging.root_dir = run.path.name
    cfg.logging.checkpoint_dir = f"{run.path.name}/checkpoints"
    cfg.logging.jsonl_dir = "logs"
    cfg.run_notes = []
    cfg.experiment_name = data["title"]
    cfg.evaluation.device = device
    cfg.evaluation.games_per_iteration = data["evaluation_games"]
    save(run.path / "config.json", asdict(cfg))
    save_checkpoint(checkpoint, model, cfg, iteration, metadata=metadata)
    del payload
    # Match the original batch-norm folding device on a same-device rerun.
    # A model moved to another machine must never require the original GPU.
    if device == data["device"]:
        model.to(device)
    run.evaluate(
        game,
        SimpleNamespace(
            game=game,
            config=cfg,
            model=model,
            device=data["device"],
            self_play_device=torch.device(device),
        ),
    )

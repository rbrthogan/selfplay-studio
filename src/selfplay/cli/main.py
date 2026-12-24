from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import typer
from rich.console import Console
from typer.models import OptionInfo

from selfplay.bushnell.generation import BushnellRunSettings, run_bushnell_checkpoint_evaluation
from selfplay.checkpoint_store import publish_best_checkpoint
from selfplay.config import load_experiment_config
from selfplay.config.tiers import (
    TIER_ORDER,
    build_tier_config,
    parse_tier,
    save_tier_config,
    tiers_up_to,
)
from selfplay.evaluation import ArenaSettings, load_checkpoint_bundle, run_checkpoint_match
from selfplay.evaluation.arena import to_pretty_json
from selfplay.games import create_game, registered_games
from selfplay.gcp import (
    copy_best_checkpoint,
    default_workspace_spec,
    latest_run_id,
    maintain_remote_train_auto,
    provision_remote_train_auto,
    resolve_remote_run_target,
    start_sync_thread,
    sync_workspace,
)
from selfplay.models import BoardGameNetwork, TorchPolicyValueEvaluator
from selfplay.probe import STRATEGIES, GameProbe, tier_for
from selfplay.search import MCTS
from selfplay.training import create_pipeline
from selfplay.training.checkpoints import load_checkpoint
from selfplay.training.curriculum import AutoCurriculumRunner, AutoCurriculumSettings
from selfplay.training.curriculum_evaluation import watch_curriculum_evaluation
from selfplay.training.pipeline import load_record
from selfplay.utils.device import resolve_torch_device

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()
CONFIG_OPTION = typer.Option(..., exists=True, dir_okay=False, readable=True)
CHECKPOINT_OPTION = typer.Option(..., exists=True, dir_okay=False, readable=True)
RESUME_OPTION = typer.Option(
    None,
    exists=True,
    dir_okay=False,
    readable=True,
    help="Resume training from an existing checkpoint.",
)
TRANSFER_OPTION = typer.Option(
    None,
    exists=True,
    dir_okay=False,
    readable=True,
    help="Transfer-initialize from an existing checkpoint.",
)
HUMAN_OPTION = typer.Option(
    None,
    help="Which side the human controls. Use a game-specific side name or 'none'.",
)
RECORD_ARGUMENT = typer.Argument(..., exists=True, dir_okay=False, readable=True)
AUTO_OPTION = typer.Option(False, help="Automatically step through the replay.")
DELAY_OPTION = typer.Option(1.0, help="Delay between moves in auto mode.")
ROOT_OPTION = typer.Option(Path("runs"), file_okay=False, readable=True)
HOST_OPTION = typer.Option("127.0.0.1", help="Dashboard bind host.")
PORT_OPTION = typer.Option(8000, min=1, max=65535, help="Dashboard bind port.")
STUDIO_PORT_OPTION = typer.Option(8873, min=1, max=65535, help="Local Studio bind port.")
PLAY_PORT_OPTION = typer.Option(8011, min=1, max=65535, help="Standalone play app bind port.")
OUTPUT_OPTION = typer.Option(None, dir_okay=False, help="Optional JSON output path.")
AUTO_RUN_ROOT_OPTION = typer.Option(
    Path("runs"),
    file_okay=False,
    help="Root directory for auto-curriculum runs.",
)
AUTO_RESUME_RUN_OPTION = typer.Option(
    None,
    exists=True,
    help="Resume an existing auto-curriculum run from its directory or run.json file.",
)
WATCH_AUTO_EVAL_RUN_ARGUMENT = typer.Argument(
    ...,
    exists=True,
    help="Auto-curriculum run directory or its run.json file.",
)
MARKDOWN_ARGUMENT = typer.Argument(..., exists=True, dir_okay=False, readable=True)
DESIGN_REFERENCE_OPTION = typer.Option(None, exists=True, dir_okay=False)
PUBLISH_BEST_RUN_ARGUMENT = typer.Argument(..., exists=True, file_okay=False, readable=True)
PUBLISH_BEST_DESTINATION_OPTION = typer.Option(
    None,
    dir_okay=False,
    help="Optional destination for the published checkpoint.",
)
GCP_AUTO_RESUME_RUN_OPTION = typer.Option(
    None,
    exists=True,
    help="Resume an existing mirrored or local auto-curriculum run.",
)
GCP_MAINTAIN_AUTO_DESTINATION_OPTION = typer.Option(
    None,
    help="Optional destination for the best checkpoint copied on completion.",
)
GCP_FETCH_BEST_DESTINATION_OPTION = typer.Option(
    None, help="Optional destination path for the copied checkpoint."
)
BUSHNELL_CHECKPOINT_OPTION = typer.Option(..., exists=True, dir_okay=False, readable=True)
BUSHNELL_OUTPUT_DIR_OPTION = typer.Option(
    Path("output/bushnell"),
    file_okay=False,
    help="Directory for games.jsonl and summary.json.",
)
ARENA_CHECKPOINT_B_OPTION = typer.Option(
    None,
    exists=True,
    dir_okay=False,
    readable=True,
    help="Optional opponent checkpoint. Omit to play against a random baseline.",
)
SWEEP_CONFIG_DIR_OPTION = typer.Option(
    Path("configs/sweeps"), help="Directory to write generated TOML configs."
)
SWEEP_CONTINUE_FROM_CHECKPOINT_OPTION = typer.Option(
    None,
    "--continue-from-checkpoint",
    exists=True,
    dir_okay=False,
    readable=True,
    help="Use an existing checkpoint as the carry-forward source for the first requested tier.",
)


def _option_or_none(value):
    return None if isinstance(value, OptionInfo) else value


def _default_gcloud_project() -> str | None:
    import subprocess

    result = subprocess.run(
        ["gcloud", "config", "get-value", "project"],
        capture_output=True,
        text=True,
        check=False,
    )
    project = (result.stdout or "").strip()
    if not project or project == "(unset)":
        return None
    return project


def _resolve_gcloud_project(project: str | None) -> str:
    resolved = (project or "").strip() or _default_gcloud_project()
    if not resolved:
        raise typer.BadParameter(
            "No GCP project is configured. Pass --project or set a default via gcloud config."
        )
    return resolved


def _resolve_auto_curriculum_runner(
    *,
    game: str | None,
    max_tier: str,
    max_start_tier: str,
    max_wall_clock_minutes: float | None,
    chunk_minutes: float,
    iterations_per_chunk: int,
    probe_rollouts: int,
    probe_max_moves: int,
    training_device: str,
    search_device: str,
    self_play_workers: int,
    lag_games: int,
    lag_workers: int,
    monitor_games: int,
    minimum_dwell_minutes: float,
    final_stage_dwell_minutes: float,
    plateau_expected_score_threshold: float,
    plateau_confirmations_required: int,
    run_root: Path,
    experiment_name: str | None,
    resume_run: Path | None,
    run_forever_at_max_tier: bool,
    seed: int,
    plan_only: bool,
    console_override: Console | None = None,
) -> AutoCurriculumRunner:
    resolved_resume = _option_or_none(resume_run)
    if resolved_resume is not None:
        runner = AutoCurriculumRunner.resume(resolved_resume, console=console_override)
        runner.apply_recipe_overrides(
            max_tier=max_tier,
            max_start_tier=max_start_tier,
            max_wall_clock_minutes=max_wall_clock_minutes,
            chunk_minutes=chunk_minutes,
            iterations_per_chunk=iterations_per_chunk,
            seed=seed,
            training_device=training_device,
            search_device=search_device,
            self_play_workers=self_play_workers,
            lag_games=lag_games,
            lag_workers=lag_workers,
            monitor_games=monitor_games,
            probe_rollouts=probe_rollouts,
            probe_max_moves=probe_max_moves,
            minimum_dwell_minutes=minimum_dwell_minutes,
            final_stage_dwell_minutes=final_stage_dwell_minutes,
            plateau_expected_score_threshold=plateau_expected_score_threshold,
            plateau_confirmations_required=plateau_confirmations_required,
            run_forever_at_max_tier=run_forever_at_max_tier,
        )
        return runner

    if game is None:
        raise typer.BadParameter("Provide a game name or use --resume-run.", param_hint="game")

    settings = AutoCurriculumSettings(
        game=game,
        max_tier=max_tier,
        max_start_tier=max_start_tier,
        max_wall_clock_minutes=max_wall_clock_minutes,
        chunk_minutes=chunk_minutes,
        iterations_per_chunk=iterations_per_chunk,
        seed=seed,
        training_device=training_device,
        search_device=search_device,
        self_play_workers=self_play_workers,
        lag_games=lag_games,
        lag_workers=lag_workers,
        monitor_games=monitor_games,
        probe_rollouts=probe_rollouts,
        probe_max_moves=probe_max_moves,
        minimum_dwell_minutes=minimum_dwell_minutes,
        final_stage_dwell_minutes=final_stage_dwell_minutes,
        plateau_expected_score_threshold=plateau_expected_score_threshold,
        plateau_confirmations_required=plateau_confirmations_required,
        run_forever_at_max_tier=run_forever_at_max_tier,
        run_root=str(run_root),
        experiment_name=experiment_name,
        plan_only=plan_only,
    )
    return AutoCurriculumRunner.create(settings, console=console_override)


def _start_auto_eval_watcher(
    run_dir: Path,
    *,
    poll_seconds: float,
    force_full_monitors: bool,
    include_current_chunk: bool,
    evaluation_device: str | None,
    console_override: Console | None = None,
) -> tuple[threading.Thread, dict[str, Any]]:
    state: dict[str, Any] = {"result": None, "error": None}

    def _watch() -> None:
        try:
            state["result"] = watch_curriculum_evaluation(
                run_dir,
                poll_seconds=poll_seconds,
                once=False,
                force_full_monitors=force_full_monitors,
                include_current_chunk=include_current_chunk,
                evaluation_device=evaluation_device,
                console=console_override,
            )
        except BaseException as exc:  # pragma: no cover - orchestration only
            state["error"] = exc

    thread = threading.Thread(
        target=_watch,
        name=f"auto-eval:{run_dir.name}",
        daemon=True,
    )
    thread.start()
    return thread, state


@app.command()
def train(
    config: Path = CONFIG_OPTION,
    checkpoint: Path | None = RESUME_OPTION,
    transfer_checkpoint: Path | None = TRANSFER_OPTION,
) -> None:
    checkpoint = _option_or_none(checkpoint)
    transfer_checkpoint = _option_or_none(transfer_checkpoint)
    if checkpoint is not None and transfer_checkpoint is not None:
        raise typer.BadParameter("Specify only one of --checkpoint or --transfer-checkpoint.")
    experiment_config = load_experiment_config(config)
    mode = str(experiment_config.training.mode or "continuous").strip().lower()
    if mode in {"synchronous", "sync"}:
        console.print(
            "[yellow]training.mode='synchronous' is deprecated; omit the field or use "
            "'continuous' to get the new default pipeline.[/yellow]"
        )
    pipeline = create_pipeline(experiment_config)
    result = pipeline.run(
        initial_checkpoint=checkpoint,
        transfer_checkpoint=transfer_checkpoint,
    )
    console.print(result)


@app.command("train-auto")
def train_auto(
    game: str | None = typer.Argument(
        None,
        help="Game name to train. Omit only when resuming an existing auto-curriculum run.",
    ),
    max_tier: str = typer.Option(
        "XLarge", help="Maximum tier to reach before final-stage training."
    ),
    max_start_tier: str = typer.Option(
        "Medium",
        help="Maximum tier allowed at curriculum start before later promotions.",
    ),
    max_wall_clock_minutes: float | None = typer.Option(
        None,
        min=1.0,
        help="Optional total wall-clock budget for the full curriculum run.",
    ),
    chunk_minutes: float = typer.Option(
        60.0,
        min=1.0,
        help="Wall-clock minutes per stage chunk before checking the curriculum controller.",
    ),
    iterations_per_chunk: int = typer.Option(
        100_000,
        min=1,
        help="Upper bound on learner iterations for each chunk.",
    ),
    probe_rollouts: int = typer.Option(
        256,
        min=32,
        help="Probe rollouts used to choose the starting tier.",
    ),
    probe_max_moves: int = typer.Option(
        200,
        min=1,
        help="Probe move cap.",
    ),
    training_device: str = typer.Option("mps", help="Learner device."),
    search_device: str = typer.Option("mps", help="Self-play and evaluation device."),
    self_play_workers: int = typer.Option(
        16,
        min=1,
        help="Concurrent self-play/search actor workers.",
    ),
    lag_games: int = typer.Option(
        16,
        min=1,
        help="Arena games for curriculum lag checks.",
    ),
    lag_workers: int = typer.Option(
        16,
        min=1,
        help="Workers for curriculum lag checks.",
    ),
    monitor_games: int = typer.Option(
        8,
        min=1,
        help="Games per external monitoring evaluation.",
    ),
    minimum_dwell_minutes: float = typer.Option(
        20.0,
        min=0.0,
        help="Minimum minutes to spend in non-final tiers before promotion checks.",
    ),
    final_stage_dwell_minutes: float = typer.Option(
        240.0,
        min=0.0,
        help="Minimum minutes to spend in the final tier before stop checks.",
    ),
    plateau_expected_score_threshold: float = typer.Option(
        0.60,
        min=0.0,
        max=1.0,
        help="Expected-score ceiling used to declare a curriculum plateau.",
    ),
    plateau_confirmations_required: int = typer.Option(
        3,
        min=1,
        help="Number of consecutive plateau checks required before promote/stop.",
    ),
    run_root: Path = AUTO_RUN_ROOT_OPTION,
    experiment_name: str | None = typer.Option(
        None,
        help="Optional parent run name prefix.",
    ),
    resume_run: Path | None = AUTO_RESUME_RUN_OPTION,
    run_forever_at_max_tier: bool = typer.Option(
        False,
        "--run-forever-at-max-tier/--stop-on-final-plateau",
        help="Keep chunking indefinitely at the final tier instead of stopping on plateau.",
    ),
    seed: int = typer.Option(7, help="RNG seed for probe, training, and curriculum checks."),
    plan_only: bool = typer.Option(
        False,
        help="Create the parent run and curriculum plan without starting training.",
    ),
) -> None:
    runner = _resolve_auto_curriculum_runner(
        game=game,
        max_tier=max_tier,
        max_start_tier=max_start_tier,
        max_wall_clock_minutes=max_wall_clock_minutes,
        chunk_minutes=chunk_minutes,
        iterations_per_chunk=iterations_per_chunk,
        probe_rollouts=probe_rollouts,
        probe_max_moves=probe_max_moves,
        training_device=training_device,
        search_device=search_device,
        self_play_workers=self_play_workers,
        lag_games=lag_games,
        lag_workers=lag_workers,
        monitor_games=monitor_games,
        minimum_dwell_minutes=minimum_dwell_minutes,
        final_stage_dwell_minutes=final_stage_dwell_minutes,
        plateau_expected_score_threshold=plateau_expected_score_threshold,
        plateau_confirmations_required=plateau_confirmations_required,
        run_root=run_root,
        experiment_name=experiment_name,
        resume_run=resume_run,
        run_forever_at_max_tier=run_forever_at_max_tier,
        seed=seed,
        plan_only=plan_only,
        console_override=console,
    )
    result = runner.run()
    console.print(result)


@app.command("maintain-auto")
def maintain_auto(
    game: str | None = typer.Argument(
        None,
        help="Game name to train. Omit only when resuming an existing auto-curriculum run.",
    ),
    max_tier: str = typer.Option(
        "XLarge", help="Maximum tier to reach before final-stage training."
    ),
    max_start_tier: str = typer.Option(
        "Medium",
        help="Maximum tier allowed at curriculum start before later promotions.",
    ),
    max_wall_clock_minutes: float | None = typer.Option(
        None,
        min=1.0,
        help="Optional total wall-clock budget for the full curriculum run.",
    ),
    chunk_minutes: float = typer.Option(
        60.0,
        min=1.0,
        help="Wall-clock minutes per stage chunk before checking the curriculum controller.",
    ),
    iterations_per_chunk: int = typer.Option(
        100_000,
        min=1,
        help="Upper bound on learner iterations for each chunk.",
    ),
    probe_rollouts: int = typer.Option(
        256,
        min=32,
        help="Probe rollouts used to choose the starting tier.",
    ),
    probe_max_moves: int = typer.Option(
        200,
        min=1,
        help="Probe move cap.",
    ),
    training_device: str = typer.Option("mps", help="Learner device."),
    search_device: str = typer.Option("mps", help="Self-play device."),
    self_play_workers: int = typer.Option(
        16,
        min=1,
        help="Concurrent self-play/search actor workers.",
    ),
    lag_games: int = typer.Option(
        16,
        min=1,
        help="Arena games for curriculum lag checks.",
    ),
    lag_workers: int = typer.Option(
        16,
        min=1,
        help="Workers for curriculum lag checks.",
    ),
    monitor_games: int = typer.Option(
        8,
        min=1,
        help="Games per external monitoring evaluation.",
    ),
    minimum_dwell_minutes: float = typer.Option(
        20.0,
        min=0.0,
        help="Minimum minutes to spend in non-final tiers before promotion checks.",
    ),
    final_stage_dwell_minutes: float = typer.Option(
        240.0,
        min=0.0,
        help="Minimum minutes to spend in the final tier before stop checks.",
    ),
    plateau_expected_score_threshold: float = typer.Option(
        0.60,
        min=0.0,
        max=1.0,
        help="Expected-score ceiling used to declare a curriculum plateau.",
    ),
    plateau_confirmations_required: int = typer.Option(
        3,
        min=1,
        help="Number of consecutive plateau checks required before promote/stop.",
    ),
    run_root: Path = AUTO_RUN_ROOT_OPTION,
    experiment_name: str | None = typer.Option(
        None,
        help="Optional parent run name prefix.",
    ),
    resume_run: Path | None = AUTO_RESUME_RUN_OPTION,
    run_forever_at_max_tier: bool = typer.Option(
        False,
        "--run-forever-at-max-tier/--stop-on-final-plateau",
        help="Keep chunking indefinitely at the final tier instead of stopping on plateau.",
    ),
    seed: int = typer.Option(7, help="RNG seed for probe, training, and curriculum checks."),
    poll_seconds: float = typer.Option(
        30.0,
        min=1.0,
        help="Polling interval for the external evaluation watcher.",
    ),
    force_full_monitors: bool = typer.Option(
        False,
        "--force-full-monitors/--respect-monitor-intervals",
        help=(
            "Run the full evaluation monitor suite for "
            "every checkpoint instead of respecting intervals."
        ),
    ),
    include_current_chunk: bool = typer.Option(
        False,
        "--include-current-chunk/--completed-chunks-only",
        help="Allow the external evaluator to inspect snapshots from the chunk currently training.",
    ),
    evaluation_device: str | None = typer.Option(
        None,
        help="Optional override for the external evaluation device.",
    ),
    plan_only: bool = typer.Option(
        False,
        help="Create the parent run and curriculum plan without starting training.",
    ),
) -> None:
    runner = _resolve_auto_curriculum_runner(
        game=game,
        max_tier=max_tier,
        max_start_tier=max_start_tier,
        max_wall_clock_minutes=max_wall_clock_minutes,
        chunk_minutes=chunk_minutes,
        iterations_per_chunk=iterations_per_chunk,
        probe_rollouts=probe_rollouts,
        probe_max_moves=probe_max_moves,
        training_device=training_device,
        search_device=search_device,
        self_play_workers=self_play_workers,
        lag_games=lag_games,
        lag_workers=lag_workers,
        monitor_games=monitor_games,
        minimum_dwell_minutes=minimum_dwell_minutes,
        final_stage_dwell_minutes=final_stage_dwell_minutes,
        plateau_expected_score_threshold=plateau_expected_score_threshold,
        plateau_confirmations_required=plateau_confirmations_required,
        run_root=run_root,
        experiment_name=experiment_name,
        resume_run=resume_run,
        run_forever_at_max_tier=run_forever_at_max_tier,
        seed=seed,
        plan_only=plan_only,
        console_override=console,
    )
    if runner.settings().plan_only or runner.manifest.get("status") == "completed":
        console.print(runner.run())
        return

    watcher_thread, watcher_state = _start_auto_eval_watcher(
        runner.run_dir,
        poll_seconds=poll_seconds,
        force_full_monitors=force_full_monitors,
        include_current_chunk=include_current_chunk,
        evaluation_device=evaluation_device,
        console_override=console,
    )
    result: dict[str, Any] | None = None
    runner_error: BaseException | None = None
    try:
        result = runner.run()
    except BaseException as exc:
        runner_error = exc
    finally:
        watcher_thread.join()

    watcher_error = watcher_state.get("error")
    if runner_error is not None:
        raise runner_error
    if watcher_error is not None:
        raise watcher_error

    console.print(
        {
            **(result or {}),
            "evaluation_status": (
                None
                if watcher_state.get("result") is None
                else watcher_state["result"].get("status")
            ),
            "last_completed_evaluation_iteration": (
                None
                if watcher_state.get("result") is None
                else watcher_state["result"].get("last_completed_iteration")
            ),
        }
    )


@app.command("watch-auto-eval")
def watch_auto_eval(
    run: Path = WATCH_AUTO_EVAL_RUN_ARGUMENT,
    poll_seconds: float = typer.Option(
        30.0,
        min=1.0,
        help="Polling interval while waiting for a new checkpoint snapshot.",
    ),
    once: bool = typer.Option(
        False,
        help="Evaluate at most one pending checkpoint and exit.",
    ),
    force_full_monitors: bool = typer.Option(
        False,
        "--force-full-monitors/--respect-monitor-intervals",
        help="Run the full evaluation monitor suite for each selected checkpoint.",
    ),
    include_current_chunk: bool = typer.Option(
        False,
        "--include-current-chunk/--completed-chunks-only",
        help="Allow the watcher to inspect snapshots from the chunk currently training.",
    ),
    evaluation_device: str | None = typer.Option(
        None,
        help="Optional override for the external evaluation device.",
    ),
) -> None:
    result = watch_curriculum_evaluation(
        run,
        poll_seconds=poll_seconds,
        once=once,
        force_full_monitors=force_full_monitors,
        include_current_chunk=include_current_chunk,
        evaluation_device=evaluation_device,
        console=console,
    )
    console.print(result)


@app.command()
def play(
    config: Path = CONFIG_OPTION,
    checkpoint: Path = CHECKPOINT_OPTION,
    human: str | None = HUMAN_OPTION,
) -> None:
    experiment_config = load_experiment_config(config)
    game = create_game(experiment_config.game)
    device = resolve_torch_device(experiment_config.training.device)
    model = BoardGameNetwork(
        game.observation_shape,
        game.action_size,
        experiment_config.model,
    ).to(device)
    load_checkpoint(checkpoint, model, map_location=device)
    state = game.initial_state()
    evaluator = TorchPolicyValueEvaluator(game, model, device)
    if human is None or not human.strip():
        human_player = game.default_human_player
    elif human.strip().lower() == "none":
        human_player = None
    else:
        try:
            human_player = game.parse_player(human)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    rng = np.random.default_rng(experiment_config.seed)

    console.print(game.render(state))
    move_index = 0
    while (
        not game.is_terminal(state) and move_index < experiment_config.self_play.max_moves_per_game
    ):
        active_player = game.current_player(state)
        console.print(f"Move {move_index} - {game.player_name(active_player)} to move")
        if human_player == active_player:
            legal_actions = game.legal_actions(state)
            console.print(
                "Legal moves:",
                ", ".join(game.action_to_string(state, action) for action in legal_actions),
            )
            raw = typer.prompt("Enter move")
            action = game.parse_action(state, raw)
        else:
            search = MCTS(game, evaluator, experiment_config.mcts, rng).search(
                state,
                temperature=0.0,
                add_exploration_noise=False,
            )
            action = search.action
            console.print(f"AI plays {game.action_to_string(state, action)}")
            top_actions = ", ".join(
                f"{game.action_to_string(state, candidate)}={probability:.2f}"
                for candidate, probability in search.top_actions(5)
            )
            console.print(f"Top search moves: {top_actions}")
        state = game.next_state(state, action)
        console.print(game.render(state))
        move_index += 1

    if game.is_terminal(state):
        value_for_player_zero = game.terminal_value(state, 0)
        if value_for_player_zero > 0:
            console.print(f"{game.player_name(0)} wins.")
        elif value_for_player_zero < 0:
            console.print(f"{game.player_name(1)} wins.")
        else:
            console.print("Draw.")
    else:
        console.print("Game truncated at move limit; treated as draw.")


@app.command()
def replay(
    record: Path = RECORD_ARGUMENT,
    auto: bool = AUTO_OPTION,
    delay: float = DELAY_OPTION,
) -> None:
    import time

    payload = load_record(record)
    positions = payload["positions"]
    moves = payload["moves"]
    player_names = payload.get("game_metadata", {}).get("player_names", ["player 1", "player 2"])
    console.print(
        f"Replay: {payload['game']} winner={payload['winner']} truncated={payload['truncated']}"
    )
    for index, position in enumerate(positions):
        if index == 0:
            console.print("[bold]Initial position[/bold]")
        else:
            move = moves[index - 1]
            console.print(
                f"[bold]Move {move['move_index']}[/bold] "
                f"{player_names[move['player']]} "
                f"{move['action_label']} root_value={move['root_value']:.3f}"
            )
        console.print(position["rendered"])
        if index < len(positions) - 1:
            if auto:
                time.sleep(delay)
            else:
                typer.prompt("Press enter for next move", default="", show_default=False)


@app.command()
def example(
    name: str = typer.Argument("lanterns-offline", help="The bundled design to print."),
    list_names: bool = typer.Option(False, "--list", help="List the available designs."),
) -> None:
    """Write a Markdown example to stdout, e.g. selfplay example > design.md."""
    from selfplay.studio.api import EXAMPLES

    designs = {path.stem: path for path in sorted(EXAMPLES.glob("*.md"))}
    if list_names:
        typer.echo("\n".join(designs))
        return
    if name not in designs:
        raise typer.BadParameter(f"Choose one of {', '.join(designs)}.")
    typer.echo(designs[name].read_bytes(), nl=False)


@app.command()
def review(
    markdown: Path = MARKDOWN_ARGUMENT,
    root: Path = ROOT_OPTION,
    use_chatgpt: bool = typer.Option(
        False,
        "--use-chatgpt",
        help="Send this prose and instructions to your connected plan for one review only.",
    ),
) -> None:
    """Check a design for gaps or contradictions without starting training. Print JSON."""
    import json

    from selfplay.studio.chatgpt import ChatGPT, PlanError
    from selfplay.studio.design import MAX_BYTES, inspect_design
    from selfplay.studio.review import review_document

    try:
        if markdown.stat().st_size > MAX_BYTES:
            raise ValueError("Choose a Markdown file up to 64 KiB.")
        text = markdown.read_bytes().decode("utf-8-sig")
        info = inspect_design(text, root)
        result = review_document(text, info, account=ChatGPT() if use_chatgpt else None)
    except (ValueError, OSError, PlanError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(dict(digest=info.digest, method=info.method, **result), indent=2))


@app.command()
def design(
    markdown: Path = MARKDOWN_ARGUMENT,
    root: Path = ROOT_OPTION,
    profile: str = typer.Option(
        "preview", help="preview, extended (2 hours) or curriculum (through plateau)."
    ),
    max_minutes: float | None = typer.Option(
        None, help="Override the training time budget for a staged run."
    ),
    max_tier: str | None = typer.Option(
        None, help="Override the ceiling for a staged run, Nano through XXLarge."
    ),
    evaluation_games: int | None = typer.Option(
        None, help="Override the number of final Bushnell games."
    ),
    reference: Path | None = DESIGN_REFERENCE_OPTION,
    device: str = typer.Option("auto", help="Training on auto, gpu, mps, cuda, cuda:N or cpu."),
    search_device: str = typer.Option(
        "same", help="Device for search, defaults to training device."
    ),
    use_chatgpt: bool = typer.Option(
        False,
        "--use-chatgpt",
        help=(
            "Approve a build on your ChatGPT plan. Up to "
            "two requests by default, five with --agent."
        ),
    ),
    agent: bool = typer.Option(
        False,
        "--agent",
        help=(
            "With --use-chatgpt, predict test positions, play "
            "them locally and review the engine before training."
        ),
    ),
    compare_with: str | None = typer.Option(
        None,
        "--compare-with",
        help="Show this fresh run alongside a completed local run ID in Studio.",
    ),
    prompt: bool = typer.Option(
        False, "--prompt", help="Print a prompt for use in your own coding session, then exit."
    ),
    seed: int = typer.Option(
        7, min=0, max=2**31 - 1, help="Base seed for training and evaluation."
    ),
) -> None:
    """Train and evaluate a Markdown game design. Print the Bushnell summary as JSON."""
    from selfplay.studio.chatgpt import PlanError
    from selfplay.studio.design import MAX_BYTES, handoff
    from selfplay.studio.jobs import create
    from selfplay.studio.review import NeedsRulingError

    try:
        if markdown.stat().st_size > MAX_BYTES:
            raise ValueError("Choose a Markdown file up to 64 KiB.")
        text = markdown.read_bytes().decode("utf-8-sig")
        if prompt:
            typer.echo(handoff(text).encode("utf-8"))
            return
        path = create(
            root,
            text,
            profile,
            reference,
            device=device,
            search_device=search_device,
            use_chatgpt=use_chatgpt,
            build_mode="agent" if agent else "direct",
            compare_with=compare_with,
            max_minutes=max_minutes,
            max_tier=max_tier,
            evaluation_games=evaluation_games,
            seed=seed,
        )
    except NeedsRulingError as exc:
        _show_questions(exc.review)
    except (ValueError, OSError, PlanError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _execute_design(path)


@app.command()
def retest(
    job: str = typer.Argument(..., help="ID of a completed local Studio run."),
    root: Path = ROOT_OPTION,
    games: int | None = typer.Option(None, min=1, max=10_000, help="Number of evaluation games."),
    simulations: int | None = typer.Option(
        None, min=2, max=4096, help="Simulations per move in the new evaluation."
    ),
    opening_moves: int | None = typer.Option(
        None,
        min=0,
        max=10_000,
        help="Sample this many opening decisions. Zero always picks a leader.",
    ),
    seed: int | None = typer.Option(
        None, min=0, max=2_147_483_647, help="Defaults to the selected run's evaluation seed."
    ),
    device: str = typer.Option("auto", help="Search on auto, gpu, mps, cuda, cuda:N or cpu."),
) -> None:
    """Play more games with a saved model. Keep its original results and print new metrics."""
    from filelock import Timeout

    from selfplay.studio.jobs import BusyError
    from selfplay.studio.retest import create

    try:
        path = create(
            root,
            job,
            evaluation_games=games,
            simulations=simulations,
            seed=seed,
            opening_moves=opening_moves,
            search_device=device,
        )
    except (Timeout, BusyError) as exc:
        raise typer.BadParameter("Wait for the active run to finish or stop it first.") from exc
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _execute_design(path)


@app.command("resume-design")
def resume_design(job: str, root: Path = ROOT_OPTION) -> None:
    """Continue an interrupted curriculum from its saved weights, replay and optimizer."""
    from selfplay.studio.jobs import Jobs, prepare_resume

    try:
        path = Jobs(root).folder(job)
        prepare_resume(root, path)
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    _execute_design(path)


def _show_questions(review: dict) -> None:
    import json

    typer.echo("Answer the rule questions in the Markdown and submit the revised design.", err=True)
    typer.echo(json.dumps({"status": "needs_input", "review": review}, indent=2))
    raise typer.Exit(2)


def _execute_design(path: Path) -> None:
    import json

    from selfplay.studio.jobs import load
    from selfplay.studio.predictions import score_warning
    from selfplay.studio.worker import execute

    typer.echo(f"Run directory: {path}", err=True)
    code = execute(path)
    if code:
        state = load(path / "status.json")
        if state["status"] == "needs_input":
            _show_questions(state["review"])
        typer.echo(state["detail"], err=True)
        raise typer.Exit(code)
    # Preserve the report's UTF-8 bytes when stdout uses a legacy code page.
    report = (path / "summary.json").read_bytes()
    if warning := score_warning(json.loads(report).get("prediction_check")):
        typer.echo(warning, err=True)
    typer.echo(report)


@app.command()
def devices(
    device: str = typer.Option("auto", help="Check auto, gpu, mps, cuda, cuda:N or cpu."),
) -> None:
    """List local hardware and test a training update and inference on the selected device."""
    import json

    from selfplay.studio.devices import diagnose

    try:
        result = diagnose(device, standalone=True)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, indent=2))


@app.command()
def studio(
    root: Path = ROOT_OPTION,
    port: int = STUDIO_PORT_OPTION,
    open_browser: bool = typer.Option(
        False, "--open/--no-open", help="Open Studio once it is listening."
    ),
    check_gpu: bool = typer.Option(
        False, "--check-gpu", help="Test GPU training and search, print JSON and exit."
    ),
) -> None:
    """Run the local Markdown workspace and API on this machine."""
    if check_gpu is True:
        return devices("gpu")

    import uvicorn

    from selfplay.studio.api import create_studio_app

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started and open_browser is True:
                import webbrowser

                url = f"http://127.0.0.1:{port}/"
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    config = uvicorn.Config(
        create_studio_app(root), host="127.0.0.1", port=port, proxy_headers=False, access_log=False
    )
    LocalServer(config).run()


@app.command()
def dashboard(
    root: Path = ROOT_OPTION,
    host: str = HOST_OPTION,
    port: int = PORT_OPTION,
) -> None:
    import uvicorn

    from selfplay.dashboard import create_dashboard_app

    app_instance = create_dashboard_app(root)
    uvicorn.run(app_instance, host=host, port=port, proxy_headers=False, access_log=False)


@app.command("play-app")
def play_app(
    root: Path = ROOT_OPTION,
    host: str = HOST_OPTION,
    port: int = PLAY_PORT_OPTION,
) -> None:
    import uvicorn

    from selfplay.play_app import create_play_app

    app_instance = create_play_app(root)
    uvicorn.run(app_instance, host=host, port=port)


@app.command("publish-best")
def publish_best(
    run: Path = PUBLISH_BEST_RUN_ARGUMENT,
    destination: Path | None = PUBLISH_BEST_DESTINATION_OPTION,
) -> None:
    destination = _option_or_none(destination)
    published = publish_best_checkpoint(
        run,
        destination=destination,
        workspace_dir=Path.cwd(),
    )
    console.print(
        {
            "run": str(run.resolve()),
            "checkpoint": str(published),
        }
    )


@app.command("gcp-train-auto")
def gcp_train_auto(
    game: str | None = typer.Argument(None, help="Game name to train remotely."),
    max_tier: str = typer.Option(
        "XLarge", help="Maximum tier to reach before final-stage training."
    ),
    max_start_tier: str = typer.Option(
        "Medium",
        help="Maximum tier allowed at curriculum start before later promotions.",
    ),
    max_wall_clock_minutes: float | None = typer.Option(
        None,
        min=1.0,
        help="Optional total wall-clock budget for the full curriculum run.",
    ),
    chunk_minutes: float = typer.Option(
        60.0,
        min=1.0,
        help="Wall-clock minutes per stage chunk before checking the curriculum controller.",
    ),
    iterations_per_chunk: int = typer.Option(
        100_000,
        min=1,
        help="Upper bound on learner iterations for each chunk.",
    ),
    probe_rollouts: int = typer.Option(
        256, min=32, help="Probe rollouts used to choose the starting tier."
    ),
    probe_max_moves: int = typer.Option(200, min=1, help="Probe move cap."),
    training_device: str = typer.Option("cuda:0", help="Learner device on the remote VM."),
    search_device: str = typer.Option(
        "cuda:1",
        help="Self-play and evaluation device on the remote VM.",
    ),
    lag_games: int = typer.Option(16, min=1, help="Arena games for curriculum lag checks."),
    lag_workers: int = typer.Option(4, min=1, help="Workers for curriculum lag checks."),
    minimum_dwell_minutes: float = typer.Option(
        20.0,
        min=0.0,
        help="Minimum minutes to spend in non-final tiers before promotion checks.",
    ),
    final_stage_dwell_minutes: float = typer.Option(
        240.0,
        min=0.0,
        help="Minimum minutes to spend in the final tier before stop checks.",
    ),
    plateau_expected_score_threshold: float = typer.Option(
        0.60,
        min=0.0,
        max=1.0,
        help="Expected-score ceiling used to declare a curriculum plateau.",
    ),
    plateau_confirmations_required: int = typer.Option(
        3,
        min=1,
        help="Number of consecutive plateau checks required before promote/stop.",
    ),
    resume_run: Path | None = GCP_AUTO_RESUME_RUN_OPTION,
    experiment_name: str | None = typer.Option(None, help="Optional parent run name prefix."),
    run_forever_at_max_tier: bool = typer.Option(
        False,
        "--run-forever-at-max-tier/--stop-on-final-plateau",
        help="Keep chunking indefinitely at the final tier instead of stopping on plateau.",
    ),
    seed: int = typer.Option(7, help="RNG seed for probe, training, and curriculum checks."),
    project: str | None = typer.Option(
        None, help="GCP project id. Defaults to the active gcloud project."
    ),
    bucket: str | None = typer.Option(
        None, help="Optional GCS bucket for workspace artifacts and mirrored runs."
    ),
    accelerator_type: str = typer.Option(
        "nvidia-l4",
        help="Accelerator type for the remote VM. Ignored when --gpu-count=0.",
    ),
    gpu_count: int = typer.Option(
        2,
        min=0,
        help="Number of GPUs to attach to the remote VM. Use 0 for a CPU-only run.",
    ),
    machine_type: str | None = typer.Option(
        None,
        help=(
            "Optional explicit machine type. Defaults to an L4 mapping for GPU runs "
            "or a compute-optimized CPU type for CPU-only runs."
        ),
    ),
    boot_disk_size_gb: int = typer.Option(100, min=20, help="Remote boot disk size in GB."),
    spot: bool = typer.Option(
        True,
        "--spot/--on-demand-only",
        help="Prefer Spot capacity first, then fall back to on-demand if needed.",
    ),
    sync_interval_seconds: int = typer.Option(
        30,
        min=5,
        help="How often the remote VM syncs runs and checkpoints back to GCS.",
    ),
) -> None:
    resolved_project = _resolve_gcloud_project(project)
    workspace = default_workspace_spec(
        project=resolved_project,
        workspace_dir=Path.cwd(),
        bucket=bucket,
    )
    resume_run = _option_or_none(resume_run)
    if resume_run is None and game is None:
        raise typer.BadParameter("Provide a game name or use --resume-run.", param_hint="game")
    result = provision_remote_train_auto(
        workspace=workspace,
        game=game,
        resume_run=resume_run,
        max_tier=max_tier,
        max_start_tier=max_start_tier,
        chunk_minutes=chunk_minutes,
        iterations_per_chunk=iterations_per_chunk,
        probe_rollouts=probe_rollouts,
        probe_max_moves=probe_max_moves,
        training_device=training_device,
        search_device=search_device,
        lag_games=lag_games,
        lag_workers=lag_workers,
        experiment_name=experiment_name,
        run_forever_at_max_tier=run_forever_at_max_tier,
        seed=seed,
        max_wall_clock_minutes=max_wall_clock_minutes,
        minimum_dwell_minutes=minimum_dwell_minutes,
        final_stage_dwell_minutes=final_stage_dwell_minutes,
        plateau_expected_score_threshold=plateau_expected_score_threshold,
        plateau_confirmations_required=plateau_confirmations_required,
        accelerator_type=accelerator_type,
        gpu_count=gpu_count,
        machine_type=machine_type,
        spot=spot,
        sync_interval_seconds=sync_interval_seconds,
        boot_disk_size_gb=boot_disk_size_gb,
    )
    console.print(
        {
            "project": resolved_project,
            "bucket": workspace.bucket,
            "instance_name": result.instance_name,
            "zone": result.zone,
            "provisioning_model": result.provisioning_model,
            "archive_uri": result.archive_uri,
            "mirror_root": str(workspace.mirror_root),
            "resume_run": None
            if resume_run is None
            else resolve_remote_run_target(workspace, resume_run),
        }
    )


@app.command("gcp-maintain-auto")
def gcp_maintain_auto(
    game: str | None = typer.Argument(None, help="Game name to train remotely."),
    max_tier: str = typer.Option(
        "XLarge", help="Maximum tier to reach before final-stage training."
    ),
    max_start_tier: str = typer.Option(
        "Medium",
        help="Maximum tier allowed at curriculum start before later promotions.",
    ),
    max_wall_clock_minutes: float | None = typer.Option(
        None,
        min=1.0,
        help="Optional total wall-clock budget for the full curriculum run.",
    ),
    chunk_minutes: float = typer.Option(
        60.0,
        min=1.0,
        help="Wall-clock minutes per stage chunk before checking the curriculum controller.",
    ),
    iterations_per_chunk: int = typer.Option(
        100_000,
        min=1,
        help="Upper bound on learner iterations for each chunk.",
    ),
    probe_rollouts: int = typer.Option(
        256, min=32, help="Probe rollouts used to choose the starting tier."
    ),
    probe_max_moves: int = typer.Option(200, min=1, help="Probe move cap."),
    training_device: str = typer.Option("cuda:0", help="Learner device on the remote VM."),
    search_device: str = typer.Option(
        "cuda:1",
        help="Self-play and evaluation device on the remote VM.",
    ),
    lag_games: int = typer.Option(16, min=1, help="Arena games for curriculum lag checks."),
    lag_workers: int = typer.Option(4, min=1, help="Workers for curriculum lag checks."),
    minimum_dwell_minutes: float = typer.Option(
        20.0,
        min=0.0,
        help="Minimum minutes to spend in non-final tiers before promotion checks.",
    ),
    final_stage_dwell_minutes: float = typer.Option(
        240.0,
        min=0.0,
        help="Minimum minutes to spend in the final tier before stop checks.",
    ),
    plateau_expected_score_threshold: float = typer.Option(
        0.60,
        min=0.0,
        max=1.0,
        help="Expected-score ceiling used to declare a curriculum plateau.",
    ),
    plateau_confirmations_required: int = typer.Option(
        3,
        min=1,
        help="Number of consecutive plateau checks required before promote/stop.",
    ),
    resume_run: Path | None = GCP_AUTO_RESUME_RUN_OPTION,
    experiment_name: str | None = typer.Option(None, help="Optional parent run name prefix."),
    run_forever_at_max_tier: bool = typer.Option(
        False,
        "--run-forever-at-max-tier/--stop-on-final-plateau",
        help="Keep chunking indefinitely at the final tier instead of stopping on plateau.",
    ),
    seed: int = typer.Option(7, help="RNG seed for probe, training, and curriculum checks."),
    project: str | None = typer.Option(
        None, help="GCP project id. Defaults to the active gcloud project."
    ),
    bucket: str | None = typer.Option(
        None, help="Optional GCS bucket for workspace artifacts and mirrored runs."
    ),
    accelerator_type: str = typer.Option(
        "nvidia-l4",
        help="Accelerator type for the remote VM. Ignored when --gpu-count=0.",
    ),
    gpu_count: int = typer.Option(
        2,
        min=0,
        help="Number of GPUs to attach to the remote VM. Use 0 for a CPU-only run.",
    ),
    machine_type: str | None = typer.Option(
        None,
        help=(
            "Optional explicit machine type. Defaults to an L4 mapping for GPU runs "
            "or a compute-optimized CPU type for CPU-only runs."
        ),
    ),
    boot_disk_size_gb: int = typer.Option(100, min=20, help="Remote boot disk size in GB."),
    spot: bool = typer.Option(
        True,
        "--spot/--on-demand-only",
        help="Prefer Spot capacity first, then fall back to on-demand if needed.",
    ),
    sync_interval_seconds: int = typer.Option(
        30,
        min=5,
        help="How often the remote VM syncs runs and checkpoints back to GCS.",
    ),
    poll_seconds: int = typer.Option(
        30,
        min=5,
        help="How often the local babysitter checks mirrored status and relaunches if needed.",
    ),
    fetch_best_on_complete: bool = typer.Option(
        True,
        "--fetch-best-on-complete/--no-fetch-best-on-complete",
        help="Copy the best mirrored checkpoint into the local checkpoints/remote-best directory.",
    ),
    destination: Path | None = GCP_MAINTAIN_AUTO_DESTINATION_OPTION,
    max_launch_attempts: int | None = typer.Option(
        None,
        min=1,
        help="Optional cap on how many remote launch attempts the babysitter may make.",
    ),
) -> None:
    resolved_project = _resolve_gcloud_project(project)
    workspace = default_workspace_spec(
        project=resolved_project,
        workspace_dir=Path.cwd(),
        bucket=bucket,
    )
    resume_run = _option_or_none(resume_run)
    destination = _option_or_none(destination)
    if resume_run is None and game is None:
        raise typer.BadParameter("Provide a game name or use --resume-run.", param_hint="game")
    result = maintain_remote_train_auto(
        workspace=workspace,
        game=game,
        resume_run=resume_run,
        max_tier=max_tier,
        max_start_tier=max_start_tier,
        chunk_minutes=chunk_minutes,
        iterations_per_chunk=iterations_per_chunk,
        probe_rollouts=probe_rollouts,
        probe_max_moves=probe_max_moves,
        training_device=training_device,
        search_device=search_device,
        lag_games=lag_games,
        lag_workers=lag_workers,
        experiment_name=experiment_name,
        run_forever_at_max_tier=run_forever_at_max_tier,
        seed=seed,
        max_wall_clock_minutes=max_wall_clock_minutes,
        minimum_dwell_minutes=minimum_dwell_minutes,
        final_stage_dwell_minutes=final_stage_dwell_minutes,
        plateau_expected_score_threshold=plateau_expected_score_threshold,
        plateau_confirmations_required=plateau_confirmations_required,
        accelerator_type=accelerator_type,
        gpu_count=gpu_count,
        machine_type=machine_type,
        spot=spot,
        sync_interval_seconds=sync_interval_seconds,
        boot_disk_size_gb=boot_disk_size_gb,
        poll_seconds=poll_seconds,
        fetch_best_on_complete=fetch_best_on_complete,
        destination=destination,
        max_launch_attempts=max_launch_attempts,
        status_callback=lambda message: console.print(f"[cyan]{message}[/cyan]"),
    )
    console.print(
        {
            "project": resolved_project,
            "bucket": workspace.bucket,
            "run_id": result.run_id,
            "status": result.status,
            "launches": result.launches,
            "mirror_root": str(result.mirror_root),
            "best_checkpoint": None
            if result.best_checkpoint is None
            else str(result.best_checkpoint),
        }
    )


@app.command("gcp-sync")
def gcp_sync(
    project: str | None = typer.Option(
        None, help="GCP project id. Defaults to the active gcloud project."
    ),
    bucket: str | None = typer.Option(None, help="Optional GCS bucket override."),
) -> None:
    resolved_project = _resolve_gcloud_project(project)
    workspace = default_workspace_spec(
        project=resolved_project,
        workspace_dir=Path.cwd(),
        bucket=bucket,
    )
    sync_workspace(workspace)
    console.print(
        {
            "project": resolved_project,
            "bucket": workspace.bucket,
            "mirror_root": str(workspace.mirror_root),
            "latest_run_id": latest_run_id(workspace),
        }
    )


@app.command("gcp-dashboard")
def gcp_dashboard(
    project: str | None = typer.Option(
        None, help="GCP project id. Defaults to the active gcloud project."
    ),
    bucket: str | None = typer.Option(None, help="Optional GCS bucket override."),
    host: str = HOST_OPTION,
    port: int = PORT_OPTION,
    poll_seconds: int = typer.Option(30, min=5, help="Bucket mirror refresh interval."),
) -> None:
    resolved_project = _resolve_gcloud_project(project)
    workspace = default_workspace_spec(
        project=resolved_project,
        workspace_dir=Path.cwd(),
        bucket=bucket,
    )
    sync_workspace(workspace)
    start_sync_thread(workspace, poll_seconds=poll_seconds)
    import uvicorn

    from selfplay.dashboard import create_dashboard_app

    app_instance = create_dashboard_app(workspace.mirror_root / "runs")
    uvicorn.run(app_instance, host=host, port=port)


@app.command("gcp-fetch-best")
def gcp_fetch_best(
    run_id: str | None = typer.Option(
        None, help="Run id to fetch from. Defaults to the most recent mirrored run."
    ),
    destination: Path | None = GCP_FETCH_BEST_DESTINATION_OPTION,
    project: str | None = typer.Option(
        None, help="GCP project id. Defaults to the active gcloud project."
    ),
    bucket: str | None = typer.Option(None, help="Optional GCS bucket override."),
    sync_first: bool = typer.Option(
        True, "--sync-first/--no-sync-first", help="Mirror from GCS before copying."
    ),
) -> None:
    resolved_project = _resolve_gcloud_project(project)
    workspace = default_workspace_spec(
        project=resolved_project,
        workspace_dir=Path.cwd(),
        bucket=bucket,
    )
    if sync_first:
        sync_workspace(workspace)
    copied = copy_best_checkpoint(
        workspace,
        run_id=run_id,
        destination=destination,
    )
    console.print(
        {
            "project": resolved_project,
            "bucket": workspace.bucket,
            "run_id": run_id or latest_run_id(workspace),
            "checkpoint": str(copied),
        }
    )


@app.command()
def bushnell(
    checkpoint: Path = BUSHNELL_CHECKPOINT_OPTION,
    output_dir: Path = BUSHNELL_OUTPUT_DIR_OPTION,
    games: int = typer.Option(1000, min=1, help="Number of self-play games to generate."),
    workers: int = typer.Option(1, min=1, help="Concurrent game workers."),
    device: str = typer.Option("auto", help="Inference device."),
    game: str | None = typer.Option(None, help="Override game name when checkpoint lacks config."),
    opening_moves: int | None = typer.Option(
        None,
        min=0,
        help="Override opening plies sampled at temperature 1.0.",
    ),
    max_moves: int | None = typer.Option(None, min=1, help="Override per-game move cap."),
    simulations: int | None = typer.Option(
        None,
        min=1,
        help="Override MCTS simulations per move.",
    ),
    c_puct: float | None = typer.Option(None, min=0.0, help="Override MCTS exploration constant."),
    progress_interval: int = typer.Option(
        10,
        min=1,
        help="Print progress after this many completed games.",
    ),
    seed: int = typer.Option(7, help="Base RNG seed for self-play generation."),
) -> None:
    def report_progress(payload: dict[str, float]) -> None:
        console.print(
            "[dim]Bushnell "
            f"{int(payload['games_completed'])}/{games} games "
            f"elapsed={payload['elapsed_seconds']:.1f}s "
            f"avg_len={payload['Average_Game_Length']:.1f} "
            f"width={payload['Average_Effective_Branching_Factor']:.3f} "
            f"vol={payload['Average_Value_Volatility']:.3f} "
            f"decisive={payload['Average_Decisiveness_Percentage']:.3f} "
            f"leff={payload['Mean_Effective_Game_Length']:.1f} "
            f"volume={payload['Mean_Effective_Decision_Volume']:.3f} "
            f"stakes={payload['Mean_Stakes']:.3f} "
            f"tension={payload['Mean_Tension']:.3f}[/dim]"
        )

    payload = run_bushnell_checkpoint_evaluation(
        checkpoint_path=checkpoint,
        output_dir=output_dir,
        settings=BushnellRunSettings(
            games=games,
            opening_moves=opening_moves,
            max_moves=max_moves,
            seed=seed,
            workers=workers,
            progress_interval=progress_interval,
        ),
        device=device,
        game=game,
        simulations=simulations,
        c_puct=c_puct,
        progress_callback=report_progress,
    )
    console.print_json(data=payload)


@app.command()
def arena(
    checkpoint_a: Path = BUSHNELL_CHECKPOINT_OPTION,
    checkpoint_b: Path | None = ARENA_CHECKPOINT_B_OPTION,
    games: int = typer.Option(64, min=1, help="Number of evaluation games."),
    workers: int = typer.Option(4, min=1, help="Concurrent search workers."),
    device: str = typer.Option("auto", help="Evaluation device."),
    seed: int = typer.Option(7, help="Arena RNG seed."),
    random_opening_moves: int | None = typer.Option(
        None,
        min=0,
        help="Override random opening plies before search starts.",
    ),
    max_moves: int | None = typer.Option(
        None,
        min=1,
        help="Override per-game move cap.",
    ),
    temperature: float | None = typer.Option(
        None,
        help="Override evaluation temperature.",
    ),
    simulations: int | None = typer.Option(
        None,
        min=1,
        help="Override MCTS simulations per move.",
    ),
    c_puct: float | None = typer.Option(
        None,
        min=0.0,
        help="Override MCTS exploration constant.",
    ),
    output: Path | None = OUTPUT_OPTION,
) -> None:
    loaded_a = load_checkpoint_bundle(checkpoint_a, device)
    loaded_b = load_checkpoint_bundle(checkpoint_b, device) if checkpoint_b is not None else None
    payload = run_checkpoint_match(
        loaded_a,
        loaded_b,
        ArenaSettings(
            games=games,
            workers=workers,
            seed=seed,
            device=device,
            random_opening_moves=random_opening_moves,
            max_moves_per_game=max_moves,
            temperature=temperature,
            simulations=simulations,
            c_puct=c_puct,
        ),
        prefix="checkpoint_a_vs_checkpoint_b" if loaded_b is not None else "checkpoint_a_vs_random",
    )
    text = to_pretty_json(payload)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    console.print_json(text)


@app.command()
def probe(
    game: str | None = typer.Argument(
        None, help="Game name to probe. Omit with --compare-methods to probe all games."
    ),
    rollouts: int = typer.Option(2000, min=100, help="Number of random rollouts."),
    max_moves: int = typer.Option(1000, min=1, help="Per-rollout move cap."),
    seed: int = typer.Option(42, help="RNG seed."),
    strategy: str = typer.Option("max_seven", help="Tiering strategy to use."),
    compare_methods: bool = typer.Option(
        False, "--compare-methods", help="Print a comparison table across all tiering strategies."
    ),
) -> None:
    """Characterise a game's complexity via random rollouts."""
    if strategy not in STRATEGIES:
        raise typer.BadParameter(
            f"Unknown strategy '{strategy}'. Options: {', '.join(STRATEGIES)}",
            param_hint="--strategy",
        )

    available = registered_games()

    if compare_methods:
        # Probe all games (or just the named one) and show a comparison table.
        games_to_probe = [game] if game else list(available)
        for gname in games_to_probe:
            if gname not in available:
                raise typer.BadParameter(
                    f"Unknown game '{gname}'. Available: {', '.join(available)}",
                    param_hint="game",
                )

        console.print(f"\n[bold]Tiering strategy comparison[/bold] ({rollouts} rollouts each)\n")

        # Header: 9 + 3*(2+7) + 4*9 + 3*2 = 9+27+36+6 = 78 chars
        col_game = 9
        col_m = 7  # metric columns
        col_s = 9  # strategy columns
        hdr = (
            f"{'Game':<{col_game}}  {'BF':>{col_m}}  {'GL':>{col_m}}"
            f"  {'log10SS':>{col_m}}  " + "  ".join(f"{s:<{col_s}}" for s in STRATEGIES)
        )
        console.print(hdr)
        console.print("-" * len(hdr))

        for gname in games_to_probe:
            g = create_game(gname)
            r = GameProbe(g, rollouts=rollouts, max_moves=max_moves, seed=seed).run()
            tiers = {
                s: tier_for(r.avg_branching_factor, r.avg_game_length, r.log10_state_space, s)
                for s in STRATEGIES
            }
            row = (
                f"{gname:<{col_game}}  "
                f"{r.avg_branching_factor:>{col_m}.1f}  "
                f"{r.avg_game_length:>{col_m}.1f}  "
                f"{r.log10_state_space:>{col_m}.1f}  "
                + "  ".join(f"{tiers[s]:<{col_s}}" for s in STRATEGIES)
            )
            console.print(row)

        console.print("\nStrategies:")
        for name, desc in STRATEGIES.items():
            marker = " [default]" if name == "max_seven" else ""
            console.print(f"  {name:<12}  {desc}{marker}")
        return

    if game is None:
        raise typer.BadParameter(
            "Provide a game name, or use --compare-methods to probe all games."
        )
    if game not in available:
        raise typer.BadParameter(
            f"Unknown game '{game}'. Available: {', '.join(available)}",
            param_hint="game",
        )

    g = create_game(game)
    result = GameProbe(
        g,
        rollouts=rollouts,
        max_moves=max_moves,
        seed=seed,
        strategy=strategy,
    ).run()

    console.print(f"\n[bold]Game probe: {result.game_name}[/bold]")
    console.print(f"  Rollouts:              {result.num_rollouts}")
    console.print(f"  Move cap:              {max_moves}")
    console.print(f"  Avg branching factor:  {result.avg_branching_factor:.2f}")
    console.print(f"  Avg game length:       {result.avg_game_length:.1f} moves")
    console.print(f"  Draw rate:             {result.draw_rate:.1%}")
    console.print(f"  Truncation rate:       {result.truncation_rate:.1%}")
    console.print(f"  log10(state space):    {result.log10_state_space:.1f}")
    console.print(f"\n  [green]Recommended tier:      {result.recommended_tier}[/green]")
    console.print(f"  Recommended Dirichlet alpha: {result.recommended_dirichlet_alpha:.4f}")
    if result.truncation_rate > 0.0:
        console.print(
            "  [yellow]Warning:[/yellow] probe hit the move cap in some rollouts; "
            "increase --max-moves if this game has long lines."
        )


@app.command()
def sweep(
    game: str = typer.Argument(..., help="Game name to sweep (e.g. tictactoe, connect4)."),
    tiers: str | None = typer.Option(
        None,
        help=(
            "Comma-separated tiers, e.g. 'nano,micro,small,medium'. "
            "Defaults to Nano through the probe-recommended tier."
        ),
    ),
    iterations: int = typer.Option(100, min=1, help="Training iterations per tier."),
    rollouts: int = typer.Option(2000, min=100, help="Probe rollouts before building configs."),
    probe_max_moves: int = typer.Option(1000, min=1, help="Per-rollout move cap for the probe."),
    device: str = typer.Option("auto", help="Training/self-play device."),
    config_dir: Path = SWEEP_CONFIG_DIR_OPTION,
    run_root: str = typer.Option("runs/sweeps", help="Root directory for training run outputs."),
    checkpoint_root: str = typer.Option(
        "checkpoints/sweeps",
        help="Root directory for per-tier checkpoint aliases.",
    ),
    continue_from_checkpoint: Path | None = SWEEP_CONTINUE_FROM_CHECKPOINT_OPTION,
    carry_forward: bool = typer.Option(
        True,
        "--carry-forward/--independent",
        help="Carry forward weights and replay buffer from each completed tier to the next.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Generate and print configs without running training."
    ),
    seed: int = typer.Option(7, help="RNG seed for probe and training."),
) -> None:
    """Probe a game, generate per-tier configs, and run a convergence-data sweep.

    Runs tiers sequentially from simplest to most complex.  Each tier is an
    transfer-initialized training run by default: the completed checkpoint from
    the previous tier is expanded into the next tier so weights and replay
    experience carry forward. Use `--independent` to run each tier from scratch.
    All runs have
    record_root_visits=true so policy-agreement metrics can be computed later.
    """
    continue_from_checkpoint = _option_or_none(continue_from_checkpoint)
    available = registered_games()
    if game not in available:
        raise typer.BadParameter(
            f"Unknown game '{game}'. Available: {', '.join(available)}",
            param_hint="game",
        )

    # --- 1. Probe ---
    console.print(f"\n[bold]Probing {game}…[/bold]")
    probe_result = GameProbe(
        create_game(game),
        rollouts=rollouts,
        max_moves=probe_max_moves,
        seed=seed,
    ).run()
    console.print(
        f"  BF={probe_result.avg_branching_factor:.1f}  "
        f"GL={probe_result.avg_game_length:.1f}  "
        f"log10SS={probe_result.log10_state_space:.1f}  "
        f"alpha={probe_result.recommended_dirichlet_alpha:.3f}  "
        f"→ [green]{probe_result.recommended_tier}[/green]"
    )
    if probe_result.truncation_rate > 0.0:
        console.print(
            f"  [yellow]probe truncation[/yellow]: {probe_result.truncation_rate:.1%} "
            f"at move cap {probe_max_moves}"
        )

    # --- 2. Determine tier list ---
    if continue_from_checkpoint is not None and tiers is None:
        raise typer.BadParameter(
            "Specify --tiers when using --continue-from-checkpoint.",
            param_hint="--tiers",
        )

    if tiers is not None:
        try:
            tier_list = [parse_tier(t) for t in tiers.split(",")]
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--tiers") from exc
    else:
        tier_list = tiers_up_to(probe_result.recommended_tier)

    if carry_forward:
        tier_positions = [TIER_ORDER.index(tier) for tier in tier_list]
        if tier_positions != sorted(tier_positions):
            raise typer.BadParameter(
                "Carry-forward sweeps require tiers in ascending order. "
                "Use --independent for arbitrary tier orders.",
                param_hint="--tiers",
            )

    console.print(f"  Tiers: {', '.join(tier_list)}\n")
    if continue_from_checkpoint is not None:
        console.print(f"  continue: {continue_from_checkpoint}\n")

    # --- 3. Build, save, and optionally train each tier ---
    previous_checkpoint: Path | None = continue_from_checkpoint
    for i, tier in enumerate(tier_list, 1):
        config = build_tier_config(
            game,
            tier,
            probe_result,
            iterations=iterations,
            device=device,
            run_root=run_root,
            checkpoint_root=checkpoint_root,
            seed=seed,
        )
        cfg_path = config_dir / game / f"{tier.lower()}.toml"
        save_tier_config(config, cfg_path)

        console.print(
            f"[bold][{i}/{len(tier_list)}] {tier}[/bold]  "
            f"blocks={config.model.residual_blocks}  "
            f"ch={config.model.channels}  "
            f"sims={config.mcts.simulations}  "
            f"→ {cfg_path}"
        )

        if dry_run:
            console.print("  [dim](dry run — skipping training)[/dim]\n")
            continue

        console.print(f"  run_dir: {config.logging.root_dir}  iters: {config.training.iterations}")
        pipeline = create_pipeline(config)
        transfer_checkpoint = previous_checkpoint if carry_forward and previous_checkpoint else None
        if transfer_checkpoint is not None:
            console.print(f"  transfer: {transfer_checkpoint}")
        result = pipeline.run(transfer_checkpoint=transfer_checkpoint)
        previous_checkpoint = Path(result["checkpoint"])
        console.print(f"  [green]✓ tier {tier} complete[/green]: {result}\n")

    if not dry_run:
        console.print(f"[bold green]Sweep complete.[/bold green]  Configs in {config_dir / game}/")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

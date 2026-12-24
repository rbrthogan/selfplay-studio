from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class MCTSConfig:
    simulations: int = 96
    c_puct: float = 1.25
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    root_temperature: float = 1.0
    temperature_drop_move: int = 12


@dataclass(slots=True)
class SelfPlayConfig:
    games_per_iteration: int = 24
    max_moves_per_game: int = 256
    resign_threshold: float | None = None
    explore_until_move: int = 12
    sample_move_cutoff: int = 12
    workers: int = 4
    inference_batch_size: int = 1
    device: str = "auto"
    replay_buffer_size: int = 50_000
    keep_game_records: bool = True
    record_root_visits: bool = True
    game_record_budget: int | None = None
    search_input_mode: str = "standard"


@dataclass(slots=True)
class TrainingConfig:
    iterations: int = 10
    epochs_per_iteration: int = 16
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    value_loss_weight: float = 1.0
    policy_loss_weight: float = 1.0
    checkpoint_every: int = 1
    steps_per_epoch: int = 128
    device: str = "auto"
    backend: str = "torch"
    replay_sampling_strategy: str = "uniform"
    replay_decisive_sampling_weight: float = 1.0
    replay_draw_sampling_weight: float = 1.0
    replay_truncated_sampling_weight: float = 1.0
    max_replay_passes_per_game: float = 16.0
    mode: str = "continuous"
    actor_sync_interval: int = 16
    replay_warmup_examples: int = 0
    overlap_self_play: bool = False
    transfer_depth_warmup_iterations: int = 10
    transfer_depth_warmup_start_scale: float = 1e-4
    wall_clock_limit_minutes: float = 0.0


@dataclass(slots=True)
class EvaluationConfig:
    enabled: bool = True
    managed_externally: bool = False
    games_per_iteration: int = 8
    mode: str = "sync"
    device: str = "auto"
    wall_clock_interval_minutes: float = 5.0
    keep_game_records: bool | None = None
    record_root_visits: bool | None = None
    game_record_budget: int | None = None
    temperature: float = 0.0
    max_moves_per_game: int | None = None
    random_opening_moves: int = 0
    reference_bot: str = "auto"
    reference_bot_interval: int = 10
    compare_with_random: bool = False
    compare_with_random_interval: int = 10
    compare_with_bootstrap: bool = False
    compare_with_bootstrap_interval: int = 20
    compare_with_checkpoint_lags: list[int] = field(default_factory=list)
    compare_with_checkpoint_lag_interval: int = 10


@dataclass(slots=True)
class LoggingConfig:
    root_dir: str = "runs/default"
    jsonl_dir: str = "logs"
    checkpoint_dir: str = "checkpoints"
    tensorboard: bool = True
    flush_every: int = 10


@dataclass(slots=True)
class ModelConfig:
    channels: int = 96
    residual_blocks: int = 6
    value_hidden_size: int = 128
    policy_hidden_size: int = 128
    dropout: float = 0.0


@dataclass(slots=True)
class ExperimentConfig:
    experiment_name: str = "checkers-small"
    seed: int = 7
    game: str = "checkers"
    run_notes: list[str] = field(default_factory=list)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rules_js: str | None = None

    def resolve_run_dir(self) -> Path:
        return Path(self.logging.root_dir)

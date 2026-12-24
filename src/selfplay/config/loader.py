from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import toml

from selfplay.config.schema import (
    EvaluationConfig,
    ExperimentConfig,
    LoggingConfig,
    MCTSConfig,
    ModelConfig,
    SelfPlayConfig,
    TrainingConfig,
)

ConfigT = TypeVar("ConfigT")

_LEGACY_EVALUATION_KEYS = {
    "monitor_games_per_iteration",
    "screen_games_per_iteration",
    "screen_threshold",
    "screen_min_decisive_games",
    "full_arena_start_iteration",
    "compare_with_previous",
    "compare_with_accepted_lags",
    "compare_with_accepted_lag_interval",
    "promotion_enabled",
    "promotion_strategy",
    "promotion_confidence_level",
    "promotion_batch_size",
    "promotion_threshold",
    "promotion_min_decisive_games",
}


def _normalize_evaluation_mapping(raw: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(raw)
    legacy_keys_present = any(key in raw for key in _LEGACY_EVALUATION_KEYS)

    checkpoint_lags = normalized.get("compare_with_checkpoint_lags")
    if checkpoint_lags is None:
        checkpoint_lags = normalized.get("compare_with_accepted_lags")
    checkpoint_lags = [int(lag) for lag in (checkpoint_lags or []) if int(lag) > 0]
    if bool(normalized.get("compare_with_previous")) and 1 not in checkpoint_lags:
        checkpoint_lags.insert(0, 1)
    if checkpoint_lags or legacy_keys_present:
        normalized["compare_with_checkpoint_lags"] = checkpoint_lags

    if (
        "compare_with_checkpoint_lag_interval" not in normalized
        and "compare_with_accepted_lag_interval" in normalized
    ):
        normalized["compare_with_checkpoint_lag_interval"] = normalized[
            "compare_with_accepted_lag_interval"
        ]

    for key in _LEGACY_EVALUATION_KEYS:
        normalized.pop(key, None)
    return normalized


def _normalize_experiment_mapping(raw: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(raw)
    evaluation = normalized.get("evaluation")
    if isinstance(evaluation, dict):
        normalized["evaluation"] = _normalize_evaluation_mapping(evaluation)
    return normalized


def _merge_dataclass(instance: ConfigT, overrides: dict[str, Any]) -> ConfigT:
    if not overrides:
        return instance

    data = {field.name: getattr(instance, field.name) for field in fields(instance)}
    known = {field.name for field in fields(instance)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise KeyError(f"Unknown config keys for {type(instance).__name__}: {unknown}")

    for key, value in overrides.items():
        current = getattr(instance, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"Expected mapping override for nested section '{key}'")
            data[key] = _merge_dataclass(current, value)
        else:
            data[key] = value
    return type(instance)(**data)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = toml.load(Path(path))
    return load_experiment_config_from_mapping(raw)


def load_experiment_config_from_mapping(raw: dict[str, Any]) -> ExperimentConfig:
    normalized = _normalize_experiment_mapping(raw)
    config = ExperimentConfig(
        mcts=MCTSConfig(),
        self_play=SelfPlayConfig(),
        training=TrainingConfig(),
        evaluation=EvaluationConfig(),
        logging=LoggingConfig(),
        model=ModelConfig(),
    )
    return _merge_dataclass(config, normalized)

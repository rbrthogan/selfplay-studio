"""Training pipeline and replay buffer."""

import warnings

from selfplay.config import ExperimentConfig
from selfplay.training.continuous import ContinuousAlphaZeroPipeline
from selfplay.training.pipeline import AlphaZeroPipeline


def create_pipeline(config: ExperimentConfig) -> AlphaZeroPipeline:
    mode = str(config.training.mode or "continuous").strip().lower()
    if mode == "continuous":
        return ContinuousAlphaZeroPipeline(config)
    if mode in {"synchronous", "sync"}:
        warnings.warn(
            "training.mode='synchronous' is deprecated; "
            "use the default continuous pipeline instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return AlphaZeroPipeline(config)
    raise ValueError("training.mode must be 'continuous' or the deprecated 'synchronous'.")


__all__ = ["AlphaZeroPipeline", "ContinuousAlphaZeroPipeline", "create_pipeline"]

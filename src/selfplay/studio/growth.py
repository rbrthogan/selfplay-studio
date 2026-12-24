"""Compare staged learner sizes without opening a checkpoint or running game code."""

from __future__ import annotations

from selfplay.config.tiers import TIER_ORDER, TIER_SPECS, TierSpec
from selfplay.studio.lessons import example_design

# Runs predating network_shape. These are observation planes, height, width and
# the full policy vocabulary, which need not equal the visible cell count.
_BUILTINS = {
    "brace": (8, 9, 9, 324),
    "canopy": (7, 3, 3, 108),
    "gobblet": (9, 4, 4, 320),
    "checkers": (8, 8, 8, 1024),
    "chess": (22, 8, 8, 4672),
    "connect4": (5, 6, 7, 7),
    "continuum": (8, 8, 8, 1793),
    "ecliptic": (7, 8, 8, 64),
    "go9x9": (8, 9, 9, 82),
    "gyre": (23, 9, 9, 3402),
    "gyre_rob": (23, 9, 9, 3402),
    "gyre_variant1": (23, 9, 9, 3402),
    "gyre_variant2": (23, 9, 9, 3402),
    "gyre_variant3": (23, 9, 9, 3402),
    "gyre_variant4": (23, 9, 9, 3402),
    "moraine": (9, 8, 8, 256),
    "othello": (6, 8, 8, 65),
    "shadow_point": (7, 12, 12, 144),
    "tictactoe": (3, 3, 3, 9),
    "twin_flames": (8, 9, 10, 140),
    "vector5": (8, 9, 9, 486),
}
_EXAMPLES = {
    "lanterns": (6, 5, 5, 25),
    "orrery": (6, 3, 12, 36),
    "orrery-ii": (6, 3, 12, 36),
}


def _shape(run):
    game = run.get("game")
    if "network_shape" not in run:
        if game == "designed":
            return _EXAMPLES.get(example_design(run))
        return _BUILTINS.get(game) if isinstance(game, str) else None
    shape = run["network_shape"]
    if not isinstance(shape, list) or len(shape) != 4 or any(type(n) is not int for n in shape):
        return None
    planes, height, width, actions = shape
    if not (1 <= height <= 19 and 1 <= width <= 19):
        return None
    # DesignedGame allows 20 extra planes. Chess has a larger policy vocabulary.
    if game == "designed":
        return shape if 6 <= planes <= 26 and 2 <= actions <= 4096 else None
    return shape if 1 <= planes <= 26 and 2 <= actions <= 4672 else None


def _parameters(spec: TierSpec, shape) -> int:
    """BoardGameNetwork weights and biases, including affine batch normalization."""
    planes, height, width, actions = shape
    cells = height * width
    channels = spec.channels
    stem = channels * (9 * planes + 2)
    blocks = spec.residual_blocks * 2 * channels * (9 * channels + 2)
    policy = 2 * channels + 4 + (2 * cells + 1) * actions
    value = channels + 2 + (cells + 2) * spec.value_hidden_size + 1
    return stem + blocks + policy + value


def _matches(row) -> bool:
    if not isinstance(row, dict) or row.get("tier") not in TIER_ORDER:
        return False
    spec = TIER_SPECS[row["tier"]]
    return (
        row.get("channels", spec.channels) == spec.channels
        and row.get("blocks", spec.residual_blocks) == spec.residual_blocks
        and row.get("simulations", spec.simulations) == spec.simulations
    )


def growth_for(run: dict) -> list[dict] | None:
    """Offer the whole ladder only when it agrees with the recorded curriculum."""
    if (
        run.get("profile") not in ("extended", "curriculum")
        or run.get("curriculum") is not True
        or run.get("retest_of")
        or run.get("retest")
        or not _matches(run)
    ):
        return None
    scales = run.get("scales", [])
    stages = run.get("stages", [])
    for rows in (scales, stages):
        if not isinstance(rows, list) or len(rows) > len(TIER_ORDER):
            return None
        if not all(map(_matches, rows)):
            return None
        if rows:
            start = TIER_ORDER.index(rows[0]["tier"])
            if tuple(r["tier"] for r in rows) != TIER_ORDER[start : start + len(rows)]:
                return None
    if scales and scales[-1]["tier"] != run["tier"]:
        return None
    if stages:
        plan = [stage["tier"] for stage in stages]
        if run["tier"] not in plan or run.get("tiers", plan) != plan:
            return None
        if scales and scales[0]["tier"] != plan[0]:
            return None
    shape = _shape(run)
    return [
        dict(
            tier=tier,
            blocks=spec.residual_blocks,
            channels=spec.channels,
            simulations=spec.simulations,
            parameters=_parameters(spec, shape) if shape else None,
        )
        for tier, spec in TIER_SPECS.items()
    ]

"""Short CPU-only Bushnell search for Cinder Run using Studio's ordinary Preview.

Run from the repository root with PYTHONPATH=src. All data goes into a new
directory. Each screen reuses the same seeds and starts fresh models. No
candidate may train from another game's checkpoint.

The example uses the three-square drive selected after confirmation. The
search starts from the original two-square drive, so its gains can be measured.

Example: PYTHONPATH=src python tools/climb_cinder_run.py output/cinder-01
For a second, independent trial use a fresh output folder and --seed-offset 100.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import statistics
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from selfplay.studio import jobs, worker
from selfplay.studio.design import inspect_design, validate_game
from selfplay.studio.offline import report_file
from selfplay.studio.portable import snapshot
from selfplay.studio.rules import DesignedGame

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/cinder-run-offline.md"
SCREEN = (7, 17, 27)
HOLDOUT = (37, 47, 57, 67, 77)
MAPS = {
    5: "the left edge of the second row, and the right edge\nof the fourth row",
    6: "the square northwest of centre, and the square southeast of centre",
    7: "the square north of centre, and the square south of centre",
}


@dataclass(frozen=True)
class Rules:
    drive: int = 2
    reach: int = 2
    wing: int = 5

    @property
    def label(self):
        return f"drive{self.drive}-range{self.reach}-cover{self.wing}"

    def neighbors(self):
        for key, value in asdict(self).items():
            for n in (value - 1, value + 1):
                if n in (MAPS if key == "wing" else range(1, 4)):
                    yield replace(self, **{key: n})

    def design(self):
        text = EXAMPLE.read_text(encoding="utf-8")
        for a, b in [
            ("const drive = 3;", f"const drive = {self.drive};"),
            ("const reach = 2;", f"const reach = {self.reach};"),
            ("[5, 12, 19]", f"[{self.wing}, 12, {24 - self.wing}]"),
            (MAPS[5], MAPS[self.wing]),
            ("up to **3 squares** away", f"up to **{self.drive} squares** away"),
            ("up to **2 squares** each", f"up to **{self.reach} squares** each"),
        ]:
            if text.count(a) != 1:
                raise ValueError(f"Unexpected game template near {a}")
            text = text.replace(a, b)
        return text.replace("**1 squares**", "**1 square**")


def forced_winner(game, state, depth):
    """Return a proven winner within depth, or None if no winner was proved."""
    if state.outcome is not None:
        return state.outcome if state.outcome in (0, 1) else None
    if not depth:
        return None
    forced_loss = True
    for move in state.legal:
        winner = forced_winner(game, game.next_state(state, move), depth - 1)
        if winner == state.player:
            return winner
        if winner is None:
            forced_loss = False
    return 1 - state.player if forced_loss else None


def mirror_wins(game, state):
    """Can P2 always win by rotating P1's destination by 180 degrees?"""
    if state.outcome is not None:
        return state.outcome == 1
    for move in state.legal:
        after = game.next_state(state, move)
        reply = len(state.board) - 1 - move
        if after.outcome is not None:
            if after.outcome != 1:
                return False
        elif reply not in after.legal or not mirror_wins(game, game.next_state(after, reply)):
            return False
    return True


def preview(folder, text, seed):
    start = time.perf_counter()
    path = jobs.create(folder, text, "preview", device="cpu", seed=seed)
    with (path / "preview.log").open("w", encoding="utf-8") as log, contextlib.redirect_stderr(log):
        result = worker.execute(path)
    if result:
        raise RuntimeError(f"Preview failed. Inspect {path / 'preview.log'}")
    duration = time.perf_counter() - start
    m = jobs.load(path / "summary.json")
    if (m["training_games"], m["games"], m["mcts_simulations"], m["opening_moves"]) != (
        120,
        32,
        24,
        1,
    ):
        raise ValueError("Unexpected Preview workload or opening schedule.")
    return dict(
        seed=seed,
        seconds=duration,
        score=m["bushnell_index"],
        volume=m["Mean_Effective_Decision_Volume"],
        tension=m["Mean_Tension"],
        p1=m["P0_Win_Percentage"],
        lines=m["distinct_lines"],
        capped=m["truncated"],
        length=m["average_game_length"],
        run=path.name,
    )


def compare(parent, candidate):
    if [r["seed"] for r in parent] != [r["seed"] for r in candidate]:
        raise ValueError("Use matching training and evaluation seeds.")
    wins = sum(r["score"] > s["score"] for r, s in zip(candidate, parent, strict=True))
    score = statistics.mean(r["score"] for r in candidate)
    gain = score - statistics.mean(r["score"] for r in parent)
    p1 = statistics.mean(r["p1"] for r in candidate)
    reasons = []
    if any(r["capped"] for r in candidate):
        reasons.append("unfinished games")
    if not 20 <= p1 <= 80:
        reasons.append("seat imbalance")
    if statistics.median(r["lines"] for r in candidate) < 2:
        reasons.append("repeated line")
    if gain <= 0 or wins <= len(candidate) // 2:
        reasons.append("no consistent gain")
    return dict(score=score, delta=gain, wins=wins, p1=p1, problems=reasons)


def climb(out, steps, *, allow_mirrors=False, seed_offset=0):
    if not 0 <= seed_offset <= 2**32 - 1 - max(HOLDOUT):
        raise ValueError("Choose an offset that keeps all seeds within uint32.")
    screen = tuple(seed + seed_offset for seed in SCREEN)
    holdout_seeds = tuple(seed + seed_offset for seed in HOLDOUT)
    out.mkdir(parents=True, exist_ok=False)
    cache = {}
    rounds = []

    def samples(rules, seeds):
        key = rules, seeds
        if key not in cache:
            text = rules.design()
            folder = out / rules.label
            folder.mkdir(exist_ok=True)
            (folder / "game.md").write_text(text, encoding="utf-8")
            cache[key] = []
            for seed in seeds:
                row = preview(folder, text, seed)
                cache[key].append(row)
                f = out / "previews.csv"
                header = not f.exists()
                with f.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["variant", "phase", *row])
                    if header:
                        writer.writeheader()
                    phase = "screen" if seeds == screen else "holdout"
                    writer.writerow(dict(variant=rules.label, phase=phase, **row))
            mean = statistics.mean(r["score"] for r in cache[key])
            print(phase, rules.label, f"mean {mean:.5f}", flush=True)
        return cache[key]

    base = current = Rules()
    for _ in range(steps):
        incumbent = samples(current, screen)
        candidates = {}
        for variant in current.neighbors():
            game = DesignedGame(inspect_design(variant.design(), out).source)
            validate_game(game, game.cap)
            winner = forced_winner(game, game.initial_state(), 6)
            if winner is not None:
                candidates[variant] = dict(problems=[f"P{winner + 1} wins within six turns"])
                continue
            if not allow_mirrors and mirror_wins(game, game.initial_state()):
                candidates[variant] = dict(problems=["P2 wins by mirroring"])
                print("skipped", variant.label, "P2 wins by mirroring", flush=True)
                continue
            candidates[variant] = compare(incumbent, samples(variant, screen))
        better = [r for r, stats in candidates.items() if not stats["problems"]]
        selected = max(better, key=lambda r: candidates[r]["score"]) if better else current
        rounds.append(
            dict(
                parent=current.label,
                selected=selected.label,
                candidates={k.label: v for k, v in candidates.items()},
            )
        )
        jobs.save(out / "rounds.json", rounds)
        if selected == current:
            break
        current = selected

    holdout = None
    if current != base:
        holdout = compare(samples(base, holdout_seeds), samples(current, holdout_seeds))
    chosen = current if holdout and not holdout["problems"] else base
    (out / "selected.md").write_text(chosen.design(), encoding="utf-8")
    rows = samples(chosen, holdout_seeds if holdout else screen)
    # A single real run nearest the median for replays. The CSV keeps every run.
    sample = sorted(rows, key=lambda r: r["score"])[len(rows) // 2]
    path = out / chosen.label / ".studio" / sample["run"]
    public = snapshot(jobs.describe(path), path / "games.jsonl")
    (out / "replay.html").write_text(report_file(public), encoding="utf-8")
    durations = [r["seconds"] for trials in cache.values() for r in trials]
    result = dict(
        baseline=base.label,
        screen_leader=current.label,
        holdout=holdout,
        selected=chosen.label,
        seeds=dict(screen=screen, holdout=holdout_seeds),
        allow_mirrors=allow_mirrors,
        preview_count=len(durations),
        median_seconds=statistics.median(durations),
        replay_seed=sample["seed"],
    )
    jobs.save(out / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--steps", type=int, default=2, choices=range(1, 11))
    parser.add_argument("--seed-offset", type=int, default=0, help="Offset both seed sets")
    parser.add_argument(
        "--allow-mirrors", action="store_true", help="Include trivial mirror wins for comparison"
    )
    args = parser.parse_args()
    climb(args.out, args.steps, allow_mirrors=args.allow_mirrors, seed_offset=args.seed_offset)

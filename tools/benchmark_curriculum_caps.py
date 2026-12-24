"""Isolated Studio curriculum with randomized self-play budgets and a saved control.

The Studio worker owns training, promotion and mastery evaluation. After training,
play each completed network against its counterpart in the archived curriculum.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from benchmark_live_playout_caps import actor
from benchmark_playout_caps import match, openings, score

from selfplay.config import load_experiment_config_from_mapping
from selfplay.games import configured_game
from selfplay.models import BoardGameNetwork
from selfplay.studio import curriculum, jobs, mastery, worker
from selfplay.training import continuous

TIERS = ("Nano", "Micro", "Small", "Medium")


def choice_metrics(results, cap):
    # Filter policy/value examples for replay only. The controller's volume
    # rule uses actual non-forced decisions capped separately for each game.
    return {
        "credited_decisions_since_last_step": sum(
            min(cap, r["choices_before_filter"]) for r in results
        ),
        "selfplay_moves_before_filter": sum(r["move_count"] for r in results),
        "selfplay_empty_targets": sum(not r["examples"] for r in results),
    }


def stages(path):
    status = jobs.load(path / "status.json")
    folder = path / "curriculum" / status["curriculum_id"]
    manifest = jobs.load(folder / "run.json")
    return folder, {s["tier"]: s for s in manifest["stages"]}


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def elapsed(stage):
    return (
        datetime.fromisoformat(stage["completed_at"]) - datetime.fromisoformat(stage["started_at"])
    ).total_seconds()


def endpoints(path, curve):
    folder, ladder = stages(path)
    rows = {}
    games = updates = 0
    for tier in TIERS:
        stage = ladder[tier]
        if stage["status"] != "completed":
            raise ValueError(f"{tier} has no completed endpoint")
        point = next(
            row
            for row in curve
            if row["tier"] == tier and row["training_games"] == stage["training_games"]
        )
        if point["games"] != 500 or not math.isfinite(point["bushnell_index"]):
            raise ValueError(f"Invalid mastery point for {tier}")
        previous = games, updates
        games, updates = point["training_games"], point["training_steps"]
        weights = Path(stage["final_checkpoint"])
        if not weights.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unexpected checkpoint location")
        rows[tier] = dict(
            seconds=elapsed(stage),
            checks=len(stage["decisions"]),
            games=games - previous[0],
            updates=updates - previous[1],
            bushnell=point["bushnell_index"],
            sha256=digest(weights),
        )
    return rows


def model_at(path, tier, expected):
    folder, ladder = stages(path)
    stage = ladder[tier]
    if digest(Path(stage["final_checkpoint"])) != expected:
        raise ValueError(f"{tier} checkpoint changed")
    payload = mastery._checkpoint(folder, stage, tier)
    cfg = load_experiment_config_from_mapping(payload["config"])
    game = configured_game(cfg)
    model = BoardGameNetwork(game.observation_shape, game.action_size, cfg.model)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError(f"Nonfinite {tier} weights")
    device = torch.device("mps")
    return SimpleNamespace(model=model.eval().to(device), config=cfg, device=device, game=game)


def audit_metrics(path, rows):
    _, ladder = stages(path)
    for tier, row in rows.items():
        values = Counter()
        for chunk in ladder[tier]["chunks"]:
            with (Path(chunk["run_dir"]) / "metrics.jsonl").open() as f:
                for line in f:
                    data = json.loads(line)
                    if data["stream"] == "timing":
                        m = data["metrics"]
                        for key in (
                            "selfplay_moves_before_filter",
                            "selfplay_empty_targets",
                            "credited_decisions_since_last_step",
                            "examples_added_since_last_step",
                            "games_completed_since_last_step",
                            "training_steps_executed",
                            "learner_idle_seconds",
                            "training_seconds",
                        ):
                            values[key] += m[key]
                    elif data["stream"] == "self_play":
                        for k, v in data["metrics"].items():
                            if k.startswith("games_finished_"):
                                values[k] += v
        moves = int(values["selfplay_moves_before_filter"])
        retained = int(values["examples_added_since_last_step"])
        decisions = int(values["credited_decisions_since_last_step"])
        if not (0.46 * moves < retained < 0.54 * moves and retained < decisions <= moves):
            raise ValueError(f"Check mixed search budget and decision credit at {tier}")
        if row["games"] != int(values["games_completed_since_last_step"]) or row["updates"] != int(
            values["training_steps_executed"]
        ):
            raise ValueError(f"{tier} training totals disagree with the logs")
        row.update(moves=moves, retained=retained, decisions=decisions, metrics=dict(values))


def duels(base, trial, tier, lines, progress, out):
    models = {"full": base, "caps": trial}
    if base.config.model != trial.config.model or base.config.mcts != trial.config.mcts:
        raise ValueError("Different model or evaluation parameters")
    records = []
    with (out / f"{tier.lower()}-matches.jsonl").open("x") as f:
        for i in range(0, len(lines), 32):
            block = match(models, lines[i : i + 32], 384, 7 + i)
            for pair in block:
                for side, key in enumerate(("first", "second")):
                    record = pair[key]
                    if record["actions"][:6] != pair["opening"]:
                        raise ValueError("Opening mismatch")
                    state = base.game.initial_state()
                    for action in record["actions"]:
                        state = base.game.next_state(state, action)
                    if (
                        not base.game.is_terminal(state)
                        or base.game.terminal_value(state, side) != record["value"]
                    ):
                        raise ValueError("Replayed result mismatch")
                print(json.dumps(pair), file=f)
            f.flush()
            records.extend(block)
            progress(
                f"{tier} head-to-head",
                f"{len(records)}/{len(lines)} pairs · trial {score(records)['score']:.1%}",
            )
    return records


def aggregate(records):
    import numpy as np

    pairs = np.asarray([score([p])["score"] for p in records])
    rng = np.random.default_rng(34915)
    draws = rng.choice(pairs, (10000, len(pairs))).mean(axis=1)
    return dict(**score(records), opening_ci95=np.quantile(draws, [0.025, 0.975]).tolist())


def progress_board(out, state):
    def duration(seconds):
        minutes = round(seconds / 60)
        return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"

    refresh = "" if state["status"] != "running" else '<meta http-equiv="refresh" content="30">'
    lines = []
    finished_old = finished_new = 0.0
    for tier, old in state["previous"].items():
        new = state.get("trial", {}).get(tier, {})
        seconds = new.get("seconds")
        if seconds:
            finished_old += old["seconds"]
            finished_new += seconds
        saved = f"{1 - seconds / old['seconds']:+.1%}" if seconds else "—"
        duel = state.get("matches", {}).get(tier)
        points = "—"
        if duel:
            lo, hi = duel["opening_ci95"]
            points = f"{duel['score']:.1%} ({lo:.1%} to {hi:.1%})"
        bushnell = f"{new['bushnell']:.4f}" if "bushnell" in new else "—"
        checks = state.get("checks", {}).get(tier, 0)
        lines.append(
            f"<tr><th>{tier}</th><td>{duration(old['seconds'])}</td>"
            f"<td>{duration(seconds) if seconds else '—'}</td><td>{saved}</td>"
            f"<td>{checks} / {old['checks']}</td><td>{points}</td>"
            f"<td>{bushnell} / {old['bushnell']:.4f}</td></tr>"
        )
    cumulative = ""
    if finished_old:
        cumulative = (
            f"<p>Completed tiers · {duration(finished_new)} vs "
            f"{duration(finished_old)} · time saved {1 - finished_new / finished_old:+.1%}</p>"
        )
    checkline = ""
    for c in state.get("recent", []):
        a, b = c.get("short"), c.get("long")
        if a is None or b is None:
            continue
        color = "#116955" if a <= 0.6 and b <= 0.6 else "#aa4729"
        checkline += f'<span style="border-color:{color}">{c["tier"]}<br>{a:.0%} · {b:.0%}</span>'
    doc = f"""<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Othello · Half of moves at full search</title>
<style>body{{background:#f8f6ed;color:#242820;font:16px/1.5 system-ui;
margin:5vw auto;max-width:950px;padding:0 20px}}
h1{{font-size:clamp(28px,5vw,46px);letter-spacing:-.04em;line-height:1.07}}
h2{{margin:26px 0 6px;font-size:21px}}
p,small{{color:#56594e}}
header{{border-bottom:1px solid #bbbbae;
padding-bottom:14px;color:#0b665a;font-weight:650}}
div{{overflow:auto}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid #c9cabb;padding:11px 6px;text-align:right;
white-space:nowrap}}
th:first-child{{text-align:left}}
span{{display:inline-block;font-size:14px;border-bottom:4px solid;
padding:7px;margin:0 6px 6px 0}}
a{{color:#006554}}</style>
<header>Othello · Nano to Medium · {html.escape(state["status"])} · {state["updated"]}</header>
<h1>Full search on half the moves</h1>
<p>Keep all real decisions for the promotion checks. Train only on the turns with full search.</p>
<h2>{html.escape(state["phase"])}</h2><p>{html.escape(state["detail"])}</p>
<div><table><thead><tr><th>Tier</th><th>Previous</th><th>Trial</th>
<th>Time saved</th><th>Checks · trial / old</th><th>Trial score (95% interval)</th>
<th>Bushnell · trial / old</th></tr></thead>
<tbody>{"".join(lines)}</tbody></table></div>
{cumulative}
<p>Times include promotion checks. A tier gets a time once it finishes.
Scores compare the two models on the same openings with sides reversed.
Even play scores 50%. Intervals capture opening variation for this training seed.</p>
<h2>Recent promotion checks</h2>{checkline}<p>Short and long comparisons in order.
Green means both scores were at or below 60%.
Transfer warm-up checks cannot promote a model.</p>
<small>Reference · December 20 · seed 7 · 4h 32m through Medium.
The trial uses the current Metal kernels.
The historical comparison includes backend changes.
Studio defaults remain unchanged.</small>
<p><a href="progress.json">Data</a> · <a href="progress.jsonl">History</a></p></html>"""
    tmp = out / "progress.tmp"
    tmp.write_text(doc)
    tmp.replace(out / "progress.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Archived Studio run")
    parser.add_argument("out", type=Path)
    parser.add_argument("--monitor", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = args.baseline.resolve()
    out = args.out.resolve()
    old = jobs.describe(base)
    if (
        old["game"],
        old["seed"],
        old["value_guard"],
        old["evaluation_games"],
        old["evaluation_simulations"],
        old["opening"],
    ) != ("othello", 7, 3, 500, 384, 6):
        raise ValueError("Expected the seed-7 classic Othello benchmark")
    previous = endpoints(base, old["mastery"])
    if not torch.backends.mps.is_available():
        raise RuntimeError("The Metal device is unavailable")
    if args.preflight:
        for tier, row in previous.items():
            model = model_at(base, tier, row["sha256"])
            print(tier, row["games"], row["checks"], row["seconds"], model.config.mcts.simulations)
        return 0
    if sys.platform == "darwin":
        # Release the idle sleep assertion when this benchmark process exits.
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    out.mkdir(parents=True, exist_ok=False)
    monitor = None
    if args.monitor:
        for file in Path.cwd().glob(".codex-jobs/*/status.json"):
            if jobs.load(file)["supervisor_pid"] == os.getppid():
                monitor = file.parent
                break
    state = dict(
        status="running",
        previous=previous,
        trial={},
        matches={},
        baseline=str(base),
        probability=0.5,
        seed=7,
    )

    def progress(phase, detail):
        state.update(phase=phase, detail=detail, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        jobs.save(out / "progress.json", state)
        progress_board(out, state)
        print(state["updated"], phase, detail, flush=True)
        with (out / "progress.jsonl").open("a") as f:
            print(json.dumps(state), file=f)
        if monitor:
            subprocess.run(
                [
                    sys.executable,
                    str(args.monitor),
                    "update",
                    str(monitor),
                    "--phase",
                    phase,
                    "--message",
                    detail,
                ],
                stdout=subprocess.DEVNULL,
                check=False,
            )

    original = curriculum.recipe

    def recipe(run):
        settings = original(run)
        settings.max_start_tier = "Nano"
        if settings.max_tier != "Medium" or settings.max_wall_clock_minutes is not None:
            raise ValueError("Unexpected curriculum limit")
        return settings

    class Tracked(worker.Run):
        tick = 0
        previous_key = None

        def update(self, **fields):
            super().update(**fields)
            d = self.data
            if d.get("tiers") and tuple(d["tiers"]) != TIERS:
                raise RuntimeError("Unexpected tier schedule")
            if d.get("training_steps", 0) and d.get("value_guard") != 3:
                raise RuntimeError("Expected v3 training")
            t = d.get("tier")
            if not t or d["status"] != "running":
                return
            checks = d.get("checks", [])
            mp = d.get("mastery_progress") or {}
            key = (d.get("stage"), t, len(checks), mp.get("tier"))
            if key == self.previous_key and time.monotonic() - self.tick < 45:
                return
            self.tick, self.previous_key = time.monotonic(), key
            state.update(
                checks=dict(Counter(c["tier"] for c in checks)),
                recent=checks[-10:],
                games=d["games"],
                updates=d["training_steps"],
                tier=t,
            )
            if d.get("curriculum_id"):
                _, ladder = stages(self.path)
                for tier, s in ladder.items():
                    if s.get("completed_at") and s.get("started_at"):
                        state["trial"][tier] = dict(seconds=elapsed(s))
            if d["stage"] == "Evaluation":
                progress(
                    f"Standard evaluation · {mp.get('tier', t)}",
                    f"{mp.get('completed', d.get('evaluated', 0))}/500 games · 384 simulations",
                )
            else:
                window = d.get("check_window") or {}
                n = state["checks"].get(t, 0)
                streak = (checks[-1].get("consecutive_plateau_checks") or 0) if n else 0
                progress(
                    f"{t} · {n} checks · streak {streak}/3",
                    f"{d['games']:,} games · {d['training_steps']:,} updates · "
                    f"{window.get('progress', 0):.0%} of check window · "
                    f"{d.get('replay_games', 0)} replay games",
                )

        def evaluate(self, game, pipeline):
            # The original run evaluated every tier, including Medium, at XL depth.
            self.update(evaluation_simulations=384)
            return super().evaluate(game, pipeline)

    progress("Preflight", "Archived models verified · seed 7 · 50% full search")
    try:
        path = jobs.create(
            out / "runs",
            (base / "design.md").read_text(),
            "curriculum",
            device="mps",
            max_tier="Medium",
            seed=7,
        )
        state["trial_path"] = str(path)
        (out / "path.txt").write_text(str(path) + "\n")
        with (
            patch.object(curriculum, "recipe", recipe),
            patch.object(worker, "Run", Tracked),
            patch.object(
                continuous,
                "_continuous_actor_main",
                partial(actor, probability=0.5, record_choices=True),
            ),
            patch.object(curriculum, "decision_metrics", choice_metrics),
        ):
            code = worker.execute(path)
        d = jobs.describe(path)
        if code:
            state["status"] = d["status"]
            progress("Stopped for review", d.get("detail") or f"Worker exit {code}")
            return code
        s = jobs.load(path / "summary.json")
        if (
            d["status"],
            d["stop_reason"],
            s["games"],
            s["opening_moves"],
            s["mcts_simulations"],
            s["seed"],
        ) != ("completed", "final_plateau_confirmed", 500, 6, 384, 7):
            raise RuntimeError("Unexpected final plateau or evaluation settings")
        if d["check_schedule"] != old["check_schedule"] or any(
            d["actor_widths"][t] != old["actor_widths"][t] for t in TIERS
        ):
            raise RuntimeError("Check cadence or actor layout changed")
        jobs.save(out / "mastery.json", d["mastery"])
        trial = endpoints(path, d["mastery"])
        audit_metrics(path, trial)
        state["trial"] = trial
        state["checks"] = {t: r["checks"] for t, r in trial.items()}
        state["games"] = d["games"]
        state["updates"] = d["training_steps"]
        state["training_seconds"] = sum(r["seconds"] for r in trial.values())
        state["time_saved"] = 1 - state["training_seconds"] / sum(
            r["seconds"] for r in previous.values()
        )
        jobs.save(out / "training.json", state)
        for tier in reversed(TIERS):
            progress(f"{tier} · matched play", "Loading both completed checkpoints")
            a = model_at(base, tier, previous[tier]["sha256"])
            b = model_at(path, tier, trial[tier]["sha256"])
            lines = openings(a.game, 96, 6, 7)
            state["matches"][tier] = aggregate(duels(a, b, tier, lines, progress, out))
            del a, b
        state["status"] = "completed"
        summary = state["matches"]["Medium"]
        progress(
            "Verified",
            f"Time saved {state['time_saved']:+.1%} · "
            f"Medium score {summary['score']:.1%} · 768 games checked",
        )
        jobs.save(out / "comparison.json", state)
        return 0
    except BaseException as e:
        state["status"] = "failed"
        progress("Review required", str(e) or type(e).__name__)
        raise


if __name__ == "__main__":
    sys.exit(main())

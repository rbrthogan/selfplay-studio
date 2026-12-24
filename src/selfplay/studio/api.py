"""Loopback-only API. A user starts one experiment on the same host as the GPU."""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from filelock import Timeout
from pydantic import BaseModel, ConfigDict, Field

from selfplay import __version__
from selfplay.bushnell.opening import standard_opening
from selfplay.config.tiers import TIER_ORDER
from selfplay.studio.chatgpt import ChatGPT, ExpiredCodeError, PlanDisabledError, PlanError
from selfplay.studio.design import MAX_BYTES, SEED, handoff, inspect_design, playable_markdown
from selfplay.studio.devices import devices, gpu_unavailable_message
from selfplay.studio.evaluations import (
    LineError,
    evaluation_row,
    index_for,
    line_payload,
    replay_record,
)
from selfplay.studio.growth import growth_for
from selfplay.studio.jobs import (
    MAX_SEED,
    PROFILES,
    BusyError,
    Jobs,
    describe,
    load,
    read_status,
    ready_design,
)
from selfplay.studio.lessons import lesson_for
from selfplay.studio.loss import attach_loss_curve
from selfplay.studio.openings import training_openings
from selfplay.studio.pieces import Piece, PieceTrial
from selfplay.studio.predictions import public_check
from selfplay.studio.reporting import comparison, display_summary, public_scale, reference_values
from selfplay.studio.review import NeedsRulingError, review_document
from selfplay.studio.selection import explain_selections
from selfplay.studio.storage import storage_guide
from selfplay.studio.strength import baseline, public_report
from selfplay.studio.tiers import tier_specs
from selfplay.studio.tryout import check_design, probe_piece, try_position

STATIC = Path(__file__).resolve().parents[1] / "dashboard" / "static"
EXAMPLES = Path(__file__).with_name("examples")
FILES = (
    "game.md",
    "cases.json",
    "design.md",
    "rules.js",
    "config.json",
    "summary.json",
    "games.jsonl",
    "evaluations.json",
    "final.pt",
    "reference.json",
    "strength.json",
    "worker.log",
    "curriculum.json",
)
BASE = "/api/studio"
MAX_REFERENCE_BYTES = 8 << 20
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
CONTROL = "selfplay_owner"
FLOW = "selfplay_signin"
BRIEF = (
    "id",
    "created",
    "title",
    "stage",
    "status",
    "pause_after_build",
    "can_train",
    "train_started",
    "profile",
    "game",
    "thumbnail",
    "board_layout",
    "method",
    "tier",
    "games",
    "retest_of",
    "compare_with",
    "can_reference",
    "training_seed",
    "evaluation_simulations",
    "device",
    "search_device",
    "accelerator_runtime",
    "evaluation_games",
    "seed",
    "max_minutes",
    "custom_budget",
    "stopping",
    "unreadable",
    "scoring",
)


def check_host(request: Request):
    try:
        valid = (
            request.client is not None
            and request.client.host in LOOPBACK
            and request.url.hostname in LOOPBACK
            and request.url.username is None
            and request.url.password is None
            and request.url.scheme == "http"
            and request.url.port == request.scope["server"][1]
        )
    except (ValueError, KeyError, TypeError):
        valid = False
    if not valid:
        raise HTTPException(403, "Use Studio from a local browser on this machine.")


def local(request: Request):
    check_host(request)
    origin = request.headers.get("origin")
    source = f"http://{request.url.netloc}"
    if origin and origin != source:
        raise HTTPException(403, "Use the same local origin as Studio.")
    if request.method == "POST":
        if request.url.path == BASE + "/connect":
            if origin != source or request.url.hostname != "127.0.0.1":
                raise HTTPException(403, "Open Studio at 127.0.0.1 to connect ChatGPT.")
        elif request.headers.get("x-selfplay") != "studio":
            raise HTTPException(403, "Set the X-Selfplay header to studio.")


class Markdown(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    markdown: str = Field(min_length=1, max_length=MAX_BYTES)


class SharedReplay(BaseModel):
    """Select a checked line for export. The browser never supplies board data."""

    model_config = ConfigDict(extra="forbid", strict=True)
    source: Literal["this", "other"]
    number: int = Field(ge=1, le=10_000)
    move: int = Field(ge=0, le=512)
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


ActionID = Annotated[int, Field(ge=0, le=2**31 - 1)]


class SavedTrial(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    moves: list[ActionID] = Field(default_factory=list, max_length=512)
    scan: bool = False


class Trial(Markdown, SavedTrial):
    pass


class Variation(SavedTrial):
    move: int = Field(ge=0, le=511)
    agent: bool = False


class ReviewRequest(Markdown):
    use_chatgpt: bool = False
    expected_connection: str | None = None


class ComputeCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    device: str = Field(default="auto", max_length=32)
    search_device: str = Field(default="same", max_length=32)


class RetestRequest(BaseModel):
    """Unspecified counts and seed retain the settings from the source evaluation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    evaluation_games: int | None = Field(default=None, ge=1, le=10_000)
    simulations: int | None = Field(default=None, ge=2, le=4_096)
    opening_moves: int | None = Field(default=None, ge=0, le=10_000)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    search_device: str = Field(default="auto", max_length=32)


class StopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    attempt: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    force: bool = False


class TrainRequest(BaseModel):
    """An empty request keeps the saved budget. Never authorize generation here."""

    model_config = ConfigDict(extra="forbid", strict=True)
    profile: Literal["preview", "extended", "curriculum"] | None = None
    max_minutes: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile: Literal["preview", "extended", "curriculum"] = "preview"
    device: str = "auto"
    search_device: str = "same"
    reference_id: str | None = None
    compare_with: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{32}$",
        description="Completed local run to show alongside this fresh training run.",
    )
    max_minutes: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_tier: str | None = None
    evaluation_games: int | None = Field(default=None, ge=1, le=10_000)
    seed: int = Field(default=SEED, ge=0, le=MAX_SEED)
    warm_next: bool | None = None
    build_mode: Literal["direct", "agent"] = "direct"
    use_chatgpt: bool = False
    expected_connection: str | None = None


class Design(Options, Markdown):
    """Keep JSON inputs strict. Query parameters arrive as strings."""

    pause_after_build: bool = False
    playtest_moves: list[ActionID] = Field(default_factory=list, max_length=512)


async def unambiguous_json(request: Request) -> None:
    """Reject duplicate fields before using a parsed approval from a JSON body."""

    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise HTTPException(422, "Send each JSON field only once.")
        return fields

    try:
        json.loads(await request.body(), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise HTTPException(422, "Send a valid JSON object.") from None


async def markdown_body(request: Request) -> str:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "text/markdown":
        raise HTTPException(415, "Send the file as text/markdown.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose a Markdown file up to 64 KiB.")
        body.extend(chunk)
    try:
        markdown = body.decode("utf-8-sig")
    except UnicodeError as exc:
        raise HTTPException(400, "The design must be UTF-8 Markdown.") from exc
    if not markdown.strip():
        raise HTTPException(400, "Choose a non-empty Markdown file.")
    return markdown


def artifact_path(path: Path, name: str) -> Path | None:
    if name not in FILES:
        return None
    file = path / name
    if name == "final.pt":
        file = path / "checkpoints" / name
    if name == "curriculum.json":
        item = (read_status(path) or {}).get("curriculum_id")
        if not isinstance(item, str) or not item or Path(item).name != item:
            return None
        file = path / "curriculum" / item / "run.json"
    if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(path):
        return None
    return file


def _validated_game(path: Path, data: dict) -> bytes | None:
    """Offer a fresh local run only after successful validation of the saved rules."""
    lengths = data.get("validation_lengths")
    if (
        data.get("status") not in ("failed", "stopped")
        or data.get("can_resume")
        or data.get("retest_of")
        or data.get("method") not in ("chatgpt", "cached")
        or not isinstance(lengths, list)
        or not lengths
        or not all(type(n) is int and n > 0 for n in lengths)
    ):
        return None
    from selfplay.studio.retest import _rules

    try:
        file = artifact_path(path, "game.md")
        if file and file.stat().st_size <= MAX_BYTES:
            # Use the same design and source hashes as evaluation. A rules.js
            # file alone can be an unsuccessful implementation attempt.
            text, source = _rules(path, data)
            bundle = file.read_bytes()
            if source and bundle == playable_markdown(text, source):
                return bundle
    except (OSError, KeyError, ValueError, TypeError):
        pass  # Leave the original downloads available for manual recovery.
    return None


def _browser_proof(secret: str, request: Request):
    # Cookies are shared across ports. Keep the durable pairing key out of the
    # cookie jar and issue a proof valid only at this Studio origin.
    origin = f"selfplay-studio/v1/{request.url.netloc}"
    return hmac.digest(secret.encode(), origin.encode(), "sha256").hex()


def _session(response, secret: str, request: Request):
    response.set_cookie(
        CONTROL,
        _browser_proof(secret, request),
        max_age=60 * 60 * 24 * 90,
        path=BASE,
        httponly=True,
        samesite="strict",
    )


def studio_router(root: Path, *, account: ChatGPT | None = None, classic=False):
    jobs = Jobs(root, account)
    plan = jobs.account

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            jobs.close()

    router = APIRouter(lifespan=lifespan)
    api = APIRouter(prefix=BASE, dependencies=[Depends(local)], tags=["Studio"])

    def folder(job):
        try:
            return jobs.folder(job)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Run not found.") from exc

    def paired(request: Request):
        secret = plan.control_key()
        if not secret:
            return False
        key = request.headers.get("x-selfplay-user")
        if key is not None:
            return secrets.compare_digest(secret.encode(), key.encode())
        proof = request.cookies.get(CONTROL, "")
        return secrets.compare_digest(_browser_proof(secret, request).encode(), proof.encode())

    def require_owner(request: Request):
        if not paired(request):
            raise HTTPException(
                403, "Connect ChatGPT in this browser or pair it with the local key."
            )

    @api.get("/system")
    def system(request: Request):
        """Show visible hardware, budgets and safe labels for this user's connection."""
        auth = {"active": None, "accounts": [], "paired": False}
        try:
            if paired(request):
                status = plan.status()
                auth.update(
                    active=status["active"], accounts=status.get("accounts", []), paired=True
                )
            elif plan.control_key():
                auth["needs_pairing"] = True
        except PlanError as exc:
            auth["error"] = str(exc)
        available = devices()
        return {
            "version": __version__,
            "devices": available,
            "gpu_hint": gpu_unavailable_message() if available[0]["id"] == "cpu" else None,
            "tiers": TIER_ORDER,
            "tier_specs": tier_specs(),
            "warm_previews": os.getenv("SELFPLAY_WARM_PREVIEWS") == "1",
            "chatgpt": auth,
            "classic": classic,
            "reference": reference_values(),
            "comparison": True,
            "pause_after_build": True,
            "profiles": {
                key: {
                    "curriculum": budget.curriculum,
                    "minutes": budget.minutes,
                    "evaluation_games": budget.evaluation_games,
                }
                for key, budget in PROFILES.items()
            },
            "demo_lesson": lesson_for({"game": "connect4"}),
            "examples": {p.stem: p.read_text(encoding="utf-8") for p in EXAMPLES.glob("*.md")},
        }

    @api.get("/storage")
    def storage():
        """Return free MiB and per-tier examples without inspecting any runs or devices."""
        return storage_guide(jobs.root)

    @api.post("/devices/check")
    def check_devices(settings: ComputeCheck):
        """Test one local optimizer step and batched inference without creating a run."""
        try:
            return jobs.check_devices(settings.device, settings.search_device)
        except (BusyError, Timeout) as exc:
            raise HTTPException(409, "Wait for the current run or device check to finish.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/inspect")
    def inspect(design: Markdown):
        """Resolve the implementation method without sending the design anywhere."""
        try:
            info = inspect_design(design.markdown, jobs.root)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(
            title=info.title,
            digest=info.digest,
            method=info.method,
            builtin=info.builtin,
            review=review_document(design.markdown, info),
        )

    @api.get("/pieces")
    def pieces():
        """JSON Schema for each entry of a custom game's spec.pieces array."""
        return Piece.model_json_schema()

    @api.post("/pieces/try")
    def piece_trial(trial: PieceTrial):
        """Return legal target cell IDs for one piece, before game-specific constraints."""
        try:
            return probe_piece(trial.model_dump())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/validate")
    def validate(design: Markdown):
        """Check custom rules in an isolated worker with no training, plan calls or saved runs."""
        try:
            info = inspect_design(design.markdown, jobs.root)
            return dict(digest=info.digest, **check_design(info))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/try")
    def play_trial(draft: Trial):
        """Apply legal moves to existing rules without a model call or a training run."""
        try:
            return try_position(
                inspect_design(draft.markdown, jobs.root), draft.moves, scan=draft.scan
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/review", dependencies=[Depends(unambiguous_json)])
    def review(design: ReviewRequest, request: Request):
        """Check written rules without creating a job. Plan use requires separate authorization."""
        if design.use_chatgpt:
            require_owner(request)
        try:
            info = inspect_design(design.markdown, jobs.root)
            report = review_document(
                design.markdown,
                info,
                account=plan if design.use_chatgpt else None,
                expected_connection=design.expected_connection,
            )
        except (PlanError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return dict(digest=info.digest, method=info.method, **report)

    @api.get("/prompt")
    def starter_prompt():
        """Get the local instructions to start a new design in a coding agent."""
        return {"prompt": handoff()}

    @api.post("/prompt")
    def prompt(design: Markdown):
        """Build a prompt for the optional manual workflow."""
        try:
            inspect_design(design.markdown, jobs.root)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"prompt": handoff(design.markdown)}

    @api.post("/pair")
    def pair(request: Request):
        require_owner(request)
        from fastapi.responses import JSONResponse

        response = JSONResponse({"paired": True})
        _session(response, plan.control_key(), request)
        return response

    @api.post("/connect", include_in_schema=False)
    def connect(request: Request, registration: str | None = None):
        try:
            if plan.control_key() or registration:
                require_owner(request)
            url = plan.authorize(request.url.port, registration)
        except PlanError as exc:
            raise HTTPException(400, str(exc)) from exc
        return sign_in_redirect(url)

    def sign_in_redirect(url: str):
        response = RedirectResponse(url, status_code=303)
        state = parse_qs(urlsplit(url).query)["state"][0]
        response.set_cookie(
            FLOW,
            hashlib.sha256(state.encode()).hexdigest(),
            max_age=600,
            path="/auth/callback",
            httponly=True,
            samesite="lax",
        )
        return response

    @router.get("/auth/callback", include_in_schema=False)
    def callback(request: Request):
        check_host(request)
        query = request.query_params
        proof = hashlib.sha256(query.get("state", "").encode()).hexdigest()
        if request.url.hostname != "127.0.0.1" or not secrets.compare_digest(
            proof.encode(), request.cookies.get(FLOW, "").encode()
        ):
            raise HTTPException(403, "Return to the same browser and restart sign-in.")
        try:
            first = plan.complete(query, str(request.url.replace(query="")))
        except PlanError as exc:
            if isinstance(exc, ExpiredCodeError) and exc.retry_url:
                return sign_in_redirect(exc.retry_url)
            # Never include codes, URL, upstream bodies or tokens in error messages.
            response = HTMLResponse(
                "<!doctype html><title>Selfplay Studio</title><p>"
                + html.escape(str(exc))
                + '</p><a href="/">Return to Studio</a>',
                status_code=400,
                headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"},
            )
            if isinstance(exc, PlanDisabledError):
                # Identity was verified. Pair this browser so it can request consent
                # for the saved registration without authorizing any plan usage.
                _session(response, plan.control_key(), request)
                response.delete_cookie(FLOW, path="/auth/callback")
            return response
        response = RedirectResponse("/auth/connected" + ("?first=1" if first else ""), 303)
        response.delete_cookie(FLOW, path="/auth/callback")
        _session(response, plan.control_key(), request)
        return response

    @router.get("/auth/connected", include_in_schema=False)
    def connected(request: Request):
        check_host(request)
        return FileResponse(STATIC / "studio-connected.html")

    @api.post("/disconnect/{key}")
    def disconnect(request: Request, key: str):
        require_owner(request)
        try:
            return {"revoked": plan.disconnect(key)}
        except PlanError as exc:
            raise HTTPException(400, str(exc)) from exc

    def reference_summary(path: Path) -> Path | None:
        try:
            summary = artifact_path(path, "summary.json")
            if summary and summary.stat().st_size <= MAX_REFERENCE_BYTES:
                return summary
        except OSError:
            pass
        return None

    def label_reference(row):
        # The browser can recognize an older retest without modifying the saved files.
        ref = (row.get("metrics") or {}).get("reference")
        if ref:
            ref.update(public_scale(ref))
        # A comparison uses status metrics. A reference needs a usable saved summary.
        row["can_reference"] = False
        if row["status"] != "completed":
            return
        try:
            if summary := reference_summary(jobs.folder(row["id"])):
                reference_values(summary)
                row["can_reference"] = True
        except (OSError, ValueError, RecursionError):
            pass  # Keep the run visible even if the summary is damaged or disappears.

    @api.get("")
    def list_jobs(brief: bool = False):
        rows = jobs.list()
        for row in rows:
            label_reference(row)
        if brief:
            summaries = []
            for row in rows:
                summary = {k: row[k] for k in BRIEF if k in row}
                metrics = row.get("metrics") or {}
                index = metrics.get("bushnell_index")
                if index is not None:
                    summary["bushnell_index"] = index
                    if check := public_check(metrics.get("prediction_check")):
                        summary["prediction_check"] = check
                    ref = metrics.get("reference")
                    if ref:
                        axes = ("x_reference_game", "y_reference_game", "reference_game")
                        summary["reference"] = {
                            k: ref[k] for k in (*axes, "reference_run") if k in ref
                        }
                summaries.append(summary)
            return summaries
        return rows

    @api.post("", status_code=202, dependencies=[Depends(unambiguous_json)])
    def create(design: Design, request: Request):
        """Submit a Markdown design. Explicitly authorize plan usage for new prose only."""
        try:
            if design.use_chatgpt:
                require_owner(request)
            exclude = {"reference_id", "markdown"}
            if not design.pause_after_build:
                if "playtest_moves" in design.model_fields_set:
                    raise HTTPException(422, "Playtest moves require a paused build.")
                exclude.update(("pause_after_build", "playtest_moves"))
            reference = None
            if design.reference_id:
                source = folder(design.reference_id)
                reference = reference_summary(source)
                if not reference or describe(source)["status"] != "completed":
                    raise HTTPException(409, "Choose a completed run with a summary up to 8 MiB.")
            return jobs.launch(
                **design.model_dump(exclude=exclude, exclude_none=True),
                text=design.markdown,
                reference=reference,
            )
        except NeedsRulingError as exc:
            raise HTTPException(422, dict(status="needs_input", review=exc.review)) from exc
        except (BusyError, Timeout) as exc:
            raise HTTPException(
                409, "A local run is active. Stop it or wait for it to finish."
            ) from exc
        except (PlanError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post(
        "/markdown",
        status_code=202,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "text/markdown": {"schema": {"type": "string", "maxLength": MAX_BYTES}}
                },
            }
        },
    )
    def create_from_file(
        request: Request,
        options: Annotated[Options, Query()],
        markdown: Annotated[str, Depends(markdown_body)],
    ):
        """Send a UTF-8 Markdown file as the request body. Put run options in the query."""
        # A query parser usually keeps the last duplicate value. Never infer
        # plan authorization from a conflicting pair or a loose boolean alias.
        consent = request.query_params.getlist("use_chatgpt")
        if consent and consent not in (["true"], ["false"]):
            raise HTTPException(422, "Send use_chatgpt once as true or false.")
        if len(request.query_params.getlist("expected_connection")) > 1:
            raise HTTPException(422, "Send only one expected_connection.")
        if len(request.query_params.getlist("build_mode")) > 1:
            raise HTTPException(422, "Send only one build_mode.")
        if len(request.query_params.getlist("compare_with")) > 1:
            raise HTTPException(422, "Choose one run to compare.")
        seeds = request.query_params.getlist("seed")
        if seeds and (len(seeds) > 1 or not seeds[0].isascii() or not seeds[0].isdigit()):
            raise HTTPException(422, "Send seed once as a nonnegative integer.")
        return create(Design(markdown=markdown, **options.model_dump()), request)

    @api.post("/{job}/stop")
    def stop(job: str, options: StopRequest | None = None):
        """Repeat safely. Force only after an explicit request for a pending stop."""
        folder(job)
        try:
            return {"stopping": jobs.stop(job, **(options.model_dump() if options else {}))}
        except BusyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except Timeout as exc:
            raise HTTPException(409, "The local worker is busy. Try again.") from exc

    @api.post("/{job}/retest", status_code=202)
    def retest(job: str, options: RetestRequest):
        """Evaluate a saved model in a new run without training or using ChatGPT."""
        folder(job)
        try:
            return jobs.retest(job, **options.model_dump(exclude_none=True))
        except (Timeout, BusyError) as exc:
            raise HTTPException(409, "A local worker is busy.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(409, "Could not read the model or save a new evaluation.") from exc

    @api.post("/{job}/train", status_code=202)
    def train(job: str, options: TrainRequest | None = None):
        """Train a checked build with its saved budget or a new plan, entirely locally."""
        folder(job)
        try:
            return jobs.train(job, **(options.model_dump(exclude_none=True) if options else {}))
        except FileNotFoundError as exc:
            raise HTTPException(404, "Run not found.") from exc
        except Timeout as exc:
            raise HTTPException(409, "A local worker is busy.") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(409, "Could not read or start the checked build.") from exc

    @api.post("/{job}/resume", status_code=202)
    def resume(job: str):
        folder(job)
        try:
            return jobs.resume(job)
        except (Timeout, BusyError) as exc:
            raise HTTPException(409, "A local worker is busy.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.get("/{job}")
    def status(job: str):
        path = folder(job)
        data = dict(describe(path), artifacts=[k for k in FILES if artifact_path(path, k)])
        data["can_reuse_rules"] = _validated_game(path, data) is not None
        label_reference(data)
        # Calculate the current recommendation even for older archived runs.
        lengths = data.get("validation_lengths", [])
        limit = data.get("opening_limit", data.get("opening"))
        if (
            data.get("status") == "completed"
            and type(limit) is int
            and isinstance(lengths, list)
            and all(type(n) is int and n > 0 for n in lengths)
        ):
            data["retest_standard_opening"] = standard_opening(limit, lengths)
        if data.get("unreadable"):
            return data
        data["lesson"] = lesson_for(data)
        data.pop("growth", None)
        if growth := growth_for(data):
            data["growth"] = growth
        attach_loss_curve(path, data)
        if data["stopping"]:
            data["can_force_stop"] = jobs.owns_worker(job)
        if "strength.json" in data["artifacts"]:
            data["strength"] = public_report(load(path / "strength.json"))
        elif (path / "strength" / "snapshots.json").is_file():
            # The benchmark collects snapshots during training, then runs the
            # independent bot checks after Bushnell has already been published.
            data["strength"] = {
                "pending": True,
                "checked": 0,
                "minutes": data["max_minutes"],
                "baseline": baseline(),
                "points": [],
            }
        return data

    @api.get("/{job}/metrics")
    def metrics(job: str):
        path = folder(job)
        if describe(path)["status"] != "completed" or not artifact_path(path, "summary.json"):
            raise HTTPException(409, "This run has no final metrics yet.")
        from selfplay.studio.predictions import attach_check

        summary = load(path / "summary.json")
        attach_check(path, summary)
        return display_summary(summary)

    @api.get("/{job}/comparison")
    def compare(job: str):
        selected = load(STATIC / "studio-example.json") if job == "demo" else describe(folder(job))
        try:
            return comparison(selected, jobs.list())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.get("/{job}/openings")
    def openings(job: str):
        """First moves from sampled training searches, in recording order."""
        path = folder(job)
        return JSONResponse(training_openings(path, describe(path)))

    @api.get("/{job}/replay/{sample}")
    def replay(job: str, sample: int):
        path = folder(job) / f"replay-{sample}.json"
        if sample < 1 or path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Replay has not been recorded.")
        from selfplay.studio.replay import present_replay

        return present_replay(load(path), read_status(path.parent))

    def evaluation_log(job: str) -> Path:
        path = folder(job)
        log = artifact_path(path, "games.jsonl")
        if not log or describe(path)["status"] != "completed":
            raise HTTPException(409, "Wait for evaluation to finish.")
        return log

    def length_points(job: str):
        if job == "demo":
            return load(STATIC / "studio-example.json")["points"]
        path = folder(job)
        log = artifact_path(path, "games.jsonl")
        if log is None or describe(path)["status"] != "completed":
            return None
        try:
            if log.stat().st_size > 64 * 1024**2:
                return None
            if (
                index := artifact_path(path, "evaluations.json")
            ) and index.stat().st_size > 4 * 1024**2:
                return None
            return index_for(log)
        except (OSError, KeyError, TypeError, ValueError, ArithmeticError):
            return None

    @api.get("/{job}/turns")
    def lengths(job: str):
        """Counts of games by number of played and effective turns, starting at zero."""
        from selfplay.studio.portable import turn_histograms

        counts = turn_histograms(length_points(job))
        if not counts:
            raise HTTPException(409, "Turn counts are unavailable for this run.")
        return counts

    @api.get("/{job}/games")
    def games(job: str):
        """One decision-volume and tension point per final evaluation game."""
        try:
            return JSONResponse(index_for(evaluation_log(job)))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, "This evaluation log cannot be indexed.") from exc

    @api.get("/{job}/cutoffs")
    def cutoffs(job: str):
        """Re-score the same games with other cutoffs, holding the reference axes fixed."""
        from selfplay.studio.cutoffs import cutoff_profile

        log = evaluation_log(job)
        summary = artifact_path(log.parent, "summary.json")
        if not summary:
            raise HTTPException(409, "Wait for evaluation to finish.")
        try:
            return cutoff_profile(log, summary)
        except BlockingIOError as exc:
            raise HTTPException(409, "Another cutoff calculation is running. Try again.") from exc
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            ArithmeticError,
            IndexError,
            AttributeError,
            RecursionError,
        ) as exc:
            raise HTTPException(
                409, "This evaluation is too large or incomplete for the cutoff chart."
            ) from exc

    @api.get("/{job}/lines")
    def lines(job: str):
        """Action IDs, recorded labels and moving players, in evaluation order."""
        try:
            return Response(line_payload(evaluation_log(job)), media_type="application/json")
        except LineError as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(409, "Could not read the recorded moves.") from exc

    @api.get("/{job}/games/{number}")
    def evaluation(job: str, number: int):
        """Inspect a one-based evaluation game independent of training samples."""
        try:
            log = evaluation_log(job)
            row = evaluation_row(log, number)
            from selfplay.studio.replay import present_replay

            tape = present_replay(replay_record(log, number, row), read_status(log.parent))
            summary = artifact_path(log.parent, "summary.json")
            explain_selections(tape, row, load(summary) if summary else None)
            return JSONResponse(tape)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise HTTPException(404, "This game has no complete replay.") from exc

    @api.post("/{job}/try")
    def play_saved_trial(job: str, trial: SavedTrial):
        """Play a checked build or completed custom game's saved rules without inference."""
        from selfplay.studio.rule_replay import try_saved_rules

        path = folder(job)
        state = read_status(path)
        design = None
        if state and state["status"] == "ready":
            try:
                design = ready_design(path, state)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        try:
            if design:
                return try_position(design, trial.moves, scan=trial.scan)
            return try_saved_rules(evaluation_log(job), trial.moves, trial.scan)
        except (IndexError, KeyError, TypeError, OSError, UnicodeError) as exc:
            raise HTTPException(409, "Could not read the saved rules.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/{job}/games/{number}/compare/{other}")
    def replay_under_rules(job: str, number: int, other: str):
        """Apply one recorded sequence to a different local ruleset, without inference."""
        from selfplay.studio.rule_replay import compare_rules

        left, right = evaluation_log(job), evaluation_log(other)
        try:
            result = compare_rules(left, number, right)
            payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
            return dict(result, fingerprint=hashlib.sha256(payload).hexdigest())
        except (IndexError, KeyError, TypeError, OSError, UnicodeError) as exc:
            raise HTTPException(409, "Could not read the recorded game and both rulesets.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.post("/{job}/games/{number}/try")
    def play_alternative(job: str, number: int, trial: Variation):
        """Play an alternative, then optionally check replies or ask the final model to move."""
        from selfplay.studio.variations import play_from

        log = evaluation_log(job)
        summary = artifact_path(log.parent, "summary.json")
        checkpoint = None if trial.scan else artifact_path(log.parent, "final.pt")
        if not summary:
            raise HTTPException(409, "This run needs its final results to play.")
        if not trial.scan and not checkpoint:
            raise HTTPException(409, "This run needs its final model and results to play.")
        try:
            return play_from(
                log,
                load(summary),
                read_status(log.parent),
                checkpoint,
                artifact_path(log.parent, "rules.js"),
                number,
                trial.move,
                trial.moves,
                trial.agent,
                scan=trial.scan,
            )
        except (IndexError, KeyError, TypeError, OSError, UnicodeError) as exc:
            raise HTTPException(409, "Could not open this saved position.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @api.get("/{job}/report.html", response_class=HTMLResponse)
    def report(
        job: str,
        request: Request,
        compare: Annotated[str | None, Query(pattern=r"^[a-f0-9]{32}$")] = None,
        game: Annotated[int, Query(ge=1)] = 1,
        move: Annotated[int | None, Query(ge=0)] = None,
    ):
        """Download replays with optional summary and turn counts from another run."""
        return build_report(job, request, compare, game, move)

    @api.post("/{job}/report.html", response_class=HTMLResponse)
    def report_with_replay(
        job: str,
        request: Request,
        replay: SharedReplay,
        compare: Annotated[str, Query(pattern=r"^[a-f0-9]{32}$")],
        game: Annotated[int, Query(ge=1)] = 1,
        move: Annotated[int | None, Query(ge=0)] = None,
    ):
        """Recheck a shared line and save its two visible boards in the comparison."""
        return build_report(job, request, compare, game, move, replay)

    def build_report(job, request, compare, game, move, replay=None):
        from selfplay.studio.offline import BUILD_SLOT, report_file
        from selfplay.studio.portable import comparison_summary, snapshot
        from selfplay.studio.reporting import same_model

        if len(request.query_params.getlist("compare")) > 1:
            raise HTTPException(422, "Choose one run to compare.")
        if compare == job:
            raise HTTPException(422, "Choose two different runs.")
        if not BUILD_SLOT.acquire(blocking=False):
            raise HTTPException(409, "Another report is being prepared. Try again in a moment.")
        try:
            source = describe(folder(compare)) if compare else None
            if source and source.get("mastery") and not source["mastery"][0].get("training_games"):
                attach_loss_curve(folder(compare), source)
            peer = comparison_summary(source) if source else None
            boards = None
            if replay is not None:
                if job == "demo" or not peer:
                    raise ValueError("Choose two completed custom games.")
                other = replay.source == "other"
                left, right = (compare, job) if other else (job, compare)
                line = replay_under_rules(left, replay.number, right)
                if line.pop("fingerprint") != replay.fingerprint:
                    raise ValueError("The boards changed. Reopen the shared replay before saving.")
                if replay.move >= len(line["pairs"]):
                    raise ValueError("Choose a move shown on both boards.")
                boards = dict(source="companion" if other else "offline", move=replay.move, **line)
            if job == "demo":
                run = load(STATIC / "studio-example.json")
                data = snapshot(run, None, game)
            else:
                log = evaluation_log(job)
                run = describe(log.parent)
                attach_loss_curve(log.parent, run)
                if strength := artifact_path(log.parent, "strength.json"):
                    run["strength"] = public_report(load(strength))
                data = snapshot(run, log, game)
                if data["game"] == "go9x9" and not run.get("method"):
                    data["legacy_ko"] = not artifact_path(log.parent, "evaluations.json")
            if move is not None and (
                data["selected"] != game or move > data["points"][game - 1]["moves"]
            ):
                raise ValueError("Choose a recorded move in this game.")
            return HTMLResponse(
                report_file(
                    data,
                    move,
                    companion=peer,
                    companion_points=length_points(compare) if compare else None,
                    shared_weights=job != "demo" and bool(source and same_model(run, source)),
                    open_comparison=peer is not None,
                    shared_replay=boards,
                ),
                headers={"Content-Disposition": 'attachment; filename="Selfplay-report.html"'},
            )
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            BUILD_SLOT.release()

    @api.get("/{job}/{filename}")
    def artifact(job: str, filename: str, reuse: bool = False):
        path = folder(job)
        if reuse and filename == "game.md":
            # Recheck at click time and return those exact bytes.
            bundle = _validated_game(path, describe(path))
            if bundle is None:
                raise HTTPException(409, "The validated rules are no longer available.")
            return Response(bundle, media_type="text/markdown")
        file = artifact_path(path, filename)
        if file is None:
            raise HTTPException(404, "File not available.")
        return FileResponse(file, filename=filename, media_type="application/octet-stream")

    router.include_router(api)
    return router


def add_studio(app: FastAPI, root: Path, *, account: ChatGPT | None = None, classic=False):
    app.include_router(studio_router(root, account=account, classic=classic))

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "studio.html")

    @app.middleware("http")
    async def privacy(request: Request, call_next):
        response = await call_next(request)
        page = request.url.path in {"/", "/static/studio.html", "/static/studio-connected.html"}
        if request.url.path.startswith((BASE, "/auth/")) or page:
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "same-origin" if page else "no-referrer"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; "
                "style-src 'self' 'unsafe-inline'; form-action 'self' https://auth.openai.com"
            )
        elif request.url.path.startswith("/static/studio") and request.url.path.endswith(
            (".js", ".css")
        ):
            # Revalidate the whole module graph after upgrading an installation.
            # StaticFiles can return a cheap 304 using its ETag on unchanged assets.
            response.headers["Cache-Control"] = "no-cache"
        return response


def create_studio_app(root: str | Path = "runs", *, account: ChatGPT | None = None):
    # The standalone launcher exposes only Studio routes, even in a source checkout.
    app = FastAPI(
        title="Selfplay Studio",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        description=(
            "Local single-user experiment API. Set X-Selfplay to studio on POST requests. "
            "Explicit plan usage also requires a paired cookie or X-Selfplay-User with the "
            "local pairing key. Use these credentials only on your own loopback server."
        ),
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    add_studio(app, Path(root), account=account)
    return app

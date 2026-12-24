from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from selfplay.dashboard.repository import RunRepository
from selfplay.play_app.catalog import StandalonePlayService


class CreateSessionRequest(BaseModel):
    game: str
    bot_id: str
    human_player: str | None = None


class ApplyMoveRequest(BaseModel):
    action: int


def create_play_app(
    root_dir: str | Path = "runs",
    frontend_dist: str | Path | None = None,
) -> FastAPI:
    repository = RunRepository(root_dir)
    service = StandalonePlayService(repository)
    app = FastAPI(title="Selfplay Play")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    resolved_frontend_dist = _resolve_frontend_dist(frontend_dist)
    assets_dir = None if resolved_frontend_dist is None else resolved_frontend_dist / "assets"
    favicon_path = (
        None if resolved_frontend_dist is None else resolved_frontend_dist / "favicon.svg"
    )
    if assets_dir is not None and assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="play-assets")

    @app.get("/", response_model=None)
    def index():
        if resolved_frontend_dist is None:
            return {"name": "selfplay-play-api", "status": "ok"}
        return FileResponse(resolved_frontend_dist / "index.html")

    @app.get("/favicon.svg", response_model=None)
    def favicon():
        if favicon_path is None or not favicon_path.exists():
            raise HTTPException(status_code=404, detail="favicon not found")
        return FileResponse(favicon_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/games")
    def list_games() -> list[dict]:
        return service.list_games()

    @app.get("/games/{game_name}/bots")
    def list_bots(game_name: str) -> dict:
        try:
            return service.list_bots(game_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/sessions")
    def create_session(request: CreateSessionRequest) -> dict:
        try:
            return service.create_session(
                game_name=request.game,
                bot_id=request.bot_id,
                human_player=request.human_player,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        try:
            return service.get_session(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/sessions/{session_id}/move")
    def apply_move(session_id: str, request: ApplyMoveRequest) -> dict:
        try:
            return service.apply_move(session_id, request.action)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/sessions/{session_id}/reset")
    def reset_session(session_id: str) -> dict:
        try:
            return service.reset_session(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def _resolve_frontend_dist(frontend_dist: str | Path | None) -> Path | None:
    if frontend_dist is None:
        candidate = Path(__file__).resolve().parents[3] / "apps" / "playground-web" / "dist"
    else:
        candidate = Path(frontend_dist)
    if not candidate.exists():
        return None
    return candidate.resolve()

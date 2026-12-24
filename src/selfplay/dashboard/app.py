from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from selfplay.dashboard.play import DashboardPlayService
from selfplay.dashboard.repository import RunRepository
from selfplay.dashboard.training import TrainingJobManager, build_config_schema
from selfplay.studio.api import add_studio


class CreatePlaySessionRequest(BaseModel):
    checkpoint: str
    human_player: str | None = None


class CreateArcadeSessionRequest(BaseModel):
    run_id: str
    checkpoint: str
    human_player: str | None = None


class ApplyPlayMoveRequest(BaseModel):
    action: int


class CreateTrainingJobRequest(BaseModel):
    config_text: str
    preset_id: str | None = None
    experiment_name: str | None = None
    checkpoint_dir: str | None = None
    resume_checkpoint: str | None = None


class SavePresetRequest(BaseModel):
    name: str
    config_text: str


class UpdatePresetRequest(BaseModel):
    config_text: str


def create_dashboard_app(
    root_dir: str | Path = "runs",
    config_dir: str | Path = "configs",
    workspace_dir: str | Path | None = None,
) -> FastAPI:
    repository = RunRepository(root_dir)
    play_service = DashboardPlayService(repository)
    training_manager = TrainingJobManager(
        root_dir=root_dir,
        config_dir=config_dir,
        workspace_dir=workspace_dir,
    )
    app = FastAPI(title="SelfPlay Dashboard")
    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    add_studio(app, Path(root_dir), classic=True)

    @app.get("/classic")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/arcade")
    def arcade() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/runs")
    def list_runs() -> list[dict]:
        return repository.list_runs()

    @app.get("/api/arcade/games")
    def list_arcade_games() -> list[dict]:
        return repository.list_arcade_games()

    @app.get("/api/training/presets")
    def list_training_presets() -> list[dict]:
        return training_manager.list_presets()

    @app.get("/api/training/presets/{preset_id:path}")
    def load_training_preset(preset_id: str) -> dict:
        try:
            return training_manager.load_preset(preset_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/training/presets")
    def save_training_preset(request: SavePresetRequest) -> dict:
        try:
            return training_manager.save_preset(request.name, request.config_text)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/training/presets/{preset_id:path}")
    def update_training_preset(preset_id: str, request: UpdatePresetRequest) -> dict:
        try:
            return training_manager.update_preset(preset_id, request.config_text)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/training/presets/{preset_id:path}")
    def delete_training_preset(preset_id: str) -> dict:
        try:
            training_manager.delete_preset(preset_id)
            return {"deleted": preset_id}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/training/schema")
    def get_training_schema() -> dict:
        return build_config_schema()

    @app.get("/api/training/jobs")
    def list_training_jobs() -> list[dict]:
        return training_manager.list_jobs()

    @app.post("/api/training/jobs")
    def create_training_job(request: CreateTrainingJobRequest) -> dict:
        try:
            return training_manager.launch_job(
                config_text=request.config_text,
                preset_id=request.preset_id,
                experiment_name=request.experiment_name,
                checkpoint_dir=request.checkpoint_dir,
                resume_checkpoint=request.resume_checkpoint,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/training/jobs/{job_id}/log")
    def get_training_job_log(job_id: str) -> PlainTextResponse:
        try:
            log_text = training_manager.read_log(job_id)
            return PlainTextResponse(log_text)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/logs/{job_id}")
    def log_viewer_page(job_id: str) -> HTMLResponse:
        return HTMLResponse(_LOG_VIEWER_HTML.replace("{{JOB_ID}}", job_id))

    @app.get("/api/runs/{run_id:path}/games")
    def list_games(run_id: str, limit: int = 0, offset: int = 0) -> dict:
        try:
            return repository.list_games(run_id, limit=limit, offset=offset)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id:path}/games/{file_name}")
    def load_game(run_id: str, file_name: str) -> dict:
        try:
            return repository.load_game(run_id, file_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id:path}/game")
    def load_game_query(run_id: str, file_name: str) -> dict:
        try:
            return repository.load_game(run_id, file_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id:path}/config")
    def get_run_config(run_id: str) -> PlainTextResponse:
        try:
            config_text = training_manager.get_run_config_text(run_id)
            return PlainTextResponse(config_text)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id:path}")
    def run_detail(run_id: str) -> dict:
        try:
            return repository.load_run_detail(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/runs/{run_id:path}/play")
    def create_play_session(run_id: str, request: CreatePlaySessionRequest) -> dict:
        try:
            return play_service.create_session(run_id, request.checkpoint, request.human_player)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arcade/sessions")
    def create_arcade_session(request: CreateArcadeSessionRequest) -> dict:
        try:
            return play_service.create_session(
                request.run_id,
                request.checkpoint,
                request.human_player,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/play/{session_id}")
    def load_play_session(session_id: str) -> dict:
        try:
            return play_service.get_session(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/play/{session_id}/move")
    def apply_play_move(session_id: str, request: ApplyPlayMoveRequest) -> dict:
        try:
            return play_service.apply_human_move(session_id, request.action)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/play/{session_id}/reset")
    def reset_play_session(session_id: str) -> dict:
        try:
            return play_service.reset_session(session_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


_LOG_VIEWER_HTML = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Training Log</title>
<style>
  *{margin:0;box-sizing:border-box}
  body{background:#111;color:#d4e4cf;font:13px/1.5 'SF Mono',ui-monospace,monospace;padding:0}
  .toolbar{position:sticky;top:0;z-index:1;display:flex;gap:12px;align-items:center;
    padding:10px 16px;background:#1a1a1a;border-bottom:1px solid #333}
  .toolbar h1{font-size:14px;font-weight:600;color:#8bc68a;flex:1}
  .toolbar label{font-size:12px;color:#999;display:flex;align-items:center;gap:6px}
  pre{padding:16px;white-space:pre-wrap;word-break:break-all}
</style>
</head>
<body>
<div class="toolbar">
  <h1 id="title">Log</h1>
  <label><input type="checkbox" id="follow" checked/> Follow</label>
</div>
<pre id="log">Loading...</pre>
<script>
const jobId="{{JOB_ID}}";
const logEl=document.getElementById("log");
const followEl=document.getElementById("follow");
const titleEl=document.getElementById("title");
let prev="";
async function poll(){
  try{
    const r=await fetch(`/api/training/jobs/${jobId}/log`);
    if(!r.ok){logEl.textContent="Error: "+r.statusText;return}
    const text=await r.text();
    if(text!==prev){prev=text;logEl.textContent=text;
      if(followEl.checked)window.scrollTo(0,document.body.scrollHeight)}
  }catch(e){logEl.textContent="Fetch failed: "+e.message}
}
fetch(`/api/training/jobs`).then(r=>r.json()).then(jobs=>{
  const job=jobs.find(j=>j.job_id===jobId);
  if(job)titleEl.textContent=`${job.experiment_name} — ${job.run_id}`;
});
poll();setInterval(poll,2000);
</script>
</body>
</html>
"""

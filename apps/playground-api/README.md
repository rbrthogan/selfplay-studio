# Playground API

The standalone play backend lives in the Python package at `selfplay.play_app`.

Development:

```bash
PYTHONPATH=src python -m uvicorn selfplay.play_app:create_play_app --factory --host 127.0.0.1 --port 8011
```

If `apps/playground-web/dist` exists, the API app serves that built frontend at `/` and keeps the play endpoints at:

- `GET /games`
- `GET /games/{game}/bots`
- `POST /sessions`
- `GET /sessions/{id}`
- `POST /sessions/{id}/move`
- `POST /sessions/{id}/reset`

Published bots live under `checkpoints/published/<game>/<run-id>/latest.pt`.

After the [research CLI setup](../../docs/research.md), replace `RUN_ID`
with the directory name of a completed run to add its best checkpoint to
the local store.

```sh
selfplay publish-best runs/RUN_ID
```

from __future__ import annotations

import json
from pathlib import Path

from selfplay.checkpoint_store import default_published_checkpoint_path, publish_best_checkpoint


def test_publish_best_checkpoint_defaults_to_published_store(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "connect4-demo"
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True)
    checkpoint_path = checkpoints_dir / "connect4-demo_iter_007.pt"
    checkpoint_path.write_text("weights", encoding="utf-8")
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "connect4-demo",
                "experiment_name": "connect4-demo",
                "game": "connect4",
                "latest_global_checkpoint": str(checkpoint_path),
            }
        ),
        encoding="utf-8",
    )

    published = publish_best_checkpoint(run_dir, workspace_dir=tmp_path)

    assert published == default_published_checkpoint_path(run_dir, workspace_dir=tmp_path)
    assert (
        published
        == tmp_path / "checkpoints" / "published" / "connect4" / "connect4-demo" / "latest.pt"
    )
    assert published.read_text(encoding="utf-8") == "weights"

from __future__ import annotations

from pathlib import Path

APP_JS = Path("src/selfplay/dashboard/static/app.js")


def test_metric_cards_render_raw_and_ema_overlay_from_one_global_alpha() -> None:
    source = APP_JS.read_text(encoding="utf-8")

    assert "const METRIC_EMA_ALPHA =" in source
    assert "function exponentialMovingAverageSeries(points, alpha = METRIC_EMA_ALPHA)" in source
    assert "name: `${spec.label} raw`" in source
    assert "name: `${spec.label} EMA`" in source
    assert "color: transparentizeColor(spec.color, 0.22)" in source
    assert "strokeWidth: 0.9" in source
    assert "strokeWidth: 3.8" in source


def test_static_apps_route_gyre_variant2_through_gyre_renderer() -> None:
    dashboard_source = APP_JS.read_text(encoding="utf-8")
    playground_source = Path("apps/playground-web/src/novelBoards.ts").read_text(encoding="utf-8")

    assert 'gyre_variant2: "Gyre' in dashboard_source
    assert '"gyre_variant2"' in playground_source
    for renderer_name in ("gyre", "gyre_variant1", "gyre_variant2", "gyre_variant3"):
        assert f'rendererName === "{renderer_name}"' in playground_source


def test_static_apps_route_gyre_rob_and_render_corner_obstacles() -> None:
    dashboard_source = APP_JS.read_text(encoding="utf-8")
    dashboard_renderer = Path("src/selfplay/dashboard/static/replay/gyre.js").read_text(
        encoding="utf-8"
    )
    playground_source = Path("apps/playground-web/src/novelBoards.ts").read_text(encoding="utf-8")

    assert "gyre_rob" in dashboard_source
    assert "gyre_rob" in playground_source
    assert "blocked_squares" in dashboard_renderer
    assert "gyre-blocked-cell" in dashboard_renderer
    assert "gyre-blocked-cell" in playground_source

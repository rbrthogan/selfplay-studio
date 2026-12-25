"""Keep the published film, sources and scores in sync with the Studio package."""

import json
import math
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class LandingPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = set()
        self.link = None
        self.previews = {}
        self.details = {}
        self.rows = {}
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in {"img", "script", "iframe"}:
            assert not urlparse(values.get("src", "")).netloc
        if tag == "a":
            self.link = values.get("href")
        if tag == "img" and self.link:
            self.previews[values["src"]] = self.link
        for key in ("src", "poster", "href"):
            if key in values:
                url = urlparse(values[key])
                if url.path and not url.netloc:
                    self.assets.add(url.path)
        if tag == "tr" and "data-scores" in values:
            self.row = values["data-scores"].split(",")
        if tag in {"td", "th"}:
            self.cell = tag
            self.precise = values.get("title")

    def handle_data(self, data):
        if self.row and self.cell and data.strip():
            if self.cell == "th":
                self.rows[data.strip()] = self.row
            else:
                assert self.precise == self.row[-1]
                self.details[self.precise] = data.strip()

    def handle_endtag(self, tag):
        if tag == "a":
            self.link = None
        if tag == "tr":
            self.row = None
        if tag == self.cell:
            self.cell = None


def landing_page():
    page = LandingPage()
    page.feed((DOCS / "index.html").read_text(encoding="utf-8"))
    return page


def test_page_displays_the_last_measured_point_in_each_tier():
    games = json.loads((ROOT / "src/selfplay/studio/classic-games.json").read_bytes())
    tiers = ("Nano", "Micro", "Small", "Medium", "Large", "XLarge")
    expected = {}
    for game in games:
        final = {point["tier"]: point for point in game["mastery"]}
        assert all(final[t]["games"] == 500 for t in tiers)
        expected[game["title"]] = [f"{final[t]['bushnell_index']:.5f}" for t in tiers]
    page = landing_page()
    assert page.rows == expected
    assert page.details == {
        f"{g['metrics']['bushnell_index']:.5f}": f"{g['metrics']['bushnell_index']:.3f}"
        for g in games
    }


def test_method_preview_links_the_cover_and_article_without_remote_scripts():
    url = "https://substack.com/@roberthogan2/note/p-198251727?r=w7vj"
    cover = "images/creative-invention.jpg"
    assert landing_page().previews[cover] == url
    assert (DOCS / cover).read_bytes().startswith(b"\xff\xd8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    page = LandingPage()
    page.feed(readme)
    assert page.previews["docs/" + cover] == url
    assert f"[**Creative invention with AI**]({url})" in readme
    assert "Creative invention with AI" in (DOCS / "index.html").read_text(encoding="utf-8")


def test_all_published_scores_use_both_raw_axes_of_the_same_go_xl_checkpoint():
    studio = ROOT / "src/selfplay/studio"
    games = json.loads((studio / "classic-games.json").read_bytes())
    go = next(g for g in games if g["game"] == "go9x9")
    base = go["mastery"][-1]
    assert base["tier"] == "XLarge" and base["games"] == 500
    ref = json.loads((studio / "human-games.json").read_bytes())["normalization"][
        "decision_tension"
    ]
    assert ref["decision_volume"] == base["Mean_Effective_Decision_Volume"]
    assert ref["tension"] == base["Mean_Tension"]
    assert ref["x_reference_game"] == ref["y_reference_game"] == "go9x9"
    assert base["bushnell_index"] == go["metrics"]["bushnell_index"] == 1
    assert go["mastery"][0]["bushnell_index"] > 1
    assert sum(len(g["mastery"]) for g in games) == 60
    for game in games:
        final = game["metrics"]
        assert final["reference"] == ref
        assert final["bushnell_index"] == game["mastery"][-1]["bushnell_index"]
        for point in game["mastery"] + [final]:
            x = point["Mean_Effective_Decision_Volume"] / base["Mean_Effective_Decision_Volume"]
            y = point["Mean_Tension"] / base["Mean_Tension"]
            assert math.isclose(point["bushnell_index"], 2 / (1 / x + 1 / y), rel_tol=1e-14)
        assert final["normalized_decision_volume"] == x
        assert final["normalized_tension"] == y


def test_web_assets_are_local_and_include_captions_and_font_licenses():
    assets = landing_page().assets
    assert {"film.en.vtt", "selfplay-studio.mp4", "poster.jpg"} <= assets
    assert all((DOCS / path).exists() for path in assets)
    assert (DOCS / "film.en.vtt").read_bytes().startswith(b"WEBVTT")
    movie = (DOCS / "selfplay-studio.mp4").read_bytes()
    assert movie[4:8] == b"ftyp" and 0 < movie.index(b"moov") < movie.index(b"mdat")
    static = ROOT / "src/selfplay/dashboard/static"
    for family in ("Archivo", "Onest"):
        for name in (f"{family}-LICENSE.txt", f"{family.lower()}.woff2"):
            assert (DOCS / "fonts" / name).read_bytes() == (static / "fonts" / name).read_bytes()


def test_packaged_examples_use_public_identifiers():
    source = ROOT / "src/selfplay"
    demo = json.loads((source / "dashboard/static/studio-example.json").read_bytes())
    preview = json.loads((source / "studio/go9x9-preview.json").read_bytes())
    assert demo["id"] == demo["metrics"]["id"] == "demo"
    assert "source_run" not in demo
    assert preview["id"] == "go9x9-preview"

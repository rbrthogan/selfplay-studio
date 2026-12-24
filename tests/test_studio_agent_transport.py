"""Exercise an approved build through Studio, the worker and signed mock account."""

import json

import httpx
import pytest
from test_studio_chatgpt import HEADERS, Identity, client, complete, start
from test_studio_scenarios import ORRERY, REVISED, ROTATE, SPOKE

from selfplay.studio import design
from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import API, TOKEN, ChatGPT
from selfplay.studio.jobs import Jobs, describe, load, save
from selfplay.studio.worker import execute

DESIGN = (EXAMPLES / "orrery.md").read_text(encoding="utf-8")
CASES = json.dumps({"cases": [ROTATE, SPOKE]})
ACCEPT = '{"accept":true}'
ENGINE = ORRERY.strip()
WRONG = REVISED.strip()


def _event(kind, **fields):
    return ("data: " + json.dumps(dict(type="response." + kind, **fields)) + "\n\n").encode()


class Issuer(Identity):
    """Keep the real ID-token verification, refresh, model selection and SSE parser."""

    def __init__(self):
        super().__init__()
        self.replies = [ENGINE, CASES, ACCEPT]
        self.posts = []
        self.catalogs = 0
        self.revoked = False
        self.hook = lambda stage, number: None

    def request(self, request):
        url = str(request.url)
        if url == TOKEN and self.revoked and b"grant_type=refresh_token" in request.content:
            return httpx.Response(400, json={"error": "invalid_grant"})
        if url == API + "/models":
            self.catalogs += 1
            self.hook("catalog", self.catalogs)
        if url != API + "/responses":
            return super().request(request)
        self.posts.append(request)
        number = len(self.posts)
        if number > len(self.replies):
            pytest.fail("The worker sent an extra inference request")
        return httpx.Response(
            200, content=self.events(number), headers={"content-type": "text/event-stream"}
        )

    def events(self, number):
        reply = self.replies[number - 1]
        yield _event("output_item.added", output_index=0, item={"phase": "commentary"})
        yield _event("output_text.delta", output_index=0, delta="private commentary")
        yield _event("output_text.delta", output_index=1, delta=reply[:8])
        self.hook("stream", number)
        yield _event("output_text.delta", output_index=1, delta=reply[8:])
        yield _event("completed", response={"status": "completed"})


class Studio:
    def __init__(self, root, account, issuer, browser, peer):
        self.root, self.account, self.issuer = root, account, issuer
        self.browser, self.peer = browser, peer
        self.handoffs = []
        self.key = self.sign_in()
        self.options = dict(
            device="cpu",
            profile="extended",
            build_mode="agent",
            use_chatgpt=True,
            expected_connection=self.key,
        )

    def sign_in(self, suffix=""):
        query = start(self.browser, self.issuer, suffix)
        assert complete(self.browser, self.issuer, query).status_code == 303
        return self.account.status()["active"]

    @property
    def paired_headers(self):
        return {**HEADERS, "X-Selfplay-User": self.account.control_key()}

    def submit(self, *, markdown=False):
        if markdown:
            response = self.peer.post(
                BASE + "/markdown",
                params=self.options,
                headers={**self.paired_headers, "Content-Type": "text/markdown"},
                content=DESIGN,
            )
        else:
            response = self.browser.post(
                BASE, headers=HEADERS, json=dict(markdown=DESIGN, **self.options)
            )
        assert response.status_code == 202, response.text
        job = response.json()
        assert self.key not in response.text
        assert job["build_limit"] == design.AGENT_LIMIT == 5
        assert job["build_mode"] == "agent"
        self.path = self.root / ".studio" / job["id"]
        self.url = BASE + "/" + job["id"]

    def train(self, run, game):
        # Stop exactly at the boundary with the real learner.
        self.handoffs.append((run.data["stage"], game.name))
        raise KeyboardInterrupt

    def status(self):
        response = self.peer.get(self.url)
        assert response.status_code == 200
        assert self.key not in response.text
        job = response.json()
        assert "connection" not in job and not any("generation" in key for key in job)
        return job

    def assert_blocked(self, count, status="failed"):
        job = self.status()
        assert job["status"] == status
        assert len(self.issuer.posts) == count
        assert not self.handoffs and not job["can_reuse_rules"]
        for filename in ("rules.js", "game.md", "cases.json"):
            assert not (self.path / filename).exists()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    def offline(*args):
        pytest.fail("Unexpected external HTTP request")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", offline)
    issuer = Issuer()
    root = tmp_path / "runs"

    def account():
        return ChatGPT(tmp_path / "private", transport=httpx.MockTransport(issuer.request))

    # Separate Studio and worker instances share only the on-disk account and run.
    monkeypatch.setattr(Jobs, "_start", lambda jobs, path: describe(path))
    monkeypatch.setattr(design, "ChatGPT", account)
    owner = account()
    with (
        client(create_studio_app(root, account=owner)) as browser,
        client(create_studio_app(root, account=account())) as peer,
    ):
        session = Studio(root, owner, issuer, browser, peer)
        monkeypatch.setattr("selfplay.studio.curriculum.train", session.train)
        yield session


def test_signed_build_streams_separate_requests_and_hands_off_to_training(studio):
    issuer = studio.issuer
    issuer.replies = [WRONG, CASES, ENGINE, ACCEPT]
    studio.submit()
    assert execute(studio.path) == 130
    assert studio.handoffs == [("Training", studio.status()["game"])]
    assert issuer.catalogs == len(issuer.posts) == 4
    assert sum(b"grant_type=refresh_token" in req.content for req in issuer.calls) == 1
    bodies = []
    for request in issuer.posts:
        assert request.method == "POST"
        assert request.headers["authorization"] == "Bearer renewed"
        body = json.loads(request.content)
        assert set(body) == {"model", "instructions", "input", "store", "stream"}
        assert body["model"] == "chosen" and body["store"] is False and body["stream"] is True
        (message,) = body["input"]
        assert message["role"] == "user"
        assert json.loads(message["content"])["design"] == DESIGN
        bodies.append(body)

    assert len({body["instructions"] for body in bodies}) == 4
    assert WRONG not in bodies[1]["instructions"]  # Independent rules predictions.
    job = studio.status()
    assert job["requests"] == 4 and job["model"] == "chosen"
    assert job["can_reuse_rules"]
    assert (studio.path / "rules.js").read_text(encoding="utf-8") == ENGINE
    public = json.dumps([job, bodies])
    for secret in (
        studio.key,
        studio.account.control_key(),
        issuer.subject,
        "private commentary",
        "rotated",
        "old-refresh",
        "me@example.test",
    ):
        assert secret not in public


def test_approval_must_be_explicit_paired_and_current(studio):
    data = dict(markdown=DESIGN, **studio.options)
    assert studio.peer.post(BASE, headers=HEADERS, json=data).status_code == 403
    missing = {key: value for key, value in data.items() if key != "use_chatgpt"}
    assert studio.browser.post(BASE, headers=HEADERS, json=missing).status_code == 400
    for changes, status in (
        ({"use_chatgpt": False}, 400),
        ({"use_chatgpt": "true"}, 422),
        ({"expected_connection": "stale"}, 400),
    ):
        response = studio.browser.post(BASE, headers=HEADERS, json=data | changes)
        assert response.status_code == status
    assert not list(studio.root.rglob("status.json"))
    assert not studio.issuer.posts and not studio.issuer.catalogs


@pytest.mark.parametrize(
    ("field", "earlier"),
    [("use_chatgpt", False), ("build_mode", "direct"), ("expected_connection", "stale")],
)
def test_ambiguous_permissions_cannot_authorize_agent_requests(studio, field, earlier):
    # The last value by itself would authorize spending the larger request allowance.
    params = [(field, earlier), *studio.options.items()]
    response = studio.browser.post(
        BASE + "/markdown",
        params=params,
        content=DESIGN,
        headers={**HEADERS, "Content-Type": "text/markdown"},
    )
    assert response.status_code == 422
    targets = {BASE: dict(markdown=DESIGN, **studio.options)}
    if field != "build_mode":
        targets[BASE + "/review"] = dict(
            markdown=DESIGN, use_chatgpt=True, expected_connection=studio.key
        )
    for path, data in targets.items():
        body = json.dumps({field: earlier})[:-1] + "," + json.dumps(data)[1:]
        response = studio.browser.post(
            path, content=body, headers={**HEADERS, "Content-Type": "application/json"}
        )
        assert response.status_code == 422
    assert not list(studio.root.rglob("status.json"))
    assert not studio.issuer.posts and not studio.issuer.catalogs


def test_revoked_refresh_between_approval_and_dispatch_blocks_disclosure(studio):
    studio.submit()
    studio.issuer.revoked = True
    assert execute(studio.path) == 1
    studio.assert_blocked(0)
    assert studio.issuer.catalogs == 0
    assert studio.account.status()["active"] is None


def test_switching_accounts_after_approval_cannot_charge_the_new_account(studio):
    studio.submit()
    studio.issuer.subject = "second-subject"
    studio.issuer.client_id = "second-registration"
    new_key = studio.sign_in()
    assert new_key and new_key != studio.key
    assert execute(studio.path) == 1
    studio.assert_blocked(0)
    assert studio.issuer.catalogs == 0
    assert studio.account.status()["active"] == new_key


def test_fresh_markdown_approval_after_reconnecting_same_registration_works(studio):
    reply = studio.peer.post(BASE + "/disconnect/" + studio.key, headers=studio.paired_headers)
    assert reply.json() == {"revoked": True}
    assert studio.sign_in("?registration=" + studio.key) == studio.key
    studio.submit(markdown=True)
    assert execute(studio.path) == 130
    assert len(studio.handoffs) == 1
    assert len(studio.issuer.posts) == studio.status()["requests"] == 3


@pytest.mark.parametrize(
    ("failure", "message"),
    [(None, "complete implementation"), ("usage_limit_reached", "limit reached")],
)
def test_an_accept_delta_without_stream_completion_never_publishes_or_retries(
    studio, failure, message
):
    studio.submit()
    events = studio.issuer.events

    def interrupted(number):
        if number != 3:
            yield from events(number)
            return
        yield _event("output_text.delta", delta=ACCEPT)
        if failure:
            error = dict(code=failure, message="private error from provider")
            yield _event("failed", response=dict(error=error))

    studio.issuer.events = interrupted
    assert execute(studio.path) == 1
    studio.assert_blocked(3)
    job = studio.status()
    assert job["requests"] == studio.issuer.catalogs == 3
    assert job["build_steps"][-1]["state"] == "failed"
    assert message in job["detail"]
    assert "private error" not in json.dumps(job)


@pytest.mark.parametrize("change", ["disconnect", "reconnect", "replace"])
@pytest.mark.parametrize(
    ("stage", "number", "sent"), [("stream", 1, 1), ("catalog", 2, 1), ("stream", 3, 3)]
)
def test_grant_change_invalidates_inflight_answer_and_later_requests(
    studio, change, stage, number, sent
):
    studio.submit()
    events = []

    def replace_grant(phase, current):
        if (phase, current) != (stage, number):
            return
        if change != "replace":
            response = studio.peer.post(
                BASE + "/disconnect/" + studio.key, headers=studio.paired_headers
            )
            events.append(response.json())
        if change != "disconnect":
            events.append(studio.sign_in("?registration=" + studio.key))

    studio.issuer.hook = replace_grant
    assert execute(studio.path) == 1
    assert (
        events
        == {
            "disconnect": [{"revoked": True}],
            "reconnect": [{"revoked": True}, studio.key],
            "replace": [studio.key],
        }[change]
    )
    assert studio.account.status()["active"] == (None if change == "disconnect" else studio.key)
    studio.assert_blocked(sent)
    assert studio.issuer.catalogs == studio.status()["requests"] == number


@pytest.mark.parametrize(("stage", "number", "sent"), [("catalog", 2, 1), ("stream", 3, 3)])
def test_reattached_stop_aborts_lookup_or_acceptance_without_further_use(
    studio, stage, number, sent
):
    studio.submit()
    stops = []

    def stop(phase, current):
        if (phase, current) != (stage, number):
            return
        url = studio.url + "/stop"
        stops.append(studio.peer.post(url, headers=HEADERS).json())
        job = studio.status()
        stops.append((job["stopping"], job["can_force_stop"], job["requests"]))
        stops.append(studio.peer.post(url, headers=HEADERS, json={"force": True}).status_code)

    studio.issuer.hook = stop
    assert execute(studio.path) == 130
    assert stops == [{"stopping": True}, (True, False, number), 409]
    studio.assert_blocked(sent, "stopped")


def test_exhausted_run_cannot_spend_more_on_resume_or_worker_restart(studio):
    studio.submit()
    revisions = [ENGINE + f"\n// revision {i}" for i in range(3)]
    studio.issuer.replies = [ENGINE, CASES, *revisions, ACCEPT]
    assert execute(studio.path) == 1
    studio.assert_blocked(5)
    assert studio.status()["requests"] == 5
    assert studio.browser.post(studio.url + "/resume", headers=HEADERS).status_code == 400
    # Simulate relaunch after a crash between recording an answer and finalizing the run.
    path = studio.path / "status.json"
    save(path, {**load(path), "status": "running"})
    assert execute(studio.path) == 1
    studio.assert_blocked(5)
    assert studio.issuer.catalogs == 5

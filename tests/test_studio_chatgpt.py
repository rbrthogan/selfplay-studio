from __future__ import annotations

import hashlib
import json
import os
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from selfplay.studio import design
from selfplay.studio.api import BASE, EXAMPLES, create_studio_app
from selfplay.studio.chatgpt import (
    API,
    DYNAMIC,
    ISSUER,
    SCOPE,
    TOKEN,
    ChatGPT,
    PlanError,
    _events,
)
from selfplay.studio.jobs import Jobs, describe
from selfplay.studio.worker import execute

ORIGIN = "http://127.0.0.1:8000"
HEADERS = {"Origin": ORIGIN, "X-Selfplay": "studio"}


class Identity:
    """Simulated issuer, including a signed ID token and a rotating refresh token."""

    def __init__(self):
        self.private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.calls = []
        self.subject = "local-subject"
        self.permission = SCOPE
        self.nonce = ""
        self.revocation = 200
        self.renewable = "old-refresh"
        self.client_id = "issued"

    def request(self, request: httpx.Request):
        self.calls.append(request)
        url = str(request.url)
        if url == TOKEN:
            form = parse_qs(request.content.decode())
            assert form["resource"] == [API]
            assert form["client_id"] == [self.client_id]
            if form["grant_type"] == ["refresh_token"]:
                assert form["refresh_token"] == ["old-refresh"]
                assert "scope" not in form
                self.renewable = "rotated"
                return httpx.Response(
                    200,
                    json=dict(
                        token_type="Bearer",
                        expires_in=600,
                        access_token="renewed",
                        refresh_token="rotated",
                    ),
                )
            assert form["redirect_uri"] == [ORIGIN + "/auth/callback"]
            assert "code_verifier" in form and "client_secret" not in form
            claims = {
                "sub": self.subject,
                "email": "me@example.test",
                "nonce": self.nonce,
                "iss": ISSUER,
                "aud": self.client_id,
                "exp": int(time.time()) + 600,
            }
            identity = jwt.encode(claims, self.private, algorithm="RS256", headers={"kid": "id"})
            return httpx.Response(
                200,
                json=dict(
                    token_type="Bearer",
                    expires_in=5,
                    id_token=identity,
                    access_token="expires-now",
                    scope=self.permission,
                    refresh_token="old-refresh",
                ),
            )
        if url.endswith("/jwks.json"):
            public = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.private.public_key()))
            return httpx.Response(200, json={"keys": [{**public, "kid": "id", "alg": "RS256"}]})
        if url.endswith("/openid-configuration"):
            return httpx.Response(200, json={"revocation_endpoint": ISSUER + "/revoke"})
        if url == ISSUER + "/revoke":
            assert parse_qs(request.content.decode()) == {
                "token": [self.renewable],
                "token_type_hint": ["refresh_token"],
                "client_id": [self.client_id],
            }
            return httpx.Response(self.revocation)
        assert request.headers["Authorization"] == "Bearer renewed"
        if url == API + "/models":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"slug": "hidden", "visibility": "hide"},
                        {"slug": "chosen", "visibility": "list"},
                    ]
                },
            )
        assert url == API + "/responses"
        assert json.loads(request.content) == {
            "store": False,
            "stream": True,
            "model": "chosen",
            "instructions": "rules",
            "input": [{"role": "user", "content": "design"}],
        }
        return httpx.Response(
            200,
            text=(
                "event: response.output_text.delta\n"
                'data: {"type":"response.output_text.delta","delta":"const "}\n\n'
                'data: {"type":"response.output_text.delta","delta":"spec = {};"}\n\n'
                'data: {"type":"response.completed"}\n\n'
            ),
        )


def client(app):
    return TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 19030), follow_redirects=False)


@pytest.fixture()
def sign_in(tmp_path):
    issuer = Identity()
    account = ChatGPT(tmp_path / "private", transport=httpx.MockTransport(issuer.request))
    app = create_studio_app(tmp_path / "jobs", account=account)
    return app, account, issuer


def start(browser, issuer, suffix=""):
    response = browser.post(BASE + "/connect" + suffix, headers={"Origin": ORIGIN})
    assert response.status_code == 303
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    location = urlsplit(response.headers["location"])
    assert location.netloc == "auth.openai.com"
    query = parse_qs(location.query)
    issuer.nonce = query["nonce"][0]
    assert query["code_challenge_method"] == ["S256"]
    assert SCOPE in query["scope"][0].split()
    assert query["redirect_uri"] == [ORIGIN + "/auth/callback"]
    return query


def test_plan_flow_private_refresh_and_disconnect(sign_in):
    app, account, issuer = sign_in
    browser = client(app)
    query = start(browser, issuer)
    assert query["client_id"] == [DYNAMIC]
    assert query["agent_name_hint"] == ["Selfplay Studio"]
    state = query["state"][0]
    verifier = account.pending[state].verifier
    assert hashlib.sha256(verifier.encode()).digest() == jwt.utils.base64url_decode(
        query["code_challenge"][0].encode()
    )
    params = {"state": state, "code": "code", "client_id": "issued"}
    outsider = client(app)
    assert outsider.get("/auth/callback", params=params).status_code == 403
    assert not issuer.calls
    response = browser.get("/auth/callback", params=params)
    assert response.status_code == 303 and response.headers["location"] == "/auth/connected?first=1"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert account.control_key() not in response.headers["set-cookie"]
    paired = client(app)
    auth = {**HEADERS, "X-Selfplay-User": account.control_key()}
    assert paired.post(BASE + "/pair", headers=auth).status_code == 200
    assert paired.get(BASE + "/system").json()["chatgpt"]["paired"]
    other_port = TestClient(app, base_url="http://127.0.0.1:8898", client=("127.0.0.1", 19030))
    other_port.cookies.update(paired.cookies)
    assert other_port.get(BASE + "/system").json()["chatgpt"]["needs_pairing"]
    assert browser.get("/auth/callback", params=params).status_code == 403
    if os.name == "posix":
        assert account.path.stat().st_mode & 0o077 == 0
        assert account.control_path.stat().st_mode & 0o077 == 0
    system = browser.get(BASE + "/system")
    key = system.json()["chatgpt"]["active"]
    assert key and "me@example.test" in system.text
    for secret in (
        "old-refresh",
        "expires-now",
        "id_token",
        "local-subject",
        account.control_key(),
    ):
        assert secret not in system.text
    assert "me@example.test" not in outsider.get(BASE + "/system").text
    assert outsider.post(BASE + "/disconnect/" + key, headers=HEADERS).status_code == 403
    assert outsider.post(BASE + "/connect", headers=HEADERS).status_code == 403
    assert (
        outsider.post(
            BASE, headers=HEADERS, json={"markdown": "Test", "use_chatgpt": True}
        ).status_code
        == 403
    )
    second = start(browser, issuer, "?registration=" + key)
    assert second["client_id"] == ["issued"] and "agent_name_hint" not in second
    assert second["ext_agent_host_id"] == query["ext_agent_host_id"]
    assert second["nonce"] != query["nonce"] and second["id_token_hint"]
    response = browser.get("/auth/callback", params={"state": second["state"][0], "code": "new"})
    assert response.headers["location"] == "/auth/connected"
    assert account.implement(key, "rules", "design") == ("const spec = {};", "chosen")
    assert account.implement(key, "rules", "design") == ("const spec = {};", "chosen")
    assert "old-refresh" not in account.path.read_text()
    assert sum(b"grant_type=refresh_token" in req.content for req in issuer.calls) == 1
    assert browser.post(BASE + "/disconnect/" + key, headers=HEADERS).json() == {"revoked": True}
    assert account.status()["active"] is None
    assert "rotated" not in account.path.read_text()
    assert "issued" in account.path.read_text()
    with pytest.raises(PlanError, match="Connect"):
        account.implement(key, "rules", "design")


@pytest.mark.parametrize("reason", ["wrong_nonce", "missing_scope", "no_client", "denied", "state"])
def test_callback_rejects_incomplete_identity_or_consent(sign_in, reason):
    app, account, issuer = sign_in
    browser = client(app)
    query = start(browser, issuer)
    params = {"state": query["state"][0], "code": "never-echo", "client_id": "issued"}
    if reason == "wrong_nonce":
        issuer.nonce = "wrong"
    elif reason == "missing_scope":
        issuer.permission = "openid"
    elif reason == "no_client":
        params.pop("client_id")
    elif reason == "denied":
        params["error"] = "access_denied"
    elif reason == "state":
        params["state"] = "invalid"
    response = browser.get("/auth/callback", params=params)
    assert response.status_code in {400, 403}
    assert "never-echo" not in response.text
    assert "old-refresh" not in account.path.read_text()
    assert account.status()["active"] is None
    assert all(str(req.url) != API + "/responses" for req in issuer.calls)


@pytest.mark.parametrize("expires_again", [False, True])
def test_expired_first_code_reauthorizes_the_issued_client_only_once(sign_in, expires_again):
    app, account, issuer = sign_in
    browser = client(app)
    codes = []

    def serve(request):
        if str(request.url) == TOKEN:
            form = parse_qs(request.content.decode())
            assert form["client_id"] == ["issued"]
            codes.extend(form["code"])
            if len(codes) == 1 or expires_again:
                return httpx.Response(400, json={"error": "invalid_grant"})
        return issuer.request(request)

    account.transport = httpx.MockTransport(serve)
    original = start(browser, issuer)
    response = complete(browser, issuer, original)
    assert response.status_code == 303
    assert response.headers["referrer-policy"] == "no-referrer"
    retry = urlsplit(response.headers["location"])
    assert retry.netloc == "auth.openai.com"
    query = parse_qs(retry.query)
    assert query["client_id"] == ["issued"] and "agent_name_hint" not in query
    assert query["ext_agent_host_id"] == original["ext_agent_host_id"]
    assert query["redirect_uri"] == original["redirect_uri"]
    for field in ("state", "nonce", "code_challenge"):
        assert query[field] != original[field]
    assert account.control_key() is None
    assert account.status()["active"] is None
    issuer.nonce = query["nonce"][0]
    response = browser.get("/auth/callback", params={"state": query["state"][0], "code": "fresh"})
    assert codes == ["code", "fresh"]
    assert len(account.status()["accounts"]) == 1
    if expires_again:
        assert response.status_code == 400
        assert account.status()["active"] is None
        assert not account.pending
    else:
        assert response.headers["location"] == "/auth/connected?first=1"
        assert account.status()["active"]


def test_partial_streams_and_limits_never_become_rules():
    with pytest.raises(PlanError, match="complete implementation"):
        _events(['data: {"type":"response.output_text.delta","delta":"partial code"}'])
    with pytest.raises(PlanError, match="limit reached"):
        _events(['data: {"type":"error","code":"usage_limit_reached","message":"secret"}'])


def complete(browser, issuer, query):
    return browser.get(
        "/auth/callback",
        params={"state": query["state"][0], "code": "code", "client_id": issuer.client_id},
    )


@pytest.fixture()
def connected(sign_in):
    app, account, issuer = sign_in
    browser = client(app)
    assert complete(browser, issuer, start(browser, issuer)).status_code == 303
    return browser, account, issuer, account.status()["active"]


def test_verified_identity_without_plan_keeps_registration_for_explicit_consent(sign_in):
    app, account, issuer = sign_in
    browser = client(app)
    issuer.permission = "openid email"
    first = start(browser, issuer)
    response = complete(browser, issuer, first)
    assert response.status_code == 400
    assert "permission was not granted" in response.text
    disabled = browser.get(BASE + "/system").json()["chatgpt"]
    assert disabled["paired"] and disabled["active"] is None
    (saved,) = disabled["accounts"]
    assert saved["needs_consent"] and saved["connected"]
    assert not client(app).get(BASE + "/system").json()["chatgpt"]["accounts"]
    assert "old-refresh" not in account.path.read_text()
    with pytest.raises(PlanError, match="Connect"):
        account.implement(saved["id"], "rules", "design")
    issuer.permission = SCOPE
    second = start(browser, issuer, "?registration=" + saved["id"])
    assert "prompt" not in first
    assert second["prompt"] == ["consent"]
    assert second["client_id"] == ["issued"]
    assert second["ext_agent_host_id"] == first["ext_agent_host_id"]
    response = complete(browser, issuer, second)
    assert response.headers["location"] == "/auth/connected?first=1"
    assert account.status()["active"] == saved["id"]
    assert "prompt" not in start(browser, issuer, "?registration=" + saved["id"])


@pytest.mark.parametrize("confirmed", [True, False])
def test_identity_without_plan_ends_renewal_before_discarding_it(sign_in, confirmed, monkeypatch):
    app, account, issuer = sign_in
    browser = client(app)
    issuer.permission = "openid email offline_access"
    issuer.revocation = 200 if confirmed else 503
    monkeypatch.setattr(time, "sleep", lambda _: None)
    assert complete(browser, issuer, start(browser, issuer)).status_code == 400
    (saved,) = account.status()["accounts"]
    assert saved["needs_consent"] and account.status()["active"] is None
    assert "old-refresh" not in account.path.read_text()
    assert "expires-now" not in account.path.read_text()
    attempts = sum(str(req.url) == ISSUER + "/revoke" for req in issuer.calls)
    assert attempts == (1 if confirmed else 2)
    with pytest.raises(PlanError, match="Connect"):
        account.implement(saved["id"], "rules", "design")
    assert account.disconnect(saved["id"]) is confirmed
    assert not account.status()["accounts"][0]["connected"]


def test_same_email_in_second_workspace_preserves_active_account(connected):
    browser, account, issuer, key = connected
    issuer.client_id = "different-client"
    issuer.permission = "openid"
    assert complete(browser, issuer, start(browser, issuer)).status_code == 400
    assert account.status()["active"] == key
    active, disabled = account.status()["accounts"]
    assert active["id"] == key and not active["needs_consent"]
    assert disabled["id"] != key and disabled["needs_consent"]
    assert active["label"] != disabled["label"]


def test_returning_identity_cannot_replace_another_profile(connected):
    browser, account, issuer, key = connected
    before = account.path.read_bytes()
    issuer.subject = "someone-else"
    response = complete(browser, issuer, start(browser, issuer, "?registration=" + key))
    assert response.status_code == 400 and "identity did not match" in response.text
    assert account.path.read_bytes() == before


def test_parallel_first_signins_do_not_pair_two_browsers(sign_in):
    app, _, issuer = sign_in
    browser, other = client(app), client(app)
    unpaired = start(other, issuer)
    assert complete(browser, issuer, start(browser, issuer)).status_code == 303
    issuer.client_id = "another-client"
    issuer.nonce = unpaired["nonce"][0]
    assert complete(other, issuer, unpaired).status_code == 400
    assert not other.get(BASE + "/system").json()["chatgpt"]["paired"]


@pytest.mark.parametrize(
    ("status", "error", "terminal"),
    [
        (400, {"error": "invalid_grant"}, True),
        (401, {"error": {"code": "refresh_token_reused"}}, True),
        (503, {"detail": "private-message"}, False),
        (400, {"error": "invalid_client"}, False),
    ],
)
def test_refresh_failure_only_clears_confirmed_expired_credentials(
    connected, status, error, terminal
):
    browser, account, issuer, key = connected

    def reject(request):
        assert str(request.url) == TOKEN and b"grant_type=refresh_token" in request.content
        return httpx.Response(status, json=error)

    account.transport = httpx.MockTransport(reject)
    before = account.path.read_bytes()
    with pytest.raises(PlanError) as caught:
        account.implement(key, "rules", "design")
    assert "private-message" not in str(caught.value)
    if terminal:
        assert account.status()["active"] is None
        assert "old-refresh" not in account.path.read_text()
        query = start(browser, issuer, "?registration=" + key)
        assert query["client_id"] == ["issued"] and "id_token_hint" not in query
    else:
        assert account.status()["active"] == key and account.path.read_bytes() == before


def test_explicit_loss_of_plan_scope_on_refresh_stops_inference(connected):
    _, account, issuer, key = connected
    issuer.renewable = "replacement-without-plan"

    def refresh(request):
        if str(request.url) != TOKEN:
            return issuer.request(request)
        return httpx.Response(
            200,
            json=dict(
                token_type="Bearer",
                expires_in=600,
                access_token="renewed",
                refresh_token=issuer.renewable,
                scope="openid offline_access",
            ),
        )

    account.transport = httpx.MockTransport(refresh)
    with pytest.raises(PlanError, match="permission"):
        account.implement(key, "rules", "design")
    assert account.status()["active"] is None
    assert account.status()["accounts"][0]["needs_consent"]
    assert str(issuer.calls[-1].url) == ISSUER + "/revoke"
    assert issuer.renewable not in account.path.read_text()


def test_signout_in_another_studio_rejects_pending_callback_before_exchange(connected):
    browser, account, issuer, key = connected
    pending = start(browser, issuer, "?registration=" + key)
    other = ChatGPT(account.folder, transport=httpx.MockTransport(issuer.request))
    assert other.disconnect(key)
    before = len(issuer.calls)
    assert complete(browser, issuer, pending).status_code == 400
    assert len(issuer.calls) == before
    assert account.status()["active"] is None
    fresh = start(browser, issuer, "?registration=" + key)
    assert "id_token_hint" not in fresh
    assert complete(browser, issuer, fresh).status_code == 303
    assert account.status()["active"] == key


def test_signout_during_catalog_fetch_prevents_design_transmission(connected):
    _, account, issuer, key = connected

    def disconnect(request):
        response = issuer.request(request)
        if str(request.url) == API + "/models":
            assert account.disconnect(key)
        return response

    account.transport = httpx.MockTransport(disconnect)
    with pytest.raises(PlanError, match="Connect"):
        account.implement(key, "rules", "private-design")
    assert all(str(req.url) != API + "/responses" for req in issuer.calls)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_opt_in_via_api_from_streamed_rules_to_saved_report(
    connected, monkeypatch, device, tmp_path
):
    from selfplay.studio.devices import devices

    if device == "gpu" and all(item["id"] == "cpu" for item in devices()):
        pytest.skip("requires a local GPU")
    browser, account, issuer, key = connected
    prose = (EXAMPLES / "lanterns.md").read_text()
    sample = (EXAMPLES / "lanterns-offline.md").read_text()
    source = design.inspect_design(sample, EXAMPLES).source.strip()
    observed = []

    def stream(request):
        if str(request.url) != API + "/responses":
            return issuer.request(request)
        assert request.headers["authorization"] == "Bearer renewed"
        payload = json.loads(request.content)
        from selfplay.studio.semantic import CLARIFICATION_CONTRACT

        assert payload["model"] == "chosen"
        assert payload["instructions"] == design.CONTRACT + "\n" + CLARIFICATION_CONTRACT
        assert payload["store"] is False and payload["stream"] is True
        assert prose in payload["input"][0]["content"] and "tools" not in payload
        observed.append(payload)
        final = dict(
            type="message", phase="final_answer", content=[dict(type="output_text", text=source)]
        )
        note = dict(
            type="message", phase="commentary", content=[dict(type="output_text", text="Checking")]
        )
        events = [
            dict(type="response.output_text.delta", delta="Checking"),
            dict(type="response.output_text.delta", delta=source[:64]),
            dict(type="response.output_text.delta", delta=source[64:]),
            dict(
                type="response.completed", response=dict(status="completed", output=[note, final])
            ),
        ]
        content = "".join(f"data: {json.dumps(item)}\n\n" for item in events)
        return httpx.Response(200, text=content, headers={"content-type": "text/event-stream"})

    def run_inline(_jobs, path):
        # Exercise the real validation, search, training and scoring in this
        # process so only the test issuer can receive the submitted design.
        assert execute(path) == 0
        assert (path / "rules.js").read_text(encoding="utf-8") == source
        return describe(path)

    monkeypatch.setattr(Jobs, "_start", run_inline)
    monkeypatch.setattr(design, "ChatGPT", lambda: account)
    account.transport = httpx.MockTransport(stream)
    args = dict(markdown=prose, device=device)
    assert browser.post(BASE, headers=HEADERS, json=args).status_code == 400
    args.update(use_chatgpt=True, expected_connection="stale")
    assert browser.post(BASE, headers=HEADERS, json=args).status_code == 400
    assert not observed
    args.update(expected_connection=key)
    response = browser.post(BASE, headers=HEADERS, json=args)
    assert response.status_code == 202
    status = response.json()
    assert status["stage"] == "Results" and status["model"] == "chosen"
    assert len(status["validation_lengths"]) == 6 and status["max_moves"] == 24
    assert status["requests"] == len(observed) == 1
    assert "connection" not in status and "renewed" not in response.text
    prefix = f"{BASE}/{status['id']}"
    report = browser.get(prefix + "/metrics")
    assert report.json() == status["metrics"]
    assert report.json()["training_device"] == report.json()["search_device"]
    assert (report.json()["training_device"] == "cpu") == (device == "cpu")
    assert report.json()["training_games"] == 120
    assert report.json()["games"] == len(browser.get(prefix + "/games").json()) == 32
    assert report.json()["bushnell_index"] > 0
    assert browser.get(prefix + "/games/1").json()["frames"][-1]["outcome"] in (-1, 0, 1)
    # The author can move the combined file into an empty installation.
    details = browser.get(prefix).json()
    assert "game.md" in details["artifacts"]
    bundle = browser.get(prefix + "/game.md")
    assert bundle.status_code == 200 and bundle.content.startswith(prose.encode())
    assert key.encode() not in bundle.content and b"renewed" not in bundle.content
    transfer = design.inspect_design(bundle.content.decode(), tmp_path / "empty")
    assert transfer.method == "embedded" and transfer.source == source
    assert hashlib.sha256(transfer.source.encode()).hexdigest() == report.json()["rules_sha256"]
    # A validated and completed implementation can now be reused offline.
    repeat = browser.post(BASE + "/inspect", headers=HEADERS, json={"markdown": prose})
    assert repeat.json()["method"] == "cached"
    assert len(observed) == 1


def test_streamed_commentary_and_refusals_do_not_become_game_rules():
    events = [
        dict(type="response.output_item.added", output_index=0, item={"phase": "commentary"}),
        dict(type="response.output_text.delta", output_index=0, delta="Thinking"),
        dict(type="response.output_text.delta", output_index=1, delta="const spec = {};"),
    ]

    def finish(response):
        stream = [*events, dict(type="response.completed", response=response)]
        return _events(f"data: {json.dumps(item)}" for item in stream)

    assert finish({"output": []}) == "const spec = {};"
    with pytest.raises(PlanError, match="complete implementation"):
        finish({"status": "incomplete"})
    with pytest.raises(PlanError, match="complete implementation"):
        finish({"output": [{"type": "message", "content": [{"type": "refusal"}]}]})


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("subscription_sharing_user_not_eligible", "unavailable for this account"),
        ("subscription_sharing_usage_limit_exceeded", "Manage usage"),
        ("subscription_sharing_usage_unavailable", "temporarily unavailable"),
        ("subscription_sharing_unsupported_capability", "capability"),
    ],
)
def test_structured_stream_errors_are_helpful_without_echoing_bodies(code, expected):
    event = dict(
        type="response.failed",
        response={"error": {"code": code, "message": "secret", "param": "private"}},
    )
    with pytest.raises(PlanError, match=expected) as error:
        _events([f"data: {json.dumps(event)}"])
    assert "secret" not in str(error.value) and "private" not in str(error.value)


def test_failed_revocation_still_clears_tokens_and_cancels_pending_sign_in(connected, monkeypatch):
    browser, account, issuer, key = connected
    account.implement(key, "rules", "design")
    pending = start(browser, issuer, "?registration=" + key)
    issuer.revocation = 503
    delays = []
    monkeypatch.setattr(time, "sleep", delays.append)
    assert not account.disconnect(key)
    assert delays == [0, 0.5]
    assert account.status()["active"] is None
    assert "rotated" not in account.path.read_text()
    assert complete(browser, issuer, pending).status_code == 400
    assert not account.status()["accounts"][0]["connected"]


def test_failed_credential_write_does_not_leave_private_temp_files(tmp_path, monkeypatch):
    account = ChatGPT(tmp_path)
    account.authorize(8000)
    original = account.path.read_bytes()
    before = set(tmp_path.iterdir())

    def unavailable(*_args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(os, "replace", unavailable)
    with pytest.raises(OSError):
        account._save({"token": "private-data"})
    assert account.path.read_bytes() == original
    assert set(tmp_path.iterdir()) == before


def test_markdown_preserves_account_pin_and_rejects_ambiguous_consent(connected, monkeypatch):
    browser, account, _, key = connected
    headers = {
        **HEADERS,
        "Content-Type": "text/markdown",
        "X-Selfplay-User": account.control_key(),
    }
    file = (EXAMPLES / "lanterns.md").read_bytes()
    endpoint = BASE + "/markdown?device=cpu&"
    monkeypatch.setattr(Jobs, "_start", lambda _jobs, path: describe(path))
    assert browser.post(endpoint[:-1], headers=headers, content=file).status_code == 400
    for option in ("use_chatgpt=false&use_chatgpt=true", "use_chatgpt=on"):
        assert browser.post(endpoint + option, headers=headers, content=file).status_code == 422
    url = endpoint + "use_chatgpt=true&expected_connection="
    assert browser.post(url + "stale", headers=headers, content=file).status_code == 400
    assert browser.get(BASE).json() == []
    response = browser.post(url + key, headers=headers, content=file)
    assert response.status_code == 202
    assert response.json()["method"] == "chatgpt"


@pytest.mark.parametrize(("cancel_at", "expected"), [("first", 0), ("repair", 1), ("stream", 1)])
def test_stop_while_reattached_prevents_new_plan_requests(
    connected, tmp_path, monkeypatch, cancel_at, expected
):
    from selfplay.studio.jobs import create
    from selfplay.studio.worker import execute

    _, account, issuer, key = connected
    file = (EXAMPLES / "lanterns.md").read_text()
    path = create(
        tmp_path,
        file,
        "preview",
        device="cpu",
        use_chatgpt=True,
        expected_connection=key,
        account=account,
    )
    reattached = Jobs(tmp_path, account)
    sent = []
    events = []

    class Output(httpx.SyncByteStream):
        def __iter__(self):
            if cancel_at == "stream":
                assert reattached.stop(path.name)
            events.append("delta")
            yield b'data: {"type":"response.output_text.delta","delta":"bad rules!"}\n\n'
            events.append("completed")
            yield b'data: {"type":"response.completed"}\n\n'

    def respond(request):
        if str(request.url) == API + "/responses":
            sent.append(json.loads(request.content)["input"][0]["content"])
            return httpx.Response(200, stream=Output())
        result = issuer.request(request)
        if str(request.url) == API + "/models" and (
            cancel_at == "first" or (sent and cancel_at == "repair")
        ):
            assert reattached.stop(path.name)
        return result

    account.transport = httpx.MockTransport(respond)
    monkeypatch.setattr(design, "ChatGPT", lambda: account)
    assert execute(path) == 130
    assert describe(path)["status"] == "stopped"
    assert len(sent) == expected
    if cancel_at == "stream":
        assert events == ["delta"]
        assert not (path / "rules.js").exists()


@pytest.mark.parametrize("ending", ["", "\n", "\n\n"])
def test_playable_markdown_keeps_exact_code_and_original_prose(tmp_path, ending):
    original = "# 燈籠\r\n\r\n## Confirmed rules\r\nBlue begins.\r\n".encode()
    rules = "const title = '燈籠';" + ending
    raw = design.playable_markdown(original, rules)
    assert raw.startswith(original)
    assert design.inspect_design(raw.decode(), tmp_path).source == rules
    # Editing a stale stamp can never substitute any other archived source.
    changed = raw.decode().replace("const title", "const other")
    assert "const other" in design.inspect_design(changed, tmp_path).source


def test_playable_markdown_refuses_unusable_combinations():
    assert design.playable_markdown(b"# Draft", "const note = `\n\x60\x60\x60\n`;") is None
    assert design.playable_markdown(b"x" * design.MAX_BYTES, "const x=1;") is None

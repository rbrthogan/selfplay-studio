"""Sign in with ChatGPT for a personal, locally hosted installation.

See https://developers.openai.com/siwc/token-sharing-open-source . No browser
session extraction, API keys, shared accounts, or general-purpose prompt API.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from filelock import FileLock, Timeout

from selfplay.studio.runtime import MAX_SOURCE

ISSUER = "https://auth.openai.com"
API = "https://api.openai.com/v1"
TOKEN = ISSUER + "/api/accounts/oauth/token"
SCOPE = "chatgpt.tokens.use.direct"
DYNAMIC = "dynamic_agent_client"
SIGN_IN = "Connect your ChatGPT plan in Studio, then try again."
LIMIT = "ChatGPT usage limit reached. Check Manage usage in Studio before trying again."
DISABLED = (
    "Signed in, but ChatGPT plan permission was not granted. "
    "To enable it, choose Continue with ChatGPT on this account in Studio."
)
TERMINAL_REFRESH_ERRORS = frozenset(
    {
        "invalid_grant",
        "invalid_refresh_token",
        "token_expired",
        "refresh_token_expired",
        "refresh_token_invalidated",
        "refresh_token_reused",
    }
)


class PlanError(RuntimeError):
    """Only show fixed, safe messages. Never log HTTP bodies, tokens or callback URLs."""


class PlanDisabledError(PlanError):
    """The callback verified a local sign-in, but plan use was not authorized."""


class ExpiredCodeError(PlanError):
    """Retry first-time registration once with fresh OAuth state, never the old code."""

    retry_url: str | None = None


class _ExpiredSessionError(PlanError):
    """The issuer confirmed the selected session's refresh token is unusable."""


@dataclass(frozen=True)
class Attempt:
    callback: str
    registration: str | None
    verifier: str
    nonce: str
    expires: float
    initial_pairing: bool
    signout_generation: int


def _failure(code, status=None):
    """Translate both direct admission failures and structured stream errors."""
    if status == 429 or code in (
        "usage_limit_reached",
        "subscription_sharing_usage_limit_exceeded",
    ):
        return PlanError(LIMIT)
    if code == "subscription_sharing_user_not_eligible":
        return PlanError("ChatGPT plan usage is unavailable for this account or workspace.")
    if code == "subscription_sharing_unsupported_capability":
        return PlanError("This request uses a capability unavailable through the ChatGPT plan.")
    if status == 503 or code in (
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
    ):
        return PlanError("ChatGPT plan access is temporarily unavailable. Try again later.")
    if status == 403 or code in (
        "chatpass_v2_invalid_authorization_context",
        "chatpass_v2_scope_not_authorized",
        "subscription_sharing_route_not_supported",
    ):
        return PlanError("ChatGPT access was restricted. Check your account or workspace policy.")
    if status == 401 or code == "subscription_sharing_invalid_user":
        return PlanError("ChatGPT could not verify plan access. Check the selected account.")
    if status is not None:
        return PlanError(f"ChatGPT request failed (HTTP {status}). Check your plan.")
    return PlanError("ChatGPT did not return a complete implementation. Try again.")


def _error_code(response):
    # OAuth errors may use a string. Responses may instead send an object,
    # a plain detail message, or no body at all. Never echo the body.
    try:
        detail = json.loads(response.read())
    except ValueError:
        return None
    if isinstance(detail, dict):
        error = detail.get("error", detail)
        code = error.get("code") if isinstance(error, dict) else error
        if isinstance(code, str):
            return code
    return None


def _check(response):
    if not response.is_success:
        raise _failure(_error_code(response), response.status_code)


def _events(lines, cancelled=None):
    chunks = []
    commentary = set()
    size = 0
    for line in lines:
        if cancelled and cancelled():
            raise KeyboardInterrupt
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        event = json.loads(data)
        kind = event.get("type")
        if kind == "response.output_item.added":
            if event["item"].get("phase") == "commentary":
                commentary.add(event["output_index"])
        elif kind == "response.output_text.delta":
            if event.get("output_index") in commentary:
                continue
            size += len(event["delta"].encode())
            if size > MAX_SOURCE:
                raise PlanError("Generated rules exceed 128 KiB. Try a simpler design.")
            chunks.append(event["delta"])
        elif kind == "response.completed":
            response = event.get("response") or {}
            if response.get("status", "completed") != "completed":
                break
            # Some models stream intermediate commentary before the answer.
            # Use the final message in the completed response when present.
            if response.get("output"):
                chunks = [
                    part["text"]
                    for message in response["output"]
                    if message.get("type") == "message" and message.get("phase") != "commentary"
                    for part in message["content"]
                    if part.get("type") == "output_text"
                ]
            source = "".join(chunks).strip()
            if len(source.encode()) > MAX_SOURCE:
                raise PlanError("Generated rules exceed 128 KiB. Try a simpler design.")
            if source:
                return source
            break
        elif kind in {"error", "response.failed", "response.incomplete"}:
            error = (event.get("response") or {}).get("error") or event.get("error") or event
            raise _failure(error.get("code") if isinstance(error, dict) else error)
    raise _failure(None)


def approval_options(status: dict) -> dict[str, int]:
    """Forward only the grant revision, never account labels or other job fields."""
    generation = status.get("approval_generation")
    return {} if generation is None else {"approval_generation": generation}


class ChatGPT:
    def __init__(self, folder: Path | None = None, *, transport=None):
        self.folder = folder or Path.home() / ".config" / "selfplay-studio"
        self.path = self.folder / "connections.json"
        self.control_path = self.folder / "local.key"
        self.transport = transport
        self.pending: dict[str, Attempt] = {}
        self.lock = threading.Lock()

    @contextmanager
    def _client(self):
        try:
            with httpx.Client(timeout=15, transport=self.transport, trust_env=False) as client:
                yield client
        except httpx.HTTPError:
            raise PlanError(
                "Could not reach OpenAI. Check your connection and try again."
            ) from None
        except (jwt.PyJWTError, KeyError, ValueError, TypeError, AttributeError):
            raise PlanError("Could not verify the OpenAI response. " + SIGN_IN) from None

    @contextmanager
    def _storage(self):
        try:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with FileLock(str(self.folder / "connections.lock"), timeout=60):
                if self.path.is_file():
                    if os.name == "posix" and self.path.stat().st_mode & 0o077:
                        raise PlanError("Restrict connections.json permissions to its owner.")
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                else:
                    data = {"host": uuid.uuid4().urn, "accounts": {}, "active": None}
                    self._save(data)
                yield data
        except (OSError, KeyError, json.JSONDecodeError, Timeout):
            raise PlanError(
                "Could not access private Studio credentials. Check file permissions."
            ) from None

    def _save(self, data):
        self._replace(self.path, json.dumps(data).encode())

    def _replace(self, path, value):
        # tempfile creates a private file (0600 on POSIX). One atomic replacement
        # keeps a rotating refresh token in sync with its associated access token.
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as handle:
                temp = Path(handle.name)
                handle.write(value)
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def control_key(self, *, create=False) -> str | None:
        """Local authorization for the dedicated Studio HTTP API, separate from OAuth."""
        try:
            if create and not self.control_path.exists():
                self._replace(self.control_path, secrets.token_urlsafe(32).encode())
            if not self.control_path.is_file():
                return None
            if os.name == "posix" and self.control_path.stat().st_mode & 0o077:
                raise PlanError("Restrict local.key permissions to its owner.")
            return self.control_path.read_text(encoding="ascii").strip() or None
        except (OSError, ValueError):
            raise PlanError("Could not read the Studio access key.") from None

    def status(self):
        if not self.path.is_file():
            return {"active": None, "accounts": []}
        with self._storage() as data:
            active = data["active"]
            return {
                "active": active,
                # Read both under the same lock. An account ID survives sign-out,
                # but permission for an outstanding build must not survive it.
                "approval_generation": (
                    data["accounts"][active].get("signout_generation", 0) if active else None
                ),
                "accounts": [
                    {
                        "id": key,
                        "label": item["label"],
                        "connected": bool(item.get("tokens")),
                        "needs_consent": item.get("needs_consent", False),
                    }
                    for key, item in data["accounts"].items()
                ],
            }

    def authorize(self, port: int, registration: str | None = None) -> str:
        # Return only as an HTTP redirect to the OpenAI authorization endpoint.
        with self._storage() as data:
            account = data["accounts"].get(registration)
            if registration and not account:
                raise PlanError("Unknown ChatGPT connection.")
            host = data["host"]
            initial_pairing = self.control_key() is None
        return self._authorization(
            f"http://127.0.0.1:{port}/auth/callback", registration, account, host, initial_pairing
        )

    def _authorization(self, callback, registration, account, host, initial_pairing):
        state = secrets.token_urlsafe(32)
        attempt = Attempt(
            callback,
            registration,
            secrets.token_urlsafe(64),
            secrets.token_urlsafe(32),
            time.monotonic() + 600,
            initial_pairing,
            account.get("signout_generation", 0) if account else 0,
        )
        challenge = hashlib.sha256(attempt.verifier.encode()).digest()
        params = {
            "client_id": account["client_id"] if account else DYNAMIC,
            "ext_agent_host_id": host,
            "response_type": "code",
            "redirect_uri": attempt.callback,
            "scope": f"openid profile email offline_access resource.invoke {SCOPE}",
            "resource": API,
            "state": state,
            "nonce": attempt.nonce,
            "code_challenge_method": "S256",
            "code_challenge": base64.urlsafe_b64encode(challenge).rstrip(b"=").decode(),
        }
        if not account:
            params["agent_name_hint"] = "Selfplay Studio"
        elif account.get("tokens", {}).get("id_token"):
            params["id_token_hint"] = account["tokens"]["id_token"]
        if account and account.get("needs_consent"):
            # Only an explicit retry of a known missing grant prompts for
            # consent. Ordinary returns to an account use the standard flow.
            params["prompt"] = "consent"
        with self.lock:
            self.pending = {k: v for k, v in self.pending.items() if v.expires > time.monotonic()}
            self.pending[state] = attempt
        return ISSUER + "/api/accounts/authorize?" + urlencode(params)

    def complete(self, query, callback: str) -> bool:
        with self.lock:
            attempt = self.pending.pop(query.get("state"), None)
        if not attempt or attempt.expires <= time.monotonic() or callback != attempt.callback:
            raise PlanError("Sign-in expired or could not be verified. Start again in Studio.")
        if query.get("error") or not query.get("code"):
            raise PlanError("ChatGPT sign-in cancelled. You can still run local games.")
        with self._storage() as data, self._client() as client:
            if attempt.initial_pairing and self.control_key():
                raise PlanError("Another browser just paired. Return to Studio to pair this one.")
            accounts = data["accounts"]
            account = accounts.get(attempt.registration)
            # A second Studio process can sign out while this browser is away,
            # or while this callback waits for the shared credential lock.
            if attempt.registration is not None and (
                not account or account.get("signout_generation", 0) != attempt.signout_generation
            ):
                raise PlanError("This sign-in started before sign-out. " + SIGN_IN)
            issued = query.get("client_id")
            if account:
                if issued and issued != account["client_id"]:
                    raise PlanError("The selected ChatGPT connection changed. " + SIGN_IN)
                issued = account["client_id"]
                key = attempt.registration
            elif (
                not issued
                or issued == DYNAMIC
                or any(a["client_id"] == issued for a in accounts.values())
            ):
                raise PlanError("Missing or unexpected ChatGPT client ID. " + SIGN_IN)
            else:
                key = uuid.uuid4().hex
                account = accounts[key] = {
                    "client_id": issued,
                    "label": f"Account {len(accounts) + 1}",
                }
                self._save(data)  # Keep the issued client ID even if the code expires.
            try:
                tokens = self._exchange(
                    client,
                    issued,
                    {
                        "grant_type": "authorization_code",
                        "code": query["code"],
                        "code_verifier": attempt.verifier,
                        "redirect_uri": callback,
                    },
                )
            except ExpiredCodeError as exc:
                # A first-time browser cannot pick its provisional registration
                # until a verified sign-in pairs it. Keep the newly issued ID.
                if attempt.registration is None:
                    exc.retry_url = self._authorization(
                        callback, key, account, data["host"], attempt.initial_pairing
                    )
                raise
            response = client.get(ISSUER + "/.well-known/jwks.json")
            _check(response)
            token = tokens["id_token"]
            kid = jwt.get_unverified_header(token)["kid"]
            public_key = jwt.PyJWKSet.from_dict(response.json())[kid].key
            claims = jwt.decode(
                token,
                public_key,
                algorithms=["RS256"],
                audience=issued,
                issuer=ISSUER,
                options={"require": ["sub", "exp", "nonce"]},
            )
            if (
                claims["nonce"] != attempt.nonce
                or claims.get("azp", issued) != issued
                or not claims["sub"]
                or claims["sub"] != account.get("subject", claims["sub"])
            ):
                raise PlanError("ChatGPT identity did not match. " + SIGN_IN)
            label = account["label"].split(" · ")[0]
            if claims.get("email"):
                label += " · " + claims["email"]
            account.update(subject=claims["sub"], label=label)
            self.control_key(create=True)
            if SCOPE not in tokens["scope"].split():
                self._disable_plan(data, key, tokens)
                raise PlanDisabledError(DISABLED)
            first = not data.get("welcomed")
            account.pop("needs_consent", None)
            account["signout_generation"] = account.get("signout_generation", 0) + 1
            account["tokens"] = tokens
            data["active"] = key
            data["welcomed"] = True
            self._save(data)
        return first

    def _disable_plan(self, data, key, tokens):
        # Keep the verified sign-in for reauthorization, never a usable bearer
        # credential. A disabled second account must not replace the active one.
        account = data["accounts"][key]
        refresh = tokens.get("refresh_token")
        identity = {
            "id_token": tokens["id_token"],
            "scope": tokens["scope"],
            "revocation_confirmed": not refresh,
        }
        account.update(needs_consent=True, tokens=identity)
        account["signout_generation"] = account.get("signout_generation", 0) + 1
        if data["active"] == key:
            data["active"] = None
        self._save(data)
        # A grant can include offline_access without plan permission. Disable
        # locally first, then end that renewable session while the token exists.
        if refresh and self._revoke(account["client_id"], refresh):
            identity["revocation_confirmed"] = True
            self._save(data)

    @staticmethod
    def _exchange(client, issued, params, previous=None):
        response = client.post(TOKEN, data={"client_id": issued, "resource": API, **params})
        if not response.is_success:
            code = _error_code(response)
            if previous and response.is_client_error and code in TERMINAL_REFRESH_ERRORS:
                raise _ExpiredSessionError(SIGN_IN)
            if not previous and response.status_code == 400 and code == "invalid_grant":
                raise ExpiredCodeError("Sign-in code expired. Start again in Studio.")
            if code == "invalid_client":
                raise PlanError("OpenAI did not accept the saved Studio client registration.")
            if response.status_code == 400:
                raise PlanError(SIGN_IN)
            raise _failure(code, response.status_code)
        payload = response.json()
        previous = previous or {}
        scopes = payload.get("scope", previous.get("scope", ""))
        if not isinstance(scopes, str):
            raise PlanError(SIGN_IN)
        # A previous ID token remains a valid reauthorization hint after expiry.
        # Only the authorization-code flow verifies an ID token's nonce.
        identity = previous.get("id_token") or payload.get("id_token")
        refresh = payload.get("refresh_token") or previous.get("refresh_token")
        if SCOPE not in scopes.split():
            return {"id_token": identity, "scope": scopes, "refresh_token": refresh}
        if payload["token_type"].lower() != "bearer" or not payload["access_token"]:
            raise PlanError(SIGN_IN)
        return {
            "access_token": payload["access_token"],
            "refresh_token": refresh,
            "id_token": identity,
            "scope": scopes,
            "expires": time.time() + int(payload["expires_in"]),
        }

    def disconnect(self, key: str) -> bool:
        with self._storage() as data:
            account = data["accounts"].get(key)
            if not account:
                raise PlanError("Unknown ChatGPT connection.")
            with self.lock:
                self.pending = {k: v for k, v in self.pending.items() if v.registration != key}
            tokens = account.get("tokens", {})
            refresh = tokens.get("refresh_token")
            revoked = (
                self._revoke(account["client_id"], refresh)
                if refresh
                else tokens.get("revocation_confirmed", not tokens)
            )
            account["signout_generation"] = account.get("signout_generation", 0) + 1
            account.pop("tokens", None)
            if data["active"] == key:
                data["active"] = None
            self._save(data)
            return revoked

    def _revoke(self, client_id: str, refresh: str) -> bool:
        for delay in (0, 0.5):
            time.sleep(delay)
            try:
                with self._client() as client:
                    config = client.get(ISSUER + "/.well-known/openid-configuration")
                    _check(config)
                    url = config.json()["revocation_endpoint"]
                    parts = urlsplit(url)
                    if parts.scheme != "https" or parts.netloc != "auth.openai.com":
                        return False
                    response = client.post(
                        url,
                        data={
                            "token": refresh,
                            "token_type_hint": "refresh_token",
                            "client_id": client_id,
                        },
                    )
                    if response.status_code < 500:
                        return response.status_code == 200
            except PlanError:
                pass
        return False

    @staticmethod
    def _approved(data, key, generation):
        account = data["accounts"].get(key)
        if not account or data["active"] != key or not account.get("tokens"):
            raise PlanError(SIGN_IN)
        if generation is not None and generation != account.get("signout_generation", 0):
            raise PlanError("ChatGPT sign-in changed. Confirm plan use again to continue.")
        return account

    def _bearer(self, client, key, generation=None):
        with self._storage() as data:
            account = self._approved(data, key, generation)
            tokens = account["tokens"]
            if SCOPE not in tokens.get("scope", "").split():
                self._disable_plan(data, key, tokens)
                raise PlanError(DISABLED)
            if tokens["expires"] < time.time() + 90:
                try:
                    if not tokens.get("refresh_token"):
                        raise _ExpiredSessionError(SIGN_IN)
                    tokens = self._exchange(
                        client,
                        account["client_id"],
                        {
                            "grant_type": "refresh_token",
                            "refresh_token": tokens["refresh_token"],
                        },
                        tokens,
                    )
                except _ExpiredSessionError:
                    account.pop("tokens", None)
                    account["signout_generation"] = account.get("signout_generation", 0) + 1
                    data["active"] = None
                    self._save(data)
                    raise
                if SCOPE not in tokens["scope"].split():
                    self._disable_plan(data, key, tokens)
                    raise PlanError(DISABLED)
                account["tokens"] = tokens
                self._save(data)
            return {"Authorization": "Bearer " + tokens["access_token"]}

    def implement(
        self,
        key: str,
        instructions: str,
        design: str,
        *,
        cancelled: Callable[[], bool] | None = None,
        approval_generation: int | None = None,
    ) -> tuple[str, str]:
        with self._client() as client:
            headers = self._bearer(client, key, approval_generation)
            if cancelled and cancelled():
                raise KeyboardInterrupt
            response = client.get(API + "/models", headers=headers)
            _check(response)
            # Follow the account's own catalog and ordering, without hard-coding a
            # model that might have been retired or be unavailable on this plan.
            model = next(
                (m["slug"] for m in response.json()["models"] if m.get("visibility") == "list"),
                None,
            )
            if not model:
                raise PlanError("No models are available to this ChatGPT connection.")
            # The catalog request can outlive a sign-out, profile switch or
            # revocation. Check again before sending any design or using credits.
            if self._bearer(client, key, approval_generation) != headers:
                raise PlanError("ChatGPT connection changed. Review the selected account.")
            payload = {
                "model": model,
                "instructions": instructions,
                "input": [{"role": "user", "content": design}],
                "store": False,
                "stream": True,
            }
            # A reattached worker may have received a stop request during
            # refresh or catalog lookup. Check at the point of disclosure.
            if cancelled and cancelled():
                raise KeyboardInterrupt
            with client.stream(
                "POST", API + "/responses", headers=headers, json=payload, timeout=180
            ) as stream:
                _check(stream)
                result = _events(stream.iter_lines(), cancelled)
            if approval_generation is not None:
                # Discard even the final answer if sign-out happened mid-stream.
                with self._storage() as data:
                    self._approved(data, key, approval_generation)
            return result, model

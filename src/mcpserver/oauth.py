"""OAuth sign-in proxy for MCP clients: discovery, register, authorize, consent,
callback and token. Cognito is the identity provider; this service proxies the
sign-in and never stores a credential beyond the 60-second code.

Rules:
- redirect_uri must be a loopback http URL or an allowlisted https host; anything
  else is 400. URIs that a browser could read differently from this service
  (backslashes, userinfo, whitespace, control or non-ASCII characters) are
  refused.
- /oauth/callback completes only in the browser that started (loopback) or
  consented to (https) the sign-in: a SameSite=Lax cookie, sent on the return
  from Cognito, must match. A missing or mismatched cookie is 400.
- loopback sign-ins go straight to Cognito with this service's own /oauth/callback.
- allowlisted https sign-ins first show a consent page. The page carries an HMAC
  over the pending id and a nonce; the nonce is also set in a SameSite=Strict
  binding cookie. Consent without a matching cookie and HMAC is 400.
- pending sign-ins live 10 minutes; authorization codes live 60 seconds and are
  single-use and PKCE S256 bound. Each store caps at 1000 entries; a full store
  answers 503.
- the HMAC key is injected. Without it, every OAuth route answers 503.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import re
import secrets
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src import metrics
from src.mcpserver.reply import Reply
from src.mcpserver.page import render_page

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CALLBACK_PATH = "/oauth/callback"
BINDING_COOKIE = "mistify_mcp_binding"
# One cookie per sign-in, so concurrent sign-ins in one browser do not collide.
CALLBACK_COOKIE_PREFIX = "mistify_mcp_callback_"
# Host and optional port only: no userinfo, percent escapes or other forms that
# browsers and urlsplit could read differently.
_AUTHORITY = re.compile(r"(?:[A-Za-z0-9.-]+|\[::1\])(?::[0-9]{1,5})?")
PENDING_TTL_SECONDS = 600
CODE_TTL_SECONDS = 60
PENDING_CAP = 1000
CODE_CAP = 1000
RETRY_AFTER_UNAVAILABLE = 5

ExchangeCode = Callable[[str, str], Awaitable[str]]


@dataclass(frozen=True)
class OAuthSettings:
    hmac_key: bytes | None
    public_base_url: str
    cognito_authorize_url: str
    client_id: str
    exchange: ExchangeCode
    allowed_https_hosts: frozenset[str] = frozenset()


@dataclass
class _Pending:
    redirect_uri: str
    client_state: str
    code_challenge: str
    created: float
    # The callback cookie value; empty until a browser has started or consented.
    binding: str = ""


def callback_cookie_name(pending_id: str) -> str:
    return CALLBACK_COOKIE_PREFIX + pending_id[:16]


@dataclass
class _Issued:
    token: str
    code_challenge: str
    redirect_uri: str
    created: float
    used: bool = False


def _classify(redirect_uri: str, allowed_hosts: frozenset[str]) -> str | None:
    """Return "loopback", "allowlisted" or None for an unlisted or malformed URI."""

    # Browsers treat a backslash as a slash and strip some whitespace; only
    # printable ASCII without either is parsed, so both sides see the same host.
    if not all("!" <= char <= "~" for char in redirect_uri):
        return None
    if "\\" in redirect_uri or "#" in redirect_uri:
        return None
    try:
        parts = urlsplit(redirect_uri)
        parts.port  # raises ValueError when out of range
    except ValueError:
        return None
    if not _AUTHORITY.fullmatch(parts.netloc):
        return None
    if parts.scheme == "http" and parts.hostname in LOOPBACK_HOSTS:
        return "loopback"
    if parts.scheme == "https" and parts.hostname in allowed_hosts:
        return "allowlisted"
    return None


def _pkce_matches(verifier: str, challenge: str) -> bool:
    if not 43 <= len(verifier) <= 128:
        return False
    digest = hashlib.sha256(verifier.encode()).digest()
    computed = base64.urlsafe_b64encode(digest).rstrip(b"=")
    return hmac.compare_digest(computed, challenge.encode())


class OAuthProxy:
    def __init__(self, settings: OAuthSettings, clock: Callable[[], float]) -> None:
        self._settings = settings
        self._clock = clock
        self._pending: dict[str, _Pending] = {}
        self._codes: dict[str, _Issued] = {}

    # ---- helpers --------------------------------------------------------------

    @property
    def callback_uri(self) -> str:
        return self._settings.public_base_url.rstrip("/") + CALLBACK_PATH

    def _base(self) -> str:
        return self._settings.public_base_url.rstrip("/")

    def _sign(self, pending_id: str, nonce: str) -> str:
        message = f"consent:{pending_id}:{nonce}".encode()
        return hmac.new(self._settings.hmac_key, message, hashlib.sha256).hexdigest()

    def _stale(self, created: float, ttl: float) -> bool:
        return self._clock() - created > ttl

    def _admit(self, store: dict[str, Any], ttl: float, cap: int) -> bool:
        """Make room in a store. Expired entries are pruned only at capacity."""

        if len(store) < cap:
            return True
        for key in [k for k, v in store.items() if self._stale(v.created, ttl)]:
            del store[key]
        return len(store) < cap

    def _cognito_location(self, pending_id: str) -> str:
        query = urlencode(
            {
                "client_id": self._settings.client_id,
                "response_type": "code",
                "scope": "openid",
                "redirect_uri": self.callback_uri,
                "state": pending_id,
            }
        )
        return f"{self._settings.cognito_authorize_url}?{query}"

    def _refuse(self, step: str, outcome: str, error: str, status: int = 400) -> Reply:
        metrics.record_mcp_oauth(step, outcome)
        return Reply.json(status, {"error": error})

    def _unavailable(self, step: str, outcome: str) -> Reply:
        metrics.record_mcp_oauth(step, outcome)
        return Reply.json(
            503,
            {"error": "temporarily_unavailable"},
            (("retry-after", str(RETRY_AFTER_UNAVAILABLE)),),
        )

    # ---- routes ---------------------------------------------------------------

    def discovery(self) -> Reply:
        base = self._base()
        metrics.record_mcp_oauth("discovery", "ok")
        return Reply.json(
            200,
            {
                "issuer": base,
                "authorization_endpoint": base + "/oauth/authorize",
                "token_endpoint": base + "/oauth/token",
                "registration_endpoint": base + "/oauth/register",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code"],
                "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": ["none"],
            },
        )

    def register(self, raw: bytes) -> Reply:
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            payload = None
        uris = payload.get("redirect_uris") if isinstance(payload, dict) else None
        valid = isinstance(uris, list) and bool(uris) and all(
            isinstance(uri, str) and _classify(uri, self._settings.allowed_https_hosts)
            for uri in uris
        )
        if not valid:
            return self._refuse("register", "rejected", "invalid_redirect_uri")
        metrics.record_mcp_oauth("register", "ok")
        return Reply.json(
            201,
            {
                "client_id": secrets.token_urlsafe(16),
                "redirect_uris": uris,
                "token_endpoint_auth_method": "none",
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
            },
        )

    def authorize(self, params: Mapping[str, str]) -> Reply:
        redirect_uri = params.get("redirect_uri", "")
        if (
            not params.get("client_id")
            or params.get("response_type") != "code"
            or params.get("code_challenge_method") != "S256"
            or not params.get("code_challenge")
        ):
            return self._refuse("authorize", "rejected", "invalid_request")
        kind = _classify(redirect_uri, self._settings.allowed_https_hosts)
        if kind is None:
            return self._refuse("authorize", "rejected", "unlisted_redirect_host")
        if not self._admit(self._pending, PENDING_TTL_SECONDS, PENDING_CAP):
            return self._unavailable("authorize", "full")

        pending_id = secrets.token_urlsafe(32)
        self._pending[pending_id] = _Pending(
            redirect_uri=redirect_uri,
            client_state=params.get("state", ""),
            code_challenge=params["code_challenge"],
            created=self._clock(),
        )
        metrics.record_mcp_oauth("authorize", "ok")
        if kind == "loopback":
            return self._to_cognito(pending_id)

        nonce = secrets.token_urlsafe(32)
        host = urlsplit(redirect_uri).hostname or ""
        body = (
            f"<p><strong>{html.escape(host)}</strong> is asking to use Mistify as you.</p>"
            '<form method="post" action="/oauth/consent">'
            f'<input type="hidden" name="pending" value="{html.escape(pending_id, quote=True)}">'
            f'<input type="hidden" name="nonce" value="{html.escape(nonce, quote=True)}">'
            f'<input type="hidden" name="sig" value="{self._sign(pending_id, nonce)}">'
            '<button class="action" type="submit" style="width:100%;border:0;font:inherit;cursor:pointer">Continue</button>'
            '</form><p class="note">If you did not start this from a client, close this page.</p>'
        )
        page = render_page("Mistify", "consent", f"Connect {host} to Mistify", body)
        cookie = (
            f"{BINDING_COOKIE}={nonce}; Path=/oauth; Max-Age={PENDING_TTL_SECONDS}; "
            "HttpOnly; Secure; SameSite=Strict"
        )
        return Reply.html(200, page, (("set-cookie", cookie),))

    def consent(self, form: Mapping[str, str], cookies: Mapping[str, str]) -> Reply:
        pending_id = form.get("pending", "")
        nonce = form.get("nonce", "")
        bound = cookies.get(BINDING_COOKIE, "")
        if not bound:
            return self._refuse("consent", "rejected", "binding_cookie_missing")
        if not hmac.compare_digest(bound.encode(), nonce.encode()):
            return self._refuse("consent", "rejected", "binding_cookie_mismatch")
        if not hmac.compare_digest(self._sign(pending_id, nonce).encode(), form.get("sig", "").encode()):
            return self._refuse("consent", "rejected", "invalid_consent")
        pending = self._pending.get(pending_id)
        if pending is None:
            return self._refuse("consent", "rejected", "unknown_sign_in")
        if self._stale(pending.created, PENDING_TTL_SECONDS):
            return self._refuse("consent", "expired", "expired_sign_in")
        metrics.record_mcp_oauth("consent", "ok")
        return self._to_cognito(pending_id)

    def _to_cognito(self, pending_id: str) -> Reply:
        """Redirect to Cognito and bind the callback to this browser."""

        pending = self._pending[pending_id]
        pending.binding = secrets.token_urlsafe(32)
        # Lax, not Strict: the return from Cognito is a cross-site navigation.
        cookie = (
            f"{callback_cookie_name(pending_id)}={pending.binding}; Path=/oauth; "
            f"Max-Age={PENDING_TTL_SECONDS}; HttpOnly; Secure; SameSite=Lax"
        )
        return Reply.redirect(self._cognito_location(pending_id), (("set-cookie", cookie),))

    async def callback(self, query: Mapping[str, str], cookies: Mapping[str, str]) -> Reply:
        pending_id = query.get("state", "")
        pending = self._pending.get(pending_id)
        if pending is None:
            return self._refuse("callback", "rejected", "sign_in_failed")
        if not pending.binding:
            return self._refuse("callback", "rejected", "consent_required")
        # Checked before the sign-in is consumed, so an unbound request cannot cancel it.
        bound = cookies.get(callback_cookie_name(pending_id), "")
        if not bound:
            return self._refuse("callback", "rejected", "binding_cookie_missing")
        if not hmac.compare_digest(bound.encode(), pending.binding.encode()):
            return self._refuse("callback", "rejected", "binding_cookie_mismatch")
        del self._pending[pending_id]
        code = query.get("code", "")
        if "error" in query or not code:
            return self._refuse("callback", "rejected", "sign_in_failed")
        if self._stale(pending.created, PENDING_TTL_SECONDS):
            return self._refuse("callback", "expired", "expired_sign_in")
        try:
            token = await self._settings.exchange(code, self.callback_uri)
        except Exception:
            return self._unavailable("callback", "unavailable")
        if not self._admit(self._codes, CODE_TTL_SECONDS, CODE_CAP):
            return self._unavailable("callback", "full")

        issued_code = secrets.token_urlsafe(32)
        self._codes[issued_code] = _Issued(
            token=token,
            code_challenge=pending.code_challenge,
            redirect_uri=pending.redirect_uri,
            created=self._clock(),
        )
        parts = urlsplit(pending.redirect_uri)
        query_pairs = parse_qsl(parts.query) + [
            ("code", issued_code),
            ("state", pending.client_state),
        ]
        location = urlunsplit(parts._replace(query=urlencode(query_pairs)))
        metrics.record_mcp_oauth("callback", "ok")
        return Reply.redirect(location)

    def token(self, form: Mapping[str, str]) -> Reply:
        if form.get("grant_type") != "authorization_code":
            return self._refuse("token", "rejected", "unsupported_grant_type")
        issued = self._codes.get(form.get("code", ""))
        if issued is None:
            return self._refuse("token", "rejected", "invalid_grant")
        if issued.used:
            return self._refuse("token", "replayed", "invalid_grant")
        if self._stale(issued.created, CODE_TTL_SECONDS):
            return self._refuse("token", "expired", "invalid_grant")
        issued.used = True
        if form.get("redirect_uri") != issued.redirect_uri or not _pkce_matches(
            form.get("code_verifier", ""), issued.code_challenge
        ):
            return self._refuse("token", "rejected", "invalid_grant")
        metrics.record_mcp_oauth("token", "ok")
        return Reply.json(200, {"access_token": issued.token, "token_type": "Bearer"})

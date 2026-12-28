"""ASGI app for the MCP endpoint and its OAuth sign-in proxy.

Routes:
- POST /mcp: gate (401/403/429/503), then the injected transport (the SDK
  transport in sdk.py when mounted). Without a transport the endpoint answers 503
  after a successful admission. A body that is not one JSON object is 400:
  JSON-RPC batches are not accepted.
- GET /mcp from a browser (Accept prefers text/html): no-store connect page.
- GET and DELETE /mcp otherwise: 405.
- /.well-known/oauth-authorization-server and /oauth/*: the sign-in proxy. Without
  settings or an HMAC key they answer 503.

Requests are read in full up to 1 MiB, then answered 413.

Each client gets OAUTH_REQUEST_LIMIT /oauth/* requests per 10 minutes, then 429.
"""

from __future__ import annotations

import json
import time
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import parse_qsl

from src import metrics
from src.mcpserver import tools
from src.mcpserver.authorizer import Authorizer
from src.mcpserver.gate import RETRY_AFTER_UNAVAILABLE, Gate, Verdict
from src.mcpserver.limiter import FailureLimiter
from src.mcpserver.oauth import OAuthProxy, OAuthSettings
from src.mcpserver.page import render_page
from src.mcpserver.reply import Reply

MCP_PATH = "/mcp"
DISCOVERY_PATH = "/.well-known/oauth-authorization-server"
BODY_LIMIT_BYTES = 1 << 20
OAUTH_REQUEST_LIMIT = 100
OAUTH_ROUTES: dict[str, tuple[str, str]] = {
    DISCOVERY_PATH: ("GET", "discovery"),
    "/oauth/register": ("POST", "register"),
    "/oauth/authorize": ("GET", "authorize"),
    "/oauth/consent": ("POST", "consent"),
    "/oauth/callback": ("GET", "callback"),
    "/oauth/token": ("POST", "token"),
}
# (message, principal kind, caller id)
Transport = Callable[[Any, str, str], Awaitable[Any]]

CONNECT_PAGE = render_page(
    "Mistify",
    "connect",
    "Mistify MCP server",
    "<p>This address is the MCP endpoint for Mistify. It is not a web page to use.</p>"
    "<p>Add <code>/mcp</code> as a custom connector in your MCP client, then sign in when the client asks.</p>",
)


def _headers(scope: Mapping[str, Any]) -> dict[str, str]:
    return {
        name.decode("latin-1").lower(): value.decode("latin-1")
        for name, value in scope.get("headers", [])
    }


def _client(scope: Mapping[str, Any]) -> str:
    client = scope.get("client")
    return client[0] if client else "unknown"


def _cookies(headers: Mapping[str, str]) -> dict[str, str]:
    jar: dict[str, str] = {}
    for part in headers.get("cookie", "").split(";"):
        name, sep, value = part.strip().partition("=")
        if sep:
            jar.setdefault(name, value)
    return jar


def _params(raw: bytes | str) -> dict[str, str]:
    text = raw.decode("latin-1") if isinstance(raw, bytes) else raw
    pairs: dict[str, str] = {}
    for name, value in parse_qsl(text, keep_blank_values=True):
        pairs.setdefault(name, value)
    return pairs


def _accepts_html(headers: Mapping[str, str]) -> bool:
    """True when text/html outranks JSON and event-stream in the Accept header."""

    best = {"html": 0.0, "other": 0.0}
    for part in headers.get("accept", "").split(","):
        media, *params = [piece.strip() for piece in part.split(";")]
        quality = 1.0
        for param in params:
            if param.startswith("q="):
                try:
                    quality = float(param[2:])
                except ValueError:
                    quality = 0.0
        if media == "text/html":
            best["html"] = max(best["html"], quality)
        elif media in ("application/json", "text/event-stream"):
            best["other"] = max(best["other"], quality)
    return best["html"] > 0 and best["html"] > best["other"]


async def _read_body(receive: Callable[[], Awaitable[Mapping[str, Any]]]) -> bytes | None:
    chunks: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > BODY_LIMIT_BYTES:
            return None
        chunks.append(chunk)
        if not message.get("more_body", False):
            return b"".join(chunks)


def _required_key(body: bytes) -> str:
    try:
        message = json.loads(body)
    except (ValueError, RecursionError):
        return tools.BASE_KEY
    if not isinstance(message, dict) or message.get("method") != "tools/call":
        return tools.BASE_KEY
    params = message.get("params")
    name = params.get("name") if isinstance(params, dict) else None
    return tools.key_for_tool_call(name)


def _verdict_reply(verdict: Verdict) -> Reply:
    headers: list[tuple[str, str]] = []
    if verdict.status == 401:
        headers.append(("www-authenticate", "Bearer"))
    if verdict.status == 403:
        headers.append(("www-authenticate", 'Bearer error="insufficient_scope"'))
    if verdict.retry_after is not None:
        headers.append(("retry-after", str(verdict.retry_after)))
    return Reply.json(
        verdict.status, {"error": verdict.error, "detail": verdict.detail}, headers
    )


class McpApp:
    def __init__(
        self,
        *,
        authorizer: Authorizer,
        oauth: OAuthSettings | None,
        transport: Transport | None,
        clock: Callable[[], float],
    ) -> None:
        self.gate = Gate(authorizer, FailureLimiter(clock=clock))
        self.oauth = (
            OAuthProxy(oauth, clock) if oauth is not None and oauth.hmac_key is not None else None
        )
        self.transport = transport
        # The same sliding window as failed sign-ins, counting every /oauth/* request.
        self.oauth_requests = FailureLimiter(limit=OAUTH_REQUEST_LIMIT, clock=clock)

    async def __call__(self, scope: Mapping[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return
        reply = await self._dispatch(scope, receive)
        await send(
            {
                "type": "http.response.start",
                "status": reply.status,
                "headers": [
                    (name.encode("latin-1"), value.encode("latin-1"))
                    for name, value in reply.headers
                ],
            }
        )
        await send({"type": "http.response.body", "body": reply.body})

    async def _dispatch(self, scope: Mapping[str, Any], receive: Any) -> Reply:
        path = scope["path"]
        method = scope["method"]
        headers = _headers(scope)
        if path == MCP_PATH:
            if method == "POST":
                return await self._post_mcp(scope, receive, headers)
            if method == "GET" and _accepts_html(headers):
                return Reply.html(200, CONNECT_PAGE)
            return Reply.json(405, {"error": "method_not_allowed"}, (("allow", "POST"),))
        if path in OAUTH_ROUTES:
            expected, step = OAUTH_ROUTES[path]
            if method != expected:
                return Reply.json(405, {"error": "method_not_allowed"}, (("allow", expected),))
            return await self._oauth(step, scope, receive, headers)
        return Reply.json(404, {"error": "not_found"})

    async def _post_mcp(self, scope: Mapping[str, Any], receive: Any, headers: Mapping[str, str]) -> Reply:
        body = await _read_body(receive)
        if body is None:
            return Reply.json(413, {"error": "payload_too_large"})
        verdict = await self.gate.admit(
            headers.get("authorization"), _client(scope), _required_key(body)
        )
        if verdict.status != 200:
            return _verdict_reply(verdict)
        if self.transport is None:
            return Reply.json(
                503,
                {"error": "temporarily_unavailable", "detail": "MCP transport is not mounted"},
                (("retry-after", str(RETRY_AFTER_UNAVAILABLE)),),
            )
        try:
            message = json.loads(body)
        except (ValueError, RecursionError):
            return Reply.json(400, {"error": "parse_error"})
        # Only one object was checked for its permission key; a batch never passes.
        if not isinstance(message, dict):
            return Reply.json(400, {"error": "invalid_request"})
        result = await self.transport(message, verdict.principal, verdict.caller)
        if result is None:
            return Reply.empty(202)
        return Reply.json(200, result)

    async def _oauth(self, step: str, scope: Mapping[str, Any], receive: Any, headers: Mapping[str, str]) -> Reply:
        if self.oauth is None:
            metrics.record_mcp_oauth(step, "unconfigured")
            return Reply.json(
                503,
                {"error": "temporarily_unavailable"},
                (("retry-after", str(RETRY_AFTER_UNAVAILABLE)),),
            )
        if step == "discovery":
            return self.oauth.discovery()
        client = _client(scope)
        retry = self.oauth_requests.retry_after(client)
        if retry is not None:
            metrics.record_mcp_oauth(step, "rejected")
            return Reply.json(429, {"error": "rate_limited"}, (("retry-after", str(retry)),))
        self.oauth_requests.record_failure(client)
        query = _params(scope.get("query_string", b""))
        if step == "authorize":
            return self.oauth.authorize(query)
        if step == "callback":
            return await self.oauth.callback(query, _cookies(headers))
        raw = await _read_body(receive)
        if raw is None:
            return Reply.json(413, {"error": "payload_too_large"})
        if step == "register":
            return self.oauth.register(raw)
        form = _params(raw)
        if step == "consent":
            return self.oauth.consent(form, _cookies(headers))
        return self.oauth.token(form)


def route_paths() -> tuple[str, ...]:
    """Every path the app answers, for the host application to route to it."""

    return (MCP_PATH, *OAUTH_ROUTES)


def create_app(
    *,
    authorizer: Authorizer,
    oauth: OAuthSettings | None = None,
    transport: Transport | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> McpApp:
    """Build the MCP ASGI app. Every dependency is injected; none is read from the environment."""

    return McpApp(authorizer=authorizer, oauth=oauth, transport=transport, clock=clock)
